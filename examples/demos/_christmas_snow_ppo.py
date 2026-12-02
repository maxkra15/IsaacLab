# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warm-start standard RSL-RL PPO from the Christmas demo's pinned walking actor.

Only the actor and its exported normalization are available from Pollen. The
critic, exploration distribution and optimizer start fresh. Normalization stays
fixed so its unavailable running-moment count cannot change the imported policy.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def warmstart_pollen_actor(actor, checkpoint: str | Path) -> dict:
    """Copy the pinned ONNX actor into a native RSL model and verify exact inference.

    The installed native normalizer divides by ``std + eps``. The ONNX export
    already contains that full divisor, so subtract ``eps`` when importing it.
    Freeze running moments because their original sample count was not exported.
    """
    import onnx
    from _christmas_policies import WALK_SHA256, WALK_URL, _PollenActor
    from onnx import numpy_helper

    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != WALK_SHA256:
        raise ValueError("Snow adaptation must start from the pinned Pollen velstand actor.")
    model = onnx.load(checkpoint)
    weights = {value.name: numpy_helper.to_array(value).copy() for value in model.graph.initializer}
    device = next(actor.parameters()).device
    state = actor.state_dict()
    for name in ("obs_normalizer._mean", *(f"mlp.{i}.{field}" for i in (0, 2, 4, 6) for field in ("weight", "bias"))):
        value = torch.as_tensor(weights[name], device=device)
        if state[name].shape != value.shape:
            raise ValueError(f"Pollen actor shape mismatch for {name}: {state[name].shape} versus {value.shape}.")
        state[name] = value
    divisor = torch.as_tensor(weights["onnx::Div_24"], device=device)
    std = divisor - actor.obs_normalizer.eps
    if not bool((std > 0).all()):
        raise ValueError("The exported Pollen normalization divisor is smaller than the native epsilon.")
    state["obs_normalizer._std"] = std
    state["obs_normalizer._var"] = std.square()
    state["obs_normalizer.count"].zero_()
    actor.load_state_dict(state, strict=True)
    actor.obs_normalizer.until = 0

    # Reference construction initializes Linear layers before replacing weights.
    # Keep those unused random draws out of the physical experiment's RNG stream.
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        reference = _PollenActor(weights).to(device).eval()
        generator = np.random.default_rng(42)
        inputs = weights["obs_normalizer._mean"] + weights["onnx::Div_24"] * generator.normal(size=(128, 61))
        inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        inputs[0].zero_()
        actual = actor(TensorDict({"policy": inputs}, batch_size=[128]))
        expected = reference(inputs)
        torch.testing.assert_close(actual, expected, rtol=2.0e-5, atol=2.0e-5)
        maximum_error = float((actual - expected).abs().max())
    return {
        "source": str(checkpoint),
        "source_url": WALK_URL,
        "sha256": digest,
        "architecture": [61, 512, 256, 128, 14],
        "activation": "elu",
        "validation_inputs": 128,
        "maximum_absolute_action_error": maximum_error,
        "normalization": {
            "mean": "Copied from exported actor",
            "std": "Exported divisor minus native epsilon",
            "epsilon": actor.obs_normalizer.eps,
            "until": 0,
            "running_count_available": False,
        },
        "training_state": "Actor warm start; fresh critic, optimizer and exploration distribution",
    }


def make_ppo_config(agent_cfg, *, learning_rate: float, exploration_std: float, rollout_steps: int) -> dict:
    """Keep the maintained actor architecture and use a bounded adaptation recipe."""
    from isaaclab.utils import to_dict

    cfg = to_dict(copy.deepcopy(agent_cfg))
    cfg.update(
        num_steps_per_env=rollout_steps,
        init_at_random_ep_len=False,
        save_interval=1,
        logger="tensorboard",
        torch_compile_mode=None,
        obs_groups={"actor": ["policy"], "critic": ["critic"]},
    )
    cfg["actor"].update(
        class_name="MLPModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": exploration_std,
            "std_type": "scalar",
            "std_range": (0.005, 0.08),
        },
    )
    cfg["critic"].update(class_name="MLPModel", hidden_dims=[128, 128], activation="elu", obs_normalization=True)
    cfg["algorithm"].update(
        class_name="PPO",
        learning_rate=learning_rate,
        schedule="fixed",
        desired_kl=0.005,
        clip_param=0.1,
        entropy_coef=0.0,
        num_learning_epochs=2,
        num_mini_batches=1,
        max_grad_norm=0.5,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    return cfg


def load_checkpoint_actor(env, agent_cfg, checkpoint: str | Path):
    """Load a saved native actor for deterministic replay without an optimizer."""
    from rsl_rl.utils import resolve_class

    config = make_ppo_config(agent_cfg, learning_rate=2.0e-5, exploration_std=0.03, rollout_steps=24)
    actor_class, actor_cfg = resolve_class(config["actor"])
    actor = actor_class(env.get_observations(), config["obs_groups"], "actor", env.num_actions, **actor_cfg)
    actor = actor.to(env.device)
    path = Path(checkpoint).expanduser().resolve(strict=True)
    saved = torch.load(path, map_location=env.device, weights_only=False)
    actor.load_state_dict(saved["actor_state_dict"], strict=True)
    actor.obs_normalizer.until = 0
    actor.eval()
    return actor, {
        "checkpoint": str(path),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checkpoint_iteration": saved["iter"],
        "source_actor": saved["infos"],
        "optimization_enabled": False,
    }


@torch.inference_mode()
def evaluate_actor(env, actor, *, seed: int, policy_steps: int) -> dict:
    """Measure a deterministic physical rollout without changing actor parameters."""
    auto_reset = env.auto_reset
    env.auto_reset = False
    try:
        observation = env.reset(seed=seed)
        rewards = torch.zeros(env.num_envs, device=env.device)
        done_count = 0
        trace = [{"policy_step": 0, "state": env.diagnostics()}]
        episodes = []
        actor.eval()
        for step in range(policy_steps):
            observation, reward, done, extras = env.step(actor(observation))
            rewards += reward
            done_count += int(done.sum())
            terminal = bool(done.any())
            if terminal and "episode" in extras:
                episodes.append(
                    {
                        name: value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value
                        for name, value in extras["episode"].items()
                    }
                )
            if (step + 1) % 25 == 0 or step + 1 == policy_steps or terminal:
                trace.append({"policy_step": step + 1, "state": env.diagnostics()})
            if terminal:
                break
    finally:
        env.auto_reset = auto_reset
    return {
        "seed": seed,
        "policy_steps_requested": policy_steps,
        "policy_steps": step + 1,
        "reward_sum_per_env": rewards.cpu().tolist(),
        "done_count": done_count,
        "episodes": episodes,
        "trace": trace,
    }


def finetune_policy(
    env,
    agent_cfg,
    checkpoint: str | Path,
    output_directory: str | Path,
    *,
    actor_iterations: int = 8,
    critic_iterations: int = 2,
    learning_rate: float = 2.0e-5,
    critic_learning_rate: float = 1.0e-4,
    exploration_std: float = 0.03,
    rollout_steps: int = 24,
    evaluation_steps: int = 199,
    seed: int = 42,
) -> dict:
    """Run bounded native PPO updates, saving the original and adapted actors.

    The supplied environment owns real coupled physics, rewards, observations,
    actions and exact episode resets. This function supplies the standard native
    runner, initializes only its actor, and records update and evaluation results.
    """
    from rsl_rl.runners import OnPolicyRunner

    if actor_iterations < 1 or critic_iterations < 0 or rollout_steps < 2 or evaluation_steps < 1:
        raise ValueError(
            "Use positive actor iterations/evaluation steps, nonnegative critic iterations and rollout>=2."
        )
    if not 0 < learning_rate <= 1.0e-4 or not 0 < critic_learning_rate <= 1.0e-3:
        raise ValueError("The bounded adaptation requires actor LR<=1e-4 and critic LR<=1e-3.")
    if not 0.005 <= exploration_std <= 0.08:
        raise ValueError("Exploration must stay within [0.005, 0.08] radians.")
    observation = env.get_observations()
    if observation["policy"].shape != (env.num_envs, 61) or env.num_actions != 14:
        raise ValueError("Pollen adaptation requires 61 ordered actor observations and 14 ordered servo actions.")
    directory = Path(output_directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "warmstart.pt").exists() or (directory / "finetuned.pt").exists():
        raise FileExistsError("Choose a new output directory to preserve the existing PPO checkpoints.")
    config = make_ppo_config(
        agent_cfg, learning_rate=learning_rate, exploration_std=exploration_std, rollout_steps=rollout_steps
    )
    config["device"] = str(env.device)
    config["seed"] = seed
    runner = OnPolicyRunner(env, config, log_dir=str(directory / "tensorboard"), device=str(env.device))
    actor = runner.alg.get_policy()
    provenance = warmstart_pollen_actor(actor, checkpoint)
    teacher = copy.deepcopy(actor).requires_grad_(False).eval()
    frozen_normalization = {
        name: value.detach().clone() for name, value in actor.state_dict().items() if name.startswith("obs_normalizer.")
    }
    report = {
        "source_actor": provenance,
        "runner": "rsl_rl.runners.OnPolicyRunner",
        "algorithm": "Native RSL-RL PPO; loss and optimizer update are unchanged",
        "config": config,
        "critic_observation_width": observation["critic"].shape[-1],
        "num_envs": env.num_envs,
        "actor_iterations_requested": actor_iterations,
        "critic_iterations_requested": critic_iterations,
        "actor_learning_rate": learning_rate,
        "critic_warmup_learning_rate": critic_learning_rate,
        "initial_exploration_std_rad": exploration_std,
        "seed": seed,
        "evaluation_seeds": [seed, seed + 1],
        "updates": [],
        "evaluations_before": [],
        "evaluations_after": [],
    }
    runner.save(str(directory / "warmstart.pt"), infos=provenance)
    phase = "critic"
    original_update = runner.alg.update

    def observed_update():
        # Observe real rollout states; this adds no teacher term to PPO's loss.
        probe = runner.alg.storage.observations.flatten(0, 1)["policy"][:128].clone()
        losses = original_update()
        with torch.inference_mode():
            inputs = TensorDict({"policy": probe}, batch_size=[len(probe)])
            drift = actor(inputs) - teacher(inputs)
            action_drift = float(drift.square().mean().sqrt())
            if not all(math.isfinite(float(value)) for value in losses.values()) or not math.isfinite(action_drift):
                raise RuntimeError("Nonfinite PPO losses or teacher-action drift.")
        report["updates"].append(
            {
                "update": len(report["updates"]),
                "phase": phase,
                "losses": losses,
                "teacher_action_rms_drift_rad": action_drift,
            }
        )
        _write_json(directory / "training_progress.json", report)
        return losses

    runner.alg.update = observed_update
    start = time.perf_counter()
    try:
        for evaluation_seed in (seed, seed + 1):
            report["evaluations_before"].append(
                evaluate_actor(env, actor, seed=evaluation_seed, policy_steps=evaluation_steps)
            )
        with torch.inference_mode():
            env.reset(seed=seed)
        if critic_iterations:
            actor.requires_grad_(False)
            runner.alg.learning_rate = critic_learning_rate
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = critic_learning_rate
            runner.learn(num_learning_iterations=critic_iterations, init_at_random_ep_len=False)
            if any(row["teacher_action_rms_drift_rad"] != 0 for row in report["updates"]):
                raise RuntimeError("The frozen actor changed during critic warm-up.")
            runner.save(str(directory / "critic_warmup.pt"), infos=provenance)
            runner.current_learning_iteration += 1
        phase = "actor"
        actor.requires_grad_(True)
        runner.alg.learning_rate = learning_rate
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = learning_rate
        runner.learn(num_learning_iterations=actor_iterations, init_at_random_ep_len=False)
        for name, original in frozen_normalization.items():
            torch.testing.assert_close(actor.state_dict()[name], original, rtol=0, atol=0)
        runner.save(str(directory / "finetuned.pt"), infos=provenance)
        runner.export_policy_to_jit(str(directory / "exported"))
        for evaluation_seed in (seed, seed + 1):
            report["evaluations_after"].append(
                evaluate_actor(env, actor, seed=evaluation_seed, policy_steps=evaluation_steps)
            )
        report.update(
            completed=True,
            normalization_unchanged=True,
            actor_parameter_change_l2=float(
                sum(
                    (current.detach() - original.detach()).square().sum()
                    for current, original in zip(actor.parameters(), teacher.parameters(), strict=True)
                ).sqrt()
            ),
            final_checkpoint=str(directory / "finetuned.pt"),
            original_checkpoint=str(directory / "warmstart.pt"),
        )
    finally:
        runner.alg.update = original_update
        report["wall_seconds"] = time.perf_counter() - start
        _write_json(directory / "training_report.json", report)
    return report
