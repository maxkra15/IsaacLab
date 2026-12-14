# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score one deterministic first episode per world for the MDP2 soil teacher."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import numpy as np
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


def main():
    """Report task success, safe termination and final physical surface error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("HeightField", "MPM"), required=True)
    parser.add_argument("--checkpoint", type=Path, help="A teacher checkpoint. Omit for zero actions.")
    parser.add_argument("--flat-state", type=Path)
    parser.add_argument("--shuffle-target", action="store_true", help="Give the policy another world's target.")
    parser.add_argument("--reset-bank", type=Path, help="An independent measured evaluation bank.")
    parser.add_argument(
        "--start",
        choices=("flat", "short-flat", "short-home", "approach", "disturbed", "near-complete"),
        default="flat",
    )
    parser.add_argument("--split", choices=("train", "heldout"), default="heldout")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.shuffle_target and (args.checkpoint is None or args.num_envs < 2):
        parser.error("--shuffle-target requires a checkpoint and at least two environments.")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive.")
    if (args.reset_bank is None) != (args.start == "flat"):
        parser.error("Supply an independent --reset-bank for all bank starts.")
    paired = args.start in ("short-flat", "short-home")
    if args.reset_bank:
        with np.load(args.reset_bank, allow_pickle=False) as data:
            if paired != ("family" in data and np.all(data["family"] == 1)):
                parser.error("Use short-flat or short-home for paired banks only.")
    if paired and args.num_envs % 2:
        parser.error("Use an even --num-envs to preserve opposed pairs.")
    if args.model == "MPM" and (args.flat_state is None or args.start not in ("flat", "short-flat")):
        parser.error("MPM evaluation currently requires a native --flat-state and a flat or short-flat start.")
    task = f"Isaac-Franka-Soil-Manipulation-{args.model}-MDP2"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.episode_budget = args.num_envs
    cfg.seed, cfg.goal_split = args.seed, args.split
    if args.flat_state is not None:
        cfg.flat_state_file = str(args.flat_state.resolve())
    if args.start == "short-home":
        # Leave the standard arm reset intact. Replay the same fine bed and goal as short-flat.
        soil = mdp2.Entity("soil")
        with np.load(args.reset_bank, allow_pickle=False) as data:
            inputs = {key: torch.as_tensor(data[key], device=args.device) for key in ("height", "target")}
        cfg.task.events["soil_bank"] = mdp2.Event(
            mdp.reset_to_states,
            outputs={"height": soil.height, "target": soil.target},
            params={"source": mdp.FromTensors(inputs), "shared": True},
        )
    elif args.reset_bank is not None:
        cfg.reset_bank = str(args.reset_bank.resolve())
        cfg.record_visited = False
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent.device = args.device

    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        env = game.unwrapped
        wrapped = wrap_rsl_rl_env(game, agent)
        if args.reset_bank is not None:
            bank = mdp.get_reset_states(env.state, "events.soil_bank")
            stage_size = bank.size if paired else bank.size // 3
            if env.num_envs > stage_size:
                raise ValueError(f"Reduce --num-envs to at most {stage_size} to avoid repeated bank rows.")
            stage = 0 if paired else ("approach", "disturbed", "near-complete").index(args.start)
            ids = torch.arange(env.num_envs, device=env.device)
            bank.pin(stage * stage_size + ids)
            wrapped.reset()
        policy = None
        if args.checkpoint is not None:
            runner = create_rsl_rl_runner(wrapped, agent, inference=True)
            runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
            policy = runner.get_inference_policy(device=args.device)
        observations = wrapped.get_observations()
        initial_mae = 1000.0 * (env.target - env.surface).abs().mean((1, 2))
        if paired:
            # A different rasterizer must preserve the requested displacement after reset.
            with np.load(args.reset_bank, allow_pickle=False) as data:
                n, h, w = env.target.shape
                start = data["height"][:n].reshape(n, h, 2, w, 2).mean((2, 4))
                change = torch.as_tensor(data["target"][:n] - start, device=env.device)
            torch.testing.assert_close(env.target - env.surface, change, atol=1e-7, rtol=0)
        if args.shuffle_target:
            # Freeze the distractors for the whole trial, even if another world has already reset.
            cells = env.target[0].numel()
            requested = observations["policy"][:, -cells:]
            torch.testing.assert_close(requested, (env.target.flatten(1) - env._rest_height) * 50.0)
            distractors = requested[ids ^ 1] if paired else requested.roll(1, dims=0)
        zero_actions = torch.zeros((env.num_envs, wrapped.num_actions), device=env.device)
        with torch.inference_mode():
            for _ in range(int(env.max_episode_length) + 1):
                if args.shuffle_target:
                    observations["policy"][:, -cells:].copy_(distractors)
                observations, _, dones, _ = wrapped.step(policy(observations) if policy else zero_actions)
                if policy is not None:
                    policy.reset(dones)
        records = env.episode_records()
        indices = torch.argsort(records["world"])
        expected = torch.arange(env.num_envs, device=env.device)
        if not torch.equal(records["world"][indices].long(), expected) or (records["episode"] != 0).any():
            raise RuntimeError("Expected exactly the first scored episode from each world.")
        rows = {name: value[indices].cpu().tolist() for name, value in records.items()}
        rows["initial_error_mm"] = initial_mae.cpu().tolist()
        improvement = 1.0 - records["surface_error_mm"][indices] / initial_mae.clamp_min(0.01)
    summary = {
        "task": task,
        "start": args.start,
        "shuffled_target": args.shuffle_target,
        "split": args.split,
        "seed": args.seed,
        "episodes": args.num_envs,
        "successes": int(sum(rows["termination/success"])),
        "invalid": int(sum(rows["termination/invalid"])),
        "mean_initial_height_error_mm": sum(rows["initial_error_mm"]) / args.num_envs,
        "improved_over_one_percent": int((improvement > 0.01).sum()),
        "mean_relative_improvement": float(improvement.mean()),
        "mean_final_height_error_mm": sum(rows["surface_error_mm"]) / args.num_envs,
        "episodes_by_world": rows,
    }
    if args.checkpoint is not None:
        with args.checkpoint.open("rb") as stream:
            summary["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    output = json.dumps(summary, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
