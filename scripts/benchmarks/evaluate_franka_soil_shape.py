# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score a Franka policy and paired controls on fixed goal-height maps in the selected soil model."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import gymnasium as gym
import torch
from tensordict import TensorDict

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


def main():
    """Measure final physical surface error for every assigned case, including failed episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("MPM", "HeightField"), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--control", choices=("initial", "zero"))
    parser.add_argument(
        "--controller",
        choices=("integrated", "measured-relative"),
        default="integrated",
        help="Use the same joint command and observation convention as the checkpoint.",
    )
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "heldout"), default="heldout")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--cases", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.num_envs <= args.cases <= 16384:
        parser.error("Require 1 <= num-envs <= cases <= 16384.")
    task = f"IsaacContrib-Franka-SandShape-{args.model}"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.seed, cfg.goal_split = args.seed, args.split
    cfg.integrate_joint_targets = args.controller == "integrated"
    cfg.flat_state_file = str(args.flat_state.resolve())
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent.device = args.device
    if args.checkpoint is not None:
        metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("infos") or {}
        if "actor_hidden_dims" in metadata:
            agent.actor.hidden_dims = metadata["actor_hidden_dims"]
    rows = []
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        wrapped = wrap_rsl_rl_env(game, agent)
        env = game.unwrapped
        mpm_window = None
        if args.model == "MPM":
            mpm_window = {
                "particle_capacity_per_tray": env.cfg.window_particle_capacity,
                "footprint_budget_per_tray": env.cfg.footprint_capacity,
                "samples_per_cell_edge": env.cfg.scene.media.spawn.particles_per_cell,
            }
        actor = None
        if args.control != "zero":
            torch.manual_seed(args.seed)
            runner = create_rsl_rl_runner(wrapped, agent, inference=True)
            if args.checkpoint:
                runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
            actor = runner.get_inference_policy(device=args.device)
        n = env.num_envs
        ids = torch.arange(n, device=args.device)
        zero_actions = torch.zeros((n, 7), device=args.device)
        with torch.inference_mode():
            for first in range(0, args.cases, n):
                game.reset(seed=args.seed)
                env.shape_task.reset(ids, env.surface_in_tray_frame, env.tool_pose_e[:, :2], case_ids=ids + first)
                obs = TensorDict(env._get_observations(), batch_size=[n])
                finished = torch.zeros(n, dtype=torch.bool, device=args.device)
                final = torch.zeros((n, 6), device=args.device)
                guard = getattr(env, "validate_rollouts", None)
                with guard(32) if guard else nullcontext():
                    for step in range(1, env.max_episode_length + 1):
                        actions = actor(obs) if actor else zero_actions
                        obs, _, done, info = wrapped.step(actions)
                        newly_done = done.bool() & ~finished
                        values = torch.stack(
                            (
                                info["shape_initial_error_m"] * 1000,
                                info["shape_error_m"] * 1000,
                                info["shape_success"],
                                info["shape_invalid"],
                                info["shape_family"],
                                torch.full_like(ids, step),
                            ),
                            dim=1,
                        )
                        final.copy_(torch.where(newly_done[:, None], values, final))
                        finished |= newly_done
                if not finished.all():
                    raise RuntimeError("Some cases failed to end within the configured horizon.")
                for i, (before, after, success, invalid, family, length) in enumerate(final.cpu().tolist()):
                    if first + i < args.cases:
                        rows.append(
                            dict(
                                case=first + i,
                                family=int(family),
                                initial_mae_mm=before,
                                final_mae_mm=after,
                                success=bool(success),
                                invalid=bool(invalid),
                                controls=int(length),
                            )
                        )
    with args.flat_state.open("rb") as stream:
        bed_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    digest = None
    if args.checkpoint:
        with args.checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = dict(
        model=args.model,
        controller=args.controller,
        split=args.split,
        seed=args.seed,
        policy=args.control or args.checkpoint.name,
        checkpoint_sha256=digest,
        flat_state_sha256=bed_digest,
        mpm_window=mpm_window,
        n=len(rows),
        success_count=sum(r["success"] for r in rows),
        invalid_count=sum(r["invalid"] for r in rows),
        mean_initial_mae_mm=sum(r["initial_mae_mm"] for r in rows) / len(rows),
        mean_final_mae_mm=sum(r["final_mae_mm"] for r in rows) / len(rows),
        cases=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, allow_nan=False))


if __name__ == "__main__":
    main()
