# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Capture physical tool contact at different distances from an achieved height-field goal."""

import argparse
import hashlib
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from warm_start import assign

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def collect(game, routes, case_ids, source_seeds):
    env = game.unwrapped
    game.reset()
    flat = env.surface.clone()
    assign(env, flat + 0.10)  # Complete the recording without a shaping-success autoreset.
    frames = []
    for step, command in enumerate(routes.unbind(1)):
        _, _, done, timeout, _ = game.step(command)
        if (done | timeout).any():
            raise RuntimeError("A recording ended before the end of its measured route.")
        if step % 3 == 0:
            frames.append(
                {
                    "joint_position": env.robot.data.joint_pos.torch[:, env._joint_ids].clone(),
                    "joint_velocity": env.robot.data.joint_vel.torch[:, env._joint_ids].clone(),
                    "joint_target": env._joint_target.clone(),
                    "action": env._actions.clone(),
                    "previous_pose": env.soil.previous_pose.clone(),
                    "reaction": env.soil.reaction.clone(),
                    "height": env.soil.height.clone(),
                    "control": torch.full_like(case_ids, step + 1),
                }
            )
    for _ in range(7):
        game.step(routes[:, -1])
    before = env.surface.clone()
    _, _, done, timeout, _ = game.step(routes[:, -1])
    target = env.surface.clone()
    settled = ((target - before).abs().amax((1, 2)) <= 0.0015) & ~(done | timeout)
    complete = settled & (env._shaper_clearance(tops=env.soil.height) > 0.004)
    states = {k: torch.stack([frame[k] for frame in frames], 1) for k in frames[0]}
    surfaces = states["height"].unflatten(-2, (flat.shape[1], 2)).unflatten(-1, (flat.shape[2], 2)).mean((3, 5))
    surfaces += env._bed_floor_z
    residual = (surfaces - target[:, None]).abs()
    fraction = residual.mean((2, 3)) / (flat - target).abs().mean((1, 2))[:, None].clamp_min(1e-6)
    eligible = (
        complete[:, None]
        & (states["reaction"][..., 2] > 0.002)
        & ((surfaces - flat[:, None]).abs().amax((2, 3)) > 0.001)
        & (residual.amax((2, 3)) > 0.002)
        & (residual.mean((2, 3)) > 0.000015)
    )
    # Use one real contact from each occupied band. Each row has unresolved work at reset.
    bands = ((0.0, 0.30), (0.30, 0.70), (0.70, 1.35))
    keep = []
    for low, high in bands:
        matching = eligible & (fraction > low) & (fraction <= high)
        distance = (fraction - (low + high) / 2).abs().masked_fill(~matching, float("inf"))
        lane = matching.any(1).nonzero().flatten()
        time = distance[lane].argmin(1)
        keep.append(torch.stack((lane, time)))
    lane, time = torch.cat(keep, 1)
    result = {key: value[lane, time] for key, value in states.items()}
    return {
        **result,
        "target": target[lane],
        "case_id": case_ids[lane],
        "draw_seed": source_seeds[lane],
        "remaining_fraction": fraction[lane, time],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--routes", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--count", type=int, help="Maximum number of routes per input archive.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.count is not None and args.count < 1):
        parser.error("Batch size and count must be positive.")
    digest = hashlib.sha256(args.flat_state.read_bytes()).hexdigest()
    paths, ids, seeds = [], [], []
    for path in args.routes:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["flat_state_sha256"]) != digest:
                parser.error(f"{path} and --flat-state describe different initial beds.")
            good = np.flatnonzero(archive["valid"][: args.count])
            paths.append(archive["joints"][good, 1::2])  # 30 Hz measured routes at the 15 Hz control rate.
            ids.append(archive["case_id"][good])
            seeds.append(np.full(len(good), int(archive["draw_seed"]), dtype=np.int64))
    routes, ids, seeds = (torch.as_tensor(np.concatenate(a), device=args.device) for a in (paths, ids, seeds))
    if (
        not len(routes)
        or not torch.isfinite(routes).all()
        or len(torch.unique(torch.stack((seeds, ids), dim=1), dim=0)) != len(ids)
    ):
        parser.error("Supply finite, non-overlapping qualified routes.")
    task = "IsaacContrib-Franka-SandShape-HeightField"
    batch = min(args.batch_size, len(routes))
    cfg = parse_env_cfg(task, device=args.device, num_envs=batch)
    cfg.absolute_joint_positions = True
    cfg.decimation = round(1 / (15 * cfg.sim.dt))
    cfg.flat_state_file = str(args.flat_state)
    cfg.episode_length_s = (routes.shape[1] + 15) / 15
    rows = {}
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(task, cfg=cfg) as game,
        torch.inference_mode(),
    ):
        env = game.unwrapped
        for start in range(0, len(routes), batch):
            n = min(len(routes) - start, batch)
            selection = start + torch.arange(batch, device=env.device).clamp_max(n - 1)
            chunk = collect(game, routes[selection], ids[selection], seeds[selection])
            # Padded lanes duplicate the last case. Keep one state per (case, seed, control).
            for k, v in chunk.items():
                rows.setdefault(k, []).append(v.cpu().numpy())
        starts = {k: np.concatenate(v) for k, v in rows.items()}
        keys = np.column_stack((starts["draw_seed"], starts["case_id"], starts["control"]))
        _, unique = np.unique(keys, axis=0, return_index=True)
        if not len(unique):
            raise RuntimeError("No measured contact retained unfinished shaping work.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            **{k: v[unique] for k, v in starts.items()},
            flat_surface=env._initial_surface.cpu().numpy(),
            flat_state_sha256=digest,
            control_dt=env.step_dt,
            bed_bounds=(*env._bed_x, *env._bed_y, env._bed_floor_z),
        )
        print(f"Saved {len(unique)} physical contact starts from {len(routes)} routes to {args.output}")


if __name__ == "__main__":
    main()
