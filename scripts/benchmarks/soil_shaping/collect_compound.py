# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure two separated cuts that share one goal map and one continuously simulated episode."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from pair_eval import take_cases

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import BED_Y
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def make_pairs(data, count, rng):
    delta = data["target"] - data["flat"]
    weights = np.maximum(-delta - 0.001, 0.0)
    edges = np.linspace(*BED_Y, delta.shape[1] + 1)
    y = 0.5 * (edges[1:] + edges[:-1])
    center = (weights * y[None, :, None]).sum((1, 2)) / weights.sum((1, 2)).clip(min=1e-9)
    left = np.flatnonzero((center < -0.048) & (np.abs(delta[:, y > 0, :]).max((1, 2)) < 0.001))
    right = np.flatnonzero((center > 0.048) & (np.abs(delta[:, y < 0, :]).max((1, 2)) < 0.001))
    combinations = np.array(np.meshgrid(left, right, indexing="ij")).reshape(2, -1).T
    rng.shuffle(combinations)
    if len(combinations) < count:
        raise ValueError(f"Only {len(combinations)} disjoint choices available.")
    return combinations[:count]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flat", required=True, type=Path)
    p.add_argument("--archives", required=True, type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--seed", type=int, default=83343)
    args = p.parse_args()
    digest = hashlib.sha256(args.flat.read_bytes()).hexdigest()
    data = take_cases(args.archives, digest)
    pairs = make_pairs(data, args.count, np.random.default_rng(args.seed))
    source_q = torch.from_numpy(data["joints"]).cuda()
    task = "IsaacContrib-Franka-SandShape-HeightField"
    n = min(len(pairs), args.batch)
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
    cfg.flat_state_file = str(args.flat)
    cfg.absolute_joint_positions = True
    cfg.decimation = round(1 / (15 * cfg.sim.dt))
    controls = 114 * 2 + 18
    cfg.episode_length_s = (controls + 8) / 15
    cfg.seed = args.seed
    records = []
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(task, cfg=cfg) as game,
        torch.no_grad(),
    ):
        env = game.unwrapped
        ids = torch.arange(n, device=env.device)
        x = torch.linspace(0.05, 1, 18, device=env.device)
        fraction = (x.square() * (3 - 2 * x)).view(1, -1, 1)
        for first in range(0, len(pairs), n):
            choices = torch.as_tensor(pairs[np.minimum(np.arange(first, first + n), len(pairs) - 1)], device=env.device)
            count = min(n, len(pairs) - first)
            left, right = choices.unbind(1)
            game.reset()
            initial = env.surface.clone()
            home = env._joint_target.clone()
            env.shape_task.reset_target(ids, initial, initial + 0.1)
            q1, q2 = source_q[left], source_q[right]
            bridge = torch.lerp(q1[:, -1:, :], home[:, None, :], fraction)
            route = torch.cat((q1, bridge, q2), dim=1)
            invalid = torch.zeros(n, device=env.device, dtype=torch.bool)
            for j, command in enumerate(route.unbind(1)):
                _, _, failed, timeout, _ = game.step(command)
                invalid |= failed | timeout
                if j == q1.shape[1] - 1:
                    pass1 = env.surface.clone()
                if j == q1.shape[1] + bridge.shape[1] - 1:
                    retracted = env.surface.clone()
            final = env.surface.clone()
            left_progress = (pass1 - initial).abs().mean((1, 2))
            right_progress = (final - retracted).abs().mean((1, 2))
            transit = (retracted - pass1).abs().mean((1, 2))
            valid = ~invalid & (left_progress > 0.00004) & (right_progress > 0.00004) & (transit < 0.000025)
            valid &= env._shaper_clearance(tops=env.soil.height) > 0.004
            records.append(
                {
                    key: value[:count].cpu().numpy()
                    for key, value in dict(
                        flat=initial,
                        goal=final,
                        joints=route,
                        valid=valid,
                        initial_joint_target=home,
                        first=pass1,
                        second_start=retracted,
                    ).items()
                }
            )
            print(first + count, "valid", int(valid[:count].sum()), "/", count, flush=True)
    arrays = {key: np.concatenate([record[key] for record in records]) for key in records[0]}
    np.savez_compressed(
        args.output,
        **arrays,
        case_id=np.arange(len(pairs)),
        draw_seed=args.seed,
        flat_state_sha256=digest,
        control_hz=15,
        family=np.zeros(len(pairs), dtype=int),
        family_names=["disjoint_two_pass"],
        source_case=data["ids"][pairs],
        source_seed=data["seed"][pairs],
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "generated": len(pairs),
                "valid": int(arrays["valid"].sum()),
                "controls": controls,
                "seed": args.seed,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
