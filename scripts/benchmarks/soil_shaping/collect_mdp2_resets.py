# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect unfinished AUER soil reset states from simulated two-pass trajectories."""

import argparse
import hashlib
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from collect_single_pass import CONTROL_HZ, TASK, command_joints

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def collect(game, samples):
    """Record settled arm and soil at rest, then measure a reachable terminal target."""
    env = game.unwrapped
    game.reset()
    flat = env.surface.clone()
    worlds = torch.arange(len(samples), device=env.device)
    env.shape_task.reset_target(worlds, flat, flat + 0.10)
    home = env.tool_pose_e.clone()
    rotation = home[:, 3:]
    ground = flat.flatten(1).median(1).values[:, None]
    center = samples[:, :2] * samples.new_tensor((0.12, 0.16)) + samples.new_tensor((0.454, -0.08))
    theta = 2 * math.pi * samples[:, 2]
    axis = torch.stack((theta.cos(), theta.sin()), dim=1)
    normal = torch.stack((-axis[:, 1], axis[:, 0]), dim=1)
    bend = (samples[:, 3:4] - 0.5) * 0.10
    first_length = 0.060 + 0.065 * samples[:, 4:5]
    second_length = 0.020 + 0.047 * samples[:, 5:6]
    split = center + 0.012 * normal
    start = split - first_length * axis
    end = split + second_length * axis + bend * normal
    depth = 0.009 + 0.010 * samples[:, 6:7]
    ended = torch.zeros(len(samples), dtype=torch.bool, device=env.device)

    def pose(xy, z):
        return torch.cat((xy, z), dim=1)

    def step(waypoint):
        _, _, done, timeout, _ = game.step(command_joints(env, waypoint, rotation))
        ended.logical_or_(done | timeout)

    def move(start, finish, steps):
        for tick in range(1, steps + 1):
            fraction = tick / steps
            step(torch.lerp(start, finish, fraction * fraction * (3.0 - 2.0 * fraction)))

    def settle(waypoint):
        for _ in range(10):
            before = env.surface.clone()
            step(waypoint)
        maximum_change = (env.surface - before).abs().amax((1, 2))
        joint_speed = env.robot.data.joint_vel.torch.abs().amax(1)
        clearance = env._shaper_clearance(tops=env.soil.height)
        return (maximum_change < 0.0005) & (joint_speed < 0.15) & (clearance > 0.005)

    def snapshot():
        return {
            "joint_pos": env.robot.data.joint_pos.torch.clone(),
            "joint_vel": env.robot.data.joint_vel.torch.clone(),
            "joint_pos_target": env.robot.actuators.target_command.position.torch.clone(),
            "height": env.soil.height.clone(),
        }

    above_start = pose(start, ground + 0.047)
    approach = pose(start, ground + 0.014)
    move(home[:, :3], above_start, 24)
    move(above_start, approach, 14)
    approach_valid = settle(approach)
    approach_state = snapshot()
    from_cut = pose(start, ground - depth)
    to_cut = pose(split, ground - depth)
    move(approach, from_cut, 16)
    move(from_cut, to_cut, 38)
    above_split = pose(split, ground + 0.035)
    move(to_cut, above_split, 18)
    disturbed_valid = settle(above_split)
    disturbed_state = snapshot()
    disturbed_surface = env.surface.clone()
    from_cut = pose(split, ground - depth * (0.30 + 0.70 * samples[:, 7:8]))
    to_cut = pose(end, from_cut[:, 2:])
    move(above_split, from_cut, 20)
    midpoint = 0.5 * (split + end) - bend * 0.4 * normal
    move(from_cut, pose(midpoint, from_cut[:, 2:]), 22)
    move(pose(midpoint, from_cut[:, 2:]), to_cut, 22)
    above_end = pose(end, ground + 0.047)
    move(to_cut, above_end, 16)
    completed_valid = settle(above_end)
    target = env.surface.clone()

    desired = target - flat
    remaining = (target - disturbed_surface).abs()
    fraction = remaining.sum((1, 2)) / desired.abs().sum((1, 2)).clamp_min(1.0e-6)
    physically_valid = (
        ~ended
        & completed_valid
        & (desired.amax((1, 2)) >= 0.002)
        & (desired.amin((1, 2)) <= -0.003)
        & ((desired.abs() >= 0.001).sum((1, 2)) >= 4)
    )
    disturbed_valid &= (
        physically_valid
        & ((disturbed_surface - flat).abs().amax((1, 2)) >= 0.003)
        & (remaining.amax((1, 2)) >= 0.003)
        & ((remaining >= 0.001).sum((1, 2)) >= 2)
        & (fraction >= 0.12)
        & (fraction <= 0.92)
    )
    approached = (approach_valid & physically_valid).nonzero().flatten()
    disturbed = disturbed_valid.nonzero().flatten()
    indices = torch.cat((approached, disturbed))
    bank = {
        field: torch.cat((value[approached], disturbed_state[field][disturbed])).cpu().numpy()
        for field, value in approach_state.items()
    }
    bank["case"] = indices.cpu().numpy()
    bank["remaining_fraction"] = torch.cat((torch.ones_like(fraction[approached]), fraction[disturbed])).cpu().numpy()
    bank["target"] = (target[indices] - env._bed_floor_z).cpu().numpy()
    bank["stage"] = (
        torch.cat((torch.zeros_like(approached), torch.where(fraction[disturbed] > 0.46, 1, 2))).cpu().numpy()
    )
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=421025)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.worlds, args.batches) < 1:
        parser.error("--worlds and --batches must be positive.")
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.worlds)
    cfg.flat_state_file = str(args.flat_state)
    cfg.absolute_joint_positions = True
    cfg.decimation = round(1 / (CONTROL_HZ * cfg.sim.dt))
    cfg.episode_length_s = 18.0
    cfg.seed = args.seed
    samples = torch.quasirandom.SobolEngine(8, scramble=True, seed=args.seed)
    outputs = []
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), torch.inference_mode():
        game = gym.make(TASK, cfg=cfg)
        try:
            for batch in range(args.batches):
                bank = collect(game, samples.draw(args.worlds).to(args.device))
                bank["case"] += batch * args.worlds
                outputs.append(bank)
        finally:
            game.close()
    bank = {key: np.concatenate([item[key] for item in outputs]) for key in outputs[0]}
    counts = np.bincount(bank["stage"], minlength=3)
    leftover = bank["remaining_fraction"][bank["stage"] != 0]
    if len(leftover):
        print(f"Remaining deformation fractions: {np.quantile(leftover, (0.0, 0.1, 0.5, 0.9, 1.0)).tolist()}")
    if (counts == 0).any():
        raise RuntimeError(f"Missing physical reset stages: retained {counts.tolist()}. Increase collection size.")
    with np.load(args.flat_state, allow_pickle=False) as data:
        bank["bed_layout"] = data["bed_layout"][:6]
    with args.flat_state.open("rb") as stream:
        bank["flat_sha256"] = np.asarray(hashlib.file_digest(stream, "sha256").hexdigest())
    bank["seed"] = np.asarray(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **bank)
    print(f"Saved {sum(counts)} settled reset states, per stage {counts.tolist()}.")


if __name__ == "__main__":
    main()
