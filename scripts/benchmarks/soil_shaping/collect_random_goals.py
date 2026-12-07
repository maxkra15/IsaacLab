# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect randomized, physically achieved surface goals and measured intermediate resets."""

import argparse
import hashlib
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from collect_single_pass import CONTROL_HZ, TASK, command_joints

from isaaclab.app import launch_simulation
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

APPROACH = 24
LOWER = 13
PUSH = 24
LIFT = 7
PASS_TICKS = APPROACH + LOWER + PUSH + LIFT
SETTLE = 8
ROBOT_FEATURES = 29


def draw_paths(draws):
    """Sample smooth cuts with independent headings and a mixture of overlapping and spaced passes."""
    workspace_lo = draws.new_tensor((0.375, -0.161))
    workspace_hi = draws.new_tensor((0.645, 0.161))
    t = torch.linspace(0, 1, PUSH + 1, device=draws.device)
    angle = (2.0 * draws[..., 2] - 1.0) * math.pi
    size = 0.052 + 0.068 * draws[..., 3:4]
    x = (t - 0.5) * size
    y = 0.025 * (2.0 * draws[..., 4:5] - 1.0) * (math.pi * t).sin()
    y += 0.012 * (2.0 * draws[..., 5:6] - 1.0) * (2.0 * math.pi * t).sin()
    forward = torch.stack((angle.cos(), angle.sin()), dim=-1)
    lateral = torch.stack((-angle.sin(), angle.cos()), dim=-1)
    relative = x[..., None] * forward[..., None, :] + y[..., None] * lateral[..., None, :]
    absolute_center = torch.lerp(workspace_lo, workspace_hi, draws[..., :2])
    center_low = workspace_lo - relative.amin(dim=2)
    center_high = workspace_hi - relative.amax(dim=2)
    centers = []
    for index in range(draws.shape[1]):
        center = absolute_center[:, index]
        if index:
            last = centers[-1]
            nearby = last + 0.072 * (draws[:, index, :2] - 0.5)
            far = center.clone()
            far[:, 1] = torch.where(last[:, 1] >= 0, -1.0, 1.0) * (0.062 + 0.079 * draws[:, index, 1])
            relation = draws[:, index, 7:8]
            center = torch.where(relation < 0.40, nearby, torch.where(relation < 0.75, far, center))
        centers.append(center.clamp(center_low[:, index], center_high[:, index]))
    return relative + torch.stack(centers, dim=1)[:, :, None]


def collect(game, draws, counts, observation_stride, record_contacts):
    """Run each reference once and record observations before the actual joint command."""
    env = game.unwrapped
    game.reset()
    flat = env.surface.clone()
    ids = torch.arange(env.num_envs, device=env.device)
    # Keep the episode open until the final measured settling step.
    env.shape_task.reset_target(ids, flat, flat + 0.10)
    paths = draw_paths(draws)
    ground = flat.flatten(1).median(dim=1).values
    home_rotation = env.tool_pose_e[:, 3:].clone()
    vertical = flat.new_tensor((0, 0, 1)).expand(env.num_envs, -1)
    pad_axis = quat_apply(home_rotation, flat.new_tensor((0, 1, 0)).expand_as(vertical))
    above = ground[:, None] + 0.052
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    valid_passes = ~done
    commands, robot, surfaces, contacts = [], [], [], []
    remaining_paths = torch.arange(paths.shape[1], device=env.device)[None] < counts[:, None]
    tick = 0

    def step(command):
        nonlocal tick
        if tick % observation_stride == 0:
            robot.append(env._get_observations()["policy"][:, :ROBOT_FEATURES].clone())
            surfaces.append(env.surface.to(torch.float16))
        commands.append(command.clone())
        _, _, terminated, timeout, _ = game.step(command)
        done.logical_or_(terminated | timeout)
        tick += 1

    for index in range(paths.shape[1]):
        active = counts > index
        before = env.surface.clone()
        current = env.tool_pose_e[:, :3].clone()
        hold = env._joint_target.clone()
        # Keep the teacher consistent on goals with multiple separated cuts.
        distance = (paths[:, :, 0] - current[:, None, :2]).square().sum(dim=2)
        selected = distance.masked_fill(~remaining_paths, torch.inf).argmin(dim=1)
        remaining_paths[ids, selected] = False
        path = paths[ids, selected]
        features = draws[ids, selected]
        depth = 0.006 + 0.010 * features[:, 6:7]
        cut_z = ground[:, None] - depth
        upper_start = torch.cat((path[:, 0], above), dim=1)
        lower_start = torch.cat((path[:, 0], cut_z), dim=1)
        lower_end = torch.cat((path[:, -1], cut_z), dim=1)
        upper_end = torch.cat((path[:, -1], above), dim=1)
        direction = path[:, 2] - path[:, 0]
        yaw = torch.atan2(
            pad_axis[:, 0] * direction[:, 1] - pad_axis[:, 1] * direction[:, 0],
            (pad_axis[:, :2] * direction).sum(dim=1),
        )
        yaw = (yaw + 0.36 * (features[:, 8] - 0.5) + math.pi / 2).remainder(math.pi) - math.pi / 2
        rotation = quat_mul(quat_from_angle_axis(yaw, vertical), home_rotation)
        for section, (begin, end, duration) in enumerate(
            (
                (current, upper_start, APPROACH),
                (upper_start, lower_start, LOWER),
                (lower_start, lower_end, PUSH),
                (lower_end, upper_end, LIFT),
            )
        ):
            for frame in range(1, duration + 1):
                u = frame / duration
                point = (
                    torch.cat((path[:, frame], cut_z), dim=1)
                    if section == 2
                    else torch.lerp(begin, end, u * u * (3.0 - 2.0 * u))
                )
                step(torch.where(active[:, None], command_joints(env, point, rotation), hold))
                if record_contacts and section == 2 and frame % 4 == 0:
                    contacts.append(
                        {
                            "control": torch.full_like(ids, tick),
                            "eligible": active & (env.soil.reaction[:, 2] > 0.002),
                            "joint_position": env.robot.data.joint_pos.torch[:, env._joint_ids].clone(),
                            "joint_velocity": env.robot.data.joint_vel.torch[:, env._joint_ids].clone(),
                            "joint_target": env._joint_target.clone(),
                            "action": env._actions.clone(),
                            "previous_pose": env.soil.previous_pose.clone(),
                            "reaction": env.soil.reaction.clone(),
                            "height": env.soil.height.clone(),
                            "surface": env.surface.clone(),
                        }
                    )
        significant = (env.surface - before).abs().mean((1, 2)) >= 0.000020
        valid_passes.logical_and_(~active | significant)
    for _ in range(SETTLE):
        previous = env.surface.clone()
        step(env._joint_target)
    target = env.surface.clone()
    change = target - flat
    valid = (
        valid_passes
        & ~done
        & ((target - previous).abs().amax((1, 2)) <= 0.0015)
        & (env._shaper_clearance(tops=env.soil.height) > 0.004)
        & (change.amax((1, 2)) >= 0.002)
        & (change.amin((1, 2)) <= -0.002)
    )
    routes = {
        "flat": flat,
        "goal": target,
        "valid": valid,
        "family": counts,
        "active_ticks": counts * PASS_TICKS + SETTLE,
        "joints": torch.stack(commands, dim=1),
        "robot_before_action": torch.stack(robot, dim=1),
        "surface_before_action": torch.stack(surfaces, dim=1),
    }
    bank = {}
    if contacts:
        frames = {key: torch.stack([record[key] for record in contacts], dim=1) for key in contacts[0]}
        missing = (target[:, None] - frames.pop("surface")).abs()
        remaining = missing.mean((2, 3)) / change.abs().mean((1, 2))[:, None].clamp_min(1.0e-6)
        eligible = frames.pop("eligible") & valid[:, None]
        eligible &= (missing.amax((2, 3)) >= 0.002) & (missing.mean((2, 3)) >= 0.000015)
        choices = []
        for low, high in ((0.0, 0.30), (0.30, 0.70), (0.70, 1.35)):
            matches = eligible & (remaining > low) & (remaining <= high)
            lane = matches.any(1).nonzero().flatten()
            distance = (remaining - 0.5 * (low + high)).abs().masked_fill(~matches, torch.inf)
            choices.append(torch.stack((lane, distance[lane].argmin(dim=1))))
        lane, frame = torch.cat(choices, dim=1)
        bank = {key: value[lane, frame] for key, value in frames.items()}
        bank.update(target=target[lane], remaining_fraction=remaining[lane, frame], lane=lane)
    return routes, bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-output", type=Path, help="Optional separate physical intermediate-state bank.")
    parser.add_argument("--count", type=int, default=2048, help="Number of candidate goals before physical checks.")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--split", choices=("train", "validation", "eval"), required=True)
    parser.add_argument("--offset", type=int, default=0, help="First case ID within the split, for sharded collection.")
    parser.add_argument("--min-passes", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--observation-stride", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.count, args.batch, args.observation_stride) < 1 or args.offset < 0:
        parser.error("Count, batch, and stride must be positive and offset must be nonnegative.")
    if not 1 <= args.min_passes <= args.max_passes <= 5:
        parser.error("Specify ordered pass counts from one to five.")
    if args.contact_output is not None and (args.split != "train" or args.contact_output == args.output):
        parser.error("Contact resets require a separate output and a training split.")

    seed = {"train": 836_107, "validation": 741_089, "eval": 973_511}[args.split]
    generator = torch.Generator().manual_seed(seed)
    # Sample a fixed number of values per case, independent of shard size or pass limit.
    design = torch.rand((args.offset + args.count, 46), generator=generator)[args.offset :]
    counts = args.min_passes + (design[:, 0] * (args.max_passes - args.min_passes + 1)).long()
    horizon_passes = max(4, args.max_passes)
    draws = design[:, 1:].reshape(-1, 5, 9)[:, :horizon_passes]
    steps = horizon_passes * PASS_TICKS + SETTLE
    batch = min(args.batch, args.count)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=batch)
    cfg.flat_state_file = str(args.flat_state.resolve())
    cfg.absolute_joint_positions = True
    cfg.observe_episode_time = False
    cfg.decimation = round(1 / (CONTROL_HZ * cfg.sim.dt))
    cfg.episode_length_s = (steps + 2) / CONTROL_HZ
    cfg.seed = seed
    with args.flat_state.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    route_arrays, bank_arrays = {}, {}
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(TASK, cfg=cfg) as game,
        torch.inference_mode(),
    ):
        env = game.unwrapped
        flat = env._initial_surface.cpu().numpy()
        bounds = (*env._bed_x, *env._bed_y, env._bed_floor_z)
        interval = env.step_dt
        for start in range(0, args.count, batch):
            size = min(args.count - start, batch)
            idx = start + torch.arange(batch).clamp_max(size - 1)
            routes, bank = collect(
                game,
                draws[idx].to(env.device),
                counts[idx].to(env.device),
                args.observation_stride,
                args.contact_output is not None,
            )
            routes["case_id"] = (args.offset + idx).to(env.device)
            keep = routes["valid"] & (torch.arange(batch, device=env.device) < size)
            for key, value in routes.items():
                route_arrays.setdefault(key, []).append(value[keep].cpu().numpy())
            if bank:
                lane = bank.pop("lane")
                bank["case_id"] = routes["case_id"][lane]
                bank["draw_seed"] = torch.full_like(lane, seed)
                for key, value in bank.items():
                    bank_arrays.setdefault(key, []).append(value[lane < size].cpu().numpy())
            print(f"Measured {start + size}/{args.count}, qualified {int(keep.sum())}/{size}", flush=True)

    routes = {key: np.concatenate(parts) for key, parts in route_arrays.items()}
    metadata = dict(flat_state_sha256=digest, control_hz=CONTROL_HZ, control_dt=interval, split=args.split)
    if not len(routes["goal"]):
        raise RuntimeError("No candidate produced a valid, settled cut and deposit.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **routes,
        **metadata,
        observation_ticks=np.arange(0, steps, args.observation_stride),
        draw_seed=seed,
    )
    if args.contact_output is not None:
        bank = {key: np.concatenate(parts) for key, parts in bank_arrays.items()}
        if not len(bank["target"]):
            raise RuntimeError("No measured contact retained unfinished work.")
        args.contact_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.contact_output, **bank, **metadata, flat_surface=flat, bed_bounds=bounds, flat_targets=routes["goal"]
        )
        print(f"Saved {len(bank['target'])} measured contact resets to {args.contact_output}", flush=True)
    by_passes = np.bincount(routes["family"], minlength=args.max_passes + 1)[1:].tolist()
    print(f"Saved {len(routes['goal'])} measured goals by pass count {by_passes} to {args.output}", flush=True)


if __name__ == "__main__":
    main()
