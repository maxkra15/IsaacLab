# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record goal-independent joint exploration and label its achieved soil surfaces."""

import argparse
import hashlib
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from collect_single_pass import CONTROL_HZ, TASK, command_joints

from isaaclab.app import launch_simulation
from isaaclab.utils.math import quat_from_angle_axis, quat_mul, skew_symmetric_matrix

from isaaclab_tasks.contrib.franka_sand_shaping.surface_goals import cut_goal_statistics, surface_cut_mask
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

APPROACH, LOWER, EXPLORE, LIFT, SETTLE = 24, 12, 28, 12, 8
HORIZON = APPROACH + LOWER + EXPLORE + LIFT + SETTLE
ROBOT_FEATURES = 29
CONTACT_FORCE = 0.002
MIN_CHANGE = 0.001


def joint_directions(env):
    """Convert six small physical twists into directions at the exploration start."""
    pose = env.tool_pose_e
    flange = env.robot.data.body_link_pose_w.torch[:, env._flange_id, :3] - env.scene.env_origins
    jac = env.robot.data.body_link_jacobian_w.torch[:, env._flange_id - 1, :, env._joint_ids]
    point_jac = torch.cat((jac[:, :3] - skew_symmetric_matrix(pose[:, :3] - flange) @ jac[:, 3:], jac[:, 3:]), 1)
    damping = torch.eye(6, device=env.device) * 0.001
    return torch.linalg.solve_ex(point_jac @ point_jac.mT + damping, point_jac).result.mT


def snapshot(env):
    """Copy the measurements needed to restore a physical start."""
    return {
        "joint_position": env.robot.data.joint_pos.torch[:, env._joint_ids].clone(),
        "joint_velocity": env.robot.data.joint_vel.torch[:, env._joint_ids].clone(),
        "joint_target": env._joint_target.clone(),
        "action": env._actions.clone(),
        "previous_pose": env.soil.previous_pose.clone(),
        "reaction": env.soil.reaction.clone(),
        "height": env.soil.height.clone(),
    }


def collect(game, draws, noise, stride, record_bank, stage_checkpoints=0):
    """Advance independent exploratory controls and measure the resulting target."""
    env = game.unwrapped
    game.reset()
    flat = env.surface.clone()
    ids = torch.arange(env.num_envs, device=env.device)
    # Suppress early success while collecting; the actor receives no map.
    env.shape_task.reset_target(ids, flat, flat + 0.10)
    bed_z = flat.flatten(1).median(1).values
    home = env.tool_pose_e.clone()
    vertical = flat.new_tensor((0, 0, 1)).expand(env.num_envs, -1)
    yaw = (draws[:, 2] - 0.5) * 1.8
    rotation = quat_mul(quat_from_angle_axis(yaw, vertical), home[:, 3:])
    start_xy = draws[:, :2] * flat.new_tensor((0.18, 0.20)) + flat.new_tensor((0.412, -0.10))
    above_start = torch.cat((start_xy, bed_z[:, None] + 0.052), dim=1)
    near_start = torch.cat((start_xy, bed_z[:, None] + 0.004 + 0.003 * draws[:, 3:4]), dim=1)
    terminated = torch.zeros_like(ids, dtype=torch.bool)
    commands, deltas, robots, surfaces = [], [], [], []
    contacts, contact_surfaces, contact_ticks = [], [], []

    def step(command):
        if len(commands) % stride == 0:
            robots.append(env._get_observations()["policy"][:, :ROBOT_FEATURES].clone())
            surfaces.append(env.surface.to(torch.float16))
        before = env._joint_target.clone()
        _, _, done, timeout, _ = game.step(command)
        terminated.logical_or_(done | timeout)
        commands.append(env._joint_target.clone())
        deltas.append((env._joint_target - before) / env.cfg.joint_position_step)

    def interpolate(begin, end, orientation, count):
        for frame in range(1, count + 1):
            u = frame / count
            point = torch.lerp(begin, end, u * u * (3.0 - 2.0 * u))
            step(command_joints(env, point, orientation))

    interpolate(home[:, :3], above_start, rotation, APPROACH)
    interpolate(above_start, near_start, rotation, LOWER)
    near_clearance = env._shaper_clearance(tops=env.soil.height)
    near_ok = (near_clearance >= 0.001) & (near_clearance <= 0.019) & (env.soil.reaction[:, 2] <= CONTACT_FORCE)
    near = snapshot(env) if record_bank else None
    near_surface = env.surface.clone()
    inverse = joint_directions(env)
    depth = 0.006 + 0.010 * draws[:, 4]
    heading = 2.0 * math.pi * draws[:, 5]
    speed = 0.0020 + 0.0026 * draws[:, 6]
    turn = 2.4 * (draws[:, 7] - 0.5)
    yaw_rate = 0.060 * (draws[:, 8] - 0.5)
    contact_seen = torch.zeros_like(terminated)
    for frame in range(EXPLORE):
        phase = frame / (EXPLORE - 1)
        theta = heading + turn * (phase - 0.5)
        twist = flat.new_zeros((env.num_envs, 6))
        twist[:, 0] = speed * theta.cos()
        twist[:, 1] = speed * theta.sin()
        # Stay close to the bed while the random joint motion explores contact.
        # This correction uses arm height and the original bed level only.
        descent = min((frame + 1) / 7.0, 1.0)
        approach_z = torch.lerp(near_start[:, 2], bed_z - depth, descent)
        twist[:, 2] = (0.35 * (approach_z - env.tool_pose_e[:, 2])).clamp(-0.004, 0.004)
        twist[:, 5] = yaw_rate
        knot = min(int(phase * 3), 2)
        perturbation = torch.lerp(noise[:, knot], noise[:, knot + 1], phase * 3 - knot)
        delta = (inverse @ twist[..., None]).squeeze(-1) + perturbation
        step(env._joint_target + delta.clamp(-0.065, 0.065))
        contact_seen.logical_or_(env.soil.reaction[:, 2] > CONTACT_FORCE)
        if stage_checkpoints or (frame + 1) % 3 == 0 or (record_bank and frame >= EXPLORE - 5):
            contacts.append(snapshot(env) if record_bank else env.soil.reaction[:, 2].clone())
            contact_surfaces.append(env.surface.clone())
            contact_ticks.append(len(commands))

    end = env.tool_pose_e.clone()
    before_lift = env.surface.clone()
    above_end = torch.cat((end[:, :2], bed_z[:, None] + 0.057), dim=1)
    interpolate(end[:, :3], above_end, end[:, 3:], LIFT)
    for _ in range(SETTLE):
        previous = env.surface.clone()
        step(env._joint_target)

    target = env.surface.clone()
    change = target - near_surface
    cut = (-change).clamp_min(0.0)
    deposit = change.clamp_min(0.0)
    cell_area = (env._bed_x[1] - env._bed_x[0]) * (env._bed_y[1] - env._bed_y[0]) / math.prod(change.shape[1:])
    cut_volume = cut.sum((1, 2)) * cell_area
    deposit_volume = deposit.sum((1, 2)) * cell_area
    moved_cells = (change.abs() >= MIN_CHANGE).sum((1, 2))
    intermediate = torch.stack(contact_surfaces, dim=1)
    remaining = (target[:, None] - intermediate).abs()
    remaining_mae = remaining.mean((2, 3))
    remaining_fraction = remaining_mae / change.abs().mean((1, 2))[:, None].clamp_min(1.0e-6)
    contact_force = torch.stack([item["reaction"][:, 2] if record_bank else item for item in contacts], dim=1)
    eligible = (
        (contact_force > CONTACT_FORCE)
        & (remaining.amax((2, 3)) >= 0.002)
        & (remaining_mae >= 0.000015)
        & (remaining_fraction <= 1.35)
    )
    ticks = ids.new_tensor(contact_ticks)
    middle = eligible
    if not stage_checkpoints:
        middle = middle & ((ticks - APPROACH - LOWER) % 3 == 0)
    valid = (
        ~terminated
        & near_ok
        & contact_seen
        & middle.any(1)
        & (moved_cells >= 6)
        & (cut.amax((1, 2)) >= 0.002)
        & (deposit.amax((1, 2)) >= 0.002)
        & ((cut_volume - deposit_volume).abs() <= 0.05 * (cut_volume + deposit_volume))
        & ((target - previous).abs().amax((1, 2)) <= 0.0015)
        & (env._shaper_clearance(tops=env.soil.height) > 0.004)
    )
    routes = {
        "flat": flat,
        "goal": target,
        "valid": valid,
        "family": torch.ones_like(ids),
        "active_ticks": torch.full_like(ids, HORIZON),
        "joints": torch.stack(commands, dim=1),
        "joint_action": torch.stack(deltas, dim=1),
        "robot_before_action": torch.stack(robots, dim=1),
        "surface_before_action": torch.stack(surfaces, dim=1),
        "cut_volume_m3": cut_volume,
        "deposit_volume_m3": deposit_volume,
        "moved_cells": moved_cells,
    }
    bank = {}
    if stage_checkpoints:
        bank = staged_resets(
            flat,
            target,
            near,
            near_surface,
            before_lift,
            end,
            contacts,
            intermediate,
            ticks,
            valid,
            cell_area,
            stage_checkpoints,
        )
    elif record_bank:
        # Keep an approach and a mid-stroke state, then add a later contact
        # when the remaining exploration advanced the goal before any lift.
        lane = valid.nonzero().flatten()
        mid_frame = (remaining_fraction - 0.45).abs().masked_fill(~middle, torch.inf)[lane].argmin(1)
        contact_poses = torch.stack([row["previous_pose"] for row in contacts], dim=1)
        travel = (end[:, None, :2] - contact_poses[..., :2]).norm(dim=2)
        pre_lift_mae = (target - before_lift).abs().mean((1, 2))
        late = (
            eligible
            & (remaining_fraction >= 0.10)
            & (remaining_fraction <= 0.30)
            & (travel >= 0.006)
            & (pre_lift_mae[:, None] <= 0.75 * remaining_mae)
        )
        late[lane, mid_frame] = False
        late_lane = (valid & late.any(1)).nonzero().flatten()
        late_frame = (remaining_fraction - 0.20).abs().masked_fill(~late, torch.inf)[late_lane].argmin(1)
        contact_lanes = torch.cat((lane, late_lane))
        contact_frames = torch.cat((mid_frame, late_frame))
        source_lanes = torch.cat((lane, contact_lanes))
        bank = {
            key: torch.cat(
                (
                    value[lane],
                    torch.stack([row[key] for row in contacts], dim=1)[contact_lanes, contact_frames],
                )
            )
            for key, value in near.items()
        }
        bank.update(
            target=target[source_lanes],
            current_surface=torch.cat((near_surface[lane], intermediate[contact_lanes, contact_frames])),
            soil_volume_m3=bank["height"].sum((1, 2)) * (cell_area / 4.0),
            near_completion=torch.arange(len(source_lanes), device=env.device) >= 2 * len(lane),
            lane=source_lanes,
            reset_kind=torch.cat((torch.zeros_like(lane), torch.ones_like(contact_lanes))).to(torch.uint8),
            control=torch.cat((torch.full_like(lane, APPROACH + LOWER), ticks[contact_frames])),
            remaining_fraction=torch.cat(
                (
                    torch.ones_like(lane, dtype=flat.dtype),
                    remaining_fraction[contact_lanes, contact_frames],
                )
            ),
        )
    return routes, bank


def staged_resets(
    flat,
    target,
    near,
    near_surface,
    before_lift,
    end,
    contacts,
    intermediate,
    ticks,
    valid,
    cell_area,
    checkpoints,
):
    """Select reset phases by the fraction of the original requested cut volume still in error."""
    cut_mask = surface_cut_mask(flat, target)
    requested = ((flat - target) * cut_mask).sum((1, 2)).clamp_min(1.0e-8)
    residual = ((target[:, None] - intermediate).abs() * cut_mask[:, None]).sum((2, 3)) / requested[:, None]
    contact_force = torch.stack([item["reaction"][:, 2] for item in contacts], dim=1)
    ids = torch.arange(len(flat), device=flat.device)
    _, endpoint_ok = cut_goal_statistics(flat, target, target, cut_mask)
    _, near_done = cut_goal_statistics(flat, target, near_surface, cut_mask)
    valid = valid & endpoint_ok & ~near_done
    lane = valid.nonzero().flatten()
    approach = torch.stack((lane, torch.full_like(lane, -1), torch.zeros_like(lane)), 1)
    candidate_parts = [approach]
    contact_poses = torch.stack([row["previous_pose"] for row in contacts], dim=1)
    travel = (end[:, None, :2] - contact_poses[..., :2]).norm(dim=2)
    approach_residual = ((target - near_surface).abs() * cut_mask).sum((1, 2)) / requested
    pre_lift_residual = ((target - before_lift).abs() * cut_mask).sum((1, 2)) / requested
    eligible = (
        valid[:, None]
        & (contact_force > CONTACT_FORCE)
        & (travel >= 0.007)
        & (pre_lift_residual[:, None] <= residual - 0.12)
        & (residual <= approach_residual[:, None] - 0.025)
    )
    # The success threshold is 0.45 of the original requested cut volume.
    for stage, lower, upper in ((1, 0.84, 1.04), (2, 0.67, 0.84), (3, 0.455, 0.67)):
        bins = (residual >= lower) & (residual < upper) & eligible
        error = (residual - (lower + upper) / 2).abs().masked_fill(~bins, torch.inf)
        for frame in error.argsort(1)[:, :checkpoints].T:
            selected = (bins[ids, frame]).nonzero().flatten()
            candidate_parts.append(torch.stack((selected, frame[selected], torch.full_like(selected, stage)), 1))
    selected = torch.cat(candidate_parts)
    source_lanes, frames, stages = selected.T
    contact_lanes, contact_frames = source_lanes[len(lane) :], frames[len(lane) :]
    bank = {
        key: torch.cat((value[lane], torch.stack([row[key] for row in contacts], dim=1)[contact_lanes, contact_frames]))
        for key, value in near.items()
    }
    bank.update(
        target=target[source_lanes],
        goal_initial_surface=flat[source_lanes],
        current_surface=torch.cat((near_surface[lane], intermediate[contact_lanes, contact_frames])),
        soil_volume_m3=bank["height"].sum((1, 2)) * (cell_area / 4.0),
        near_completion=stages == 3,
        reset_kind=(stages != 0).to(torch.uint8),
        reset_stage=stages.to(torch.uint8),
        lane=source_lanes,
        control=torch.cat((torch.full_like(lane, APPROACH + LOWER), ticks[contact_frames])),
        remaining_fraction=torch.cat((approach_residual[lane], residual[contact_lanes, contact_frames])),
    )
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-output", type=Path)
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--split", choices=("train", "validation", "eval"), required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--observation-stride", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--stage-checkpoints",
        type=int,
        default=0,
        help="Enable staged excavation resets and keep up to this many contact waypoints per trajectory and stage.",
    )
    args = parser.parse_args()
    if min(args.count, args.batch, args.observation_stride) < 1 or args.offset < 0:
        parser.error("Count, batch and stride must be positive and offset must be nonnegative.")
    if args.contact_output is not None and args.contact_output == args.output:
        parser.error("Contact resets require a separate output.")

    if args.stage_checkpoints < 0 or (args.stage_checkpoints and args.contact_output is None):
        parser.error("Staged waypoints require a nonnegative count and an explicit --contact-output.")
    if args.stage_checkpoints and args.split != "train" and (args.offset % 2 or args.count % 2):
        parser.error("Paired staged draws require an even offset and count.")
    seed = {"train": 416_363, "validation": 957_287, "eval": 661_693}[args.split]
    if args.stage_checkpoints:
        generator = torch.quasirandom.SobolEngine(37, scramble=True, seed=seed)
        if args.offset:
            generator.fast_forward(args.offset)
        design = generator.draw(args.count)
    else:
        generator = torch.Generator().manual_seed(seed)
        design = torch.rand((args.count + args.offset, 37), generator=generator)
    if args.split != "train":
        # Matched pairs share physical approach and start. Their interaction
        # and the resulting target surfaces are independently sampled.
        design[1::2, :4] = design[0 : 2 * len(design[1::2]) : 2, :4].clone()
    if not args.stage_checkpoints:
        design = design[args.offset :]
    draws = design[:, :9]
    noise = (design[:, 9:].reshape(-1, 4, 7) - 0.5) * 0.010
    batch = min(args.batch, args.count)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=batch)
    cfg.flat_state_file = str(args.flat_state.resolve())
    cfg.absolute_joint_positions = True
    cfg.observe_episode_time = False
    if args.stage_checkpoints:
        cfg.compute_final_obs = False
    cfg.decimation = round(1 / (CONTROL_HZ * cfg.sim.dt))
    cfg.episode_length_s = (HORIZON + 2) / CONTROL_HZ
    cfg.seed = seed
    with args.flat_state.open("rb") as stream:
        flat_sha = hashlib.file_digest(stream, "sha256").hexdigest()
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
            indices = start + torch.arange(batch).clamp_max(size - 1)
            routes, bank = collect(
                game,
                draws[indices].to(env.device),
                noise[indices].to(env.device),
                args.observation_stride,
                args.contact_output is not None,
                args.stage_checkpoints,
            )
            routes["case_id"] = (args.offset + indices).to(env.device)
            if args.split != "train":
                routes["pair_id"] = routes["case_id"] // 2
            keep = routes["valid"] & (torch.arange(batch, device=env.device) < size)
            for key, value in routes.items():
                route_arrays.setdefault(key, []).append(value[keep].cpu().numpy())
            if bank:
                lane = bank.pop("lane")
                bank["case_id"] = routes["case_id"][lane]
                bank["draw_seed"] = torch.full_like(lane, seed)
                for key, value in bank.items():
                    bank_arrays.setdefault(key, []).append(value[lane < size].cpu().numpy())
            stages = ""
            if args.stage_checkpoints and bank:
                totals = np.bincount(bank["reset_stage"][lane < size].cpu().numpy(), minlength=4)
                stages = f", stages {totals}"
            print(f"Measured {start + size}/{args.count}, qualified {int(keep.sum())}/{size}{stages}", flush=True)

    routes = {key: np.concatenate(parts) for key, parts in route_arrays.items()}
    if not len(routes["goal"]):
        raise RuntimeError("No exploration rollout produced a qualified hindsight goal.")
    metadata = dict(flat_state_sha256=flat_sha, control_hz=CONTROL_HZ, control_dt=interval, split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **routes,
        **metadata,
        observation_ticks=np.arange(0, HORIZON, args.observation_stride),
        draw_seed=seed,
    )
    if args.contact_output is not None:
        bank = {key: np.concatenate(parts) for key, parts in bank_arrays.items()}
        args.contact_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.contact_output, **bank, **metadata, flat_surface=flat, bed_bounds=bounds)
        print(f"Saved {len(bank['target'])} measured near/contact resets to {args.contact_output}", flush=True)
    print(f"Saved {len(routes['goal'])} achieved goals to {args.output}", flush=True)


if __name__ == "__main__":
    main()
