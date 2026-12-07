# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure attainable one-pass sand targets and their joint trajectories at native 15 Hz."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from isaaclab.app import launch_simulation
from isaaclab.utils.math import quat_box_minus, skew_symmetric_matrix

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = "IsaacContrib-Franka-SandShape-HeightField"
CONTROL_HZ = 15
HORIZON = 114
LOWER_TICK = 38
CONTACT_END = 94
LIFT_END = 105
FAMILIES = ("straight", "arc", "corner", "s_bend", "loop")
VISION_STRIDE = 4


def draw_paths(samples, family):
    """Move, rotate and size each path inside the reference tool's reachable box."""
    t = torch.linspace(0, 1, 257, device=samples.device)[None]
    x = (t - 0.5) * (0.066 + 0.064 * samples[:, 3:4])
    width = 0.019 + 0.025 * samples[:, 4:5]
    sign = torch.where(samples[:, 5:6] > 0.5, 1.0, -1.0)
    y = torch.zeros_like(x)
    y = torch.where((family == 1)[:, None], sign * width * (1 - (2 * t - 1).square()), y)
    y = torch.where((family == 2)[:, None], sign * width * (1 - (2 * t - 1).abs()), y)
    y = torch.where((family == 3)[:, None], sign * width * torch.sin(2 * math.pi * t), y)
    angle = 2 * math.pi * t
    radius = 0.034 + 0.013 * samples[:, 3:4]
    x = torch.where((family == 4)[:, None], radius * angle.cos(), x)
    y = torch.where((family == 4)[:, None], sign * radius * (0.78 + 0.22 * samples[:, 4:5]) * angle.sin(), y)
    heading = ((samples[:, 2:3] * 2) - 1) * math.pi
    xy = torch.stack((heading.cos() * x - heading.sin() * y, heading.sin() * x + heading.cos() * y), dim=-1)
    lo, hi = xy.amin(1), xy.amax(1)
    workspace_lo = xy.new_tensor((0.39, -0.15))
    workspace_hi = xy.new_tensor((0.63, 0.15))
    offset = workspace_lo - lo + samples[:, :2] * (workspace_hi - workspace_lo + lo - hi)
    return xy + offset[:, None]


def targets(env, samples, family, path_generator):
    """Plan positions for the generated pass with a free-space approach and a final lift."""
    pose = env.tool_pose_e.clone()
    bounds = path_generator(samples, family)
    ground = env.surface.flatten(1).median(1).values
    z_at_cut = ground - (0.005 + 0.012 * samples[:, 6])
    z_above = ground + 0.052
    xy = bounds[:, 0]
    start = torch.cat((xy, z_at_cut[:, None]), dim=1)
    above_start = torch.cat((xy, z_above[:, None]), dim=1)
    end = torch.cat((bounds[:, -1], z_at_cut[:, None]), dim=1)
    above_end = torch.cat((bounds[:, -1], z_above[:, None]), dim=1)
    contact = torch.cat((bounds, z_at_cut[:, None, None].expand((-1, bounds.shape[1], -1))), dim=2)
    commands = []
    for tick in range(1, HORIZON + 1):
        if tick <= 20:
            start_tick, end_tick, a, b = 0, 20, pose[:, :3], above_start
        elif tick <= LOWER_TICK:
            start_tick, end_tick, a, b = 20, LOWER_TICK, above_start, start
        elif tick <= CONTACT_END:
            fraction = (tick - LOWER_TICK) / (CONTACT_END - LOWER_TICK)
            index = min(round(fraction * (contact.shape[1] - 1)), contact.shape[1] - 1)
            commands.append(contact[:, index])
            continue
        elif tick <= LIFT_END:
            start_tick, end_tick, a, b = CONTACT_END, LIFT_END, end, above_end
        else:
            commands.append(above_end)
            continue
        t = (tick - start_tick) / (end_tick - start_tick)
        commands.append(torch.lerp(a, b, t * t * (3 - 2 * t)))
    return pose[:, 3:], torch.stack(commands, dim=1)


def command_joints(env, desired, rotation):
    """Apply damped waypoint tracking for the data collection robot."""
    pose = env.tool_pose_e
    jac = env.robot.data.body_link_jacobian_w.torch[:, env._flange_id - 1, :, env._joint_ids]
    flange = env.robot.data.body_link_pose_w.torch[:, env._flange_id, :3] - env.scene.env_origins
    point_jacobian = jac[:, :3] - skew_symmetric_matrix(pose[:, :3] - flange) @ jac[:, 3:]
    jac = torch.cat((point_jacobian, jac[:, 3:]), 1)
    error = 0.55 * torch.cat((desired - pose[:, :3], quat_box_minus(rotation, pose[:, 3:])), -1)
    damping = torch.eye(6, device=env.device) * 0.003
    delta = (jac.mT @ torch.linalg.solve_ex(jac @ jac.mT + damping, error[..., None]).result).squeeze(-1)
    return env.robot.data.joint_pos.torch[:, env._joint_ids] + delta


def prepare_variable_start(game, samples, family, variation):
    """Establish an independent arm reset and physically brush the bed before the teacher starts."""
    env = game.unwrapped
    original = env.tool_pose_e.clone()
    final = original[:, :3].clone()
    final[:, :2] += (variation[:, :2] - 0.5) * 0.16
    final[:, 2] += (variation[:, 2] - 0.5) * 0.04
    for tick in range(1, 25):
        t = min(tick / 18, 1.0)
        waypoint = torch.lerp(original[:, :3], final, t * t * (3 - 2 * t))
        _, _, terminated, timeout, _ = game.step(command_joints(env, waypoint, original[:, 3:]))
        if (terminated | timeout).any():
            raise RuntimeError("Arm setup ended before settling at its independent randomized start.")

    soil = env.soil
    old_pose, old_force = soil.previous_pose.clone(), soil.reaction.clone()
    volume = soil.height.double().sum((1, 2))
    paths = draw_paths(samples, family)
    case = torch.arange(len(samples), device=env.device)
    center = paths[case, (variation[:, 3] * (paths.shape[1] - 1)).long()]
    center += (variation[:, 4:6] - 0.5) * 0.065
    angle = 2 * math.pi * variation[:, 6]
    direction = torch.stack((angle.cos(), angle.sin()), 1)
    above = soil.height.amax((1, 2)) + 0.033
    cut_z = soil.height.flatten(1).median(1).values - (0.006 + 0.017 * variation[:, 7])
    pose = torch.zeros_like(old_pose)
    pose[:, :2] = center - 0.027 * direction
    pose[:, 2] = above
    pose[:, 6] = 1
    soil.previous_pose.copy_(pose)
    native_pose = wp.from_torch(pose)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device))):
        for tick in range(1, 89):
            u = min(max((tick - 16) / 32, 0.0), 1.0)
            fraction = min(tick / 16, 1.0, max((64 - tick) / 16, 0.0))
            pose[:, :2] = center + (u - 0.5) * 0.054 * direction
            pose[:, 2] = torch.lerp(above, cut_z, fraction)
            soil.step(native_pose)
    soil.previous_pose.copy_(old_pose)
    soil.reaction.copy_(old_force)
    h, w = env.cfg.heightmap_shape
    env.surface.copy_(soil.height.view(env.num_envs, h, 2, w, 2).mean((2, 4)) + env._bed_floor_z)
    env._previous_surface.copy_(env.surface)
    env.episode_length_buf.zero_()
    torch.testing.assert_close(soil.height.double().sum((1, 2)), volume, rtol=2e-6, atol=0.0)


def collect(game, samples, family, variation=None, vision_stride=VISION_STRIDE, *, path_generator=draw_paths):
    env = game.unwrapped
    game.reset()
    flat = env.surface.clone()
    env.shape_task.reset_target(torch.arange(env.num_envs, device=env.device), flat, flat + 0.1)
    extras = {}
    if variation is not None:
        prepare_variable_start(game, samples, family, variation)
        extras.update(
            initial_surface=env.surface.clone(),
            initial_fine_height=env.soil.height.clone(),
            initial_reaction=env.soil.reaction.clone(),
            initial_previous_pose=env.soil.previous_pose.clone(),
            initial_joint_position=env.robot.data.joint_pos.torch[:, env._joint_ids].clone(),
            initial_joint_velocity=env.robot.data.joint_vel.torch[:, env._joint_ids].clone(),
            initial_action=env._actions.clone(),
        )
    rotation, desired = targets(env, samples, family, path_generator)
    start_pose = env.tool_pose_e.clone()
    home = env._joint_target.clone()
    tool, joints, force, clearance = [], [], [], []
    observations, fine_surfaces = [], []
    ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for tick, waypoint in enumerate(desired.unbind(dim=1), 1):
        if variation is not None:
            if (tick - 1) % vision_stride == 0:
                observations.append(env._get_observations()["policy"].clone())
                fine_surfaces.append(env.surface.clone())
            if 28 < tick < LIFT_END:
                # Vary engagement depth in response to the patch of sand the tool will traverse.
                distance = (env._cells[None] - waypoint[:, None, None, :2]).square().sum(3).flatten(1)
                nearest = distance.argmin(dim=1)
                batch = torch.arange(env.num_envs, device=env.device)
                delta = (env.surface - flat).flatten(1)[batch, nearest].clamp(-0.015, 0.015)
                nudge = 0.65 * min((tick - 28) / 10, max((LIFT_END - tick) / 8, 0.0), 1.0)
                waypoint[:, 2] += nudge * delta
        action = command_joints(env, waypoint, rotation)
        _, _, terminated, timeout, _ = game.step(action)
        ended |= terminated | timeout
        joints.append(env._joint_target.clone())
        tool.append(env.tool_pose_e[:, :3].clone())
        force.append(env.soil.reaction[:, 2].clone())
        clearance.append(env._shaper_clearance(tops=env.soil.height).clone())
        if tick == (LOWER_TICK + CONTACT_END) // 2:
            intermediate = env.surface.clone()
        if tick == HORIZON - 1:
            previous = env.surface.clone()
    measured = env.surface.clone()
    force, clearance = torch.stack(force, dim=1), torch.stack(clearance, dim=1)
    settle_mm = (measured - previous).abs().amax((1, 2)) * 1000
    change = (measured - flat) * 1000
    if variation is not None:
        view = torch.stack(observations, dim=1)
        k = int(math.prod(env.cfg.heightmap_shape))
        extras["robot_before_action"] = view[:, :, :28].contiguous()
        extras["visible_height_before_action"] = view[:, :, 28 : 28 + k].unflatten(2, env.cfg.heightmap_shape)
        extras["visibility_before_action"] = view[:, :, 28 + 2 * k :].unflatten(2, env.cfg.heightmap_shape).bool()
        extras["surface_before_action"] = torch.stack(fine_surfaces, dim=1)
        change = (measured - extras["initial_surface"]) * 1000
    valid = (
        ~ended
        & (settle_mm <= 1.5)
        & (clearance[:, -1] > 0.004)
        & (change.amax((1, 2)) >= 2)
        & (change.amin((1, 2)) <= -2)
    )
    return {
        **extras,
        "flat": flat,
        "first": intermediate,
        "goal": measured,
        "valid": valid,
        "joints": torch.stack(joints, dim=1),
        "measured_tool": torch.stack(tool, dim=1),
        "tool_goals": desired,
        "initial_tool_pose": start_pose,
        "initial_joint_target": home,
        "settle_mm": settle_mm,
        "normal_force": force,
        "tool_clearance": clearance,
        "source_xy": desired[:, LOWER_TICK, :2],
        "family": family,
    }


def main(seed_offset=0, train_families=3, *, path_generator=draw_paths, family_names=FAMILIES, argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flat-state", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=1536)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--split", choices=("train", "validation", "test", "ood"), required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed-offset", type=int, default=0, help="Generate an independent set in the selected split.")
    p.add_argument(
        "--initial-variation", action="store_true", help="Use perturbed beds and independent initial tool poses."
    )
    p.add_argument("--vision-stride", type=int, default=VISION_STRIDE)
    args = p.parse_args(argv)
    if min(args.count, args.batch, args.vision_stride) < 1:
        p.error("Positive count, batch, and readout stride required")
    seed = {"train": 982791, "validation": 329791, "test": 467231, "ood": 953131}[args.split]
    seed += seed_offset + args.seed_offset
    if not 0 <= seed < 2**31:
        p.error("The resulting Sobol seed must be between zero and 2^31 − 1.")
    rows = torch.quasirandom.SobolEngine(7, scramble=True, seed=seed).draw(args.count).to(args.device)
    indices = torch.arange(args.count, device=args.device)
    labels = indices % 2 + 3 if args.split == "ood" else indices % train_families
    n = min(args.batch, args.count)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=n)
    cfg.flat_state_file = str(args.flat_state)
    cfg.absolute_joint_positions = True
    cfg.decimation = round(1.0 / (cfg.sim.dt * CONTROL_HZ))
    cfg.seed = seed
    cfg.episode_length_s = (HORIZON + 5) / CONTROL_HZ
    variant = None
    if args.initial_variation:
        cfg.overhead_camera_position = (0.51, 0.0, 0.85)
        variant = torch.quasirandom.SobolEngine(8, scramble=True, seed=seed + 17).draw(args.count).to(args.device)
    output = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(TASK, cfg=cfg) as game,
        torch.inference_mode(),
    ):
        for start in range(0, args.count, n):
            select = (start + torch.arange(n, device=args.device)).clamp_max(args.count - 1)
            take = min(n, args.count - start)
            result = collect(
                game,
                rows[select],
                labels[select],
                None if variant is None else variant[select],
                vision_stride=args.vision_stride,
                path_generator=path_generator,
            )
            for key, value in result.items():
                output.setdefault(key, []).append(value[:take].cpu().numpy())
            print(
                f"{args.split} {start + take}/{args.count} processed, {int(result['valid'][:take].sum())}/{take} valid",
                flush=True,
            )
    arrays = {key: np.concatenate(value) for key, value in output.items()}
    with args.flat_state.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    np.savez_compressed(
        args.output,
        **arrays,
        case_id=np.arange(args.count),
        draw_seed=seed,
        flat_state_sha256=sha,
        control_hz=CONTROL_HZ,
        sample=rows.cpu().numpy(),
        family_names=family_names,
        lower_tick=LOWER_TICK,
        contact_end_tick=CONTACT_END,
        split=args.split,
        vision_stride=args.vision_stride if args.initial_variation else 0,
        sensor_datum_m=cfg.scene.trays.spawn.sand_top_z,
        start_variation=variant.cpu().numpy() if args.initial_variation else np.empty((0, 8)),
    )
    receipt = {
        "cases": args.count,
        "valid": int(arrays["valid"].sum()),
        "split": args.split,
        "seed": seed,
        "control_hz": CONTROL_HZ,
        "horizon": HORIZON,
        "initial_variation": args.initial_variation,
        "vision_stride": args.vision_stride if args.initial_variation else 0,
        "per_family": {
            name: {
                "generated": int((arrays["family"] == k).sum()),
                "valid": int((arrays["valid"] & (arrays["family"] == k)).sum()),
            }
            for k, name in enumerate(family_names)
        },
        "flat_state_sha256": sha,
    }
    args.output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
