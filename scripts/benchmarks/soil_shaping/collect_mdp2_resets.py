# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect and qualify physically reachable soil teacher resets and joint demonstrations."""

import argparse
import hashlib
import math
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import numpy as np
import torch
import warp as wp
from collect_single_pass import TASK, command_joints
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.height_field import _capsule_bottom
from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import SHAPER_PAD_LENGTH, SHAPER_PAD_RADIUS
from isaaclab_tasks.contrib.franka_sand_shaping.surface_goals import settled_surface_success
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

_CONTROL_HZ = 30
_TEACHER = "Isaac-Franka-Soil-Manipulation-HeightField-MDP2"
_STATE_FIELDS = ("joint_pos", "joint_vel", "joint_pos_target", "height", "target")


@wp.kernel(enable_backward=False)
def _capsule_gap(
    height: wp.array3d[float],
    tip: wp.array2d[float],
    limits: wp.vec4,
    floor: float,
    radius: float,
    half_length: float,
    margin: wp.array[float],
):
    world, row, column = wp.tid()
    x = wp.lerp(limits[0], limits[1], (float(column) + 0.5) / float(height.shape[2]))
    y = wp.lerp(limits[2], limits[3], (float(row) + 0.5) / float(height.shape[1]))
    rotation = wp.quat(tip[world, 3], tip[world, 4], tip[world, 5], tip[world, 6])
    center = wp.vec3(tip[world, 0], tip[world, 1], tip[world, 2] - floor)
    center += wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, radius))
    axis = wp.quat_rotate(rotation, wp.vec3(0.0, half_length, 0.0))
    bottom = _capsule_bottom(wp.vec2(x, y), center, axis, radius)
    if bottom < 100.0:
        wp.atomic_min(margin, world, wp.max(bottom, 0.0) - height[world, row, column])


def collect(game, samples, *, shared_hover=None, vary_start=False, pattern=0):
    """Save physical states along each path and pair them with its reached, settled surface."""
    short_flat = shared_hover is not None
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
    second_length = 0.025 + 0.042 * samples[:, 5:6]
    split = center + 0.012 * normal
    start = split - first_length * axis
    end = split + second_length * axis + bend * normal
    depth = 0.009 + 0.010 * samples[:, 6:7]
    ended = torch.zeros(len(samples), dtype=torch.bool, device=env.device)
    tape, snapshots = [], []
    arm = env.robot
    targets = arm.actuators.target_command.position.torch

    def pose(xy, z):
        return torch.cat((xy, z), dim=1)

    def step(waypoint):
        _, _, done, timeout, _ = game.step(command_joints(env, waypoint, rotation))
        ended.logical_or_(done | timeout)
        tape.append(targets.clone())

    def snapshot(stage):
        gap = torch.full((env.num_envs,), 100.0, device=env.device)
        tool_pose = env.tool_pose_e.contiguous()
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device))):
            wp.launch(
                _capsule_gap,
                env.soil.height.shape,
                [
                    wp.from_torch(env.soil.height),
                    wp.from_torch(tool_pose),
                    wp.vec4(*env._bed_x, *env._bed_y),
                    env._bed_floor_z,
                    SHAPER_PAD_RADIUS,
                    SHAPER_PAD_LENGTH / 2,
                    wp.from_torch(gap),
                ],
                device=env.device,
            )
        snapshots.append(
            (
                stage,
                len(tape),
                env.surface.clone(),
                dict(
                    joint_pos=arm.data.joint_pos.torch.clone(),
                    joint_vel=arm.data.joint_vel.torch.clone(),
                    joint_pos_target=targets.clone(),
                    height=env.soil.height.clone(),
                    contact_gap_m=gap,
                ),
            )
        )

    def move(initial, final, steps, *, record_late=False):
        for tick in range(1, steps + 1):
            fraction = tick / steps
            step(torch.lerp(initial, final, fraction * fraction * (3.0 - 2.0 * fraction)))
            if record_late and tick % 2 == 0:
                snapshot(2)

    if short_flat:
        hover = pose(home[:, :2], ground + 0.008)
        move(home[:, :3], hover, 18)
        move(hover, hover, 10)
        # Share the same physical hover across every direction. Preserve the native
        # joint position target and use a stationary arm at the resulting pose.
        if not shared_hover:
            shared_hover["position"] = arm.data.joint_pos.torch[:1].clone()
            shared_hover["target"] = targets[:1].clone()
        q = shared_hover["position"].expand_as(arm.data.joint_pos.torch).contiguous()
        qd = torch.zeros_like(q)
        commanded = shared_hover["target"].expand_as(targets).contiguous()
        approach = hover
        if vary_start:
            # Each opposed pair shares a stationary pose. Sample both endpoints
            # and the reach between them, then qualify the trajectory in MDP2.
            rest = arm.data.default_joint_pos.torch
            fraction = (2 * samples[:, :1] - 0.5).clamp(0.0, 1.0)
            q = torch.lerp(rest, q, fraction)
            commanded = torch.lerp(rest, commanded, fraction)
            approach = torch.lerp(home[:, :3], hover, fraction)
        arm.write_joint_position_to_sim_index(position=q, env_ids=worlds)
        arm.write_joint_velocity_to_sim_index(velocity=qd, env_ids=worlds)
        arm.actuators.target_command.set_position_index(value=commanded, env_ids=worlds)
        env._joint_target.copy_(commanded)
        env.soil.previous_pose.copy_(env.tool_pose_e)
        env.soil.previous_pose[:, 2] -= env._bed_floor_z
        intact = (env.surface - flat).abs().amax((1, 2)) < 0.00005
        snapshot(0)

        # Pair targets at an identical physical start. For two cuts, both
        # demonstrations also share the entire first cut and change only the second.
        def cut(approach, xy, heading, length, *, translate=False):
            if translate:
                above = pose(xy, ground + 0.020)
                move(approach, above, 15)
                approach = above
            entry = pose(xy, ground - (0.007 + 0.009 * samples[:, 6:7]))
            end = pose(xy + heading * length, entry[:, 2:])
            move(approach, entry, 7)
            move(entry, end, 10)
            released = pose(end[:, :2], ground + 0.042)
            move(end, released, 10)
            before = env.surface.clone()
            move(released, released, 10)
            return released, before

        angle = 2 * math.pi * samples[:, 1]
        direction = torch.stack((angle.cos(), angle.sin()), dim=1)
        length = 0.022 + 0.023 * samples[:, 5:6]
        xy = hover[:, :2]
        if pattern == 1:
            xy = xy + direction * (0.010 + 0.060 * samples[:, 3:4])
            length = length + 0.015 * samples[:, 4:5]
        released, before = cut(approach, xy, direction if pattern == 2 else axis, length, translate=pattern == 1)
        intermediate = env.surface.clone()
        if pattern == 2:
            perpendicular = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
            xy = xy + (0.050 + 0.035 * samples[:, 3:4]) * perpendicular
            _, before = cut(released, xy, axis, length, translate=True)
    else:
        above_start = pose(start, ground + 0.047)
        approach = pose(start, ground + 0.014)
        snapshot(0)
        move(home[:, :3], above_start, 24)
        move(above_start, approach, 14)
        move(approach, approach, 5)
        snapshot(0)
        from_cut = pose(start, ground - depth)
        to_cut = pose(split, ground - depth)
        move(approach, from_cut, 15)
        move(from_cut, to_cut, 35)
        above_split = pose(split, ground + 0.035)
        move(to_cut, above_split, 16)
        move(above_split, above_split, 6)
        snapshot(1)
        from_cut = pose(split, ground - depth * (0.30 + 0.70 * samples[:, 7:8]))
        midpoint = pose(0.5 * (split + end) - bend * 0.4 * normal, from_cut[:, 2:])
        to_cut = pose(end, from_cut[:, 2:])
        move(above_split, from_cut, 17)
        move(from_cut, from_cut, 8)
        snapshot(1)
        move(from_cut, midpoint, 18)
        move(midpoint, midpoint, 8)
        snapshot(1)
        # Keep the final cut moving as the tool begins to lift. The late snapshots then
        # still require measurable redistribution as well as clearance for success.
        lift_start = pose(torch.lerp(midpoint[:, :2], end, 0.76), from_cut[:, 2:])
        move(midpoint, lift_start, 17)
        snapshot(1)
        edge = pose(end, ground + 0.006)
        move(lift_start, edge, 12, record_late=True)
        above_end = pose(end, ground + 0.047)
        move(edge, above_end, 13, record_late=True)
        before = env.surface.clone()
        move(above_end, above_end, 10)
    target = env.surface.clone()
    disturbed = (target - flat).abs()
    valid = (
        ~ended
        & ((target - before).abs().amax((1, 2)) < 0.001)
        & (env._shaper_clearance(tops=env.soil.height) > 0.005)
        & (disturbed.amax((1, 2)) >= 0.003)
    )
    if short_flat:
        valid &= intact
        if pattern == 2:
            # Neither measured change alone should be sufficient for the full goal.
            valid &= ~settled_surface_success(flat, target, intermediate)
            valid &= ~settled_surface_success(flat, target, flat + (target - intermediate))
        valid &= valid[worlds ^ 1]
    bank = []
    commands = torch.stack(tape, dim=1)
    for stage, tick, surface, state in snapshots:
        error = (target - surface).abs()
        qualified = valid & settled_surface_success(surface, target, target)
        if stage == 2:
            qualified &= (state["contact_gap_m"] >= -0.004) & (state["contact_gap_m"] <= 0.005)
        if short_flat:
            qualified &= qualified[worlds ^ 1]
        rows = worlds[qualified]
        suffix = commands[rows, tick:]
        # Repeat the final position so candidates can be replayed at one fixed shape.
        continuation = torch.cat((suffix, suffix[:, -1:].expand(-1, tick, -1)), dim=1)
        bank.append(
            dict(
                **{name: value[rows].cpu().numpy() for name, value in state.items()},
                stage=torch.full_like(rows, stage).cpu().numpy(),
                case=rows.cpu().numpy(),
                family=torch.full_like(rows, int(short_flat)).cpu().numpy(),
                snapshot_tick=torch.full_like(rows, tick).cpu().numpy(),
                target=(target[rows] - env._bed_floor_z).cpu().numpy(),
                remaining_fraction=(error[rows].sum((1, 2)) / disturbed[rows].sum((1, 2)).clamp_min(1.0e-6))
                .cpu()
                .numpy(),
                continuation=continuation.cpu().numpy(),
            )
        )
        if short_flat:
            bank[-1]["pattern"] = torch.full_like(rows, pattern).cpu().numpy()
            bank[-1]["intermediate"] = (intermediate[rows] - env._bed_floor_z).cpu().numpy()
    return {name: np.concatenate([block[name] for block in bank]) for name in bank[0]}


def opposed_rows(cases):
    """Find each opposite-heading case in a bank without assuming row order."""
    order = np.argsort(cases)
    wanted = cases ^ 1
    slots = np.searchsorted(cases[order], wanted)
    if (slots == len(cases)).any() or not np.array_equal(cases[order[slots]], wanted):
        raise ValueError("Short flat trajectories must have paired opposite headings.")
    return order[slots]


def qualify(bank, cfg, *, labels=False, short_flat=False, recovery_rollouts=0):
    """Replay reached goals, fixed joint holds, and opposed targets from matched flat starts."""
    robot, soil = mdp2.Entity("robot"), mdp2.Entity("soil")
    fields = {name: getattr(soil if name in ("height", "target") else robot, name) for name in _STATE_FIELDS}
    device = cfg.sim.device
    n = len(bank["case"])
    inputs = {name: torch.as_tensor(bank[name], device=device) for name in fields}
    if short_flat:
        pair = opposed_rows(bank["case"])
        inputs = {
            name: torch.cat((value, value[pair] if name == "target" else value)) for name, value in inputs.items()
        }
    event = mdp2.Event(mdp.reset_to_states, outputs=fields, params={"source": mdp.FromTensors(inputs), "shared": True})
    cfg.task = replace(cfg.task, events={**cfg.task.events, "qualification": event})
    completed = np.zeros(n, dtype=np.int16)
    held = np.zeros(n, dtype=bool)
    wrong_goal = np.zeros(n, dtype=bool)
    saved = []
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(_TEACHER, cfg=cfg) as game:
        env = game.unwrapped
        states = mdp.get_reset_states(env.state, "events.qualification")
        actor = env.scene["robot"]
        tape = torch.as_tensor(bank["continuation"], device=device)
        horizon = int(env.max_episode_length)

        def replay(indices, *, hold=False, wrong=False, perturb=False):
            states.pin(indices + (n if wrong else 0))
            obs, _ = game.reset()
            q0 = actor.data.joint_pos.torch.clone()
            finished = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
            steps = torch.zeros_like(finished, dtype=torch.int32)
            sequence = []
            noise = torch.zeros_like(q0) if perturb else None
            for tick in range(min(horizon, tape.shape[1]) if perturb else horizon):
                target = q0 if hold else tape[indices, min(tick, tape.shape[1] - 1)]
                action = ((target - actor.data.joint_pos.torch) / 0.065).clamp(-1.0, 1.0)
                if labels and not (hold or wrong) and tick % (1 if short_flat else 3) == 0:
                    sequence.append((tick, obs["policy"].to(torch.float16), action.clone(), ~finished))
                if perturb:
                    # Disturb the command only after recording the corrective offset.
                    # Correlated servo errors spread the data around the demonstrated path.
                    noise.mul_(0.8).add_(torch.randn_like(action), alpha=0.014)
                    action = (action + noise).clamp(-1.0, 1.0)
                obs, _, terminated, time_out, _ = game.step(action)
                steps.masked_fill_(~finished & terminated & env._success, tick + 1)
                finished |= terminated | time_out
            return steps, sequence

        for start in range(0, n, env.num_envs):
            indices = torch.arange(start, start + env.num_envs, device=device).clamp_max(n - 1)
            steps, sequence = replay(indices)
            hold, _ = replay(indices, hold=True)
            mismatch, _ = replay(indices, wrong=True) if short_flat else (torch.zeros_like(hold), None)
            for _ in range(recovery_rollouts):
                _, corrections = replay(indices, perturb=True)
                sequence.extend(corrections)
            total = min(n - start, env.num_envs)
            completed[start : start + total] = steps[:total].cpu().numpy()
            held[start : start + total] = hold[:total].cpu().numpy() > 0
            wrong_goal[start : start + total] = mismatch[:total].cpu().numpy() > 0
            if labels:
                good = (steps > 0) & (hold == 0) & (mismatch == 0)
                good &= torch.arange(env.num_envs, device=device) < total
                for tick, obs, action, active in sequence:
                    keep = good & (tick < steps) & active
                    saved.append((obs[keep].cpu().numpy(), action[keep].cpu().numpy(), indices[keep].cpu().numpy()))
    print(
        f"Native replay reached {np.count_nonzero(completed)}/{n} candidates. "
        f"Hold reached {np.count_nonzero(held)}/{n}."
    )
    if short_flat:
        print(f"Opposed-target replay reached {np.count_nonzero(wrong_goal)}/{n}.")
    return completed, held, wrong_goal, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, help="Read previously captured physical candidates.")
    parser.add_argument("--capture-only", action="store_true", help="Save candidates without native qualification.")
    parser.add_argument("--behavior-output", type=Path, help="Save actor observations and measured joint actions.")
    parser.add_argument("--short-flat", action="store_true", help="Collect paired strokes from a shared flat start.")
    parser.add_argument("--vary-start", action="store_true", help="Include home and intermediate short-flat poses.")
    parser.add_argument(
        "--expand-goals", action="store_true", help="Cycle batches of centered, translated, and two-cut flat targets."
    )
    parser.add_argument("--recovery-rollouts", type=int, default=0, help="Perturbed replays per paired demonstration.")
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=421025)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.recovery_rollouts < 0 or (args.recovery_rollouts and not (args.behavior_output and args.short_flat)):
        parser.error("--recovery-rollouts needs --short-flat and --behavior-output.")
    if args.expand_goals and (not args.short_flat or args.candidates or args.batches < 3):
        parser.error("--expand-goals needs at least three new --short-flat batches.")
    if args.vary_start and (not args.short_flat or args.candidates):
        parser.error("--vary-start applies only when collecting new --short-flat candidates.")
    if min(args.worlds, args.batches) < 1:
        parser.error("--worlds and --batches must be positive.")
    if args.capture_only and (args.behavior_output or args.candidates):
        parser.error("Capture-only mode requires new candidates and does not generate labels.")
    if args.short_flat and args.worlds % 2 and not args.candidates:
        parser.error("Short flat collection needs an even number of worlds for paired directions.")
    with args.flat_state.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(args.flat_state, allow_pickle=False) as data:
        layout = data["bed_layout"][:6]
    with torch.inference_mode():
        if args.candidates:
            with np.load(args.candidates, allow_pickle=False) as data:
                bank = dict(data)
            if bank.pop("flat_sha256").item() != digest or not np.array_equal(bank.pop("bed_layout"), layout):
                raise ValueError("Candidates must use the same flat state and geometry as qualification.")
            args.seed = int(bank.pop("seed"))
        else:
            cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.worlds)
            cfg.flat_state_file = str(args.flat_state)
            cfg.absolute_joint_positions = True
            cfg.decimation = round(1 / (_CONTROL_HZ * cfg.sim.dt))
            cfg.episode_length_s = 18.0
            cfg.seed = args.seed
            samples = torch.quasirandom.SobolEngine(8, scramble=True, seed=args.seed)
            batches = []
            shared_hover = {} if args.short_flat else None
            with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
                for batch in range(args.batches):
                    draws = samples.draw(args.worlds // 2 if args.short_flat else args.worlds).to(args.device)
                    if args.short_flat:
                        draws = draws.repeat_interleave(2, dim=0)
                        draws[1::2, 2] = (draws[1::2, 2] + 0.5) % 1.0
                    block = collect(
                        game,
                        draws,
                        shared_hover=shared_hover,
                        vary_start=args.vary_start,
                        pattern=batch % 3 if args.expand_goals else 0,
                    )
                    block["case"] += batch * args.worlds
                    batches.append(block)
            if args.expand_goals:
                width = max(block["continuation"].shape[1] for block in batches)
                for block in batches:
                    tape = block["continuation"]
                    block["continuation"] = np.pad(tape, ((0, 0), (0, width - tape.shape[1]), (0, 0)), mode="edge")
            bank = {name: np.concatenate([block[name] for block in batches]) for name in batches[0]}
            if args.expand_goals:
                # Keep pairs adjacent while mixing patterns even in small evaluation prefixes.
                pairs = np.random.default_rng(args.seed).permutation(len(bank["case"]) // 2)
                order = (2 * pairs[:, None] + np.arange(2)).ravel()
                bank = {name: value[order] for name, value in bank.items()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not args.capture_only:
            if len(bank["case"]) == 0:
                raise RuntimeError("No physical candidates were collected.")
            cfg = parse_env_cfg(_TEACHER, device=args.device, num_envs=min(args.worlds, len(bank["case"])))
            cfg.seed = args.seed
            cfg.flat_state_file = str(args.flat_state)
            short_flat = bool(np.all(bank.get("family", 0) == 1))
            completed, held, wrong, behavior = qualify(
                bank,
                cfg,
                labels=args.behavior_output is not None,
                short_flat=short_flat,
                recovery_rollouts=args.recovery_rollouts,
            )
            late = completed[bank["stage"] == 2]
            print(f"Successful late replay control counts: {np.unique(late[late > 0], return_counts=True)}.")
            bank["oracle_steps"] = completed
            accepted = (completed > 0) & ~held & ~wrong
            stage = bank["stage"]
            # Prefer demonstrated completion time over each snapshot's nominal trajectory phase.
            stage[(stage == 2) & (completed > 12)] = 1
            accepted &= (stage != 2) | (completed >= 3)
            if short_flat:
                # Each translation adds 15 controls, a complete first cut adds 37.
                pattern = bank.get("pattern", np.zeros_like(stage))
                offset = 15 * (pattern > 0) + 37 * (pattern == 2)
                accepted &= (completed >= offset + 15) & (completed <= offset + 30)
                accepted &= accepted[opposed_rows(bank["case"])]
                if not accepted.any():
                    raise RuntimeError("No opposed short flat pairs passed their matched replay and control checks.")
            elif (np.bincount(stage[accepted], minlength=3) == 0).any():
                raise RuntimeError("Missing qualified approach, disturbed or 3–12-control states.")
            if args.behavior_output is not None:
                obs, action, refs = (np.concatenate(column) for column in zip(*behavior, strict=True))
                keep = accepted[refs]
                args.behavior_output.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    args.behavior_output,
                    obs=obs[keep],
                    target=action[keep],
                    case=bank["case"][refs[keep]],
                    stage=stage[refs[keep]],
                    family=bank.get("family", np.zeros_like(stage))[refs[keep]],
                    snapshot_tick=bank["snapshot_tick"][refs[keep]],
                    seed=np.asarray(args.seed),
                )
            bank = {name: value[accepted] for name, value in bank.items() if name != "continuation"}
    if "pattern" in bank:
        print(f"Centered, translated, two-cut counts: {np.bincount(bank['pattern'], minlength=3).tolist()}.")
    counts = np.bincount(bank["stage"], minlength=3)
    np.savez_compressed(
        args.output, **bank, flat_sha256=np.asarray(digest), bed_layout=layout, seed=np.asarray(args.seed)
    )
    print(f"Saved {sum(counts)} reset states, per stage {counts.tolist()}.")


if __name__ == "__main__":
    main()
