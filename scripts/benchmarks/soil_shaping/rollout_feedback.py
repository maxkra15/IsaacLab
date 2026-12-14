# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record causal imitation examples or score a feedback student on measured target maps.

Capture accepts an archive containing flat, goal, joints (absolute radians at 30 Hz),
case_id, draw_seed, valid and flat_state_sha256. With --checkpoint, only registered
target maps and case IDs are used. A native archive may use initial_surface, target and
first_pass_surface. The current height, validity, joint state and tool pose are read
before each command. GRU memory starts at zero for each independently reset trial.
"""

import argparse
import hashlib
from contextlib import nullcontext
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from feedback_student import load_student, observe_env
from warm_start import assign

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def collect(game, target, references, qualified):
    """Record pre-action state on each physical transition and discard prematurely ended routes."""
    env = game.unwrapped
    # Keep measured requests as student input while disabling success autoreset during demonstration playback.
    assign(env, env.surface_in_tray_frame + 0.10)
    frames = []
    valid = qualified.clone()
    for reference in references.unbind(1):
        frames.append(observe_env(env, target))
        _, _, terminal, timeout, _ = game.step(reference)
        valid &= ~(terminal | timeout)
    return torch.stack(frames, dim=1), valid


def evaluate(game, model, target):
    """Score physical episodes using the environment's post-physics, pre-reset terminal metrics."""
    env = game.unwrapped
    start = env.shape_task.initial_error_mm.clone()
    done = torch.zeros_like(start, dtype=torch.bool)
    success, invalid, final = done.clone(), done.clone(), start.clone()
    state = None
    hold = env._joint_target.clone()
    for _ in range(env.max_episode_length):
        command = hold
        if model is not None:
            y, state = model(observe_env(env, target).unsqueeze(1), state)
            command = y[:, 0]
        _, _, terminal, timeout, info = game.step(command)
        reset = terminal | timeout
        ended = reset & ~done
        final = torch.where(ended, 1000 * info["shape_error_m"], final)
        success |= ended & info["shape_success"]
        invalid |= ended & info["shape_invalid"]
        done |= ended
        if state is not None:
            state = state.masked_fill(reset[None, :, None], 0.0)
    if not done.all():
        raise RuntimeError("At least one trial did not return a terminal measurement.")
    return dict(initial_mae_mm=start, final_mae_mm=final, success=success, invalid=invalid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Write an encoded training or calibration shard.")
    mode.add_argument("--checkpoint", type=Path, help="Score a fitted feedback_student.py checkpoint.")
    mode.add_argument("--hold", action="store_true", help="Score holding each tray's initial joint reference.")
    parser.add_argument("--model", choices=("HeightField", "MPM"), default="HeightField")
    parser.add_argument("--hz", type=int, choices=(15, 30), default=30)
    parser.add_argument("--batch-size", type=int, help="Default is 32 height-field trays or one native MPM tray.")
    parser.add_argument(
        "--require-pass-progress",
        action="store_true",
        help="Also require 55%% progress in both measured pass regions. Requires a first-pass map; evaluation only.",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--duration", type=float, default=7.2, help="Evaluation window in seconds.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42, help="Simulation reset seed.")
    parser.add_argument(
        "--camera-position",
        type=float,
        nargs=3,
        default=(0.51, 0.0, 0.95),
        metavar=("X", "Y", "Z"),
        help="Nadir camera center in tray-frame metres.",
    )
    args = parser.parse_args()
    if (
        (args.batch_size is not None and args.batch_size < 1)
        or args.offset < 0
        or args.duration <= 0
        or (args.count is not None and args.count < 1)
    ):
        parser.error("Specify a positive batch, duration and count and a nonnegative offset.")
    if args.require_pass_progress and args.record:
        parser.error("Pass-region progress applies only to scoring an episode.")
    first = None
    with np.load(args.archive) as data:
        bed_hash = str(data["flat_state_sha256"])
        if hashlib.sha256(args.flat_state.read_bytes()).hexdigest() != bed_hash:
            parser.error("The target archive was measured on a different flat-bed snapshot.")
        rows = slice(args.offset, args.offset + args.count if args.count else None)
        case_ids = data["case_id"][rows]
        if not len(case_ids):
            parser.error("Empty requested range.")

        def read(name, alias):
            return torch.as_tensor(data[name if name in data else alias][rows], device=args.device)

        flat = read("flat", "initial_surface")
        goal = read("goal", "target") - flat
        if args.record:
            stride = 30 // args.hz
            q = read("joints", "joints")[:, stride - 1 :: stride]
            qualified = read("valid", "valid").bool()
            if q.shape[-1] != 7 or q.shape[1] == 0 or not torch.isfinite(q).all():
                parser.error("Expected finite seven-joint absolute references measured at 30 Hz.")
            seed = int(data["draw_seed"])
        elif args.require_pass_progress:
            if not {"first", "first_pass_surface"} & set(data.files):
                parser.error("Requested pass-region scoring requires a measured first-pass surface.")
            first = read("first", "first_pass_surface") - flat
    model = None
    if args.checkpoint:
        model, checkpoint = load_student(args.checkpoint, args.device)
        if checkpoint["flat_sha256"] != bed_hash:
            parser.error("The checkpoint and requested bed fingerprints differ.")
        if checkpoint.get("control_hz", args.hz) != args.hz or tuple(
            checkpoint.get("camera_position", args.camera_position)
        ) != tuple(args.camera_position):
            parser.error("Use the control rate and camera position from these training shards.")
    task = f"IsaacContrib-Franka-SandShape-{args.model}"
    batch = min(args.batch_size or (1 if args.model == "MPM" else 32), len(case_ids))
    cfg = parse_env_cfg(task, device=args.device, num_envs=batch)
    if args.model == "MPM":
        cfg.window_particle_capacity = 160_000
        cfg.footprint_capacity = 66_000
        cfg.sparse_reserve_per_world = (32_768, 2_048, 64, 32)
        cfg.rigid_contact_nodes_per_tray = 32_768
    cfg.seed = args.seed
    cfg.absolute_joint_positions = True
    cfg.flat_state_file = str(args.flat_state)
    cfg.overhead_camera_position = tuple(args.camera_position)
    cfg.decimation = round(1 / (args.hz * cfg.sim.dt))
    cfg.require_pass_progress = args.require_pass_progress
    cfg.episode_length_s = (q.shape[1] + 2) / args.hz if args.record else args.duration
    outputs = {}
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(task, cfg=cfg) as game,
        torch.inference_mode(),
    ):
        env = game.unwrapped
        for i in range(0, len(case_ids), batch):
            n = min(batch, len(case_ids) - i)
            indices = i + torch.arange(batch, device=env.device).clamp_max(n - 1)
            game.reset()
            initial = env.surface_in_tray_frame
            target = initial + goal[indices]
            with env.validate_rollouts(32) if args.model == "MPM" else nullcontext():
                if args.record:
                    frames, valid = collect(game, target, q[indices], qualified[indices])
                    part = dict(
                        observations=frames[:n][valid[:n]],
                        joints=q[indices[:n]][valid[:n]],
                        ids=torch.as_tensor(case_ids[i : i + n], device=env.device)[valid[:n]],
                    )
                else:
                    assign(env, target)
                    if first is not None:
                        env.shape_task.set_pass_reference(initial, initial + first[indices], target)
                    part = {key: value[:n] for key, value in evaluate(game, model, target).items()}
            for key, value in part.items():
                outputs.setdefault(key, []).append(value.cpu())
    result = {key: torch.cat(value) for key, value in outputs.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.record:
        if len(result["ids"]) == 0:
            raise ValueError("No qualified demonstration completed.")
        torch.save(
            dict(
                **result, seed=seed, bed_sha=bed_hash, control_hz=args.hz, camera_position=tuple(args.camera_position)
            ),
            args.output,
        )
    else:
        np.savez_compressed(
            args.output,
            **result,
            case_id=case_ids,
            control_hz=args.hz,
            flat_sha256=bed_hash,
            require_pass_progress=args.require_pass_progress,
        )


if __name__ == "__main__":
    main()
