# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark the same joint teacher and learned goal policy in native streaming MPM."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from timed_joint_policy import load
from workspace_policy import map_features

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def configure(task, args):
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.batch)
    cfg.seed = 59971
    cfg.window_particle_capacity = 160_000
    cfg.footprint_capacity = 66_000
    cfg.sparse_reserve_per_world = (32_768, 2_048, 64, 32)
    cfg.rigid_contact_nodes_per_tray = 32_768
    cfg.absolute_joint_positions = True
    cfg.flat_state_file = str(args.flat)
    cfg.overhead_camera_position = (0.51, 0.0, 0.85)
    cfg.decimation = round(1 / (15 * cfg.sim.dt))
    cfg.episode_length_s = 9.0
    return cfg


def rollout(game, commands, present=None):
    env = game.unwrapped
    game.reset()
    start = env.surface_in_tray_frame.clone()
    ids = torch.arange(env.num_envs, device=env.device)
    # The physical comparison scores the common final settled surface. Capture
    # every controller's full rollout under the same horizon.
    dummy = start + 0.10
    env.shape_task.reset_target(ids, start, dummy)
    if callable(commands):
        command = commands(start, present)
    else:

        def command(tick):
            return commands[:, min(tick, commands.shape[1] - 1)]

    invalid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    previous = start
    for begin in range(0, 128, 16):
        with env.validate_rollouts(16):
            for tick in range(begin, begin + 16):
                previous = env.surface_in_tray_frame.clone()
                _, _, abort, timeout, _ = game.step(command(tick))
                invalid |= timeout | abort
    clear = env._shaper_clearance(env.tool_pose_e) > 0.004
    final = env.surface_in_tray_frame
    settled = (final - previous).abs().amax((1, 2)) <= 0.0015
    return start, final.clone(), invalid, clear, settled


def main(args):
    if args.batch < 1 or args.count < 1 or args.offset < 0 or args.count % args.batch:
        raise ValueError("Use a positive batch and a positive multiple of that batch, with a nonnegative offset.")
    if args.premeasured and args.checkpoint is None:
        raise ValueError("Scoring premeasured native targets requires a checkpoint.")
    flat_sha = hashlib.sha256(args.flat.read_bytes()).hexdigest()
    with np.load(args.archive, allow_pickle=False) as ref:
        if flat_sha != str(ref["flat_state_sha256"]):
            raise ValueError("Archive and MPM use different canonical bed files.")
        valid = np.flatnonzero(ref["valid"])[args.offset : args.offset + args.count]
        if len(valid) != args.count or len(valid) % args.batch:
            raise ValueError("Need a full multiple of the requested simulation batch.")
        hz = int(ref["control_hz"]) if "control_hz" in ref else 30
        if hz not in (15, 30):
            raise ValueError("Unsupported demonstration control rate.")
        stride = hz // 15
        reference = torch.from_numpy(ref["joints"][valid, stride - 1 :: stride]).to(args.device)
        stored_flat = torch.from_numpy(ref["flat"][valid]).to(args.device)
        stored_goal = torch.from_numpy(ref["goal"][valid]).to(args.device)
        case_ids = ref["case_id"][valid]
        draw_seed = int(ref["draw_seed"])
        family = ref["family"][valid] if "family" in ref else np.zeros(len(case_ids), dtype=int)
    policy, metadata = load(args.checkpoint, args.device) if args.checkpoint else (None, None)
    if metadata is not None and (
        metadata["bed_sha"] != flat_sha or metadata.get("reset_aware", False) or metadata.get("two_sided", False)
    ):
        raise ValueError("Native transfer requires a target-only checkpoint fitted on the matching bed snapshot.")

    def actor(start, delta):
        features = map_features(delta)

        def command(tick):
            index = min(tick, metadata["controls"] - 1)
            index = torch.full((len(start),), index, device=start.device, dtype=torch.long)
            return policy(features, index)

        return command

    task = "IsaacContrib-Franka-SandShape-MPM"
    cfg = configure(task, args)
    records = []
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(task, cfg=cfg) as game,
        torch.no_grad(),
    ):
        for batch, flat, goal in zip(
            reference.split(args.batch), stored_flat.split(args.batch), stored_goal.split(args.batch), strict=True
        ):
            desired = goal - flat
            if args.premeasured:
                initial, measured = flat, goal
                qualifies = torch.ones(len(batch), device=args.device, dtype=torch.bool)
            else:
                initial, measured, invalid, clear, settled = rollout(game, batch)
                qualifies = ~invalid & clear & settled
            delta = measured - initial
            qualifies &= (delta.amin((1, 2)) < -0.002) & (delta.amax((1, 2)) > 0.002)
            row = dict(flat=initial, goal=measured, joints=batch, valid=qualifies)
            if policy is not None:
                for name, request in (("native", delta), ("hf", desired)):
                    if args.premeasured and name == "hf":
                        continue
                    ref_start, end, bad, raised, quiet = rollout(game, actor, request)
                    torch.testing.assert_close(ref_start, initial, atol=5e-5, rtol=0)
                    err0 = request.abs().mean((1, 2)).clamp_min(1e-8)
                    error = (end - ref_start - request).abs().mean((1, 2))
                    success = (error <= 0.45 * err0) & ~bad & raised & quiet
                    row.update(
                        {
                            f"{name}_surface": end,
                            f"{name}_error_mm": error * 1000,
                            f"{name}_start_mm": err0 * 1000,
                            f"{name}_success": success,
                            f"{name}_fault": bad,
                            f"{name}_tool_clear": raised,
                        }
                    )
            records.append({k: v.cpu().numpy() for k, v in row.items()})
            print(
                "recorded",
                len(records) * args.batch,
                "/",
                len(reference),
                "MPM qualified",
                sum(int(x["valid"].sum()) for x in records),
                flush=True,
            )
    arrays = {k: np.concatenate([x[k] for x in records]) for k in records[0]}
    np.savez_compressed(
        args.output,
        case_id=case_ids,
        draw_seed=draw_seed,
        flat_state_sha256=flat_sha,
        control_hz=15,
        family=family,
        **arrays,
    )
    summary = dict(
        cases=len(reference),
        qualifying=int(arrays["valid"].sum()),
        window_slots=cfg.window_particle_capacity,
        control_hz=15,
    )
    if policy is not None:
        for name in ("native",) if args.premeasured else ("native", "hf"):
            keep = arrays["valid"]
            summary[name] = dict(
                success=int((arrays[f"{name}_success"] & keep).sum()),
                endpoint_error_mm=float(arrays[f"{name}_error_mm"][keep].mean()) if keep.any() else None,
                initial_error_mm=float(arrays[f"{name}_start_mm"][keep].mean()) if keep.any() else None,
                invalid=int(arrays[f"{name}_fault"].sum()),
            )
    print(summary, flush=True)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--flat", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--premeasured", action="store_true", help="Score references already measured in streaming MPM.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--batch", type=int, default=4)
    main(p.parse_args())
