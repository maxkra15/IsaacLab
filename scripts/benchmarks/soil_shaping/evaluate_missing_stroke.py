# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare complementary physical resets with one fixed height-map request and one joint actor."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from residual_recovery import PRIMARY_CAMERA, SECONDARY_CAMERA, ResidualRecoveryActor, initial_height

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import BED_Y
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = "IsaacContrib-Franka-SandShape-HeightField"
CONTROL_HZ = 15


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_pairs(path, count, bed_sha, seed):
    """Find opposite and non-overlapping cuts without consulting the learned actor."""
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["flat_state_sha256"]) != bed_sha or int(archive["control_hz"]) != CONTROL_HZ:
            raise ValueError("References must match the calibrated bed and 15 Hz controller.")
        valid = archive["valid"]
        delta_mm = (archive["goal"] - archive["flat"]) * 1000.0
        edge = np.linspace(*BED_Y, delta_mm.shape[1] + 1)
        centers = (edge[:-1] + edge[1:]) * 0.5
        cut_weight = np.maximum(-delta_mm - 1.0, 0.0)
        y_cut = (cut_weight * centers[None, :, None]).sum((1, 2)) / cut_weight.sum((1, 2)).clip(min=1e-6)
        modified = np.abs(delta_mm) > 0.8
        rng = np.random.default_rng(seed)
        north = rng.permutation(np.flatnonzero(valid & (y_cut >= 0.042)))
        south = list(rng.permutation(np.flatnonzero(valid & (y_cut <= -0.042))))
        pairs = []
        for a in north:
            for i, b in enumerate(south):
                if y_cut[a] - y_cut[b] < 0.13 or (modified[a] & modified[b]).any():
                    continue
                pairs.append((a, b))
                south.pop(i)
                break
            if len(pairs) == count:
                break
        if len(pairs) != count:
            raise ValueError(f"Need {count} disjoint north/south pairs, got {len(pairs)}.")
        pairs = np.asarray(pairs)
        return archive["joints"][pairs], archive["case_id"][pairs], y_cut[pairs]


def suppress_shaping_resets(env):
    """Hold an out-of-reach internal goal while measuring policy outcomes after a fixed horizon."""
    env.shape_task.reset_target(torch.arange(env.num_envs, device=env.device), env.surface, env.surface + 0.10)


def restore_bed(env, fine, surface, home):
    """Install the physically recorded sand after the ordinary arm reset."""
    torch.testing.assert_close(env.robot.data.joint_pos.torch[:, env._joint_ids], home, rtol=0.0, atol=0.0)
    env.soil.height.copy_(fine)
    env.surface.copy_(surface)
    env._previous_surface.copy_(surface)
    suppress_shaping_resets(env)


def trace_reference(game, commands):
    """Replay known joint actions and retain the resulting physical soil state."""
    env = game.unwrapped
    suppress_shaping_resets(env)
    invalid = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for action in commands.unbind(1):
        _, _, terminated, timeout, _ = game.step(action)
        invalid |= terminated | timeout
    if invalid.any():
        raise RuntimeError("Reference soil state reset during replay.")
    return env.surface.clone(), env.soil.height.clone()


def score(
    game, home, datum, goal, fine, start, steps, *, route=None, actor=None, fuse=False, confidence=True, frozen=False
):
    """Advance the real simulated state for the same number of controls in every condition."""
    env = game.unwrapped
    game.reset()
    frame = initial_height(env, fuse=fuse) if actor is not None and frozen else None
    restore_bed(env, fine, start, home)
    if actor is not None:
        if frame is None:
            frame = initial_height(env, fuse=fuse)
        actor.reset(goal, datum, frame, confidence=confidence)
    hold = env._joint_target.clone()
    first_y = env.surface.new_full((env.num_envs,), torch.nan)
    previous = env.surface.clone()
    valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for tick in range(steps):
        previous.copy_(env.surface)
        if route is not None:
            action = route[:, min(tick, route.shape[1] - 1)]
        elif actor is None:
            action = hold
        else:
            action = actor(tick)
        _, _, terminated, timeout, _ = game.step(action)
        valid &= ~(terminated | timeout)
        clearance = env._shaper_clearance(tops=env.soil.height)
        touched = (env.soil.reaction[:, 2] > 0.002) & (clearance < 0.001)
        displacement = (env.surface - start).abs().amax((1, 2)) >= 0.001
        hit = first_y.isnan() & valid & touched & displacement
        first_y.copy_(torch.where(hit, env.tool_pose_e[:, 1], first_y))
    error = (env.surface - goal).abs().mean((1, 2))
    initial = (start - goal).abs().mean((1, 2))
    settled = (env.surface - previous).abs().amax((1, 2)) <= 0.0015
    success = valid & settled & (clearance > 0.004) & (error <= 0.45 * initial)
    return dict(
        endpoint=env.surface.cpu().numpy().copy(),
        success=success.cpu().numpy(),
        final_mm=(error * 1000).cpu().numpy(),
        first_y=first_y.cpu().numpy(),
        initial_mm=(1000 * initial).cpu().numpy(),
        valid=valid.cpu().numpy(),
    )


def summarize(data, centers):
    """Report matched outcomes and both-start successes on exactly the same qualified pairs."""
    eligible = data["north_done_reference"]["success"] & data["south_done_reference"]["success"]
    if not eligible.any():
        raise RuntimeError("No pair passed physical replay from both complementary beds.")
    conditions, pair_counts = {}, {}
    for label, result in data.items():
        needed = 1 if label.startswith("north_done_") else 0
        y = result["first_y"]
        correct = np.abs(y - centers[:, needed]) < np.abs(y - centers[:, 1 - needed])
        conditions[label] = dict(
            successes=int((result["success"] & eligible).sum()),
            first_contact_on_missing_side=int((correct & eligible).sum()),
            mean_final_mae_mm=float(result["final_mm"][eligible].mean()),
            per_case_final_mae_mm=result["final_mm"].tolist(),
            per_case_success=result["success"].tolist(),
            per_case_first_y_m=[float(v) if np.isfinite(v) else None for v in y],
        )
        mode = label.split("_done_", 1)[1]
        pair_counts.setdefault(mode, []).append((result["success"], correct))
    pairs = {}
    for mode, ((n_success, n_contact), (s_success, s_contact)) in pair_counts.items():
        pairs[mode] = dict(
            both_success=int((n_success & s_success & eligible).sum()),
            both_correct_first_contact_side=int((n_contact & s_contact & eligible).sum()),
        )
    return eligible, conditions, pairs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("flat-state", "archive", "checkpoint", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--surfaces", type=Path)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=126)
    parser.add_argument("--seed", type=int, default=417325)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.pairs < 1 or args.steps < 1:
        parser.error("Use a positive pair count and rollout horizon.")
    flat_sha = digest(args.flat_state)
    data, ids, centers = sample_pairs(args.archive, args.pairs, flat_sha, args.seed)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.pairs)
    cfg.flat_state_file = str(args.flat_state)
    cfg.absolute_joint_positions = True
    cfg.overhead_camera_position = PRIMARY_CAMERA
    cfg.decimation = round(1.0 / (cfg.sim.dt * CONTROL_HZ))
    cfg.episode_length_s = (max(args.steps, data.shape[2]) + 3) / CONTROL_HZ
    cfg.seed = args.seed
    summaries, maps = {}, {}
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
        env = game.unwrapped
        route = torch.from_numpy(data).to(env.device)
        game.reset()
        home = env.robot.data.joint_pos.torch[:, env._joint_ids].clone()
        datum = env.surface.clone()
        north, fine_north = trace_reference(game, route[:, 0])
        game.reset()
        south, fine_south = trace_reference(game, route[:, 1])
        game.reset()
        restore_bed(env, fine_north, north, home)
        goal, _ = trace_reference(game, route[:, 1])
        actor = ResidualRecoveryActor(args.checkpoint, env.device)
        for side, start, fine, missing in (("north", north, fine_north, 1), ("south", south, fine_south, 0)):
            common = (game, home, datum, goal, fine, start, args.steps)
            name = f"{side}_done"
            summaries[f"{name}_reference"] = score(*common, route=route[:, missing])
            summaries[f"{name}_hold"] = score(*common)
            summaries[f"{name}_confidence_single"] = score(*common, actor=actor)
            summaries[f"{name}_naive_fused"] = score(*common, actor=actor, fuse=True, confidence=False)
            summaries[f"{name}_confidence_fused"] = score(*common, actor=actor, fuse=True)
            summaries[f"{name}_confidence_fused_frozen"] = score(*common, actor=actor, fuse=True, frozen=True)
        maps = dict(
            goal=goal.cpu().numpy(),
            north_done=north.cpu().numpy(),
            south_done=south.cpu().numpy(),
            canonical=datum.cpu().numpy(),
        )
    eligible, conditions, pairs = summarize(summaries, centers)
    document = dict(
        qualified_pairs=int(eligible.sum()),
        attempted_pairs=args.pairs,
        steps=args.steps,
        control_hz=CONTROL_HZ,
        pair_seed=args.seed,
        case_ids=ids.tolist(),
        pair_qualified=eligible.tolist(),
        requested_cut_y_m=centers.tolist(),
        cameras=dict(primary_m=PRIMARY_CAMERA, secondary_m=SECONDARY_CAMERA, fov_deg=cfg.overhead_camera_fov),
        flat_sha256=flat_sha,
        source_sha256=digest(args.archive),
        checkpoint_sha256=digest(args.checkpoint),
        by_condition=conditions,
        by_pair=pairs,
    )
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    if args.surfaces:
        endpoints = {name: result["endpoint"] for name, result in summaries.items()}
        np.savez_compressed(args.surfaces, eligible=eligible, **maps, **endpoints)
    print(f"Qualified physical pairs: {int(eligible.sum())}/{args.pairs}")
    for condition, values in pairs.items():
        print(condition, values)


if __name__ == "__main__":
    main()
