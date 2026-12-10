# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Retain physically replayable excavation starts requiring more than a hold or vertical lift."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from collect_hindsight import CONTROL_HZ, HORIZON
from collect_single_pass import command_joints

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = "IsaacContrib-Franka-Soil-Manipulation"
RUN = ("expert_suffix", "hold", "vertical_lift")
METADATA = {"flat_state_sha256", "control_hz", "control_dt", "split", "flat_surface", "bed_bounds"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_batches(game, actions, source_rows, prefix, batch_size, rows):
    env = game.unwrapped
    lanes = torch.arange(env.num_envs, device=env.device)
    local = torch.arange(batch_size, device=env.device)
    variant = torch.arange(len(RUN), device=env.device).repeat_interleave(batch_size)
    do_replay = variant == 0
    do_lift = variant == 2
    zero = torch.zeros_like(env._joint_target)
    bank_size = len(prefix)
    successes, invalids, success_ticks = [], [], []
    for start in range(0, len(rows), batch_size):
        size = min(batch_size, len(rows) - start)
        start_rows = rows[start + local.clamp_max(size - 1)].repeat(len(RUN))
        row_actions = source_rows[start_rows]
        phase = prefix[start_rows]
        env._contact_draw_index.copy_(lanes)
        env._contact_draws[: env.num_envs, 0] = (start_rows + 0.5) / bank_size
        game.reset()
        if not torch.equal(env.shape_task.case_ids, start_rows):
            raise RuntimeError("Could not restore the requested physical reset rows.")
        point = env.tool_pose_e.clone()
        above = point[:, :3].clone()
        above[:, 2] += 0.056
        finished = torch.zeros_like(variant, dtype=torch.bool)
        succeeded = torch.zeros_like(finished)
        bad = torch.zeros_like(finished)
        tick = torch.full_like(variant, -1)
        for timestep in range(env.max_episode_length):
            rollout_tick = phase + timestep
            expert_action = actions[row_actions, rollout_tick.clamp_max(HORIZON - 1)]
            expert_action = torch.where((rollout_tick < HORIZON)[:, None], expert_action, zero)
            if timestep < 12:
                u = (timestep + 1) / 12
                lift_point = torch.lerp(point[:, :3], above, u * u * (3 - 2 * u))
                lift_action = (
                    command_joints(env, lift_point, point[:, 3:]) - env._joint_target
                ) / env.cfg.joint_position_step
            else:
                lift_action = zero
            candidate = torch.where(do_replay[:, None], expert_action, torch.where(do_lift[:, None], lift_action, zero))
            _, reward, done, timeout, info = game.step(torch.where(finished[:, None], zero, candidate))
            new_success = ~finished & info["shape_success"] & (reward > 0)
            tick = torch.where(new_success, timestep + 1, tick)
            succeeded |= new_success
            bad |= ~finished & info["shape_invalid"]
            finished |= done | timeout
        successes.append(succeeded.view(len(RUN), batch_size)[:, :size].cpu().numpy())
        invalids.append(bad.view(len(RUN), batch_size)[:, :size].cpu().numpy())
        success_ticks.append(tick.view(len(RUN), batch_size)[:, :size].cpu().numpy())
        print(
            f"Replayed {start + size}/{len(rows)} rows. Expert, hold, lift successes {successes[-1].sum(1).tolist()}",
            flush=True,
        )
    return tuple(np.concatenate(parts, axis=1) for parts in (successes, invalids, success_ticks))


def select_stage_rows(indices, case_id, strata, count, rng):
    """Favor distinct paths per stratum, then interleave strata within the stage."""
    bins = [indices] if strata is None else [indices[strata[indices] == value] for value in np.unique(strata[indices])]
    queues = []
    for bin_rows in bins:
        order = rng.permutation(bin_rows)
        seen = Counter()
        repetition = np.empty(len(order), dtype=np.int64)
        for i, row in enumerate(order):
            source = int(case_id[row])
            repetition[i] = seen[source]
            seen[source] += 1
        queues.append(order[np.argsort(repetition, kind="stable")])
    position = np.concatenate([np.arange(len(queue)) for queue in queues])
    return np.concatenate(queues)[np.argsort(position, kind="stable")[:count]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("route", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--balance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--max-column-height",
        type=float,
        help="Discard candidates above this fine-grid soil height in meters.",
    )
    parser.add_argument(
        "--recheck", action="store_true", help="Repeat qualification on surviving rows in different trays."
    )
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("Batch size must be positive.")
    if args.max_column_height is not None and (
        not np.isfinite(args.max_column_height) or args.max_column_height <= 0.0
    ):
        parser.error("Maximum column height must be finite and positive.")
    if args.output.resolve() in {args.candidate.resolve(), args.route.resolve(), args.flat_state.resolve()}:
        parser.error("The output must be separate from the input files.")

    start = time.monotonic()
    flat_sha = sha256(args.flat_state)
    with np.load(args.candidate, allow_pickle=False) as bank, np.load(args.route, allow_pickle=False) as routes:
        for key in ("flat_state_sha256", "split", "control_hz", "control_dt"):
            if bank[key] != routes[key]:
                parser.error(f"Candidate and route archives disagree on {key}.")
        if bank["flat_state_sha256"] != flat_sha or bank["control_hz"] != CONTROL_HZ:
            parser.error("The archives must describe the configured flat snapshot and control frequency.")
        prefix = bank["control"]
        staged = bank["reset_stage"]
        case_id = bank["case_id"]
        strata = bank.get("reset_stratum")
        height_ok = (
            bank["height"].max(axis=(1, 2)) <= args.max_column_height
            if args.max_column_height is not None
            else np.ones(len(case_id), dtype=bool)
        )
        if "goal_initial_surface" not in bank or not len(case_id):
            parser.error("The candidate archive must contain nonempty staged resets.")
        if strata is not None and (strata.shape != staged.shape or strata.dtype.kind not in "iu"):
            parser.error("Reset strata must be integer labels with one value per candidate.")
        if not (bank["draw_seed"] == routes["draw_seed"]).all():
            parser.error("Candidate and route archives must use the same design seed.")
        if not np.issubdtype(prefix.dtype, np.integer) or (prefix < 0).any() or (prefix >= HORIZON).any():
            parser.error("Candidate control prefixes must index the recorded route horizon.")
        route_ids = routes["case_id"]
        if route_ids.ndim != 1 or not len(route_ids) or (route_ids[1:] <= route_ids[:-1]).any():
            parser.error("Recorded route IDs must be strictly increasing and unique.")
        route_position = np.searchsorted(route_ids, case_id)
        if (route_position >= len(route_ids)).any() or not np.array_equal(route_ids[route_position], case_id):
            parser.error("The controls and reset archives must describe the same routes.")
        if not np.array_equal(bank["target"], routes["goal"][route_position]) or not np.array_equal(
            bank["goal_initial_surface"], routes["flat"][route_position]
        ):
            parser.error("Candidate targets and pre-cut references must match their source routes.")
        deltas = routes["joint_action"]
        if deltas.shape != (len(route_ids), HORIZON, 7) or not np.isfinite(deltas).all():
            parser.error("Each recorded route must contain one finite seven-joint action per control tick.")
    batch_size = min(args.batch, len(case_id))
    cfg = parse_env_cfg(TASK, num_envs=batch_size * len(RUN), device=args.device)
    cfg.flat_state_file = str(args.flat_state.resolve())
    cfg.contact_reset_file = str(args.candidate.resolve())
    cfg.contact_reset_sgs = False
    cfg.compute_final_obs = False
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(TASK, cfg=cfg) as game,
        torch.inference_mode(),
    ):
        device_cases = torch.as_tensor(deltas, device=args.device)
        device_routes = torch.as_tensor(route_position, device=args.device)
        device_prefix = torch.as_tensor(prefix, device=args.device)
        success, invalid, tick = validate_batches(
            game, device_cases, device_routes, device_prefix, batch_size, torch.arange(len(prefix), device=args.device)
        )
        rechecked = 0
        if args.recheck:
            eligible = np.flatnonzero(height_ok & success[0] & ~success[1:].any(0) & ~invalid.any(0))
            # Select new tray lanes independently of collection and the first replay.
            shuffled = np.random.default_rng(401_551).permutation(eligible)
            rechecked = len(shuffled)
            if rechecked:
                fresh_success, fresh_invalid, fresh_tick = validate_batches(
                    game,
                    device_cases,
                    device_routes,
                    device_prefix,
                    batch_size,
                    torch.as_tensor(shuffled, device=args.device),
                )
                success[0, shuffled] &= fresh_success[0]
                success[1:, shuffled] |= fresh_success[1:]
                invalid[:, shuffled] |= fresh_invalid
                tick[0, shuffled] = np.maximum(tick[0, shuffled], fresh_tick[0])
    expert, hold, lift = success
    accepted = height_ok & expert & ~hold & ~lift & ~invalid.any(0)
    qualified = [np.flatnonzero(accepted & (staged == stage)) for stage in range(4)]
    if any(len(indices) == 0 for indices in qualified):
        raise RuntimeError(f"No qualified rows in a phase: {[len(indices) for indices in qualified]}")
    counts = [len(indices) for indices in qualified]
    if args.balance:
        # Maximum distinct goals in each phase. Use additional waypoints for a
        # goal only after taking one from every route that produced that phase.
        rng = np.random.default_rng(829_093)
        cap = min(counts)
        selected = [select_stage_rows(indices, case_id, strata, cap, rng) for indices in qualified]
    else:
        selected = qualified
    rows = np.concatenate(selected)
    with np.load(args.candidate, allow_pickle=False) as bank:
        payload = {
            key: bank[key] if key in METADATA else bank[key][rows] for key in bank.files if key != "flat_targets"
        }
        payload["expert_success_tick"] = tick[0, rows]
        approach = np.flatnonzero(payload["reset_stage"] == 0)
        if strata is not None:
            _, unique = np.unique(payload["case_id"][approach], return_index=True)
            approach = approach[np.sort(unique)]
        payload["flat_targets"] = payload["target"][approach]
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(args.output)
    report = {
        "archive": str(args.output),
        "sha256": sha256(args.output),
        "source_sha256": sha256(args.candidate),
        "route_sha256": sha256(args.route),
        "tested": len(accepted),
        "accepted": int(accepted.sum()),
        "stages": [
            {
                "stage": stage,
                "tested": int((staged == stage).sum()),
                **{name: int((values & (staged == stage)).sum()) for name, values in zip(RUN, success, strict=True)},
                "invalid": int((invalid.any(0) & (staged == stage)).sum()),
                "qualified": len(qualified[stage]),
                "published": len(selected[stage]),
                "distinct_goals": int(len(np.unique(case_id[selected[stage]]))),
            }
            for stage in range(4)
        ],
        "published": len(rows),
        "elapsed_s": time.monotonic() - start,
    }
    if args.recheck:
        report["rechecked_in_shuffled_trays"] = rechecked
    if args.max_column_height is not None:
        report["max_column_height_m"] = args.max_column_height
        report["rejected_column_height"] = int((~height_ok).sum())
    if strata is not None:
        report["strata"] = [
            {
                "stratum": int(value),
                "tested": int((strata == value).sum()),
                "qualified": int((accepted & (strata == value)).sum()),
                "published": int((strata[rows] == value).sum()),
                "distinct_goals": int(len(np.unique(case_id[rows[strata[rows] == value]]))),
            }
            for value in np.unique(strata)
        ]
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
