# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test whether a learned joint policy distinguishes two achievable soil outcomes at the same start."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from joint_goal_policy import digest, report_result, rollout
from train_hindsight import load_policy

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.surface_goals import (
    cut_goal_statistics,
    surface_cut_mask,
    surface_goal_statistics,
    surface_receiver_mask,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = "IsaacContrib-Franka-SandShape-HeightField"


def physical_pairs(archive, bank):
    """Return rows for near-bed starts replayed with multiple independent exploration paths."""
    near = np.flatnonzero(bank["reset_kind"] == 0)
    near_by_case = {case: row for case, row in zip(bank["case_id"][near], near, strict=True)}
    routes_by_case = {case: row for row, case in enumerate(archive["case_id"]) if case in near_by_case}
    cases = np.array(sorted(case for case in routes_by_case if (case ^ 1) in routes_by_case), dtype=np.int64)
    if not len(cases):
        raise ValueError("The evaluation bank must contain at least one complete paired near-bed start.")
    route_rows = np.array([routes_by_case[case] for case in cases])
    bank_rows = np.array([near_by_case[case] for case in cases])
    np.testing.assert_allclose(
        bank["joint_position"][bank_rows[::2]], bank["joint_position"][bank_rows[1::2]], atol=2e-3
    )
    np.testing.assert_allclose(bank["height"][bank_rows[::2]], bank["height"][bank_rows[1::2]], atol=1e-5)
    return cases, route_rows, bank_rows


def evaluate(args):
    signature = digest(args.flat_state)
    with (
        np.load(args.archive, allow_pickle=False) as data,
        np.load(args.reset_bank, allow_pickle=False) as bank,
    ):
        if any(str(item["flat_state_sha256"]) != signature or str(item["split"]) != "eval" for item in (data, bank)):
            raise ValueError("Use the evaluation bank and trajectories measured from the same flat snapshot.")
        cases, route_rows, bank_rows = physical_pairs(data, bank)
        tick = bank["control"][bank_rows]
        relative = data["joint_action"][route_rows]
        actions = np.zeros((len(cases), relative.shape[1] - int(tick.min()), 7), dtype=np.float32)
        for index, control in enumerate(tick):
            actions[index, : relative.shape[1] - control] = relative[index, control:]
        targets = bank["target"][bank_rows]
        np.testing.assert_array_equal(targets, data["goal"][route_rows])
        num_bank_rows = len(bank["case_id"])
        control_dt = float(bank["control_dt"])
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=len(cases))
    cfg.flat_state_file = str(args.flat_state)
    cfg.contact_reset_file = str(args.reset_bank)
    cfg.reset_bank_probability = 1.0
    cfg.binary_shape_reward = True
    cfg.flexible_shape_receivers = args.flexible_receivers
    cfg.cut_only_shape = args.cut_only
    cfg.observe_episode_time = args.observe_episode_time
    cfg.absolute_joint_positions = False
    cfg.integrate_joint_targets = True
    cfg.decimation = round(control_dt / cfg.sim.dt)
    cfg.episode_length_s = max(actions.shape[1] + 2, args.steps) * control_dt
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(TASK, cfg=cfg) as game,
        torch.inference_mode(),
    ):
        env = game.unwrapped
        goals = torch.as_tensor(targets, device=env.device)
        wrong = goals.reshape(-1, 2, *goals.shape[1:]).flip(1).reshape_as(goals)

        def run(**kwargs):
            # Reuse the ordinary bank reset path with a deterministic near-start assignment per lane.
            env._contact_draw_index.copy_(torch.arange(len(cases), device=env.device))
            env._contact_draws[: len(cases), 0] = (torch.as_tensor(bank_rows, device=env.device) + 0.5) / num_bank_rows
            return rollout(game, goals, **kwargs)

        records = {}
        if args.checkpoint:
            game.reset()
            actor = load_policy(args.checkpoint, env._get_observations()["policy"], env.device)
            records["policy"] = run(actor=actor)
            records["wrong_goal"] = run(actor=actor, wrong_goal=wrong)
        commands = torch.as_tensor(actions, device=env.device)
        # Integrated joint targets hold when the reference has finished.
        commands = torch.cat((commands, commands.new_zeros(len(cases), 1, 7)), dim=1)
        records["reference"] = run(command_path=commands)
        records["hold"] = run()
        cells = env._cells.cpu().numpy()
    for record in records.values():
        np.testing.assert_allclose(record["flat"], records["hold"]["flat"], atol=1e-6)
    panels = {name: report_result(state, targets, cells, np.ones(len(cases))) for name, state in records.items()}
    result = {
        "case_id": cases.tolist(),
        "flexible_receivers": args.flexible_receivers,
        "cut_only": args.cut_only,
        "rollouts": panels,
    }
    error_key = "final_mae_mm"
    error_label = "final MAE"
    if args.cut_only or args.flexible_receivers:
        error_key = "final_goal_error_mm"
        initial = torch.from_numpy(records["hold"]["flat"])
        target = torch.from_numpy(targets)
        if args.cut_only:
            region = surface_cut_mask(initial, target)
            score = cut_goal_statistics
            error_label = "mean cut error"
        else:
            region = surface_receiver_mask(initial, target)
            score = surface_goal_statistics
            error_label = "goal error"
        for name, state in records.items():
            error, _ = score(initial, target, torch.from_numpy(state["final"]), region)
            error = 1000 * error
            panels[name]["per_goal"][error_key] = [
                float(value) if np.isfinite(value) else None for value in error.numpy()
            ]
            panels[name]["mean_final_goal_error_mm"] = (
                float(error[torch.isfinite(error)].mean()) if error.isfinite().any() else None
            )
    if "policy" in panels:
        errors = {name: np.asarray(panel["per_goal"][error_key], dtype=float) for name, panel in panels.items()}
        margin_mm = 0.005
        distinguishes = (errors["policy"] + margin_mm < errors["hold"]) & (
            errors["policy"] + margin_mm < errors["wrong_goal"]
        )
        result["individual_goal_advantage"] = int(distinguishes.sum())
        result["mutual_goal_advantage_pairs"] = int(distinguishes.reshape(-1, 2).all(axis=1).sum())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, panel in panels.items():
        error = panel.get("mean_final_goal_error_mm", panel["mean_final_mae_mm"])
        displayed_error = f"{error:.3f} mm" if error is not None else "unavailable"
        print(
            f"{name}: {panel['successes']}/{len(cases)} successes, "
            f"{panel['first_contact']} contacts, {error_label} {displayed_error}",
            flush=True,
        )
    if "policy" in panels:
        print(f"Mutual goal advantage: {result['mutual_goal_advantage_pairs']}/{len(cases) // 2} pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reset-bank", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--observe-episode-time",
        action="store_true",
        help="Match the countdown input of policies trained with episode-time observations.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=64)
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument("--flexible-receivers", action="store_true")
    objective.add_argument("--cut-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
