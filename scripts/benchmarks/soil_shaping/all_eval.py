# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate every replayable request in a frozen flat-bed benchmark archive."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from pair_eval import TASK, collect, digest, load_actor, make_cfg, take_cases, tensor

from isaaclab.app import launch_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arch", choices=("timed", "ppo", "gru", "mixture"), default="timed")
    parser.add_argument(
        "--both-halves", action="store_true", help="Require success individually on both sides of the bed."
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=9081)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    flat_sha = digest(args.flat_state)
    data = take_cases([args.archive], flat_sha)
    with np.load(args.archive, allow_pickle=False) as archive:
        family_names = archive.get("family_names", ())
    steps = data["joints"].shape[1] + 12
    cfg = make_cfg(args.flat_state, len(data["ids"]), steps, args.seed, args.device)
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
        env = game.unwrapped
        requests = tensor(data["target"], env.device)
        reference = collect(game, requests, steps, route=tensor(data["joints"], env.device))
        actor = load_actor(args.arch, args.checkpoint, game, flat_sha)
        policy = collect(game, requests, steps, actor=actor)
    np.testing.assert_allclose(reference["flat"], data["flat"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(policy["flat"], reference["flat"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(policy["q0"], reference["q0"], rtol=0, atol=1e-6)
    qualified = reference["success"]
    if args.both_halves:
        initial = np.abs(data["target"] - reference["flat"]).reshape(len(qualified), 2, -1).mean(-1)
        for result in (reference, policy):
            current = np.abs(data["target"] - result["end"]).reshape(len(qualified), 2, -1).mean(-1)
            result["success"] &= (initial > 1e-6).all(-1) & (current <= 0.45 * initial).all(-1)
    if not qualified.any():
        raise RuntimeError("None of the recorded references reproduced its target.")
    initial_error = 1000 * np.abs(data["target"] - reference["flat"]).mean((-1, -2))
    final_error = 1000 * np.abs(data["target"] - policy["end"]).mean((-1, -2))
    report = {
        "archive_sha256": digest(args.archive),
        "checkpoint_sha256": digest(args.checkpoint),
        "flat_sha256": flat_sha,
        "steps": steps,
        "rollouts": len(qualified),
        "physically_qualified": int(qualified.sum()),
        "families": {},
        "case_ids": data["ids"].tolist(),
        "family": data["family"].tolist(),
        "reference_success": qualified.tolist(),
        "policy_success": policy["success"].tolist(),
        "policy_final_error_mm": final_error.tolist(),
    }
    selection = {"all": qualified}
    for family in np.unique(data["family"][qualified]):
        if 0 <= family < len(family_names):
            selection[str(family_names[family])] = qualified & (data["family"] == family)
    for label, mask in selection.items():
        report["families"][label] = {
            "successes": int(policy["success"][mask].sum()),
            "num_cases": int(mask.sum()),
            "first_contact": int((policy["first_control"][mask] >= 0).sum()),
            "mean_initial_error_mm": float(initial_error[mask].mean()),
            "mean_final_error_mm": float(final_error[mask].mean()),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["families"], indent=2))


if __name__ == "__main__":
    main()
