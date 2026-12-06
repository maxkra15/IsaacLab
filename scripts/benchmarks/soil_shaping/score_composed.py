# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate each frozen two-stroke target, including both shaped regions and control policies."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from composed import composed_path
from warm_start import score

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--whole-bed-only", action="store_true", help="Ablate the per-region completion gate.")
    parser.add_argument("--model", choices=("HeightField", "MPM"), default="HeightField")
    parser.add_argument("--case-ids", type=int, nargs="+")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("policy", "shuffled", "zero", "teacher"),
        default=["policy", "shuffled", "zero", "teacher"],
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bed_hash = hashlib.sha256(args.flat_state.read_bytes()).hexdigest()
    with np.load(args.targets) as data:
        case_ids = data["case_id"]
        if len(np.unique(case_ids)) != len(case_ids):
            parser.error("The target archive contains duplicate case IDs.")
        by_id = {int(case): row for row, case in enumerate(case_ids)}
        selected = list(by_id) if args.case_ids is None else args.case_ids
        if len(set(selected)) != len(selected) or not set(selected).issubset(by_id):
            parser.error("Use distinct --case-ids present in the selected target archive.")
        if "shuffled" in args.conditions and len(selected) < 2:
            parser.error("The shuffled control needs at least two different goals.")
        rows = np.array([by_id[case] for case in selected], dtype=np.intp)
        ids, targets, design = (
            torch.as_tensor(data[k][rows], device="cuda:0") for k in ("case_id", "target", "design")
        )
        first_pass = torch.as_tensor(data["first_pass_surface"][rows], device="cuda:0")
        if "flat_state_sha256" in data and str(data["flat_state_sha256"]) != bed_hash:
            parser.error("Use the settled flat bed that generated the physical targets.")
    job = "IsaacContrib-Franka-SandShape-" + args.model
    cfg = parse_env_cfg(job, device="cuda:0", num_envs=len(ids))
    cfg.seed, cfg.flat_state_file = 42, str(args.flat_state.resolve())
    cfg.require_pass_progress = not args.whole_bed_only
    if args.model == "MPM":
        cfg.window_particle_capacity = 160_000
        cfg.footprint_capacity = 66_000
        cfg.sparse_reserve_per_world = (32_768, 2_048, 64, 32)
        cfg.rigid_contact_nodes_per_tray = 32_768
    runner_cfg = load_cfg_from_registry(job, "rsl_rl_cfg_entry_point")
    runner_cfg.device = cfg.sim.device
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("infos") or {}
    if metadata.get("flat_state_sha256", bed_hash) != bed_hash:
        parser.error("Use the measured flat bed associated with the checkpoint.")
    # Online SAC checkpoints may omit experiment metadata. The final linear layer is the action distribution.
    layers = sorted(
        (int(key.split(".")[1]), weight.shape[0])
        for key, weight in checkpoint["actor_state_dict"].items()
        if key.startswith("mlp.") and key.endswith(".weight")
    )
    runner_cfg.actor.hidden_dims = [width for _, width in layers[:-1]]
    if not runner_cfg.actor.hidden_dims:
        parser.error("The checkpoint has no hidden MLP layers.")
    if "actor_hidden_dims" in metadata and list(metadata["actor_hidden_dims"]) != runner_cfg.actor.hidden_dims:
        parser.error("The recorded actor architecture is inconsistent with its MLP weights.")
    del checkpoint
    summary = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "model": args.model,
        "actor_hidden_dims": runner_cfg.actor.hidden_dims,
        "flat_state_sha256": bed_hash,
        "whole_bed_only": args.whole_bed_only,
    }
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(job, cfg=cfg) as game:
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, runner_cfg), runner_cfg, inference=True)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=cfg.sim.device)
        actor = runner.get_inference_policy(device=cfg.sim.device)
        all_cases = torch.ones_like(ids, dtype=torch.bool)
        for condition in args.conditions:
            guard = getattr(game.unwrapped, "validate_rollouts", None)
            with guard(32) if guard else nullcontext():
                summary[condition] = score(
                    game,
                    actor,
                    targets,
                    all_cases,
                    ids,
                    condition,
                    design,
                    args.output,
                    path_builder=lambda env, d: (*composed_path(env, d), None),
                    snapshot_at=117,
                    pass_reference=None if args.whole_bed_only else first_pass,
                )
            print(condition, summary[condition], flush=True)
            (args.output / "result.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
