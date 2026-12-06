# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit and evaluate a full-arm actor against disjoint physically achieved two-stroke surfaces."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from composed import collect_composed, design_cases
from warm_start import fit_phase_policy

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


def write_arrays(path, **data):
    np.savez_compressed(path, **{k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in data.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-train", type=int, default=768)
    parser.add_argument("--num-validation", type=int, default=48)
    parser.add_argument("--num-test", type=int, default=48)
    parser.add_argument("--num-parallel", type=int, default=12)
    parser.add_argument("--updates", type=int, default=30000)
    parser.add_argument(
        "--anneal", action="store_true", help="Quarter the fit rate at half and three-quarter training."
    )
    parser.add_argument("--wide", action="store_true", help="Resolve the broader contact region at 2 cm spacing.")
    parser.add_argument("--compact", action="store_true", help="Project the fixed target once per training case.")
    parser.add_argument("--dataset", type=Path, help="Fit a previously collected training partition.")
    args = parser.parse_args()
    if min(args.num_train, args.num_validation, args.num_test, args.num_parallel, args.updates) < 1:
        parser.error("Each partition and the optimizer require positive counts.")
    if max(args.num_train, args.num_validation, args.num_test, args.num_parallel) >= 100000:
        parser.error("Each design uses its own block of 100,000 IDs.")
    args.output.mkdir(parents=True, exist_ok=True)
    bed_hash = hashlib.sha256(args.flat_state.read_bytes()).hexdigest()
    counts = (args.num_train, args.num_validation, args.num_test, args.num_parallel)
    ids = torch.cat([torch.arange(n) + i * 100000 for i, n in enumerate(counts)])
    task = "IsaacContrib-Franka-SandShape-HeightField"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=2 if args.dataset else len(ids))
    cfg.seed, cfg.flat_state_file = 42, str(args.flat_state.resolve())
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent.device = cfg.sim.device
    torch.manual_seed(42)
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        env = game.unwrapped
        if args.dataset:
            with np.load(args.dataset) as data:
                if str(data["flat_state_sha256"]) != bed_hash or not np.isin(data["case_id"] // 100000, [0, 4]).all():
                    raise ValueError("Training requires the disjoint training partition and matching bed.")
                valid = data["valid"]
                tr = {
                    k: torch.as_tensor(data[k][valid], device=env.device)
                    for k in ("prefix", "labels", "initial_surface", "target", "first_pass_surface", "case_id")
                }
        else:
            design = design_cases(ids, env.device)
            data = collect_composed(game, design)
            ids = ids.to(env.device)
            train = (ids < 100000) & data["valid"]
            for i, name in enumerate(("training", "validation", "heldout", "parallel")):
                keep = ids // 100000 == i
                archive = dict(
                    case_id=ids[keep], design=design[keep], family=design[keep, 0].long(), flat_state_sha256=bed_hash
                )
                for k, value in data.items():
                    if i == 0 or k not in ("prefix", "labels"):
                        archive[k] = value[keep]
                write_arrays(args.output / (name + "_surfaces.npz"), **archive)
                print("Collected", name, int((keep & data["valid"]).sum()), "/", int(keep.sum()), flush=True)
            tr = {k: v[train] for k, v in data.items()}
            tr["case_id"] = ids[train]
        write_arrays(
            args.output / "training_goals.npz",
            case_id=tr["case_id"],
            first_pass_displacements_m=tr["first_pass_surface"] - tr["initial_surface"],
            displacements_m=tr["target"] - tr["initial_surface"],
            flat_state_sha256=bed_hash,
        )
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, agent), agent, inference=True)
        actor = runner.get_inference_policy(device=env.device)
        prefix = tr["prefix"]
        if args.compact:
            x, goals = prefix, tr["target"]
        else:
            height = tr["initial_surface"].flatten(1)[:, None]
            goal = tr["target"].flatten(1)[:, None]
            n = prefix.shape[1]
            x = torch.cat(
                (prefix, (height / 0.05).expand(-1, n, -1), ((goal - height) / 0.02).expand(-1, n, -1)), dim=2
            )
            goals = None
        loss, _ = fit_phase_policy(
            actor, x, tr["labels"], env, args.updates, anneal=args.anneal, targets=goals, wide=args.wide
        )
        actor.distribution.init_std = 0.01
        actor.distribution.init_mlp_weights(actor.mlp)
        info = dict(
            updates=args.updates,
            anneal=args.anneal,
            compact=args.compact,
            wide=args.wide,
            training_cases=len(prefix),
            loss=loss,
            seed=42,
            flat_state_sha256=bed_hash,
        )
        path = args.output / "model_0.pt"
        torch.save({**runner.alg.save(), "iter": 0, "infos": info.copy()}, path)
        info["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (args.output / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
        print("Completed fit", info, flush=True)


if __name__ == "__main__":
    main()
