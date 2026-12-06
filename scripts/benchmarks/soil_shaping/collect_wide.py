# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect wider paired motions while reserving forward-parallel pairs as a separate test."""

import argparse
import hashlib
from pathlib import Path

import gymnasium as gym
import numpy as np
from composed import collect_composed, design_cases

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--base-training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-train", type=int, default=2304)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--resume-training", type=Path, help="Reuse a contiguous prefix of this wide training design.")
    parser.add_argument("--test-offset", type=int, default=0, help="First reserved oblique and parallel test index.")
    parser.add_argument("--num-parallel", type=int, default=24)
    args = parser.parse_args()
    if not 0 < args.batch_size <= args.num_train < 100_000:
        parser.error("Use a positive batch size no greater than the training partition.")
    if not args.num_parallel > 0 or args.test_offset < 0 or args.test_offset + max(48, args.num_parallel) > 100_000:
        parser.error("Selected test IDs must fit their reserved partition.")
    args.output.mkdir(parents=True, exist_ok=True)
    bed_hash = hashlib.sha256(args.flat_state.read_bytes()).hexdigest()
    task = "IsaacContrib-Franka-SandShape-HeightField"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.batch_size)
    cfg.seed, cfg.flat_state_file = 42, str(args.flat_state.resolve())
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        for block, (name, count) in enumerate(
            (("training", args.num_train), ("validation", 48), ("heldout", 48), ("parallel", args.num_parallel)),
            start=4,
        ):
            parts = []
            first = 0
            if block == 4 and args.resume_training:
                with np.load(args.resume_training) as old:
                    first = len(old["case_id"])
                    if (
                        first > count
                        or str(old["flat_state_sha256"]) != bed_hash
                        or not np.array_equal(old["case_id"], 400000 + np.arange(first))
                    ):
                        raise ValueError("Wide training resume requires a contiguous prefix on the same bed.")
                    parts.append({k: old[k] for k in old.files if k != "flat_state_sha256"})
            for start in range(first, count, args.batch_size):
                n = min(args.batch_size, count - start)
                ids = start + block * 100000 + np.arange(n)
                if block >= 6:
                    ids += args.test_offset
                design = design_cases(np.pad(ids, (0, args.batch_size - n), mode="edge"), cfg.sim.device)
                measured = collect_composed(game, design)
                part = {
                    k: v[:n].cpu().numpy() for k, v in measured.items() if block == 4 or k not in ("prefix", "labels")
                }
                part.update(case_id=ids, design=design[:n].cpu().numpy(), family=design[:n, 0].long().cpu().numpy())
                parts.append(part)
                print("Collected", name, start, n, int(part["valid"].sum()), flush=True)
            data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
            if block != 4 or not args.resume_training:
                np.savez_compressed(args.output / (name + "_surfaces.npz"), **data, flat_state_sha256=bed_hash)
            if block == 4:
                with np.load(args.base_training) as base:
                    if str(base["flat_state_sha256"]) != bed_hash or not (base["case_id"] // 100000 == 0).all():
                        raise ValueError("Expected the original training cases on the same bed.")
                    keys = ("prefix", "labels", "case_id", "first_pass_surface", "target", "initial_surface", "valid")
                    combined = {k: np.concatenate((base[k], data[k])) for k in keys}
                np.savez_compressed(args.output / "combined_train.npz", **combined, flat_state_sha256=bed_hash)


if __name__ == "__main__":
    main()
