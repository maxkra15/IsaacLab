# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the learned joint policy on one or more user-provided absolute height maps."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from pair_eval import TASK, collect, digest, load_actor, make_cfg, tensor

from isaaclab.app import launch_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="NumPy .npy array of height in metres on the tray's 28 x 32 grid.")
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Write physical endpoint and score arrays to .npz.")
    parser.add_argument("--arch", choices=("timed", "mixture"), default="timed")
    parser.add_argument("--steps", type=int, help="Number of 15 Hz control steps to execute.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    target = np.load(args.target, allow_pickle=False)
    if isinstance(target, np.ndarray) and target.ndim == 2:
        target = target[None]
    if (
        not isinstance(target, np.ndarray)
        or target.ndim != 3
        or target.shape[1:] != (28, 32)
        or len(target) == 0
        or not np.issubdtype(target.dtype, np.floating)
        or not np.isfinite(target).all()
    ):
        parser.error("Supply an array of finite heights in metres with shape (28, 32) or (batch, 28, 32).")
    steps = args.steps if args.steps is not None else (258 if args.arch == "mixture" else 126)
    if steps < 1 or args.output.suffix != ".npz":
        parser.error("Specify a positive number of controls and an .npz output.")
    flat_sha = digest(args.flat_state)
    cfg = make_cfg(args.flat_state, len(target), steps, 9081, args.device)
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
        actor = load_actor(args.arch, args.checkpoint, game, flat_sha)
        result = collect(game, tensor(target, game.unwrapped.device), steps, actor=actor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    initial, final = [1000 * np.abs(result[key] - target).mean((1, 2)) for key in ("flat", "end")]
    np.savez_compressed(
        args.output,
        target=target,
        initial=result["flat"],
        achieved=result["end"],
        initial_mae_mm=initial,
        final_mae_mm=final,
        success=result["success"],
        invalid=result["invalid"],
        control_hz=15,
        checkpoint_sha256=digest(args.checkpoint),
        flat_state_sha256=flat_sha,
    )
    print(json.dumps(dict(trials=len(target), success=int(result["success"].sum()), final_mae_mm=final.tolist())))


if __name__ == "__main__":
    main()
