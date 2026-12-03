# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Settle a full Franka tabletop and save the common initial state for training and replay."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import configure_sand_resolution
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def main():
    """Prepare a single flat bed with the fully active MPM solver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("datasets/franka_sand_stroke/flat.npz"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--voxel-size", type=float, default=0.006, help="MPM grid spacing in meters.")
    parser.add_argument("--particles-per-cell", type=float, default=2.0, help="Samples per grid cell along each axis.")
    parser.add_argument("--seed", type=int, default=831)
    args = parser.parse_args()

    task = "IsaacContrib-Franka-SandShape-Workspace"
    cfg = parse_env_cfg(task, device=args.device, num_envs=1)
    cfg.scene.media.spawn.particles_per_cell = args.particles_per_cell
    configure_sand_resolution(cfg, args.voxel_size)
    cfg.seed = args.seed
    cfg.terminate_on_success = False

    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), torch.inference_mode():
        with gym.make(task, cfg=cfg) as game:
            game.reset(seed=cfg.seed)
            # The constructor settles the full bed at the home pose. Match the six additional
            # 30 Hz hold commands used to prepare the starting state of the recorded stroke.
            hold = torch.zeros(game.action_space.shape, device=args.device)
            for _ in range(6):
                _, _, terminated, truncated, _ = game.step(hold)
                if (terminated | truncated).any():
                    raise RuntimeError("The arm left the valid workspace while preparing the flat bed.")
            state = game.unwrapped.get_shape_reset_snapshot()
    if not all(np.isfinite(values).all() for values in state.values()):
        raise RuntimeError("The full MPM simulation produced a nonfinite reset state.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / "flat.npz"
        np.savez_compressed(path, **state)
        path.replace(args.output)
    print(f"Saved {len(state['particles']):,} settled particles to {args.output}.")


if __name__ == "__main__":
    main()
