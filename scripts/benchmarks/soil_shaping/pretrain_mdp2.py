# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Initialize the soil PPO actor from verified, successful analytical rollouts."""

import argparse
from pathlib import Path

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import numpy as np
import torch

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


def main():
    """Fit joint offsets using only policy inputs, leaving the critic and PPO optimizer fresh."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--behavior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=917101)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    task = "Isaac-Franka-Soil-Manipulation-HeightField-MDP2"
    cfg = parse_env_cfg(task, device=args.device, num_envs=1)
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent.actor.distribution_cfg.init_std = 0.03
    cfg.seed = agent.seed = args.seed
    agent.device = args.device
    with np.load(args.behavior, allow_pickle=False) as data:
        obs = torch.as_tensor(data["obs"], device=args.device, dtype=torch.float32)
        actions = torch.as_tensor(data["target"], device=args.device, dtype=torch.float32)

    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        wrapped = wrap_rsl_rl_env(game, agent)
        runner = create_rsl_rl_runner(wrapped, agent)
        actor = runner.alg.get_policy()
        if obs.shape != (len(actions), actor.obs_dim) or actions.shape != (len(obs), wrapped.num_actions):
            raise ValueError("Expected one policy observation and seven joint offsets per sample.")
        if len(obs) < 2 or not torch.isfinite(obs).all() or not (actions.abs() <= 1.0).all():
            raise ValueError("Expected finite demonstrations and joint offsets in [-1, 1].")

        # Scale arm and depth features separately. Floor the deviation of quiet cells.
        center = obs.mean(0)
        scale = obs.std(0).clamp_min(0.16)
        scale[:21] = 0.1
        scale[7:14] = 0.018
        scale[21:28] = 0.03
        obs = (obs - center) / scale
        optimizer = torch.optim.Adam(actor.parameters(), lr=0.0006)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
        for _ in range(args.steps):
            ids = torch.randint(len(obs), (512,), device=args.device)
            features = obs[ids]
            means = actor({"policy": features + 0.01 * torch.randn_like(features)})
            loss = (means - actions[ids]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()

        # Fold this offline coordinate change into the first layer so PPO and deployment
        # use the same raw state, with no extra inference module or running statistics.
        with torch.no_grad():
            layer = actor.mlp[0]
            layer.weight.div_(scale)
            layer.bias.sub_(layer.weight @ center)
            raw = features * scale + center
            predicted = actor({"policy": raw})
            rmse = (predicted - actions[ids]).square().mean().sqrt()
            if not torch.isfinite(rmse):
                raise RuntimeError("Nonfinite behavioral fit.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**runner.alg.save(), "iter": 0, "infos": {"demonstrations": len(obs)}}, args.output)
        print(f"Saved {args.output} from {len(obs)} controls. Last-batch joint offset RMSE {float(rmse):.5f}.")


if __name__ == "__main__":
    main()
