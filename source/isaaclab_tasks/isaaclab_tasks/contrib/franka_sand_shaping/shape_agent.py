# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native graph-captured SAC for the two target-height-map tasks."""

from contextlib import nullcontext

import torch
from rsl_rl.algorithms import SAC
from rsl_rl.runners import OffPolicyRunner

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlQMLPModelCfg, RslRlSacAlgorithmCfg, RslRlSacRunnerCfg


class SoilShapeSAC(SAC):
    """Attach physical episode and capture metrics to the native SAC logger."""

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        if cfg["algorithm"]["gamma"] != env.unwrapped.cfg.shaping_discount:
            raise ValueError("The learner and potential shaping must use the same discount.")
        algorithm = SAC.construct_algorithm(obs, env, cfg, device)
        algorithm._task = env.unwrapped.shape_task
        algorithm._window = getattr(env.unwrapped, "training_window", None)
        algorithm._last_totals = torch.zeros_like(algorithm._task.episode_totals)
        algorithm._windows = 0
        return algorithm

    def update(self):
        losses, stats = super().update()
        stats["Capture/actor_graphs"] = sum(item.graph is not None for item in self._act_graphs.values())
        stats["Capture/replay_graph"] = int(
            self._process_env_step_graph is not None and self._process_env_step_graph.graph is not None
        )
        stats["Capture/learner_graphs"] = sum(item.graph is not None for item in self._update_graphs.values())
        self._windows += 1
        if self._windows != 1 and self._windows % 25:
            return losses, stats
        counts = self._task.episode_totals - self._last_totals
        self._last_totals.copy_(self._task.episode_totals)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(counts)
        if self._window is not None:
            peak = self._window.peak_particle_demand
            if self.is_multi_gpu:
                global_peak = counts.new_tensor(peak, dtype=torch.int32)
                torch.distributed.all_reduce(global_peak, op=torch.distributed.ReduceOp.MAX)
                peak = global_peak.item()
            stats["MPM/peak_particle_demand"] = peak
            stats["MPM/particle_capacity"] = self._window.cap
        n, successes, failures, start, end, improvement = counts.tolist()
        stats["Soil/completed_episodes"] = n
        if n:
            stats.update(
                {
                    "Soil/success_rate": successes / n,
                    "Soil/invalid_rate": failures / n,
                    "Soil/initial_mae_mm": start / n,
                    "Soil/final_mae_mm": end / n,
                    "Soil/relative_improvement": improvement / n,
                }
            )
        return losses, stats


class SoilShapeRunner(OffPolicyRunner):
    """Validate streamed MPM at rollout boundaries before updates consume the collected transitions."""

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        validate = getattr(self.env.unwrapped, "validate_rollouts", None)
        with validate(self.cfg["num_steps_per_env"]) if validate else nullcontext():
            super().learn(num_learning_iterations, init_at_random_ep_len)


@configclass
class FrankaSoilShapeSACCfg(RslRlSacRunnerCfg):
    """Use identical control, replay, entropy and optimizer settings across the soil models."""

    class_name = f"{__package__}.shape_agent:SoilShapeRunner"
    num_steps_per_env = 8
    max_iterations = 5000
    save_interval = 100
    init_at_random_ep_len = False
    experiment_name = "franka_soil_shape"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.SquashedGaussianDistributionCfg(action_range=(-1.0, 1.0)),
    )
    critic = RslRlQMLPModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlSacAlgorithmCfg(
        class_name=f"{__package__}.shape_agent:SoilShapeSAC",
        gamma=0.99,
        num_updates=4,
        batch_size=256,
        num_warmup_transitions=1024,
        replay_buffer_capacity=131_072,
        max_replay_memory_fraction=0.15,
        reward_normalization=False,
        use_cuda_graph=True,
        init_alpha=0.005,
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        alpha_learning_rate=1e-4,
    )
