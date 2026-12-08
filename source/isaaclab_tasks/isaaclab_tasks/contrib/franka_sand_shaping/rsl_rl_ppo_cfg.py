# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from contextlib import nullcontext

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlRNNModelCfg

from .shape_task import RESET_STAGE_NAMES


@configclass
class FrankaSandShapePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Initial PPO configuration for heightmap-conditioned control."""

    num_steps_per_env = 32
    max_iterations = 2000
    init_at_random_ep_len = False
    save_interval = 25
    experiment_name = "franka_sand_shape"
    clip_actions = 1.0
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.20),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=4,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.997,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


class SoilJointPPO(PPO):
    """Report completed episodes across all ranks, counting flat and contact starts separately."""

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        algorithm = PPO.construct_algorithm(obs, env, cfg, device)
        task = env.unwrapped.shape_task
        algorithm._totals = {"Soil": task.episode_totals}
        if task.contact_episode_totals is not None:
            algorithm._totals["SoilContact"] = task.contact_episode_totals
        if task.stage_episode_totals is not None:
            for name, totals in zip(RESET_STAGE_NAMES, task.stage_episode_totals.unbind(), strict=True):
                algorithm._totals[f"Soil{name}"] = totals
        algorithm._previous = torch.zeros_like(torch.stack(tuple(algorithm._totals.values())))
        algorithm._windows = 0
        return algorithm

    def update(self):
        losses, stats = super().update()
        self._windows += 1
        if self._windows % 10:
            return losses, stats
        totals = torch.stack(tuple(self._totals.values()))
        counts = totals - self._previous
        self._previous.copy_(totals)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(counts)
        panels = dict(zip(self._totals, counts, strict=True))
        if "SoilContact" in panels:
            panels["SoilFlat"] = panels["Soil"] - panels["SoilContact"]
        for label, values in zip(panels, torch.stack(tuple(panels.values())).tolist(), strict=True):
            n, success, invalid, initial, final, progress = values
            stats[f"{label}/completed_episodes"] = n
            if n:
                stats[f"{label}/success_rate"] = success / n
                stats[f"{label}/invalid_rate"] = invalid / n
                stats[f"{label}/initial_mae_mm"] = initial / n
                stats[f"{label}/final_mae_mm"] = final / n
                stats[f"{label}/relative_improvement"] = progress / n
        return losses, stats


@configclass
class FrankaSoilManipulationPPORunnerCfg(FrankaSandShapePPORunnerCfg):
    """Train bounded joint increments on procedural height-field cuts."""

    num_steps_per_env = 64
    experiment_name = "franka_soil_manipulation"
    clip_actions = None
    actor = replace(
        FrankaSandShapePPORunnerCfg().actor,
        distribution_cfg=RslRlMLPModelCfg.SquashedGaussianDistributionCfg(
            init_std=0.2, std_range=(0.03, 0.5), action_range=(-1.0, 1.0)
        ),
    )
    algorithm = replace(
        FrankaSandShapePPORunnerCfg().algorithm,
        class_name=f"{__package__}.rsl_rl_ppo_cfg:SoilJointPPO",
        gamma=0.99,
        # RSL-RL reports the entropy of the Gaussian before squashing.
        entropy_coef=0.0,
    )


class SoilJointRunner(OnPolicyRunner):
    """Initialize absolute joint means at the reset pose and check MPM faults at rollout boundaries."""

    def __init__(self, env, *args, **kwargs):
        if not env.unwrapped.cfg.absolute_joint_positions:
            raise ValueError("The joint-position actor requires env.absolute_joint_positions=true.")
        super().__init__(env, *args, **kwargs)
        if self.cfg["algorithm"]["gamma"] != env.unwrapped.cfg.shaping_discount:
            raise ValueError("Use the same discount for the soil progress reward and the PPO return.")
        arm = env.unwrapped
        actor = self.alg.get_policy()
        head = actor.mlp[-1]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(arm._joint_target[0])
            if getattr(arm.cfg, "contact_reset_file", None) and not actor.is_recurrent:
                # Each tray has its own servo reference at reset. Initialize seven ordinary ELU
                # channels as identity maps on the Panda joint range. All weights remain trainable.
                if self.cfg["actor"]["activation"] != "elu" or self.cfg["actor"]["obs_normalization"]:
                    raise ValueError("Contact-start initialization requires unnormalized joint inputs and ELU.")
                eye = torch.eye(7, device=head.weight.device)
                layers = [layer for layer in actor.mlp if isinstance(layer, torch.nn.Linear)]
                for layer in layers[:-1]:
                    layer.weight[:7].zero_()
                    layer.weight[:7, :7].copy_(eye)
                    layer.bias[:7].zero_()
                # The tracking observation stores (held reference - measured angle) / step size.
                layers[0].weight[:7, 14:21].copy_(eye * arm.cfg.joint_position_step)
                layers[0].bias[:7].fill_(4.0)
                head.weight[:, :7].copy_(eye)
                head.bias.fill_(-4.0)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        validate = getattr(self.env.unwrapped, "validate_rollouts", None)
        with validate(self.cfg["num_steps_per_env"]) if validate else nullcontext():
            super().learn(num_learning_iterations, init_at_random_ep_len)


@configclass
class FrankaSoilJointPPORunnerCfg(FrankaSandShapePPORunnerCfg):
    """One absolute joint-angle action per observation, trained from the surface goal reward."""

    class_name = f"{__package__}.rsl_rl_ppo_cfg:SoilJointRunner"
    experiment_name = "franka_soil_joint_feedback"
    clip_actions = None
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.10),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[128, 64], activation="elu", obs_normalization=False)
    algorithm = replace(
        FrankaSandShapePPORunnerCfg().algorithm, class_name=f"{__package__}.rsl_rl_ppo_cfg:SoilJointPPO", gamma=0.99
    )


@configclass
class FrankaSoilJointGRURunnerCfg(FrankaSoilJointPPORunnerCfg):
    """Use a single recurrent actor layer with the same critic, reward and action interface."""

    actor = RslRlRNNModelCfg(
        rnn_type="gru",
        rnn_hidden_dim=64,
        rnn_num_layers=1,
        hidden_dims=[64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.10),
    )
