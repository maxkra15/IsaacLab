# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from contextlib import nullcontext

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlRNNModelCfg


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


class SoilJointRunner(OnPolicyRunner):
    """Initialize absolute joint means at the reset pose and check MPM faults at rollout boundaries."""

    def __init__(self, env, *args, **kwargs):
        if not env.unwrapped.cfg.absolute_joint_positions:
            raise ValueError("The joint-position actor requires env.absolute_joint_positions=true.")
        super().__init__(env, *args, **kwargs)
        if self.cfg["algorithm"]["gamma"] != env.unwrapped.cfg.shaping_discount:
            raise ValueError("Use the same discount for the soil progress reward and the PPO return.")
        # A zero-radian mean is far from the workspace pose, particularly at the elbow.
        head = self.alg.get_policy().mlp[-1]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(env.unwrapped._joint_target[0])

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
    algorithm = replace(FrankaSandShapePPORunnerCfg().algorithm, gamma=0.99)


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
