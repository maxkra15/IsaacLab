# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with Gaussian arm actions and a Bernoulli gripper."""

import torch
import torch.nn as nn
from rsl_rl.modules.distribution import GaussianDistribution
from torch.distributions import Bernoulli, Normal

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


class _StackDeterministicOutput(nn.Module):
    """Convert the gripper logit into the physical binary action during export."""

    def forward(self, output: torch.Tensor) -> torch.Tensor:
        gripper = torch.where(
            output[..., -1:] >= 0.0,
            torch.ones_like(output[..., -1:]),
            -torch.ones_like(output[..., -1:]),
        )
        return torch.cat((output[..., :-1], gripper), dim=-1)


class StackGaussianDistribution(GaussianDistribution):
    """Sample seven continuous joint residuals and a signed binary gripper action."""

    def __init__(
        self,
        output_dim: int,
        init_std: float = 0.45,
        std_range: tuple[float, float] = (0.15, 0.65),
        std_type: str = "scalar",
        **kwargs,
    ) -> None:
        if output_dim < 2:
            raise ValueError("StackGaussianDistribution requires arm outputs followed by one gripper output.")
        if len(std_range) != 2 or std_range[0] <= 0.0 or std_range[0] >= std_range[1]:
            raise ValueError("std_range must contain positive, increasing lower and upper bounds.")
        if not std_range[0] < init_std < std_range[1]:
            raise ValueError("init_std must lie strictly inside std_range.")
        if std_type != "scalar":
            raise ValueError("StackGaussianDistribution supports only scalar standard-deviation parameters.")
        super().__init__(output_dim, init_std=init_std, std_type=std_type, **kwargs)
        self.std_range = (float(std_range[0]), float(std_range[1]))
        self._arm_distribution: Normal | None = None
        self._gripper_distribution: Bernoulli | None = None
        # Store unconstrained logits to retain gradients near both std bounds.
        initial_fraction = (init_std - self.std_range[0]) / (self.std_range[1] - self.std_range[0])
        initial_logit = torch.logit(torch.tensor(initial_fraction, dtype=self.std_param.dtype))
        with torch.no_grad():
            self.std_param.fill_(initial_logit)

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the continuous-arm and categorical-gripper distributions."""
        minimum_std, maximum_std = self.std_range
        arm_std = minimum_std + (maximum_std - minimum_std) * torch.sigmoid(self.std_param[:-1])
        self._arm_distribution = Normal(mlp_output[..., :-1], arm_std)
        self._gripper_distribution = Bernoulli(logits=mlp_output[..., -1:])

    def sample(self) -> torch.Tensor:
        """Sample joint deltas and the exact binary gripper command."""
        gripper_open = self._gripper_distribution.sample()
        return torch.cat((self._arm_distribution.sample(), 2.0 * gripper_open - 1.0), dim=-1)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Return arm means and the most likely physical gripper command."""
        return _StackDeterministicOutput()(mlp_output)

    def as_deterministic_output_module(self) -> nn.Module:
        """Return the export module implementing the same binary decision."""
        return _StackDeterministicOutput()

    @property
    def mean(self) -> torch.Tensor:
        """Return arm means and the expected signed gripper command."""
        gripper_mean = 2.0 * self._gripper_distribution.probs - 1.0
        return torch.cat((self._arm_distribution.mean, gripper_mean), dim=-1)

    @property
    def std(self) -> torch.Tensor:
        """Return arm standard deviations and signed-Bernoulli spread."""
        gripper_std = 2.0 * torch.sqrt(self._gripper_distribution.probs * (1.0 - self._gripper_distribution.probs))
        return torch.cat((self._arm_distribution.stddev, gripper_std), dim=-1)

    @property
    def entropy(self) -> torch.Tensor:
        """Return the joint Gaussian-plus-Bernoulli entropy."""
        return self._arm_distribution.entropy().sum(dim=-1) + self._gripper_distribution.entropy().sum(dim=-1)

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Return parameters required for the mixed-distribution KL."""
        return self._arm_distribution.mean, self._arm_distribution.stddev, self._gripper_distribution.logits

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact physical continuous/binary action."""
        arm_log_prob = self._arm_distribution.log_prob(outputs[..., :-1]).sum(dim=-1)
        gripper_open = (outputs[..., -1:] >= 0.0).to(outputs.dtype)
        return arm_log_prob + self._gripper_distribution.log_prob(gripper_open).sum(dim=-1)

    def kl_divergence(
        self,
        old_params: tuple[torch.Tensor, ...],
        new_params: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Return ``KL(old || new)`` for both action families."""
        old_arm_mean, old_arm_std, old_gripper_logits = old_params
        new_arm_mean, new_arm_std, new_gripper_logits = new_params
        arm_kl = torch.distributions.kl_divergence(
            Normal(old_arm_mean, old_arm_std),
            Normal(new_arm_mean, new_arm_std),
        ).sum(dim=-1)
        # Evaluate Bernoulli KL in logit space to avoid saturation in probability space.
        old_gripper_probability = torch.sigmoid(old_gripper_logits)
        gripper_kl = (
            old_gripper_probability * (old_gripper_logits - new_gripper_logits)
            - torch.nn.functional.softplus(old_gripper_logits)
            + torch.nn.functional.softplus(new_gripper_logits)
        ).sum(dim=-1)
        gripper_kl.clamp_min_(0.0)
        return arm_kl + gripper_kl


@configclass
class StackGaussianDistributionCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    """Bounded Gaussian arm exploration with a Bernoulli gripper."""

    class_name: str = f"{__name__}:StackGaussianDistribution"
    std_range: tuple[float, float] = (0.15, 0.65)


@configclass
class FrankaStackPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO configuration for the order-invariant three-cube Franka stack task."""

    num_steps_per_env = 32
    max_iterations = 10_000
    save_interval = 100
    experiment_name = "franka_stack"
    clip_actions = 1.0
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=StackGaussianDistributionCfg(init_std=0.45),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=16,
        learning_rate=1.0e-4,
        schedule="fixed",
        # Preserve terminal reward across the two picks at 50 Hz.
        gamma=0.999,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
