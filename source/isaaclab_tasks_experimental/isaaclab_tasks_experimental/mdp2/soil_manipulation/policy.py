# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded exploration around the measured arm position."""

import torch
from rsl_rl.modules import SquashedGaussianDistribution
from torch import nn

_LOGIT_LIMIT = 3.0


class JointDistribution(SquashedGaussianDistribution):
    """Start with a centered joint offset while retaining the configured exploration variance."""

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        super().init_mlp_weights(mlp)
        nn.init.zeros_(mlp.output_layer.weight[: self.output_dim])
        nn.init.zeros_(mlp.output_layer.bias[: self.output_dim])

    def update(self, mlp_output: torch.Tensor) -> None:
        """Keep the squashed samples invertible at the teacher's exploration scale."""
        # PPO reconstructs sampled logits with atanh. Saturated actions otherwise lose
        # enough precision to overflow the likelihood ratio at small exploration scales.
        super().update(mlp_output.clamp(-_LOGIT_LIMIT, _LOGIT_LIMIT))

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Apply the same bound during deterministic evaluation."""
        return super().deterministic_output(mlp_output.clamp(-_LOGIT_LIMIT, _LOGIT_LIMIT))

    def as_deterministic_output_module(self) -> nn.Module:
        """Preserve the inference bound in exported policies."""
        return nn.Sequential(nn.Hardtanh(-_LOGIT_LIMIT, _LOGIT_LIMIT), super().as_deterministic_output_module())
