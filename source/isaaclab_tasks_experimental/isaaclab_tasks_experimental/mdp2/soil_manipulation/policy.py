# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded exploration around the measured arm position."""

from rsl_rl.modules import SquashedGaussianDistribution
from torch import nn


class JointDistribution(SquashedGaussianDistribution):
    """Start with a centered joint offset while retaining the configured exploration variance."""

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        super().init_mlp_weights(mlp)
        nn.init.zeros_(mlp.output_layer.weight[: self.output_dim])
        nn.init.zeros_(mlp.output_layer.bias[: self.output_dim])
