# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO settings for local terrain feedback and joint-position control."""

from isaaclab.utils import configclass

from ..rsl_rl_ppo_cfg import FrankaSandShapePPORunnerCfg


@configclass
class FrankaSandStrokePPORunnerCfg(FrankaSandShapePPORunnerCfg):
    """Use the seven-joint Franka policy and validate streamed physics before each PPO update."""

    experiment_name = "franka_sandstroke"
    max_iterations = 5000
    class_name = f"{__package__}.runner:SandStrokeRunner"
