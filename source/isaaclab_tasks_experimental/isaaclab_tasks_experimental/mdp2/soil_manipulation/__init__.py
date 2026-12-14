# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Goal-conditioned Franka soil manipulation on MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-Franka-Soil-Manipulation-HeightField-MDP2",
    entry_point=f"{__name__}.env:SoilManipulationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config:SoilManipulationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.config:SoilTeacherPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-Franka-Soil-Manipulation-MPM-MDP2",
    entry_point=f"{__name__}.mpm:MpmSoilManipulationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mpm:MpmSoilManipulationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.mpm:MpmSoilTeacherPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
