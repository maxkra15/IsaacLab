# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka cube stacking with MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-Stack-Cube-Franka-MDP2",
    entry_point=f"{__name__}.franka_stack_env:FrankaStackEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_env_cfg:FrankaStackEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:FrankaStackPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
