# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Goal-conditioned tabletop sand shaping with a Franka arm."""

import gymnasium as gym

gym.register(
    id="IsaacContrib-Franka-SandShape-Workspace",
    entry_point=f"{__name__}.sand_shaping_env:FrankaSandShapeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sand_shaping_env_cfg:FrankaSandShapeWorkspaceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:FrankaSandShapePPORunnerCfg",
    },
)


gym.register(
    id="IsaacContrib-Franka-SandStroke-GpuWindow",
    entry_point=f"{__name__}.streaming.stroke:make_env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.streaming.cfg:FrankaSandStrokeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.streaming.agent:FrankaSandStrokePPORunnerCfg",
    },
)
