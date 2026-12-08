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


gym.register(
    id="IsaacContrib-Franka-Soil-Manipulation",
    entry_point=f"{__name__}.height_field_env:FrankaHeightFieldEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.height_field_env:FrankaSoilManipulationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:FrankaSoilManipulationPPORunnerCfg",
        "rsl_rl_sac_cfg_entry_point": f"{__name__}.shape_agent:FrankaSoilShapeSACCfg",
        "default_agent": "rsl_rl",
    },
)


for model, env_entry, cfg_entry in (
    ("MPM", ".streaming.shape:make_env", ".streaming.shape:FrankaStreamShapeEnvCfg"),
    ("HeightField", ".height_field_env:FrankaHeightFieldEnv", ".height_field_env:FrankaHeightFieldEnvCfg"),
):
    gym.register(
        id=f"IsaacContrib-Franka-SandShape-{model}",
        entry_point=f"{__name__}{env_entry}",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}{cfg_entry}",
            "rsl_rl_cfg_entry_point": f"{__name__}.shape_agent:FrankaSoilShapeSACCfg",
            "rsl_rl_joint_ppo_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:FrankaSoilJointPPORunnerCfg",
            "rsl_rl_joint_gru_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:FrankaSoilJointGRURunnerCfg",
        },
    )
