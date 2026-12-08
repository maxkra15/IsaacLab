# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stack three cubes with Franka, optionally using demonstrations as resets."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp

from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.utils import configclass

from .mdp import CUBES, RESET_OUTPUTS, ROBOT, SCENE, make_task
from .scene import make_scene

_SIM, _SCENE, _DECIMATION = make_scene(4096, "cuda:0")


@configclass
class FrankaStackEnvCfg(MDP2RLEnvCfg):
    sim = _SIM
    scene = _SCENE
    decimation = _DECIMATION
    backend = "torch"
    task = make_task(step_dt=_SIM.dt * _DECIMATION)

    table_reset_states: str | None = None
    """Optional shared table-state file with scene fields. Previous actions reset to zero."""

    demo_reset_states: str | None = None
    """Optional native shared MDP2 reset-state file with demonstration starts."""

    def reset_events(self) -> dict[str, mdp2.Event]:
        """Resolve reset events after the launcher applies configuration overrides."""
        if self.table_reset_states is None:
            events = {
                "table_robot": mdp2.Event(
                    mdp.reset_joints,
                    inputs={
                        "default_joint_pos": ROBOT.default_joint_pos,
                        "default_joint_vel": ROBOT.default_joint_vel,
                        "soft_joint_pos_limits": ROBOT.soft_joint_pos_limits,
                        "soft_joint_vel_limits": ROBOT.soft_joint_vel_limits,
                        "joint_ids": ROBOT.joints(".*"),
                    },
                    outputs={"joint_pos": ROBOT.joint_pos, "joint_vel": ROBOT.joint_vel},
                ),
            }
            for name in CUBES:
                cube = mdp2.Entity(name)
                events[name] = mdp2.Event(
                    mdp.reset_root_state_uniform,
                    inputs={
                        "default_root_pose": cube.default_root_pose,
                        "default_root_vel": cube.default_root_vel,
                        "env_origins": SCENE.env_origins,
                    },
                    outputs={"root_link_pose_w": cube.root_link_pose_w, "root_com_vel_w": cube.root_com_vel_w},
                    params={
                        "pose_range": ((-0.02, 0.02), (-0.02, 0.02), *((0.0, 0.0),) * 3, (-math.pi, math.pi)),
                        "velocity_range": ((0.0, 0.0),) * 6,
                    },
                )
        else:
            events = {
                "table": mdp2.Event(
                    mdp.reset_to_states,
                    inputs={"env_origins": SCENE.env_origins},
                    outputs={name: target for name, target in RESET_OUTPUTS.items() if name != "previous_action"},
                    params={"source": mdp.FromFile(self.table_reset_states), "shared": True},
                    commit=False,
                ),
            }
        if self.demo_reset_states is not None:
            events["demo"] = mdp2.Event(
                mdp.reset_to_states,
                inputs={
                    "env_origins": SCENE.env_origins,
                    "succeeded": mdp2.quantities.success,
                    "terminated": mdp2.terminated,
                    "time_out": mdp2.time_out,
                },
                outputs=RESET_OUTPUTS,
                params={
                    "source": mdp.FromFile(self.demo_reset_states),
                    "shared": True,
                    "sampler": ResetStateSamplerCfg(history_length=50, scores=[BetaSamplingScoreCfg(target=0.5)]),
                    "default_reset_probability": 0.35,
                },
                commit=False,
            )
        return events

    def play_mode(self) -> None:
        super().play_mode()
        self.demo_reset_states = None
