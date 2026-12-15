# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common state teacher task and the analytical solver configuration."""

import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp

from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

from isaaclab_tasks.contrib.franka_sand_shaping.height_field_env import FrankaHeightFieldEnvCfg
from isaaclab_tasks.contrib.franka_sand_shaping.rsl_rl_ppo_cfg import FrankaSandShapePPORunnerCfg

SHAPE = (28, 32)
ARM = mdp2.Entity("robot")
JOINTS = ARM.joints("panda_joint[1-7]")
SOIL = mdp2.Entity("soil")


@wp.func
def _map(world: int, row: int, column: int, height: wp.array3d[float], datum: float) -> float:
    return (height[world, row, column] - datum) * 50.0


@wp.func
def _pose(world: int, component: int, pose: wp.array2d[float]) -> float:
    return pose[world, component]


@wp.func
def _set_targets(
    world: int,
    action: wp.array2d[float],
    joint_ids: wp.array[int],
    joint_pos: wp.array2d[float],
    limits: wp.array2d[wp.vec2],
    target: wp.array2d[float],
    scale: float,
):
    for index in range(joint_ids.shape[0]):
        joint = joint_ids[index]
        bounds = limits[world, joint]
        offset = wp.clamp(action[world, index], -1.0, 1.0) * scale
        target[world, joint] = wp.clamp(joint_pos[world, joint] + offset, bounds[0], bounds[1])


@wp.func
def _reset_joints(
    world: int,
    default_joint_pos: wp.array2d[float],
    joint_pos: wp.array2d[float],
    joint_vel: wp.array2d[float],
    joint_pos_target: wp.array2d[float],
):
    for joint in range(joint_pos.shape[1]):
        pos = default_joint_pos[world, joint]
        joint_pos[world, joint] = pos
        joint_vel[world, joint] = 0.0
        joint_pos_target[world, joint] = pos


@wp.func
def _progress_reward(
    world: int,
    potential: wp.array[float],
    previous: wp.array[float],
    terminated: wp.array[bool],
    time_out: wp.array[bool],
) -> float:
    # Finite-horizon boundary: the discounted sum telescopes to the start potential.
    future = wp.where(terminated[world] or time_out[world], 0.0, potential[world])
    return 0.99 * future - previous[world]


@wp.func
def _timeout_reward(world: int, time_out: wp.array[bool], partial: wp.array[float]) -> float:
    return wp.where(time_out[world], partial[world], 0.0)


@wp.func
def _elapsed(world: int, steps: wp.array[int]) -> float:
    return float(steps[world]) / 240.0


def teacher_task(datum: float) -> mdp2.TaskCfg:
    """Expose the same measurements, action and objective on both soil solvers."""
    surface = mdp2.Term(warp=_map, shape=("worlds", *SHAPE))
    tool_pose = mdp2.Term(warp=_pose, shape=("worlds", 7))
    joints = {"joint_pos": ARM.joint_pos, "joint_vel": ARM.joint_vel, "joint_pos_target": ARM.joint_pos_target}
    return mdp2.TaskCfg(
        actions={
            "arm": mdp2.Action(
                mdp2.Term(warp=_set_targets, shape=("worlds", 7)),
                inputs={"joint_ids": JOINTS, "joint_pos": ARM.joint_pos, "limits": ARM.soft_joint_pos_limits},
                outputs={"target": ARM.joint_pos_target},
                params={"scale": 0.065},
                rate=mdp2.ActionRate.CONTROL,
            )
        },
        observations={
            "policy": {
                "joint_position": mdp2.Observation(
                    mdp.joint_pos, inputs={"joint_pos": ARM.joint_pos, "joint_ids": JOINTS}
                ),
                "joint_velocity": mdp2.Observation(
                    mdp.joint_vel, inputs={"joint_vel": ARM.joint_vel, "joint_ids": JOINTS}, scale=0.1
                ),
                "joint_target": mdp2.Observation(
                    mdp.joint_pos, inputs={"joint_pos": ARM.joint_pos_target, "joint_ids": JOINTS}
                ),
                "tool_pose": mdp2.Observation(tool_pose, inputs={"pose": SOIL.tool_pose}),
                "surface": mdp2.Observation(surface, inputs={"height": SOIL.surface}, params={"datum": datum}),
                "target": mdp2.Observation(surface, inputs={"height": SOIL.target}, params={"datum": datum}),
            },
            "critic": {
                "elapsed": mdp2.Observation(mdp2.Term(warp=_elapsed), inputs={"steps": mdp2.episode_length}),
                "progress": mdp2.Observation(mdp.value, inputs={"value": SOIL.potential}),
                "initial_error_mm": mdp2.Observation(mdp.value, inputs={"value": SOIL.start_error}, scale=1000.0),
            },
        },
        quantities={
            "surface_error_mm": mdp2.Quantity(mdp.value, inputs={"value": SOIL.error}, record=True),
            "final_progress": mdp2.Quantity(mdp.value, inputs={"value": SOIL.potential}, record=True),
        },
        rewards={
            "completion": mdp2.Reward(mdp.value, inputs={"value": SOIL.reward}),
            "partial": mdp2.Reward(
                mdp2.Term(warp=_timeout_reward), inputs={"time_out": mdp2.time_out, "partial": SOIL.partial}
            ),
            "progress": mdp2.Reward(
                mdp2.Term(warp=_progress_reward),
                inputs={
                    "potential": SOIL.potential,
                    "previous": SOIL.previous_potential,
                    "terminated": mdp2.terminated,
                    "time_out": mdp2.time_out,
                },
                weight=6.0,  # 0.2 times the potential difference at 30 Hz.
            ),
        },
        terminations={
            "success": mdp2.Termination(mdp.is_true, inputs={"value": SOIL.success}),
            "invalid": mdp2.Termination(mdp.is_true, inputs={"value": SOIL.invalid}),
            "time_out": mdp2.TimeLimit(episode_length_s=8.0),
        },
        events={
            "home": mdp2.Event(
                mdp2.Term(warp=_reset_joints), inputs={"default_joint_pos": ARM.default_joint_pos}, outputs=joints
            )
        },
    )


_ANALYTICAL = FrankaHeightFieldEnvCfg()


@configclass
class SoilManipulationEnvCfg(MDP2RLEnvCfg):
    """Capture the analytical soil, state teacher and masked resets in one GPU graph."""

    scene = replace(_ANALYTICAL.scene, num_envs=4096)
    sim = _ANALYTICAL.sim
    decimation = 4
    task = teacher_task(scene.trays.spawn.sand_top_z - scene.trays.spawn.bed_floor_z)
    is_finite_horizon = True
    flat_state_file: str | None = None
    reset_bank: str | None = None
    record_visited: bool = True
    uniform_reset_step: int = 0
    """Keep Beta guidance until half this step count, then fade to uniform draws. Zero disables the fade."""
    goal_split: str = "train"
    partial_reward: float = 0.5


@configclass
class SoilPPOCfg(RslRlPpoAlgorithmCfg):
    """Optionally rehearse demonstrated joint offsets during the on-policy update."""

    class_name: str = f"{__package__}.ppo:SoilPPO"
    demonstrations: str | None = None
    demonstration_weight: float = 0.0


@configclass
class SoilTeacherPPORunnerCfg(FrankaSandShapePPORunnerCfg):
    """PPO for a single fully observed actor with seven joint-position targets."""

    experiment_name = "franka_soil_mdp2_teacher"
    max_iterations = 5000
    save_interval = 100
    num_steps_per_env = 48
    clip_actions = None
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}
    actor = replace(
        FrankaSandShapePPORunnerCfg().actor,
        distribution_cfg=RslRlMLPModelCfg.SquashedGaussianDistributionCfg(
            class_name=f"{__package__}.policy:JointDistribution", init_std=0.10, std_range=(0.02, 0.35)
        ),
    )
    algorithm = SoilPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=3,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.98,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
