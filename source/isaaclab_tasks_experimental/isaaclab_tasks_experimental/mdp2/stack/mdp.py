# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actions, observations and objectives for three-cube Franka stacking."""

import itertools
import math

import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.utils import math as math_utils

ROBOT = mdp2.Entity("robot")
SCENE = mdp2.Entity("scene")
CUBES = ("cube_1", "cube_2", "cube_3")
ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
JOINT_NAMES = (*ARM_JOINT_NAMES, *FINGER_JOINT_NAMES)
CUBE_SIZE = 0.04
TOOL_OFFSET = (0.0, 0.0, 0.1034)
GRIPPER_OPEN_POSITION = 0.04

_CUBE_INPUTS = {name: mdp2.Entity(name) for name in CUBES}
_ARM_INPUT = {"robot": ROBOT}
_PREVIOUS_ACTION = mdp2.commands.previous_action
_CUBE_PERMUTATIONS = tuple(itertools.permutations(range(3)))
_ARM_LOWER = (-0.303, -0.200, -0.328, -2.759, -0.124, 2.393, 0.271)
_ARM_UPPER = (0.450, 0.603, 0.147, -2.000, 0.345, 3.112, 1.200)

RESET_OUTPUTS = {
    "joint_pos": ROBOT.joint_pos,
    "joint_vel": ROBOT.joint_vel,
    "joint_pos_target": ROBOT.joint_pos_target,
    "previous_action": _PREVIOUS_ACTION,
    **{f"{name}_pose": cube.root_link_pose_w for name, cube in _CUBE_INPUTS.items()},
    **{f"{name}_vel": cube.root_com_vel_w for name, cube in _CUBE_INPUTS.items()},
}


def _joint_ids(robot):
    arm_ids, arm_names = robot.find_joints("panda_joint.*")
    finger_ids, finger_names = robot.find_joints("panda_finger_.*")
    if tuple(arm_names) != ARM_JOINT_NAMES or tuple(finger_names) != FINGER_JOINT_NAMES:
        raise ValueError(f"Unexpected Franka joint order: {arm_names}, {finger_names}.")
    device = robot.data.joint_pos.torch.device
    return torch.tensor(arm_ids, device=device), torch.tensor(finger_ids, device=device)


def _init_robot(ctx, **_params):
    arm_ids, finger_ids = _joint_ids(ctx.entity("robot"))
    ctx.cache.update(arm_ids=arm_ids, finger_ids=finger_ids)


def arm_target_limits(limits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect the arm's soft joint limits with the stacking controller's workspace."""
    lower = torch.maximum(limits[..., 0] + 0.02, limits.new_tensor(_ARM_LOWER))
    upper = torch.minimum(limits[..., 1] - 0.02, limits.new_tensor(_ARM_UPPER))
    return lower, upper


def initialize_actions(state: mdp2.MDPState, robot) -> None:
    """Allocate the controller's bounds and indices before capturing native actions."""
    arm_ids, finger_ids = _joint_ids(robot)
    limits = robot.data.soft_joint_pos_limits.torch[:, arm_ids]
    lower, upper = arm_target_limits(limits)
    if not bool((lower < upper).all()):
        raise ValueError("Franka arm limits do not match the stacking workspace.")
    state.caches["actions.arm"].update(arm_ids=arm_ids, lower=lower, upper=upper)
    state.caches["actions.gripper"].update(
        arm_ids=arm_ids, finger_ids=finger_ids, gravity_ids=arm_ids + robot.num_base_dofs
    )


def _arm_action(action, mask, robot, joint_pos_target, action_scale, max_delta, cache):
    arm_ids = cache["arm_ids"]
    delta = (action_scale * action).clamp(-max_delta, max_delta)
    target = (robot.data.joint_pos.torch[:, arm_ids] + delta).clamp(min=cache["lower"], max=cache["upper"])
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, arm_ids])
    joint_pos_target[:, arm_ids] = target


def _gripper_action(action, mask, robot, joint_pos_target, joint_effort_target, cache):
    arm_ids, finger_ids = cache["arm_ids"], cache["finger_ids"]
    fingers = (GRIPPER_OPEN_POSITION * (action >= 0).float()).expand(-1, len(finger_ids))
    gravity = robot.data.gravity_compensation_forces.torch[:, cache["gravity_ids"]]
    effort = torch.where(torch.isfinite(gravity), gravity, 0.0)
    if mask is not None:
        fingers = torch.where(mask[:, None], fingers, joint_pos_target[:, finger_ids])
        effort = torch.where(mask[:, None], effort, joint_effort_target[:, arm_ids])
    joint_pos_target[:, finger_ids] = fingers
    joint_effort_target[:, arm_ids] = effort


def _reset_previous_action(mask, command):
    command.masked_fill_(mask[:, None], 0.0)


def _remember_action(command, action):
    command.copy_(action)


def _init_policy(ctx):
    _init_robot(ctx)
    robot = ctx.entity("robot")
    (hand_id,), _ = robot.find_bodies("panda_hand")
    device = robot.data.joint_pos.torch.device
    ctx.cache.update(
        hand_id=hand_id,
        tool_offset=torch.tensor(TOOL_OFFSET, device=device),
        vertical_offset=torch.tensor((0.0, 0.0, CUBE_SIZE), device=device),
        finger_sign=torch.tensor((1.0, -1.0), device=device),
    )


def _cube_state(cube_1, cube_2, cube_3):
    cubes = (cube_1, cube_2, cube_3)
    poses = torch.stack(tuple(cube.data.root_pose_w.torch for cube in cubes), dim=1)
    velocities = torch.stack(tuple(cube.data.root_vel_w.torch for cube in cubes), dim=1)
    return poses, velocities


def _stack_pairs(positions):
    delta = positions[:, :, None, :] - positions[:, None, :, :]
    lateral = torch.linalg.vector_norm(delta[..., :2], dim=-1)
    return (lateral < 0.025) & ((delta[..., 2] - CUBE_SIZE).abs() < 0.012)


def _full_stack(pairs):
    return torch.stack(
        [pairs[:, middle, bottom] & pairs[:, top, middle] for bottom, middle, top in _CUBE_PERMUTATIONS], dim=1
    ).any(dim=1)


def released_stack(positions: torch.Tensor, finger_pos: torch.Tensor) -> torch.Tensor:
    """Check the three-cube arrangement and open gripper before applying the stability requirement."""
    return _full_stack(_stack_pairs(positions)) & (finger_pos > 0.023).all(dim=1)


def _recordable_position(cube_1, cube_2, cube_3, origins, episode_length, max_steps):
    positions = torch.stack([cube.data.root_pos_w.torch for cube in (cube_1, cube_2, cube_3)], dim=1)
    lifted = (positions[..., 2] - origins[:, None, 2]).amax(dim=1) > CUBE_SIZE
    in_progress = (episode_length > 3) & (episode_length < max_steps)
    return (lifted & in_progress & ~_full_stack(_stack_pairs(positions))).float()


def visited_reset_gate(max_steps: int) -> mdp2.Quantity:
    """Select lifted, unfinished states between the first few steps and the episode time-out."""
    return mdp2.Quantity(
        mdp2.Term(torch=_recordable_position),
        inputs={**_CUBE_INPUTS, "origins": SCENE.env_origins, "episode_length": mdp2.episode_length},
        params={"max_steps": max_steps},
    )


def _policy(robot, cube_1, cube_2, cube_3, origins, previous_action, cache):
    robot_data = robot.data
    arm_ids, finger_ids, hand_id = (cache[name] for name in ("arm_ids", "finger_ids", "hand_id"))
    hand_quat = robot_data.body_quat_w.torch[:, hand_id]
    hand_vel = robot_data.body_vel_w.torch[:, hand_id]
    tool_offset_world = math_utils.quat_apply(hand_quat, cache["tool_offset"].expand_as(hand_vel[:, :3]))
    tool_position = robot_data.body_pos_w.torch[:, hand_id] + tool_offset_world

    cube_pose, cube_vel = _cube_state(cube_1, cube_2, cube_3)
    positions = cube_pose[..., :3]
    local_positions = positions - origins.unsqueeze(1)
    tool_relative = local_positions - (tool_position - origins).unsqueeze(1)
    cube_rotation = math_utils.matrix_from_quat(cube_pose[..., 3:].reshape(-1, 4)).reshape(-1, 3, 3, 3)
    pair_errors = [
        local_positions[:, lower] + cache["vertical_offset"] - local_positions[:, upper]
        for upper in range(3)
        for lower in range(3)
        if upper != lower
    ]
    pairs = _stack_pairs(positions)
    progress = (pairs.flatten(start_dim=1).any(dim=1).float() + _full_stack(pairs).float()).unsqueeze(1) / 2.0
    tool_linear_velocity = hand_vel[:, :3] + torch.linalg.cross(hand_vel[:, 3:], tool_offset_world, dim=-1)
    hand_rotation = math_utils.matrix_from_quat(hand_quat)
    return torch.cat(
        (
            previous_action,
            robot_data.joint_pos.torch[:, arm_ids] - robot_data.default_joint_pos.torch[:, arm_ids],
            robot_data.joint_vel.torch[:, arm_ids] - robot_data.default_joint_vel.torch[:, arm_ids],
            local_positions.flatten(start_dim=1),
            tool_relative.flatten(start_dim=1),
            cube_rotation[..., 2].flatten(start_dim=1),
            cube_vel.flatten(start_dim=1),
            *pair_errors,
            progress,
            robot_data.joint_pos.torch[:, finger_ids] * cache["finger_sign"],
            tool_linear_velocity,
            hand_vel[:, 3:],
            hand_rotation[..., 0],
            hand_rotation[..., 2],
        ),
        dim=1,
    )


def _observations() -> dict:
    """Bind the 100 state features in the order used by the trained policy."""
    return {
        "policy": {
            "stack": mdp2.Observation(
                mdp2.Term(torch=_policy, init=_init_policy, shape=("worlds", 100)),
                inputs={
                    **_ARM_INPUT,
                    **_CUBE_INPUTS,
                    "origins": SCENE.env_origins,
                    "previous_action": _PREVIOUS_ACTION,
                },
            ),
        },
    }


def _success(robot, cube_1, cube_2, cube_3, episode_length, stable_steps, minimum_steps, cache):
    poses, velocities = _cube_state(cube_1, cube_2, cube_3)
    slow = velocities[..., :3].abs().amax(dim=(1, 2)) < 0.10
    stable = (
        released_stack(poses[..., :3], robot.data.joint_pos.torch[:, cache["finger_ids"]])
        & slow
        & (episode_length >= 3)
    )
    stable_steps.copy_(torch.where(stable, stable_steps + 1.0, 0.0))
    return ((stable_steps >= 5.0) & (episode_length >= minimum_steps)).float()


def _robot_nonfinite(robot, cache):
    arm = cache["arm_ids"]
    return ~torch.isfinite(robot.data.joint_pos.torch[:, arm]).all(dim=1) | ~torch.isfinite(
        robot.data.joint_vel.torch[:, arm]
    ).all(dim=1)


def _cube_nonfinite(cube_1, cube_2, cube_3):
    poses, velocities = _cube_state(cube_1, cube_2, cube_3)
    return ~torch.isfinite(poses).all(dim=(1, 2)) | ~torch.isfinite(velocities).all(dim=(1, 2))


def _init_workspace(ctx):
    device = ctx.inputs["origins"].device
    ctx.cache.update(
        lower=torch.tensor((-0.2, -0.7, -0.1), device=device),
        upper=torch.tensor((1.2, 0.7, 1.0), device=device),
    )


def _cube_workspace(cube_1, cube_2, cube_3, origins, cache):
    poses, _ = _cube_state(cube_1, cube_2, cube_3)
    local_positions = poses[..., :3] - origins.unsqueeze(1)
    return ((local_positions < cache["lower"]) | (local_positions > cache["upper"])).any(dim=(1, 2))


def _joint_velocity_l2(robot, cache):
    velocities = torch.nan_to_num(robot.data.joint_vel.torch[:, cache["arm_ids"]], nan=0.0, posinf=0.0, neginf=0.0)
    return velocities.clamp(-3.0, 3.0).square().sum(dim=1)


def _goal_terms(episode_length_s: float = 20.0, *, step_dt: float = 0.02) -> tuple[dict, dict, dict]:
    """Build full-stack feedback, sparse rewards, and failure terms."""
    success = mdp2.quantities.success
    action = mdp2.last_action
    quantities = {
        "success": mdp2.Quantity(
            mdp2.Term(
                torch=_success,
                init=_init_robot,
                state={"stable_steps": mdp2.State()},
            ),
            inputs={**_ARM_INPUT, **_CUBE_INPUTS, "episode_length": mdp2.episode_length},
            params={"minimum_steps": math.ceil(0.1 / step_dt)},
            record=True,
        ),
    }
    rewards = {
        "success": mdp2.Reward(mdp.value, inputs={"value": success}, weight=2.0 / step_dt),
        "failure": mdp2.Reward(
            mdp2.Term(torch=lambda terminated, succeeded: (terminated & (succeeded <= 0)).float()),
            inputs={"terminated": mdp2.terminated, "succeeded": success},
            weight=-2.0e-4 / step_dt,
        ),
        "action_l2": mdp2.Reward(
            mdp2.Term(torch=lambda actions: actions[:, :7].square().sum(dim=1)),
            inputs={"actions": action},
            weight=-1.0e-4,
        ),
        "action_rate": mdp2.Reward(
            mdp2.Term(torch=lambda actions, previous_action: (actions - previous_action).square().sum(dim=1)),
            inputs={"actions": action, "previous_action": _PREVIOUS_ACTION},
            weight=-1.0e-4,
        ),
        "joint_vel": mdp2.Reward(
            mdp2.Term(torch=_joint_velocity_l2, init=_init_robot),
            inputs=_ARM_INPUT,
            weight=-1.0e-4,
        ),
    }
    terminations = {
        "success": mdp2.Termination(mdp.is_positive, inputs={"value": success}),
        "time_out": mdp2.TimeLimit(episode_length_s=episode_length_s),
        "nonfinite_robot_state": mdp2.Termination(
            mdp2.Term(torch=_robot_nonfinite, init=_init_robot), inputs=_ARM_INPUT
        ),
        "nonfinite_cube_state": mdp2.Termination(mdp2.Term(torch=_cube_nonfinite), inputs=_CUBE_INPUTS),
        "cube_workspace_invalid": mdp2.Termination(
            mdp2.Term(torch=_cube_workspace, init=_init_workspace),
            inputs={**_CUBE_INPUTS, "origins": SCENE.env_origins},
        ),
    }
    return quantities, rewards, terminations


def make_task(
    *,
    episode_length_s: float = 20.0,
    step_dt: float = 0.02,
    action_scale: float = 0.25,
    max_delta: float = 0.15,
) -> mdp2.TaskCfg:
    """Build the state-based stacking task so the configuration can attach reset sources."""
    quantities, rewards, terminations = _goal_terms(episode_length_s, step_dt=step_dt)
    previous_action = mdp2.Term(
        torch=mdp2.Implementation(compute=_reset_previous_action, update=_remember_action), shape=("worlds", 8)
    )
    return mdp2.TaskCfg(
        actions={
            "arm": mdp2.Action(
                mdp2.Term(torch=_arm_action, shape=("worlds", 7)),
                inputs=_ARM_INPUT,
                outputs={"joint_pos_target": ROBOT.joint_pos_target},
                params={"action_scale": action_scale, "max_delta": max_delta},
                rate=mdp2.ActionRate.CONTROL,
            ),
            # Use the one gripper channel to also refresh gravity compensation before every physics tick.
            "gripper": mdp2.Action(
                mdp2.Term(torch=_gripper_action, shape=("worlds", 1)),
                inputs=_ARM_INPUT,
                outputs={"joint_pos_target": ROBOT.joint_pos_target, "joint_effort_target": ROBOT.joint_effort_target},
                rate=mdp2.ActionRate.PHYSICS,
            ),
        },
        commands={"previous_action": mdp2.Command(previous_action, inputs={"action": mdp2.last_action})},
        observations=_observations(),
        quantities=quantities,
        rewards=rewards,
        terminations=terminations,
    )
