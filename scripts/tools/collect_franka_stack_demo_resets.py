# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export replay-checked reset states from Franka relative-IK stacking demonstrations."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import torch
from collect_demo_reset_states import collect_demo_reset_states, save_demo_reset_bank
from isaaclab_tasks_experimental.mdp2.stack.franka_stack_env import FrankaStackEnv
from isaaclab_tasks_experimental.mdp2.stack.mdp import (
    ARM_JOINT_NAMES,
    CUBE_SIZE,
    CUBES,
    FINGER_JOINT_NAMES,
    GRIPPER_OPEN_POSITION,
    JOINT_NAMES,
    TOOL_OFFSET,
    arm_target_limits,
    released_stack,
)
from isaaclab_tasks_experimental.mdp2.stack.stack_env_cfg import FrankaStackEnvCfg
from replay_demo_reset_states import replay_demo_reset_states

from isaaclab.app import launch_simulation
from isaaclab.utils.math import quat_apply


def _collect(dataset_file: Path, frames_per_demo: int) -> dict:
    fields = {
        "joint_pos": "states/articulation/robot/joint_position",
        "joint_vel": "states/articulation/robot/joint_velocity",
        "ik_action": "actions",
    }
    for cube in CUBES:
        fields[f"{cube}_pose"] = f"states/rigid_object/{cube}/root_pose"
        fields[f"{cube}_vel"] = f"states/rigid_object/{cube}/root_velocity"
    bank = collect_demo_reset_states(dataset_file, fields, frames_per_demo)
    states = bank["states"]
    ik_action = states.pop("ik_action")
    if ik_action.shape[1:] != (7,):
        raise ValueError("Expected six relative-IK action channels followed by the gripper command.")
    if states["joint_pos"].shape[1:] != (len(JOINT_NAMES),):
        raise ValueError(f"Expected recorded joint positions in Franka order {JOINT_NAMES}.")

    # The IK recording contains no PPO arm action or joint target. Initialize a hold using measured joints.
    arm_pos = states["joint_pos"][:, : len(ARM_JOINT_NAMES)]
    open_gripper = ik_action[:, -1:] >= 0
    finger_pos = GRIPPER_OPEN_POSITION * open_gripper.to(arm_pos.dtype)
    states["joint_pos_target"] = torch.cat((arm_pos, finger_pos.expand(-1, len(FINGER_JOINT_NAMES))), dim=1)
    gripper_action = 2.0 * open_gripper.to(arm_pos.dtype) - 1.0
    states["previous_action"] = torch.cat((torch.zeros_like(arm_pos), gripper_action), dim=1)
    return bank


def _check_batch(env: FrankaStackEnv, action: torch.Tensor) -> torch.Tensor:
    """Keep in-bounds states that survive a short hold, including their lifted grasp."""
    robot = env.scene["robot"]
    if tuple(robot.joint_names) != JOINT_NAMES:
        raise ValueError(f"Unexpected robot joint order: {robot.joint_names}.")
    (hand_id,), _ = robot.find_bodies("panda_hand")
    offset = action.new_tensor(TOOL_OFFSET).expand(env.num_envs, -1)
    origins = env.scene.env_origins

    def cube_geometry() -> tuple[torch.Tensor, torch.Tensor]:
        tool = robot.data.body_pos_w.torch[:, hand_id] + quat_apply(robot.data.body_quat_w.torch[:, hand_id], offset)
        positions = torch.stack([env.scene[name].data.root_link_pos_w.torch for name in CUBES], dim=1)
        distance = torch.linalg.vector_norm(positions - tool[:, None], dim=-1)
        return positions - origins[:, None], distance

    joints = robot.data.joint_pos.torch
    limits = robot.data.soft_joint_pos_limits.torch
    valid = ((joints >= limits[..., 0] - 1.0e-4) & (joints <= limits[..., 1] + 1.0e-4)).all(dim=1)
    arm = slice(0, len(ARM_JOINT_NAMES))
    fingers = slice(len(ARM_JOINT_NAMES), None)
    lower, upper = arm_target_limits(limits[:, arm])
    valid &= ((joints[:, arm] >= lower) & (joints[:, arm] <= upper)).all(dim=1)
    positions, distance = cube_geometry()
    height = positions[..., 2]
    valid &= ~released_stack(positions, joints[:, fingers])
    valid &= (height >= 0.25 * CUBE_SIZE).all(dim=1)
    grasped = (height > CUBE_SIZE) & (distance < 0.04) & (action[:, -1:] < 0)
    for _ in range(8):
        observations, _, terminated, truncated, _ = env.step(action)
        valid &= ~(terminated | truncated)
        valid &= torch.isfinite(observations["policy"]).all(dim=1)
    positions, distance = cube_geometry()
    height = positions[..., 2]
    valid &= (height >= 0.25 * CUBE_SIZE).all(dim=1)
    valid &= (~grasped | ((height > 0.75 * CUBE_SIZE) & (distance < 0.06))).all(dim=1)
    return valid


def main() -> None:
    """Collect, replay, and export a shared bank that the registered stack task can load."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-file", type=Path, required=True, help="Franka relative-IK stacking HDF5 recording.")
    parser.add_argument("--out", type=Path, required=True, help="Output reset bank (.pt).")
    parser.add_argument("--frames-per-demo", type=int, default=256, help="Maximum frames per demonstration.")
    parser.add_argument("--num-envs", type=int, default=128, help="Maximum worlds for physics replay.")
    parser.add_argument("--device", default="cuda:0", help="Newton simulation device.")
    args = parser.parse_args()
    if args.dataset_file.resolve() == args.out.resolve():
        parser.error("--out must differ from --dataset-file.")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive.")

    bank = _collect(args.dataset_file, args.frames_per_demo)
    states = bank["states"]
    num_states = len(states["joint_pos"])
    cfg = FrankaStackEnvCfg()
    cfg.scene.num_envs = min(num_states, args.num_envs)
    cfg.sim.device = args.device
    cfg.seed = 0
    with TemporaryDirectory() as directory:
        candidate_file = Path(directory) / "candidates.pt"
        save_demo_reset_bank(bank, candidate_file)
        cfg.demo_reset_states = str(candidate_file)
        with launch_simulation(cfg):
            env = gym.make("Isaac-Stack-Cube-Franka-MDP2", cfg=cfg).unwrapped
            try:
                actions = states["previous_action"].to(env.device)
                valid = replay_demo_reset_states(env, "events.demo", lambda slots: _check_batch(env, actions[slots]))
            finally:
                env.close()

    if not valid.any():
        raise SystemExit("No starts passed the Franka stack replay check.")
    source = bank["source"]
    bank["states"] = {name: values[valid] for name, values in states.items()}
    source["frames"] = [frame for frame, keep in zip(source["frames"], valid.tolist(), strict=True) if keep]
    source["rejected_replay"] = num_states - len(source["frames"])
    save_demo_reset_bank(bank, args.out)
    print(f"Saved {len(source['frames'])} of {num_states} finite candidates to {args.out}.")


if __name__ == "__main__":
    main()
