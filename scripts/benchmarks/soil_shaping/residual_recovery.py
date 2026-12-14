# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Use registered initial depth to condition an existing seven-joint soil policy."""

import torch
import torch.nn.functional as F
from timed_joint_policy import encode_goal, load

from isaaclab_tasks.contrib.franka_sand_shaping.overhead_observation import visible_surface

PRIMARY_CAMERA = (0.51, 0.0, 0.85)
SECONDARY_CAMERA = (0.68, 0.27, 0.92)


def initial_height(env, *, fuse=False):
    """Return the simulated registered depth map in metres and its visibility mask."""
    height, valid = env.observe_surface()
    if not fuse:
        return height, valid
    links = env.robot.data.body_link_pose_w.torch[:, env._camera_link_ids, :3]
    links = links - env.scene.env_origins[:, None]
    second, second_valid = visible_surface(
        env.surface_in_tray_frame, env._cells, links, env.tool_pose_e, SECONDARY_CAMERA, env.cfg.overhead_camera_fov
    )
    return torch.where(valid, height, second), valid | second_valid


def remaining_height(target, datum, height, valid, *, confidence=True):
    """Approximate missing residual pixels using visible progress in the surrounding target feature."""
    desired = target - datum
    measured = torch.where(valid, target - height, 0.0)
    if not confidence:
        return torch.where(valid, measured, desired)
    visible_request = torch.where(valid, desired, 0.0)
    measured_amount = F.avg_pool2d(measured.abs()[:, None], 7, stride=1, padding=3)[:, 0]
    requested_amount = F.avg_pool2d(visible_request.abs()[:, None], 7, stride=1, padding=3)[:, 0]
    fraction = (measured_amount / requested_amount.clamp_min(1e-6)).clamp(0, 1.4)
    fraction = torch.where(requested_amount > 0.00004, fraction, 0.0)
    return torch.where(valid, measured, fraction * desired)


class ResidualRecoveryActor:
    """Choose a joint setpoint from an observed initial residual at every control tick."""

    def __init__(self, checkpoint, device):
        self.model, metadata = load(checkpoint, device)
        if any(metadata.get(key) for key in ("reset_aware", "residual_inputs", "two_sided")):
            raise ValueError("Use the trained goal-only joint checkpoint.")
        self.last_control = int(metadata["controls"]) - 1

    def reset(self, target, datum, measurement, *, confidence=True):
        self.features = encode_goal(
            remaining_height(target, datum, *measurement, confidence=confidence), torch.zeros_like(datum)
        )

    def __call__(self, tick):
        index = torch.full(
            (len(self.features),), min(tick, self.last_control), device=self.features.device, dtype=torch.long
        )
        return self.model(self.features, index)
