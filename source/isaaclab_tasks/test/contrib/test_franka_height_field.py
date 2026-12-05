# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contracts of the deformable height-field comparison model."""

import pytest
import torch
import warp as wp

from isaaclab_tasks.contrib.franka_sand_shaping.height_field import HeightFieldSoil

pytestmark = pytest.mark.kitless


def test_swept_pad_moves_volume_forward_without_affecting_other_trays():
    """Moving against the wall retains the material and applies a resisting force."""
    size = (20, 28)
    soil = HeightFieldSoil(2, size, (0.0, 0.28), (0.0, 0.20), 0.06, 0.014, 0.028, "cpu", 1 / 120)
    pose = torch.tensor([[0.18, 0.10, 0.049, 0.0, 0.0, 0.0, 1.0], [0.18, 0.10, 0.08, 0.0, 0.0, 0.0, 1.0]])
    initial = soil.height.clone()
    soil.previous_pose.copy_(pose)
    native_pose = wp.from_torch(pose)
    for _ in range(32):
        pose[:, 0] += 0.003
        soil.step(native_pose)
    delta = soil.height - initial
    assert (delta[0, :, 16:23] < -0.003).any() and (delta[0, :, 25:] > 0.003).any()
    assert soil.reaction[0, 0] < 0.0 and soil.reaction[0, 2] > 0.0
    assert torch.equal(soil.height[1], initial[1]) and torch.all(soil.reaction[1] == 0.0)
    assert soil.height.min() >= 0.0
    assert delta[0].sum(dtype=torch.float64).abs() < 1e-5
