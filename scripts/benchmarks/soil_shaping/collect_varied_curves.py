# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect varied open curves while reserving exact sinusoidal S shapes and closed loops."""

import math

import collect_single_pass as collection
import torch


def draw_paths(samples, family):
    """Generate varied earthworks within the same physically validated workspace."""
    t = torch.linspace(0, 1, 257, device=samples.device)[None, :]
    length = 0.065 + 0.087 * samples[:, 3:4]
    width = 0.015 + 0.029 * samples[:, 4:5]
    sign = torch.where(samples[:, 5:6] > 0.5, 1.0, -1.0)
    shape = (samples[:, 5:6] * 2.0).remainder(1.0)
    family = family[:, None]
    x = (t - 0.5) * length
    y = torch.zeros_like(x)
    # Displace an open stroke laterally using a varied superposition of three modes.
    envelope = torch.sin(math.pi * t).clamp_min(0.0)
    bow = envelope.pow(1.0 + 1.5 * shape)
    bend = torch.sin((1.7 + 0.8 * shape) * math.pi * t) * envelope
    y = torch.where(family == 1, sign * width * (bow * (2 * shape - 1) + bend * samples[:, 4:5]), y)
    # Incomplete elliptical sweeps with openings from 20 to 250 degrees.
    angle = (0.30 + 0.64 * shape) * 2 * math.pi * t
    radius = length * 0.34
    x = torch.where(family == 2, radius * angle.cos(), x)
    y = torch.where(family == 2, sign * radius * (0.72 + 0.32 * samples[:, 4:5]) * angle.sin(), y)
    heading = (samples[:, 2:3] - 0.5) * 2 * math.pi
    xy = torch.stack((heading.cos() * x - heading.sin() * y, heading.sin() * x + heading.cos() * y), dim=-1)
    low, high = xy.amin(1), xy.amax(1)
    work_low = xy.new_tensor((0.39, -0.15))
    work_high = xy.new_tensor((0.63, 0.15))
    return xy + (work_low - low + samples[:, :2] * (work_high - work_low + low - high))[:, None]


if __name__ == "__main__":
    collection.main(
        seed_offset=428117,
        path_generator=draw_paths,
        family_names=("straight", "mixed_curvature", "open_ellipse", "unused_s", "unused_loop"),
    )
