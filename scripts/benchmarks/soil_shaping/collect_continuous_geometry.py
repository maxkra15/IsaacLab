# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect randomized curvatures, winding lengths, and crossing angles using one contact."""

import collect_single_pass as collection
import torch


def paths(samples, family):
    t = torch.linspace(0, 1, 257, device=samples.device)[None]
    scale = 0.037 + 0.021 * samples[:, 3:4]
    rare = (samples[:, 5:6] * 2).remainder(1)
    sign = torch.where(samples[:, 5:6] < 0.5, -1.0, 1.0)
    radius_aspect = 0.66 + 0.33 * samples[:, 4:5]
    # Arc length, local curvature and feature position independently vary.
    phase = 2 * torch.pi * t
    waviness = ((0.66 + 1.1 * rare) * phase).sin() * (0.016 + 0.020 * samples[:, 4:5])
    x = (t - 0.5) * (0.079 + 0.073 * samples[:, 3:4])
    y = sign * waviness * torch.sin(torch.pi * t)
    # Variable winding trajectories with deliberately varied radial trend.
    size = scale * (0.21 + 0.55 * rare + (0.79 - 0.48 * rare) * t)
    twist = (0.83 + 0.88 * samples[:, 4:5]) * phase
    x = torch.where((family == 1)[:, None], size * twist.cos(), x)
    y = torch.where((family == 1)[:, None], sign * size * twist.sin() * radius_aspect, y)
    # Vary the angle and offset of the second lobe independently.
    theta = (0.76 + 0.45 * rare) * phase
    x = torch.where((family == 2)[:, None], scale * theta.sin() + 0.017 * (t - 0.5), x)
    y = torch.where(
        (family == 2)[:, None], sign * (0.38 + 0.32 * samples[:, 4:5]) * scale * ((1.75 + 0.50 * rare) * theta).sin(), y
    )
    heading = (samples[:, 2:3] - 0.5) * 2 * torch.pi
    xy = torch.stack((heading.cos() * x - heading.sin() * y, heading.sin() * x + heading.cos() * y), dim=-1)
    low, high = xy.amin(1), xy.amax(1)
    work_low = xy.new_tensor((0.39, -0.15))
    work_high = xy.new_tensor((0.63, 0.15))
    return xy + (work_low - low + samples[:, :2] * (work_high - work_low + low - high))[:, None]


if __name__ == "__main__":
    collection.main(
        seed_offset=411997,
        path_generator=paths,
        family_names=("varied_open", "varied_winding", "varied_crossing", "unused_spiral", "unused_crossing"),
    )
