# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generate independently seeded bends and loops or reserved spiral and crossing shapes."""

import argparse

import collect_single_pass as collection
import torch


def draw_extended_paths(samples, family):
    t = torch.linspace(0, 1, 257, device=samples.device)[None]
    angle = 2 * torch.pi * t
    size = 0.040 + 0.020 * samples[:, 3:4]
    sign = torch.where(samples[:, 5:6] > 0.5, 1.0, -1.0)
    # One and a half turns, with increasing radius.
    spiral = (0.20 + 0.80 * t) * size
    xy_spiral = torch.stack((spiral * (1.5 * angle).cos(), sign * spiral * (1.5 * angle).sin()), dim=-1)
    # A crossing in opposite lobes, each comparable in width to a desk-scale cut.
    xy_cross = torch.stack(
        (size * angle.sin(), sign * (0.38 + 0.28 * samples[:, 4:5]) * size * (2 * angle).sin()), dim=-1
    )
    xy = torch.where((family == 3)[:, None, None], xy_spiral, xy_cross)
    heading = (samples[:, 2:3] - 0.5) * 2 * torch.pi
    x, y = xy.unbind(-1)
    xy = torch.stack((heading.cos() * x - heading.sin() * y, heading.sin() * x + heading.cos() * y), dim=-1)
    low, high = xy.amin(1), xy.amax(1)
    work_low = xy.new_tensor((0.39, -0.15))
    work_high = xy.new_tensor((0.63, 0.15))
    return xy + (work_low - low + samples[:, :2] * (work_high - work_low + low - high))[:, None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("geometry", choices=("train", "novel"))
    args, remaining = parser.parse_known_args()
    if args.geometry == "train":
        collection.main(seed_offset=640177, train_families=5, argv=remaining)
    else:
        collection.main(
            seed_offset=630319,
            path_generator=draw_extended_paths,
            family_names=("unused_straight", "unused_arc", "unused_corner", "spiral", "crossing"),
            argv=remaining,
        )
