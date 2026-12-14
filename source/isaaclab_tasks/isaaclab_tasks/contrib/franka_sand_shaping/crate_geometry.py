# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Nominal dimensions of the AUER EG 86/22 HG sand container in metres."""

BED_X = (0.2265, 0.7935)
BED_Y = (-0.3835, 0.3835)
BED_FLOOR_Z = -0.120
BED_RIM_Z = 0.085
SAND_TOP_Z = 0.064
CRATE_WALL_THICKNESS = 0.0165
CRATE_BASE_THICKNESS = 0.015
CRATE_COLOR = (0.262, 0.305, 0.337)  # Linear RGB for AUER's silver-grey swatch, sRGB #8c969d.


def crate_visual_boxes(
    x: tuple[float, float],
    y: tuple[float, float],
    floor: float,
    rim: float,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Return the centre and size of each solid in the visual-only plastic shell."""
    width, length = x[1] - x[0], y[1] - y[0]
    cx, cy = (x[0] + x[1]) / 2, (y[0] + y[1]) / 2
    bottom = floor - CRATE_BASE_THICKNESS
    outer_width = width + 2 * CRATE_WALL_THICKNESS
    outer_length = length + 2 * CRATE_WALL_THICKNESS
    boxes = [((cx, cy, floor - CRATE_BASE_THICKNESS / 2), (outer_width, outer_length, CRATE_BASE_THICKNESS))]

    # Thin side panels sit inside the reinforced rim, rails and upright ribs.
    panel = 0.006
    for side, sign in enumerate((-1, 1)):
        panel_z = (rim + floor) / 2
        boxes.append(((x[side] + sign * panel / 2, cy, panel_z), (panel, length + 2 * panel, rim - floor)))
        boxes.append(((cx, y[side] + sign * panel / 2, panel_z), (width, panel, rim - floor)))

        edge_x = x[side] + sign * CRATE_WALL_THICKNESS / 2
        edge_y = y[side] + sign * CRATE_WALL_THICKNESS / 2
        for z in (bottom + 0.004, rim - 0.090, rim - 0.046, rim - 0.004):
            boxes.append(((edge_x, cy, z), (CRATE_WALL_THICKNESS, outer_length, 0.008)))
            boxes.append(((cx, edge_y, z), (width, CRATE_WALL_THICKNESS, 0.008)))
        for fraction in (0.18, 0.40, 0.60, 0.82):
            boxes.append(((edge_x, y[0] + length * fraction, rim - 0.045), (CRATE_WALL_THICKNESS, panel, 0.090)))
            boxes.append(((x[0] + width * fraction, edge_y, rim - 0.045), (panel, CRATE_WALL_THICKNESS, 0.090)))
        for corner_y in (y[0] - CRATE_WALL_THICKNESS / 2, y[1] + CRATE_WALL_THICKNESS / 2):
            boxes.append(
                ((edge_x, corner_y, (rim + bottom) / 2), (CRATE_WALL_THICKNESS, CRATE_WALL_THICKNESS, rim - bottom))
            )
    return boxes
