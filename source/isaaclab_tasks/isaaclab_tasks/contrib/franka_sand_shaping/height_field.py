# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Conservative, batched height columns for a rounded planar earthmoving tool.

The moving pad sweeps material into adjacent columns. Neighbor-to-neighbor flux
relaxes slopes above the angle of repose. Each transfer stays inside its tray.
"""

from __future__ import annotations

import math

import torch
import warp as wp


@wp.func
def _capsule_bottom(xy: wp.vec2, center: wp.vec3, half_axis: wp.vec3, radius: float):
    # Minimize axis Z minus the spherical cap depth along the finite 3-D segment.
    offset = xy - wp.vec2(center[0], center[1])
    axis = wp.vec2(half_axis[0], half_axis[1])
    length2 = wp.dot(axis, axis)
    t = float(0.0)
    if length2 > 1.0e-12:
        projection = wp.dot(offset, axis) / length2
        normal = offset - projection * axis
        cross_radius = wp.sqrt(wp.max(0.0, radius * radius - wp.dot(normal, normal)))
        t = wp.clamp(
            projection - half_axis[2] * cross_radius / wp.sqrt(length2 * wp.dot(half_axis, half_axis)), -1.0, 1.0
        )
    elif half_axis[2] > 0.0:
        t = -1.0
    else:
        t = 1.0
    radial = offset - t * axis
    inside = radius * radius - wp.dot(radial, radial)
    if inside < 0.0:
        return float(1.0e5)
    return center[2] + t * half_axis[2] - wp.sqrt(inside)


def _cut(
    height: wp.array3d[float],
    moved: wp.array3d[float],
    tcp: wp.array2d[float],
    previous: wp.array2d[float],
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    radius: float,
    half_length: float,
    pressure_gradient: float,
    reaction: wp.array2d[float],
):
    e, iy, ix = wp.tid()
    xy = wp.vec2(x0 + (float(ix) + 0.5) * dx, y0 + (float(iy) + 0.5) * dy)
    rotation = wp.quat(tcp[e, 3], tcp[e, 4], tcp[e, 5], tcp[e, 6])
    old_rotation = wp.quat(previous[e, 3], previous[e, 4], previous[e, 5], previous[e, 6])
    pad_center = wp.vec3(tcp[e, 0], tcp[e, 1], tcp[e, 2]) + wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, radius))
    old_center = wp.vec3(previous[e, 0], previous[e, 1], previous[e, 2]) + wp.quat_rotate(
        old_rotation, wp.vec3(0.0, 0.0, radius)
    )
    if not wp.isfinite(pad_center) or not wp.isfinite(old_center):
        return
    motion = wp.vec2(pad_center[0] - old_center[0], pad_center[1] - old_center[1])
    old_xy = wp.vec2(old_center[0], old_center[1])
    fraction = float(1.0)
    if wp.dot(motion, motion) > 1.0e-12:
        fraction = wp.clamp(wp.dot(xy - old_xy, motion) / wp.dot(motion, motion), 0.0, 1.0)
    center = wp.lerp(old_center, pad_center, fraction)
    offset = xy - wp.vec2(center[0], center[1])
    reach = radius + half_length
    if wp.dot(offset, offset) > reach * reach:
        return
    pad_axis = wp.quat_rotate(rotation, wp.vec3(0.0, half_length, 0.0))
    old_axis = wp.quat_rotate(old_rotation, wp.vec3(0.0, half_length, 0.0))
    bottom = _capsule_bottom(xy, center, wp.lerp(old_axis, pad_axis, fraction), radius)
    depth = height[e, iy, ix] - wp.max(bottom, 0.0)
    if depth <= 0.0:
        return

    # Dry passive earth pressure integrated over the projected contact area.
    load = pressure_gradient * depth * dx * dy
    travel = wp.length(motion)
    direction = wp.normalize(offset)
    if travel > 1.0e-5:
        direction = motion / travel
        wp.atomic_add(reaction, e, 0, -load * direction[0])
        wp.atomic_add(reaction, e, 1, -load * direction[1])
    wp.atomic_add(reaction, e, 2, load)
    if wp.dot(direction, direction) < 0.1:
        direction = wp.vec2(1.0, 0.0)
    # Put displaced material just beyond the *current* contact footprint.
    # Rounded caps permit radial flow on a vertical plunge.
    dist = radius + wp.abs(wp.dot(wp.vec2(pad_axis[0], pad_axis[1]), direction))
    dist += 0.75 * wp.max(dx, dy) - wp.dot(xy - wp.vec2(pad_center[0], pad_center[1]), direction)
    target = xy + direction * wp.max(dist, 0.0)
    fx = wp.clamp((target[0] - x0) / dx - 0.5, 0.0, float(height.shape[2] - 1))
    fy = wp.clamp((target[1] - y0) / dy - 0.5, 0.0, float(height.shape[1] - 1))
    tx = int(wp.floor(fx))
    ty = int(wp.floor(fy))
    wx = fx - float(tx)
    wy = fy - float(ty)
    wp.atomic_sub(moved, e, iy, ix, depth)
    for by in range(2):
        for bx in range(2):
            weight_x = wp.where(bx == 0, 1.0 - wx, wx)
            weight_y = wp.where(by == 0, 1.0 - wy, wy)
            wp.atomic_add(
                moved,
                e,
                wp.min(ty + by, height.shape[1] - 1),
                wp.min(tx + bx, height.shape[2] - 1),
                depth * weight_x * weight_y,
            )


# Contact cells scatter both reaction forces and displaced soil. Keep ordinary
# training fast and order the additions only for reproducible physics runs.
_cut_fast = wp.kernel(_cut)
_cut_ordered = wp.kernel(
    _cut,
    module="unique",
    module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN, "deterministic_max_records": 5},
)


@wp.func
def _flux(difference: float, limit: float):
    return wp.sign(difference) * wp.max(0.0, wp.abs(difference) - limit)


@wp.kernel
def _relax(
    moved: wp.array3d[float],
    height: wp.array3d[float],
    slope_dx: float,
    slope_dy: float,
    rate: float,
):
    e, y, x = wp.tid()
    h = moved[e, y, x]
    # The mirrored pair of face fluxes is exactly antisymmetric. Clamping the
    # neighbor index to the boundary cell imposes zero normal flux at tray walls.
    flow = _flux(moved[e, y, wp.max(0, x - 1)] - h, slope_dx)
    flow += _flux(moved[e, y, wp.min(moved.shape[2] - 1, x + 1)] - h, slope_dx)
    flow += _flux(moved[e, wp.max(0, y - 1), x] - h, slope_dy)
    flow += _flux(moved[e, wp.min(moved.shape[1] - 1, y + 1), x] - h, slope_dy)
    height[e, y, x] = h + rate * flow


class HeightFieldSoil:
    """Bounded heights [m] and soil-on-tool force [N] on a shared Warp/Torch stream."""

    def __init__(
        self,
        num_envs: int,
        shape: tuple[int, int],
        bed_x: tuple[float, float],
        bed_y: tuple[float, float],
        initial_height: float,
        pad_radius: float,
        pad_length: float,
        device: str,
        dt: float,
        density: float = 1550.0,
        friction: float = 0.58,
        deterministic: bool = False,
    ):
        if min(num_envs, *shape, initial_height, pad_radius, pad_length, dt, density) <= 0:
            raise ValueError("Height-field dimensions, tool geometry, time step and density must be positive.")
        wp.init()
        self.device = torch.device(device)
        self.height = torch.full((num_envs, *shape), initial_height, device=self.device, dtype=torch.float32)
        self.reaction = torch.zeros((num_envs, 3), device=self.device)
        self.previous_pose = torch.zeros((num_envs, 7), device=self.device)
        self.previous_pose[:, 6] = 1.0
        self._height = wp.from_torch(self.height)
        self._moved = wp.empty_like(self._height)
        self._reaction = wp.from_torch(self.reaction)
        self._previous = wp.from_torch(self.previous_pose)
        dx = (bed_x[1] - bed_x[0]) / shape[1]
        dy = (bed_y[1] - bed_y[0]) / shape[0]
        phi = math.atan(friction)
        passive_pressure = density * 9.81 * (1 + math.sin(phi)) / (1 - math.sin(phi))
        self._cut = _cut_ordered if deterministic else _cut_fast
        self._cut_args = [bed_x[0], bed_y[0], dx, dy, pad_radius, pad_length / 2, passive_pressure, self._reaction]
        # Same four-face repose law as the excavator analytic model, scaled to
        # the tray resolution and material. A rate <= 1/4 preserves positivity.
        self._relax_args = [dx * friction, dy * friction, min(6.0 * dt, 0.25)]

    def step(self, pose: wp.array) -> None:
        """Update on the active Warp stream, including inside a native Newton step graph."""
        self._reaction.zero_()
        wp.copy(self._moved, self._height)
        wp.launch(
            self._cut,
            self._height.shape,
            [self._height, self._moved, pose, self._previous, *self._cut_args],
            device=self._height.device,
        )
        wp.launch(
            _relax, self._height.shape, [self._moved, self._height, *self._relax_args], device=self._height.device
        )
        wp.copy(self._previous, pose)
