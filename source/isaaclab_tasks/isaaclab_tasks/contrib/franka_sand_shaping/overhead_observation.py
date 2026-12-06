# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tray-aligned soil height measurements visible from a fixed, downward-facing camera."""

import math

import torch
import warp as wp

from isaaclab.utils.math import unproject_depth

from .sand_shaping_env_cfg import (
    BED_X,
    BED_Y,
    SHAPER_PAD_LENGTH,
    SHAPER_PAD_RADIUS,
    SHAPER_PLATE,
    SHAPER_SHAFT,
    SHAPER_TCP,
)


@wp.func
def _blocked(start: wp.vec3, end: wp.vec3, a: wp.vec3, b: wp.vec3, radius: float):
    # Closest points between the finite viewing ray and the axis of a solid capsule.
    ray, axis, offset = end - start, b - a, start - a
    rr = wp.dot(ray, ray)
    aa = wp.dot(axis, axis)
    cross = wp.dot(ray, axis)
    ro, ao = wp.dot(ray, offset), wp.dot(axis, offset)
    ray_t = wp.clamp(-ro / wp.max(rr, 1.0e-12), 0.0, 1.0)
    axis_t = float(0.0)
    if aa > 1.0e-12:
        det = rr * aa - cross * cross
        if det > 1.0e-6 * rr * aa:
            ray_t = wp.clamp((cross * ao - ro * aa) / det, 0.0, 1.0)
        axis_t = wp.clamp((cross * ray_t + ao) / aa, 0.0, 1.0)
        ray_t = wp.clamp((cross * axis_t - ro) / wp.max(rr, 1.0e-12), 0.0, 1.0)
    difference = offset + ray_t * ray - axis_t * axis
    return wp.dot(difference, difference) <= radius * radius


@wp.kernel
def _measure(
    surface: wp.array3d[float],
    cells: wp.array2d[wp.vec2],
    links: wp.array2d[wp.vec3],
    tips: wp.array[wp.transform],
    camera: wp.vec3,
    tan_half_fov: wp.vec2,
    height: wp.array3d[float],
    valid: wp.array3d[bool],
):
    world, row, col = wp.tid()
    xy = cells[row, col]
    point = wp.vec3(xy[0], xy[1], surface[world, row, col])
    depth = camera[2] - point[2]
    seen = (
        wp.isfinite(point[2])
        and depth > 0.0
        and wp.abs(point[0] - camera[0]) <= depth * tan_half_fov[0]
        and wp.abs(point[1] - camera[1]) <= depth * tan_half_fov[1]
    )
    if seen:
        # A 6 cm capsule around each segment is a conservative approximation of the arm silhouette.
        for i in range(7):
            if _blocked(camera, point, links[world, i], links[world, i + 1], 0.06):
                seen = False
                break
    if seen:
        pose = tips[world]
        tip = wp.transform_get_translation(pose)
        up = wp.transform_vector(pose, wp.vec3(0.0, 0.0, 1.0))
        side = wp.transform_vector(pose, wp.vec3(0.0, 1.0, 0.0))
        mount = tip - up * wp.static(SHAPER_TCP[2])
        pad = tip + up * wp.static(SHAPER_PAD_RADIUS)
        half_pad = side * wp.static(0.5 * SHAPER_PAD_LENGTH)
        shaft = mount + up * wp.static(SHAPER_SHAFT[0])
        half_shaft = up * wp.static(0.5 * SHAPER_SHAFT[2])
        plate = mount + up * wp.static(SHAPER_PLATE[0])
        seen = not (
            _blocked(camera, point, links[world, 7], plate, wp.static(SHAPER_PLATE[1]))
            or _blocked(camera, point, shaft - half_shaft, shaft + half_shaft, wp.static(SHAPER_SHAFT[1]))
            or _blocked(camera, point, pad - half_pad, pad + half_pad, wp.static(SHAPER_PAD_RADIUS))
        )
    valid[world, row, col] = seen
    height[world, row, col] = wp.where(seen, point[2], 0.0)


def visible_surface(surface, cells, links, tip, camera_position=(0.51, 0.0, 0.95), fov_deg=(80.0, 65.0)):
    """Measure zenith-visible soil heights in metres and return a separate boolean validity mask.

    All inputs use the tray frame. Each height cell supplies a candidate 3D point. Rays from the
    pinhole camera to these points are clipped by the x/y angular field of view and the moving arm
    and tool capsules. The result is a registered bed raster, with zero in unobserved cells.

    Args:
        surface: Batched soil heights of shape (N, H, W), float32.
        cells: Cell centers of shape (H, W, 2), with axes x and y.
        links: Positions of panda_link0 through panda_link7 of shape (N, 8, 3).
        tip: Tool contact-point poses of shape (N, 7), in XYZ and XYZW order.
        camera_position: Fixed optical center (x, y, z) looking down the tray's negative z axis.
        fov_deg: Full horizontal (tray x) and vertical (tray y) fields of view in degrees.
    """
    if surface.ndim != 3 or cells.shape != (*surface.shape[1:], 2):
        raise ValueError("Expected a batched surface and a shared XY raster.")
    if links.shape != (len(surface), 8, 3) or tip.shape != (len(surface), 7):
        raise ValueError("Expected eight Panda link positions and one TCP pose per environment.")
    if len(camera_position) != 3 or not all(math.isfinite(x) for x in camera_position):
        raise ValueError("The overhead camera needs a finite tray-frame XYZ position.")
    if len(fov_deg) != 2 or not all(0.0 < x < 180.0 for x in fov_deg):
        raise ValueError("Both opening angles must be in (0, 180) degrees.")
    wp.init()
    height = torch.empty_like(surface)
    valid = torch.empty_like(surface, dtype=torch.bool)
    wp.launch(
        _measure,
        dim=surface.shape,
        inputs=[
            wp.from_torch(surface),
            wp.from_torch(cells.contiguous(), dtype=wp.vec2),
            wp.from_torch(links.contiguous(), dtype=wp.vec3),
            wp.from_torch(tip.contiguous(), dtype=wp.transform),
            wp.vec3(*camera_position),
            wp.vec2(*(math.tan(math.radians(x) / 2) for x in fov_deg)),
        ],
        outputs=[wp.from_torch(height), wp.from_torch(valid)],
        device=wp.device_from_torch(surface.device),
        stream=wp.stream_from_torch(torch.cuda.current_stream(surface.device)) if surface.is_cuda else None,
    )
    return height, valid


def pack_surface_observation(
    joints: torch.Tensor,
    joint_velocity: torch.Tensor,
    joint_feedback: torch.Tensor,
    tip: torch.Tensor,
    height: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    datum: float,
) -> torch.Tensor:
    """Pack a registered camera measurement and requested surface for one batched policy step.

    Supply joint angles in radians, joint velocities in rad/s, the environment's seven joint
    feedback values, and the tray-frame XYZ/XYZW tool pose. Heights, targets, and the common
    nominal flat-bed datum are in metres in the tray frame. The final three channels are
    flattened row-major maps of measured height, requested height, and measurement validity.
    """
    if height.ndim != 3 or height.shape != target.shape or height.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("Supply matching batched height and target rasters and a boolean validity mask.")
    valid = valid & torch.isfinite(height)
    measured = torch.where(valid, (height - datum) / 0.02, 0.0)
    goal = (target - datum) / 0.02
    fields = (joints, 0.1 * joint_velocity, joint_feedback, tip, measured.flatten(1), goal.flatten(1), valid.flatten(1))
    return torch.cat(fields, dim=1)


def register_soil_depth(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_tray: torch.Tensor,
    soil_pixels: torch.Tensor,
    *,
    bed_x: tuple[float, float] = BED_X,
    bed_y: tuple[float, float] = BED_Y,
    shape: tuple[int, int] = (28, 32),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Register one rectified metric depth image to the policy grid, averaging observed soil heights per cell.

    Supply optical-axis depth in metres, the corresponding 3x3 pinhole intrinsics, and a 4x4
    optical-to-tray transform. Optical axes are right, down and forward. The synchronized boolean
    pixel mask must exclude robot, tool, tray walls and unreliable returns. Empty cells return
    zero height and false validity. Rows increase with tray Y and columns with tray X.
    """
    if depth.ndim != 2 or soil_pixels.shape != depth.shape or soil_pixels.dtype != torch.bool:
        raise ValueError("Supply a single rectified depth image and a matching boolean soil mask.")
    if intrinsics.shape != (3, 3) or camera_to_tray.shape != (4, 4):
        raise ValueError("Expected 3x3 camera intrinsics and a 4x4 optical-to-tray transform.")
    rows, cols = shape
    if rows < 1 or cols < 1 or not bed_x[0] < bed_x[1] or not bed_y[0] < bed_y[1]:
        raise ValueError("The raster needs positive dimensions and ordered tray bounds.")
    masked = torch.where(soil_pixels & (depth > 0), depth, float("nan"))
    cloud = unproject_depth(masked, intrinsics)
    x, y, z = (cloud @ camera_to_tray[:3, :3].T + camera_to_tray[:3, 3]).unbind(dim=-1)
    valid = torch.isfinite(z) & (x >= bed_x[0]) & (x < bed_x[1]) & (y >= bed_y[0]) & (y < bed_y[1])
    col = ((x - bed_x[0]) * (cols / (bed_x[1] - bed_x[0]))).long().clamp(0, cols - 1)
    row = ((y - bed_y[0]) * (rows / (bed_y[1] - bed_y[0]))).long().clamp(0, rows - 1)
    cell = row * cols + col
    size = rows * cols
    sums = depth.new_zeros(size).scatter_add_(0, cell, torch.where(valid, z, 0.0))
    counts = depth.new_zeros(size).scatter_add_(0, cell, valid.to(depth.dtype))
    return (sums / counts.clamp_min(1)).reshape(shape), (counts > 0).reshape(shape)
