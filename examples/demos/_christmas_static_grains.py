# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render-only grain coverage outside the Christmas scene's physical snow."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


def _exclusion_bounds(stage):
    """Keep the cabin, timber entry, raised drifts and ground-level props clear."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    paths = ["/World/Christmas/Chalet"]
    for folder in ("/World/Christmas/Drifts", "/World/Christmas/Gifts"):
        prim = stage.GetPrimAtPath(folder)
        if prim:
            paths.extend(str(child.GetPath()) for child in prim.GetChildren())
    # The smaller woodland props share explicit conservative footprints with
    # their physical authoring. Only the large decorative trunks/posts remain.
    paths.extend(
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith(("/World/Christmas/Trees/", "/World/Christmas/Festoon/"))
        and (prim.GetName() == "Trunk" or prim.GetName().startswith("Post_"))
    )
    bounds = []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        extent = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if not extent.IsEmpty():
            bounds.append((path, np.asarray(extent.GetMin())[:2], np.asarray(extent.GetMax())[:2]))
    return bounds


def _bank_heights(xy, banks):
    """Evaluate the actual convex bank roofs, retaining the flat exterior elsewhere."""
    heights = np.zeros(len(xy))
    for _, vertices, _ in banks:
        vertices = np.asarray(vertices)
        selected = np.flatnonzero(((xy >= vertices[:, :2].min(0)) & (xy <= vertices[:, :2].max(0))).all(1))
        if not len(selected):
            continue
        planes = ConvexHull(vertices).equations
        upper, lower, vertical = planes[:, 2] > 1.0e-8, planes[:, 2] < -1.0e-8, np.abs(planes[:, 2]) <= 1.0e-8
        offset = xy[selected] @ planes[:, :2].T + planes[:, 3]
        roof = (-offset[:, upper] / planes[upper, 2]).min(1)
        floor = (-offset[:, lower] / planes[lower, 2]).max(1)
        inside = (roof >= floor) & (offset[:, vertical] <= 1.0e-8).all(1)
        heights[selected[inside]] = np.maximum(heights[selected[inside]], roof[inside])
    return heights


def _sample_exterior_skirt(physical_points, physical_radii, tree, exclusions, banks, grains_per_particle):
    """Fill a shallow exterior drift with fine spheres, never an elevated sheet."""
    from _christmas_decor import SNOW_BED_BOUNDS, SNOW_FRINGE_END_Y, SNOW_FRINGE_OBSTACLES
    from _christmas_hill import expanded_hill_roof

    bed = np.asarray(SNOW_BED_BOUNDS)
    maximum_radius = 0.00075
    pitch = 0.00125
    axes = (
        np.arange(bed[0, 0] - 0.12, bed[1, 0] + 0.12, pitch),
        np.arange(bed[0, 1] - 0.12, SNOW_FRINGE_END_Y, pitch),
    )
    xy = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    rng = np.random.default_rng(81074)
    xy += rng.uniform(-0.12 * pitch, 0.12 * pitch, xy.shape)
    # Distance outside the rectangle naturally rounds its exterior corners.
    # Slow variation in width breaks the perfectly straight outer silhouette.
    distance = np.linalg.norm(np.maximum(np.maximum(bed[0] - xy, xy - bed[1]), 0.0), axis=1)
    width = 0.10 + 0.012 * np.sin(9.0 * xy[:, 0] + 3.0 * xy[:, 1]) + 0.008 * np.sin(7.0 * xy[:, 1])
    fraction = np.clip(1.0 - distance / width, 0.0, 1.0)
    height = 0.016 * fraction**2 * (3.0 - 2.0 * fraction)
    fade = np.clip((SNOW_FRINGE_END_Y - maximum_radius - xy[:, 1]) / 0.10, 0.0, 1.0)
    height *= fade**2 * (3.0 - 2.0 * fade)
    keep = (height >= 2.0 * maximum_radius) & (xy[:, 1] + maximum_radius < SNOW_FRINGE_END_Y)
    keep &= ~(((xy >= bed[0] - maximum_radius) & (xy <= bed[1] + maximum_radius)).all(1))
    for _, low, high in exclusions:
        keep &= ~(((xy >= low - maximum_radius) & (xy <= high + maximum_radius)).all(1))
    for x, y, radius in SNOW_FRINGE_OBSTACLES:
        keep &= np.linalg.norm(xy - (x, y), axis=1) > radius + maximum_radius
    # The original fixed banks already have grounded visual coverage.
    keep &= _bank_heights(xy, banks) == 0.0
    xy, height = xy[keep], height[keep]
    offset = 0.05 + maximum_radius
    keep = np.ones(len(xy), dtype=bool)
    for first in range(0, len(xy), 8192):
        keep[first : first + 8192] = expanded_hill_roof(xy[first : first + 8192], offset) <= offset + 1.0e-8
    live_factor = math.sqrt(2.0) + (1.16 / 0.84) / np.cbrt(grains_per_particle)
    separation, nearest = tree.query(xy)
    keep &= separation > live_factor * physical_radii[nearest] + maximum_radius + 0.001
    maximum_clearance = live_factor * physical_radii.max() + maximum_radius + 0.001
    for index in np.flatnonzero(keep & (separation <= maximum_clearance)):
        neighbors = np.asarray(tree.query_ball_point(xy[index], maximum_clearance), dtype=int)
        distances = np.linalg.norm(physical_points[neighbors, :2] - xy[index], axis=1)
        keep[index] = np.all(distances > live_factor * physical_radii[neighbors] + maximum_radius + 0.001)
    xy, height = xy[keep], height[keep]
    radius = rng.uniform(0.90 * maximum_radius, maximum_radius, len(xy))
    # Every column begins embedded in the ground and overlaps vertically.
    # Its top follows the rounded drift; no unsupported floating underside.
    count = np.ceil((height - 1.2 * radius) / (1.4 * radius)).astype(int) + 1
    columns = np.repeat(np.arange(len(xy)), count)
    levels = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    z = 0.2 * radius[columns] + levels * ((height - 1.2 * radius) / (count - 1))[columns]
    points = np.column_stack((xy[columns], z)).astype(np.float32)
    widths = (2.0 * radius[columns]).astype(np.float32)
    report = {
        "count": len(points),
        "columns": len(xy),
        "maximum_diameter_m": float(widths.max(initial=0.0)),
        "maximum_top_height_m": float(height.max(initial=0.0)),
        "width_range_m": [0.08, 0.12],
        "north_limit_m": SNOW_FRINGE_END_Y,
        "ground_filled": True,
        "physical_particles": 0,
    }
    return points, widths, report


def sample_static_snow_grains(
    stage, physical_points, physical_radii, *, voxel_size, grains_per_particle, radius_scale=1.0
):
    """Return deterministic exterior points, widths and exact attribute-memory counts.

    These are static visual spheres over existing rigid terrain. They have no
    Newton particle identities, mass, activity flags, contacts or wake behavior.
    The entire physical bed and hill are excluded, including existing fringe
    grains' initial footprint. Later physical snowfall remains independently live.
    ``radius_scale`` reduces surface detail after exclusion testing, preserving
    the original conservative coverage mask and partial embedding in each bank.
    A separate fine-grain volume softens the exterior edge below the entry,
    outside every original physical-snow and scenery exclusion.
    """
    from _christmas_decor import SNOW_BED_BOUNDS, SNOW_FRINGE_OBSTACLES, snow_bank_geometry
    from _christmas_hill import expanded_hill_roof

    if grains_per_particle <= 0 or voxel_size <= 0:
        raise ValueError("Static snow grains require positive voxel size and live grain count.")
    if not math.isfinite(radius_scale) or not 0.0 < radius_scale <= 1.0:
        raise ValueError("Static snow grain radius_scale must be finite and in (0, 1].")
    physical_points = np.asarray(physical_points)
    physical_radii = np.asarray(physical_radii)
    if physical_points.ndim != 2 or physical_points.shape[1] != 3 or physical_radii.shape != (len(physical_points),):
        raise ValueError("Supply matching physical snow positions and per-particle radii.")
    tree = cKDTree(physical_points[:, :2])
    bounds = np.asarray(((-5.5, -3.6), (1.0, 2.1)))
    exclusions = _exclusion_bounds(stage)
    banks = snow_bank_geometry()
    bed = np.asarray(SNOW_BED_BOUNDS)
    near_radius = voxel_size / 4.0 / np.cbrt(grains_per_particle)
    rng = np.random.default_rng(81073)
    positions, widths, counts = [], [], []

    def smooth(value):
        value = np.clip(value, 0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    for level, scale in enumerate((1.0, 1.6, 2.5)):
        pitch = 2.0 * near_radius * scale
        lower, upper = bounds
        if level < 2:
            reach = 0.5 if level == 0 else 1.3
            lower = np.maximum(lower, physical_points[:, :2].min(0) - reach)
            upper = np.minimum(upper, physical_points[:, :2].max(0) + reach)
        axes = [np.arange(lower[i] + pitch / 2.0, upper[i], pitch) for i in range(2)]
        xy = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
        xy += rng.uniform(-0.45 * pitch, 0.45 * pitch, xy.shape)
        distance, nearest = tree.query(xy)
        fine = 1.0 - smooth((distance - 0.20) / 0.30)
        far = smooth((distance - 0.70) / 0.60)
        weight = (fine, (1.0 - fine) * (1.0 - far), far)[level]
        edge = np.minimum(xy - bounds[0], bounds[1] - xy).min(1)
        weight *= smooth(edge / 0.50)
        radius = near_radius * scale * rng.uniform(0.84, 1.16, len(xy))
        keep = rng.uniform(size=len(xy)) < weight
        # Parent-local grain sampling fills a cube; its XY corner and largest
        # rendered sphere fit inside this conservative initial exclusion disk.
        live_radius = physical_radii[nearest]
        maximum_live_scale = 1.16 / 0.84
        clearance = (
            math.sqrt(2.0) * live_radius
            + maximum_live_scale * live_radius / np.cbrt(grains_per_particle)
            + radius
            + 0.001
        )
        keep &= distance > clearance
        keep &= ~(((xy >= bed[0] - radius[:, None]) & (xy <= bed[1] + radius[:, None])).all(1))
        # A normal-depth mantle extends beyond its rigid hull's XY footprint.
        selected = np.flatnonzero(keep)
        for first in range(0, len(selected), 8192):
            indices = selected[first : first + 8192]
            offset = 0.05 + radius[indices]
            keep[indices] &= expanded_hill_roof(xy[indices], offset) <= offset + 1.0e-8
        for _, low, high in exclusions:
            keep &= ~(((xy >= low - radius[:, None]) & (xy <= high + radius[:, None])).all(1))
        for x, y, obstacle_radius in SNOW_FRINGE_OBSTACLES:
            keep &= np.linalg.norm(xy - (x, y), axis=1) > obstacle_radius + radius
        # Shortened fringe cells have different radii. The closest center need
        # not own the closest grain surface, so inspect every possible overlap
        # in the narrow boundary band before publishing the static cloud.
        live_factor = math.sqrt(2.0) + maximum_live_scale / np.cbrt(grains_per_particle)
        maximum_clearance = live_factor * physical_radii.max() + radius + 0.001
        for index in np.flatnonzero(keep & (distance <= maximum_clearance)):
            neighbors = np.asarray(tree.query_ball_point(xy[index], maximum_clearance[index]), dtype=int)
            separation = np.linalg.norm(physical_points[neighbors, :2] - xy[index], axis=1)
            keep[index] = np.all(separation > live_factor * physical_radii[neighbors] + radius[index] + 0.001)
        xy, radius = xy[keep], radius[keep]
        radius *= radius_scale
        height = _bank_heights(xy, banks)
        # Partially embedded spheres texture the actual static surface without
        # creating a second elevated sheet above the live material.
        z = height + radius * rng.uniform(0.15, 0.55, len(radius))
        positions.append(np.column_stack((xy, z)).astype(np.float32))
        widths.append((2.0 * radius).astype(np.float32))
        counts.append(len(radius))
    points, widths = np.concatenate(positions), np.concatenate(widths)
    skirt_points, skirt_widths, skirt_report = _sample_exterior_skirt(
        physical_points, physical_radii, tree, exclusions, banks, grains_per_particle
    )
    original_count = len(points)
    points = np.concatenate((points, skirt_points))
    widths = np.concatenate((widths, skirt_widths))
    report = {
        "count": len(points),
        "counts_near_middle_far": counts,
        "original_surface_grains": original_count,
        "exterior_skirt": skirt_report,
        "domain_xy_m": bounds.tolist(),
        "outer_density_fade_m": 0.50,
        "near_grain_radius_m": float(near_radius * radius_scale),
        "radius_scale": radius_scale,
        "radius_min_max_m": [float(widths.min() / 2.0), float(widths.max() / 2.0)],
        "attribute_bytes": points.nbytes + widths.nbytes,
        "per_step_physics_particles": 0,
        "per_frame_point_uploads": 0,
        "wakeable": False,
        "retained_bank_surface_sampling": True,
        "excluded_static_paths": [path for path, _, _ in exclusions],
        "memory_scope": (
            "Float32 points and widths only; renderer acceleration structures have additional backend-owned cost."
        ),
    }
    return points, widths, report
