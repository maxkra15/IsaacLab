# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Physical snow sampling over the complete Christmas hill and its shoulders."""

from __future__ import annotations

import math

import numpy as np

HILL_BASE_DEPTH = 0.02
HILL_SURFACE_DEPTH = 0.01
TOBOGGAN_BERM_CENTER = (-0.93, 0.90)


def sample_toboggan_berm(voxel_size: float) -> dict[str, np.ndarray]:
    """Build a compacted snow bank and a loose skin across the sled's runout."""
    from _christmas_decor import SNOW_BED_BOUNDS, SNOW_SURFACE_Z

    spacing = voxel_size / 2.0
    cx, cy = TOBOGGAN_BERM_CENTER
    axis_x = np.arange(cx - 0.31 + 0.5 * spacing, cx + 0.26, spacing)
    axis_y = np.arange(cy - 0.34 + 0.5 * spacing, cy + 0.34, spacing)
    x, y = np.stack(np.meshgrid(axis_x, axis_y, indexing="ij"), axis=-1).reshape(-1, 2).T
    rx = np.where(x < cx, 0.31, 0.26)
    shape = np.maximum(0.0, 1.0 - ((x - cx) / rx) ** 2 - ((y - cy) / 0.34) ** 2)
    depth = 0.145 * shape**1.32
    layers = np.floor(depth / spacing).astype(int)
    columns = np.repeat(np.arange(len(x)), layers)
    levels = np.arange(len(columns)) - np.repeat(np.cumsum(layers) - layers, layers)
    # Follow the recessed walking pack's surface on the west. The shallow
    # fringe outside it slopes down to the surrounding ground over 6 cm.
    edge_x = SNOW_BED_BOUNDS[1][0]
    base = SNOW_SURFACE_Z * (1.0 - np.clip((x - edge_x) / 0.06, 0.0, 1.0))
    points = np.column_stack((x[columns], y[columns], base[columns] + (levels + 0.6) * spacing))
    rng = np.random.default_rng(4472)
    points += rng.uniform(-0.17 * spacing, 0.17 * spacing, size=points.shape)
    # The leading face rolls loose snow under the runner as the compact layer
    # absorbs the remaining load. Each layer is live MPM material.
    loose = levels >= layers[columns] - (2 + (x[columns] < cx - 0.08))
    return {"base": points[~loose].astype(np.float32), "powder": points[loose].astype(np.float32)}


def expanded_hill_roof(xy: np.ndarray, radius: float | np.ndarray) -> np.ndarray:
    """Return the upper envelope of the terrain's sphere-offset convex hulls."""
    from _christmas_decor import hill_support_bounds, hill_support_planes

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    offsets = np.broadcast_to(np.asarray(radius, dtype=np.float64), len(xy))
    result = offsets.copy()
    for (center, planes), (lower, upper) in zip(hill_support_planes(), hill_support_bounds(), strict=True):
        padding = 2.0 * np.maximum(offsets, 0.0) + 1.0e-6
        selected = np.flatnonzero(
            ((xy >= np.asarray(lower) - padding[:, None]) & (xy <= np.asarray(upper) + padding[:, None])).all(axis=1)
        )
        coefficients = np.asarray(planes)
        lengths = np.sqrt(1.0 + np.square(coefficients[:, :2]).sum(axis=1))
        for first in range(0, len(selected), 2048):
            indices = selected[first : first + 2048]
            local = xy[indices] - np.asarray(center)[:2]
            roof = (coefficients[:, 2] - local @ coefficients[:, :2].T + offsets[indices, None] * lengths).min(axis=1)
            result[indices] = np.maximum(result[indices], roof)
    return result


def _stem_clear_mask(points: np.ndarray, radius: float | np.ndarray) -> np.ndarray:
    """Keep the already-jittered representative spheres outside the fixed stem."""
    from _christmas_shrub import SHRUB_POSITION, SHRUB_STEM_CENTER_Z, SHRUB_STEM_LENGTH, SHRUB_STEM_RADIUS

    relative = points - (np.asarray(SHRUB_POSITION) + (0.0, 0.0, SHRUB_STEM_CENTER_Z))
    relative[:, 2] -= relative[:, 2].clip(-SHRUB_STEM_LENGTH / 2.0, SHRUB_STEM_LENGTH / 2.0)
    return np.linalg.norm(relative, axis=1) > SHRUB_STEM_RADIUS + radius + 0.001


def sample_hill_cover(
    voxel_size: float,
    lower_points: np.ndarray,
    lower_template: np.ndarray,
    lower_volume: float,
) -> dict[str, tuple[np.ndarray, float | np.ndarray]]:
    """Build continuous lower/upper layers without consuming the scene's RNG.

    ``lower_points`` contains the legacy two-centimetre hill's jittered samples;
    ``lower_template`` is the matching unperturbed lattice on the actual XY
    terrain roof. Reuse their XY jitter, and project each normal-depth interval
    with its correct represented volume. This keeps other scene RNG draws
    unchanged. Newly added
    outer particles use an independent deterministic stream and an isotropic
    volume lattice clipped to the exact normal-offset shell. Each outer
    particle represents one full lattice cell.
    """
    from _christmas_decor import (
        HILL_BOUNDS,
        HILL_CREST_X,
        SNOW_BED_BOUNDS,
        SNOW_FRINGE_OBSTACLES,
        hill_support_bounds,
        hill_support_heights,
        hill_support_planes,
    )

    spacing = voxel_size / 2.0
    lower_count = math.ceil(HILL_BASE_DEPTH / spacing)
    upper_count = math.ceil(HILL_SURFACE_DEPTH / spacing)
    lower_dz = HILL_BASE_DEPTH / lower_count
    upper_dz = HILL_SURFACE_DEPTH / upper_count
    lower = np.asarray(lower_points, dtype=np.float32).copy()
    template = np.asarray(lower_template, dtype=np.float64)
    heights = hill_support_heights(template[:, :2])
    relative_height = template[:, 2] - heights
    levels = np.floor((relative_height - 0.004) / lower_dz).astype(int).clip(0, lower_count - 1)
    top_row = levels == lower_count - 1
    z_jitter = lower[:, 2] - template[:, 2]
    # Fill true normal-offset intervals, including the curved lane's cross-slope.
    # Reference volume follows each column's vertical interval, so density is
    # unchanged when its normal thickness projects to a longer vertical span.
    plane_norm = max(math.sqrt(1.0 + a * a + b * b) for _, planes in hill_support_planes() for a, b, _ in planes)
    max_fine_radius = 0.5 * np.cbrt(spacing**2 * max(lower_dz, upper_dz) * plane_norm)
    fine_clearance = max_fine_radius + 0.15 * spacing + 0.001
    lower_lo = expanded_hill_roof(lower[:, :2], fine_clearance + levels * lower_dz)
    lower_hi = expanded_hill_roof(lower[:, :2], fine_clearance + (levels + 1) * lower_dz)
    lower[:, 2] = 0.5 * (lower_lo + lower_hi) + z_jitter
    lower_volume = spacing**2 * (lower_hi - lower_lo)
    upper_parts = []
    upper_volumes = []
    for layer in range(upper_count):
        points = lower[top_row].copy()
        lo = expanded_hill_roof(points[:, :2], fine_clearance + HILL_BASE_DEPTH + layer * upper_dz)
        hi = expanded_hill_roof(points[:, :2], fine_clearance + HILL_BASE_DEPTH + (layer + 1) * upper_dz)
        points[:, 2] = 0.5 * (lo + hi) + z_jitter[top_row]
        upper_parts.append(points)
        upper_volumes.append(spacing**2 * (hi - lo))
    samples = {
        "snow_hill_base": (lower, lower_volume),
        "snow_hill": (np.concatenate(upper_parts), np.concatenate(upper_volumes)),
    }

    (_, low_y), (right, high_y) = HILL_BOUNDS
    bounds = np.asarray(hill_support_bounds())
    xmin, ymin = bounds[:, 0, :].min(axis=0)
    xmax, ymax = bounds[:, 1, :].max(axis=0)
    max_dz = min(spacing, 0.01)
    max_radius = 0.5 * np.cbrt(voxel_size**2 * max_dz)
    clearance = max_radius + math.sqrt(3.0) * 0.15 * spacing + 0.001
    outer_offset = clearance + HILL_BASE_DEPTH + HILL_SURFACE_DEPTH
    padding = math.ceil(outer_offset / voxel_size) * voxel_size
    # An isotropic volume lattice avoids the repeated surface steps created
    # by projecting coarse XY columns onto steep facets. Retain the original
    # representative volume and clip the jittered centers to the exact shell.
    iso_spacing = float(np.cbrt(voxel_size**2 * max_dz))
    # Stratify XYZ within each lattice cell before clipping to the shell.
    # The wider jitter breaks aligned surface rows without moving the terrain.
    jitter = 0.45 * iso_spacing
    axes = [
        np.arange(xmin - padding + iso_spacing / 2.0, xmax + padding, iso_spacing),
        np.arange(ymin - padding + iso_spacing / 2.0, ymax + padding, iso_spacing),
    ]
    xy = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    # Changing the sphere offset by the maximum XY jitter bounds the shifted
    # convex roofs. Enumerate only those Z cells that can enter the shell;
    # these are the same cells as a full bounding-box lattice before clipping.
    xy_bound = math.sqrt(2.0) * jitter
    lower_bound = expanded_hill_roof(xy, clearance - xy_bound) - jitter
    upper_bound = expanded_hill_roof(xy, outer_offset + xy_bound) + jitter
    first = np.maximum(0, np.floor(lower_bound / iso_spacing - 0.5).astype(int))
    last = np.ceil(upper_bound / iso_spacing - 0.5).astype(int)
    count = np.maximum(0, last - first + 1)
    columns = np.repeat(np.arange(len(xy)), count)
    levels = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + first[columns]
    cloud = np.column_stack((xy[columns], (levels + 0.5) * iso_spacing))
    cloud += np.random.default_rng(4242).uniform(-jitter, jitter, cloud.shape)
    new_xy = cloud[:, :2]
    roofs = [
        expanded_hill_roof(new_xy, clearance + depth)
        for depth in (0.0, HILL_BASE_DEPTH, HILL_BASE_DEPTH + HILL_SURFACE_DEPTH)
    ]
    support = expanded_hill_roof(new_xy, 0.0)
    fine = (
        (new_xy[:, 0] >= HILL_CREST_X)
        & (new_xy[:, 0] < right)
        & (new_xy[:, 1] >= low_y + 0.02)
        & (new_xy[:, 1] < high_y - 0.02)
        & (support > 1.0e-6)
    )
    bed_lower, bed_upper = np.asarray(SNOW_BED_BOUNDS)
    existing_bed = ((new_xy >= bed_lower) & (new_xy < bed_upper)).all(axis=1) & (support <= 1.0e-6)
    raised = roofs[2] > outer_offset + 1.0e-8
    keep = raised & ~fine & ~existing_bed
    for name, lo, hi in zip(("snow_hill_base_outer", "snow_hill_outer"), roofs[:-1], roofs[1:], strict=True):
        layer = keep & (cloud[:, 2] >= lo) & (cloud[:, 2] < hi)
        samples[name] = cloud[layer].astype(np.float32), iso_spacing**3

    for name, (points, volume) in samples.items():
        radius = 0.5 * np.cbrt(volume)
        keep = _stem_clear_mask(points, radius)
        support = hill_support_heights(points[:, :2])
        in_bed = ((points[:, :2] >= bed_lower) & (points[:, :2] < bed_upper)).all(axis=1)
        keep &= ~(in_bed & (support <= 1.0e-6))
        if not name.endswith("_outer"):
            # Do not retain a rectangular floating mat outside the rounded bank.
            keep &= support > 1.0e-6
        # The bank does not move existing trees or stones. Reject their
        # conservative collision footprints including each particle sphere.
        for x, y, obstacle_radius in SNOW_FRINGE_OBSTACLES:
            keep &= np.linalg.norm(points[:, :2] - (x, y), axis=1) > obstacle_radius + radius + 0.001
        points = points[keep]
        if np.ndim(volume):
            volume = volume[keep]
            radius = radius[keep]
        if not len(points):
            raise ValueError(f"Hill layer {name} is empty at voxel_size={voxel_size}.")
        clearance = points[:, 2] - expanded_hill_roof(points[:, :2], radius)
        if clearance.min() < -1.0e-5:
            raise ValueError(f"Hill layer {name} initially intersects its rigid support.")
        samples[name] = points, volume
    return samples
