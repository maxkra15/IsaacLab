# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Procedural heightmap targets for redistribution within the tabletop tray."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

_MAX_HEIGHT_CHANGE = 0.025
_MAX_SLOPE = 0.58  # About 30 degrees on an initially flat bed.


def heightmap_cell_centers(
    bed_x: tuple[float, float],
    bed_y: tuple[float, float],
    shape: tuple[int, int],
    *,
    device: str | torch.device,
) -> torch.Tensor:
    """Return tray-frame XY coordinates with shape ``(rows, columns, 2)``."""
    rows, columns = shape
    if rows < 1 or columns < 1 or not bed_x[0] < bed_x[1] or not bed_y[0] < bed_y[1]:
        raise ValueError("The heightmap grid requires positive dimensions and ordered tray bounds.")
    x = bed_x[0] + (torch.arange(columns, dtype=torch.float32, device=device) + 0.5) * (bed_x[1] - bed_x[0]) / columns
    y = bed_y[0] + (torch.arange(rows, dtype=torch.float32, device=device) + 0.5) * (bed_y[1] - bed_y[0]) / rows
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def sample_surface_displacements(
    cells: torch.Tensor,
    num_goals: int,
    depth: float,
    *,
    generator: torch.Generator,
    levels: torch.Tensor | None = None,
    start_xy: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample a cut followed by the berm displaced by the same push.

    Level zero uses short strokes near the initial tool position. Higher levels
    vary the stroke origin, heading, length, and curvature. Both sides of every
    signed target have the same volume on the observation raster.
    """
    depth = _bounded_depth(cells, depth)
    spacing = cells[1, 1] - cells[0, 0]
    lower = cells[0, 0] - 0.5 * spacing
    upper = cells[-1, -1] + 0.5 * spacing
    if levels is None:
        levels = cells.new_full((num_goals,), 3)
    difficulty = levels / 3.0
    if start_xy is None:
        start_xy = 0.5 * (lower + upper)
    x, y, angle, reach, bend, amplitude = torch.rand(
        (num_goals, 6), dtype=cells.dtype, device=cells.device, generator=generator
    ).unbind(dim=-1)

    # Keep room for the pad and the terminal berm when a stroke points at a wall.
    margin = torch.minimum(0.32 * (upper - lower), cells.new_tensor(0.095))
    origin = start_xy.clamp(lower + margin, upper - margin)
    random_origin = lower + margin + torch.stack((x, y), dim=-1) * (upper - lower - 2 * margin)
    origin = torch.lerp(origin, random_origin, difficulty[:, None])
    angle = (angle - 0.5) * (0.22 + (2 * math.pi - 0.22) * difficulty)
    forward = torch.stack((angle.cos(), angle.sin()), dim=-1)
    lateral = torch.stack((-angle.sin(), angle.cos()), dim=-1)
    length = 0.036 + 0.052 * difficulty * reach
    end = origin + length[:, None] * forward
    middle = 0.5 * (origin + end) + (0.025 * difficulty * (bend - 0.5))[:, None] * lateral
    cut_path = torch.stack((origin, middle, end), dim=1)
    # The transverse terminal ridge is adjacent to the leading edge of the cut.
    berm = end + 0.016 * forward
    berm_path = torch.stack((berm - 0.018 * lateral, berm + 0.018 * lateral), dim=1)
    radius = torch.full_like(angle, 0.031)
    profile = _stroke_profile(cells, berm_path, 1.18 * radius) - _stroke_profile(cells, cut_path, radius)
    cut_depth = depth * (0.7 + 0.2 * difficulty + 0.1 * amplitude)[:, None, None]
    return _balanced_displacement(cells, profile, cut_depth)


def sample_shape_target(
    cells: torch.Tensor, draws: torch.Tensor, tool_xy: torch.Tensor, *, heldout: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a volume-balanced height change and return its geometric family.

    Training mixes near-tool cuts, freely oriented bends and paired parallel
    cuts. Evaluation uses forks and connected corners, which never appear in
    training. The public goal is the signed raster, not a tool trajectory.
    """
    kind, x, y, angle, reach, bend, width, depth, gap, extra = draws.unbind(-1)
    if heldout:
        family = 3 + (kind >= 0.5).long()
    else:
        family = (kind >= 0.55).long() + (kind >= 0.80).long()
    easy = family == 0
    nearby = tool_xy + (torch.stack((x, y), -1) - 0.5) * 0.014
    # Keep both strokes and their terminal deposits inside the reachable bed.
    low = cells.new_tensor((0.425, -0.130) if heldout else (0.395, -0.155))
    high = cells.new_tensor((0.580, 0.130) if heldout else (0.610, 0.155))
    origin = torch.where(easy[:, None], nearby.clamp(low, high), low + (high - low) * torch.stack((x, y), -1))
    heading = (angle - 0.5) * torch.where(easy, 0.65, 2.0 * math.pi)
    forward = torch.stack((heading.cos(), heading.sin()), -1)
    normal = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    length = torch.where(easy, 0.035 + 0.023 * reach, 0.045 + 0.050 * reach)
    curvature = torch.where(easy, 0.0, (bend - 0.5) * 0.045)
    radius = 0.026 + 0.010 * width

    def footprint(start, direction, lateral, extent, sag):
        end = start + extent[:, None] * direction
        middle = 0.5 * (start + end) + sag[:, None] * lateral
        ridge = end + 0.018 * direction
        cut_path = torch.stack((start, middle, end), 1)
        fill_path = torch.stack((ridge - 0.019 * lateral, ridge + 0.019 * lateral), 1)
        cut = _stroke_profile(cells, cut_path, radius)
        fill = _stroke_profile(cells, fill_path, 1.15 * radius)
        # Equal cut and fill volume for one localized redistribution.
        return fill * (cut.sum((1, 2)) / fill.sum((1, 2)).clamp_min(1e-8))[:, None, None] - cut

    profile = footprint(origin, forward, normal, length, curvature)
    if heldout:
        turn = (0.95 + 0.75 * extra) * torch.where(gap < 0.5, -1.0, 1.0)
        second_heading = heading + turn
        second = torch.stack((second_heading.cos(), second_heading.sin()), -1)
        lateral = torch.stack((-second[:, 1], second[:, 0]), -1)
        second_start = torch.where((family == 3)[:, None], origin, origin + length[:, None] * forward)
    else:
        second, lateral = forward, normal
        second_start = origin + (0.045 + 0.030 * gap)[:, None] * normal
    extra_profile = footprint(second_start, second, lateral, length * (0.65 + 0.25 * extra), -curvature)
    profile = profile + (family >= 2)[:, None, None] * extra_profile
    return _balanced_displacement(cells, profile, (0.009 + 0.008 * depth)[:, None, None]), family


def sample_achieved_displacements(
    cells: torch.Tensor, library: torch.Tensor, levels: torch.Tensor, *, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place measured push footprints at new tray poses or combine two disjoint pushes.

    Level zero returns the original raster. Higher levels increase translation
    and rotation in meters and radians. Half the level-three draws request two
    strokes, each confined to a different half of the bed. A footprint too
    large for one half falls back to a single stroke.
    """
    samples = torch.randint(len(library), (2, len(levels)), generator=generator, device=cells.device)
    first, second = library[samples]
    draws = torch.rand((len(levels), 7), generator=generator, dtype=cells.dtype, device=cells.device)
    spacing = cells[1, 1] - cells[0, 0]
    lower, upper = cells[0, 0] - 0.5 * spacing, cells[-1, -1] + 0.5 * spacing
    # Reserve a wall margin for transferring the demonstrated motion as well as its footprint.
    inner_low, inner_high = lower + 0.010, upper - 0.010
    level = levels.to(cells.dtype) / 3.0
    angle = (2.0 * draws[:, 0] - 1.0) * math.pi * level.square()
    single, fits = _stamp_displacement(cells, first, inner_low, inner_high, angle, level, draws[:, 1:3])
    single = torch.where((fits & (levels > 0))[:, None, None], single, first)

    split = len(cells) // 2
    mid_y = 0.5 * (cells[split - 1, 0, 1] + cells[split, 0, 1])
    south_upper = torch.stack((inner_high[0], mid_y - 0.006))
    north_lower = torch.stack((inner_low[0], mid_y + 0.006))
    # A half turn retains the footprint's transverse width inside the narrower bands.
    half_turn = math.pi * (draws[:, 3] < 0.5).to(cells.dtype)
    south, south_fits = _stamp_displacement(cells, first, inner_low, south_upper, half_turn, 1.0, draws[:, 1:3])
    north, north_fits = _stamp_displacement(
        cells, second, north_lower, inner_high, math.pi - half_turn, 1.0, draws[:, 4:6]
    )
    paired = (levels == 3) & (draws[:, 6] < 0.5) & south_fits & north_fits
    return torch.where(paired[:, None, None], south + north, single), paired


def sample_achieved_patterns(
    cells: torch.Tensor,
    library: torch.Tensor,
    count: int,
    work_area: torch.Tensor | None,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    """Rigidly place all stages of a measured pattern, preserving relative cut and ridge locations."""
    picks = torch.randint(len(library), (count,), generator=generator, device=cells.device)
    measured = library[picks]
    draws = torch.rand((count, 4), generator=generator, dtype=cells.dtype, device=cells.device)
    spacing = cells[1, 1] - cells[0, 0]
    placed, fits = _stamp_displacement(
        cells,
        measured,
        cells[0, 0] - 0.5 * spacing + 0.010,
        cells[-1, -1] + 0.5 * spacing - 0.010,
        (2.0 * draws[:, 0] - 1.0) * math.pi,
        1.0,
        draws[:, 1:3],
    )
    increments = torch.diff(placed, dim=1, prepend=torch.zeros_like(placed[:, :1]))
    fits &= ((increments.amax(dim=(-2, -1)) > 0.002) & (increments.amin(dim=(-2, -1)) < -0.002)).all(dim=1)
    if work_area is not None:
        fits &= ~(placed[..., ~work_area] != 0).any(dim=(1, 2))
    rigid = torch.where((fits & (draws[:, 3] >= 0.15))[:, None, None, None], placed, measured)

    # Compose disjoint individual strokes. Sampling several candidates at once also avoids a host sync per retry.
    stages = library.shape[1]
    footprints = torch.diff(library, dim=1, prepend=torch.zeros_like(library[:, :1])).flatten(0, 1)
    footprints = torch.where(footprints.abs() >= 0.0015, footprints, 0.0)
    candidates = 8
    shape = (count, candidates, stages)
    choices = torch.randint(len(footprints), shape, device=cells.device, generator=generator)
    pose = torch.rand((*shape, 3), device=cells.device, generator=generator)
    strokes, fit = _stamp_displacement(
        cells,
        footprints[choices.flatten()],
        cells[0, 0] - 0.5 * spacing + 0.010,
        cells[-1, -1] + 0.5 * spacing - 0.010,
        (2 * pose[..., 0].flatten() - 1) * math.pi,
        1.0,
        pose[..., 1:3].reshape(-1, 2),
    )
    strokes = strokes.view(*shape, *cells.shape[:2])
    valid = fit.view(shape).all(dim=-1)
    valid &= ((strokes.amax(dim=(-2, -1)) > 0.002) & (strokes.amin(dim=(-2, -1)) < -0.002)).all(dim=-1)
    if work_area is not None:
        valid &= ~(strokes[..., ~work_area] != 0).any(dim=(-2, -1))
    occupied = F.max_pool2d(strokes.abs().flatten(0, 2)[:, None], 3, stride=1, padding=1) > 0.002
    overlap = occupied.view_as(strokes).sum(dim=2) > 1
    valid &= ~overlap.any(dim=(-2, -1))
    selected = valid.long().argmax(dim=1)
    composed = strokes[torch.arange(count, device=cells.device), selected].cumsum(dim=1)
    return torch.where((valid.any(dim=1) & (draws[:, 3] >= 0.40))[:, None, None, None], composed, rigid)


def _stamp_displacement(
    cells: torch.Tensor,
    source: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    angle: torch.Tensor,
    spread: torch.Tensor | float,
    translation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample one rigidly moved field per environment in physical XY coordinates."""
    fields = source[:, None] if source.ndim == 3 else source
    support = (fields != 0.0).any(dim=1)[..., None]
    low = torch.where(support, cells, torch.inf).amin(dim=(1, 2))
    high = torch.where(support, cells, -torch.inf).amax(dim=(1, 2))
    origin = 0.5 * (high + low)
    spacing = cells[1, 1] - cells[0, 0]
    # Bilinear interpolation has nonzero support up to one source pixel past its last occupied center.
    half_size = 0.5 * (high - low) + spacing
    cos, sin = angle.cos(), angle.sin()
    rotation = torch.stack((cos, -sin, sin, cos), dim=-1).reshape(-1, 2, 2)
    extent = (rotation.abs() @ half_size[..., None]).squeeze(-1)
    minimum, maximum = lower + extent, upper - extent
    fits = (minimum <= maximum).all(dim=-1)
    center = origin + torch.as_tensor(spread, device=cells.device).reshape(-1, 1) * (
        minimum + translation * (maximum - minimum) - origin
    )
    center = center.clamp(minimum, maximum)
    # Row vectors multiplied by the forward rotation yield the inverse pullback.
    query = (cells.flatten(0, 1) - center[:, None]) @ rotation + origin[:, None]
    grid_lower = cells[0, 0] - 0.5 * spacing
    grid_size = cells[-1, -1] - cells[0, 0] + spacing
    grid = (2.0 * (query - grid_lower) / grid_size - 1.0).reshape(len(source), *cells.shape)
    placed = F.grid_sample(fields, grid, mode="bilinear", align_corners=False)
    return (placed.squeeze(1) if source.ndim == 3 else placed), fits


def surface_displacement_from_strokes(
    cells: torch.Tensor,
    cut_path: torch.Tensor | Sequence[Sequence[float]],
    fill_path: torch.Tensor | Sequence[Sequence[float]],
    depth: float,
    *,
    cut_radius: float = 0.040,
    fill_radius: float = 0.045,
) -> torch.Tensor:
    """Rasterize a balanced cut and fill target along two tray-frame polylines.

    Repeat the first point at the end to close a stroke. Paths may overlap, in
    which case their profiles cancel locally before the signed volumes are balanced.

    Args:
        cells: An evenly spaced XY grid from :func:`heightmap_cell_centers`.
        cut_path: Two or more XY points along the cut centerline [m].
        fill_path: Two or more XY points along the fill centerline [m].
        depth: Upper bound on the magnitude of the displacement [m].
        cut_radius: Half-width of the cut [m].
        fill_radius: Half-width of the fill [m].

    Returns:
        Signed surface change with shape ``(rows, columns)`` in meters.
    """
    depth = _bounded_depth(cells, depth)
    profiles = []
    for path, radius in ((cut_path, cut_radius), (fill_path, fill_radius)):
        points = torch.as_tensor(path, dtype=cells.dtype, device=cells.device)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 2 or not torch.isfinite(points).all():
            raise ValueError("Each stroke needs at least two finite XY points.")
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("Stroke radii must be finite and positive.")
        profiles.append(_stroke_profile(cells, points[None], cells.new_tensor([radius])))
    cut, fill = profiles
    return _balanced_displacement(cells, fill - cut, depth).squeeze(0)


def _bounded_depth(cells: torch.Tensor, depth: float) -> float:
    if cells.ndim != 3 or cells.shape[-1] != 2 or min(cells.shape[:2]) < 2:
        raise ValueError("The goal grid must have at least two rows and columns of XY cell centers.")
    if not math.isfinite(depth) or depth < 0.0:
        raise ValueError("The cut depth must be finite and nonnegative.")
    return min(depth, _MAX_HEIGHT_CHANGE)


def _balanced_displacement(cells: torch.Tensor, profile: torch.Tensor, depth: torch.Tensor | float) -> torch.Tensor:
    """Balance the signed cell volumes and rescale large height changes together."""
    berm = profile.clamp_min(0.0)
    cut = (-profile).clamp_min(0.0)
    berm_sum = berm.sum(dim=(-2, -1), keepdim=True)
    cut_sum = cut.sum(dim=(-2, -1), keepdim=True)
    floor = torch.finfo(cells.dtype).tiny
    volume = depth * torch.minimum(cut_sum, berm_sum)
    displacement = volume * (berm / berm_sum.clamp_min(floor) - cut / cut_sum.clamp_min(floor))

    dx = cells[0, 1, 0] - cells[0, 0, 0]
    dy = cells[1, 0, 1] - cells[0, 0, 1]
    slope_x = torch.diff(displacement, dim=-1).abs().amax(dim=(-2, -1), keepdim=True) / dx
    slope_y = torch.diff(displacement, dim=-2).abs().amax(dim=(-2, -1), keepdim=True) / dy
    slope = torch.hypot(slope_x, slope_y)
    return displacement * (_MAX_SLOPE / slope.clamp_min(floor)).clamp_max(1.0)


def _stroke_profile(cells: torch.Tensor, path: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Rasterize a compact smooth cross section around each stroke."""
    directions = path[:, 1:] - path[:, :-1]
    offsets = cells[None, :, :, None, :] - path[:, None, None, :-1, :]
    directions = directions[:, None, None, :, :]
    floor = torch.finfo(cells.dtype).tiny
    lengths_squared = directions.square().sum(dim=-1).clamp_min(floor)
    fraction = ((offsets * directions).sum(dim=-1) / lengths_squared).clamp(0.0, 1.0)
    distance_squared = (offsets - fraction[..., None] * directions).square().sum(dim=-1).amin(dim=-1)
    radius_squared = radius[:, None, None].square().clamp_min(floor)
    return (1.0 - distance_squared / radius_squared).clamp_min(0.0).square()
