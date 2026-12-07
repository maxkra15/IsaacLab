# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Conservative height targets and completion criteria for an equal-area tray grid."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_MIN_INITIAL_MAE = 0.000015
_REGION_HEIGHT = 0.0005
_MAX_ERROR_FRACTION = 0.45
_MAX_COLLATERAL_FRACTION = 0.15


def surface_cut_mask(initial: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Select cells requesting at least 0.5 mm of excavation from the initial surface."""
    return initial - target >= _REGION_HEIGHT


def cut_goal_statistics(
    initial: torch.Tensor, target: torch.Tensor, surface: torch.Tensor, cut_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return in-cut mean height error and success with a separate collateral excavation limit.

    Cells outside the cut accept deposited sand. Outside removal beyond a 0.5 mm
    per-cell tolerance is limited to 15% of the requested cut volume. Equal-area
    cells let the volume ratio be calculated directly from height sums.
    """
    if cut_mask is None:
        cut_mask = surface_cut_mask(initial, target)
    dims = (-2, -1)
    requested = ((initial - target) * cut_mask).sum(dims)
    error = ((target - surface).abs() * cut_mask).sum(dims)
    collateral = ((initial - surface - _REGION_HEIGHT).clamp_min(0.0) * ~cut_mask).sum(dims)
    minimum_cut = 0.5 * _MIN_INITIAL_MAE * cut_mask.shape[-2] * cut_mask.shape[-1]
    passed = (
        (requested >= minimum_cut)
        & torch.isfinite(requested)
        & torch.isfinite(error)
        & torch.isfinite(collateral)
        & (error <= _MAX_ERROR_FRACTION * requested)
        & (collateral <= _MAX_COLLATERAL_FRACTION * requested)
    )
    return error / cut_mask.sum(dims).clamp_min(1), passed


def surface_receiver_mask(initial: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mark cells around requested deposition while preserving the requested cuts."""
    change = target - initial
    fill = (change >= _REGION_HEIGHT).reshape(-1, 1, *change.shape[-2:])
    nearby = F.max_pool2d(fill.to(target.dtype), kernel_size=3, stride=1, padding=1).reshape_as(change)
    return (nearby > 0) & (change > -_REGION_HEIGHT)


def surface_goal_statistics(
    initial: torch.Tensor, target: torch.Tensor, surface: torch.Tensor, receiver_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean error in metres and the cut-and-fill tolerance result.

    With a receiver mask, compare the net deposited volume inside the region.
    Outside it, continue scoring cellwise height error, including spill.
    """
    change = target - initial
    requested = change.abs()
    residual = (target - surface).abs()
    dims = (-2, -1)
    count = change.shape[-2] * change.shape[-1]
    cut = change <= -_REGION_HEIGHT
    if receiver_mask is None:
        fill = change >= _REGION_HEIGHT
        requested_fill = (requested * fill).sum(dims)
        residual_fill = (residual * fill).sum(dims)
        requested_total = requested.sum(dims)
        residual_total = residual.sum(dims)
    else:
        requested_fill = (change * receiver_mask).sum(dims)
        deposited = ((surface - initial) * receiver_mask).sum(dims)
        residual_fill = (requested_fill - deposited).abs()
        requested_total = (requested * ~receiver_mask).sum(dims) + requested_fill.abs()
        residual_total = (residual * ~receiver_mask).sum(dims) + residual_fill
    requested_cut = (requested * cut).sum(dims)
    passed = (
        (requested_total >= _MIN_INITIAL_MAE * count)
        & torch.isfinite(requested_total)
        & torch.isfinite(residual_total)
        & (requested_cut > 0.0)
        & (requested_fill > 0.0)
        & (residual_total <= _MAX_ERROR_FRACTION * requested_total)
        & ((residual * cut).sum(dims) <= _MAX_ERROR_FRACTION * requested_cut)
        & (residual_fill <= _MAX_ERROR_FRACTION * requested_fill)
    )
    return residual_total / count, passed


def settled_surface_success(
    initial: torch.Tensor, target: torch.Tensor, surface: torch.Tensor, receiver_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Check whole-tray, cut-region, and fill-region height errors after settling.

    The maps contain absolute heights in metres on the last two axes. The start
    must differ meaningfully from the target and require cuts and fills. Success
    requires at least 55% lower absolute error across the tray and in each
    directional region. Cells requesting at least 0.5 mm of cut or fill define
    those regions, relative to that episode's starting surface. The caller checks
    whether the tool has cleared the bed and the soil is settled.
    """
    return surface_goal_statistics(initial, target, surface, receiver_mask)[1]


def balanced_surface_target(
    surface: torch.Tensor, cut_depth: torch.Tensor, receiver_weights: torch.Tensor, *, floor: float
) -> torch.Tensor:
    """Redistribute a requested cut into a disjoint weighted deposit on an equal-area grid.

    The three tensors have the same shape, with the spatial axes last. Heights
    and cut depths are in metres. Clamp the cut at the tray floor and divide the
    material actually removed among receiver cells in proportion to their
    nonnegative weights. This checks volume, not whether a robot can reach the
    requested shape.
    """
    if surface.ndim < 2 or surface.shape != cut_depth.shape or surface.shape != receiver_weights.shape:
        raise ValueError("Expected matching surface, cut, and receiver grids with two spatial axes.")
    if (
        not math.isfinite(floor)
        or not surface.is_floating_point()
        or not torch.isfinite(surface).all()
        or (surface < floor).any()
    ):
        raise ValueError("Expected finite floating point heights at or above a finite tray floor.")
    if (
        not torch.isfinite(cut_depth).all()
        or not torch.isfinite(receiver_weights).all()
        or (cut_depth < 0.0).any()
        or (receiver_weights < 0.0).any()
        or ((cut_depth > 0.0) & (receiver_weights > 0.0)).any()
    ):
        raise ValueError("Cut depths and receiver weights must be finite, nonnegative, and disjoint.")

    cut_surface = (surface - cut_depth).clamp_min(floor)
    removed = (surface - cut_surface).sum((-2, -1), keepdim=True)
    total_weight = receiver_weights.sum((-2, -1), keepdim=True)
    if (
        not torch.isfinite(removed).all()
        or not torch.isfinite(total_weight).all()
        or (removed <= 0.0).any()
        or (total_weight <= 0.0).any()
    ):
        raise ValueError("Each goal must remove material and have a receiver region.")
    return cut_surface + (receiver_weights / total_weight) * removed
