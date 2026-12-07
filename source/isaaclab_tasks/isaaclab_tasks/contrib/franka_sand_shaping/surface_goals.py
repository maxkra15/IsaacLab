# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Conservative height targets and completion criteria for an equal-area tray grid."""

from __future__ import annotations

import math

import torch

_MIN_INITIAL_MAE = 0.000015
_REGION_HEIGHT = 0.0005
_MAX_ERROR_FRACTION = 0.45


def settled_surface_success(initial: torch.Tensor, target: torch.Tensor, surface: torch.Tensor) -> torch.Tensor:
    """Check whole-tray, cut-region, and fill-region height errors after settling.

    The maps contain absolute heights in metres on the last two axes. The start
    must differ meaningfully from the target and require cuts and fills. Success
    requires at least 55% lower absolute error across the tray and in each
    directional region. Cells requesting at least 0.5 mm of cut or fill define
    those regions, relative to that episode's starting surface. The caller checks
    whether the tool has cleared the bed and the soil is settled.
    """
    change = target - initial
    requested = change.abs()
    residual = (target - surface).abs()
    cut = change <= -_REGION_HEIGHT
    fill = change >= _REGION_HEIGHT

    requested_total = requested.sum((-2, -1))
    residual_total = residual.sum((-2, -1))
    requested_cut = (requested * cut).sum((-2, -1))
    requested_fill = (requested * fill).sum((-2, -1))
    return (
        (requested_total >= _MIN_INITIAL_MAE * change.shape[-2] * change.shape[-1])
        & torch.isfinite(requested_total)
        & torch.isfinite(residual_total)
        & (requested_cut > 0.0)
        & (requested_fill > 0.0)
        & (residual_total <= _MAX_ERROR_FRACTION * requested_total)
        & ((residual * cut).sum((-2, -1)) <= _MAX_ERROR_FRACTION * requested_cut)
        & ((residual * fill).sum((-2, -1)) <= _MAX_ERROR_FRACTION * requested_fill)
    )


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
