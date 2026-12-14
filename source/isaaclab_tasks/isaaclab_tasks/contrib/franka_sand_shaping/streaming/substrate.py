# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Canonical particle templates and solver storage for the Franka tabletop."""

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMPointsCfg
from isaaclab_newton.sim.spawners.mpm.mpm import _grid_parameters, spawn_mpm_particles

from isaaclab.utils import configclass

from ..crate_geometry import BED_FLOOR_Z, BED_X, BED_Y, SAND_TOP_Z
from ..shape_reset_bank import bed_layout
from .device_tiles import DEPTH_COLUMNS, DEPTH_PIXELS, DEPTH_ROWS

ORIGIN = np.array([BED_X[0], BED_Y[0]], dtype=np.float64)
TILE = 0.012
STRIDE = 8192
FIELDS = (
    ("particle_elastic_strain", 6, 15),
    ("particle_transform", 15, 24),
    ("particle_qd_grad", 24, 33),
    ("particle_stress", 33, 42),
    ("particle_Jp", 42, 43),
)


@dataclass(frozen=True)
class WindowSpec:
    """Native particle slots and the full-bed snapshot they represent."""

    capacity: int
    snapshot_path: Path


def _tile(keys):
    return (keys[..., 0] + 4096) * STRIDE + keys[..., 1] + 4096


def _tiles(xy):
    return _tile(np.floor((xy - ORIGIN) / TILE).astype(np.int64))


def _group(rows):
    if not len(rows):
        return {}
    keys = _tiles(rows[:, :2])
    order = np.argsort(keys, kind="stable")
    sorted_rows, keys = rows[order], keys[order]
    unique, first = np.unique(keys, return_index=True)
    return dict(zip(unique.tolist(), np.split(sorted_rows, first[1:]), strict=True))


def _as_records(state):
    p = np.asarray(state["particles"], dtype=np.float32)
    a = np.empty((len(p), 43), dtype=np.float32)
    a[:, :6] = p
    for name, lo, hi in FIELDS:
        a[:, lo:hi] = np.asarray(state["mpm_" + name]).reshape(len(p), hi - lo)
    if not np.isfinite(a).all():
        raise ValueError("The tabletop reset contains nonfinite particle state.")
    return a


def _summary(xyz, radius):
    """Sparse sufficient statistics for both subcell depth rasters of the registered task."""
    if not len(xyz):
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), 0
    xy, z = xyz[:, :2], xyz[:, 2]
    ix = np.floor((xy[:, 0] - BED_X[0]) * DEPTH_COLUMNS / (BED_X[1] - BED_X[0])).astype(np.int64)
    iy = np.floor((xy[:, 1] - BED_Y[0]) * DEPTH_ROWS / (BED_Y[1] - BED_Y[0])).astype(np.int64)
    inside = (ix >= 0) & (ix < DEPTH_COLUMNS) & (iy >= 0) & (iy < DEPTH_ROWS)
    valid = inside & np.isfinite(z) & (z < SAND_TOP_Z + 0.05)
    key = iy.clip(0, DEPTH_ROWS - 1) * DEPTH_COLUMNS + ix.clip(0, DEPTH_COLUMNS - 1) + (~valid) * DEPTH_PIXELS
    unique, inv = np.unique(key, return_inverse=True)
    tops = np.zeros(len(unique), dtype=np.float32)
    np.maximum.at(tops, inv.reshape(-1), np.maximum(z + radius - BED_FLOOR_Z, 0))
    return unique, tops, np.count_nonzero(~inside)


def resting_positions(key, counts, tops, floor, radius):
    """Reconstruct a cold tile's four columns for its initial observation and clearance raster."""
    counts = counts.astype(np.int64)
    column = np.repeat(np.arange(4), counts)
    rank = np.arange(len(column)) - np.repeat(counts.cumsum() - counts, counts)
    cell = 2 * np.array([key // STRIDE - 4096, key % STRIDE - 4096]) + np.column_stack((column % 2, column // 2))
    corner = (rank + cell[:, 0] + cell[:, 1]) % 4
    offset = 0.25 + 0.5 * np.column_stack((corner % 2, corner // 2))
    jitter = cell[:, 0] * 89 + cell[:, 1] * 137 + rank * 173
    offset[:, 0] += (jitter * 193 % 997 / 997.0 - 0.5) * 0.14
    offset[:, 1] += (jitter * 389 % 991 / 991.0 - 0.5) * 0.14
    top = tops[column]
    blend = np.where(counts[column] > 1, rank / np.maximum(counts[column] - 1, 1), 1.0)
    z = (1.0 - blend) * np.minimum(top, floor + radius) + blend * top
    return np.column_stack((ORIGIN + (cell + offset) * 0.006, z)).astype(np.float32)


class Substrate:
    """Immutable exact source tiles. Native snapshots are in the tray frame."""

    def __init__(self, state, radius):
        a = _as_records(state)
        self.size = len(a)
        self.tiles = _group(a)
        self.summaries = {k: _summary(v[:, :3], radius) for k, v in self.tiles.items()}


def _spawn_pool(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Author a bounded set of real slots at the original full bed's grain mass and radius."""
    first_particle, dimensions, spacing, mass, radius, _ = _grid_parameters(cfg)
    sites = cfg.capacity if cfg.initial_site_limit is None else cfg.initial_site_limit
    if not 1 <= sites <= cfg.capacity:
        raise ValueError("The initial seed site limit must be between one and the physical particle capacity.")
    width = math.ceil(math.sqrt(sites / dimensions[2]))
    lane = np.arange(cfg.capacity)
    if sites < cfg.capacity:
        # Only the constructor sees repeated sites. The terrain archive restores every lane before the first action.
        lane %= sites
    indices = np.column_stack(((lane // dimensions[2]) % width, lane // dimensions[2] // width, lane % dimensions[2]))
    positions = (indices * spacing + np.array([0.43, -0.12, first_particle[2]])).astype(np.float32)
    params = {
        f.name: getattr(cfg, f.name)
        for f in fields(MPMPointsCfg)
        if f.init and hasattr(cfg, f.name) and f.name not in {"func", "mass", "radius"}
    }
    points = MPMPointsCfg(**params, positions=positions, mass=mass, radius=radius)
    cfg.spawn_path = prim_path
    return spawn_mpm_particles(prim_path, points, translation=translation, orientation=orientation, **kwargs)


@configclass
class BoundedSoilGridCfg(MPMGridCfg):
    """Use the full-bed geometry to compute rest volume and author only the requested slots."""

    capacity: int = 100_000
    initial_site_limit: int | None = None
    func = _spawn_pool


def install_window(cfg, spec):
    source = cfg.scene.media.spawn
    if cfg.training_mpm_mode != "full" or cfg.streaming_capacity or spec.capacity < 1:
        raise ValueError("The bounded tabletop requires full PIC physics and a positive native slot count.")
    expected_layout = bed_layout(cfg)
    if tuple(cfg.heightmap_shape) != (DEPTH_ROWS // 2, DEPTH_COLUMNS // 2) or not np.allclose(
        expected_layout[:6], (*BED_X, *BED_Y, BED_FLOOR_Z, SAND_TOP_Z)
    ):
        raise ValueError("The archive requires the canonical AUER tray geometry and a 28 by 32 height map.")
    with np.load(spec.snapshot_path, allow_pickle=False) as flat:
        layout = flat["bed_layout"]
        _, _, _, mass, radius, _ = _grid_parameters(source)
        if layout.shape != (8,) or not np.allclose(layout, expected_layout, rtol=1e-6, atol=0):
            raise ValueError(
                f"The snapshot {spec.snapshot_path} does not match the AUER tray geometry and MPM discretization. "
                "Regenerate it with scripts/environments/state_machine/prepare_franka_sand_stroke.py."
            )
        if not np.allclose([flat["grain_mass_kg"], flat["particle_radius_m"]], [mass, radius], rtol=2e-5, atol=0):
            raise ValueError("The flat reset and native grain mass and radius must match.")
    values = {f.name: getattr(source, f.name) for f in fields(source) if f.init and f.name not in {"func", "capacity"}}
    cfg.scene.media.spawn = BoundedSoilGridCfg(
        **values, capacity=spec.capacity, initial_site_limit=cfg.initial_site_limit
    )
    cfg.scene.media.spawn.visual_height_palette = None
    cfg.settle_time = 0
