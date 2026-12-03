# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read physical SandShape starts paired with the achieved goals they demonstrate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .sand_shaping_env_cfg import FrankaSandShapeWorkspaceEnvCfg

MPM_SNAPSHOT_FIELDS = (
    "particle_elastic_strain",
    "particle_transform",
    "particle_qd_grad",
    "particle_stress",
    "particle_Jp",
)


def bed_layout(cfg: FrankaSandShapeWorkspaceEnvCfg) -> np.ndarray:
    """Describe the tray frame and particle spacing used to capture a state."""
    tray, sand = cfg.scene.trays.spawn, cfg.scene.media.spawn
    return np.array(
        (
            *tray.bed_x,
            *tray.bed_y,
            tray.bed_floor_z,
            tray.sand_top_z,
            sand.voxel_size,
            sand.particles_per_cell,
        ),
        dtype=np.float32,
    )


def load_shape_reset_bank(
    path: str, library: torch.Tensor, layout: np.ndarray, particle_count: int, joint_count: int
) -> dict[str, torch.Tensor]:
    """Load finite full-bed snapshots and check their goal IDs against the training library."""
    shapes = {
        "joint_position": (joint_count,),
        "joint_velocity": (joint_count,),
        "joint_target": (joint_count,),
        "action": (joint_count,),
        "particles": (particle_count, 6),
        "flat_surface": library.shape[1:],
        "goal_displacement": library.shape[1:],
    }
    shapes.update({f"mpm_{name}": (particle_count, 3, 3) for name in MPM_SNAPSHOT_FIELDS})
    shapes["mpm_particle_Jp"] = (particle_count,)
    with np.load(path, allow_pickle=False) as data:
        missing = (shapes.keys() | {"goal_index", "bed_layout"}) - set(data.files)
        if missing:
            raise ValueError(f"Missing SandShape reset bank fields: {sorted(missing)}.")
        ids = data["goal_index"]
        if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(library):
            raise ValueError("A reset bank must give one valid achieved-goal library index per start.")
        if not np.array_equal(data["bed_layout"], np.broadcast_to(layout, (len(ids), len(layout)))):
            raise ValueError("Reset bank tray dimensions and particle spacing must match the current scene.")
        bank = {"goal_index": torch.as_tensor(ids, dtype=torch.long, device=library.device)}
        for name, shape in shapes.items():
            values = data[name]
            if values.shape != (len(ids), *shape) or values.dtype.kind != "f" or not np.isfinite(values).all():
                raise ValueError(f"Reset bank field {name!r} must be finite with shape {(len(ids), *shape)}.")
            bank[name] = torch.as_tensor(values, dtype=library.dtype, device=library.device)
    if not torch.equal(bank.pop("goal_displacement"), library[bank["goal_index"]]):
        raise ValueError("Reset bank goal displacements must match their indexed achieved-goal library entries.")
    if (bank["flat_surface"] + library[bank["goal_index"]] < 0).any():
        raise ValueError("A reset bank target extends below the tray floor.")
    return bank
