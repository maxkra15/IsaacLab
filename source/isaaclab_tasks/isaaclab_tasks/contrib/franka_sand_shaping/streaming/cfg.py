# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene and physical reset inputs for the directed sand stroke."""

from isaaclab.utils import configclass

from ..sand_shaping_env_cfg import FrankaSandShapeWorkspaceEnvCfg


@configclass
class FrankaSandStrokeEnvCfg(FrankaSandShapeWorkspaceEnvCfg):
    """Follow a directed 4–10 cm cut with seven joint commands and 74 local observations."""

    observation_space = 74
    episode_length_s = 8.0
    flat_state_file: str = "datasets/franka_sand_stroke/flat.npz"
    """Settled full-bed material and arm snapshot used to initialize each bounded particle pool."""
    host_bank_file: str | None = None
    """Optional host NPZ of physical reset states paired with the staged goal library."""
    reset_bank_probability = 0.0
    window_particle_capacity: int | None = 270_000
    """Physical particle slots per tray, including moving material away from the tool."""
    footprint_capacity: int | None = 90_000
    """Approximate particle budget for the square patch surrounding the tool."""
    compact_reset_sources: bool = False
    """Compress stationary regions outside each reset's initial tool footprint."""
    sensor_aligned_archive: bool = True
    """Preserve grain counts and height extrema in each native depth sample of an archived tile."""
    rigid_contact_nodes_per_tray: int | None = 32_768
    skip_mpm_proxy_broadphase: bool = True
    initial_site_limit: int | None = 60_000
    """Maximum unique emitter sites needed before the first physical snapshot is restored."""
    sparse_reserve_per_world: tuple[int, int, int, int] = (32_768, 1_024, 64, 32)
