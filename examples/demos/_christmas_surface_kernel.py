# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isolate the demo's adaptive visual-density hook into pinned Newton internals.

The native context exposes a global support radius. This hook
changes its renderer-owned kernel matrices before native field construction;
particle positions, represented volumes, selection flags and MPM state remain
untouched. The maximum support still matches the native allocation contract.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import types
from pathlib import Path

import warp as wp
from newton import ParticleFlags
from newton._src.geometry import particle_surface_kernels as native_kernels
from newton.geometry import ParticleSurface


@wp.func
def ground_density_contribution(radius: float, determinant: float, scaled_distance: float) -> float:
    """Evaluate the pinned native density kernel for surface/grain agreement."""
    volume = 8.0 * radius * radius * radius
    return volume * wp.static(1.0 / math.pi) * determinant * native_kernels._cubic_bspline(scaled_distance)


@wp.kernel
def _isotropize_hill_support(
    hill_parents: wp.array[wp.int32],
    determinants: wp.array[wp.float32],
    G: wp.array[wp.mat33],
    reach: wp.array[wp.vec3],
):
    particle = wp.tid()
    if hill_parents[particle] != 0 and determinants[particle] > 0.0:
        scale = wp.pow(determinants[particle], 1.0 / 3.0)
        G[particle] = wp.mat33(scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale)
        reach[particle] = wp.vec3(2.0 / scale)


@wp.kernel
def _walking_density_support(
    walking_parents: wp.array[wp.int32],
    G: wp.array[wp.mat33],
    determinants: wp.array[wp.float32],
    reach: wp.array[wp.vec3],
):
    particle = wp.tid()
    if walking_parents[particle] != 0 and determinants[particle] > 0.0:
        vertical = reach[particle][2]
        horizontal = wp.max(vertical, 0.020)
        h = 2.0 / horizontal
        v = 2.0 / vertical
        G[particle] = wp.mat33(h, 0.0, 0.0, 0.0, h, 0.0, 0.0, 0.0, v)
        determinants[particle] = h * h * v
        reach[particle] = wp.vec3(horizontal, horizontal, vertical)


@wp.kernel
def _ground_density_kernel(
    positions: wp.array[wp.vec3],
    radii: wp.array[wp.float32],
    frames: wp.array[wp.mat33],
    history: wp.array[wp.float32],
    use_material_frames: int,
    flags: wp.array[wp.int32],
    use_flags: int,
    worlds: wp.array[wp.int32],
    use_worlds: int,
    world_count: int,
    G: wp.array[wp.mat33],
    det_G: wp.array[wp.float32],
    reach: wp.array[wp.vec3],
    fallback: wp.array[wp.int32],
):
    particle = wp.tid()
    world = int(0)
    if use_worlds != 0:
        world = worlds[particle]
    active = use_flags == 0 or (flags[particle] & int(ParticleFlags.ACTIVE)) != 0
    radius = radii[particle]
    if active and world >= 0 and world < world_count and radius > 0.0 and wp.isfinite(radius):
        fraction = wp.clamp((radius - 0.005) / (0.00794 - 0.005), 0.0, 1.0)
        # Coarse parcels must retain overlapping support after rolling off the
        # hill. Shrinking their kernels at the apron made each parcel a pebble.
        support = 0.012 + 0.020 * fraction
        # Give the coarser outer hill enough overlap to reconstruct a continuous
        # surface. Retain the narrower vertical support over the walking bed.
        blend = wp.clamp((-2.02 - positions[particle][0]) / 0.08, 0.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        support += blend * ((0.025 + 0.015 * fraction) - support)
        # Curved normal-depth cells carry slightly larger represented volumes
        # than flat cells. Keep their surface equally smooth across that change.
        # A single fine parcel must stay below the .25 surface threshold.
        # The former 20x20x12 mm kernel could mesh an isolated parcel as a bead.
        horizontal_support = wp.max(support, 0.030 + 0.010 * fraction)
        if use_material_frames != 0:
            # Stretched loose parcels need round overlapping supports rather
            # than the thin kernel retained by the compact footprint layer.
            _u, stretches, _v = wp.svd3(frames[particle])
            stretch = wp.max(stretches[0], wp.max(stretches[1], stretches[2]))
            disturbed = wp.clamp((stretch - 1.2) / 0.6, 0.0, 1.0)
            loose = wp.clamp((history[particle] - 0.93) / 0.04, 0.0, 1.0)
            support += disturbed * loose * (horizontal_support - support)
        horizontal_scale = 2.0 / horizontal_support
        vertical_scale = 2.0 / support
        G[particle] = wp.mat33(horizontal_scale, 0.0, 0.0, 0.0, horizontal_scale, 0.0, 0.0, 0.0, vertical_scale)
        det_G[particle] = horizontal_scale * horizontal_scale * vertical_scale
        reach[particle] = wp.vec3(horizontal_support, horizontal_support, support)
        fallback[particle] = 0
    else:
        G[particle] = wp.mat33(0.0)
        det_G[particle] = 0.0
        reach[particle] = wp.vec3(0.0)
        fallback[particle] = 0


def create_ground_surface(solver, *, voxel_size: float = 0.0055, max_grid_cells: int = 2**24):
    """Create the bounded native context and verify the private hook contract."""
    expected = (
        "self",
        "workspace",
        "positions",
        "particle_count",
        "flags",
        "use_flags",
        "particle_world",
        "use_worlds",
        "device",
    )
    actual = tuple(inspect.signature(ParticleSurface._prepare_particle_values).parameters)
    if actual != expected or native_kernels._DENSITY_KERNEL_SUPPORT != 2.0:
        raise RuntimeError("Newton's private particle-surface kernel API changed; revalidate the snow renderer.")
    context = solver.create_particle_surface(
        voxel_size=voxel_size,
        max_grid_cells=max_grid_cells,
        kernel_radius=0.040,
        threshold=0.25,
        smooth_lambda=0.0,
        anisotropic=False,
        field_smooth_iterations=0,
        mesh_smooth_iterations=0,
        redistance_iterations=0,
    )
    required = ("_G", "_det_G", "_density_reach", "_isotropic_fallback", "_world_count")
    if (
        not all(hasattr(context, name) for name in required)
        or context._kernel_scale != 0.5
        or context._surface_method != "density"
        or context._anisotropic
    ):
        raise RuntimeError("Newton's native density workspace is incompatible with the adaptive snow renderer.")
    original = context._prepare_particle_values
    radii = solver._mpm_model.particle_radius
    context._snow_frames = None
    context._snow_history = None
    context._snow_hill_mask = None
    context._snow_walking_mask = None

    def prepare(self, workspace, positions, particle_count, flags, use_flags, particle_world, use_worlds, device):
        original(workspace, positions, particle_count, flags, use_flags, particle_world, use_worlds, device)
        wp.launch(
            _ground_density_kernel,
            dim=particle_count,
            inputs=[
                positions,
                radii,
                self._snow_frames,
                self._snow_history,
                int(self._snow_frames is not None and self._snow_history is not None),
                flags,
                use_flags,
                particle_world,
                use_worlds,
                self._world_count,
                self._G,
                self._det_G,
                self._density_reach,
                self._isotropic_fallback,
            ],
            device=device,
        )
        if self._snow_hill_mask is not None:
            wp.launch(
                _isotropize_hill_support,
                dim=particle_count,
                inputs=[self._snow_hill_mask, self._det_G, self._G, self._density_reach],
                device=device,
            )
        if self._snow_walking_mask is not None:
            wp.launch(
                _walking_density_support,
                dim=particle_count,
                inputs=[self._snow_walking_mask, self._G, self._det_G, self._density_reach],
                device=device,
            )

    context._prepare_particle_values = types.MethodType(prepare, context)
    source = Path(inspect.getsourcefile(ParticleSurface))
    provenance = {
        "private_api": "ParticleSurface._prepare_particle_values",
        "native_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "kernel_support_min_max_m": [0.012, 0.040],
        "vertical_kernel_support_rule": (
            "base=0.012+0.020*f; b=smoothstep(clamp((-2.02-x)/0.08,0,1)); vertical=base+b*(0.025+0.015*f-base)"
        ),
        "horizontal_kernel_support_rule": "max(vertical_support, 0.030+0.010*f)",
        "coarse_fraction": "f = clamp((physical_radius - 0.005) / 0.00294, 0, 1)",
        "quiet_fine_walking_support_xyz_m": [0.020, 0.020, 0.012],
        "walking_support_rule": "Named fine walking parents: horizontal=max(vertical,0.020); vertical unchanged",
        "loose_deformed_support_rule": (
            "vertical += clamp((max_singular(F)-1.2)/0.6,0,1)*clamp((Jp-0.93)/0.04,0,1)*(horizontal-vertical)"
        ),
        "hill_shape_rule": "Original hill particle IDs use G=cbrt(det_G)*I; determinant and volume weights unchanged",
        "represented_volume": "Unchanged native 8 * physical_radius^3 density normalization",
        "position_field_mesh_smoothing": [0, 0, 0],
        "physical_state_writes": 0,
    }
    return context, provenance
