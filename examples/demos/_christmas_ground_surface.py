# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reconstruct dense physical snow at RTX cadence without changing MPM state."""

from __future__ import annotations

import time
from builtins import ExceptionGroup

import numpy as np
import warp as wp
from _christmas_snow_visuals import (
    POWDER_SNOW_TILE_M,
    RESTING_SNOW_NORMAL,
    RESTING_SNOW_NORMAL_STRENGTH,
    RESTING_SNOW_TILE_M,
    snow_material_diagnostics,
)
from _christmas_surface_components import SnowSurfaceComponents
from _christmas_surface_kernel import ground_density_contribution
from _christmas_surface_mesh import SnowSurfaceMesh
from newton import ParticleFlags


@wp.kernel
def _classify_surface_coverage(
    points: wp.array[wp.vec3],
    radii: wp.array[wp.float32],
    eligible: wp.array[wp.int32],
    G: wp.array[wp.mat33],
    determinants: wp.array[wp.float32],
    grid: wp.uint64,
    selection: wp.array[wp.int32],
):
    particle = wp.tid()
    selection[particle] = 0
    if eligible[particle] != 0:
        query = wp.hash_grid_query(grid, points[particle], 0.040)
        neighbor = int(0)
        density = float(0.0)
        while wp.hash_grid_query_next(query, neighbor):
            if eligible[neighbor] != 0:
                distance = wp.length(G[neighbor] * (points[particle] - points[neighbor]))
                if distance < 2.0:
                    density += ground_density_contribution(radii[neighbor], determinants[neighbor], distance)
        # Keep grains near the boundary: the sampled isosurface can miss a
        # marginal continuous peak. Hide only parents safely inside the bulk.
        if density >= 0.4:
            selection[particle] = int(ParticleFlags.ACTIVE)


@wp.kernel(enable_backward=False)
def _select_loose_grains(
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    initial_positions: wp.array[wp.vec3],
    radii: wp.array[wp.float32],
    eligible: wp.array[wp.int32],
    mesh_eligible: wp.array[wp.int32],
    covered: wp.array[wp.int32],
    has_mesh: bool,
    loose: wp.array[wp.int32],
):
    parent = wp.tid()
    loose[parent] = 0
    if eligible[parent] == 0 or covered[parent] != 0:
        return
    # Keep dislodged parcels visible as they settle. The displacement test
    # also catches slow breakout while leaving quiet edge grains to the mesh.
    diameter = 2.0 * radii[parent]
    offset = positions[parent] - initial_positions[parent]
    velocity = velocities[parent]
    uses_backing = mesh_eligible[parent] == 0
    if uses_backing:
        # The static backing already covers downward settling at the clearing.
        # Publish snow that slides or lifts away from that quiet surface.
        offset[2] = wp.max(0.0, offset[2])
        velocity[2] = wp.max(0.0, velocity[2])
    displaced = wp.length_sq(offset) >= diameter * diameter
    moving = wp.length_sq(velocity) >= 0.01
    if (not has_mesh and not uses_backing) or displaced or moving:
        loose[parent] = 1


@wp.func
def _detail_region_weight(point: wp.vec3, bounds: wp.vec4) -> float:
    if bounds[0] >= bounds[2]:
        return 0.0
    distance = wp.max(
        wp.max(bounds[0] - point[0], point[0] - bounds[2]), wp.max(bounds[1] - point[1], point[1] - bounds[3])
    )
    return 1.0 - wp.smoothstep(0.02, 0.12, distance)


@wp.kernel
def _apply_resting_snow_detail(
    points: wp.array[wp.vec3],
    surface_normals: wp.array[wp.vec3],
    tile: wp.array2d[wp.vec3],
    walking_bounds: wp.vec4,
    hill_bounds: wp.vec4,
    period: float,
    display_normals: wp.array[wp.vec3],
):
    vertex = wp.tid()
    point = points[vertex]
    normal = surface_normals[vertex]
    # The hill already has more geometric relief than the walking bed. Fade
    # both blends into the coarse clearing and preserve steep print walls.
    weight = wp.static(RESTING_SNOW_NORMAL_STRENGTH) * wp.max(
        _detail_region_weight(point, walking_bounds), 0.65 * _detail_region_weight(point, hill_bounds)
    )
    weight *= wp.smoothstep(0.35, 0.80, normal[2])
    if weight > 0.0:
        uv = wp.vec2(point[0], point[1]) / period
        u = (uv[0] - wp.floor(uv[0])) * float(tile.shape[1]) - 0.5
        v = (uv[1] - wp.floor(uv[1])) * float(tile.shape[0]) - 0.5
        x = int(wp.floor(u))
        y = int(wp.floor(v))
        x0 = (x + tile.shape[1]) % tile.shape[1]
        y0 = (y + tile.shape[0]) % tile.shape[0]
        x1 = (x0 + 1) % tile.shape[1]
        y1 = (y0 + 1) % tile.shape[0]
        bottom = wp.lerp(tile[y0, x0], tile[y0, x1], u - float(x))
        top = wp.lerp(tile[y1, x0], tile[y1, x1], u - float(x))
        detail = wp.lerp(bottom, top, v - float(y))
        tangent = wp.normalize(wp.vec3(1.0, 0.0, 0.0) - normal * normal[0])
        bitangent = wp.cross(normal, tangent)
        local = wp.lerp(wp.vec3(0.0, 0.0, 1.0), detail, weight)
        normal = wp.normalize(tangent * local[0] + bitangent * local[1] + normal * local[2])
    display_normals[vertex] = normal


class SnowGroundSurface(SnowSurfaceMesh):
    """Keep bounded native extraction storage and a render-owned neighbor grid."""

    def __init__(self, sim, solver, particle_ranges, renderers, initial_positions):
        self._backend = sim.backend_manager.backend
        self._solver = solver
        self._renderers = tuple(dict.fromkeys(renderers))
        flags = np.zeros(solver.model.particle_count, dtype=np.int32)
        for start, count in particle_ranges:
            flags[start : start + count] = 1
        self.uses_powder_texture = snow_material_diagnostics()["profile"] == "powder"
        mesh_flags = flags.copy()
        if self.uses_powder_texture:
            for path, (start, count) in self._backend.particle_ranges.items():
                if "/SnowCarpetClearing/" in path:
                    mesh_flags[start : start + count] = 0
        self._count = int(mesh_flags.sum())
        self._backed_count = int(flags.sum()) - self._count
        self.eligible = wp.array(mesh_flags, dtype=wp.int32, device=solver.model.device)
        self._loose_candidates = (
            wp.array(flags, dtype=wp.int32, device=solver.model.device) if self._backed_count else self.eligible
        )
        self._surface_flags = wp.array(
            mesh_flags * int(ParticleFlags.ACTIVE), dtype=wp.int32, device=solver.model.device
        )
        self._selection = wp.zeros_like(self.eligible)
        self.loose_grain_parents = wp.zeros_like(self.eligible)
        self._initial_positions = wp.array(initial_positions, dtype=wp.vec3, device=solver.model.device)
        self._grid = wp.HashGrid(128, 128, 128, device=solver.model.device)
        self._grid.reserve(solver.model.particle_count)
        from _christmas_surface_kernel import create_ground_surface

        self._voxel_size = min(0.0055, 0.35 * solver.voxel_size)
        # Finer lattice spacing consumes more cells throughout the kernel's support.
        self._max_grid_cells = 2**26 if self._voxel_size < 0.0055 else 2**24
        if any("/SnowCarpetClearing/" in path for path in self._backend.particle_ranges):
            self._max_grid_cells = max(self._max_grid_cells, 2**25)
        self._surface, self._kernel_provenance = create_ground_surface(
            solver, voxel_size=self._voxel_size, max_grid_cells=self._max_grid_cells
        )
        hill_flags = np.zeros(solver.model.particle_count, dtype=np.int32)
        self._hill_detail_bounds = wp.vec4(0.0)
        for path, (start, count) in self._backend.particle_ranges.items():
            tokens = path.split("/")
            if any(token.startswith("SnowHill") for token in tokens):
                hill_flags[start : start + count] = 1
            if "SnowHillPowder" in tokens and count:
                xy = initial_positions[start : start + count, :2]
                self._hill_detail_bounds = wp.vec4(*xy.min(axis=0), *xy.max(axis=0))
        self._hill_count = int(hill_flags.sum())
        self._hill_parents = wp.array(hill_flags, dtype=wp.int32, device=solver.model.device)
        self._surface._snow_hill_mask = self._hill_parents
        walking_flags = np.zeros(solver.model.particle_count, dtype=np.int32)
        walking_roles = {"SnowBase", "SnowCarpet", "SnowCarpetRollout", "SnowCarpetEntry"}
        for path, (start, count) in self._backend.particle_ranges.items():
            if walking_roles.intersection(path.split("/")):
                walking_flags[start : start + count] = 1
        fine_walking_flags = walking_flags & (solver.model.particle_radius.numpy() <= 0.0051)
        self._walking_count = int(fine_walking_flags.sum())
        self._walking_parents = wp.array(fine_walking_flags, dtype=wp.int32, device=solver.model.device)
        self._surface._snow_walking_mask = self._walking_parents
        self._walking_detail_bounds = wp.vec4(0.0)
        walking_detail = walking_flags.any()
        if walking_detail:
            # Coarser MPM sampling still gets the same fine material detail.
            xy = initial_positions[walking_flags != 0, :2]
            self._walking_detail_bounds = wp.vec4(*xy.min(axis=0), *xy.max(axis=0))
        self._crystals = None
        if self.uses_powder_texture:
            from _christmas_snow_crystals import SnowCrystalFacets

            self._crystals = SnowCrystalFacets(
                [list(self._walking_detail_bounds), list(self._hill_detail_bounds)],
                initial_positions[flags != 0],
                solver.model.device,
                sim.cfg.dt,
            )
        self._resting_normals = None
        hill_detail = self._hill_detail_bounds[0] < self._hill_detail_bounds[2]
        if not self.uses_powder_texture and (walking_detail or hill_detail):
            from PIL import Image

            with Image.open(RESTING_SNOW_NORMAL) as image:
                # USD v starts at the bottom. Match the static linear texture's
                # sampling, including texel centres and repeat at tile edges.
                pixels = np.asarray(image.convert("RGB"), dtype=np.float32)[::-1] * (2.0 / 255.0) - 1.0
            self._resting_normals = wp.array(pixels, dtype=wp.vec3, ndim=2, device=solver.model.device)
        self._components = SnowSurfaceComponents(device=solver.model.device)
        self._empty_points = wp.empty(0, dtype=wp.vec3, device=solver.model.device)
        self._empty_indices = wp.empty(0, dtype=wp.int32, device=solver.model.device)
        self._display_normals = self._empty_points
        self._vertices, self._indices, self._normals = self._empty_points, self._empty_indices, self._empty_points
        self._step = None
        self._extractions = self._empty_extractions = 0
        self._first_ms = None
        self._warm_total_ms = self._warm_max_ms = 0.0
        self._active_count = None
        self._initialize_publisher(POWDER_SNOW_TILE_M if self.uses_powder_texture else None)

    def prepare(self, physics_step):
        """Select and extract once per rendered state, including sleeping terrain."""
        if self._step == physics_step:
            return
        for renderer in self._renderers:
            errors = renderer.drain_pending_renders()
            if errors:
                raise ExceptionGroup("RTX renders failed before ground extraction", errors)
        state = self._backend.solver.entry_state("snow", phase="current")
        started = time.perf_counter()
        self._surface._snow_frames = state.mpm.particle_transform
        self._surface._snow_history = state.mpm.particle_Jp
        # Include the complete live terrain role in the density field. Quiet
        # clearing parcels use the static backing in the powder profile.
        mesh = self._solver.extract_particle_surface(state, self._surface, particle_flags=self._surface_flags)
        self._grid.build(state.particle_q, 0.040)
        wp.launch(
            _classify_surface_coverage,
            dim=self._solver.model.particle_count,
            inputs=[
                state.particle_q,
                self._solver._mpm_model.particle_radius,
                self.eligible,
                self._surface._G,
                self._surface._det_G,
                self._grid.id,
                self._selection,
            ],
            device=self._solver.model.device,
        )
        vertices, indices, normals = mesh.to_arrays()
        self._active_count = mesh._active_particle_count
        if vertices is None:
            vertices, indices, normals = self._empty_points, self._empty_indices, self._empty_points
            self._empty_extractions += 1
        # Weak kernel tails can form opaque islands even though their physical
        # parents already render as fine grains. Keep the connected bulk and
        # small components with a covered parent; discard only redundant skins.
        indices = self._components.prepare(
            vertices,
            indices,
            normals,
            state.particle_q,
            self._selection,
            region_radius=None,
            max_extent=0.15,
            preserve_dense_components=True,
        )
        if self._crystals is not None:
            self._crystals.prepare(physics_step, self._components)
        wp.launch(
            _select_loose_grains,
            dim=self._solver.model.particle_count,
            inputs=[
                state.particle_q,
                state.particle_qd,
                self._initial_positions,
                self._solver._mpm_model.particle_radius,
                self._loose_candidates,
                self.eligible,
                self._selection,
                bool(indices.size),
                self.loose_grain_parents,
            ],
            device=self._solver.model.device,
        )
        if len(vertices) and self._resting_normals is not None:
            if len(vertices) > len(self._display_normals):
                capacity = 1 << (len(vertices) - 1).bit_length()
                self._display_normals = wp.empty(capacity, dtype=wp.vec3, device=vertices.device)
            display_normals = self._display_normals[: len(vertices)]
            wp.launch(
                _apply_resting_snow_detail,
                dim=len(vertices),
                inputs=[
                    vertices,
                    normals,
                    self._resting_normals,
                    self._walking_detail_bounds,
                    self._hill_detail_bounds,
                    RESTING_SNOW_TILE_M,
                    display_normals,
                ],
                device=vertices.device,
            )
            normals = display_normals
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._vertices, self._indices, self._normals = vertices, indices, normals
        self._step = physics_step
        if self._extractions == 0:
            self._first_ms = elapsed_ms
        else:
            self._warm_total_ms += elapsed_ms
            self._warm_max_ms = max(self._warm_max_ms, elapsed_ms)
        self._extractions += 1

    def author(self, stage, path, material):
        """Author the terrain mesh and its optional stable snow facets."""
        super().author(stage, path, material)
        if self._crystals is not None:
            self._crystals.author(stage, f"{path}Crystals")

    def publish(self, renderer, mesh_path, grain_path=None):
        """Send the surface and its glints once for the current physics tick."""
        if self._uploaded_step.get(renderer) == self._step:
            return
        super().publish(renderer, mesh_path, grain_path)
        if self._crystals is not None:
            self._crystals.publish(renderer, f"{mesh_path}Crystals")

    def diagnostics(self):
        """Read the dense count only when explicitly requesting diagnostics."""
        return {
            "representation": "native dense-terrain density isosurface; RTX only",
            "eligible_particles": self._count,
            "static_backed_loose_grain_parents": self._backed_count,
            "hill_parents_with_identity_preserving_isotropic_support": self._hill_count,
            "fine_walking_parents_with_20mm_horizontal_support": self._walking_count,
            "ground_surface_shading": "world-XY powder normal texture"
            if self.uses_powder_texture
            else ("world-XY resting snow normal detail" if self._resting_normals is not None else None),
            "crystal_facets": None if self._crystals is None else self._crystals.diagnostics(),
            "surface_input_particles": None if self._active_count is None else int(self._active_count.numpy()[0]),
            "mesh_covered_parents": int(np.count_nonzero(self._selection.numpy())),
            "voxel_size_m": self._voxel_size,
            "kernel_radius_m": 0.040,
            "adaptive_kernel": self._kernel_provenance,
            "density_threshold": 0.25,
            "max_grid_cells": self._max_grid_cells,
            "grain_coverage_query_radius_m": 0.040,
            "grain_coverage_rule": ("Native density at a reconstructed parent >=0.4; surface threshold is 0.25"),
            "loose_grain_rule": (
                "Uncovered parcels above 0.10 m/s or displaced by one diameter. "
                "Static-backed clearing only tests lateral and upward movement."
            ),
            "vertices": len(self._vertices),
            "triangles": len(self._indices) // 3,
            "extractions": self._extractions,
            "last_physics_step": self._step,
            "empty_extractions_with_full_grain_fallback": self._empty_extractions,
            "component_filter": self._components.diagnostics(),
            "first_selection_and_extraction_wall_ms": self._first_ms,
            "warm_selection_and_extraction_wall_ms_mean": self._warm_total_ms / max(1, self._extractions - 1),
            "warm_selection_and_extraction_wall_ms_max": self._warm_max_ms,
            "timing_scope": (
                "Extraction, coverage, component filtering, normal detail dispatch and count sync; excluding RTX"
            ),
        }
