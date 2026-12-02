# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sparse optical facets on undisturbed reconstructed snow."""

from __future__ import annotations

import numpy as np
import warp as wp
from _christmas_snow_visuals import create_snow_crystal_material
from _christmas_surface_mesh import publish_mesh_attributes


@wp.kernel(enable_backward=False)
def _place_crystals(
    mesh: wp.uint64,
    face_components: wp.array[wp.int32],
    component_keep: wp.array[wp.int32],
    seeds: wp.array[wp.vec2],
    offsets: wp.array[wp.vec3],
    top: float,
    span: float,
    trace: bool,
    record_rest: bool,
    rest: wp.array[float],
    disturbed: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
):
    index = wp.tid()
    seed = seeds[index]
    height = float(-20.0)
    if trace and mesh != wp.uint64(0):
        ray = wp.mesh_query_ray(mesh, wp.vec3(seed[0], seed[1], top), wp.vec3(0.0, 0.0, -1.0), span)
        if ray.result and ray.normal[2] > 0.50 and component_keep[face_components[ray.face]] != 0:
            height = top - ray.t + 0.00025
    if record_rest:
        rest[index] = height
        disturbed[index] = int(height < -19.0)
    elif trace and wp.abs(height - rest[index]) > 0.0015:
        disturbed[index] = 1
    if disturbed[index] != 0:
        height = -20.0
    center = wp.vec3(seed[0], seed[1], height)
    for corner in range(3):
        offset_index = 3 * index + corner
        vertices[offset_index] = center + offsets[offset_index]


class SnowCrystalFacets:
    """Trace fixed scatter positions through the existing surface BVH."""

    def __init__(self, bounds, initial_positions, device, dt: float):
        rectangles = np.asarray(bounds, dtype=np.float32).reshape(-1, 2, 2)
        areas = np.maximum(rectangles[:, 1] - rectangles[:, 0], 0.0).prod(axis=1)
        rng = np.random.default_rng(431)
        total_area = areas.sum()
        count = min(12_000, int(5000.0 * total_area))
        if count:
            regions = rng.choice(len(rectangles), size=count, p=areas.astype(np.float64) / areas.sum(dtype=np.float64))
            lower, upper = rectangles[regions].transpose(1, 0, 2)
            xy = rng.uniform(lower, upper).astype(np.float32)
        else:
            xy = np.empty((0, 2), dtype=np.float32)
        scale = rng.uniform(0.00023, 0.00062, size=(count, 1))
        angle = rng.uniform(0.0, 2.0 * np.pi, size=count)
        tangent = scale * np.column_stack((np.cos(angle), np.sin(angle), rng.normal(0.0, 0.30, count)))
        across = scale * np.column_stack((-np.sin(angle), np.cos(angle), rng.normal(0.0, 0.30, count)))
        offsets = np.stack((-tangent, tangent, across), axis=1).reshape(-1, 3)
        self._seeds = wp.array(xy, dtype=wp.vec2, device=device)
        self._offsets = wp.array(offsets, dtype=wp.vec3, device=device)
        self._vertices = wp.empty(self._offsets.shape, dtype=wp.vec3, device=device)
        self._rest = wp.zeros(count, dtype=wp.float32, device=device)
        self._disturbed = wp.zeros(count, dtype=wp.int32, device=device)
        self._empty_indices = wp.empty(0, dtype=wp.int32, device=device)
        self._top = float(initial_positions[:, 2].max()) + 0.20
        self._span = self._top - float(initial_positions[:, 2].min()) + 0.10
        self._rest_step = round(0.8 / dt)
        self._rest_ready = False
        self._queries = {}

    def prepare(self, step, components):
        """Scatter on upward retained faces and suppress glints after disturbance."""
        if not self._seeds.size:
            return
        mesh_id = components.mesh_id
        trace = step >= self._rest_step and mesh_id != 0
        record = trace and not self._rest_ready
        wp.launch(
            _place_crystals,
            dim=self._seeds.size,
            inputs=[
                mesh_id,
                components.face_components if mesh_id else self._empty_indices,
                components.component_keep if mesh_id else self._empty_indices,
                self._seeds,
                self._offsets,
                self._top,
                self._span,
                trace,
                record,
                self._rest,
                self._disturbed,
                self._vertices,
            ],
            device=self._vertices.device,
        )
        self._rest_ready |= record

    def author(self, stage, path):
        """Keep a fixed triangle layout for subsequent native position uploads."""
        if not self._seeds.size:
            return
        from pxr import UsdGeom, UsdShade, Vt

        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(self._vertices.numpy()))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(self._seeds.size, 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(self._vertices.size, dtype=np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(create_snow_crystal_material(stage, f"{path}Material"))

    def publish(self, renderer, path):
        """Move the existing facets after the surface has been reconstructed."""
        if not self._seeds.size:
            return
        if renderer not in self._queries:
            self._queries[renderer] = (
                renderer.geometry_resources.enter_context(renderer.scene.query([path]))
                if renderer._use_ovstage
                else None
            )
            renderer.geometry_resources.callback(self._queries.pop, renderer, None)
        publish_mesh_attributes(
            renderer, path, self._queries[renderer], self._vertices.device, {"points": self._vertices}
        )

    def diagnostics(self):
        """Report the size and anchoring rules of the authored optical facets."""
        disturbed = self._disturbed.numpy()
        return {
            "seeds": int(self._seeds.size),
            "settled_reference_captured": self._rest_ready,
            "stable_facets": int((disturbed == 0).sum()) if self._rest_ready else 0,
            "height_change_cutoff_m": 0.0015,
            "physics_writes": 0,
        }
