# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replace small detached render surfaces with their physical parents' fine grains."""

from __future__ import annotations

import math

import warp as wp


@wp.func
def _root(parents: wp.array[wp.int32], vertex: int):
    result = vertex
    while parents[result] != result:
        result = parents[result]
    return result


@wp.func
def _join(parents: wp.array[wp.int32], first: int, second: int):
    a = _root(parents, first)
    b = _root(parents, second)
    while a != b:
        lower = wp.min(a, b)
        upper = wp.max(a, b)
        previous = wp.atomic_min(parents, upper, lower)
        # A concurrent union may already have attached upper. Join its old
        # parent as well, so lowering this link cannot disconnect that tree.
        a = _root(parents, lower)
        b = _root(parents, previous)


@wp.kernel
def _initialize(parents: wp.array[wp.int32]):
    vertex = wp.tid()
    parents[vertex] = vertex


@wp.kernel
def _join_faces(indices: wp.array[wp.int32], parents: wp.array[wp.int32]):
    face = wp.tid()
    first = indices[3 * face]
    _join(parents, first, indices[3 * face + 1])
    _join(parents, first, indices[3 * face + 2])


@wp.kernel
def _compress(parents: wp.array[wp.int32]):
    vertex = wp.tid()
    parents[vertex] = _root(parents, vertex)


@wp.kernel
def _component_bounds(
    vertices: wp.array[wp.vec3],
    parents: wp.array[wp.int32],
    lower: wp.array2d[wp.float32],
    upper: wp.array2d[wp.float32],
    counts: wp.array[wp.int32],
):
    vertex = wp.tid()
    component = parents[vertex]
    position = vertices[vertex]
    wp.atomic_add(counts, component, 1)
    for axis in range(3):
        wp.atomic_min(lower, component, axis, position[axis])
        wp.atomic_max(upper, component, axis, position[axis])


@wp.kernel
def _label_faces(
    indices: wp.array[wp.int32],
    parents: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    counts: wp.array[wp.int32],
):
    face = wp.tid()
    component = parents[indices[3 * face]]
    labels[face] = component
    wp.atomic_add(counts, component, 1)


@wp.kernel
def _select_components(
    lower: wp.array2d[wp.float32],
    upper: wp.array2d[wp.float32],
    face_counts: wp.array[wp.int32],
    has_covered_parent: wp.array[wp.int32],
    seed_center: wp.vec3,
    region_radius: float,
    restrict_region: bool,
    max_extent: float,
    preserve_dense_components: bool,
    keep: wp.array[wp.int32],
    statistics: wp.array[wp.int32],
):
    component = wp.tid()
    keep[component] = 1
    if face_counts[component] == 0:
        return
    wp.atomic_add(statistics, 0, 1)
    extent = float(0.0)
    for axis in range(3):
        extent = wp.max(extent, upper[component, axis] - lower[component, axis])
    in_region = True
    if restrict_region:
        center_x = 0.5 * (lower[component, 0] + upper[component, 0])
        center_y = 0.5 * (lower[component, 1] + upper[component, 1])
        delta = wp.vec2(center_x - seed_center[0], center_y - seed_center[1])
        in_region = wp.length_sq(delta) <= region_radius * region_radius
    if in_region and extent < max_extent:
        if preserve_dense_components and has_covered_parent[component] != 0:
            wp.atomic_add(statistics, 6, 1)
            return
        keep[component] = 0
        wp.atomic_add(statistics, 1, 1)
        wp.atomic_add(statistics, 2, face_counts[component])


@wp.kernel
def _face_flags(
    labels: wp.array[wp.int32],
    component_keep: wp.array[wp.int32],
    flags: wp.array[wp.int32],
):
    face = wp.tid()
    flags[face] = 0
    if face < labels.shape[0]:
        flags[face] = component_keep[labels[face]]


@wp.kernel
def _compact_faces(
    indices: wp.array[wp.int32],
    flags: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    filtered_indices: wp.array[wp.int32],
):
    face = wp.tid()
    if flags[face] != 0:
        destination = 3 * offsets[face]
        for corner in range(3):
            filtered_indices[destination + corner] = indices[3 * face + corner]


@wp.kernel
def _map_covered_parents(
    mesh: wp.uint64,
    positions: wp.array[wp.vec3],
    face_components: wp.array[wp.int32],
    parent_components: wp.array[wp.int32],
    has_covered_parent: wp.array[wp.int32],
    coverage: wp.array[wp.int32],
    statistics: wp.array[wp.int32],
):
    particle = wp.tid()
    parent_components[particle] = -1
    if coverage[particle] == 0:
        return
    wp.atomic_add(statistics, 3, 1)
    query = wp.mesh_query_point_no_sign(mesh, positions[particle], 1.0e10)
    if query.result:
        component = face_components[query.face]
        parent_components[particle] = component
        wp.atomic_max(has_covered_parent, component, 1)
    else:
        wp.atomic_add(statistics, 5, 1)


@wp.kernel
def _restore_grain_coverage(
    has_faces: bool,
    parent_components: wp.array[wp.int32],
    component_keep: wp.array[wp.int32],
    coverage: wp.array[wp.int32],
    statistics: wp.array[wp.int32],
):
    particle = wp.tid()
    if coverage[particle] == 0:
        return
    restore = not has_faces
    if has_faces:
        component = parent_components[particle]
        # A failed nearest-face query must not hide real physical snow.
        restore = component < 0
        if component >= 0:
            restore = component_keep[component] == 0
    if restore:
        coverage[particle] = 0
        wp.atomic_add(statistics, 4, 1)


class SnowSurfaceComponents:
    """Filter whole detached components at render cadence without particle writes.

    Connectivity uses shared vertex indices over the entire original mesh. A
    component is removed only when its AABB center lies within ``region_radius``
    in XY of the seed and its largest AABB extent is below ``max_extent``.
    ``region_radius=None`` applies the size rule globally, ignoring the seed center.
    By default a component with any currently covered parent is retained. This
    covered-parent proxy is not an exact maximum of the continuous density field
    or temporal hysteresis. Vertices, normals, and retained triangles are unchanged.

    ``coverage`` must be a render-owned integer selection, freshly populated by
    the caller's density rule. Its entries are cleared when the nearest original
    face was removed, restoring those parents' fine-grain representation.
    Component bounds, labels, and counts remain on the device; only the retained
    triangle count is synchronized during preparation.
    """

    def __init__(self, device=None):
        self._device = None if device is None else wp.get_device(device)
        self._statistics = None
        self._vertex_capacity = self._face_capacity = 0
        self._parent_capacity = 0
        self._mesh = None
        self._preparations = 0
        self._face_count = self._kept_count = self._vertex_count = 0
        self._region_radius = self._max_extent = None
        self._global_mode = False
        self._preserve_dense = True

    @property
    def mesh_id(self) -> int:
        """Return the current original-face BVH for other render-only queries."""
        return self._mesh.id if self._mesh is not None else 0

    def prepare(
        self,
        vertices: wp.array,
        indices: wp.array,
        normals: wp.array,
        parent_positions: wp.array,
        coverage: wp.array,
        seed_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        region_radius: float | None = 0.6,
        max_extent: float = 0.15,
        preserve_dense_components: bool = True,
    ) -> wp.array:
        """Return compact triangle indices and update only render-owned coverage."""
        if not math.isfinite(max_extent) or max_extent <= 0:
            raise ValueError("Component filter distances must be positive and finite.")
        if region_radius is not None and (not math.isfinite(region_radius) or region_radius <= 0):
            raise ValueError("Component filter distances must be positive and finite.")
        if len(seed_center) != 3 or not all(math.isfinite(value) for value in seed_center):
            raise ValueError("The seed center must contain three finite coordinates.")
        if indices.ndim != 1 or indices.size % 3 or normals.shape != vertices.shape:
            raise ValueError("Expected flattened triangle indices and one normal per vertex.")
        if coverage.ndim != 1 or coverage.size != parent_positions.size:
            raise ValueError("Render coverage must have one entry per physical parent.")
        device = vertices.device
        if any(array.device != device for array in (indices, normals, parent_positions, coverage)):
            raise ValueError("All component-filter arrays must use the same device.")
        if self._device is not None and device != self._device:
            raise ValueError("A component-filter instance cannot move between devices.")
        if self._statistics is None:
            self._device = device
            self._statistics = wp.zeros(7, dtype=wp.int32, device=device)
        vertex_count, face_count = vertices.size, indices.size // 3
        if vertex_count > self._vertex_capacity:
            self._vertex_capacity = max(vertex_count, 2 * self._vertex_capacity)
            self._parents = wp.empty(self._vertex_capacity, dtype=wp.int32, device=device)
            self._lower = wp.empty((self._vertex_capacity, 3), dtype=wp.float32, device=device)
            self._upper = wp.empty_like(self._lower)
            self._vertex_counts = wp.empty(self._vertex_capacity, dtype=wp.int32, device=device)
            self._face_counts = wp.empty_like(self._vertex_counts)
            self._keep = wp.empty_like(self._vertex_counts)
            self._has_covered_parent = wp.empty_like(self._vertex_counts)
        if face_count > self._face_capacity:
            self._face_capacity = max(face_count, 2 * self._face_capacity)
            self._labels = wp.empty(self._face_capacity, dtype=wp.int32, device=device)
            self._flags = wp.empty(self._face_capacity + 1, dtype=wp.int32, device=device)
            self._offsets = wp.empty_like(self._flags)
            self._filtered = wp.empty(3 * self._face_capacity, dtype=wp.int32, device=device)
        if coverage.size > self._parent_capacity:
            self._parent_capacity = max(coverage.size, 2 * self._parent_capacity)
            self._parent_components = wp.empty(self._parent_capacity, dtype=wp.int32, device=device)
        self.parent_components = self._parent_components[: coverage.size] if coverage.size else coverage
        self.vertices, self.normals = vertices, normals
        self._vertex_count, self._face_count = vertex_count, face_count
        self._region_radius, self._max_extent = region_radius, max_extent
        self._global_mode = region_radius is None
        self._preserve_dense = preserve_dense_components
        self._statistics.zero_()
        self._preparations += 1
        self._mesh = None
        self.filtered_indices = indices
        self._kept_count = 0
        if not face_count:
            # Empty geometry has no covered parents, irrespective of density.
            wp.launch(
                _restore_grain_coverage,
                dim=coverage.size,
                inputs=[False, self.parent_components, indices, coverage, self._statistics],
                device=device,
            )
            return self.filtered_indices
        self.component_labels = self._parents[:vertex_count]
        self.component_bounds_lower = self._lower[:vertex_count]
        self.component_bounds_upper = self._upper[:vertex_count]
        self.component_vertex_counts = self._vertex_counts[:vertex_count]
        self.component_triangle_counts = self._face_counts[:vertex_count]
        self.component_keep = self._keep[:vertex_count]
        self.component_has_covered_parent = self._has_covered_parent[:vertex_count]
        self.face_components = self._labels[:face_count]
        flags, offsets = self._flags[: face_count + 1], self._offsets[: face_count + 1]
        self.component_bounds_lower.fill_(1.0e30)
        self.component_bounds_upper.fill_(-1.0e30)
        self.component_vertex_counts.zero_()
        self.component_triangle_counts.zero_()
        self.component_has_covered_parent.zero_()
        wp.launch(_initialize, dim=vertex_count, inputs=[self.component_labels], device=device)
        wp.launch(_join_faces, dim=face_count, inputs=[indices, self.component_labels], device=device)
        wp.launch(_compress, dim=vertex_count, inputs=[self.component_labels], device=device)
        wp.launch(
            _component_bounds,
            dim=vertex_count,
            inputs=[
                vertices,
                self.component_labels,
                self.component_bounds_lower,
                self.component_bounds_upper,
                self.component_vertex_counts,
            ],
            device=device,
        )
        wp.launch(
            _label_faces,
            dim=face_count,
            inputs=[indices, self.component_labels, self.face_components, self.component_triangle_counts],
            device=device,
        )
        # Cache associations before removing any faces; never query the filtered mesh.
        self._mesh = wp.Mesh(points=vertices, indices=indices, support_winding_number=False)
        wp.launch(
            _map_covered_parents,
            dim=coverage.size,
            inputs=[
                self._mesh.id,
                parent_positions,
                self.face_components,
                self.parent_components,
                self.component_has_covered_parent,
                coverage,
                self._statistics,
            ],
            device=device,
        )
        wp.launch(
            _select_components,
            dim=vertex_count,
            inputs=[
                self.component_bounds_lower,
                self.component_bounds_upper,
                self.component_triangle_counts,
                self.component_has_covered_parent,
                wp.vec3(*seed_center),
                0.0 if region_radius is None else region_radius,
                region_radius is not None,
                max_extent,
                preserve_dense_components,
                self.component_keep,
                self._statistics,
            ],
            device=device,
        )
        wp.launch(
            _face_flags, dim=face_count + 1, inputs=[self.face_components, self.component_keep, flags], device=device
        )
        wp.utils.array_scan(flags, offsets, inclusive=False)
        self._kept_count = int(offsets[-1:].numpy()[0])
        if self._kept_count != face_count:
            self.filtered_indices = self._filtered[: 3 * self._kept_count]
            wp.launch(
                _compact_faces,
                dim=face_count,
                inputs=[indices, flags, offsets, self.filtered_indices],
                device=device,
            )
        wp.launch(
            _restore_grain_coverage,
            dim=coverage.size,
            inputs=[True, self.parent_components, self.component_keep, coverage, self._statistics],
            device=device,
        )
        return self.filtered_indices

    def diagnostics(self) -> dict:
        """Read seven aggregate counters; no mesh or physical-state readback."""
        counters = [0] * 7 if self._statistics is None else [int(value) for value in self._statistics.numpy()]
        return {
            "representation": "Whole detached render components replaced by parent-local fine grains",
            "vertices_unchanged": self._vertex_count,
            "original_triangles": self._face_count,
            "retained_triangles": self._kept_count,
            "components": counters[0],
            "removed_components": counters[1],
            "removed_triangles": counters[2],
            "covered_parents_queried": counters[3],
            "parents_restored_to_grains": counters[4],
            "nearest_face_query_failures": counters[5],
            "preserve_dense_components": self._preserve_dense,
            "small_components_preserved_by_covered_parent_proxy": counters[6],
            "region_radius_m": self._region_radius,
            "global_mode": self._global_mode,
            "maximum_removed_extent_m": self._max_extent,
            "preparations": self._preparations,
            "physical_state_writes": 0,
        }
