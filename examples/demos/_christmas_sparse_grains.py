# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Passive particle-only snow with bounded fine grains and local interior culling."""

from __future__ import annotations

import math

import numpy as np
import warp as wp
from newton import ParticleFlags

_CLUMP_DIAMETER_SCALE = 1.25


@wp.kernel
def _regular_parents(
    flags: wp.array[wp.int32],
    frames: wp.array[wp.mat33],
    regular: wp.array[wp.int32],
):
    parent = wp.tid()
    regular[parent] = 0
    if (flags[parent] & int(ParticleFlags.ACTIVE)) != 0:
        rotation, stretches, orientation = wp.svd3(frames[parent])
        minimum = wp.min(wp.abs(stretches[0]), wp.min(wp.abs(stretches[1]), wp.abs(stretches[2])))
        maximum = wp.max(wp.abs(stretches[0]), wp.max(wp.abs(stretches[1]), wp.abs(stretches[2])))
        regular[parent] = int(minimum >= 2.0 / 3.0 and maximum <= 1.5)


@wp.kernel
def _exposed_counts(
    grid: wp.uint64,
    positions: wp.array[wp.vec3],
    radii: wp.array[wp.float32],
    maximum_radius: float,
    base_counts: wp.array[wp.int32],
    flags: wp.array[wp.int32],
    regular: wp.array[wp.int32],
    surface_parents: wp.array[wp.int32],
    loose_grain_parents: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    statistics: wp.array[wp.int32],
):
    parent = wp.tid()
    counts[parent] = 0
    if parent == base_counts.shape[0]:
        return
    if base_counts[parent] == 0 or (flags[parent] & int(ParticleFlags.ACTIVE)) == 0:
        return
    if surface_parents[parent] != 0:
        if loose_grain_parents[parent] != 0:
            counts[parent] = 1
            wp.atomic_add(statistics, 0, 1)
            wp.atomic_add(statistics, 3, 1)
            wp.atomic_add(statistics, 4, 1)
        return
    wp.atomic_add(statistics, 0, 1)
    blocked = int(0)
    if regular[parent] != 0:
        reach = 1.75 * (radii[parent] + maximum_radius)
        query = wp.hash_grid_query(grid, positions[parent], reach)
        neighbor = int(0)
        while wp.hash_grid_query_next(query, neighbor):
            if neighbor != parent and regular[neighbor] != 0:
                delta = positions[neighbor] - positions[parent]
                distance_squared = wp.dot(delta, delta)
                limit = 1.75 * (radii[parent] + radii[neighbor])
                if distance_squared > 0.0 and distance_squared <= limit * limit:
                    # Narrow cones retain sloped boundary sheets: for any plane
                    # normal, at least one signed axis cone points wholly out.
                    for axis in range(3):
                        axial = delta[axis]
                        if axial * axial >= 0.75 * distance_squared:
                            side = 2 * axis + int(axial < 0.0)
                            blocked = blocked | (1 << side)
                if blocked == 63:
                    break
    else:
        # Deformed parcels may reach beyond the center-neighbor estimate.
        # Keep them visible and never use them as enclosure evidence.
        wp.atomic_add(statistics, 1, 1)
    if blocked == 63:
        wp.atomic_add(statistics, 2, 1)
    else:
        counts[parent] = base_counts[parent]
        wp.atomic_add(statistics, 3, 1)


@wp.kernel
def _compact_parent_frames(
    frames: wp.array[wp.mat33],
    selected_parents: wp.array[wp.int32],
    render_frames: wp.array[wp.mat33],
):
    parent = wp.tid()
    frame = frames[parent]
    if selected_parents[parent] != 0:
        rotation, stretches, orientation = wp.svd3(frame)
        minimum = wp.min(wp.abs(stretches[0]), wp.min(wp.abs(stretches[1]), wp.abs(stretches[2])))
        maximum = wp.max(wp.abs(stretches[0]), wp.max(wp.abs(stretches[1]), wp.abs(stretches[2])))
        if minimum > 0.0 and maximum > 2.0 * minimum:
            scale = wp.pow(wp.abs(wp.determinant(frame)), 1.0 / 3.0)
            frame = scale * (rotation @ wp.transpose(orientation))
    render_frames[parent] = frame


@wp.kernel
def _generate_grains(
    positions: wp.array[wp.vec3],
    frames: wp.array[wp.mat33],
    radii: wp.array[wp.float32],
    offsets: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    widths: wp.array[wp.float32],
    walking_parents: wp.array[wp.int32],
    walking_blend_width: float,
    hill_parents: wp.array[wp.int32],
    hill_blend_width: float,
    snowfall_parents: wp.array[wp.int32],
    surface_parents: wp.array[wp.int32],
):
    grain = wp.tid()
    # Upper-bound search skips zero-count parents, retaining physical-ID order.
    lower = int(0)
    upper = positions.shape[0]
    while lower < upper:
        middle = (lower + upper) // 2
        if offsets[middle + 1] <= grain:
            lower = middle + 1
        else:
            upper = middle
    parent = lower
    local_index = grain - offsets[parent]
    count = offsets[parent + 1] - offsets[parent]
    rng = wp.rand_init(parent + 37, local_index)
    if snowfall_parents[parent] != 0:
        # One compact flake per physical parcel keeps the deposit attached to
        # the same position even when its material frame becomes highly strained.
        points[grain] = positions[parent]
        widths[grain] = 2.0 * radii[parent] * (0.66 + 0.32 * wp.randf(rng))
        return
    if surface_parents[parent] != 0:
        points[grain] = positions[parent]
        widths[grain] = wp.min(0.008, 2.0 * radii[parent] * (0.53 + 0.17 * wp.randf(rng)))
        return
    # Match native sample_render_grains: uniform samples in the represented
    # cube of side 2*r, carried by the physical parent's current affine frame.
    local = 2.0 * wp.vec3(wp.randf(rng) - 0.5, wp.randf(rng) - 0.5, wp.randf(rng) - 0.5)
    point = positions[parent] + frames[parent] @ (radii[parent] * local)
    if walking_blend_width > 0.0 and walking_parents[parent] != 0:
        # Convolve world-XY cube edges without changing any grain's world Z.
        # Opposite pairs preserve the original finite cloud centroid; an odd
        # final sample stays unchanged. Baseline samples keep their own RNG.
        if local_index < 2 * (count // 2):
            blend_rng = wp.rand_init(parent + 104729, local_index // 2)
            limit = walking_blend_width * radii[parent]
            dx = limit * (2.0 * wp.randf(blend_rng) - 1.0)
            dy = limit * (2.0 * wp.randf(blend_rng) - 1.0)
            if local_index % 2 != 0:
                dx = -dx
                dy = -dy
            point = wp.vec3(point[0] + dx, point[1] + dy, point[2])
    elif hill_blend_width > 0.0 and hill_parents[parent] != 0:
        # Hill-only XYZ convolution softens parcel boundaries. Unlike walking
        # blending this changes visual height, bounded by width*r per axis.
        if local_index < 2 * (count // 2):
            blend_rng = wp.rand_init(parent + 104729, local_index // 2)
            limit = hill_blend_width * radii[parent]
            delta = limit * wp.vec3(
                2.0 * wp.randf(blend_rng) - 1.0,
                2.0 * wp.randf(blend_rng) - 1.0,
                2.0 * wp.randf(blend_rng) - 1.0,
            )
            if local_index % 2 != 0:
                delta = -delta
            point = point + delta
    points[grain] = point
    widths[grain] = 2.0 * radii[parent] / wp.pow(float(count), 1.0 / 3.0)


@wp.kernel(enable_backward=False)
def _gather_clump_points(
    parents: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    flags: wp.array[wp.int32],
    points: wp.array[wp.vec3],
):
    slot = wp.tid()
    parent = parents[slot]
    if (flags[parent] & int(ParticleFlags.ACTIVE)) != 0:
        points[slot] = positions[parent]
    else:
        points[slot] = wp.vec3(0.0, 0.0, -1000.0)


@wp.kernel(enable_backward=False)
def _railway_clump_spread(
    parents: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    radii: wp.array[wp.float32],
    flags: wp.array[wp.int32],
    train_parents: wp.array[wp.int32],
    grid: wp.uint64,
    spreads: wp.array[wp.float32],
):
    slot = wp.tid()
    parent = parents[slot]
    speed = wp.length(velocities[parent])
    spread = float(1.0)
    if (flags[parent] & int(ParticleFlags.ACTIVE)) != 0 and speed < 0.25:
        point = positions[parent]
        reach = 4.4 * radii[parent]
        query = wp.hash_grid_query(grid, point, reach)
        neighbor = int(0)
        density = float(0.0)
        while wp.hash_grid_query_next(query, neighbor):
            if neighbor != parent and train_parents[neighbor] != 0:
                if (flags[neighbor] & int(ParticleFlags.ACTIVE)) != 0:
                    distance = wp.length_sq(point - positions[neighbor])
                    density += wp.max(0.0, 1.0 - distance / (reach * reach))
        # Widen near packed stationary neighbors. Fast plough spray relaxes to
        # the original clump shape without a representation or identity change.
        spread += 0.25 * wp.smoothstep(7.0, 18.0, density) * (1.0 - wp.smoothstep(0.06, 0.25, speed))
    spreads[slot] = spread


class FineSnowGrains:
    """Publish fine grains and selected clump centers without MPM writes.

    Standard exposed parents receive ``ceil((radius / target_radius)**3)`` stable
    cube samples. Their summed sphere volume equals its original aggregate
    grain volume; physical parcel volume and mass remain unchanged. Sleeping
    ACTIVE snow remains visible. Only locally enclosed, mildly deformed parents
    are omitted, using six narrow axis cones as a camera-independent rendering
    approximation. Strongly deformed and isolated parcels are retained.

    Optional original-ID detail and seed selections use their own target
    grain radii. Railway parcels and a selected region of the walking veneer
    use one centered clump at a fixed slot, with slight overlap for coverage.
    Inactive slots are parked out of view. Seed sizing takes precedence where
    the selections overlap. These selections affect only rendering.
    Reconstructed terrain can publish one centered grain per uncovered,
    dislodged parcel, using the terrain mesh's coverage mask.

    Buffers have a fixed capacity. Overflow raises before generation; no parent
    is silently dropped and grains are never enlarged to fit the budget.
    """

    def __init__(
        self,
        solver,
        max_grains: int = 134_217_728,
        target_radius: float = 0.00075,
        *,
        hill_mask: np.ndarray | None = None,
        detail_mask: np.ndarray | None = None,
        detail_target_radius: float = 0.0005,
        seed_mask: np.ndarray | None = None,
        seed_target_radius: float | None = None,
        shape_mode: str = "cube",
        walking_mask: np.ndarray | None = None,
        walking_blend_width: float = 0.0,
        hill_blend_width: float = 0.0,
        train_mask: np.ndarray | None = None,
        walking_clump_mask: np.ndarray | None = None,
        surface_mask: np.ndarray | None = None,
        snowfall_mask: np.ndarray | None = None,
        spread_railway_clumps: bool = False,
    ):
        if type(max_grains) is not int or not 0 < max_grains <= np.iinfo(np.int32).max:
            raise ValueError("Fine snow grain capacity must be a positive signed 32-bit integer.")
        if not math.isfinite(target_radius) or target_radius <= 0.0:
            raise ValueError("Fine snow grain radius must be positive and finite.")
        if not math.isfinite(detail_target_radius) or detail_target_radius <= 0.0:
            raise ValueError("Detailed grain radius must be positive and finite.")
        if seed_target_radius is not None and (not math.isfinite(seed_target_radius) or seed_target_radius <= 0.0):
            raise ValueError("Seed grain radius must be positive and finite.")
        self._model = solver.model
        radii = self._model.particle_radius.numpy().astype(np.float64)
        if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii <= 0.0):
            raise ValueError("Fine snow grains require positive finite physical particle radii.")
        counts = np.ceil((radii / target_radius) ** 3)
        self.max_grains = max_grains
        self.target_radius = target_radius
        self.detail_target_radius = detail_target_radius
        self.seed_target_radius = seed_target_radius
        if detail_mask is None:
            detail_mask = np.zeros(len(radii), dtype=bool)
        elif np.asarray(detail_mask).shape != radii.shape:
            raise ValueError("Detailed grain selection must match the original physical particle layout.")
        detail_mask = np.asarray(detail_mask, dtype=bool)
        counts[detail_mask] = np.ceil((radii[detail_mask] / detail_target_radius) ** 3)
        self._detail_count = int(detail_mask.sum())
        train_mask = np.zeros_like(detail_mask) if train_mask is None else np.asarray(train_mask, dtype=bool)
        if train_mask.shape != radii.shape:
            raise ValueError("Train grain selection must match the original physical particle layout.")
        if walking_mask is None:
            walking_mask = detail_mask.copy()
        elif np.asarray(walking_mask).shape != radii.shape:
            raise ValueError("Walking grain selection must match the original physical particle layout.")
        walking_mask = np.asarray(walking_mask, dtype=bool)
        if walking_clump_mask is None:
            walking_clump_mask = np.zeros_like(walking_mask)
        else:
            walking_clump_mask = np.asarray(walking_clump_mask, dtype=bool)
            if walking_clump_mask.shape != radii.shape or np.any(walking_clump_mask & ~walking_mask):
                raise ValueError("Walking clumps require a subset of the original walking particles.")
            walking_clump_mask = walking_clump_mask & ~train_mask
        self._walking_count = int(walking_mask.sum())
        self._walking_parents = wp.array(walking_mask.astype(np.int32), dtype=wp.int32, device=self._model.device)
        if hill_mask is None:
            hill_mask = np.zeros(len(radii), dtype=np.int32)
        elif np.asarray(hill_mask).shape != radii.shape:
            raise ValueError("Hill grain selection must match the original physical particle layout.")
        hill_mask = np.asarray(hill_mask, dtype=bool).astype(np.int32)
        if np.any(walking_mask & (hill_mask != 0)):
            raise ValueError("Walking and hill grain blend selections must be disjoint.")
        if seed_mask is None:
            seed_mask = np.zeros(len(radii), dtype=np.int32)
        elif np.asarray(seed_mask).shape != radii.shape:
            raise ValueError("Seed grain selection must match the original physical particle layout.")
        seed_mask = np.asarray(seed_mask, dtype=bool).astype(np.int32)
        if seed_target_radius is not None:
            if not np.any(seed_mask):
                raise ValueError("Seed grain sizing requires original seed particle identities.")
            counts[seed_mask != 0] = np.ceil((radii[seed_mask != 0] / seed_target_radius) ** 3)
            train_mask = train_mask & (seed_mask == 0)
            walking_clump_mask &= seed_mask == 0
        counts[train_mask | walking_clump_mask] = 0
        if surface_mask is None:
            surface_mask = np.zeros_like(detail_mask)
        else:
            if surface_mask.shape != radii.shape or surface_mask.dtype != np.bool_:
                raise ValueError("Surface selection must be a boolean mask matching the physical particle layout.")
            counts[surface_mask] = 1
            train_mask = train_mask & ~surface_mask
            walking_clump_mask = walking_clump_mask & ~surface_mask
        snowfall_mask = np.zeros_like(detail_mask) if snowfall_mask is None else np.asarray(snowfall_mask, dtype=bool)
        if snowfall_mask.shape != radii.shape or np.any(snowfall_mask & ((counts == 0) | surface_mask)):
            raise ValueError("Snowfall render roles must match particles with visible grain samples.")
        counts[snowfall_mask] = 1
        self._snowfall_count = int(snowfall_mask.sum())
        self._snowfall_parents = wp.array(snowfall_mask.astype(np.int32), dtype=wp.int32, device=self._model.device)
        self._surface_parents = wp.array(surface_mask.astype(np.int32), dtype=wp.int32, device=self._model.device)
        self._surface_grain_capacity = int(surface_mask.sum())
        if not np.isfinite(counts).all() or counts.sum() > np.iinfo(np.int32).max:
            raise ValueError("The requested per-parent grain counts exceed the signed 32-bit scan range.")
        self._hill_count = int(hill_mask.sum())
        self._seed_count = int(seed_mask.sum())
        self._train_count = int(train_mask.sum())
        self._hill_parents = wp.array(hill_mask, dtype=wp.int32, device=self._model.device)

        def clump_buffers(mask):
            ids = np.flatnonzero(mask).astype(np.int32)
            device = self._model.device
            parents = wp.array(ids, dtype=wp.int32, device=device)
            centers = wp.full(len(ids), wp.vec3(0.0, 0.0, -1000.0), dtype=wp.vec3, device=device)
            diameters = wp.array(2.0 * _CLUMP_DIAMETER_SCALE * radii[ids], dtype=wp.float32, device=device)
            return parents, centers, diameters

        self._train_parents, self.railway_points, self.railway_widths = clump_buffers(train_mask)
        self._train_parent_mask = wp.array(train_mask.astype(np.int32), dtype=wp.int32, device=self._model.device)
        self.railway_spreads = wp.empty(
            self._train_count if spread_railway_clumps else 0, dtype=wp.float32, device=self._model.device
        )
        self._walking_clump_parents, self.walking_clump_points, self.walking_clump_widths = clump_buffers(
            walking_clump_mask
        )
        self._render_frames = wp.empty(len(radii), dtype=wp.mat33, device=self._model.device)
        self._published_count = min(max_grains, int(counts.sum()))
        self._base_counts = wp.array(counts.astype(np.int32), dtype=wp.int32, device=self._model.device)
        self._maximum_radius = float(radii.max())
        self._regular = wp.zeros(len(radii), dtype=wp.int32, device=self._model.device)
        self._statistics = wp.zeros(5, dtype=wp.int32, device=self._model.device)
        self._parent_counts = [0] * 5
        self._grid = wp.HashGrid(128, 128, 128, device=self._model.device)
        self._grid.reserve(len(radii))
        self._counts = wp.zeros(len(radii) + 1, dtype=wp.int32, device=self._model.device)
        self._offsets = wp.zeros_like(self._counts)
        self._points = wp.full(
            self._published_count, wp.vec3(0.0, 0.0, -1000.0), dtype=wp.vec3, device=self._model.device
        )
        self._widths = wp.zeros(self._published_count, dtype=wp.float32, device=self._model.device)
        self.points = self._points[:0] if self._published_count else self._points
        self.widths = self._widths[:0] if self._published_count else self._widths
        self._step = None
        self._requested = self._peak_requested = self._overflow_count = 0
        self._shape_mode = "cube"
        self._walking_blend_width = 0.0
        self._hill_blend_width = 0.0
        self.set_shape_mode(shape_mode)
        self.set_walking_blend(walking_blend_width)
        self.set_hill_blend(hill_blend_width)

    def set_walking_blend(self, width: float) -> None:
        """Set world-XY jitter half-width as a fraction of each parent's radius.

        Only original walking-selected parents receive paired additive offsets;
        this selection is independent of the grain-detail sizing selection.
        ``width`` must lie in [0, .35]. Zero reproduces baseline grains exactly;
        all values preserve grain Z, counts and widths. Scene callers should
        use ``SnowGrainRendering.set_walking_blend`` to invalidate its cache.
        """
        if not math.isfinite(width) or not 0.0 <= width <= 0.35:
            raise ValueError("Walking grain blend width must lie between zero and 0.35 parent radii.")
        if width != self._walking_blend_width:
            self._walking_blend_width = width
            self._step = None

    def set_hill_blend(self, width: float) -> None:
        """Set paired world-XYZ jitter for original hill parents, in radius units.

        ``width`` must lie in [0, .5]. Counts, widths and physical state remain
        unchanged. Visual hill height may extend by up to ``width*radius``;
        this is a passive sampling change, not additional physical support.
        Scene callers should use ``SnowGrainRendering.set_hill_blend``.
        """
        if not math.isfinite(width) or not 0.0 <= width <= 0.5:
            raise ValueError("Hill grain blend width must lie between zero and 0.5 parent radii.")
        if width != self._hill_blend_width:
            self._hill_blend_width = width
            self._step = None

    def set_shape_mode(self, mode: str) -> None:
        """Select a hill-only visual comparison without altering physical state.

        ``cube`` retains the original affine samples. ``compact_hill`` replaces
        hill frames with aspect ratio greater than two by their polar rotation
        and an isotropic scale with the same absolute determinant.
        Bead counts and widths never change when switching shape modes.
        Exposure always uses the original physical frames in every mode.

        The next ``prepare`` regenerates the same state. Scene callers should
        use ``SnowGrainRendering.set_shape_mode`` to invalidate its cache too.
        """
        if mode not in ("cube", "compact_hill"):
            raise ValueError(f"Unknown snow grain shape mode: {mode!r}.")
        if mode != "cube" and self._hill_count == 0:
            raise ValueError("Hill grain shape comparisons require original hill particle identities.")
        if mode != self._shape_mode:
            self._shape_mode = mode
            self._step = None

    @property
    def published_points(self) -> wp.array:
        """Return fixed-length initialized point slots for native RTX geometry.

        The length covers every possible parent sample, bounded by capacity.
        Unused slots have zero widths; logical ``points`` remains compact.
        """
        return self._points

    @property
    def published_widths(self) -> wp.array:
        """Return fixed-length widths matching ``published_points`` exactly."""
        return self._widths

    def prepare(self, state, physics_step: int, loose_grain_parents: wp.array | None = None) -> None:
        """Publish this state's exposed grains using only physical parent arrays.

        Classification and scans run at render cadence. Two small readbacks
        obtain the grain total and parent counts. The caller must finish pending
        renderer reads before advancing to a new state; the physical step is the
        cache key. The optional terrain selection comes from the matching
        mesh extraction and includes one entry per original physical parcel.

        Raises:
            OverflowError: All exposed parents require more grains than capacity.
        """
        if self._step == physics_step:
            return
        if self._surface_grain_capacity:
            if loose_grain_parents is None or loose_grain_parents.size != self._model.particle_count:
                raise ValueError("Reconstructed snow requires a current loose-grain selection.")
        else:
            loose_grain_parents = self._surface_parents
        for parents, centers in (
            (self._train_parents, self.railway_points),
            (self._walking_clump_parents, self.walking_clump_points),
        ):
            if parents.size:
                wp.launch(
                    _gather_clump_points,
                    dim=parents.size,
                    inputs=[parents, state.particle_q, self._model.particle_flags, centers],
                    device=self._model.device,
                )
        if self._published_count or self.railway_spreads.size:
            self._grid.build(state.particle_q, 3.5 * self._maximum_radius)
        if self.railway_spreads.size:
            wp.launch(
                _railway_clump_spread,
                dim=self.railway_spreads.size,
                inputs=[
                    self._train_parents,
                    state.particle_q,
                    state.particle_qd,
                    self._model.particle_radius,
                    self._model.particle_flags,
                    self._train_parent_mask,
                    self._grid.id,
                    self.railway_spreads,
                ],
                device=self._model.device,
            )
        if self._published_count == 0:
            self._step = physics_step
            return
        self._statistics.zero_()
        wp.launch(
            _regular_parents,
            dim=self._model.particle_count,
            inputs=[self._model.particle_flags, state.mpm.particle_transform, self._regular],
            device=self._model.device,
        )
        wp.launch(
            _exposed_counts,
            dim=self._counts.size,
            inputs=[
                self._grid.id,
                state.particle_q,
                self._model.particle_radius,
                self._maximum_radius,
                self._base_counts,
                self._model.particle_flags,
                self._regular,
                self._surface_parents,
                loose_grain_parents,
                self._counts,
                self._statistics,
            ],
            device=self._model.device,
        )
        wp.utils.array_scan(self._counts, self._offsets, inclusive=False)
        self._requested = int(self._offsets[-1:].numpy()[0])
        self._parent_counts = [int(value) for value in self._statistics.numpy()]
        self._peak_requested = max(self._peak_requested, self._requested)
        if self._requested > self.max_grains:
            self.points = self._points[:0]
            self.widths = self._widths[:0]
            self._overflow_count += 1
            raise OverflowError(
                f"Fine snow needs {self._requested} grains, exceeding capacity {self.max_grains};"
                " increase capacity to retain every exposed parent at the requested grain size."
            )
        if self._requested < self.points.size:
            self._widths[self._requested : self.points.size].zero_()
        if self._requested:
            render_frames = state.mpm.particle_transform
            if self._shape_mode == "compact_hill":
                wp.launch(
                    _compact_parent_frames,
                    dim=self._model.particle_count,
                    inputs=[render_frames, self._hill_parents, self._render_frames],
                    device=self._model.device,
                )
                render_frames = self._render_frames
            wp.launch(
                _generate_grains,
                dim=self._requested,
                inputs=[
                    state.particle_q,
                    render_frames,
                    self._model.particle_radius,
                    self._offsets,
                    self._points,
                    self._widths,
                    self._walking_parents,
                    self._walking_blend_width,
                    self._hill_parents,
                    self._hill_blend_width,
                    self._snowfall_parents,
                    self._surface_parents,
                ],
                device=self._model.device,
            )
        self.points = self._points[: self._requested]
        self.widths = self._widths[: self._requested]
        self._step = physics_step

    def diagnostics(self) -> dict:
        """Return cached counts without additional device readbacks."""
        return {
            "representation": "Particle-only fine grains with the selected hill shape mode; RTX only",
            "shape_mode": self._shape_mode,
            "hill_shape_parent_count": self._hill_count,
            "seed_shape_parent_count": self._seed_count,
            "compact_hill_aspect_threshold": 2.0,
            "exposure": "Six 30-degree axis cones; neighbor reach 1.75 times summed parent radii",
            "deformation_guard_singular_values": [2.0 / 3.0, 1.5],
            "active_physical_parents": self._parent_counts[0],
            "protected_deformed_parents": self._parent_counts[1],
            "enclosed_parents": self._parent_counts[2],
            "exposed_parents": self._parent_counts[3],
            "surface_meshes": 0,
            "target_radius_m": self.target_radius,
            "detail_target_radius_m": self.detail_target_radius if self._detail_count else None,
            "detail_parent_count": self._detail_count,
            "train_diameter_scale": _CLUMP_DIAMETER_SCALE if self._train_count else None,
            "railway_point_slots": self._train_count,
            "railway_maximum_compact_clump_spread": 1.25 if self.railway_spreads.size else None,
            "snowfall_slots_at_one_sample_per_parcel": self._snowfall_count,
            "loose_terrain_grains": self._parent_counts[4],
            "walking_clump_point_slots": self.walking_clump_points.size,
            "walking_blend_width_in_parent_radii": self._walking_blend_width,
            "walking_blend_parent_count": self._walking_count,
            "hill_blend_width_in_parent_radii": self._hill_blend_width,
            "seed_target_radius_m": self.seed_target_radius,
            "capacity": self.max_grains,
            "published_point_slots": self._published_count,
            "inactive_zero_width_slots": self._published_count - self.points.size,
            "requested_grains": self._requested,
            "visible_grains": self.points.size,
            "peak_requested_grains": self._peak_requested,
            "capacity_overflows": self._overflow_count,
            "last_physics_step": self._step,
            "physical_state_writes": 0,
            "volume_rule": "Fine grains preserve summed sphere volume except compact snowfall and loose terrain.",
        }
