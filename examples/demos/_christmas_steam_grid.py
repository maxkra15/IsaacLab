# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run Newton's experimental sparse smoke solver for the visible exhaust."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

_CELL_M = 0.05
_CAPACITY_CELLS = 1 << 18
_MAX_STEP_SECONDS = 0.04
_EMITTER_RADIUS_M = 0.042


def _add_tunnel_colliders(builder, stage) -> int:
    """Bake the authored tunnel wall and crown boxes into the smoke model."""
    from pxr import Gf, UsdGeom

    cache = UsdGeom.XformCache()
    count = 0
    for prim in stage.Traverse():
        if "/MountainTunnel/" not in str(prim.GetPath()) or not prim.GetName().startswith(
            ("InnerWall_", "OuterWall_", "Crown_")
        ):
            continue
        cube = UsdGeom.Cube(prim)
        transform = Gf.Transform(cache.GetLocalToWorldTransform(prim))
        position = transform.GetTranslation()
        quat = transform.GetRotation().GetQuat()
        extents = 0.5 * cube.GetSizeAttr().Get() * np.abs(transform.GetScale())
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(tuple(position), (*quat.GetImaginary(), quat.GetReal())),
            hx=float(extents[0]),
            hy=float(extents[1]),
            hz=float(extents[2]),
        )
        count += 1
    return count


class SteamGrid:
    """Track a chimney plume on a world-space sparse MAC grid at render cadence."""

    def __init__(self, stage, device: str, num_tracers: int, lifetime: float):
        import newton
        from newton.solvers import SolverSmoke

        builder = newton.ModelBuilder()
        SolverSmoke.register_custom_attributes(builder)
        builder.add_custom_values(**{"smoke:emitter_radius": _EMITTER_RADIUS_M})
        builder.add_particles(
            pos=[(0.0, 0.0, 0.0)] * num_tracers,
            vel=[(0.0, 0.0, 0.0)] * num_tracers,
            mass=[0.0] * num_tracers,
            radius=[0.02] * num_tracers,
        )
        self._tunnel_colliders = _add_tunnel_colliders(builder, stage)
        model = builder.finalize(device=device)
        self._state = model.state()
        self._control = model.control()
        self._solver = SolverSmoke(
            model,
            SolverSmoke.Config(
                voxel_size=_CELL_M,
                max_active_cell_count=_CAPACITY_CELLS,
                activation_threshold=0.025,
                activation_speed=0.16,
                density_decay_rate=1.65,
                temperature_decay_rate=2.4,
                velocity_damping=1.5,
                temperature_lift=3.6,
                vorticity_confinement=1.8,
                pressure_iterations=14,
                emitter_velocity_coupling=0.69,
                tracer_lifetime=lifetime,
                tracer_rate_scale=4.0,
                max_tracers_per_emitter_step=4,
            ),
        )
        self._lifetime = lifetime
        self._last_emission = -math.inf
        self._advances = 0
        self._peak_tracers = 0
        self._peak_cells = 0
        self._empty_points = np.empty((0, 3), dtype=np.float32)
        self._empty_scalars = np.empty(0, dtype=np.float32)
        self._empty_indices = np.empty(0, dtype=np.int32)

    def reset(self) -> None:
        """Discard pre-reset steam and its grid state."""
        self._solver.reset(self._state)
        self._last_emission = -math.inf

    def advance(
        self,
        time: float,
        previous_time: float,
        tip: np.ndarray,
        previous_tip: np.ndarray,
        output: float,
        *,
        axis: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
    ):
        """Emit hot steam at the valve-driven rate and read back the visible tracers."""
        elapsed = time - previous_time
        if elapsed <= 0.0:
            return self._empty_points, self._empty_scalars, self._empty_indices
        if elapsed > 0.25:
            # Keep sparse occupancy bounded across seeks or skipped visual updates.
            self.reset()
            elapsed = _MAX_STEP_SECONDS
            previous_tip = tip
        if output > 0.015:
            self._last_emission = time
        if time - self._last_emission > self._lifetime:
            if math.isfinite(self._last_emission):
                self.reset()
            return self._empty_points, self._empty_scalars, self._empty_indices

        # Inside the free jet the vapor retains most of the engine's linear
        # momentum. The surrounding grid advects and slows the visible wake.
        stack_axis = np.asarray(axis)
        velocity = (
            0.70 * (tip - previous_tip) / elapsed + (0.56 + 0.29 * output) * stack_axis + np.array((0.04, -0.055, 0.0))
        )
        # Newton samples births within half the inlet width on each axis.
        # Raise the grid source so those first tracers start above the lip.
        inlet_offset = 0.5 * _EMITTER_RADIUS_M * stack_axis
        emitters = self._control.smoke
        emitters.emitter_velocity.assign(velocity[None].astype(np.float32))
        emitters.emitter_rate.fill_(29.0 * output if output > 0.015 else 0.0)
        emitters.emitter_heat_rate.fill_(15.0 * output if output > 0.015 else 0.0)
        steps = math.ceil(elapsed / (_MAX_STEP_SECONDS + 1.0e-7))
        for step in range(1, steps + 1):
            center = previous_tip + (step / steps) * (tip - previous_tip) + inlet_offset
            emitters.emitter_position.assign(center[None].astype(np.float32))
            self._solver.step(self._state, self._state, self._control, None, elapsed / steps)
        self._solver.check_sparse_grid_rebuild_status()

        ages = self._state.smoke.particle_age.numpy()
        live = np.flatnonzero(ages < self._lifetime)
        points = self._state.particle_q.numpy()[live]
        if not np.isfinite(points).all():
            raise FloatingPointError("The locomotive smoke solver produced nonfinite tracer positions.")
        if self._advances % 10 == 0:
            self._peak_cells = max(self._peak_cells, self._solver.active_cell_count())
        self._advances += steps
        self._peak_tracers = max(self._peak_tracers, len(live))
        return points, ages[live], live

    def diagnostics(self) -> dict:
        """Report the rendering-only smoke solver, bounds, and pulse coverage."""
        return {
            "solver": "Newton SolverSmoke",
            "device": str(self._solver.device),
            "voxel_size_m": _CELL_M,
            "capacity_cells": _CAPACITY_CELLS,
            "tunnel_colliders": self._tunnel_colliders,
            "stepped_subframes": self._advances,
            "peak_live_tracers": self._peak_tracers,
            "peak_sampled_active_cells": self._peak_cells,
        }
