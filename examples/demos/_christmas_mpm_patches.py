# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native GPU activity patches with preserved snow identity and material history."""

from __future__ import annotations

import math

import numpy as np
from isaaclab_newton.physics import (
    MPMSleepingCfg,
    MPMWorkingSetCfg,
    configure_mpm_sleeping,
    configure_mpm_working_set,
)
from newton import ParticleFlags


def configure_fixed_scenery_proxies(sim) -> dict:
    """Give world-fixed geometry zero proxy mobility before adhesion and capture.

    MuJoCo reports zero inverse weight for bodies welded to the world. The
    native coupling fallback can retain their authored mass, causing lagged
    feedback to produce fictitious collider velocities that wake quiet snow.
    Correct only the destination proxy inertia, using MuJoCo's weld, mocap and
    inverse-weight data. Movable bodies and all feedback mappings stay intact.
    Reapply after an explicit source inertial-property change; the coupler does
    not refresh effective inertia during ordinary stepping.
    """
    import warp as wp
    from _christmas_snowball import _collider_snapshot
    from newton import BodyFlags

    backend = sim.backend_manager.backend
    if backend.graph is not None:
        raise RuntimeError("Configure fixed scenery proxy mobility before graph capture.")
    # Actuator initialization queues joint-property updates. The ordinary first
    # step would consume them and recompute proxy inertia, undoing this setup.
    # Flush through the backend's canonical notification path without stepping.
    startup_changes = sorted(int(change) for change in backend.model_changes)
    backend._notify_model_changes()
    if backend.model_changes:
        raise RuntimeError("Startup model changes remain pending before fixed proxy setup.")
    coupled = backend.solver
    source = coupled.solver("robots")
    solver = coupled.solver("snow")
    view = coupled.view("snow")
    mpm = solver._mpm_model
    if getattr(solver, "_particle_activity", None) is not None:
        raise RuntimeError("Configure fixed scenery before particle activity and reservoir preparation.")
    adhesion = mpm.collider.material_adhesion.numpy().copy()
    if np.any(adhesion != 0.0):
        raise RuntimeError("Configure fixed scenery proxy mobility before custom collider adhesion.")

    mapping = source.mjc_body_to_newton.numpy()
    inverse_weights = source.mjw_model.body_invweight0.numpy()
    source_labels = list(source.model.body_label)
    destination_labels = list(view.body_label)
    if len(set(destination_labels)) != len(destination_labels):
        raise RuntimeError("Fixed scenery selection requires unique native body labels.")
    destination = {label: index for index, label in enumerate(destination_labels)}
    proxy_flags = view.body_flags.numpy()
    proofs = {}
    for world, bodies in enumerate(mapping):
        for mj_body, source_body in enumerate(bodies):
            if source_body < 0:
                continue
            weights = inverse_weights[world % len(inverse_weights), mj_body]
            welded = int(source.mj_model.body_weldid[mj_body])
            mocap = int(source.mj_model.body_mocapid[mj_body])
            if welded != 0 or mocap >= 0 or np.any(weights != 0.0):
                continue
            label = source_labels[int(source_body)]
            target = destination.get(label)
            if target is None or not (proxy_flags[target] & int(BodyFlags.PROXY)):
                continue
            proofs[target] = {
                "label": label,
                "source_body_index": int(source_body),
                "proxy_body_index": target,
                "mujoco_world_index": world,
                "mujoco_body_index": mj_body,
                "body_weldid": welded,
                "body_mocapid": mocap,
                "body_invweight0": weights.tolist(),
            }
    if not proofs:
        raise RuntimeError("No authoritatively world-fixed scenery proxies were found.")

    selected = np.asarray(sorted(proofs), dtype=np.int32)
    fields = ("body_mass", "body_inertia", "body_inv_mass", "body_inv_inertia")
    source_before = {name: getattr(source.model, name).numpy().copy() for name in fields}
    view_before = {name: getattr(view, name).numpy().copy() for name in fields}
    before = _collider_snapshot(mpm)
    previous_minimum = float(mpm.min_collider_mass)
    for index in selected:
        proofs[index]["source_authored_mass_kg"] = float(source_before["body_mass"][proofs[index]["source_body_index"]])
        proofs[index]["proxy_mass_before_kg"] = float(view_before["body_mass"][index])
    view.set_body_inertial_properties(
        wp.array(selected, dtype=int, device=view.device),
        wp.zeros(len(selected), dtype=float, device=view.device),
        wp.zeros(len(selected), dtype=wp.mat33, device=view.device),
    )
    # MPM's generic model notification does not refresh collider inertia/cache.
    # Its public setter accepts authoritative effective arrays, including zeros.
    mass = before["collider_body_mass"].copy()
    inverse_inertia = before["collider_body_inv_inertia"].copy()
    mass[selected] = 0.0
    inverse_inertia[selected] = 0.0
    solver.setup_collider(
        body_mass=wp.array(mass, dtype=float, device=view.device),
        body_inv_inertia=wp.array(inverse_inertia, dtype=wp.mat33, device=view.device),
        body_com=mpm.collider.body_com,
        body_q=mpm.collider_body_q,
    )
    after = _collider_snapshot(mpm)
    expected_collider = {**before, "collider_body_mass": mass, "collider_body_inv_inertia": inverse_inertia}
    if after.keys() != expected_collider.keys():
        raise RuntimeError("Fixed proxy setup changed collider inventory.")
    for name, expected in expected_collider.items():
        if not np.array_equal(expected, after[name]):
            raise RuntimeError(f"Fixed proxy setup unexpectedly changed {name}.")
    for name in fields:
        expected = view_before[name].copy()
        expected[selected] = 0.0
        if not np.array_equal(getattr(view, name).numpy(), expected):
            raise RuntimeError(f"Fixed proxy setup changed a movable body's {name}.")
        if not np.array_equal(getattr(solver.model, name).numpy(), expected):
            raise RuntimeError(f"The native MPM solver did not receive corrected {name}.")
        if not np.array_equal(getattr(source.model, name).numpy(), source_before[name]):
            raise RuntimeError(f"Fixed proxy setup changed source {name}.")
    if not np.array_equal(view.body_flags.numpy(), proxy_flags):
        raise RuntimeError("Fixed proxy setup changed native proxy flags.")
    if not np.array_equal(mpm.collider.material_adhesion.numpy(), adhesion):
        raise RuntimeError("Fixed proxy setup changed collider adhesion.")
    bodies = mpm.collider.collider_body_index.numpy()
    positive = mass[bodies[bodies >= 0]]
    minimum = float(np.min(positive[positive > 0.0], initial=np.inf))
    if float(mpm.min_collider_mass) != minimum or bool(mpm.has_compliant_colliders) != math.isfinite(minimum):
        raise RuntimeError("Fixed proxy setup left an inconsistent native compliance cache.")
    return {
        "flushed_startup_model_changes": startup_changes,
        "selected_bodies": [proofs[index] for index in selected],
        "selection": "world weld, no mocap, exactly zero translational and rotational inverse weight",
        "source_properties_unchanged": True,
        "movable_proxy_properties_unchanged": True,
        "collider_geometry_materials_and_particles_unchanged": True,
        "feedback_mapping_unchanged": True,
        "minimum_collider_mass_before_kg": previous_minimum if math.isfinite(previous_minimum) else None,
        "minimum_collider_mass_after_kg": minimum if math.isfinite(minimum) else None,
        "compliant_movable_colliders": bool(mpm.has_compliant_colliders),
    }


class SnowPatchRuntime:
    """Own activity setup, bounded evaluation buffers, and sparse diagnostics.

    No particles are moved, deleted, or replaced by a rigid surface. Sleeping is
    an approximation to quiet material: validate it against the full-MPM mode.
    The original particle state and visual grains remain on the GPU. Dynamic
    rigid-body feedback continues through the configured coupling substeps.
    """

    def __init__(self, sim, *, mode: str, particle_capacity: int = 0):
        if mode not in ("full", "sleeping", "patches"):
            raise ValueError(f"Unknown MPM activity mode: {mode!r}.")
        if particle_capacity < 0 or (particle_capacity and mode != "patches"):
            raise ValueError("A bounded particle capacity requires patches mode and must be nonnegative.")
        self.mode = mode
        self._manager = sim.backend_manager
        self._coupled = self._manager.backend.solver
        self._solver = self._coupled.solver("snow")
        self._requested_capacity = particle_capacity
        self._resized = False
        self._page_size = 32
        self.sleeping_cfg = None
        self.working_set_cfg = None
        if mode == "full":
            return
        voxel_size = self._solver.voxel_size
        self.sleeping_cfg = MPMSleepingCfg(
            patch_size=2.0 * voxel_size,
            velocity_threshold=0.005,
            stress_threshold=0.05,
            sleep_time=0.5,
            collider_margin=2.0 * voxel_size,
            collider_lookahead=0.025,
            planning_interval=4,
            min_moving_particles=1,
            spill_velocity_threshold=0.3,
        )
        configure_mpm_sleeping(self._manager, self.sleeping_cfg, solver=self._solver)
        if mode == "patches":
            # Every initially awake particle must fit. A smaller requested pool
            # is installed only after a second of ordinary coupled simulation.
            capacity = ((self._solver.model.particle_count + self._page_size - 1) // self._page_size) * self._page_size
            if particle_capacity and (particle_capacity > capacity or particle_capacity % self._page_size):
                raise ValueError(f"MPM capacity must be a multiple of {self._page_size}, at most {capacity}.")
            self._configure_pool(capacity)

    def _configure_pool(self, capacity: int) -> None:
        """Resize outside capture; native status checks reject faults and overflow."""
        self.working_set_cfg = MPMWorkingSetCfg(particle_capacity=capacity, page_size=self._page_size)
        configure_mpm_working_set(
            self._manager,
            self.working_set_cfg,
            solver=self._solver,
            state=self._coupled.entry_state("snow", phase="input"),
        )

    def update(self, time: float) -> None:
        """Install an explicitly bounded pool once, without extra settling steps."""
        if self._requested_capacity and not self._resized and time >= 1.0:
            self._configure_pool(self._requested_capacity)
            self._resized = True

    def diagnostics(self) -> dict:
        """Read activity only at the caller's diagnostic cadence, never each tick."""
        result = {
            "mode": self.mode,
            "enabled": self.mode != "full",
            "grid_topology": self._grid_diagnostics(),
            "rheology": {
                "solver": list(self._solver.solver),
                "max_iterations": self._solver.max_iterations,
                "tolerance": self._solver.tolerance,
                "colored_contacts": bool(getattr(self._solver, "gs_colored_contacts", False)),
            },
        }
        if self.mode == "full":
            return result
        # The current PIC27 runtime checks native capacity after each physics
        # tick. This additional check protects captured reports.
        self._solver.check_sparse_grid_rebuild_status()
        activity = self._solver.particle_activity.numpy()
        eligible = (self._solver._particle_activity.base_flags.numpy() & int(ParticleFlags.ACTIVE)) != 0
        required = self._solver.particle_working_set_required_count
        result.update(
            eligible_particles=int(np.count_nonzero(eligible)),
            sleeping_particles=int(np.count_nonzero(eligible & (activity == 0))),
            support_particles=int(np.count_nonzero(eligible & (activity == 1))),
            awake_particles=int(np.count_nonzero(eligible & (activity == 2))),
            evaluation_required_count=None if required is None else int(required.numpy()[0]),
            capacity=self._solver.particle_working_set_capacity,
            page_size=self._page_size if self.working_set_cfg is not None else None,
            status_checked=True,
            sleeping_settings=self.sleeping_cfg.to_dict(),
            requested_capacity=self._requested_capacity,
            pool_resized=self._resized,
        )
        return result

    def _grid_diagnostics(self) -> dict:
        """Read live sparse-grid metadata separately from its reserved capacity."""
        grid = getattr(getattr(self._solver, "_scratchpad", None), "grid", None)
        result = {}
        for name, attribute in (("cells", "cell_grid"), ("vertices", "vertex_grid")):
            volume = getattr(grid, attribute, None)
            if not callable(getattr(volume, "get_active_stats", None)) or not callable(
                getattr(volume, "get_rebuild_info", None)
            ):
                result[name] = {"available": False, "reason": "Native live topology/capacity metadata is unavailable."}
                continue
            active = volume.get_active_stats()
            reserved = volume.get_rebuild_info()
            result[name] = {
                "available": True,
                "active": {
                    field: int(getattr(active, field))
                    for field in ("voxel_count", "leaf_node_count", "lower_node_count", "upper_node_count")
                },
                "reserved": {
                    "kind": reserved.kind,
                    **{
                        field: int(getattr(reserved, field))
                        for field in (
                            "max_voxel_count",
                            "max_leaf_node_count",
                            "max_lower_node_count",
                            "max_upper_node_count",
                        )
                    },
                },
            }
        return result
