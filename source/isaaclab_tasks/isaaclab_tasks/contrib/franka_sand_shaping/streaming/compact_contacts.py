# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bound the rigid contact Jacobian for one implicit-MPM solver, preserving native two-way feedback."""

from dataclasses import fields

import warp as wp
import warp.sparse as wps
from isaaclab_newton.physics.mpm_solver import MPMSolver
from isaaclab_newton.physics.mpm_solver_cfg import MPMSolverCfg
from newton._src.solvers.implicit_mpm.rasterized_collisions import Collider, collider_is_dynamic
from newton._src.solvers.implicit_mpm.solver_implicit_mpm import INFINITY
from newton.solvers import SolverImplicitMPM

from isaaclab.utils import configclass


@wp.kernel(enable_backward=False)
def _active(ids: wp.array[int], collider: Collider, masses: wp.array[float], offsets: wp.array[int]):
    node = wp.tid()
    offsets[node] = int(collider_is_dynamic(ids[node], collider, masses))


@wp.kernel(enable_backward=False)
def _peak(offsets: wp.array[int], high: wp.array[int]):
    wp.atomic_max(high, 0, offsets[offsets.shape[0] - 1])


@wp.kernel(enable_backward=False)
def _fill(
    ids: wp.array[int],
    offsets: wp.array[int],
    positions: wp.array[wp.vec3],
    collider: Collider,
    body_q: wp.array[wp.transform],
    mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    cell_volume: float,
    rows: wp.array[int],
    cols: wp.array[int],
    values: wp.array[wp.mat33],
    transpose_values: wp.array[wp.mat33],
):
    i = wp.tid()
    end = offsets[i]
    if end == 0:
        return
    if i > 0:
        if offsets[i - 1] == end:
            return
    slot = 2 * (end - 1)
    if slot >= rows.shape[0]:
        return
    body = collider.collider_body_index[ids[i]]
    pose = body_q[body]
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    displacement = wp.transform_get_translation(pose) + rotation * collider.body_com[body] - positions[i]
    lever = wp.skew(displacement)
    identity = wp.identity(n=3, dtype=float)
    world_inv_inertia = rotation @ inv_inertia[body] @ wp.transpose(rotation)
    rows[slot] = i
    rows[slot + 1] = i
    cols[slot] = 2 * body
    cols[slot + 1] = 2 * body + 1
    values[slot] = lever
    values[slot + 1] = identity
    transpose_values[slot] = -cell_volume * world_inv_inertia @ lever
    transpose_values[slot + 1] = (cell_volume / mass[body]) * identity


class RigidContactWorkspace:
    """Store two native 3×3 blocks per admitted finite-mass node and reject overflow at collection boundaries."""

    def __init__(self, capacity, device):
        self.capacity = capacity
        self.peak = wp.zeros(1, dtype=wp.int32, device=device)

    def build(
        self,
        cell_volume,
        node_volumes,
        node_positions,
        collider,
        body_q,
        body_mass,
        body_inv_inertia,
        collider_ids,
    ):
        n = node_volumes.shape[0]
        dim = min(self.capacity, n) * 2
        device = node_volumes.device
        offsets = wp.empty(n, dtype=int, device=device)
        wp.launch(_active, n, inputs=[collider_ids, collider, body_mass, offsets], device=device)
        wp.utils.array_scan(offsets, offsets, inclusive=True)
        wp.launch(_peak, 1, inputs=[offsets, self.peak], device=device)
        rows = wp.full(dim, value=-1, dtype=int, device=device)
        cols = wp.full(dim, value=-1, dtype=int, device=device)
        values = wp.empty(dim, dtype=wp.mat33, device=device)
        transpose_values = wp.empty_like(values)
        wp.launch(
            _fill,
            n,
            inputs=[
                collider_ids,
                offsets,
                node_positions,
                collider,
                body_q,
                body_mass,
                body_inv_inertia,
                cell_volume,
                rows,
                cols,
                values,
                transpose_values,
            ],
            device=device,
        )
        dofs = 2 * body_q.shape[0]
        J = wps.bsr_from_triplets(n, dofs, rows, cols, values)
        IJtm = wps.bsr_from_triplets(dofs, n, cols, rows, transpose_values)
        return J, IJtm

    def check(self):
        peak = int(self.peak.numpy()[0])
        if peak > self.capacity:
            raise RuntimeError(f"Rigid contact workspace needs {peak} nodes, capacity is {self.capacity}.")
        return peak


class _CompactContactMPM(SolverImplicitMPM):
    """Use compact triplets only for rigid collider nodes in this solver's graph."""

    rigid_contacts = None

    def _build_collider_rigidity_operator(self, state_in, scratch, cell_volume):
        model = self._mpm_model
        if (
            self.rigid_contacts is None
            or model.collider.collider_particle_ids.shape[0]
            or not self.model.device.is_cuda
            or not scratch.collider_node_volume.shape[0]
        ):
            return super()._build_collider_rigidity_operator(state_in, scratch, cell_volume)
        if model.min_collider_mass >= INFINITY:
            return None
        with self._timer("Collider compliance"):
            body_q = state_in.body_q
            if body_q is None:
                body_q = wp.empty(0, dtype=wp.transform, device=self.model.device)
            return self.rigid_contacts.build(
                cell_volume,
                scratch.collider_node_volume,
                scratch.collider_position_field.dof_values,
                model.collider,
                body_q,
                model.collider_body_mass,
                model.collider_body_inv_inertia,
                scratch.collider_ids,
            )

    def check_sparse_grid_rebuild_status(self):
        """Include sticky contact demand in Newton's native checked boundaries and eager Lab resets."""
        super().check_sparse_grid_rebuild_status()
        if self.rigid_contacts is not None:
            self.rigid_contacts.check()


class _CompactContactDriver(MPMSolver):
    solver_class = _CompactContactMPM

    def build(self, model, mode, env_template):
        solver = super().build(model, mode, env_template)
        solver.rigid_contacts = RigidContactWorkspace(self.cfg.rigid_contact_capacity, model.device)
        return solver


@configclass
class _CompactContactCfg(MPMSolverCfg):
    class_type: type = _CompactContactDriver
    rigid_contact_capacity: int = 0


def configure_contacts(cfg):
    """Specialize only the named media entry and its incoming rigid proxy on a private tabletop config."""
    from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import MPM_ENTRY

    coupled = cfg.sim.physics.solver_cfg
    media = next(entry for entry in coupled.entries if entry.name == MPM_ENTRY)
    original = media.solver_cfg
    if type(original) is not MPMSolverCfg:
        raise ValueError("Compact contact options require the tabletop's native implicit MPM entry.")
    if cfg.rigid_contact_nodes_per_tray is not None:
        if cfg.rigid_contact_nodes_per_tray <= 0:
            raise ValueError("The contact-node reservation per tray must be positive.")
        native = {f.name: getattr(original, f.name) for f in fields(original) if f.init and f.name != "class_type"}
        media.solver_cfg = _CompactContactCfg(
            **native, rigid_contact_capacity=cfg.scene.num_envs * cfg.rigid_contact_nodes_per_tray
        )
    if cfg.skip_mpm_proxy_broadphase:
        (proxy,) = [p for p in coupled.proxies if p.source == "robot" and p.destination == MPM_ENTRY]
        if not proxy.bodies or proxy.particles or proxy.collide_interval is not None:
            raise ValueError("Skipping the broadphase requires the tabletop's rigid-only incoming MPM proxy.")
        proxy.collision_pipeline = None
