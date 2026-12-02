# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native collider adhesion and diagnostics for the optional rigid snowball.

The rigid core has constant geometry, mass and inertia. Powder remains native
MPM material with its original particle identities and mass. Adhesion acts
through the existing two-way collider solve; this module never attaches
particles, grows the core, or prescribes its motion.
"""

from __future__ import annotations

import math

import numpy as np


def _collider_snapshot(mpm):
    """Copy the native properties that an adhesion-only edit must preserve."""
    fields = (
        "collider_body_index",
        "collider_particle_offsets",
        "collider_particle_ids",
        "collider_max_thickness",
        "collider_world",
        "collider_face_offset",
        "world_collider_ids",
        "world_collider_offsets",
        "face_material_index",
        "material_thickness",
        "material_friction",
        "material_projection_threshold",
        "body_com",
    )
    snapshot = {name: getattr(mpm.collider, name).numpy().copy() for name in fields}
    for name in ("collider_material_offset", "collider_material_count"):
        if hasattr(mpm.collider, name):
            snapshot[name] = getattr(mpm.collider, name).numpy().copy()
    for name in ("collider_face_ranges", "collider_material_ranges"):
        if hasattr(mpm, name):
            snapshot[name] = np.asarray(getattr(mpm, name)).copy()
    snapshot["query_max_dist"] = mpm.collider.query_max_dist
    for name in (
        "collider_body_mass",
        "collider_body_inv_inertia",
        "collider_body_q",
        "particle_flags",
        "material_particle_flags",
        "material_particle_volume",
        "particle_volume",
    ):
        snapshot[name] = getattr(mpm, name).numpy().copy()
    snapshot["particle_mass"] = mpm.model.particle_mass.numpy().copy()
    snapshot["collider_body_count"] = mpm.collider_body_count
    for index, mesh in enumerate(mpm._collider_meshes):
        snapshot[f"mesh_{index}_points"] = mesh.points.numpy().copy()
        snapshot[f"mesh_{index}_indices"] = mesh.indices.numpy().copy()
        if mesh.velocities is not None:
            snapshot[f"mesh_{index}_velocities"] = mesh.velocities.numpy().copy()
    return snapshot


def set_collider_adhesion(solver, body_indices: list[int], adhesion_pa: float) -> dict:
    """Set selected body colliders' adhesion, preserving every other collider.

    Call before CUDA graph capture and before any particle reservoir is frozen.
    Newton's public ``setup_collider`` accepts per-collider adhesion, but its
    default effective masses exclude kinematic bodies. Proxy bodies have that
    flag, so explicitly retain their already assembled effective-mass buffers.
    The private arrays used here are verified against the pinned Newton API;
    a change to the collider layout fails explicitly instead of silently
    replacing the coupled collision model. All existing adhesion must be uniform
    within each collider, as required by the public per-collider setter.
    Newton versions exposing writable collider material views use collider-local
    face indices; older versions store global material indices directly.
    """
    if not math.isfinite(adhesion_pa) or adhesion_pa < 0:
        raise ValueError("Collider adhesion must be finite and nonnegative, in pascals.")
    mpm = solver._mpm_model
    body_ids = mpm.collider.collider_body_index.numpy()
    requested = np.asarray(body_indices).reshape(-1)
    if not requested.size or requested.dtype.kind not in "iu" or np.any(requested < 0):
        raise ValueError("Select at least one nonnegative integer body index for collider adhesion.")
    if len(np.unique(requested)) != len(requested) or not np.isin(requested, body_ids).all():
        raise ValueError("Every selected body must have a collider and appear exactly once.")
    if mpm.collider.collider_particle_ids.size or len(mpm._collider_meshes) != len(body_ids):
        raise ValueError("Adhesion configuration requires the assembled body-derived rigid collider layout.")
    selected = np.flatnonzero(np.isin(body_ids, requested))
    previous = mpm.collider.material_adhesion.numpy().copy()
    if not np.isfinite(previous).all() or np.any(previous < 0):
        raise ValueError("Existing collider adhesion must be finite and nonnegative.")
    face_materials = mpm.collider.face_material_index.numpy()
    face_offsets = mpm.collider.collider_face_offset.numpy()
    local_materials = callable(getattr(solver, "collider_materials", None)) and callable(
        getattr(solver, "collider_face_materials", None)
    )
    materials = []
    adhesion = np.empty(len(body_ids), dtype=previous.dtype)
    covered = np.zeros(len(previous), dtype=bool)
    for index, mesh in enumerate(mpm._collider_meshes):
        start = int(face_offsets[index])
        count = mesh.indices.size // 3
        face_ids = face_materials[start : start + count]
        if not count or not face_ids.size or start < 0 or start + count > len(face_materials):
            raise ValueError(f"Collider {index} has incomplete material coverage.")
        if local_materials:
            first, material_count = mpm.collider_material_ranges[index]
            ids = np.arange(first, first + material_count, dtype=np.int64)
            if not material_count or np.any(face_ids < 0) or np.any(face_ids >= material_count):
                raise ValueError(f"Collider {index} has invalid local material identities.")
            if not np.array_equal(solver.collider_face_materials(index).numpy(), face_ids):
                raise ValueError(f"Collider {index} has inconsistent face material coverage.")
        else:
            ids = np.unique(face_ids)
        if np.any(ids < 0) or np.any(ids >= len(previous)) or covered[ids].any():
            raise ValueError("Collider materials must have disjoint, valid identities.")
        if local_materials and not np.array_equal(solver.collider_materials(index)["adhesion"].numpy(), previous[ids]):
            raise ValueError(f"Collider {index} has inconsistent material ranges.")
        if not np.all(previous[ids] == previous[ids[0]]):
            raise ValueError(f"Collider {index} has nonuniform adhesion that the public setter cannot preserve.")
        covered[ids] = True
        materials.append(ids)
        adhesion[index] = previous[ids[0]]
    target_materials = np.concatenate([materials[index] for index in selected])
    expected = previous.copy()
    expected[target_materials] = adhesion_pa
    previous_selected = adhesion[selected].copy()
    adhesion[selected] = adhesion_pa

    before = _collider_snapshot(mpm)
    previous_minimum = float(mpm.min_collider_mass)
    previous_compliance = bool(mpm.has_compliant_colliders)
    solver.setup_collider(
        collider_adhesion=adhesion.tolist(),
        body_com=mpm.collider.body_com,
        body_mass=mpm.collider_body_mass,
        body_inv_inertia=mpm.collider_body_inv_inertia,
        body_q=mpm.collider_body_q,
    )
    after = _collider_snapshot(mpm)
    if before.keys() != after.keys():
        raise RuntimeError("Changing adhesion changed the native collider inventory.")
    for name, value in before.items():
        if not np.array_equal(value, after[name]):
            raise RuntimeError(f"Changing adhesion unexpectedly changed {name}.")
    # Proxy initialization installs articulated effective masses after MPM
    # construction. Its cached minimum can therefore predate these unchanged
    # arrays. Validate the public setter's refreshed cache against the actual
    # colliding masses instead of restoring a stale compliance decision.
    colliding_masses = before["collider_body_mass"][body_ids[body_ids >= 0]]
    expected_minimum = float(np.min(colliding_masses[colliding_masses > 0.0], initial=np.inf))
    refreshed_minimum = float(mpm.min_collider_mass)
    if refreshed_minimum != expected_minimum:
        raise RuntimeError("Refreshed MPM collider mass cache does not match the preserved effective masses.")
    if not np.array_equal(mpm.collider.material_adhesion.numpy(), expected):
        raise RuntimeError("Native adhesion changed outside the selected collider materials.")
    return {
        "adhesion_pa": adhesion_pa,
        "body_indices": requested.tolist(),
        "collider_indices": selected.tolist(),
        "material_indices": target_materials.tolist(),
        "previous_adhesion_pa": previous_selected.tolist(),
        "preserved_collider_count": len(body_ids),
        "non_target_adhesion_preserved": True,
        "geometry_and_proxy_inertia_preserved": True,
        "collider_mass_cache": {
            "minimum_before_kg": previous_minimum if math.isfinite(previous_minimum) else None,
            "minimum_after_kg": refreshed_minimum if math.isfinite(refreshed_minimum) else None,
            "compliance_enabled_before": previous_compliance,
            "compliance_enabled_after": bool(mpm.has_compliant_colliders),
        },
    }


def configure_core_adhesion(solver, adhesion_pa: float) -> dict:
    """Set core adhesion while retaining any previously configured terrain adhesion."""
    from _christmas_snowball_assets import CORE_PRIM_NAME

    core_ids = [index for index, label in enumerate(solver.model.body_label) if CORE_PRIM_NAME in label.split("/")]
    if len(core_ids) != 1:
        raise ValueError(f"Expected one MPM proxy for {CORE_PRIM_NAME}; found {core_ids}.")
    mpm = solver._mpm_model
    if np.count_nonzero(mpm.collider.collider_body_index.numpy() == core_ids[0]) != 1:
        raise ValueError("The adhesion pilot requires exactly one rigid core collider.")
    result = set_collider_adhesion(solver, core_ids, adhesion_pa)
    return {
        "adhesion_pa": adhesion_pa,
        "core_proxy_body_index": core_ids[0],
        "core_collider_index": result["collider_indices"][0],
        "core_material_indices": result["material_indices"],
        "preserved_collider_count": result["preserved_collider_count"],
        "core_proxy_mass_kg": float(mpm.collider_body_mass.numpy()[core_ids[0]]),
        "geometry_and_proxy_inertia_preserved": result["geometry_and_proxy_inertia_preserved"],
        "collider_mass_cache": result["collider_mass_cache"],
    }


class NativeSnowballLauncher:
    """Open a physical gate and measure the optional rigid-core pilot.

    Construct after scene reset, before snowfall initialization and the first
    step. ``update`` changes only the gate's joint target. ``diagnostics`` reads
    native state at capture cadence; reported reactions are instantaneous
    samples, not integrated impulses or guaranteed contact-force maxima.
    """

    def __init__(self, sim, scene, *, adhesion_pa: float = 200.0):
        from _christmas_snowball_assets import CORE_PRIM_NAME, SnowballGate

        backend = sim.backend_manager.backend
        if backend.graph is not None:
            raise ValueError("Configure native snowball adhesion before CUDA graph capture.")
        self._coupled = backend.solver
        self._configuration = configure_core_adhesion(self._coupled.solver("snow"), adhesion_pa)
        self._scene = scene
        self._core = scene["snowball_core"]
        self._gate = SnowballGate(scene)
        self._released = False
        self._last_sample = None
        self._last_omega_y = 0.0
        self._angular_travel = 0.0
        self._angular_distance = 0.0
        self._pickup_observed = False
        self._initialize_hill_tracking(sim, scene)
        labels = self._coupled.view("robots").body_label
        self._core_body = [index for index, label in enumerate(labels) if CORE_PRIM_NAME in label.split("/")]
        if len(self._core_body) != 1:
            raise ValueError("The native rigid solver must own exactly one snowball core.")
        self._rigid = self._coupled.solver("robots")
        model = self._rigid.mj_model
        self._geom_names = [model.geom(index).name for index in range(model.ngeom)]
        self._core_geoms = np.array([f"/{CORE_PRIM_NAME}/" in name for name in self._geom_names])
        self._duck_geoms = np.array(["/Microduck_" in name for name in self._geom_names])
        if not self._core_geoms.any() or not self._duck_geoms.any():
            raise ValueError("Native snowball contact measurements require core and duck collision geometries.")

    def _initialize_hill_tracking(self, sim, scene) -> None:
        """Map stable flattened identities to source groups with their own mass and radius."""
        import torch

        self._hill_groups = {}
        self._hill_metadata = {}
        origins, masses, radii = [], [], []
        offset = 0
        for name in sorted(name for name in scene.deformable_objects if name.startswith("snow_hill")):
            asset = scene[name]
            initial = asset.data.default_particle_state_w.torch[0, :, :3].clone()
            count = len(initial)
            self._hill_groups[name] = (asset, offset, offset + count)
            origins.append(initial)
            values = []
            metadata = {}
            for field, unit in (("mass", "kg"), ("radius", "m")):
                # Native particle spawners accept either a scalar or one value
                # per particle. Preserve their ordering for weighted identities.
                value = torch.as_tensor(getattr(asset.cfg.spawn, field), device=sim.device, dtype=initial.dtype)
                if value.numel() not in (1, count):
                    raise ValueError(f"{name} {field} must be scalar or contain {count} particle values.")
                value = value.reshape(-1).expand(count).clone()
                if not bool(torch.isfinite(value).all() & (value > 0).all()):
                    raise ValueError(f"{name} particle {field} must be finite and positive.")
                lower, upper = float(value.min().item()), float(value.max().item())
                metadata[f"particle_{field}_{unit}"] = lower if lower == upper else None
                metadata[f"particle_{field}_range_{unit}"] = [lower, upper]
                values.append(value)
            masses.append(values[0])
            radii.append(values[1])
            metadata["total_mass_kg"] = float(values[0].sum().item())
            self._hill_metadata[name] = metadata
            offset += count
        if not self._hill_groups:
            raise ValueError("Snowball coating diagnostics require at least one snow_hill material group.")
        self._origins = torch.cat(origins)
        self._particle_masses = torch.cat(masses)
        self._particle_radii = torch.cat(radii)
        self._residence = torch.zeros(offset, device=sim.device)
        self._coat_rotation = torch.zeros_like(self._residence)
        self._coating_previous = torch.zeros_like(self._residence, dtype=torch.bool)

    def update(self, step: int, dt: float, decimation: int) -> dict | None:
        """Open the gate at three seconds; never assign core or powder motion."""
        from _christmas_snowball_assets import CORE_MASS, GATE_RELEASE_TIME

        time = step * dt
        self._gate.update(time)
        if self._released or time < GATE_RELEASE_TIME:
            return None
        self._released = True
        return {
            "index": 0,
            "step": step,
            "target": "duck_0",
            "mode": "native_adhesive_core_gate_opening",
            "center": self._core.data.root_pos_w.torch[0].cpu().tolist(),
            "velocity": self._core.data.root_lin_vel_w.torch[0].cpu().tolist(),
            "seed_mass_kg": CORE_MASS,
            "adhesion_pa": self._configuration["adhesion_pa"],
        }

    def _contacts(self, center: np.ndarray) -> dict:
        """Read native rigid contacts, including the wrench applied to the core."""
        import mujoco_warp
        import warp as wp

        data = self._rigid.mjw_data
        count = int(data.nacon.numpy()[0])
        result = {"core_duck_contact_count": 0, "core_duck_normal_force_sum_N": 0.0, "pairs": []}
        if count == 0:
            return result
        geometries = data.contact.geom.numpy()[:count]
        selected = np.flatnonzero(self._core_geoms[geometries].any(axis=1)).astype(np.int32)
        if not selected.size:
            return result
        with wp.ScopedDevice(self._rigid.model.device):
            ids = wp.array(selected, dtype=wp.int32)
            local_forces = wp.empty(len(selected), dtype=wp.spatial_vector)
            world_forces = wp.empty_like(local_forces)
            mujoco_warp.contact_force(self._rigid.mjw_model, data, ids, False, local_forces)
            mujoco_warp.contact_force(self._rigid.mjw_model, data, ids, True, world_forces)
            local, world = local_forces.numpy(), world_forces.numpy()
        positions = data.contact.pos.numpy()[selected]
        for index, position, local_wrench, world_wrench in zip(selected, positions, local, world, strict=True):
            first, second = geometries[index]
            # MuJoCo's contact reaction acts on the second geometry; shift the
            # torque from the contact point to the core's center of mass.
            sign = 1.0 if self._core_geoms[second] else -1.0
            force = sign * world_wrench[:3]
            torque = sign * world_wrench[3:] + np.cross(position - center, force)
            is_duck = bool(self._duck_geoms[[first, second]].any())
            if is_duck:
                result["core_duck_contact_count"] += 1
                result["core_duck_normal_force_sum_N"] += float(max(local_wrench[0], 0.0))
            result["pairs"].append(
                {
                    "shapes": [self._geom_names[first], self._geom_names[second]],
                    "duck_contact": is_duck,
                    "normal_force_N": float(local_wrench[0]),
                    "position_world_m": position.tolist(),
                    "force_on_core_world_N": force.tolist(),
                    "torque_on_core_about_com_world_Nm": torque.tolist(),
                }
            )
        return result

    def diagnostics(self, time: float) -> dict:
        """Measure original hill material transported as an external coating.

        Complete representative particle spheres must lie outside the core,
        within a 3.5 cm coat, and move with its rigid surface to within 0.25 m/s.
        Transport requires 25 cm displacement from an upstream initial point.
        Each identity must remain in that coat for both 0.5 s and a full signed
        core revolution. Pickup requires 50 g of those retained, transported
        identities, with 10 g observed on the upper half. Upper-half residence
        need not be continuous as a real coat rotates below the equator. These
        are measured identities and mass, never a change to either material.
        Flattened IDs use each hill_materials group's identity_offset; the
        per-group ID lists retain the original asset-local particle identities.
        """
        import torch
        from _christmas_snowball_assets import CORE_MASS, CORE_RADIUS

        center = self._core.data.root_pos_w.torch[0]
        velocity = self._core.data.root_lin_vel_w.torch[0]
        omega = self._core.data.root_ang_vel_w.torch[0]
        points = torch.cat([asset.data.particle_state_w.torch[0] for asset, _, _ in self._hill_groups.values()])
        elapsed = max(0.0, time - self._last_sample) if self._last_sample is not None else 0.0
        self._last_sample = time
        omega_y = float(omega[1].item())
        angular_increment = 0.5 * (omega_y + self._last_omega_y) * elapsed
        self._angular_travel += angular_increment
        self._angular_distance += 0.5 * (abs(omega_y) + abs(self._last_omega_y)) * elapsed
        self._last_omega_y = omega_y
        delta = points[:, :3] - center
        distance = torch.linalg.vector_norm(delta, dim=1)
        surface_velocity = velocity + torch.linalg.cross(omega.expand_as(delta), delta)
        external = distance >= CORE_RADIUS + self._particle_radii
        coat = external & (distance <= CORE_RADIUS + 0.035)
        coat &= torch.linalg.vector_norm(points[:, 3:] - surface_velocity, dim=1) <= 0.25
        continuing = coat & self._coating_previous
        self._residence.copy_(torch.where(continuing, self._residence + elapsed, 0.0))
        self._coat_rotation.copy_(torch.where(continuing, self._coat_rotation + angular_increment, 0.0))
        self._coating_previous.copy_(coat)
        transported = coat & (self._origins[:, 0] <= center[0] - 0.25)
        transported &= torch.linalg.vector_norm(points[:, :2] - self._origins[:, :2], dim=1) >= 0.25
        upper = transported & (delta[:, 2] > 0.0)
        masses = self._particle_masses
        carried_mass = float(masses[transported].sum().item())
        upper_mass = float(masses[upper].sum().item())
        persistent = transported & (self._residence >= 0.5) & (self._coat_rotation.abs() >= 2.0 * math.pi)
        persistent_upper = persistent & (delta[:, 2] > 0.0)
        persistent_mass = float(masses[persistent].sum().item())
        persistent_upper_mass = float(masses[persistent_upper].sum().item())
        self._pickup_observed |= self._released and persistent_mass >= 0.05 and persistent_upper_mass >= 0.01
        hill_materials = {
            name: {
                "identity_offset": start,
                "particle_count": end - start,
                **self._hill_metadata[name],
                "persistent_transported_hill_particle_ids": persistent[start:end].nonzero().flatten().cpu().tolist(),
                "persistent_upper_hill_particle_ids": persistent_upper[start:end].nonzero().flatten().cpu().tolist(),
                "transported_hill_mass_near_seed_kg": float(masses[start:end][transported[start:end]].sum().item()),
                "persistent_transported_coat_mass_kg": float(masses[start:end][persistent[start:end]].sum().item()),
            }
            for name, (_, start, end) in self._hill_groups.items()
        }
        uniform_masses = {group["particle_mass_kg"] for group in hill_materials.values()}
        core_force = self._coupled.entry_state("robots", phase="input").body_f.numpy()[self._core_body[0]]
        return {
            "model": "native_adhesive_rigid_core",
            "released": self._released,
            "configuration": self._configuration,
            "seed_mass_kg": CORE_MASS,
            "core_radius_m": CORE_RADIUS,
            "center": center.cpu().tolist(),
            "orientation_xyzw": self._core.data.root_quat_w.torch[0].cpu().tolist(),
            "linear_velocity": velocity.cpu().tolist(),
            "angular_velocity": omega.cpu().tolist(),
            "angular_travel_y_rad": self._angular_travel,
            "sampled_angular_distance_y_rad": self._angular_distance,
            "hill_particle_count": len(points),
            "hill_particle_mass_kg": next(iter(uniform_masses)) if len(uniform_masses) == 1 else None,
            "hill_total_mass_kg": sum(group["total_mass_kg"] for group in hill_materials.values()),
            "hill_materials": hill_materials,
            "external_co_moving_hill_mass_kg": float(masses[coat].sum().item()),
            "transported_hill_mass_near_seed_kg": carried_mass,
            "transported_hill_mass_on_upper_seed_kg": upper_mass,
            "transported_coat_resident_0_5s_mass_kg": float(
                masses[transported & (self._residence >= 0.5)].sum().item()
            ),
            "buried_hill_mass_kg": float(masses[distance < CORE_RADIUS].sum().item()),
            "persistent_transported_coat_mass_kg": persistent_mass,
            "persistent_transported_upper_coat_mass_kg": persistent_upper_mass,
            "persistent_transported_hill_particle_ids": persistent.nonzero().flatten().cpu().tolist(),
            "persistent_upper_hill_particle_ids": persistent_upper.nonzero().flatten().cpu().tolist(),
            "maximum_coat_residence_seconds": float(self._residence.max().item()),
            "maximum_coat_signed_rotation_magnitude_rad": float(self._coat_rotation.abs().max().item()),
            "pickup_criterion_observed": self._pickup_observed,
            "finite_core_and_hill_state": bool(
                torch.isfinite(points).all()
                & torch.isfinite(center).all()
                & torch.isfinite(velocity).all()
                & torch.isfinite(omega).all()
            ),
            "applied_mpm_force_world_N": core_force[:3].tolist(),
            "applied_mpm_torque_world_Nm": core_force[3:].tolist(),
            "gate": self._gate.diagnostics(),
            "rigid_contacts": self._contacts(center.cpu().numpy()),
        }
