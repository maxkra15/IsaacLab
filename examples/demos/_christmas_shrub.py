# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A small evergreen with physical spring-hinged branches.

This is an articulated elastic approximation, not a VBD continuum. Every
branch is a massive rigid body with collision geometry; its deflection comes
from native MJWarp contact and spring torques. Keep the complete articulation
in the rigid solver and proxy all its bodies into MPM for two-way snow loads.
"""

from __future__ import annotations

import math

import numpy as np
from _christmas_decor import _fir_layer, hill_support_height

SHRUB_POSITION = (-2.10, 0.55, hill_support_height(-2.10, 0.55))
SHRUB_PATTERN = r"/World/envs/env_[^/]+/Shrub"
SHRUB_STEM_RADIUS = 0.012
SHRUB_STEM_CENTER_Z = 0.15
SHRUB_STEM_LENGTH = 0.26

# Angles are in the horizontal plane; each branch has two compliant segments.
# East-facing tips brush northbound ducks between their initial queue positions.
_BRANCHES = (
    (0.15, -12.0, 0.245),
    (0.22, 15.0, 0.235),
    (0.27, 65.0, 0.16),
    (0.19, 145.0, 0.17),
    (0.25, 225.0, 0.15),
    (0.12, 275.0, 0.16),
)
_INNER_STIFFNESS = 0.018
_INNER_DAMPING = 0.0018
_TIP_STIFFNESS = 0.009
_TIP_DAMPING = 0.0009


def spawn_shrub(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Author a rooted stem, articulated boughs, and attached needle clusters."""
    from _christmas_snow_visuals import create_snow_material

    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim_utils

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    quat = orientation or (0.0, 0.0, 0.0, 1.0)
    root.AddOrientOp().Set(Gf.Quatf(quat[3], Gf.Vec3f(*quat[:3])))
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    root.GetPrim().AddAppliedSchema("NewtonArticulationRootAPI")
    root.GetPrim().CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)

    def material(name, color):
        result = UsdShade.Material.Define(stage, f"{prim_path}/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{result.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.86)
        result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return result, color

    bark = material("Bark", (0.16, 0.065, 0.028))
    needles = material("Needles", (0.018, 0.11, 0.065))
    snow = create_snow_material(stage, f"{prim_path}/Looks/Snow")

    def body(name, center, mass, length, radius):
        result = UsdGeom.Xform.Define(stage, f"{prim_path}/{name}")
        result.AddTranslateOp().Set(Gf.Vec3d(*center))
        UsdPhysics.RigidBodyAPI.Apply(result.GetPrim())
        inertia = UsdPhysics.MassAPI.Apply(result.GetPrim())
        inertia.CreateMassAttr(mass)
        inertia.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
        # An isotropic bound gives positive, triangle-consistent inertia for
        # the small distributed needle mass without fragile thin-rod axes.
        inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(mass * (length**2 / 12.0 + radius**2 / 2.0)))
        return result.GetPrim()

    def shape(body_prim, name, center, direction, length, radius, surface, *, collision=False):
        path = f"{body_prim.GetPath()}/{name}"
        result = UsdGeom.Capsule.Define(stage, path)
        result.CreateRadiusAttr(radius)
        result.CreateHeightAttr(length)
        result.CreateAxisAttr("Z")
        result.AddTranslateOp().Set(Gf.Vec3d(*center))
        rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), Gf.Vec3d(*direction)).GetQuat()
        result.AddOrientOp().Set(Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary())))
        result.CreateDisplayColorAttr([Gf.Vec3f(*surface[1])])
        UsdShade.MaterialBindingAPI.Apply(result.GetPrim()).Bind(surface[0])
        if collision:
            UsdPhysics.CollisionAPI.Apply(result.GetPrim())
        return result

    def hinge(name, parent, child, anchor, parent_center, child_center, stiffness, damping, axis="Z", frame_yaw=0.0):
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{prim_path}/{name}")
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
        joint.CreateBody1Rel().SetTargets([child.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(anchor - parent_center)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*(anchor - child_center)))
        if frame_yaw:
            rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), frame_yaw).GetQuat()
            local_rotation = Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary()))
            joint.CreateLocalRot0Attr(local_rotation)
            joint.CreateLocalRot1Attr(local_rotation)
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(-70.0)
        joint.CreateUpperLimitAttr(70.0)
        joint.CreateCollisionEnabledAttr(False)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        # USD angular drives use degrees; Isaac Lab actuator gains use radians.
        drive.CreateStiffnessAttr(stiffness * math.pi / 180.0)
        drive.CreateDampingAttr(damping * math.pi / 180.0)
        drive.CreateMaxForceAttr(0.12)
        drive.CreateTargetPositionAttr(0.0)

    def foliage(body_prim, direction, length, *, crown=False):
        """Attach a snowy fir shoot to each existing compliant branch segment."""
        if crown:
            _fir_layer(
                stage,
                f"{body_prim.GetPath()}/Leader",
                needles[0],
                snow,
                (0.0, 0.0, -0.040),
                0.046,
                0.120,
                0.7,
            )
            return
        axis = np.asarray(direction, dtype=float)
        transverse = np.cross(axis, (0.0, 0.0, 1.0))
        transverse /= np.linalg.norm(transverse)
        points = []
        for ring in range(8):
            fraction = ring / 7.0
            center = axis * length * (fraction - 0.5)
            center[2] -= 0.004 * math.sin(math.pi * fraction)
            width = 0.004 + 0.020 * math.sin(math.pi * fraction) ** 0.65
            width *= 0.91 + 0.09 * math.cos(ring * 2.4)
            points.extend(
                (
                    center + (0.0, 0.0, 0.012),
                    center + transverse * width + (0.0, 0.0, 0.001),
                    center - (0.0, 0.0, 0.012),
                    center - transverse * width + (0.0, 0.0, 0.001),
                )
            )
        green_faces, snow_faces = [], []
        for ring in range(7):
            for side in range(4):
                first, second = ring * 4 + side, ring * 4 + (side + 1) % 4
                # Adjoining surfaces avoid coplanar snow overlays. The last
                # green ring leaves the tips readable as evergreen needles.
                faces = snow_faces if side in (0, 3) and ring < 6 else green_faces
                faces.extend((first, second, first + 4, second, second + 4, first + 4))
        green_faces.extend((0, 2, 1, 0, 3, 2, 28, 29, 30, 28, 30, 31))
        for name, indices, surface in (("Needles", green_faces, needles[0]), ("Snow", snow_faces, snow)):
            mesh = UsdGeom.Mesh.Define(stage, f"{body_prim.GetPath()}/{name}")
            mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
            mesh.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
            mesh.CreateFaceVertexIndicesAttr(indices)
            mesh.CreateSubdivisionSchemeAttr("none")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface)

    # Keep the root-body frame at the asset origin so the normal articulation
    # reset to InitialStateCfg.pos preserves the authored world anchor.
    trunk_center = np.zeros(3)
    trunk = body("trunk", trunk_center, 0.09, SHRUB_STEM_LENGTH, SHRUB_STEM_RADIUS)
    UsdPhysics.MassAPI(trunk).CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, SHRUB_STEM_CENTER_Z))
    # Its rounded collision end stays 8 mm above the rigid ground, beneath
    # the powder surface, avoiding an unsolvable fixed-body penetration.
    shape(
        trunk,
        "stem",
        (0.0, 0.0, SHRUB_STEM_CENTER_Z),
        (0.0, 0.0, 1.0),
        SHRUB_STEM_LENGTH,
        SHRUB_STEM_RADIUS,
        bark,
        collision=True,
    )
    fixed = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/root_fixed")
    fixed.CreateBody1Rel().SetTargets([trunk.GetPath()])
    # With no body0, USD joint frame0 is in world coordinates, independent of
    # the joint prim's parent transform.
    trunk_world = UsdGeom.XformCache().GetLocalToWorldTransform(trunk)
    fixed.CreateLocalPos0Attr(Gf.Vec3f(trunk_world.ExtractTranslation()))
    rotation = trunk_world.ExtractRotationQuat()
    fixed.CreateLocalRot0Attr(Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary())))

    # A layered inner crown gives the sapling the same snowy fir silhouette
    # as its neighbours. The outer bough fans remain on their original moving
    # links, so contact-driven deflection stays visible around this dense core.
    for tier, (base, radius, height) in enumerate(
        ((0.052, 0.180, 0.180), (0.132, 0.140, 0.170), (0.212, 0.095, 0.130))
    ):
        _fir_layer(
            stage,
            f"{trunk.GetPath()}/Canopy/Tier_{tier}",
            needles[0],
            snow,
            (0.0, 0.0, base),
            radius,
            height,
            tier * 0.7,
        )

    for index, (height, azimuth, reach) in enumerate(_BRANCHES):
        angle = math.radians(azimuth)
        direction = np.array((math.cos(angle), math.sin(angle), 0.12))
        direction /= np.linalg.norm(direction)
        anchor = np.array((0.0, 0.0, height))
        parent, parent_center = trunk, trunk_center
        for segment, fraction in enumerate((0.55, 0.45)):
            length = reach * fraction
            center = anchor + direction * length / 2.0
            branch = body(f"branch_{index}_{segment}", center, 0.006 if segment == 0 else 0.004, length, 0.026)
            shape(branch, "wood", (0.0, 0.0, 0.0), direction, length, 0.004, bark)
            # The collidable capsule represents a soft-looking needle cluster;
            # compliance lives in the joints, not in an invisible animation.
            collider = shape(
                branch, "foliage", (0.0, 0.0, 0.0), direction, length * 0.78, 0.024, needles, collision=True
            )
            collider.CreateVisibilityAttr("invisible")
            foliage(branch, direction, length)
            hinge(
                f"branch_{index}_{'base' if segment == 0 else 'tip'}",
                parent,
                branch,
                anchor,
                parent_center,
                center,
                _INNER_STIFFNESS if segment == 0 else _TIP_STIFFNESS,
                _INNER_DAMPING if segment == 0 else _TIP_DAMPING,
                # The base bends sideways. The distal hinge bends vertically
                # about the horizontal tangent to this branch's azimuth, so a
                # passing head can lift the tip instead of wedging beneath it.
                axis="Z" if segment == 0 else "Y",
                frame_yaw=0.0 if segment == 0 else azimuth,
            )
            parent, parent_center = branch, center
            anchor += direction * length

    crown_center = np.array((0.0, 0.0, 0.335))
    crown = body("crown", crown_center, 0.004, 0.075, 0.024)
    collider = shape(crown, "shoot", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.06, 0.018, needles, collision=True)
    collider.CreateVisibilityAttr("invisible")
    shape(crown, "wood", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.075, 0.003, bark)
    foliage(crown, (0.0, 0.0, 1.0), 0.075, crown=True)
    hinge("crown_bend", trunk, crown, np.array((0.0, 0.0, 0.29)), trunk_center, crown_center, 0.009, 0.0009, axis="Y")
    return root.GetPrim()


def create_shrub_cfg():
    """Return the fixed-root shrub; keep its zero-position spring targets constant."""
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Shrub",
        spawn=SpawnerCfg(func=spawn_shrub),
        init_state=ArticulationCfg.InitialStateCfg(pos=SHRUB_POSITION, joint_pos={".*": 0.0}),
        actuators={
            "branch_bases": ImplicitActuatorCfg(
                joint_names_expr=["branch_.*_base"],
                stiffness=_INNER_STIFFNESS,
                damping=_INNER_DAMPING,
                joint_effort_limit=0.12,
            ),
            "branch_tips": ImplicitActuatorCfg(
                joint_names_expr=["branch_.*_tip", "crown_bend"],
                stiffness=_TIP_STIFFNESS,
                damping=_TIP_DAMPING,
                joint_effort_limit=0.12,
            ),
        },
    )


def shrub_diagnostics(scene):
    """Read measured branch state at capture cadence, outside the physics hot path."""
    shrub = scene["shrub"]
    positions = shrub.data.joint_pos.torch[0].detach().cpu().numpy()
    velocities = shrub.data.joint_vel.torch[0].detach().cpu().numpy()
    return {
        "model": "articulated_spring_branches",
        "appearance": "layered_snowy_fir",
        "joint_deflection_rad": dict(zip(shrub.joint_names, positions.tolist(), strict=True)),
        "max_abs_deflection_rad": float(np.abs(positions).max()),
        "max_abs_joint_velocity_rad_s": float(np.abs(velocities).max()),
        "state_finite": bool(np.isfinite(positions).all() and np.isfinite(velocities).all()),
    }


class ShrubContactDiagnostics:
    """Read actual duck–shrub contact reactions from the existing rigid solver.

    Construct after simulation reset and call :meth:`sample` at capture cadence.
    Only native contact indices and selected reaction vectors cross to the CPU;
    no extra solver, collision pass, or modified state is involved. Forces are
    instantaneous samples, not a time-integrated impulse or contact history.
    """

    def __init__(self, sim):
        self._solver = sim.backend_manager.backend.solver.solver("robots")
        if self._solver.use_mujoco_cpu:
            raise ValueError("Shrub contact capture requires the scene's MJWarp GPU solver.")
        model = self._solver.mj_model
        self._names = [model.geom(index).name for index in range(model.ngeom)]
        self._is_shrub = np.array(["/Shrub/" in name for name in self._names])
        self._is_duck = np.array(["/Microduck_" in name for name in self._names])
        if not self._is_shrub.any() or not self._is_duck.any():
            raise ValueError("Shrub contact capture requires both shrub and Microduck collision geometries.")

    def sample(self):
        """Return colliding shape pairs and their summed normal reaction in newtons."""
        import mujoco_warp
        import warp as wp

        data = self._solver.mjw_data
        count = int(data.nacon.numpy()[0])
        result = {"contact_count": 0, "normal_force_sum_N": 0.0, "pairs": []}
        if count == 0:
            return result
        geometries = data.contact.geom.numpy()[:count]
        first, second = geometries[:, 0], geometries[:, 1]
        selected = np.flatnonzero(
            (self._is_shrub[first] & self._is_duck[second]) | (self._is_duck[first] & self._is_shrub[second])
        ).astype(np.int32)
        if not selected.size:
            return result
        with wp.ScopedDevice(self._solver.model.device):
            ids = wp.array(selected, dtype=wp.int32)
            forces = wp.empty(selected.size, dtype=wp.spatial_vector)
            mujoco_warp.contact_force(self._solver.mjw_model, data, ids, False, forces)
            reactions = forces.numpy()
        result["contact_count"] = int(selected.size)
        result["normal_force_sum_N"] = float(np.maximum(reactions[:, 0], 0.0).sum())
        result["pairs"] = [
            {
                "shapes": [self._names[int(geometry)] for geometry in geometries[index]],
                "normal_force_N": float(max(reaction[0], 0.0)),
            }
            for index, reaction in zip(selected, reactions, strict=True)
        ]
        return result
