# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional rigid snowball core and a physical wooden release gate.

The sphere is dynamic from initialization. A spring-driven bar holds it on the
hill until the hinge opens; neither asset needs a runtime pose or velocity write.
Both assets belong to the existing MJWarp entry and require full MPM proxies.
"""

from __future__ import annotations

import math

from _christmas_decor import hill_support_height

CORE_PRIM_NAME = "RollingSnowCore"
GATE_PRIM_NAME = "SnowStartGate"
CORE_RADIUS = 0.10
CORE_MASS = 1.7
CORE_INERTIA = (0.0068, 0.0068, 0.0068)
GATE_POSITION = (-3.50, 0.46, hill_support_height(-3.50, 0.46) + 0.12)
GATE_POST_RADIUS = 0.014
GATE_POST_CENTER_Z = -0.056
GATE_POST_LENGTH = 0.084
GATE_BAR_LENGTH = 0.52
GATE_BAR_RADIUS = 0.012
GATE_RELEASE_TIME = 3.0
GATE_OPEN_DURATION = 0.5
GATE_OPEN_ANGLE = -math.pi / 2.0
GATE_JOINT_NAME = "release_hinge"
GATE_JOINT_INDEX = 0
GATE_STIFFNESS = 500.0
GATE_DAMPING = 5.0
GATE_EFFORT_LIMIT = 8.0


def _material(stage, path, color, *, metallic=0.0):
    """Author a rough portable surface with ordinary rigid contact properties."""
    from pxr import Gf, Sdf, UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.86 if metallic == 0.0 else 0.38)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.5)
    physics.CreateDynamicFrictionAttr(0.5)
    physics.CreateRestitutionAttr(0.0)
    return material


def spawn_core(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Author the exact massive sphere used by the optional adhesion pilot."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim_utils

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    quat = orientation or (0.0, 0.0, 0.0, 1.0)
    root.AddOrientOp().Set(Gf.Quatf(quat[3], Gf.Vec3f(*quat[:3])))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(CORE_MASS)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*CORE_INERTIA))
    sphere = UsdGeom.Sphere.Define(stage, f"{prim_path}/core")
    sphere.CreateRadiusAttr(CORE_RADIUS)
    sphere.CreateDisplayColorAttr([Gf.Vec3f(0.90, 0.95, 0.99)])
    UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
    surface = _material(stage, f"{prim_path}/Looks/Snow", (0.90, 0.95, 0.99))
    binding = UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim())
    binding.Bind(surface)
    binding.Bind(surface, materialPurpose="physics")
    return root.GetPrim()


def spawn_gate(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Author an anchored post and a horizontal bar that swings downhill."""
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
    wood = _material(stage, f"{prim_path}/Looks/Wood", (0.23, 0.105, 0.04))
    brass = _material(stage, f"{prim_path}/Looks/Brass", (0.53, 0.30, 0.08), metallic=0.7)

    def capsule(body, name, center, length, radius, axis, surface, *, collision=True):
        shape = UsdGeom.Capsule.Define(stage, f"{body.GetPath()}/{name}")
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(length)
        shape.CreateAxisAttr(axis)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        binding = UsdShade.MaterialBindingAPI.Apply(shape.GetPrim())
        binding.Bind(surface)
        binding.Bind(surface, materialPurpose="physics")
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

    post = UsdGeom.Xform.Define(stage, f"{prim_path}/post").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(post)
    mass = UsdPhysics.MassAPI.Apply(post)
    mass.CreateMassAttr(0.10)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, GATE_POST_CENTER_Z))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.00015, 0.00015, 0.00001))
    capsule(post, "wood", (0.0, 0.0, GATE_POST_CENTER_Z), GATE_POST_LENGTH, GATE_POST_RADIUS, "Z", wood)
    capsule(post, "hinge", (0.0, 0.0, 0.0), 0.025, 0.019, "Z", brass, collision=False)
    fixed = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/post_fixed")
    fixed.CreateBody1Rel().SetTargets([post.GetPath()])
    post_world = UsdGeom.XformCache().GetLocalToWorldTransform(post)
    fixed.CreateLocalPos0Attr(Gf.Vec3f(post_world.ExtractTranslation()))
    rotation = post_world.ExtractRotationQuat()
    fixed.CreateLocalRot0Attr(Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary())))

    bar = UsdGeom.Xform.Define(stage, f"{prim_path}/bar").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(bar)
    bar_mass = 0.06
    transverse = bar_mass * (GATE_BAR_LENGTH**2 / 12.0 + GATE_BAR_RADIUS**2 / 2.0)
    mass = UsdPhysics.MassAPI.Apply(bar)
    mass.CreateMassAttr(bar_mass)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, GATE_BAR_LENGTH / 2.0, 0.0))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(transverse, bar_mass * GATE_BAR_RADIUS**2 / 2.0, transverse))
    capsule(bar, "wood", (0.0, GATE_BAR_LENGTH / 2.0, 0.0), GATE_BAR_LENGTH, GATE_BAR_RADIUS, "Y", wood)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, f"{prim_path}/{GATE_JOINT_NAME}")
    hinge.CreateBody0Rel().SetTargets([post.GetPath()])
    hinge.CreateBody1Rel().SetTargets([bar.GetPath()])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLowerLimitAttr(-95.0)
    hinge.CreateUpperLimitAttr(5.0)
    hinge.CreateCollisionEnabledAttr(False)
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(GATE_STIFFNESS * math.pi / 180.0)
    drive.CreateDampingAttr(GATE_DAMPING * math.pi / 180.0)
    drive.CreateMaxForceAttr(GATE_EFFORT_LIMIT)
    drive.CreateTargetPositionAttr(0.0)
    return root.GetPrim()


def create_snowball_core_cfg():
    """Return the dynamic sphere, initially at rest at the existing seed center."""
    from _christmas_snow import _snowball_center

    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{CORE_PRIM_NAME}",
        spawn=SpawnerCfg(func=spawn_core),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(_snowball_center())),
    )


def create_snowball_gate_cfg():
    """Return the fixed-base gate with a native implicit hinge actuator."""
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    return ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{GATE_PRIM_NAME}",
        spawn=SpawnerCfg(func=spawn_gate),
        init_state=ArticulationCfg.InitialStateCfg(pos=GATE_POSITION, joint_pos={GATE_JOINT_NAME: 0.0}),
        actuators={
            "hinge": ImplicitActuatorCfg(
                joint_names_expr=[GATE_JOINT_NAME],
                stiffness=GATE_STIFFNESS,
                damping=GATE_DAMPING,
                joint_effort_limit=GATE_EFFORT_LIMIT,
            )
        },
    )


def gate_target_angle(time: float) -> float:
    """Return the hinge target; a clockwise rotation swings the bar downhill."""
    phase = min(1.0, max(0.0, (time - GATE_RELEASE_TIME) / GATE_OPEN_DURATION))
    return GATE_OPEN_ANGLE * (0.5 - 0.5 * math.cos(math.pi * phase))


class SnowballGate:
    """Open the physical gate by changing only its hinge target."""

    def __init__(self, scene):
        self._gate = scene["snowball_gate"]
        self._target = self._gate.data.default_joint_pos.torch.clone()

    def update(self, time: float) -> None:
        """Hold closed until three seconds, then swing downhill over half a second."""
        self._target.fill_(gate_target_angle(time))
        self._gate.actuators.target_command.set_position_index(value=self._target)

    def diagnostics(self) -> dict:
        """Return the measured hinge angle and actual target at capture cadence."""
        return {
            "angle_rad": float(self._gate.data.joint_pos.torch[0, 0].item()),
            "target_rad": float(self._target[0, 0].item()),
            "release_time": GATE_RELEASE_TIME,
        }
