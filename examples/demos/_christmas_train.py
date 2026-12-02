# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A traction-driven miniature Christmas railway and its small station.

A shared passive orbit holds drawbar spacing on the circular layout. In the
mountain route, articulated drawbars couple individually guided carriages.
The carriages heave, pitch and roll on graded and banked rail heads. The locomotive drives through wheel–rail
contact friction. Its optional steam drive puts work into closed slider-cranks and
couples the rear wheels to their crank shafts. Each wagon wheel rolls on a passive
bearing.

All coordinates are world metres, independent of the chalet's template scale.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
from _christmas_railway import TRACK_CENTER, TRACK_HALF_GAUGE, TRACK_HALF_WHEELBASE, TRACK_RADIUS

TRAIN_CENTER = TRACK_CENTER
TRAIN_RADIUS = TRACK_RADIUS
TRAIN_ANGULAR_SPEED = 0.39 / TRAIN_RADIUS
_PARADE_LAUNCH_SPEED = 0.51
_FOREST_SPEED = 0.94
_STATION_APPROACH_SPEED = 0.34
_LOOP_LAUNCH_SPEED = 0.79
_LOOP_FOREST_SPEED = 1.43
_LOOP_RETURN_SPEED = 0.81
_LOOP_LATERAL_ACCELERATION = 0.60
_APPROACH_ACCELERATION = 0.28
TRAIN_STARTUP_SECONDS = 1.6
TRAIN_MOTOR_EFFORT = 0.065
TRAIN_WHEEL_MOTOR_DAMPING = 0.018
_STANDARD_WHEEL_DRIVE = (TRAIN_MOTOR_EFFORT, TRAIN_WHEEL_MOTOR_DAMPING)
_PARADE_WHEEL_DRIVE = (0.105, 0.026)
TRAIN_PATTERN = r"/World/envs/env_[^/]+/Train"
TRAIN_CARRIAGES = ("engine", "gift_1", "gift_2")
REAR_GIFT_WAGON = "gift_3"
_DRAWBAR_PHASE = 2.0 * math.asin(0.48 / (2.0 * TRAIN_RADIUS))
TRAIN_PHASES = (0.0, -_DRAWBAR_PHASE, -2.0 * _DRAWBAR_PHASE)
TRAIN_WHEEL_RADIUS = 0.047
TRAIN_WHEEL_OFFSET = TRACK_HALF_GAUGE
TRAIN_WHEELBASE_HALF = TRACK_HALF_WHEELBASE
TRAIN_LOCAL_ROLL_PIVOT = (TRAIN_RADIUS, 0.0, 0.039)
TRAIN_STATION_Y = TRAIN_CENTER[1] - TRAIN_RADIUS - 0.47
TRAIN_STATION_STOP_ANGLE = 1.5 * math.pi + _DRAWBAR_PHASE
PASSENGER_WAGON = "gift_1"
PASSENGER_TANGENT_OFFSETS = (-0.105, 0.105)
PASSENGER_DECK_TOP = 0.147
PASSENGER_DECK_HALF_SIZE = (0.115, 0.210, 0.022)
PASSENGER_PLATFORM_TOP = 0.153
_PASSENGER_PLATFORM_RADIUS = 1.296
TRAIN_SCENERY_PATH = "/World/ChristmasTrainScenery"
TRAIN_TRACK_PATTERN = f"{TRAIN_SCENERY_PATH}/Track"
TRAIN_SCENERY_COLLIDER_PATTERN = rf"{TRAIN_SCENERY_PATH}/(?:Station|FirTrunk)"

# Every contact uses an explicit XYZW quaternion, including the boiler's
# capsule-axis rotation. Both physics consumers use these same local frames.
_IDENTITY_ROTATION = (0.0, 0.0, 0.0, 1.0)
_CAPSULE_Y_ROTATION = (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
_LEFT_WING_ROTATION = (0.0, 0.0, math.sin(math.pi / 8.0), math.cos(math.pi / 8.0))
_RIGHT_WING_ROTATION = (0.0, 0.0, -math.sin(math.pi / 8.0), math.cos(math.pi / 8.0))

# The leading end is carriage-local +Y. Two angled mouldboards meet at the
# forward nose and deflect snow to opposite sides. The broad green wings
# clear the rail heads vertically; the narrower silver cutting edges fit
# between the curved rails and clear the timber sleepers. Centre each row on
# the curve at its own overhang measured along the locomotive's tangent.
# These four physical plates account for the complete 45 g blade assembly.
_PLOW_WING_CENTER = math.sqrt(TRAIN_RADIUS**2 - 0.265**2) - 0.001
_PLOW_CUTTER_CENTER = math.sqrt(TRAIN_RADIUS**2 - 0.285**2) + 0.008
TRAIN_PLOW_SHAPES = (
    ("box", (_PLOW_WING_CENTER - 0.045, 0.265, 0.087), (0.064, 0.010, 0.041), _LEFT_WING_ROTATION),
    ("box", (_PLOW_WING_CENTER + 0.045, 0.265, 0.087), (0.064, 0.010, 0.041), _RIGHT_WING_ROTATION),
    ("box", (_PLOW_CUTTER_CENTER - 0.025, 0.285, 0.035), (0.036, 0.006, 0.012), _LEFT_WING_ROTATION),
    ("box", (_PLOW_CUTTER_CENTER + 0.025, 0.285, 0.035), (0.036, 0.006, 0.012), _RIGHT_WING_ROTATION),
)
# The shorter, raised cutting shoes leave room for both rail crowns on reverse curves.
_HISTORIC_PLOW_SHAPES = (
    *TRAIN_PLOW_SHAPES[:2],
    ("box", (TRAIN_RADIUS - 0.017, 0.285, 0.055), (0.027, 0.006, 0.012), _LEFT_WING_ROTATION),
    ("box", (TRAIN_RADIUS + 0.017, 0.285, 0.055), (0.027, 0.006, 0.012), _RIGHT_WING_ROTATION),
)
TRAIN_PLOW_MASSES = (0.016, 0.016, 0.0065, 0.0065)
_PLOW_JOINT_NAME = "engine_plow_lift"
_PLOW_LIFT_METRES = 0.085
_PLOW_LIFT_STIFFNESS = 560.0
_PLOW_LIFT_DAMPING = 8.0
_PLOW_LIFT_FORCE_LIMIT = 15.0
LOCOMOTIVE_BALLAST_MASS = 0.20
LOCOMOTIVE_FRONT_BALLAST_MASS = 0.12
_PARADE_FRONT_BALLAST_ADDITION = 0.16
_PASSENGER_UNDERFRAME_MASS = 0.55

# Each item is (kind, body-local center, dimensions, orientation_xyzw). Box dimensions
# are HALF extents; capsule dimensions are (radius, HALF cylinder length).
# Carriage frames sit at the orbit pivot and rotate with their guide joint.
# Keep the native MJWarp and MPM contact shapes on this one source.
TRAIN_BODY_PROXY_SHAPES = {
    "engine": (
        ("box", (TRAIN_RADIUS, 0.0, 0.130), (0.100, 0.200, 0.025), _IDENTITY_ROTATION),
        ("box", (TRAIN_RADIUS, -0.110, 0.235), (0.090, 0.065, 0.105), _IDENTITY_ROTATION),
        ("capsule", (TRAIN_RADIUS, 0.045, 0.190), (0.064, 0.065), _CAPSULE_Y_ROTATION),
        ("box", (TRAIN_RADIUS, -0.110, 0.356), (0.105, 0.085, 0.012), _IDENTITY_ROTATION),
        ("capsule", (TRAIN_RADIUS, 0.130, 0.313), (0.025, 0.045), _IDENTITY_ROTATION),
    )
    + TRAIN_PLOW_SHAPES,
    "gift_1": (
        ("box", (TRAIN_RADIUS, 0.0, 0.125), (0.092, 0.160, 0.022), _IDENTITY_ROTATION),
        ("box", (TRAIN_RADIUS - 0.012, -0.045, 0.219), (0.065, 0.080, 0.072), _IDENTITY_ROTATION),
        ("box", (TRAIN_RADIUS + 0.022, 0.095, 0.199), (0.052, 0.047, 0.052), _IDENTITY_ROTATION),
    ),
    "gift_2": (
        ("box", (TRAIN_RADIUS, 0.0, 0.125), (0.092, 0.160, 0.022), _IDENTITY_ROTATION),
        ("box", (TRAIN_RADIUS - 0.012, -0.045, 0.229), (0.065, 0.080, 0.082), _IDENTITY_ROTATION),
        ("box", (TRAIN_RADIUS + 0.022, 0.095, 0.199), (0.052, 0.047, 0.052), _IDENTITY_ROTATION),
    ),
}

_PASSENGER_DECK_SHAPES = (
    ("box", (TRAIN_RADIUS, 0.0, PASSENGER_DECK_TOP - 0.022), PASSENGER_DECK_HALF_SIZE, _IDENTITY_ROTATION),
    ("box", (TRAIN_RADIUS - 0.106, 0.0, 0.185), (0.009, 0.206, 0.038), _IDENTITY_ROTATION),
)

_REAR_GIFT_SHAPES = (
    TRAIN_BODY_PROXY_SHAPES["gift_2"][0],
    ("box", (TRAIN_RADIUS - 0.018, -0.057, 0.204), (0.063, 0.073, 0.057), _IDENTITY_ROTATION),
    ("box", (TRAIN_RADIUS + 0.014, 0.091, 0.226), (0.055, 0.051, 0.079), _IDENTITY_ROTATION),
)


def train_body_proxy_shapes(passenger_service: bool = False, *, historic_engine: bool = True):
    """Select the carriage collision geometry for the train consist."""
    if passenger_service:
        from _christmas_historic_steam import HISTORIC_ENGINE_CONTACTS

        return {
            **TRAIN_BODY_PROXY_SHAPES,
            "engine": HISTORIC_ENGINE_CONTACTS + _HISTORIC_PLOW_SHAPES
            if historic_engine
            else TRAIN_BODY_PROXY_SHAPES["engine"],
            PASSENGER_WAGON: _PASSENGER_DECK_SHAPES,
            REAR_GIFT_WAGON: _REAR_GIFT_SHAPES,
        }
    return TRAIN_BODY_PROXY_SHAPES


def _carriage_placement(phase: float):
    """Return a bank-aligned carriage link transform relative to the guide."""
    from _christmas_railway import TRACK_BANK_RAD, TRACK_TOP_Z
    from scipy.spatial.transform import Rotation

    yaw = Rotation.from_rotvec((0.0, 0.0, phase))
    bank = Rotation.from_rotvec((0.0, -TRACK_BANK_RAD, 0.0))
    pivot = np.asarray(TRAIN_LOCAL_ROLL_PIVOT)
    lift = np.asarray((0.0, 0.0, TRACK_TOP_Z - pivot[2]))
    return yaw.apply(lift + pivot - bank.apply(pivot)), yaw * bank, yaw, bank, pivot, lift


def train_passenger_poses() -> tuple[tuple[float, float, float, float], ...]:
    """Return each rider's initial xy, world deck height, and outward yaw."""
    phase = TRAIN_PHASES[TRAIN_CARRIAGES.index(PASSENGER_WAGON)]
    position, rotation, *_ = _carriage_placement(phase)
    floor = rotation.apply([(TRAIN_RADIUS, offset, PASSENGER_DECK_TOP) for offset in PASSENGER_TANGENT_OFFSETS])
    floor += position + np.asarray(TRAIN_CENTER)
    return tuple((float(x), float(y), float(z), phase) for x, y, z in floor)


def _materials(stage, parent):
    """Create a small shared palette, including linear NVIDIA green paint."""
    from pxr import Gf, Sdf, UsdShade

    palette = {}
    for name, color, roughness, metallic, emission in (
        ("Green", (0.181, 0.485, 0.0), 0.31, 0.22, 0.0),
        ("EngineGreen", (0.013, 0.117, 0.062), 0.28, 0.10, 0.0),
        ("WheelOxide", (0.25, 0.025, 0.016), 0.33, 0.14, 0.0),
        ("TreadSteel", (0.055, 0.065, 0.073), 0.31, 0.72, 0.0),
        ("Charcoal", (0.012, 0.019, 0.025), 0.38, 0.55, 0.0),
        ("Rubber", (0.009, 0.011, 0.013), 0.80, 0.0, 0.0),
        ("Gold", (0.78, 0.44, 0.10), 0.27, 0.78, 0.0),
        ("Silver", (0.58, 0.64, 0.67), 0.31, 0.72, 0.0),
        ("Snow", (0.92, 0.95, 0.98), 0.94, 0.0, 0.0),
        ("Window", (0.075, 0.20, 0.23), 0.16, 0.28, 0.0),
        ("Timber", (0.20, 0.082, 0.030), 0.75, 0.0, 0.0),
        ("Fir", (0.020, 0.13, 0.055), 0.88, 0.0, 0.0),
        ("Cranberry", (0.49, 0.019, 0.028), 0.38, 0.0, 0.0),
        ("Lamp", (1.0, 0.73, 0.30), 0.24, 0.0, 3.0),
    ):
        material = UsdShade.Material.Define(stage, f"{parent}/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        if emission:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color) * emission)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        palette[name] = (material, color)
    return palette


def _shape(
    stage, path, kind, center, dimensions, surface, *, axis="Z", rotation=None, orientation=None, collision=False
):
    """Author one portable USD primitive with a bound preview material."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    if kind == "sphere":
        from _christmas_decor import _sphere

        # Reuse the village's baked ellipsoid mesh. Newton does not preserve
        # nonuniform primitive-sphere scaling in its imported visual model.
        _sphere(stage, path, surface[0], center, dimensions)
        shape = UsdGeom.Gprim(stage.GetPrimAtPath(path))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*surface[1])])
        if rotation is not None:
            shape.GetPrim().GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*rotation))
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return shape
    if kind == "box":
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.0)
    elif kind == "capsule":
        shape = UsdGeom.Capsule.Define(stage, path)
        shape.CreateRadiusAttr(dimensions[0])
        shape.CreateHeightAttr(2.0 * dimensions[1])
        shape.CreateAxisAttr(axis)
    elif kind == "cylinder":
        shape = UsdGeom.Cylinder.Define(stage, path)
        shape.CreateRadiusAttr(dimensions[0])
        shape.CreateHeightAttr(dimensions[1])
        shape.CreateAxisAttr(axis)
    elif kind == "cone":
        shape = UsdGeom.Cone.Define(stage, path)
        shape.CreateRadiusAttr(dimensions[0])
        shape.CreateHeightAttr(dimensions[1])
        shape.CreateAxisAttr(axis)
    else:
        raise ValueError(f"Unsupported train primitive: {kind}.")
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    if rotation is not None:
        shape.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
    if orientation is not None:
        shape.AddOrientOp().Set(Gf.Quatf(orientation[3], Gf.Vec3f(*orientation[:3])))
    if kind == "box":
        shape.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*surface[1])])
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(surface[0])
    if collision:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def _set_contact_offsets(stage, path):
    """Use the authored surfaces for the small clearances of this railway."""
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg

    from isaaclab.sim.schemas import apply_collision_properties

    apply_collision_properties(f"{path}/.*", [NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.0)], stage=stage)


def _body(stage, path, mass, center_of_mass, inertia, *, position=(0.0, 0.0, 0.0), orientation=_IDENTITY_ROTATION):
    """Create a massive body with an explicitly positive principal inertia."""
    from pxr import Gf, UsdGeom, UsdPhysics

    body = UsdGeom.Xform.Define(stage, path)
    body.AddTranslateOp().Set(Gf.Vec3d(*position))
    body.AddOrientOp().Set(Gf.Quatf(orientation[3], Gf.Vec3f(*orientation[:3])))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    properties = UsdPhysics.MassAPI.Apply(body.GetPrim())
    properties.CreateMassAttr(mass)
    properties.CreateCenterOfMassAttr(Gf.Vec3f(*center_of_mass))
    if np.ndim(inertia) == 2:
        diagonal, basis = np.linalg.eigh(inertia)
        if np.linalg.det(basis) < 0.0:
            basis[:, 0] *= -1.0
        rotation = Gf.Matrix3d(*basis.T.reshape(-1).tolist()).ExtractRotation().GetQuat()
        properties.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal))
        properties.CreatePrincipalAxesAttr(Gf.Quatf(rotation))
    else:
        properties.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    return body.GetPrim()


def _carriage_mass_properties(
    engine: bool,
    *,
    parade_traction: bool = False,
    passenger_deck: bool = False,
    mass_scale: float = 1.0,
    include_plow: bool = True,
    historic_engine: bool = False,
):
    """Combine the carriage box, locomotive ballast and plough masses."""
    mass = (0.35 if engine else 0.18) * mass_scale
    dimensions = np.asarray((0.20, 0.41, 0.30) if engine else (0.19, 0.33, 0.23))
    centers = [np.asarray((TRAIN_RADIUS, 0.0, 0.19 if engine else 0.18))]
    dimensions_list = [dimensions]
    rotations = [_IDENTITY_ROTATION]
    masses = [mass]
    if historic_engine:
        masses[0] = 0.50
        centers[0] = np.asarray((TRAIN_RADIUS, -0.018, 0.203))
        dimensions_list[0] = np.asarray((0.225, 0.455, 0.33))
    if passenger_deck:
        # Keep the steel underframe below the deck so the wagon can carry two
        # standing riders without raising the unloaded centre of mass.
        dimensions_list = [2.0 * np.asarray(shape[2]) for shape in _PASSENGER_DECK_SHAPES]
        centers = [np.asarray(shape[1]) for shape in _PASSENGER_DECK_SHAPES]
        dimensions_list.append(np.asarray((0.196, 0.36, 0.001)))
        centers.append(np.asarray((TRAIN_RADIUS, 0.0, PASSENGER_DECK_TOP - 0.0445)))
        rotations = [_IDENTITY_ROTATION] * 3
        masses = [0.160, 0.020, _PASSENGER_UNDERFRAME_MASS]
    if engine:
        # A steel weight inside the chassis puts more load on the powered axles.
        centers.append(np.asarray((TRAIN_RADIUS, 0.0, 0.130)))
        dimensions_list.append(np.asarray((0.10, 0.17, 0.0015)))
        rotations.append(_IDENTITY_ROTATION)
        masses.append(LOCOMOTIVE_BALLAST_MASS)
        # A second low steel plate above the leading wheels keeps more load
        # on that axle when the plough pushes into a bank of snow.
        front_mass = LOCOMOTIVE_FRONT_BALLAST_MASS + (_PARADE_FRONT_BALLAST_ADDITION if parade_traction else 0.0)
        thickness = 0.00153 * (front_mass / LOCOMOTIVE_FRONT_BALLAST_MASS)
        centers.append(np.asarray((TRAIN_RADIUS, 0.10, 0.117)))
        dimensions_list.append(np.asarray((0.10, 0.10, thickness)))
        rotations.append(_IDENTITY_ROTATION)
        masses.append(front_mass)
        if include_plow:
            centers.extend(np.asarray(shape[1]) for shape in TRAIN_PLOW_SHAPES)
            dimensions_list.extend(2.0 * np.asarray(shape[2]) for shape in TRAIN_PLOW_SHAPES)
            rotations.extend(shape[3] for shape in TRAIN_PLOW_SHAPES)
            masses.extend(TRAIN_PLOW_MASSES)
    return _combine_box_masses(masses, centers, dimensions_list, rotations)


def _combine_box_masses(masses, centers, dimensions_list, rotations):
    """Combine the oriented inertias and offsets of rigid plate and ballast boxes."""
    total_mass = sum(masses)
    center = sum(mass * position for mass, position in zip(masses, centers, strict=True)) / total_mass
    tensor = np.zeros((3, 3))
    for mass, position, dimensions, orientation in zip(masses, centers, dimensions_list, rotations, strict=True):
        offset = position - center
        diagonal = mass * (np.dot(dimensions, dimensions) - dimensions**2) / 12.0
        x, y, z, w = orientation
        rotation = np.array(
            (
                (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
                (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
                (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
            )
        )
        tensor += rotation @ np.diag(diagonal) @ rotation.T
        tensor += mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
    return total_mass, center, tensor


def _train_joint(
    stage,
    path,
    parent,
    child,
    *,
    parent_anchor=(0.0, 0.0, 0.0),
    child_anchor=(0.0, 0.0, 0.0),
    orientation=_IDENTITY_ROTATION,
    axis="Z",
    slide=False,
    limits=None,
    wheel_drive: tuple[float, float] | None = None,
    suspension_damping: float = 0.0,
):
    """Author matching joint frames and, for powered axles, a force drive."""
    from pxr import Gf, UsdPhysics

    schema = UsdPhysics.PrismaticJoint if slide else UsdPhysics.RevoluteJoint
    joint = schema.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([parent.GetPath()])
    joint.CreateBody1Rel().SetTargets([child.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*parent_anchor))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*child_anchor))
    joint.CreateLocalRot0Attr(Gf.Quatf(orientation[3], Gf.Vec3f(*orientation[:3])))
    joint.CreateAxisAttr(axis)
    joint.CreateCollisionEnabledAttr(False)
    if limits is not None:
        joint.CreateLowerLimitAttr(limits[0])
        joint.CreateUpperLimitAttr(limits[1])
    if wheel_drive is not None:
        effort, damping = wheel_drive
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(damping * math.pi / 180.0)
        drive.CreateMaxForceAttr(effort)
        drive.CreateTargetVelocityAttr(0.0)
    elif suspension_damping:
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear" if slide else "angular")
        drive.CreateTypeAttr("force")
        drive.CreateDampingAttr(suspension_damping * (1.0 if slide else math.pi / 180.0))
        drive.CreateTargetVelocityAttr(0.0)


def _ribbons(stage, parent, center, half_extents, palette):
    """Add attached gold straps and a tiny bow to a rigid gift payload."""
    x, y, z = center
    hx, hy, hz = half_extents
    _shape(stage, f"{parent}/RibbonX", "box", center, (2.0 * hx + 0.004, 0.014, 2.0 * hz + 0.005), palette["Gold"])
    _shape(stage, f"{parent}/RibbonY", "box", center, (0.014, 2.0 * hy + 0.004, 2.0 * hz + 0.005), palette["Gold"])
    for index, offset in enumerate((-0.012, 0.012)):
        _shape(
            stage,
            f"{parent}/Bow_{index}",
            "sphere",
            (x + offset, y, z + hz + 0.011),
            (0.018, 0.009, 0.008),
            palette["Gold"],
        )


def _spawn_carriage_suspension(
    stage,
    prim_path,
    name,
    phase,
    carrier,
    *,
    parade_traction: bool,
    passenger_deck: bool,
    mass_scale: float,
    mountain_route: bool = False,
    historic_engine: bool = False,
):
    """Give the carriage passive heave, pitch and roll about the rail centre."""
    position, rotation, yaw, bank, pivot, lift = _carriage_placement(phase)
    heave_orientation = yaw.as_quat()
    if mountain_route:
        from _christmas_track_guide import carriage_guide_names

        x_joint, y_joint, heading_joint = carriage_guide_names(name)
        along_x = _body(
            stage,
            f"{prim_path}/{name}_planar_x",
            0.008 * mass_scale,
            (0.0, 0.0, 0.0),
            (5.0e-6 * mass_scale,) * 3,
        )
        along_y = _body(
            stage,
            f"{prim_path}/{name}_planar_y",
            0.008 * mass_scale,
            (0.0, 0.0, 0.0),
            (5.0e-6 * mass_scale,) * 3,
        )
        heading = _body(
            stage,
            f"{prim_path}/{name}_heading_guide",
            0.008 * mass_scale,
            pivot,
            (5.0e-6 * mass_scale,) * 3,
            orientation=yaw.as_quat(),
        )
        _train_joint(stage, f"{prim_path}/{x_joint}", carrier, along_x, axis="X", slide=True)
        _train_joint(stage, f"{prim_path}/{y_joint}", along_x, along_y, axis="Y", slide=True)
        _train_joint(
            stage,
            f"{prim_path}/{heading_joint}",
            along_y,
            heading,
            parent_anchor=yaw.apply(pivot),
            child_anchor=pivot,
            orientation=yaw.as_quat(),
            axis="Z",
        )
        carrier = heading
        heave_orientation = _IDENTITY_ROTATION
    heave = _body(
        stage,
        f"{prim_path}/{name}_suspension",
        0.008 * mass_scale,
        (TRAIN_RADIUS, 0.0, 0.04),
        (5.0e-6 * mass_scale,) * 3,
        position=lift,
        orientation=yaw.as_quat(),
    )
    pitch = _body(
        stage,
        f"{prim_path}/{name}_pitch_hinge",
        0.008 * mass_scale,
        pivot,
        (5.0e-6 * mass_scale,) * 3,
        position=lift,
        orientation=yaw.as_quat(),
    )
    mass, center_of_mass, inertia = _carriage_mass_properties(
        name == "engine",
        parade_traction=parade_traction,
        passenger_deck=passenger_deck,
        mass_scale=mass_scale,
        include_plow=not mountain_route,
        historic_engine=historic_engine,
    )
    carriage = _body(
        stage,
        f"{prim_path}/{name}",
        mass,
        center_of_mass,
        inertia,
        position=position,
        orientation=rotation.as_quat(),
    )
    _train_joint(
        stage,
        f"{prim_path}/{name}_vertical",
        carrier,
        heave,
        parent_anchor=lift,
        orientation=heave_orientation,
        slide=True,
        limits=(-0.018, 0.24 if mountain_route else 0.070),
        suspension_damping=5.0 * math.sqrt(mass) if mountain_route else 0.0,
    )
    _train_joint(
        stage,
        f"{prim_path}/{name}_pitch",
        heave,
        pitch,
        parent_anchor=pivot,
        child_anchor=pivot,
        axis="X",
        limits=(-8.0, 8.0),
        suspension_damping=0.21 * math.sqrt(mass) if mountain_route else 0.0,
    )
    _train_joint(
        stage,
        f"{prim_path}/{name}_roll",
        pitch,
        carriage,
        parent_anchor=pivot,
        child_anchor=pivot,
        orientation=bank.as_quat(),
        axis="Y",
        limits=(-6.0, 6.0),
        suspension_damping=0.18 * math.sqrt(mass) if mountain_route else 0.0,
    )
    return carriage, position, rotation


def _spawn_lifting_plow(stage, path, engine, position, rotation):
    """Mount the four physical plow plates on a finite-travel vertical slide."""
    from pxr import UsdPhysics

    _, centers, dimensions, orientations = zip(*_HISTORIC_PLOW_SHAPES, strict=True)
    mass, center, inertia = _combine_box_masses(
        TRAIN_PLOW_MASSES, np.asarray(centers), 2.0 * np.asarray(dimensions), orientations
    )
    blade = _body(
        stage, f"{path}/engine_plow", mass, center, inertia, position=position, orientation=rotation.as_quat()
    )
    joint_path = f"{path}/{_PLOW_JOINT_NAME}"
    _train_joint(stage, joint_path, engine, blade, axis="Z", slide=True, limits=(0.0, _PLOW_LIFT_METRES + 0.005))
    drive = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(joint_path), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(_PLOW_LIFT_STIFFNESS)
    drive.CreateDampingAttr(_PLOW_LIFT_DAMPING)
    drive.CreateMaxForceAttr(_PLOW_LIFT_FORCE_LIMIT)
    return blade


def _spawn_wagon_wheelsets(stage, path, name, carriage, position, rotation, palette, material_path, mass_scale):
    """Mount both tapered wheels of a wagon on one passive axle at each end."""
    from _christmas_historic_steam import TRAIN_TREAD_HALF_WIDTH, _wheel_tread
    from _christmas_railway import TRACK_RAIL_RADII

    wheel_mass = 0.012 * mass_scale
    axle_mass = 0.008 * mass_scale
    axial = wheel_mass * TRAIN_WHEEL_RADIUS**2 + 0.5 * axle_mass * 0.007**2
    radial = (
        2.0 * wheel_mass * (3.0 * TRAIN_WHEEL_RADIUS**2 + (2.0 * TRAIN_TREAD_HALF_WIDTH) ** 2) / 12.0
        + 2.0 * wheel_mass * TRACK_HALF_GAUGE**2
        + axle_mass * (3.0 * 0.007**2 + (2.0 * TRACK_HALF_GAUGE) ** 2) / 12.0
    )
    axle_x = 0.5 * sum(math.sqrt(radius**2 - TRAIN_WHEELBASE_HALF**2) for radius in TRACK_RAIL_RADII)
    axle_z = TRAIN_LOCAL_ROLL_PIVOT[2] + TRAIN_WHEEL_RADIUS + 0.00035
    for end, y in (("front", TRAIN_WHEELBASE_HALF), ("back", -TRAIN_WHEELBASE_HALF)):
        axle_path = f"{path}/{name}_axle_{end}"
        local_position = (axle_x, y, axle_z)
        axle = _body(
            stage,
            axle_path,
            2.0 * wheel_mass + axle_mass,
            (0.0, 0.0, 0.0),
            (axial, radial, radial),
            position=position + rotation.apply(local_position),
            orientation=rotation.as_quat(),
        )
        _train_joint(stage, f"{axle_path}_spin", carriage, axle, parent_anchor=local_position, axis="X")
        _shape(stage, f"{axle_path}/Axle", "cylinder", (0.0, 0.0, 0.0), (0.007, 0.188), palette["Silver"], axis="X")
        for label, side in (("Inner", -1), ("Outer", 1)):
            center = (side * TRACK_HALF_GAUGE, 0.0, 0.0)
            _wheel_tread(
                stage,
                f"{axle_path}/{label}Tyre",
                center,
                side,
                palette["TreadSteel"],
                material_path,
                radius=TRAIN_WHEEL_RADIUS,
            )
            _shape(stage, f"{axle_path}/{label}Hub", "cylinder", center, (0.022, 0.027), palette["Green"], axis="X")
            for spoke in range(3):
                _shape(
                    stage,
                    f"{axle_path}/{label}Spoke_{spoke}",
                    "box",
                    center,
                    (0.027, 0.007, 0.071),
                    palette["WheelOxide"],
                    rotation=(60.0 * spoke, 0.0, 0.0),
                )


def _spawn_wheels(
    stage,
    prim_path,
    name,
    phase,
    carriage,
    position,
    rotation,
    palette,
    material_path,
    *,
    wheel_drive,
    mass_scale,
    steam_drive: bool = False,
    auxiliary_cylinder: bool = False,
    straight_axles: bool = False,
):
    """Author individually aligned wheel bearings and matched physical treads."""
    if straight_axles and name != "engine":
        _spawn_wagon_wheelsets(stage, prim_path, name, carriage, position, rotation, palette, material_path, mass_scale)
        return

    from _christmas_railway import TRACK_BANK_RAD, TRACK_RAIL_RADII, rail_surface_height
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils

    yaw = Rotation.from_rotvec((0.0, 0.0, phase))
    bank = Rotation.from_rotvec((0.0, -TRACK_BANK_RAD, 0.0))
    wheel_mass, width = 0.012 * mass_scale, 0.026
    axial = 0.5 * wheel_mass * TRAIN_WHEEL_RADIUS**2
    radial = wheel_mass * (3.0 * TRAIN_WHEEL_RADIUS**2 + width**2) / 12.0
    for side, rail_radius in zip(("inner", "outer"), TRACK_RAIL_RADII, strict=True):
        radius = rail_radius - TRAIN_WHEEL_RADIUS * math.sin(TRACK_BANK_RAD)
        for end, y in (("front", TRAIN_WHEELBASE_HALF), ("back", -TRAIN_WHEELBASE_HALF)):
            x = math.sqrt(radius**2 - y**2)
            toe_angle = math.atan2(y, x)
            tread_height = rail_surface_height(rail_radius, phase + toe_angle)
            z = tread_height + TRAIN_WHEEL_RADIUS * math.cos(TRACK_BANK_RAD) + 0.00035
            wheel_position = yaw.apply((x, y, z))
            # Follow each axle's actual XY station so the tread spins along
            # the rail tangent and the axle sits across its cross slope.
            toe = Rotation.from_rotvec((0.0, 0.0, 0.0 if straight_axles else toe_angle))
            wheel_rotation = yaw * toe * bank
            wheel_name = f"{name}_wheel_{side}_{end}"
            wheel = _body(
                stage,
                f"{prim_path}/{wheel_name}",
                wheel_mass,
                (0.0, 0.0, 0.0),
                (axial, radial, radial),
                position=wheel_position,
                orientation=wheel_rotation.as_quat(),
            )
            _train_joint(
                stage,
                f"{prim_path}/{wheel_name}_spin",
                carriage,
                wheel,
                parent_anchor=rotation.inv().apply(wheel_position - position),
                orientation=(rotation.inv() * wheel_rotation).as_quat(),
                axis="X",
                wheel_drive=wheel_drive,
            )
            wheel_path = str(wheel.GetPath())
            tread_path = f"{wheel_path}/Tyre"
            _shape(
                stage,
                tread_path,
                "cylinder",
                (0.0, 0.0, 0.0),
                (TRAIN_WHEEL_RADIUS, width),
                palette["Rubber"],
                axis="X",
                collision=True,
            )
            sim_utils.bind_physics_material(tread_path, material_path, stage=stage)
            sim_utils.apply_collision_properties(tread_path, [MujocoCollisionCfg(condim=6, priority=2)], stage=stage)
            _shape(stage, f"{wheel_path}/Hub", "cylinder", (0.0, 0.0, 0.0), (0.032, 0.027), palette["Green"], axis="X")
            for spoke in range(3):
                _shape(
                    stage,
                    f"{wheel_path}/Spoke_{spoke}",
                    "box",
                    (0.0, 0.0, 0.0),
                    (0.029, 0.007, 0.060),
                    palette["Gold"],
                    rotation=(60.0 * spoke, 0.0, 0.0),
                )
            _shape(
                stage,
                f"{wheel_path}/AxleCap",
                "cylinder",
                (0.0, 0.0, 0.0),
                (0.009, 0.031),
                palette["Gold"],
                axis="X",
            )
            if steam_drive:
                from _christmas_steam_drive import couple_rear_wheel, spawn_slider_crank

                if end == "front":
                    crank_mount = (
                        stage,
                        prim_path,
                        carriage,
                        wheel,
                        position,
                        rotation,
                        wheel_position,
                        wheel_rotation,
                        side,
                        palette,
                    )
                    spawn_slider_crank(*crank_mount)
                    if auxiliary_cylinder and side == "inner":
                        spawn_slider_crank(*crank_mount, auxiliary=True)
                else:
                    couple_rear_wheel(stage, prim_path, side)


def _spawn_drawbars(stage, path, carriages, palette):
    """Couple neighboring carriages with jointed drawbars that carry traction and braking."""
    from _christmas_historic_steam import _pin_closure
    from scipy.spatial.transform import Rotation

    rear_attachment = (TRAIN_RADIUS, -0.218, 0.124)
    front_attachment = (TRAIN_RADIUS, 0.218, 0.124)
    for index, ((lead, position, rotation), (follow, tail_position, tail_rotation)) in enumerate(
        zip(carriages[:-1], carriages[1:], strict=True)
    ):
        anchor = position + rotation.apply(rear_attachment)
        delta = tail_position + tail_rotation.apply(front_attachment) - anchor
        length = float(np.linalg.norm(delta))
        yaw = Rotation.from_rotvec((0.0, 0.0, math.atan2(-delta[0], delta[1])))
        pitch = Rotation.from_rotvec((math.atan2(delta[2], np.linalg.norm(delta[:2])), 0.0, 0.0))
        orient = yaw * pitch
        prefix = f"{path}/Drawbar_{index}"
        hinge = _body(
            stage, f"{prefix}_hinge", 0.003, (0.0, 0.0, 0.0), (1.0e-5,) * 3, position=anchor, orientation=yaw.as_quat()
        )
        rod = _body(
            stage, prefix, 0.008, (0.0, 0.5 * length, 0.0), (2.0e-5,) * 3, position=anchor, orientation=orient.as_quat()
        )
        _train_joint(
            stage,
            f"{prefix}_yaw",
            lead,
            hinge,
            parent_anchor=rear_attachment,
            orientation=(rotation.inv() * yaw).as_quat(),
            axis="Z",
        )
        _train_joint(stage, f"{prefix}_pitch", hinge, rod, orientation=pitch.as_quat(), axis="X")
        _pin_closure(stage, f"{prefix}_tail", rod, follow, (0.0, length, 0.0), front_attachment)
        _shape(
            stage,
            f"{prefix}/Shaft",
            "cylinder",
            (0.0, 0.5 * length, 0.0),
            (0.008, length),
            palette["Charcoal"],
            axis="Y",
        )


def spawn_train(
    prim_path,
    cfg,
    translation=None,
    orientation=None,
    *,
    parade_traction: bool = False,
    passenger_service: bool = False,
    steam_drive: bool = False,
    cylinder_cutaway: str | None = None,
    **kwargs,
):
    """Author the friction-driven locomotive, passive wagons, and plough."""
    from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.materials.physics_materials import spawn_physics_material_from_fragments
    from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    quaternion = orientation or (0.0, 0.0, 0.0, 1.0)
    root.AddOrientOp().Set(Gf.Quatf(quaternion[3], Gf.Vec3f(*quaternion[:3])))
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    root.GetPrim().AddAppliedSchema("NewtonArticulationRootAPI")
    root.GetPrim().CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    palette = _materials(stage, prim_path)
    anchor = _body(stage, f"{prim_path}/anchor", 0.05, (0.0, 0.0, 0.0), (1.0e-5,) * 3)
    fixed = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/anchor_fixed")
    fixed.CreateBody1Rel().SetTargets([anchor.GetPath()])
    carrier = anchor
    if not passenger_service:
        carrier = _body(stage, f"{prim_path}/drawbar_carrier", 0.01, (0.0, 0.0, 0.0), (1.0e-5,) * 3)
        _train_joint(stage, f"{prim_path}/train_orbit", anchor, carrier)
    tread_material_path = f"{prim_path}/Looks/TreadContact"
    spawn_physics_material_from_fragments(
        tread_material_path,
        [
            UsdPhysicsRigidBodyMaterialCfg(static_friction=0.92, dynamic_friction=0.88, restitution=0.0),
            NewtonMaterialCfg(torsional_friction=0.001, rolling_friction=0.00035),
        ],
        stage=stage,
    )
    wagon_tread_material_path = tread_material_path
    if passenger_service:
        wagon_tread_material_path = f"{prim_path}/Looks/WagonTreadContact"
        spawn_physics_material_from_fragments(
            wagon_tread_material_path,
            [
                UsdPhysicsRigidBodyMaterialCfg(static_friction=0.45, dynamic_friction=0.36, restitution=0.0),
                NewtonMaterialCfg(torsional_friction=0.001, rolling_friction=0.00035),
            ],
            stage=stage,
        )
    floor_material_path = f"{prim_path}/Looks/PassengerFloorContact"
    if passenger_service:
        spawn_physics_material_from_fragments(
            floor_material_path,
            [UsdPhysicsRigidBodyMaterialCfg(static_friction=0.94, dynamic_friction=0.84, restitution=0.0)],
            stage=stage,
        )

    wheel_drive = _PARADE_WHEEL_DRIVE if parade_traction else _STANDARD_WHEEL_DRIVE
    historic_steam = steam_drive and passenger_service
    section_wing = {"inner": 0, "outer": 1}.get(cylinder_cutaway) if historic_steam else None
    proxy_shapes = train_body_proxy_shapes(passenger_service, historic_engine=historic_steam)
    carriages = []
    for carriage_index, carriage_name in enumerate(proxy_shapes):
        phase = -carriage_index * _DRAWBAR_PHASE
        engine = carriage_name == "engine"
        passenger_deck = passenger_service and carriage_name == PASSENGER_WAGON
        # Divide the rear load between two lightweight freight wagons.
        mass_scale = 0.5 if passenger_service and not (engine or passenger_deck) else 1.0
        carriage, position, rotation = _spawn_carriage_suspension(
            stage,
            prim_path,
            carriage_name,
            phase,
            carrier,
            parade_traction=parade_traction,
            passenger_deck=passenger_deck,
            mass_scale=mass_scale,
            mountain_route=passenger_service,
            historic_engine=historic_steam and engine,
        )
        carriages.append((carriage, position, rotation))
        blade = (
            _spawn_lifting_plow(stage, prim_path, carriage, position, rotation)
            if engine and passenger_service
            else carriage
        )
        if engine and historic_steam:
            surfaces = ("TreadSteel",) * (len(proxy_shapes[carriage_name]) - len(TRAIN_PLOW_SHAPES)) + (
                "EngineGreen",
                "EngineGreen",
                "TreadSteel",
                "TreadSteel",
            )
        elif engine:
            surfaces = ("Charcoal", "Green", "Green", "Snow", "Charcoal", "Green", "Green", "Silver", "Silver")
        elif passenger_deck:
            surfaces = ("Timber", "Cranberry")
        else:
            large_gift = "Cranberry" if carriage_name == "gift_2" else "Green"
            small_gift = "Gold" if carriage_name == REAR_GIFT_WAGON else "Silver"
            surfaces = ("Charcoal", large_gift, small_gift)
        blade_start = len(proxy_shapes[carriage_name]) - len(TRAIN_PLOW_SHAPES)
        for index, ((kind, center, extent, orientation), surface) in enumerate(
            zip(proxy_shapes[carriage_name], surfaces, strict=True)
        ):
            is_blade = engine and index >= blade_start
            owner = blade if is_blade else carriage
            path = f"{owner.GetPath()}/Contact_{index}"
            shape = _shape(
                stage,
                path,
                kind,
                center,
                tuple(2.0 * value for value in extent) if kind == "box" else extent,
                palette[surface],
                orientation=orientation,
                collision=True,
            )
            # Section the near blade wing with the cylinder. Visibility is
            # independent of the cutter's physical contacts and slide joint.
            if engine and historic_steam and (not is_blade or (index - blade_start) % 2 == section_wing):
                shape.MakeInvisible()
            if passenger_deck and index == 0:
                sim_utils.bind_physics_material(path, floor_material_path, stage=stage)
            if not (passenger_deck or engine) and index:
                _ribbons(stage, f"{carriage.GetPath()}/GiftDecor_{index}", center, extent, palette)

        if passenger_deck:
            for side in (-1, 1):
                _shape(
                    stage,
                    f"{carriage.GetPath()}/EndTrim_{side + 1}",
                    "box",
                    (TRAIN_RADIUS, side * 0.198, PASSENGER_DECK_TOP + 0.003),
                    (0.216, 0.012, 0.006),
                    palette["Gold"],
                )

        if engine and historic_steam:
            from _christmas_historic_steam import spawn_historic_engine_shell, spawn_historic_running_gear

            spawn_historic_running_gear(
                stage,
                prim_path,
                carriage,
                position,
                rotation,
                palette,
                tread_material_path,
                cylinder_cutaway=cylinder_cutaway,
            )
            spawn_historic_engine_shell(stage, str(carriage.GetPath()), palette)
        else:
            _spawn_wheels(
                stage,
                prim_path,
                carriage_name,
                phase,
                carriage,
                position,
                rotation,
                palette,
                tread_material_path if engine else wagon_tread_material_path,
                wheel_drive=wheel_drive if engine and not steam_drive else None,
                mass_scale=mass_scale,
                steam_drive=steam_drive and engine,
                straight_axles=passenger_service,
            )

        if engine and not historic_steam:
            for side in (-1.0, 1.0):
                _shape(
                    stage,
                    f"{carriage.GetPath()}/CabWindow_{'inner' if side < 0 else 'outer'}",
                    "box",
                    (TRAIN_RADIUS + side * 0.091, -0.110, 0.265),
                    (0.003, 0.081, 0.077),
                    palette["Window"],
                )
                _shape(
                    stage,
                    f"{carriage.GetPath()}/BoilerStripe_{'inner' if side < 0 else 'outer'}",
                    "box",
                    (TRAIN_RADIUS + side * 0.064, 0.045, 0.200),
                    (0.004, 0.133, 0.011),
                    palette["Gold"],
                )
            _shape(
                stage,
                f"{carriage.GetPath()}/FrontWindow",
                "box",
                (TRAIN_RADIUS, -0.043, 0.265),
                (0.117, 0.003, 0.077),
                palette["Window"],
            )
            _shape(
                stage,
                f"{carriage.GetPath()}/Radiator",
                "cylinder",
                (TRAIN_RADIUS, 0.176, 0.190),
                (0.063, 0.008),
                palette["Charcoal"],
                axis="Y",
            )
            _shape(
                stage,
                f"{carriage.GetPath()}/LampRim",
                "cylinder",
                (TRAIN_RADIUS, 0.186, 0.215),
                (0.027, 0.017),
                palette["Gold"],
                axis="Y",
            )
            _shape(
                stage,
                f"{carriage.GetPath()}/Headlamp",
                "sphere",
                (TRAIN_RADIUS, 0.199, 0.215),
                (0.021, 0.014, 0.021),
                palette["Lamp"],
            )
            _shape(
                stage,
                f"{carriage.GetPath()}/ChimneyRim",
                "cylinder",
                (TRAIN_RADIUS, 0.130, 0.377),
                (0.033, 0.012),
                palette["Gold"],
            )
        if engine:
            for wing, (_, center, half, orientation) in enumerate(TRAIN_PLOW_SHAPES[:2]):
                yaw = math.pi / 4.0 * (1.0 if wing == 0 else -1.0)
                along = np.array((math.cos(yaw), math.sin(yaw), 0.0))
                normal = np.array((-math.sin(yaw), math.cos(yaw), 0.0))
                rim = _shape(
                    stage,
                    f"{blade.GetPath()}/PlowTopRim_{wing}",
                    "box",
                    (center[0], center[1], center[2] + half[2] + 0.003),
                    (2.0 * half[0], 0.008, 0.006),
                    palette["Gold"],
                    orientation=orientation,
                )
                if wing == section_wing:
                    rim.MakeInvisible()
                for rib, distance in enumerate((-0.043, 0.0, 0.043)):
                    rib_center = np.asarray(center) + distance * along + 0.011 * normal
                    brace = _shape(
                        stage,
                        f"{blade.GetPath()}/PlowRib_{wing}_{rib}",
                        "box",
                        tuple(rib_center),
                        (0.005, 0.005, 0.060),
                        palette["Gold"],
                    )
                    if wing == section_wing:
                        brace.MakeInvisible()
            for wing, side in enumerate((-1.0, 1.0)):
                bracket = _shape(
                    stage,
                    f"{carriage.GetPath()}/PlowBracket_{'inner' if side < 0 else 'outer'}",
                    "box",
                    (_PLOW_WING_CENTER + 0.010 + side * 0.050, 0.230, 0.106),
                    (0.012, 0.100, 0.015),
                    palette["Charcoal"],
                )
                if wing == section_wing:
                    bracket.MakeInvisible()
        for index, y in enumerate((-0.205, 0.205)):
            _shape(
                stage,
                f"{carriage.GetPath()}/BufferShaft_{index}",
                "cylinder",
                (TRAIN_RADIUS, math.copysign(0.177, y), 0.124),
                (0.009, 0.065),
                palette["Charcoal"],
                axis="Y",
            )
            _shape(
                stage,
                f"{carriage.GetPath()}/Buffer_{index}",
                "sphere",
                (TRAIN_RADIUS, y, 0.124),
                (0.032, 0.015, 0.018),
                palette["Gold"],
            )
            if not passenger_service and (
                (index == 0 and carriage_index < len(proxy_shapes) - 1) or (index == 1 and carriage_index > 0)
            ):
                # Two short drawbar parts overlap across the coupling so each
                # half moves with its carriage over the crest and through the bank.
                neighbor_yaw = math.copysign(_DRAWBAR_PHASE, y)
                sin_yaw, cos_yaw = math.sin(neighbor_yaw), math.cos(neighbor_yaw)
                separation_x = TRAIN_RADIUS * (cos_yaw - 1.0) + y * sin_yaw
                separation_y = TRAIN_RADIUS * sin_yaw - y * (cos_yaw + 1.0)
                _shape(
                    stage,
                    f"{carriage.GetPath()}/Drawbar_{index}",
                    "cylinder",
                    (TRAIN_RADIUS + 0.27 * separation_x, y + 0.27 * separation_y, 0.124),
                    (0.008, 0.54 * math.hypot(separation_x, separation_y)),
                    palette["Charcoal"],
                    axis="Y",
                    rotation=(0.0, 0.0, math.degrees(math.atan2(-separation_x, separation_y))),
                )
    if passenger_service:
        _spawn_drawbars(stage, prim_path, carriages, palette)
    _set_contact_offsets(stage, prim_path)
    return root.GetPrim()


def create_train_cfg(
    *,
    parade_traction: bool = False,
    passenger_service: bool = False,
    steam_drive: bool = False,
    cylinder_cutaway: str | None = None,
):
    """Return the wheel-driven railway with optional physical steam cylinders."""
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    effort, damping = _PARADE_WHEEL_DRIVE if parade_traction else _STANDARD_WHEEL_DRIVE
    spawn = partial(
        spawn_train,
        parade_traction=parade_traction,
        passenger_service=passenger_service,
        steam_drive=steam_drive,
        cylinder_cutaway=cylinder_cutaway,
    )
    if steam_drive:
        from _christmas_steam_drive import HISTORIC_PISTON_FORCE_LIMIT, PISTON_FORCE_LIMIT, PISTON_JOINT_NAMES

        actuators = {
            "steam_cylinders": ImplicitActuatorCfg(
                joint_names_expr=list(PISTON_JOINT_NAMES),
                stiffness=0.0,
                damping=0.0,
                joint_effort_limit=HISTORIC_PISTON_FORCE_LIMIT if passenger_service else PISTON_FORCE_LIMIT,
            ),
        }
    else:
        actuators = {
            "wheel_motors": ImplicitActuatorCfg(
                joint_names_expr=["engine_wheel_.*_spin"],
                stiffness=0.0,
                damping=damping,
                joint_effort_limit=effort,
                joint_velocity_limit=16.0,
            ),
        }
    if passenger_service:
        from _christmas_track_guide import track_guide_actuators

        actuators.update(track_guide_actuators())
        actuators["plow_lift"] = ImplicitActuatorCfg(
            joint_names_expr=[_PLOW_JOINT_NAME],
            stiffness=_PLOW_LIFT_STIFFNESS,
            damping=_PLOW_LIFT_DAMPING,
            joint_effort_limit=_PLOW_LIFT_FORCE_LIMIT,
        )
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Train",
        spawn=SpawnerCfg(func=spawn),
        init_state=ArticulationCfg.InitialStateCfg(pos=TRAIN_CENTER, joint_pos={".*": 0.0}),
        actuators=actuators,
    )


def _fixed_scenery_body(stage, path):
    """Weld a physical scenery body to the world for snow proxy coupling."""
    from pxr import UsdPhysics

    body = _body(stage, path, 5.0, (0.0, 0.0, 0.0), (1.5, 1.5, 3.0))
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{path}Anchor")
    anchor.CreateBody1Rel().SetTargets([body.GetPath()])


def add_train_scenery(
    stage, parent=TRAIN_SCENERY_PATH, *, passenger_service: bool = False, simplify_colliders: bool = False
):
    """Build the track, station, fir, and surrounding railway scenery."""
    from _christmas_railway import add_banked_track
    from _christmas_railway_scenery import add_railway_scenery

    from pxr import Gf, UsdGeom, UsdLux

    UsdGeom.Xform.Define(stage, parent)
    palette = _materials(stage, parent)
    cx, cy, _ = TRAIN_CENTER
    add_banked_track(
        stage,
        f"{parent}/Track",
        palette,
        fixed_body=_fixed_scenery_body,
        shape=_shape,
        mountain_route=passenger_service,
        simplify_colliders=simplify_colliders,
    )
    _fixed_scenery_body(stage, f"{parent}/Station")
    # Taper both ends outside the passenger landing area for the footplate
    # sweep. Thin boarding planks on piers clear the lower outside cylinders.
    approach_clearance = (0.447, 0.234, 0.056, 0.006, 0.0, 0.009, 0.066, 0.180, 0.245)
    plank_thickness = 0.008 if passenger_service else 0.048
    for index in range(9):
        offset = -0.496 + index * 0.124
        board_y, top, depth = TRAIN_STATION_Y, 0.055, 0.42
        if passenger_service:
            # The end of each plank follows the rocker's swept clearance.
            # Sample the inward, closest-to-track edge to keep the whole plank clear.
            radius_x = max(0.0, abs(offset) - 0.062)
            north_y = cy - math.sqrt(_PASSENGER_PLATFORM_RADIUS**2 - radius_x**2) - approach_clearance[index]
            south_y = TRAIN_STATION_Y - 0.21
            board_y, top, depth = 0.5 * (north_y + south_y), PASSENGER_PLATFORM_TOP, north_y - south_y
        _shape(
            stage,
            f"{parent}/Station/Board_{index}",
            "box",
            (cx + offset, board_y, top - 0.5 * plank_thickness),
            (0.123 if passenger_service else 0.119, depth, plank_thickness),
            palette["Timber"],
            collision=True,
        )
    for index, x in enumerate((cx - 0.44, cx + 0.44)):
        _shape(
            stage,
            f"{parent}/Station/Post_{index}",
            "cylinder",
            (x, TRAIN_STATION_Y + 0.13, 0.32),
            (0.026, 0.56),
            palette["Charcoal"],
            collision=True,
        )
        _shape(
            stage,
            f"{parent}/Station/Lantern_{index}",
            "sphere",
            (x, TRAIN_STATION_Y + 0.05, 0.47),
            (0.033, 0.033, 0.052),
            palette["Lamp"],
        )
        if passenger_service:
            lantern = UsdLux.SphereLight.Define(stage, f"{parent}/Station/LanternLight_{index}")
            lantern.CreateRadiusAttr(0.025)
            lantern.CreateColorAttr(Gf.Vec3f(1.0, 0.67, 0.38))
            lantern.CreateIntensityAttr(32.0)
            lantern.CreateNormalizeAttr(True)
            UsdGeom.Xformable(lantern).AddTranslateOp().Set(Gf.Vec3d(x, TRAIN_STATION_Y + 0.05, 0.42))
    _shape(
        stage,
        f"{parent}/Station/Roof",
        "box",
        (cx, TRAIN_STATION_Y, 0.62),
        (1.13, 0.48, 0.055),
        palette["Green"],
        collision=True,
    )
    _shape(
        stage, f"{parent}/Station/RoofSnow", "box", (cx, TRAIN_STATION_Y, 0.653), (1.15, 0.49, 0.022), palette["Snow"]
    )
    _shape(
        stage,
        f"{parent}/Station/Bench",
        "box",
        (cx, TRAIN_STATION_Y - 0.14, 0.218) if passenger_service else (cx, TRAIN_STATION_Y + 0.12, 0.12),
        (0.58, 0.11, 0.045),
        palette["Green"],
        collision=True,
    )
    # Keep the central tree below the train's far-arc cloth exhibit in the
    # southern showcase view. Child points remain authored in world units.
    fir_scale = 0.65
    fir = UsdGeom.Xform.Define(stage, f"{parent}/Fir")
    fir.AddTranslateOp().Set(Gf.Vec3d(cx * (1.0 - fir_scale), cy * (1.0 - fir_scale), 0.0))
    fir.AddScaleOp().Set(Gf.Vec3f(fir_scale))
    trunk = f"{parent}/FirTrunk"
    _fixed_scenery_body(stage, trunk)
    _shape(
        stage,
        f"{trunk}/Wood",
        "cylinder",
        (cx, cy, fir_scale * 0.13),
        (fir_scale * 0.033, fir_scale * 0.26),
        palette["Timber"],
        collision=True,
    )
    for index, (z, radius, height) in enumerate(((0.29, 0.27, 0.34), (0.46, 0.22, 0.31), (0.62, 0.16, 0.28))):
        _shape(stage, f"{parent}/Fir/Bough_{index}", "cone", (cx, cy, z), (radius, height), palette["Fir"])
        _shape(
            stage,
            f"{parent}/Fir/Snow_{index}",
            "cone",
            (cx, cy, z + 0.046),
            (radius * 0.88, height * 0.84),
            palette["Snow"],
        )
        for light in range(7):
            angle = light * math.tau / 7.0 + index
            _shape(
                stage,
                f"{parent}/Fir/Light_{index}_{light}",
                "sphere",
                (cx + radius * 0.74 * math.cos(angle), cy + radius * 0.74 * math.sin(angle), z - 0.07),
                (0.013, 0.013, 0.013),
                palette["Lamp"],
            )
    _shape(stage, f"{parent}/Fir/Topper", "sphere", (cx, cy, 0.79), (0.031, 0.031, 0.042), palette["Gold"])
    add_railway_scenery(stage, f"{parent}/Landscape", palette, passenger_service=passenger_service)
    _set_contact_offsets(stage, parent)


def train_route_progress(train) -> tuple[float, float]:
    """Measure the leading engine's route azimuth and linear speed."""
    if "train_orbit" in train.joint_names:
        index = train.joint_names.index("train_orbit")
        return float(train.data.joint_pos.torch[0, index]), TRAIN_RADIUS * float(train.data.joint_vel.torch[0, index])

    from _christmas_track_guide import measured_rail_progress

    ids, _ = train.find_joints(("engine_track_x", "engine_track_y"), preserve_order=True)
    position = np.array((TRAIN_CENTER[0] + TRAIN_RADIUS, TRAIN_CENTER[1]))
    position += train.data.joint_pos.torch[0, ids].detach().cpu().numpy()
    velocity = train.data.joint_vel.torch[0, ids].detach().cpu().numpy()
    return measured_rail_progress(position, velocity)


class TrainAnimation:
    """Set the locomotive governor demand and station stop."""

    def __init__(self, scene, *, station_stop: bool = False, complete_lap: bool = False):
        from _christmas_historic_steam import DRIVING_AXLE_JOINT, DRIVING_WHEEL_RADIUS
        from _christmas_railway import TRACK_RAIL_RADII, track_distance
        from _christmas_steam_drive import CRANK_JOINT_NAMES, PISTON_JOINT_NAMES, SteamCylinderDrive

        self._train = scene["train"]
        if complete_lap and not station_stop:
            raise ValueError("The full railway lap requires the passenger station.")
        self._stop_angle = TRAIN_STATION_STOP_ANGLE if station_stop else None
        self._complete_lap = complete_lap
        self._plow_ids = (
            self._train.find_joints(_PLOW_JOINT_NAME)[0] if _PLOW_JOINT_NAME in self._train.joint_names else []
        )
        self._next_station_check = 0.0
        self._cruise_speed = TRAIN_ANGULAR_SPEED
        self._angle = train_route_progress(self._train)[0] if complete_lap else 0.0
        self._departure_angle = self._angle
        self._wrapped_angle = self._angle
        self._speed = 0.0
        self._time = 0.0
        self._lap_length = float(track_distance(math.tau, mountain_route=True)) if complete_lap else 0.0
        if station_stop:
            self._station_m = float(track_distance(TRAIN_STATION_STOP_ANGLE - 0.018, mountain_route=True))
            if complete_lap:
                departure_m = float(track_distance(self._angle, mountain_route=True))
                # The forward creep must reach the berth under rolling resistance.
                self._station_m = max(self._station_m, departure_m + 0.025)
            self._station_m += self._lap_length
            self._forest_start_m = float(track_distance(1.04, mountain_route=True))
            self._return_start_m = float(track_distance(3.61, mountain_route=True))
            from _christmas_railway import _LEVEL_CROSSING_ANGLE

            self._crossing_m = float(track_distance(_LEVEL_CROSSING_ANGLE, mountain_route=True))
            self._mechanism_start_m = float(track_distance(0.72, mountain_route=True))
            self._mechanism_end_m = float(track_distance(1.95, mountain_route=True))
            self._descent_start_m = float(track_distance(3.46, mountain_route=True))
            self._descent_end_m = float(track_distance(3.92, mountain_route=True))
        self.steam_drive = None
        if all(name in self._train.joint_names for name in PISTON_JOINT_NAMES):
            drive = _PARADE_WHEEL_DRIVE if station_stop else _STANDARD_WHEEL_DRIVE
            self.steam_drive = SteamCylinderDrive(
                self._train, *drive, plow_reserve=bool(self._plow_ids), loaded_route_reserve=complete_lap
            )
            measured_axles = (
                (DRIVING_AXLE_JOINT,) if DRIVING_AXLE_JOINT in self._train.joint_names else CRANK_JOINT_NAMES
            )
            self._wheel_ids, wheel_names = self._train.find_joints(measured_axles, preserve_order=True)
        else:
            self._wheel_ids, wheel_names = self._train.find_joints("engine_wheel_.*_spin")
        self._wheel_velocity = self._train.data.default_joint_pos.torch[:, self._wheel_ids].clone().zero_()
        self._wheel_ratios = self._wheel_velocity.clone()
        self._lift = self._wheel_velocity.new_zeros((self._wheel_velocity.shape[0], len(self._plow_ids)))
        for index, name in enumerate(wheel_names):
            if name == DRIVING_AXLE_JOINT:
                self._wheel_ratios[:, index] = -TRAIN_RADIUS / DRIVING_WHEEL_RADIUS
            else:
                radius = TRACK_RAIL_RADII[0 if "_inner_" in name else 1]
                self._wheel_ratios[:, index] = -radius / TRAIN_WHEEL_RADIUS

    @property
    def route_angle(self) -> float:
        """Measure the current azimuth, including the completed loop turn."""
        return self.measure_route_progress()[0]

    def measure_route_progress(self) -> tuple[float, float]:
        """Read the current train pose without waiting for the next governor update."""
        angle, speed = train_route_progress(self._train)
        if self._complete_lap:
            angle = self._angle + math.remainder(angle - self._wrapped_angle, math.tau)
        return angle, speed

    def is_berthed(self) -> bool:
        """Check alignment and speed after returning to the departure berth."""
        angle, speed = self.measure_route_progress()
        arrival = TRAIN_STATION_STOP_ANGLE + math.tau
        return angle >= self._departure_angle + math.tau - 0.002 and abs(angle - arrival) < 0.04 and abs(speed) < 0.018

    def lap_diagnostics(self) -> dict:
        """Report unwrapped physical progress relative to the initial berth."""
        from _christmas_railway import track_distance

        angle, speed = self.measure_route_progress()
        start, current = track_distance(np.asarray((self._departure_angle, angle)), mountain_route=True)
        return {
            "angle_rad": angle,
            "travel_since_start_m": float(current - start),
            "speed_m_s": speed,
            "completed_turns": (angle - self._departure_angle) / math.tau,
            "berthed": self.is_berthed(),
        }

    def update(self, time: float) -> None:
        """Set the governor in metres per second along the railway."""
        from _christmas_railway import track_curvature, track_distance

        fraction = min(1.0, max(0.0, time / TRAIN_STARTUP_SECONDS))
        if self._stop_angle is not None and time >= self._next_station_check:
            self._next_station_check = time + 0.08
            angle, _ = train_route_progress(self._train)
            if self._complete_lap:
                self._angle += math.remainder(angle - self._wrapped_angle, math.tau)
                self._wrapped_angle = angle
            else:
                self._angle = angle
            distance = float(track_distance(self._angle, mountain_route=True))
            remaining = self._station_m - distance
            if self._complete_lap:
                lap_distance = distance - self._lap_length
                launch_speed, forest_speed, return_speed = _LOOP_LAUNCH_SPEED, _LOOP_FOREST_SPEED, _LOOP_RETURN_SPEED
            else:
                lap_distance = distance
                launch_speed, forest_speed, return_speed = _PARADE_LAUNCH_SPEED, _FOREST_SPEED, _STATION_APPROACH_SPEED
            forest = float(np.clip((lap_distance - self._forest_start_m) / 1.2, 0.0, 1.0))
            approach = float(np.clip((lap_distance - self._return_start_m) / 2.1, 0.0, 1.0))
            cruise = launch_speed + (forest_speed - launch_speed) * forest**2 * (3.0 - 2.0 * forest)
            cruise += (return_speed - cruise) * approach**2 * (3.0 - 2.0 * approach)
            lateral_acceleration = _LOOP_LATERAL_ACCELERATION if self._complete_lap else 0.48
            lateral_limit = math.sqrt(
                lateral_acceleration / max(0.01, abs(float(track_curvature(angle, mountain_route=True))))
            )
            if self._complete_lap:
                crossing_distance = abs(lap_distance - self._crossing_m)
                crossing_limit = math.sqrt(0.62**2 + 0.7 * max(0.0, crossing_distance - 0.75))
                detail_distance = max(self._mechanism_start_m - lap_distance, lap_distance - self._mechanism_end_m, 0.0)
                detail_limit = math.sqrt(0.68**2 + 0.7 * detail_distance)
                # Brake before the descending curve so the front flange carries a smaller lateral load.
                descent_distance = max(self._descent_start_m - lap_distance, lap_distance - self._descent_end_m, 0.0)
                descent_limit = math.sqrt(0.65**2 + 0.7 * descent_distance)
                cruise = min(cruise, crossing_limit, detail_limit, descent_limit)
            if remaining > 0.08:
                speed_limit = math.sqrt(2.0 * _APPROACH_ACCELERATION * remaining)
                self._cruise_speed = min(cruise, lateral_limit, speed_limit) / TRAIN_RADIUS
            else:
                # The cylinders hold against rail traction during unloading.
                parking_speed = np.clip(3.0 * remaining, -0.13, 0.24)
                if self._complete_lap and remaining > 0.0:
                    # Keep steam admission high enough to roll through the final curve at creep speed.
                    parking_speed = min(8.0 * remaining, 0.205)
                self._cruise_speed = float(parking_speed) / TRAIN_RADIUS
        speed = self._cruise_speed * 0.5 * (1.0 - math.cos(math.pi * fraction))
        if self._complete_lap:
            # Smooth the governor between observations. Cylinders and rail
            # traction still determine the achieved speed and braking distance.
            elapsed = max(0.0, time - self._time)
            self._speed += (speed - self._speed) * -math.expm1(-elapsed / 0.12)
            speed = self._speed
            self._time = time
        self._wheel_velocity.copy_(self._wheel_ratios).mul_(speed)
        phase = self._angle - math.tau if self._complete_lap else self._angle
        if self.steam_drive is not None:
            self.steam_drive.update(time, self._wheel_velocity, route_angle=phase)
        else:
            self._train.set_joint_velocity_target(self._wheel_velocity, joint_ids=self._wheel_ids)
        if self._plow_ids:
            # The lowered blade clears the snow drifts before it rises for the
            # tighter mountain curve. The slide moves with the suspension.
            lift_phase = float(np.clip((phase - 0.85) / 0.16, 0.0, 1.0))
            if self._complete_lap and phase < 0.0:
                # Leave the platform with the blade raised, then ease it down
                # before the snow at the other end of the approach.
                lift_phase = float(np.clip((-phase - 0.31) / 0.42, 0.0, 1.0))
            self._lift.fill_(_PLOW_LIFT_METRES * lift_phase**2 * (3.0 - 2.0 * lift_phase))
            self._train.set_joint_position_target(self._lift, joint_ids=self._plow_ids)


def train_diagnostics(scene):
    """Read native guide travel and wheel speed at capture cadence."""
    from _christmas_historic_steam import DRIVING_WHEEL_RADIUS
    from _christmas_railway import TRACK_RAIL_RADII, track_curvature, track_distance, track_speed_per_radian

    train = scene["train"]
    q = train.data.joint_pos.torch[0].detach().cpu().numpy()
    qd = train.data.joint_vel.torch[0].detach().cpu().numpy()
    orbit, speed = train_route_progress(train)
    carriage_names = TRAIN_CARRIAGES + ((REAR_GIFT_WAGON,) if REAR_GIFT_WAGON in train.body_names else ())
    body_ids, _ = train.find_bodies(list(carriage_names), preserve_order=True)
    centers = train.data.body_com_pos_w.torch[0, body_ids].detach().cpu().numpy()
    wheel_speed = {name: float(qd[index]) for index, name in enumerate(train.joint_names) if name.endswith("_spin")}
    mountain_route = "engine_track_x" in train.joint_names
    orbit_speed = speed / float(track_speed_per_radian(orbit, mountain_route=mountain_route))
    travel = float(track_distance(orbit, mountain_route=mountain_route))
    if mountain_route:
        from _christmas_railway import track_xy
        from _christmas_track_guide import measured_rail_progress

        guide_ids, _ = train.find_joints(
            [f"{name}_track_{axis}" for name in carriage_names for axis in "xy"], preserve_order=True
        )
        phases = -np.arange(len(carriage_names)) * _DRAWBAR_PHASE
        positions = track_xy(phases, mountain_route=True) + q[guide_ids].reshape(-1, 2)
        rates = qd[guide_ids].reshape(-1, 2)
        progress = [
            measured_rail_progress(position, velocity) for position, velocity in zip(positions, rates, strict=True)
        ]
        angles = dict(zip(carriage_names, (angle for angle, _ in progress), strict=True))
        carriage_speeds = dict(zip(carriage_names, (velocity for _, velocity in progress), strict=True))
    else:
        angles = {name: orbit - index * _DRAWBAR_PHASE for index, name in enumerate(carriage_names)}
        carriage_speeds = dict.fromkeys(carriage_names, speed)
    carriage_curvatures = {
        name: float(track_curvature(angle, mountain_route=mountain_route)) for name, angle in angles.items()
    }
    slip = {}
    for name, spin in wheel_speed.items():
        if "_axle_" in name:
            carriage = name.split("_axle_", 1)[0]
            radius = DRIVING_WHEEL_RADIUS if carriage == "engine" else TRAIN_WHEEL_RADIUS
            slip[name] = -radius * spin - carriage_speeds[carriage]
        else:
            carriage = name.split("_wheel_")[0]
            rail_offset = TRACK_RAIL_RADII[0 if "_inner_" in name else 1] - TRACK_RADIUS
            tread_speed = carriage_speeds[carriage] * (1.0 + rail_offset * carriage_curvatures[carriage])
            slip[name] = -TRAIN_WHEEL_RADIUS * spin - tread_speed
    return {
        "model": (
            "friction_driven_wheel_rail_contacts_with_lateral_and_steering_guidance"
            if mountain_route
            else "friction_driven_wheel_rail_contacts_with_passive_circular_guidance"
        ),
        "orbit_angle_rad": angles,
        "guide_travel_rad": dict.fromkeys(carriage_names, orbit),
        "guide_speed_rad_s": dict.fromkeys(carriage_names, orbit_speed),
        "guide_speed_m_s": speed,
        "carriage_com_positions_w": dict(zip(carriage_names, centers.tolist(), strict=True)),
        "minimum_measured_travel_m": travel,
        "minimum_completed_laps": travel / float(track_distance(math.tau, mountain_route=mountain_route)),
        "carriage_heave_m": {
            name: float(q[index]) for index, name in enumerate(train.joint_names) if name.endswith("_vertical")
        },
        "carriage_roll_from_bank_rad": {
            name: float(q[index]) for index, name in enumerate(train.joint_names) if name.endswith("_roll")
        },
        "carriage_pitch_rad": {
            name: float(q[index]) for index, name in enumerate(train.joint_names) if name.endswith("_pitch")
        },
        "wheel_speed_rad_s": wheel_speed,
        "plow_lift_m": (
            float(q[train.joint_names.index(_PLOW_JOINT_NAME)]) if _PLOW_JOINT_NAME in train.joint_names else None
        ),
        # Positive means the tread spins faster than the rail moves below it.
        # This estimate is independent of contact availability or measured load.
        "wheel_slip_estimate_m_s": slip,
        "state_finite": bool(np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(centers).all()),
    }
