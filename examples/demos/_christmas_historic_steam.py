# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Outside-cylinder, four-coupled running gear for the festival locomotive."""

from __future__ import annotations

import math

import numpy as np
from _christmas_railway import TRACK_HALF_GAUGE, TRACK_RADIUS, TRACK_RAIL_RADII

DRIVING_WHEEL_RADIUS = 0.064
DRIVING_AXLE_HALF_BASE = 0.124
DRIVING_AXLE_JOINT = "engine_axle_back_spin"
HISTORIC_CRANK_RADIUS = 0.033
HISTORIC_MAIN_ROD_LENGTH = 0.247
HISTORIC_PISTON_RADIUS = 0.024
CRANK_QUARTERS = (0.0, math.pi / 2)
HISTORIC_CHIMNEY_RIM_CENTER = (TRACK_RADIUS, 0.171, 0.474)
HISTORIC_CHIMNEY_RIM_THICKNESS = 0.013

TRAIN_TREAD_HALF_WIDTH = 0.016
TRAIN_TREAD_CONICITY = 1.0 / 20.0
TRAIN_FLANGE_PROFILE = ((0.0150, 0.0006), (0.0164, 0.0044), (0.0190, 0.0044), (0.0225, 0.0006))
_CYLINDER_Y = 0.234
_CYLINDER_LENGTH = 0.095
_CYLINDER_SHELL_RADIUS = 0.029
_CYLINDER_BORE_RADIUS = 0.025
_CYLINDER_COVER_THICKNESS = 0.006
_PISTON_THICKNESS = 0.009
_PISTON_ROD_LENGTH = 0.111
_PISTON_ROD_RADIUS = 0.0055
_GLAND_BORE_RADIUS = 0.0063
_GLAND_LENGTH = 0.006
_CROSSHEAD_LENGTH = 0.026
_SLIDE_BAR_HALF_WIDTH = 0.0045
_SLIDE_BAR_OFFSET = 0.015
_MAIN_ROD_WIDTH = 0.009
_COUPLING_ROD_WIDTH = 0.008
_CYLINDER_SIDE = TRACK_HALF_GAUGE + 0.031
_SIDE_ROD_SIDE = TRACK_HALF_GAUGE + 0.022
_FOOTPLATE_Z = 0.157
_FOOTPLATE_WIDTH = 0.216
_AXLE_Z = 0.039 + DRIVING_WHEEL_RADIUS + 0.00035

# This chassis-local envelope supplies native train colliders. The frame,
# cab openings and smokebox have separate render meshes.
HISTORIC_ENGINE_CONTACTS = (
    ("box", (TRACK_RADIUS, 0.0, _FOOTPLATE_Z), (0.5 * _FOOTPLATE_WIDTH, 0.225, 0.018), (0.0, 0.0, 0.0, 1.0)),
    ("box", (TRACK_RADIUS, -0.144, 0.289), (0.104, 0.089, 0.112), (0.0, 0.0, 0.0, 1.0)),
    ("capsule", (TRACK_RADIUS, 0.041, 0.253), (0.083, 0.083), (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))),
    ("box", (TRACK_RADIUS, -0.141, 0.414), (0.119, 0.099, 0.015), (0.0, 0.0, 0.0, 1.0)),
    ("capsule", (TRACK_RADIUS, 0.171, 0.411), (0.025, 0.048), (0.0, 0.0, 0.0, 1.0)),
    (
        "capsule",
        (TRACK_RADIUS - _CYLINDER_SIDE, _CYLINDER_Y, _AXLE_Z),
        (0.030, 0.019),
        (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
    ),
    (
        "capsule",
        (TRACK_RADIUS + _CYLINDER_SIDE, _CYLINDER_Y, _AXLE_Z),
        (0.030, 0.019),
        (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
    ),
)


def _rolling_surface(stage, path, center, axial, radii, bore, surface):
    """Author a closed rolling collider and the matching open steel ring."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    angles = np.arange(48) * (math.tau / 48)
    count = len(angles)
    radial = np.column_stack((np.zeros(count), np.cos(angles), np.sin(angles)))
    centers = np.asarray(center) + np.column_stack((axial, np.zeros((len(axial), 2))))
    outside = centers[:, None, :] + radii[:, None, None] * radial
    last = (len(axial) - 1) * count
    faces = [
        (ring + index, ring + (index + 1) % count, ring + (index + 1) % count + count, ring + index + count)
        for ring in range(0, last, count)
        for index in range(count)
    ]
    caps = [tuple(range(count - 1, -1, -1)), tuple(range(last, last + count))]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(outside.reshape(-1, 3).tolist())
    mesh.CreateFaceVertexCountsAttr([4] * len(faces) + [count, count])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces + caps for index in face])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdGeom.Tokens.none)
    mesh.MakeInvisible()
    ring = UsdGeom.Mesh.Define(stage, f"{path}Rim")
    inside = centers[[0, -1], None, :] + bore * radial
    ring.CreatePointsAttr(np.concatenate((outside, inside)).reshape(-1, 3).tolist())
    first_inside = last + count
    last_inside = first_inside + count
    for index in range(count):
        next_index = (index + 1) % count
        faces.extend(
            (
                (index, first_inside + index, first_inside + next_index, next_index),
                (last + index, last + next_index, last_inside + next_index, last_inside + index),
                (first_inside + index, last_inside + index, last_inside + next_index, first_inside + next_index),
            )
        )
    ring.CreateFaceVertexCountsAttr([4] * len(faces))
    ring.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    ring.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    ring.CreateDisplayColorAttr([Gf.Vec3f(*surface[1])])
    UsdShade.MaterialBindingAPI.Apply(ring.GetPrim()).Bind(surface[0])


def _wheel_tread(stage, path, center, side, surface, material_path, *, radius=DRIVING_WHEEL_RADIUS):
    """Fit one solid-axle wheel with a 1:20 tapered tread and sloped guide flange."""
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg
    from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg, spawn_physics_material

    axial = np.array((-TRAIN_TREAD_HALF_WIDTH, TRAIN_TREAD_HALF_WIDTH))
    radii = radius - side * TRAIN_TREAD_CONICITY * axial
    _rolling_surface(stage, path, center, axial, radii, radius - 0.014, surface)

    flange_path = f"{path}Flange"
    flange = np.array(TRAIN_FLANGE_PROFILE) * (-side, 1.0)
    flange = flange[np.argsort(flange[:, 0])]
    _rolling_surface(stage, flange_path, center, flange[:, 0], radius + flange[:, 1], radius - 0.006, surface)
    # Gauge-face lubrication reduces flange climb while the rail crown keeps its traction.
    flange_material = f"{material_path.rsplit('/', 1)[0]}/FlangeContact"
    if not stage.GetPrimAtPath(flange_material):
        spawn_physics_material(
            flange_material,
            [
                UsdPhysicsRigidBodyMaterialCfg(static_friction=0.14, dynamic_friction=0.12, restitution=0.0),
                NewtonMaterialCfg(torsional_friction=0.00015, rolling_friction=0.0001),
            ],
            stage=stage,
        )
    for shape_path, contact in ((path, material_path), (flange_path, flange_material)):
        sim_utils.bind_physics_material(shape_path, contact, stage=stage)
        sim_utils.apply_collision_properties(shape_path, [MujocoCollisionCfg(condim=6, priority=2)], stage=stage)


def _pin_closure(stage, path, body, other, body_anchor, other_anchor):
    """Close one native pin loop with coincident body-local anchors."""
    from pxr import Gf, Sdf, UsdPhysics

    joint = UsdPhysics.SphericalJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([body.GetPath()])
    joint.CreateBody1Rel().SetTargets([other.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*body_anchor))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*other_anchor))
    joint.CreateExcludeFromArticulationAttr().Set(True)
    joint.CreateCollisionEnabledAttr().Set(False)
    joint.GetPrim().AddAppliedSchema("MjcEqualityConnectAPI")
    joint.GetPrim().CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.008, 1.0])
    joint.GetPrim().CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set([0.97, 0.99, 0.001, 0.5, 2.0])


def _ring_mesh(stage, path, center, length, radius, bore, axis, surface, *, half=0, machined=None):
    """Author a hollow casting or a half casting closed at its section faces."""
    from pxr import Gf, UsdGeom, UsdShade

    count = 24 if half else 48
    span = math.pi if half else math.tau
    start = -math.pi / 2 if half >= 0 else math.pi / 2
    angles = start + np.arange(count + bool(half)) * (span / count)
    radial = np.column_stack((np.cos(angles), np.zeros_like(angles), np.sin(angles)))
    ring_count = len(angles)
    direction = np.array((0.0, 1.0, 0.0))
    # A half opens toward its missing partner. Keep both end faces closed so
    # the section can be lit and shaded as a piece of solid metal.
    points = np.concatenate(
        tuple(r * radial + y * direction for r in (radius, bore) for y in (-length / 2, length / 2))
    )
    faces, normals, cut_faces = [], [], []
    for i in range(count):
        j = (i + 1) % ring_count
        outer = (i, i + ring_count, j + ring_count, j)
        inner = tuple(index + 2 * ring_count for index in reversed(outer))
        low = (i, j, j + 2 * ring_count, i + 2 * ring_count)
        high = tuple(index + ring_count for index in reversed(low))
        cut_faces.extend((len(faces) + 1, len(faces) + 2, len(faces) + 3))
        faces.extend((outer, inner, low, high))
        normals.extend((radial[i], radial[i], radial[j], radial[j]))
        normals.extend((-radial[j], -radial[j], -radial[i], -radial[i]))
        normals.extend((-direction,) * 4 + (direction,) * 4)
    if half:
        first = (0, 2 * ring_count, 3 * ring_count, ring_count)
        last = tuple(index + ring_count - 1 for index in reversed(first))
        faces.extend((first, last))
        cut_faces.extend((len(faces) - 2, len(faces) - 1))
        normals.extend(((-float(half), 0.0, 0.0),) * 8)

    normals = np.asarray(normals)
    if axis == "Z":
        points = points[:, (0, 2, 1)] * (1.0, -1.0, 1.0)
        normals = normals[:, (0, 2, 1)] * (1.0, -1.0, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.AddTranslateOp().Set(Gf.Vec3d(*center))
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateNormalsAttr([Gf.Vec3f(*normal) for normal in normals])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*surface[1])])
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(surface[0])
    if machined is not None:
        subset = binding.CreateMaterialBindSubset("MachinedSurfaces", cut_faces)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(machined[0])
    return mesh


def _spawn_cylinder(stage, path, x, side, palette, cutaway):
    """Make the rear cover and packing gland concentric with the piston rod."""
    from _christmas_train import _shape

    from pxr import UsdGeom

    silver, steel, green, gold = (palette[name] for name in ("Silver", "TreadSteel", "EngineGreen", "Gold"))
    rear_y = _CYLINDER_Y - _CYLINDER_LENGTH / 2
    front_y = _CYLINDER_Y + _CYLINDER_LENGTH / 2
    gland_y = rear_y - (_CYLINDER_COVER_THICKNESS + _GLAND_LENGTH) / 2
    for section, half in (("Inboard", -side), ("Outboard", side)):
        section_path = f"{path}/{section}"
        section_prim = UsdGeom.Xform.Define(stage, section_path)
        _ring_mesh(
            stage,
            f"{section_path}/Barrel",
            (x, _CYLINDER_Y, _AXLE_Z),
            _CYLINDER_LENGTH,
            _CYLINDER_SHELL_RADIUS,
            _CYLINDER_BORE_RADIUS,
            "Y",
            green,
            half=half,
            machined=silver,
        )
        for name, y, radius, bore, length, material in (
            ("RearCover", rear_y, 0.030, _GLAND_BORE_RADIUS, _CYLINDER_COVER_THICKNESS, steel),
            ("FrontCover", front_y, 0.030, 0.006, _CYLINDER_COVER_THICKNESS, steel),
            ("PackingGland", gland_y, 0.012, _GLAND_BORE_RADIUS, _GLAND_LENGTH, gold),
        ):
            _ring_mesh(stage, f"{section_path}/{name}", (x, y, _AXLE_Z), length, radius, bore, "Y", material, half=half)
        if section == "Outboard" and cutaway:
            section_prim.MakeInvisible()

    _shape(stage, f"{path}/FrontPlug", "cylinder", (x, front_y, _AXLE_Z), (0.006, 0.010), steel, axis="Y")
    for cover, y, outward in (("Rear", rear_y, -1), ("Front", front_y, 1)):
        for bolt in range(6):
            angle = math.tau * (bolt + 0.25) / 6
            section = "Outboard" if side * math.cos(angle) > 0.0 else "Inboard"
            _shape(
                stage,
                f"{path}/{section}/{cover}CoverBolt_{bolt}",
                "cylinder",
                (x + 0.025 * math.cos(angle), y + outward * 0.004, _AXLE_Z + 0.025 * math.sin(angle)),
                (0.0027, 0.003),
                gold,
                axis="Y",
            )

    # Keep the slide bars and their supporting leg outside both moving rod
    # planes. The arm above the rods ties the bracket back to the footplate.
    for rail, sign in (("Upper", 1), ("Lower", -1)):
        _shape(
            stage,
            f"{path}/{rail}SlideBar",
            "box",
            (x + side * _SLIDE_BAR_OFFSET, 0.126, _AXLE_Z + sign * 0.017),
            (2 * _SLIDE_BAR_HALF_WIDTH, 0.114, 0.006),
            steel,
        )
    _shape(
        stage,
        f"{path}/MotionBracketLeg",
        "box",
        (x + side * _SLIDE_BAR_OFFSET, 0.071, _AXLE_Z + 0.014),
        (0.009, 0.008, 0.068),
        steel,
    )
    _shape(
        stage,
        f"{path}/MotionBracketArm",
        "box",
        (x + side * 0.004, 0.071, _AXLE_Z + 0.046),
        (0.031, 0.008, 0.010),
        steel,
    )
    _shape(stage, f"{path}/SteamChest", "box", (x, _CYLINDER_Y, _AXLE_Z + 0.032), (0.040, 0.070, 0.020), steel)


def spawn_historic_running_gear(
    stage, train_path, carriage, carriage_pos, carriage_rot, palette, tread_material_path, *, cylinder_cutaway=None
):
    """Build two rigid wheelsets, two outside cylinders and their four jointed rods."""
    from _christmas_steam_drive import PISTON_JOINT_NAMES
    from _christmas_train import _body, _shape, _train_joint
    from scipy.spatial.transform import Rotation

    # The wheelset centers are the chord midpoints of the reset rails. Both
    # axles are parallel and each axle carries both of its tyres.
    axle_x = 0.5 * sum(math.sqrt(radius**2 - DRIVING_AXLE_HALF_BASE**2) for radius in TRACK_RAIL_RADII)
    axles = {}
    for end, y in (("front", DRIVING_AXLE_HALF_BASE), ("back", -DRIVING_AXLE_HALF_BASE)):
        position = np.array((axle_x, y, _AXLE_Z))
        name = f"{train_path}/engine_axle_{end}"
        axle = _body(
            stage,
            name,
            0.061,
            (0.0, 0.0, 0.0),
            (1.05e-4, 4.3e-4, 4.3e-4),
            position=carriage_pos + carriage_rot.apply(position),
            orientation=carriage_rot.as_quat(),
        )
        _train_joint(stage, f"{name}_spin", carriage, axle, parent_anchor=position, axis="X")
        _shape(stage, f"{name}/Axle", "cylinder", (0.0, 0.0, 0.0), (0.009, 0.188), palette["Silver"], axis="X")
        for label, side in (("Inner", -1), ("Outer", 1)):
            wheel_x = side * TRACK_HALF_GAUGE
            wheel = (wheel_x, 0.0, 0.0)
            _wheel_tread(stage, f"{name}/{label}Tyre", wheel, side, palette["TreadSteel"], tread_material_path)
            for spoke in range(8):
                angle = math.tau * spoke / 8
                center = (wheel_x, -0.033 * math.sin(angle), 0.033 * math.cos(angle))
                _shape(
                    stage,
                    f"{name}/{label}Spoke_{spoke}",
                    "box",
                    center,
                    (0.018, 0.009, 0.045),
                    palette["WheelOxide"],
                    rotation=(math.degrees(angle), 0.0, 0.0),
                )
            _shape(stage, f"{name}/{label}Hub", "cylinder", wheel, (0.021, 0.030), palette["WheelOxide"], axis="X")
            _shape(
                stage,
                f"{name}/{label}AxleCap",
                "cylinder",
                (wheel_x + side * 0.016, 0.0, 0.0),
                (0.011, 0.002),
                palette["Silver"],
                axis="X",
            )
        axles[end] = (axle, position)

    front, front_pos = axles["front"]
    rear, rear_pos = axles["back"]
    for index, (label, side, phase) in enumerate(zip(("inner", "outer"), (-1, 1), CRANK_QUARTERS, strict=True)):
        pin_y = HISTORIC_CRANK_RADIUS * math.cos(phase)
        pin_z = HISTORIC_CRANK_RADIUS * math.sin(phase)
        main_pin = np.array((side * _CYLINDER_SIDE, pin_y, pin_z))
        coupling_pin = (side * _SIDE_ROD_SIDE, pin_y, pin_z)
        fixed_triangle = math.sqrt(HISTORIC_MAIN_ROD_LENGTH**2 - pin_z**2)
        crosshead = rear_pos + np.array((main_pin[0], pin_y + fixed_triangle, 0.0))
        prefix = f"{train_path}/engine_{label}"
        slider = _body(
            stage,
            f"{prefix}_crosshead",
            0.013,
            (0.0, 0.042, 0.0),
            (1.4e-5, 3.0e-6, 1.4e-5),
            position=carriage_pos + carriage_rot.apply(crosshead),
            orientation=carriage_rot.as_quat(),
        )
        _train_joint(
            stage,
            f"{train_path}/{PISTON_JOINT_NAMES[index]}",
            carriage,
            slider,
            parent_anchor=crosshead,
            axis="Y",
            slide=True,
            limits=(-0.073, 0.075),
        )
        main_rot = Rotation.from_rotvec((math.atan2(-pin_z, fixed_triangle), 0.0, 0.0))
        main_rod = _body(
            stage,
            f"{prefix}_main_rod",
            0.023,
            (0.0, HISTORIC_MAIN_ROD_LENGTH / 2, 0.0),
            (1.2e-4, 1.4e-6, 1.2e-4),
            position=carriage_pos + carriage_rot.apply(rear_pos + main_pin),
            orientation=(carriage_rot * main_rot).as_quat(),
        )
        _train_joint(
            stage,
            f"{prefix}_main_pin",
            rear,
            main_rod,
            parent_anchor=main_pin,
            orientation=main_rot.as_quat(),
            axis="X",
        )
        _pin_closure(
            stage,
            f"{prefix}_wrist_pin",
            main_rod,
            slider,
            (0.0, HISTORIC_MAIN_ROD_LENGTH, 0.0),
            (0.0, 0.0, 0.0),
        )
        coupling_length = 2 * DRIVING_AXLE_HALF_BASE
        coupling_rod = _body(
            stage,
            f"{prefix}_coupling_rod",
            0.017,
            (0.0, coupling_length / 2, 0.0),
            (8.9e-5, 1.3e-6, 8.9e-5),
            position=carriage_pos + carriage_rot.apply(rear_pos + np.asarray(coupling_pin)),
            orientation=carriage_rot.as_quat(),
        )
        _train_joint(stage, f"{prefix}_coupling_pin", rear, coupling_rod, parent_anchor=coupling_pin, axis="X")
        _pin_closure(stage, f"{prefix}_leading_pin", coupling_rod, front, (0.0, coupling_length, 0.0), coupling_pin)
        _shape(
            stage,
            f"{slider.GetPath()}/PistonRod",
            "cylinder",
            (0.0, _PISTON_ROD_LENGTH / 2, 0.0),
            (_PISTON_ROD_RADIUS, _PISTON_ROD_LENGTH),
            palette["Silver"],
            axis="Y",
        )
        _shape(
            stage,
            f"{slider.GetPath()}/Piston",
            "cylinder",
            (0.0, _PISTON_ROD_LENGTH, 0.0),
            (HISTORIC_PISTON_RADIUS, _PISTON_THICKNESS),
            palette["Silver"],
            axis="Y",
        )
        for index, y_offset in enumerate((-0.0023, 0.0023)):
            _shape(
                stage,
                f"{slider.GetPath()}/PistonRing_{index}",
                "cylinder",
                (0.0, _PISTON_ROD_LENGTH + y_offset, 0.0),
                (HISTORIC_PISTON_RADIUS + 0.0004, 0.0012),
                palette["TreadSteel"],
                axis="Y",
            )
        _shape(
            stage,
            f"{slider.GetPath()}/Crosshead",
            "box",
            (side * 0.0125, 0.0, 0.0),
            (0.011, _CROSSHEAD_LENGTH, 0.016),
            palette["Silver"],
        )
        _shape(
            stage,
            f"{slider.GetPath()}/RodSocket",
            "cylinder",
            (0.0, 0.006, 0.0),
            (0.008, 0.010),
            palette["Silver"],
            axis="Y",
        )
        for shoe, z in (("UpperShoe", 0.011), ("LowerShoe", -0.011)):
            _shape(
                stage,
                f"{slider.GetPath()}/{shoe}",
                "box",
                (side * _SLIDE_BAR_OFFSET, 0.0, z),
                (0.010, _CROSSHEAD_LENGTH, 0.006),
                palette["Gold"],
            )
        _shape(
            stage,
            f"{slider.GetPath()}/WristPin",
            "cylinder",
            (side * 0.008, 0.0, 0.0),
            (0.007, 0.029),
            palette["TreadSteel"],
            axis="X",
        )
        _shape(
            stage,
            f"{slider.GetPath()}/WristPinNut",
            "cylinder",
            (side * 0.023, 0.0, 0.0),
            (0.006, 0.004),
            palette["Gold"],
            axis="X",
        )
        for rod, length, thick, depth in (
            (main_rod, HISTORIC_MAIN_ROD_LENGTH, _MAIN_ROD_WIDTH, 0.016),
            (coupling_rod, coupling_length, _COUPLING_ROD_WIDTH, 0.010),
        ):
            parts = str(rod.GetPath())
            _shape(stage, f"{parts}/Shank", "box", (0.0, length / 2, 0.0), (thick, length, depth), palette["Silver"])
            for pin_index, y in enumerate((0.0, length)):
                _shape(
                    stage,
                    f"{parts}/Bearing_{pin_index}",
                    "cylinder",
                    (0.0, y, 0.0),
                    (0.012 if rod == main_rod else 0.009, thick),
                    palette["Silver"],
                    axis="X",
                )
        for axle, pin, center_offset, pin_length in (
            (front, coupling_pin, 0.001, 0.021),
            (rear, main_pin, -0.003, 0.025),
        ):
            x, y, z = pin
            _shape(
                stage,
                f"{axle.GetPath()}/{label.title()}Crankpin",
                "cylinder",
                (x + side * center_offset, y, z),
                (0.006, pin_length),
                palette["TreadSteel"],
                axis="X",
            )
            _shape(
                stage,
                f"{axle.GetPath()}/{label.title()}CrankpinNut",
                "cylinder",
                (x + side * (center_offset + pin_length / 2), y, z),
                (0.008, 0.004),
                palette["Gold"],
                axis="X",
            )

        path = f"{carriage.GetPath()}/{label.title()}SteamCylinder"
        cylinder_x = axle_x + main_pin[0]
        _spawn_cylinder(stage, path, cylinder_x, side, palette, cylinder_cutaway == label)


def spawn_historic_engine_shell(stage, path, palette):
    """Dress the larger chassis as a forest-green saddle tank with an open cab."""
    from _christmas_train import _shape

    green, steel, gold = (palette[name] for name in ("EngineGreen", "TreadSteel", "Gold"))
    wheel_red, snow = palette["WheelOxide"], palette["Snow"]
    x = TRACK_RADIUS
    _shape(stage, f"{path}/Footplate", "box", (x, 0.0, _FOOTPLATE_Z), (_FOOTPLATE_WIDTH, 0.460, 0.027), steel)
    _shape(stage, f"{path}/Frame", "box", (x, 0.0, 0.120), (0.119, 0.441, 0.054), steel)
    _shape(stage, f"{path}/Smokebox", "cylinder", (x, 0.167, 0.248), (0.075, 0.117), steel, axis="Y")
    _shape(stage, f"{path}/SaddleTank", "cylinder", (x, 0.012, 0.253), (0.092, 0.235), green, axis="Y")
    for ring, y in enumerate((-0.096, 0.107)):
        _shape(stage, f"{path}/TankBand_{ring}", "cylinder", (x, y, 0.253), (0.094, 0.006), steel, axis="Y")
    _shape(stage, f"{path}/SmokeboxDoor", "cylinder", (x, 0.227, 0.248), (0.065, 0.010), steel, axis="Y")
    _shape(stage, f"{path}/SmokeboxHandle", "box", (x, 0.234, 0.248), (0.039, 0.009, 0.008), gold)
    _shape(stage, f"{path}/HeadlampHousing", "cylinder", (x, 0.228, 0.319), (0.026, 0.022), steel, axis="Y")
    _shape(stage, f"{path}/Headlamp", "sphere", (x, 0.241, 0.319), (0.019, 0.010, 0.019), palette["Lamp"])
    for index, y in enumerate((-0.205, 0.216)):
        _shape(stage, f"{path}/BufferBeam_{index}", "box", (x, y, 0.144), (_FOOTPLATE_WIDTH, 0.021, 0.040), wheel_red)
    _shape(stage, f"{path}/ChimneyBase", "cylinder", (x, 0.171, 0.340), (0.039, 0.044), steel)
    _ring_mesh(stage, f"{path}/Chimney", (x, 0.171, 0.408), 0.121, 0.024, 0.018, "Z", steel)
    _ring_mesh(
        stage,
        f"{path}/ChimneyRim",
        HISTORIC_CHIMNEY_RIM_CENTER,
        HISTORIC_CHIMNEY_RIM_THICKNESS,
        0.034,
        0.018,
        "Z",
        gold,
    )
    _shape(stage, f"{path}/SteamDome", "sphere", (x, 0.033, 0.351), (0.035, 0.036, 0.035), gold)
    _shape(stage, f"{path}/SafetyValve", "cylinder", (x, -0.066, 0.352), (0.010, 0.047), gold)
    _shape(stage, f"{path}/Whistle", "cylinder", (x + 0.029, -0.061, 0.350), (0.006, 0.043), gold)
    for side in (-1, 1):
        suffix = "Inner" if side < 0 else "Outer"
        shell_x = x + side * 0.105
        _shape(stage, f"{path}/{suffix}CabLower", "box", (shell_x, -0.149, 0.223), (0.014, 0.171, 0.122), green)
        for pillar, y in enumerate((-0.228, -0.070)):
            _shape(
                stage, f"{path}/{suffix}CabPillar_{pillar}", "box", (shell_x, y, 0.347), (0.015, 0.018, 0.131), green
            )
        _shape(stage, f"{path}/{suffix}CabHeader", "box", (shell_x, -0.151, 0.401), (0.015, 0.176, 0.023), green)
        _shape(
            stage,
            f"{path}/{suffix}CabHandrail",
            "cylinder",
            (shell_x + side * 0.014, -0.216, 0.303),
            (0.003, 0.112),
            gold,
        )
        _shape(
            stage,
            f"{path}/{suffix}BoilerHandrail",
            "cylinder",
            (x + side * 0.096, 0.024, 0.278),
            (0.003, 0.267),
            gold,
            axis="Y",
        )
        _shape(
            stage,
            f"{path}/{suffix}BuilderPlate",
            "box",
            (shell_x + side * 0.009, -0.135, 0.251),
            (0.002, 0.062, 0.028),
            gold,
        )
        for band, y in enumerate((-0.061, 0.087, 0.180)):
            _shape(
                stage,
                f"{path}/{suffix}HandrailStay_{band}",
                "cylinder",
                (x + side * 0.090, y, 0.278),
                (0.004, 0.020),
                steel,
                axis="X",
            )
    for side in (-1, 1):
        _shape(
            stage,
            f"{path}/CabBaffle_{side + 1}",
            "box",
            (x + side * 0.064, -0.068, 0.334),
            (0.081, 0.012, 0.133),
            green,
        )
    _shape(stage, f"{path}/CabRoof", "box", (x, -0.145, 0.426), (0.247, 0.202, 0.023), steel)
    _shape(stage, f"{path}/CabRoofSnow", "box", (x, -0.145, 0.442), (0.233, 0.193, 0.014), snow)
