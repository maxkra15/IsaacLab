# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An eight-Microduck team pulling a free sled through the village snow."""

from __future__ import annotations

import math
from builtins import ExceptionGroup
from contextlib import ExitStack
from functools import partial

import numpy as np
import torch
import warp as wp

from isaaclab.utils.math import quat_apply

SLEIGH_SNOW_SOUTH_EDGE = -2.66
SLEIGH_PRIM = "GiftSleigh"
TOBOGGAN_PRIM = "HillToboggan"
SLEIGH_MASS = 0.50
SLEIGH_START = (-1.48, -2.14, 0.035)
# Start the loaded sleigh with both runners on snow beyond the timber crossing.
PARADE_SLEIGH_START = (-1.48, -1.96, 0.035)
SLEIGH_CAMERA_EYE = (0.73, -2.73, 1.24)
SLEIGH_CAMERA_TARGET = (-1.48, -1.11, 0.20)
SLEIGH_FOCAL_LENGTH = 21.0
_PAIR_HALF_WIDTH = 0.20
_FRONT_START_Y = -0.42
_ROW_SPACING = 0.36
_SLED_HOOK_Y = 0.319
_TUG_STIFFNESS = 32.0
_TUG_DAMPING = 0.75
_TUG_MAX_TENSION = 0.62
_PASSENGER_TUG_MAX_TENSION = 0.86
_TUG_SLACK = 0.012
_TOW_GOAL_ADVANCE = 0.82
_TOW_LEAD_LIMIT_Y = 0.72
_TOW_PARK_SECONDS = 1.2
_PARKED_TUG_SLACK = 0.11
_PARKED_HEADING_START = math.radians(20.0)
_PARKED_HEADING_RELEASE = math.radians(8.0)
_PARKED_HEADING_RATE_LIMIT = 0.26
_TETHER_PATH = "/World/SleighTugLines"
_TETHER_RINGS = 7
_TETHER_SIDES = 6
_TRUNK = "trunk_base"
_RUNNER_BALLAST_MASS = 0.48
_RUNNER_BALLAST_SIZE = (0.058, 0.456, 0.004)
_RUNNER_BALLAST_Z = 0.022


def sleigh_team_poses(
    sled_position: tuple[float, float, float] = SLEIGH_START,
) -> tuple[tuple[float, float, float], ...]:
    """Place two traces of four policy-driven ducks facing the chalet."""
    x, y, _ = sled_position
    front_y = _FRONT_START_Y + y - SLEIGH_START[1]
    return tuple(
        (x + side * _PAIR_HALF_WIDTH, front_y - row * _ROW_SPACING, math.pi / 2.0)
        for row in range(4)
        for side in (-1.0, 1.0)
    )


def configure_sleigh_physics(physics) -> None:
    """Add the sleigh to the rigid solve and any configured snow proxy mapping."""
    pattern = rf"/World/envs/env_[^/]+/(?:{SLEIGH_PRIM}|{TOBOGGAN_PRIM})"
    next(entry for entry in physics.solver_cfg.entries if entry.name == "robots").bodies.append(pattern)
    for mapping in physics.solver_cfg.proxies:
        if mapping.destination == "snow":
            mapping.bodies.append(pattern)


def create_sleigh_cfg(
    *,
    name: str = SLEIGH_PRIM,
    position: tuple[float, float, float] = SLEIGH_START,
    orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    scale: float = 1.0,
    riders: str | None = None,
    downhill_underframe: bool = False,
    rigid_snow: bool = False,
):
    """Return a runner-supported free body with its cargo included in the inertia."""
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=SpawnerCfg(
            func=partial(
                _spawn_sleigh,
                scale=scale,
                riders=riders,
                downhill_underframe=downhill_underframe,
                rigid_snow=rigid_snow,
            )
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=orientation),
    )


def _spawn_sleigh(
    prim_path,
    cfg,
    translation=None,
    orientation=None,
    *,
    scale=1.0,
    riders=None,
    downhill_underframe=False,
    rigid_snow=False,
    **kwargs,
):
    from _christmas_decor import _box, _material
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg

    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim_utils

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or SLEIGH_START)))
    quat = orientation or (0.0, 0.0, 0.0, 1.0)
    root.AddOrientOp().Set(Gf.Quatf(quat[3], Gf.Vec3f(*quat[:3])))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    runner_offset = 0.152
    if downhill_underframe:
        from _christmas_toboggan_course import COURSE_RUNNER_HALF_GAUGE

        runner_offset = COURSE_RUNNER_HALF_GAUGE / scale
    _set_sleigh_mass(mass, scale, riders, downhill_runner_offset=runner_offset if downhill_underframe else None)
    if scale != 1.0:
        prim_path = f"{prim_path}/Frame"
        UsdGeom.Xform.Define(stage, prim_path).AddScaleOp().Set(Gf.Vec3f(scale))

    red = _material(stage, "SleighRed", (0.55, 0.019, 0.032), roughness=0.34)
    wood = _material(stage, "SleighWood", (0.29, 0.13, 0.060), roughness=0.59)
    brass = _material(stage, "SleighBrass", (0.88, 0.51, 0.11), roughness=0.33, metallic=0.65)
    runner = _material(stage, "SleighRunner", (0.24, 0.30, 0.37), roughness=0.28, metallic=0.76)
    teal = _material(stage, "SleighParcelTeal", (0.023, 0.32, 0.26))
    cream = _material(stage, "SleighParcelCream", (0.79, 0.68, 0.48))
    runner_physics = UsdPhysics.MaterialAPI.Apply(runner.GetPrim())
    runner_physics.CreateStaticFrictionAttr(0.075)
    runner_physics.CreateDynamicFrictionAttr(0.055)
    runner_physics.CreateRestitutionAttr(0.0)
    runner_collision = MujocoCollisionCfg(priority=1)

    def runner_piece(path, x, a, b):
        dy, dz = b[0] - a[0], b[1] - a[1]
        center = (x, 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        rotation = (math.degrees(math.atan2(dz, dy)), 0.0, 0.0)
        _box(stage, path, runner, center, (0.046, math.hypot(dy, dz) + 0.006, 0.017), rotation)
        prim = stage.GetPrimAtPath(path)
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(runner, materialPurpose="physics")
        if rigid_snow:
            # The steel runner sets the sliding friction against the grippy footpath.
            sim_utils.apply_collision_properties(path, [runner_collision], stage=stage)

    # The inclined toes are colliders. The decking and presents ride above
    # them as one load, with the currently authored total mass and inertia.
    runner_profile = ((-0.290, 0.025), (-0.25, 0.010), (0.17, 0.010), (0.24, 0.032), (0.296, 0.070), (0.320, 0.106))
    for side in (-1, 1):
        label = "Left" if side < 0 else "Right"
        for i, (start, stop) in enumerate(zip(runner_profile[:-1], runner_profile[1:], strict=True)):
            runner_piece(f"{prim_path}/{label}Runner{i}", runner_offset * side, start, stop)
        for i, y in enumerate((-0.195, 0.155)):
            _box(
                stage, f"{prim_path}/{label}Stanchion{i}", wood, (runner_offset * side, y, 0.059), (0.043, 0.046, 0.093)
            )
        if downhill_underframe:
            _box(
                stage,
                f"{prim_path}/{label}SteelWeight",
                runner,
                (runner_offset * side, -0.028, _RUNNER_BALLAST_Z),
                _RUNNER_BALLAST_SIZE,
            )
        panel = UsdGeom.Mesh.Define(stage, f"{prim_path}/{label}Panel")
        profile = (
            (-0.275, 0.115),
            (0.249, 0.115),
            (0.249, 0.164),
            (0.13, 0.151),
            (-0.055, 0.176),
            (-0.175, 0.219),
            (-0.252, 0.267),
            (-0.275, 0.262),
        )
        panel.CreatePointsAttr([(side * 0.177, y, z) for y, z in profile])
        panel.CreateFaceVertexCountsAttr([len(profile)])
        panel.CreateFaceVertexIndicesAttr(list(range(len(profile))))
        panel.CreateSubdivisionSchemeAttr("none")
        panel.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(panel.GetPrim()).Bind(red)
        for i, (a, b) in enumerate(zip(profile[2:-1], profile[3:], strict=True)):
            dy, dz = b[0] - a[0], b[1] - a[1]
            _box(
                stage,
                f"{prim_path}/{label}Trim{i}",
                brass,
                (0.178 * side, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2),
                (0.013, math.hypot(dy, dz) + 0.008, 0.011),
                (math.degrees(math.atan2(dz, dy)), 0.0, 0.0),
            )
    if downhill_underframe:
        for index, y in enumerate((-0.195, 0.155)):
            _box(
                stage,
                f"{prim_path}/CrossBrace{index}",
                wood,
                (0.0, y, 0.093),
                (2 * runner_offset + 0.045, 0.045, 0.029),
            )
    for i in range(5):
        _box(stage, f"{prim_path}/Deck{i}", wood, (0.07 * (i - 2), -0.022, 0.105), (0.068, 0.52, 0.035))
    _box(stage, f"{prim_path}/RedTailboard", red, (0, -0.268, 0.173), (0.355, 0.023, 0.123), (12.0, 0, 0))
    _box(stage, f"{prim_path}/Drawbar", brass, (0, _SLED_HOOK_Y, 0.109), (0.366, 0.017, 0.017))
    if riders is not None:
        _add_passenger_sled_visuals(stage, str(root.GetPath()), scale, riders)
        return root.GetPrim()
    for i, (color, center, size) in enumerate(
        (
            (teal, (-0.070, -0.108, 0.203), (0.146, 0.158, 0.158)),
            (red, (0.074, -0.105, 0.180), (0.130, 0.158, 0.113)),
            (cream, (0.023, 0.069, 0.174), (0.152, 0.138, 0.101)),
        )
    ):
        path = f"{prim_path}/Gift{i}"
        _box(stage, f"{path}/Paper", color, center, size)
        dx, dy, dz = size
        _box(stage, f"{path}/RibbonX", brass, center, (dx + 0.002, 0.022, dz + 0.003))
        _box(stage, f"{path}/RibbonY", brass, center, (0.022, dy + 0.002, dz + 0.004))
    return root.GetPrim()


def _set_sleigh_mass(mass, scale, riders, *, downhill_runner_offset=None):
    """Fold the restrained passengers into the deck body's mass properties."""
    from pxr import Gf

    components = [
        (SLEIGH_MASS * scale**2, np.array((0.0, -0.025, 0.096)) * scale, np.asarray((0.014, 0.006, 0.018)) * scale**4)
    ]
    if riders is None and downhill_runner_offset is None:
        weight, position, diagonal = components[0]
        mass.CreateMassAttr(weight)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*position))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal))
        return

    from _christmas_riders import G1_LOAD_KG, HILL_RIDER_MASS_KG

    payload = (
        ()
        if riders is None
        else (
            ((G1_LOAD_KG, (0.0, -0.095, 0.23), (0.11, 0.14, 0.22)),)
            if riders == "g1"
            else tuple((HILL_RIDER_MASS_KG, (0.0, y, 0.18), (0.14, 0.16, 0.13)) for y in (-0.13, 0.10))
        )
    )
    for weight, position, dimensions in payload:
        extent2 = np.square(dimensions)
        components.append((weight, np.asarray(position), (weight / 12.0) * (extent2.sum() - extent2)))
    if downhill_runner_offset is not None:
        dimensions_squared = np.square(np.asarray(_RUNNER_BALLAST_SIZE) * scale)
        diagonal = (_RUNNER_BALLAST_MASS / 12.0) * (dimensions_squared.sum() - dimensions_squared)
        for side in (-1.0, 1.0):
            position = np.asarray((downhill_runner_offset * side, -0.028, _RUNNER_BALLAST_Z)) * scale
            components.append((_RUNNER_BALLAST_MASS, position, diagonal))
    total = sum(weight for weight, _, _ in components)
    center = sum(weight * position for weight, position, _ in components) / total
    inertia = np.zeros((3, 3))
    for weight, position, diagonal in components:
        displacement = position - center
        inertia += np.diag(diagonal) + weight * (
            np.dot(displacement, displacement) * np.eye(3) - np.outer(displacement, displacement)
        )
    principal, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0.0:
        axes[:, 0] *= -1.0
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    mass.CreateMassAttr(total)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*principal))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))


def _add_passenger_sled_visuals(stage, path, scale, riders):
    """Attach the passenger bench and posed shells to the runner-supported deck."""
    from _christmas_decor import _box, _material
    from _christmas_riders import add_sled_rider

    deck_z = 0.1225 * scale
    seat = _material(stage, "SledSeatWool", (0.10, 0.27, 0.15), roughness=0.87)
    if riders == "g1":
        _box(stage, f"{path}/Bench", seat, (0.0, -0.104, deck_z + 0.027), (0.21, 0.126, 0.055))
        add_sled_rider(stage, f"{path}/SantaG1", "g1", center_y=-0.108, deck_z=deck_z, scale=0.24)
    else:
        for index, y in enumerate((-0.13, 0.10)):
            _box(stage, f"{path}/Seat_{index}", seat, (0.0, y, deck_z + 0.008), (0.15, 0.115, 0.016))
            add_sled_rider(
                stage,
                f"{path}/Rider_{index}",
                "duck",
                center_y=y - 0.018,
                deck_z=deck_z + 0.012,
                scale=1.0,
                green_skin=index == 1,
                visitor_costume=riders == "village_visitors",
            )


def add_sleigh_team_visuals(stage, *, render_tethers: bool, sled_position: tuple[float, float, float]) -> None:
    """Author body-fixed harnesses and a lightweight renderer-only tether mesh."""
    from _christmas_decor import _box, _material

    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    wool = _material(stage, "SleighHarness", (0.46, 0.025, 0.040), roughness=0.68)
    gold = _material(stage, "SleighBuckle", (0.68, 0.39, 0.08), roughness=0.33, metallic=0.45)
    for index in range(8):
        path = f"/World/envs/env_0/Microduck_{index}"
        root = stage.GetPrimAtPath(path)
        if not root:
            raise RuntimeError(f"Can't find the spawned Microduck for harness authoring: {path}.")
        (trunk,) = (
            prim for prim in Usd.PrimRange(root) if prim.GetName() == _TRUNK and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        )
        mount = trunk.GetPath().AppendChild("TowHarness")
        _box(stage, f"{mount}/WoolBand", wool, (-0.006, 0.0, -0.003), (0.029, 0.111, 0.032))
        for name, x in (("Front", 0.058), ("Rear", -0.058)):
            _box(stage, f"{mount}/{name}Buckle", gold, (x, 0.0, -0.004), (0.024, 0.034, 0.017))
    if not render_tethers:
        return
    ropes = UsdGeom.Mesh.Define(stage, _TETHER_PATH)
    lead = np.asarray([(x, y - 0.067, 0.146) for x, y, _ in sleigh_team_poses(sled_position)])
    sled_x, sled_y, sled_z = sled_position
    trail = np.vstack(
        (
            lead[2:] + (0.0, 0.134, 0.0),
            [(sled_x + x, sled_y + _SLED_HOOK_Y, sled_z + 0.109) for x in (-0.165, 0.165)],
        )
    )
    points = _rope_points(lead, trail, np.linalg.norm(lead - trail, axis=1) + _TUG_SLACK)
    faces = []
    for rope in range(8):
        for ring in range(_TETHER_RINGS - 1):
            for side in range(_TETHER_SIDES):
                base = (rope * _TETHER_RINGS + ring) * _TETHER_SIDES
                a, b = base + side, base + (side + 1) % _TETHER_SIDES
                faces.append((a, b, b + _TETHER_SIDES, a + _TETHER_SIDES))
    ropes.CreatePointsAttr(points.tolist())
    ropes.CreateFaceVertexCountsAttr([4] * len(faces))
    ropes.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
    ropes.CreateSubdivisionSchemeAttr("none")
    ropes.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(ropes.GetPrim()).Bind(wool)


@wp.func
def _tow_line_wrench(
    line: int,
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    local_coms: wp.array[wp.vec3],
    body_ids: wp.array[int],
    sled_pose: wp.array[wp.transform],
    sled_velocity: wp.array[wp.spatial_vector],
    lead_local: wp.vec3,
    trail_local: wp.array[wp.vec3],
    rest_lengths: wp.array[float],
    max_tension: float,
):
    lead_id = body_ids[line]
    trail_id = body_ids[wp.min(line + 2, 8)]
    lead_pose = poses[lead_id]
    lead_vel = velocities[lead_id]
    trail_pose = wp.where(line >= 6, sled_pose[0], poses[trail_id])
    trail_vel = wp.where(line >= 6, sled_velocity[0], velocities[trail_id])
    lead = wp.transform_point(lead_pose, lead_local)
    trail = wp.transform_point(trail_pose, trail_local[line])
    arm_lead = lead - wp.transform_point(lead_pose, local_coms[lead_id])
    arm_trail = trail - wp.transform_point(trail_pose, local_coms[trail_id])
    delta = lead - trail
    length = wp.length(delta)
    direction = delta / wp.max(length, 1.0e-6)
    relative = (
        wp.spatial_top(lead_vel)
        + wp.cross(wp.spatial_bottom(lead_vel), arm_lead)
        - wp.spatial_top(trail_vel)
        - wp.cross(wp.spatial_bottom(trail_vel), arm_trail)
    )
    extension = length - rest_lengths[line]
    tension = float(0.0)
    if extension > 0.0:
        tension = wp.clamp(_TUG_STIFFNESS * extension + _TUG_DAMPING * wp.dot(relative, direction), 0.0, max_tension)
    force = tension * direction
    return tension, force, wp.cross(arm_lead, -force), wp.cross(arm_trail, force)


@wp.kernel(enable_backward=False)
def _tow_wrenches(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    local_coms: wp.array[wp.vec3],
    body_ids: wp.array[int],
    sled_pose: wp.array[wp.transform],
    sled_velocity: wp.array[wp.spatial_vector],
    lead_local: wp.vec3,
    trail_local: wp.array[wp.vec3],
    rest_lengths: wp.array[float],
    max_tension: float,
    forces: wp.array2d[wp.vec3],
    moments: wp.array2d[wp.vec3],
    tensions: wp.array[float],
    peak_tensions: wp.array[float],
):
    body = wp.tid()
    force, moment = wp.vec3(), wp.vec3()
    if body < 8:
        tension, pull, lead_moment, _trail_moment = _tow_line_wrench(
            body,
            poses,
            velocities,
            local_coms,
            body_ids,
            sled_pose,
            sled_velocity,
            lead_local,
            trail_local,
            rest_lengths,
            max_tension,
        )
        force -= pull
        moment += lead_moment
        tensions[body] = tension
        peak_tensions[body] = wp.max(peak_tensions[body], tension)
    if body >= 2:
        # Each duck may also be hitched to the team ahead. Both lanes end at the sled.
        trailing_end = body - 1 if body < 8 else 8
        for line in range(body - 2, trailing_end):
            _tension, pull, _lead_moment, trail_moment = _tow_line_wrench(
                line,
                poses,
                velocities,
                local_coms,
                body_ids,
                sled_pose,
                sled_velocity,
                lead_local,
                trail_local,
                rest_lengths,
                max_tension,
            )
            force += pull
            moment += trail_moment
    forces[0, body] = force
    moments[0, body] = moment


def _rope_points(lead, trail, rest_lengths):
    """Generate tube vertices with a small sag while the line has slack."""
    delta = lead - trail
    slack = np.sqrt(np.maximum(rest_lengths**2 - (delta**2).sum(axis=1), 0.0))
    u = np.linspace(0.0, 1.0, _TETHER_RINGS, dtype=np.float32)
    centers = trail[:, None, :] + u[None, :, None] * delta[:, None, :]
    centers[:, :, 2] -= (0.38 * slack.clip(0.0, 0.12))[:, None] * (4.0 * u * (1.0 - u))[None, :]
    tangent = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.0e-6)
    basis = np.cross(tangent, (0.0, 0.0, 1.0))
    basis /= np.maximum(np.linalg.norm(basis, axis=1, keepdims=True), 1.0e-6)
    other = np.cross(tangent, basis)
    theta = np.arange(_TETHER_SIDES) * math.tau / _TETHER_SIDES
    offset = 0.004 * (basis[:, None] * np.cos(theta)[None, :, None] + other[:, None] * np.sin(theta)[None, :, None])
    return np.ascontiguousarray((centers[:, :, None] + offset[:, None]).reshape(-1, 3), dtype=np.float32)


def _heading(quaternions: np.ndarray) -> np.ndarray:
    """Extract yaw from the team’s world-frame link orientations."""
    x, y, z, w = quaternions.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class SleighTeam:
    """Route the policy team, apply paired rope wrenches, and publish measured tow lines."""

    def __init__(self, sim, scene, controller, speed, *, passenger_load: bool = False, snow_enabled: bool = True):
        from isaaclab_visualizers.newton import NewtonRTXVisualizer

        self._sim, self._controller, self._speed = sim, controller, speed
        self._max_tension = _PASSENGER_TUG_MAX_TENSION if passenger_load else _TUG_MAX_TENSION
        self._names = tuple(f"duck_{index}" for index in range(8))
        self._ducks = tuple(scene[name] for name in self._names)
        self._sleigh = scene["sleigh"]
        self._trunk_ids = [robot.find_bodies(_TRUNK)[0][0] for robot in self._ducks]
        self._backend_manager = sim.backend_manager
        model = self._backend_manager.backend.model
        body_ids = {label: index for index, label in enumerate(model.body_label)}
        trunk_labels = [duck.root_view.body_labels[duck.backend_body_names.index(_TRUNK)] for duck in self._ducks]
        self._native_body_ids = wp.array(
            [body_ids[label] for label in (*trunk_labels, self._sleigh.root_view.body_labels[0])],
            dtype=int,
            device=sim.device,
        )
        self._trunk_selectors = [wp.array([index], dtype=int, device=sim.device) for index in self._trunk_ids]
        self._formation = torch.cat([robot.data.root_link_pos_w.torch[:, :2] for robot in self._ducks]).cpu().numpy()
        self._leading = torch.arange(8, device=sim.device)
        self._trailing = torch.tensor((2, 3, 4, 5, 6, 7, 8, 8), device=sim.device)
        lead_offset = (-0.067, 0.0, -0.004)
        self._lead_offset = wp.vec3(*lead_offset)
        self._lead_local = torch.tensor(lead_offset, device=sim.device).expand(8, 3)
        self._trail_local = torch.tensor(
            [(0.067, 0.0, -0.004)] * 6 + [(-0.165, _SLED_HOOK_Y, 0.109), (0.165, _SLED_HOOK_Y, 0.109)],
            device=sim.device,
        )
        self._trail_offsets = wp.from_torch(self._trail_local, dtype=wp.vec3)
        poses = self._anchor_poses()
        self._initial_sleigh_y = float(poses[-1, 1])
        lead, trail = self._anchors(poses)
        self._tow_rest_lengths = torch.linalg.vector_norm(lead - trail, dim=-1) + _TUG_SLACK
        self._rest_lengths = self._tow_rest_lengths
        self._parking_started = None
        self._parked_rest_lengths = None
        self._parked_at = None
        self._parked_heading = None
        self._correcting_heading = np.zeros(len(self._ducks), dtype=bool)
        self._tensions = wp.zeros(8, dtype=float, device=sim.device)
        self._peak_tensions = wp.zeros_like(self._tensions)
        self._forces = wp.zeros((1, 9), dtype=wp.vec3, device=sim.device)
        self._moments = wp.zeros_like(self._forces)
        self._force_views = [self._forces[:, index : index + 1] for index in range(9)]
        self._moment_views = [self._moments[:, index : index + 1] for index in range(9)]
        self._resources = ExitStack()
        self._bindings = {}
        for viewer in sim.visualizers:
            if isinstance(viewer, NewtonRTXVisualizer):
                for renderer in viewer._renderers:
                    binding = (
                        self._resources.enter_context(renderer.scene.query([_TETHER_PATH]))
                        if renderer._use_ovstage
                        else None
                    )
                    self._bindings[renderer] = binding
                    renderer.geometry_callbacks[self] = self._publish_tethers

        self._snow = None
        self._runner_friction = []
        if snow_enabled:
            self._coupled = sim.backend_manager.backend.solver
            self._snow = self._coupled.solver("snow")
            labels = self._coupled.view("snow").body_label
            (sled_proxy,) = [i for i, label in enumerate(labels) if label.endswith(f"/{SLEIGH_PRIM}")]
            self._sled_collider = self._snow._mpm_model.collider.collider_body_index.numpy() == sled_proxy
            if not self._sled_collider.any():
                raise RuntimeError("The free sleigh requires a live MPM collider proxy.")
            self._runner_friction = sorted(
                {
                    float(value)
                    for index in np.flatnonzero(self._sled_collider)
                    for value in self._snow.collider_materials(int(index))["friction"].numpy()
                }
            )

    def _anchor_poses(self):
        poses = [
            robot.data.body_link_pose_w.torch[0, body_id]
            for robot, body_id in zip(self._ducks, self._trunk_ids, strict=True)
        ]
        return torch.stack([*poses, self._sleigh.data.root_link_pose_w.torch[0]])

    def _anchors(self, poses):
        front, rear = poses[self._leading], poses[self._trailing]
        return front[:, :3] + quat_apply(front[:, 3:], self._lead_local), rear[:, :3] + quat_apply(
            rear[:, 3:], self._trail_local
        )

    def update_commands(self, time, step):
        """Follow the towing lanes, then walk to a quiet stand as the lines pay out."""
        if self._controller is None or step % 20:
            return
        if self._parked_at is not None:
            if self._parked_heading is not None:
                self._update_parked_heading()
            return
        pose = (
            torch.cat(
                [robot.data.root_link_pose_w.torch for robot in self._ducks]
                + [self._sleigh.data.root_link_pose_w.torch]
            )
            .cpu()
            .numpy()
        )
        sled_advance = pose[-1, 1] - self._initial_sleigh_y
        pose = pose[:-1]
        yaw = _heading(pose[:, 3:])
        front_y = max(pose[:2, 1])
        if self._parking_started is None and (sled_advance >= _TOW_GOAL_ADVANCE or front_y >= _TOW_LEAD_LIMIT_Y):
            self._parking_started = time
            lead, trail = self._anchors(self._anchor_poses())
            lengths = torch.linalg.vector_norm(lead - trail, dim=-1)
            self._parked_rest_lengths = torch.maximum(lengths, self._tow_rest_lengths) + _PARKED_TUG_SLACK
        walking_weight = 1.0
        if self._parking_started is not None:
            fraction = min(1.0, (time - self._parking_started) / _TOW_PARK_SECONDS)
            payout = fraction * fraction * (3.0 - 2.0 * fraction)
            self._rest_lengths = torch.lerp(self._tow_rest_lengths, self._parked_rest_lengths, payout)
            walking_weight = 1.0 - payout
            if fraction == 1.0:
                self._parked_at = time
                if self._snow is not None:
                    self._parked_heading = yaw
                self._tensions.zero_()
                self._force_views[-1].zero_()
        heading = np.arctan2(0.32, (self._formation[:, 0] - pose[:, 0]).clip(-0.22, 0.22))
        error = heading - yaw
        turn = (1.8 * np.arctan2(np.sin(error), np.cos(error))).clip(-0.55, 0.55)
        progress = pose[:, 1] - self._formation[:, 1]
        ramp = min(1.0, max(0.0, (time - 0.75) / 1.65))
        ease = ramp * ramp * (3.0 - 2.0 * ramp)
        finish = min(1.0, max(0.0, (0.92 - front_y) / 0.25))
        forward = ((self._speed + 0.85 * (np.median(progress) - progress)) * ease * finish).clip(0.0, 0.36)
        for name, speed, yaw_rate in zip(
            self._names, forward * walking_weight, turn * ease * walking_weight, strict=True
        ):
            self._controller.set_command(name, (float(speed), 0.0, float(yaw_rate)))

    def _update_parked_heading(self) -> None:
        """Correct large yaw drift on deforming snow without commanding translation."""
        orientation = torch.cat([robot.data.root_link_quat_w.torch for robot in self._ducks]).cpu().numpy()
        difference = self._parked_heading - _heading(orientation)
        error = np.arctan2(np.sin(difference), np.cos(difference))
        threshold = np.where(self._correcting_heading, _PARKED_HEADING_RELEASE, _PARKED_HEADING_START)
        self._correcting_heading = np.abs(error) > threshold
        yaw_rate = np.where(
            self._correcting_heading, np.clip(1.1 * error, -_PARKED_HEADING_RATE_LIMIT, _PARKED_HEADING_RATE_LIMIT), 0.0
        )
        for name, rate in zip(self._names, yaw_rate, strict=True):
            self._controller.set_command(name, (0.0, 0.0, float(rate)))

    def apply_tethers(self):
        """Apply both ends of every line to their owning solver bodies."""
        if self._parked_at is not None:
            # The parked reels run freely. A stance correction must not pull another duck.
            return
        self._backend_manager.forward()
        backend = self._backend_manager.backend
        state = backend.state_0
        wp.launch(
            _tow_wrenches,
            dim=9,
            inputs=[
                state.body_q,
                state.body_qd,
                backend.model.body_com,
                self._native_body_ids,
                self._sleigh.data.root_link_pose_w.warp,
                self._sleigh.data.root_com_vel_w.warp,
                self._lead_offset,
                self._trail_offsets,
                wp.from_torch(self._rest_lengths),
                self._max_tension,
                self._forces,
                self._moments,
                self._tensions,
                self._peak_tensions,
            ],
            device=self._forces.device,
        )
        for index, (robot, body_ids) in enumerate(zip(self._ducks, self._trunk_selectors, strict=True)):
            robot.instantaneous_wrench_composer.add_forces_and_torques_index(
                forces=self._force_views[index],
                torques=self._moment_views[index],
                body_ids=body_ids,
                is_global=True,
            )
        self._sleigh.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=self._force_views[-1], torques=self._moment_views[-1], is_global=True
        )

    def _publish_tethers(self, renderer):
        import ovstage
        from isaaclab_ov.stage import OVSTAGE_POINT_DTYPE
        from ovrtx import DataAccess, PrimMode

        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("RTX renders failed before sleigh line update", errors)
        lead, trail = (points.cpu().numpy() for points in self._anchors(self._anchor_poses()))
        rest_lengths = self._rest_lengths.cpu().numpy()
        if self._parked_at is not None:
            rest_lengths = np.maximum(rest_lengths, np.linalg.norm(lead - trail, axis=1) + _PARKED_TUG_SLACK)
        positions = _rope_points(lead, trail, rest_lengths)
        if renderer._use_ovstage:
            renderer.scene.stage.write_attribute(
                self._bindings[renderer],
                "points",
                ordinal=renderer.scene.ordinal,
                tensors=[ovstage.make_dltensor(positions, dtype=OVSTAGE_POINT_DTYPE)],
                is_array=True,
                semantic=ovstage.AttributeSemantic.POINT,
            ).wait()
        else:
            renderer.backend.renderer.write_array_attribute(
                [_TETHER_PATH], "points", [positions], prim_mode=PrimMode.MUST_EXIST, data_access=DataAccess.SYNC
            )

    def diagnostics(self, step):
        """Report actual sled motion, line tensions and native snow impulses separately."""
        pose = self._sleigh.data.root_link_pose_w.torch[0].cpu().numpy()
        velocity = self._sleigh.data.root_com_vel_w.torch[0].cpu().numpy()
        impulse = np.zeros(3)
        contacts = 0
        if step and self._snow is not None:
            impulses, _, ids = self._snow.collect_collider_impulses(self._coupled.entry_state("snow", phase="current"))
            indices = ids.numpy()
            valid = (indices >= 0) & (indices < len(self._sled_collider))
            rows = np.flatnonzero(valid)
            rows = rows[self._sled_collider[indices[rows]]]
            if len(rows):
                selected = impulses.numpy()[rows]
                impulse = selected.sum(axis=0)
                contacts = int(np.count_nonzero(np.linalg.norm(selected, axis=1)))
        return {
            "sled_pose": pose.tolist(),
            "sled_velocity": velocity.tolist(),
            "advance_m": float(pose[1] - self._initial_sleigh_y),
            "parking_started_s": self._parking_started,
            "parked_at_s": self._parked_at,
            "line_tensions_n": self._tensions.numpy().tolist(),
            "peak_line_tensions_n": self._peak_tensions.numpy().tolist(),
            "pull_force_w_n": self._force_views[-1].numpy()[0, 0].tolist(),
            "runner_mpm_friction": self._runner_friction,
            "runner_support": "mpm" if self._snow is not None else "rigid",
            "native_runner_snow_impulse_w_ns": impulse.tolist(),
            "native_runner_snow_contacts": contacts,
            "state_finite": bool(
                np.isfinite(pose).all() and np.isfinite(velocity).all() and np.isfinite(impulse).all()
            ),
        }

    def close(self):
        """Release renderer bindings."""
        for renderer in self._bindings:
            renderer.geometry_callbacks.pop(self, None)
        self._resources.close()
