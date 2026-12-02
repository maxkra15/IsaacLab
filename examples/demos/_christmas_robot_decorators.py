# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 porch decorating and a village light show triggered by a live Microduck.

The Unitree visual links follow their USD revolute joints. The stepping block,
light string and socket are render geometry and do not enter the snow solver.
"""

from __future__ import annotations

import math
from builtins import ExceptionGroup
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from _christmas_decor import SCENERY_SCALE, _box, _cylinder, _sphere, _star
from _christmas_decor import _material as _village_material
from _christmas_riders import _cluster_mesh, _hat, _pose_transforms
from _christmas_switch import (
    SWITCH_ARM_FORCE,
    SWITCH_BUTTON_PATH,
    SWITCH_CENTER,
    SWITCH_PAD_CENTER,
    SWITCH_PAD_FACE_Y,
    SWITCH_PAD_RADIUS,
    SWITCH_PATH,
    PorchSwitchContact,
)

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

DECORATOR_DURATION = 4.4
DECORATOR_CAMERA_EYE = (-0.84, 0.89, 0.93)
DECORATOR_CAMERA_TARGET = (-2.12, 1.53, 0.61)
VILLAGE_LIGHT_SHOW_DURATION = 4.90
_ROOT = "/Decorator"
_BEAK_TIP = (-0.010, 0.0, -0.0755)  # Central lip of the Microduck jaw_soft mesh, in its link frame.
_VILLAGE_COLORS = ((1.0, 0.035, 0.018), (1.0, 0.39, 0.024), (0.022, 0.82, 0.14), (0.29, 0.075, 1.0))
_SCALE = 0.69
_STRING_T = np.linspace(0.0, 1.0, 31)
_BULBS = tuple(range(3, 30, 3))
_POSE_TIMES = (0.0, 0.48, 1.35, 1.85, 2.15, 2.55, 2.88, 3.23, 3.71, DECORATOR_DURATION)
# Left shoulder pitch/roll and elbow, right shoulder pitch/roll and elbow.
_ARM_POSES = np.array(
    [
        (-0.42, 0.12, 1.16, 0.31, -0.17, 0.67),
        (-0.52, 0.17, 1.20, 0.25, -0.20, 0.78),
        (-1.28, 0.24, 1.27, 0.09, -0.14, 0.94),
        (-1.69, 0.20, 1.25, 0.06, -0.14, 0.94),
        (-1.69, 0.20, 1.25, 0.06, -0.14, 0.94),
        (-0.75, 0.25, 0.76, 0.07, -0.14, 0.94),
        (-0.52, 0.46, 0.93, -0.10, -0.35, 1.05),
        (-0.50, 0.50, 0.99, -0.30, -0.45, 1.20),
        (-0.39, 0.18, 0.76, -0.20, -0.25, 0.88),
        (-0.38, 0.15, 0.73, 0.25, -0.15, 0.71),
    ]
)


@dataclass(frozen=True)
class _LightCue:
    """Animate one authored USD attribute over a fraction of the light wave."""

    path: str
    delay: float
    duration: float
    resting: float
    lit: float
    color: tuple[float, float, float] | None = None


def _ease(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def _cue_values(cues: tuple[_LightCue, ...], elapsed: float) -> np.ndarray:
    brightness = np.asarray(
        [cue.resting + (cue.lit - cue.resting) * _ease((elapsed - cue.delay) / cue.duration) for cue in cues],
        dtype=np.float32,
    )
    if cues[0].color is None:
        return brightness
    return brightness[:, None] * np.asarray([cue.color for cue in cues], dtype=np.float32)


def _author_switch_housing(stage: Usd.Stage, indicator: UsdShade.Material) -> None:
    """Mount a rigid button and cabinet on the east door jamb."""
    switch = UsdGeom.Xform.Define(stage, SWITCH_PATH)
    switch.AddTranslateOp().Set(Gf.Vec3d(*(component / SCENERY_SCALE for component in SWITCH_CENTER)))
    switch.AddScaleOp().Set(Gf.Vec3f(1.0 / SCENERY_SCALE))
    walnut = _village_material(stage, "StorySwitchWalnut", (0.22, 0.076, 0.029), roughness=0.58)
    green = _village_material(stage, "StorySwitchGreen", (0.046, 0.148, 0.084), roughness=0.44)
    brass = _village_material(stage, "StorySwitchBrass", (0.73, 0.41, 0.11), roughness=0.38, metallic=0.62)
    front, rear = 0.014, 0.063
    for name, material, center, size in (
        ("WallCleat", walnut, (0.026, 0.089, 0.006), (0.105, 0.091, 0.118)),
        ("Housing", green, (0.0, 0.5 * (front + rear), 0.006), (0.092, rear - front, 0.106)),
    ):
        path = f"{SWITCH_PATH}/{name}"
        _box(stage, path, material, center, size)
        UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))

    _box(
        stage, f"{SWITCH_PATH}/TopCap", walnut, (0.0, 0.5 * (front + rear), 0.063), (0.099, rear - front + 0.008, 0.009)
    )
    for index, side in enumerate((-1, 1)):
        _sphere(stage, f"{SWITCH_PATH}/CaseRivet_{index}", brass, (side * 0.039, front, 0.046), (0.0037, 0.002, 0.0037))

    # The bezel hides the seam between the button and the case.
    around = np.arange(48) * math.tau / 48.0
    tube = np.arange(10) * math.tau / 10.0
    radius = (SWITCH_PAD_RADIUS + 0.0015) + 0.0041 * np.cos(tube)
    x = np.cos(around)[:, None] * radius
    z = np.sin(around)[:, None] * radius
    lip = SWITCH_PAD_FACE_Y + 0.003
    y = np.broadcast_to(lip + 0.0058 * np.sin(tube), x.shape)
    grid = np.arange(x.size).reshape(x.shape)
    across = np.roll(grid, -1, axis=1)
    next_ring = np.roll(grid, -1, axis=0)
    quads = np.stack((grid, across, np.roll(next_ring, -1, axis=1), next_ring), axis=-1)
    bezel = UsdGeom.Mesh.Define(stage, f"{SWITCH_PATH}/Bezel")
    bezel.CreatePointsAttr(
        Vt.Vec3fArray.FromNumpy(np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float32))
    )
    bezel.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(x.size, 4, dtype=np.int32)))
    bezel.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel().astype(np.int32)))
    bezel.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdShade.MaterialBindingAPI.Apply(bezel.GetPrim()).Bind(brass)
    # Connect the raised ring to the deeper case.
    sleeve = UsdGeom.Mesh.Define(stage, f"{SWITCH_PATH}/BezelSleeve")
    sleeve_radius = SWITCH_PAD_RADIUS + 0.003
    sleeve_points = np.concatenate(
        [
            np.column_stack(
                (sleeve_radius * np.cos(around), np.full(len(around), depth), sleeve_radius * np.sin(around))
            )
            for depth in (lip, front + 0.003)
        ]
    )
    side = np.arange(len(around), dtype=np.int32)
    following = (side + 1) % len(around)
    faces = np.column_stack((side, side + len(around), following + len(around), following))
    sleeve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(sleeve_points.astype(np.float32)))
    sleeve.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(around), 4, dtype=np.int32)))
    sleeve.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    sleeve.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdShade.MaterialBindingAPI.Apply(sleeve.GetPrim()).Bind(brass)
    cap_material = _village_material(stage, "StorySwitchCap", (0.43, 0.028, 0.033), roughness=0.39)
    cap_depth = 0.011
    cap = UsdGeom.Cylinder.Define(stage, SWITCH_BUTTON_PATH)
    cap.CreateAxisAttr(UsdGeom.Tokens.y)
    cap.CreateRadiusAttr(SWITCH_PAD_RADIUS - 0.001)
    cap.CreateHeightAttr(cap_depth)
    cap.AddTranslateOp().Set(Gf.Vec3d(0.0, SWITCH_PAD_FACE_Y + cap_depth / 2, 0.0))
    UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(cap_material)
    UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
    _sphere(stage, f"{SWITCH_PATH}/PilotGlass", indicator, (0.0, front, 0.047), (0.008, 0.006, 0.008))


def author_village_light_show(stage: Usd.Stage) -> tuple[_LightCue, ...]:
    """Create the switch and give existing village decorations a staged light wave.

    Author before ``sim.reset()`` so the switch shares the scene's RTX stage.
    The rigid switch drives the render-only light cues.
    """
    cues = []

    def glow(name, color, delay, duration, intensity, resting=0.0, glass=0.26):
        material = _village_material(
            stage, name, tuple(glass * component for component in color), roughness=0.38, emission=0.0
        )
        surface = stage.GetPrimAtPath(material.GetPath().AppendChild("Surface"))
        surface.GetAttribute("inputs:emissiveColor").Set(Gf.Vec3f(*color) * resting)
        cues.append(_LightCue(str(surface.GetPath()), delay, duration, resting, intensity, color))
        return material

    def strip(root, count, start, spacing, brightness):
        nodes = 2
        for first in range(0, count, nodes):
            paths = [
                stage.GetPrimAtPath(f"{root}/Bulb_{index:02d}") for index in range(first, min(count, first + nodes))
            ]
            if not any(paths):
                continue
            group = first // nodes
            name = root.rsplit("/", 1)[-1]
            material = glow(
                f"Story{name}{group:02d}",
                _VILLAGE_COLORS[group % len(_VILLAGE_COLORS)],
                start + spacing * group,
                0.22,
                brightness,
                resting=0.025,
            )
            for prim in paths:
                if prim:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    indicator = glow("StorySwitchPilot", (1.0, 0.69, 0.24), 0.04, 0.12, 3.8)
    _author_switch_housing(stage, indicator)

    chalet = "/World/Christmas/Chalet"
    if stage.GetPrimAtPath(chalet):
        cedar = _village_material(stage, "StoryLightSocket", (0.053, 0.072, 0.049), roughness=0.48)
        for index in range(19):
            x = -4.31 + 0.20 * index
            root = f"{chalet}/EavesLights"
            color = _VILLAGE_COLORS[(index // 2) % len(_VILLAGE_COLORS)]
            # Run both ways from the center of the chalet facade.
            glass = glow(f"StoryEaves{index:02d}", color, 0.76 + 0.087 * abs(index - 9), 0.22, 3.8)
            _cylinder(stage, f"{root}/Socket_{index:02d}", cedar, (x, 2.385, 2.054), 0.016, 0.034)
            _sphere(stage, f"{root}/Bulb_{index:02d}", glass, (x, 2.385, 2.016), (0.022, 0.022, 0.033))

    strip("/World/Christmas/Festoon", 33, 1.19, 0.115, 4.0)
    arch = "/World/ChristmasFestival/Branding/Entrance"
    strip(f"{arch}/Lights", 33, 2.64, 0.11, 3.9)
    tree = "/World/Christmas/Trees/Tree_00"
    for first in range(0, 70, 7):
        group = first // 7
        ornaments = [
            stage.GetPrimAtPath(f"{tree}/Ornament_{index:03d}") for index in range(first, first + 7) if index % 3
        ]
        if any(ornaments):
            material = glow(
                f"StoryFir{group:02d}", _VILLAGE_COLORS[group % len(_VILLAGE_COLORS)], 1.98 + group * 0.14, 0.24, 3.8
            )
            for prim in ornaments:
                if prim:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    for root, delay in ((tree, 3.50), (arch, 4.44)):
        star = stage.GetPrimAtPath(f"{root}/Star")
        if star:
            material = glow(f"Story{root.rsplit('/', 1)[-1]}Star", (1.0, 0.71, 0.25), delay, 0.37, 6.4, glass=0.48)
            UsdShade.MaterialBindingAPI.Apply(star).Bind(material)

    for index, (position, delay, color, intensity) in enumerate(
        (
            ((-1.15, 1.58, 1.30), 1.04, (1.0, 0.52, 0.27), 160.0),
            ((0.70, 1.71, 1.33), 2.18, (1.0, 0.64, 0.34), 110.0),
        )
    ):
        path = f"/World/ChristmasLightPractical/Warm_{index}"
        light = UsdLux.SphereLight.Define(stage, path)
        light.CreateRadiusAttr(0.20)
        light.CreateIntensityAttr(0.0)
        light.CreateNormalizeAttr(True)
        light.CreateColorAttr(Gf.Vec3f(*color))
        light.AddTranslateOp().Set(Gf.Vec3d(*position))
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        cues.append(_LightCue(path, delay, 0.75, 0.0, intensity))
    for index in range(2):
        lantern_path = f"{arch}/Post_{index}/Lantern"
        lantern = stage.GetPrimAtPath(f"{lantern_path}/Light")
        if lantern:
            intensity = lantern.GetAttribute("inputs:intensity")
            peak = float(intensity.Get())
            intensity.Set(0.30 * peak)
            delay = 3.75 + 0.26 * index
            cues.append(_LightCue(str(lantern.GetPath()), delay, 0.55, 0.30 * peak, 1.30 * peak))
            material = glow(f"StoryArchLantern{index}", (1.0, 0.69, 0.36), delay, 0.55, 4.2, resting=0.20)
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{lantern_path}/Glow")).Bind(material)
    return tuple(cues)


def _material(stage, name, color, *, roughness=0.58, metallic=0.0, emission=0.0):
    path = f"{_ROOT}/Looks/{name}"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color) * emission)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _mesh(stage, path, points, counts, indices, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.asarray(counts, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(indices, dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _arm_pose(time, joint_names):
    index = min(len(_POSE_TIMES) - 2, max(0, int(np.searchsorted(_POSE_TIMES, time)) - 1))
    blend = np.clip((time - _POSE_TIMES[index]) / (_POSE_TIMES[index + 1] - _POSE_TIMES[index]), 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)
    values = (1.0 - blend) * _ARM_POSES[index] + blend * _ARM_POSES[index + 1]
    angles = {}
    for side, (pitch, roll, elbow) in zip(("left", "right"), values.reshape(2, 3), strict=True):
        angles[f"{side}_shoulder_pitch_joint"] = float(pitch)
        angles[f"{side}_shoulder_roll_joint"] = float(roll)
        for suffix in ("elbow_pitch_joint", "elbow_joint"):
            joint = f"{side}_{suffix}"
            if joint in joint_names:
                angles[joint] = float(elbow)
        for finger, bend in (("zero", 0.27), ("one", 0.52), ("two", 0.32), ("three", 0.30)):
            angles[f"{side}_{finger}_joint"] = bend if side == "left" else -bend
    return angles


def _wire_points(start, end):
    u = _STRING_T[:, None]
    line = start * (1.0 - u) + end * u
    line[:, 2] -= (0.065 * 4.0) * u[:, 0] * (1.0 - u[:, 0])
    tangent = end - start
    normal = np.cross(tangent, (0.0, 0.0, 1.0))
    normal /= np.linalg.norm(normal)
    other = np.cross(tangent, normal)
    other /= np.linalg.norm(other)
    theta = np.arange(6) * (math.tau / 6)
    radial = np.cos(theta)[:, None] * normal + np.sin(theta)[:, None] * other
    return line, np.asarray((line[:, None] + 0.0025 * radial[None]).reshape(-1, 3), dtype=np.float32)


class _G1LightShot:
    """Own the immutable visual stage and evaluate bounded link and cord positions."""

    def __init__(self, asset_path: str | Path | None = None):
        if asset_path is None:
            from isaaclab.utils.assets import retrieve_file_path

            from isaaclab_assets import G1_CFG

            asset_path = retrieve_file_path(G1_CFG.spawn.usd_path)

        source = Usd.Stage.Open(str(asset_path))
        self.prims = list(Usd.PrimRange(source.GetDefaultPrim(), Usd.TraverseInstanceProxies()))
        self.source = source
        self.joint_names = {p.GetName() for p in self.prims if p.IsA(UsdPhysics.Joint)}
        world = UsdGeom.XformCache()
        self.authored = {
            p.GetPath(): world.GetLocalToWorldTransform(p) for p in self.prims if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.paths = {path: f"{_ROOT}/G1/Links/{path.name}" for path in self.authored}
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, _ROOT).GetPrim())
        red = _material(self.stage, "HolidayRed", (0.61, 0.025, 0.044), roughness=0.44)
        bone = _material(self.stage, "RobotIvory", (0.74, 0.74, 0.69), roughness=0.45)
        dark = _material(self.stage, "RobotGraphite", (0.05, 0.06, 0.077), roughness=0.42, metallic=0.20)
        fur = _material(self.stage, "HatTrim", (0.92, 0.83, 0.67), roughness=0.92)
        cedar = _material(self.stage, "Cedar", (0.29, 0.11, 0.045))
        gold = _material(self.stage, "Brass", (0.88, 0.51, 0.11), roughness=0.29, metallic=0.58)
        cable = _material(self.stage, "GreenLightWire", (0.037, 0.12, 0.068), roughness=0.5)
        for path in self.paths.values():
            UsdGeom.Xform.Define(self.stage, path).AddTransformOp().Set(Gf.Matrix4d(1.0))

        bounds = []
        for prim in self.prims:
            if not prim.IsA(UsdGeom.Mesh) or "visuals" not in str(prim.GetPath()).lower().split("/"):
                continue
            source_mesh = UsdGeom.Mesh(prim)
            points = np.asarray(source_mesh.GetPointsAttr().Get(), dtype=np.float32)
            if not len(points) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            body = prim.GetParent()
            while body and body.GetPath() not in self.authored:
                body = body.GetParent()
            if not body:
                continue
            link = body.GetPath()
            transform = np.asarray(world.GetLocalToWorldTransform(prim) * self.authored[link].GetInverse())
            local = points @ transform[:3, :3] + transform[3, :3]
            counts = np.asarray(source_mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
            faces = np.asarray(source_mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            local, counts, faces = _cluster_mesh(local, counts, faces, spacing=0.0037)
            name = link.name
            surface = (
                red if name == "torso_link" else dark if any(p in name for p in ("hand", "head", "palm")) else bone
            )
            _mesh(self.stage, f"{self.paths[link]}/Shell_{len(bounds):02d}", local, counts, faces, surface)
            joint_to_world = np.asarray(self.authored[link])
            bounds.append(local @ joint_to_world[:3, :3] + joint_to_world[3, :3])
        if not bounds:
            raise ValueError("The Unitree G1 asset has no supported visual link meshes.")

        points = np.concatenate(bounds)
        highest = points[points[:, 2] > points[:, 2].max() - 0.032]
        hat_position = (*np.median(highest[:, :2], axis=0), float(points[:, 2].max()) - 0.005)
        self.hat_path = f"{_ROOT}/G1/Costume"
        UsdGeom.Xform.Define(self.stage, self.hat_path).AddTransformOp().Set(Gf.Matrix4d(1.0))
        _hat(self.stage, f"{self.hat_path}/SantaHat", hat_position, 0.133, red, fur)
        self.rig_matrix = Gf.Matrix4d(1.0)
        self.rig_matrix.SetScale(_SCALE)
        self.rig_matrix.SetTranslateOnly(Gf.Vec3d(0.0, 0.0, 0.114 - _SCALE * float(points[:, 2].min())))
        self.available_links = {path.name: path for path in self.authored}
        self.hook = self._hand(self._pose(1.85))
        self.anchor = self.hook + np.array((-0.26, -0.66, 0.025))

        _box(self.stage, f"{_ROOT}/Step", cedar, (0.030, 0.0, 0.043), (0.44, 0.42, 0.142))
        for i, end in enumerate((self.hook, self.anchor)):
            x, y, z = end
            _box(
                self.stage, f"{_ROOT}/Posts/Post_{i}", cedar, (x + 0.055, y, (z - 0.028) / 2), (0.052, 0.052, z + 0.028)
            )
            _cylinder(self.stage, f"{_ROOT}/Posts/Cap_{i}", gold, (x + 0.055, y, z + 0.013), 0.035, 0.032)
            _sphere(self.stage, f"{_ROOT}/Posts/Hook_{i}", gold, (x + 0.009, y, z), (0.012, 0.013, 0.012))
        for index, color in enumerate(((1.0, 0.20, 0.095), (1.0, 0.60, 0.16), (0.25, 0.75, 0.36))):
            _material(self.stage, f"BulbGlass_{index}", tuple(0.29 * c for c in color), roughness=0.22)
            _material(self.stage, f"BulbGlow_{index}", color, roughness=0.37, emission=4.7)
        self.bulb_paths = []
        for index, _ in enumerate(_BULBS):
            for lit in (False, True):
                path = f"{_ROOT}/Bulbs/{'Glow' if lit else 'Glass'}_{index:02d}"
                surface = f"Bulb{'Glow' if lit else 'Glass'}_{index % 3}"
                material = UsdShade.Material.Get(self.stage, f"{_ROOT}/Looks/{surface}")
                # A unit sphere is scaled and translated by the same batched transform as the hand.
                lamp = UsdGeom.Sphere.Define(self.stage, path)
                lamp.CreateRadiusAttr(1.0)
                lamp.AddTransformOp().Set(Gf.Matrix4d(1.0))
                UsdShade.MaterialBindingAPI.Apply(lamp.GetPrim()).Bind(material)
                self.bulb_paths.append(path)
        self.star_path = f"{_ROOT}/PowerStar"
        UsdGeom.Xform.Define(self.stage, self.star_path).AddTransformOp().Set(Gf.Matrix4d(1.0))
        star_glow = _material(self.stage, "StarGlow", (1.0, 0.72, 0.27), emission=5.0)
        _star(self.stage, self.star_path + "/Star", star_glow, tuple(self.anchor + (0.00, 0.0, 0.086)), 0.052)
        practical = UsdLux.SphereLight.Define(self.stage, f"{_ROOT}/PorchLight")
        practical.CreateRadiusAttr(0.16)
        practical.CreateIntensityAttr(235.0)
        practical.CreateNormalizeAttr(True)
        practical.CreateColorAttr(Gf.Vec3f(1.0, 0.70, 0.43))
        practical.AddTranslateOp().Set(Gf.Vec3d(0.40, -0.35, 1.33))
        practical.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)

        self.xform_paths = (*self.paths.values(), self.hat_path, *self.bulb_paths, self.star_path)
        self.wire_path = f"{_ROOT}/LightString"
        _, wire = _wire_points(self._hand(self._pose(0.0)), self.anchor)
        previous = np.arange((len(_STRING_T) - 1) * 6).reshape(-1, 6)
        following = np.roll(previous, -1, axis=1)
        quads = np.stack((previous, following, following + 6, previous + 6), axis=-1)
        _mesh(self.stage, self.wire_path, wire, np.full(quads.size // 4, 4), quads.ravel(), cable)

    def _pose(self, time):
        return _pose_transforms(self.prims, self.authored, _arm_pose(time, self.joint_names))

    def _hand(self, poses):
        link = self.available_links.get("left_palm_link", self.available_links.get("left_wrist_yaw_link"))
        if link is None:
            raise ValueError("The G1 asset must provide a left palm or wrist link for the lift.")
        pose = poses[link] * self.rig_matrix
        return np.asarray(pose.Transform(Gf.Vec3d(0.095, 0.0, 0.0)))

    def sample(self, time):
        """Evaluate transforms and the sagging light wire in the stage's local space."""
        poses = self._pose(time)
        hand = self.hook if time >= 2.15 else self._hand(poses)
        line, wire = _wire_points(hand, self.anchor)
        transforms = [np.asarray(poses[path] * self.rig_matrix) for path in self.paths]
        transforms.append(np.asarray(self.rig_matrix))
        for index, row in enumerate(_BULBS):
            lit = time >= 3.03 + index * 0.052 or (2.51 <= time <= 2.70 and index == 0)
            for glow in (False, True):
                position = line[row] - (0.0, 0.0, 0.020)
                if glow and not lit:
                    position = np.array((0.0, 0.0, -5.0))
                matrix = Gf.Matrix4d(1.0)
                radius = 0.0130 if glow else 0.012
                matrix.SetScale(Gf.Vec3d(radius, radius, 1.35 * radius))
                matrix.SetTranslateOnly(Gf.Vec3d(*position))
                transforms.append(np.asarray(matrix))
        star = Gf.Matrix4d(1.0)
        if time < 3.56:
            star.SetTranslateOnly(Gf.Vec3d(0.0, 0.0, -5.0))
        transforms.append(np.asarray(star))
        return np.asarray(transforms, dtype=np.float64), wire

    def export(self, path, *, position=(-2.20, 1.56, 0.018), heading_deg=12.0, fps=25):
        """Bake the exact authored movement into a reusable USD animation layer."""
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetFramesPerSecond(fps)
        self.stage.SetStartTimeCode(0)
        self.stage.SetEndTimeCode(round(DECORATOR_DURATION * fps))
        pivot = UsdGeom.Xform(self.stage.GetDefaultPrim())
        pivot.AddTranslateOp().Set(Gf.Vec3d(*position))
        pivot.AddRotateZOp().Set(heading_deg)
        for index in range(round(DECORATOR_DURATION * fps) + 1):
            matrices, points = self.sample(index / fps)
            tc = Usd.TimeCode(index)
            for path_name, matrix in zip(self.xform_paths, matrices, strict=True):
                attr = UsdGeom.Xformable(self.stage.GetPrimAtPath(path_name)).GetOrderedXformOps()[0]
                attr.Set(Gf.Matrix4d(matrix.tolist()), tc)
                if index == 0:
                    attr.Set(Gf.Matrix4d(matrix.tolist()))
            target = UsdGeom.Mesh.Get(self.stage, self.wire_path).GetPointsAttr()
            target.Set(Vt.Vec3fArray.FromNumpy(points), tc)
        self.stage.Export(str(path))


def export_robot_light_shot(path: str | Path, *, asset_path: str | Path | None = None, fps: int = 25) -> None:
    """Export the porch-light shot using the existing G1 USD asset."""
    _G1LightShot(asset_path).export(path, fps=fps)


def _mount_porch_light_hooks(stage: Usd.Stage) -> None:
    """Support the baked wire ends above the walking envelope."""
    transforms = UsdGeom.XformCache()
    root_from_world = transforms.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
    brass = UsdShade.Material.Get(stage, f"{_ROOT}/Looks/Brass")
    for index in range(2):
        post = stage.GetPrimAtPath(f"{_ROOT}/Posts/Post_{index}")
        cap = stage.GetPrimAtPath(f"{_ROOT}/Posts/Cap_{index}")
        hook = stage.GetPrimAtPath(f"{_ROOT}/Posts/Hook_{index}")
        if not post or not cap or not hook:
            continue
        hook_world = transforms.GetLocalToWorldTransform(hook).ExtractTranslation()
        if index == 0:
            # A bracket in the left jamb replaces the upright across the porch.
            post.SetActive(False)
            cap.SetActive(False)
            anchor = root_from_world.Transform(Gf.Vec3d(-3.10 * SCENERY_SCALE, 2.71 * SCENERY_SCALE, hook_world[2]))
        else:
            # Keep the freestanding end well west of the tow and cabin lanes.
            shift = root_from_world.TransformDir(Gf.Vec3d(-0.35, 0.0, 0.0))
            for support in (post, cap):
                position = support.GetAttribute("xformOp:translate")
                position.Set(position.Get() + shift)
            anchor = post.GetAttribute("xformOp:translate").Get()
            anchor[2] = root_from_world.Transform(hook_world)[2]
        end = root_from_world.Transform(hook_world)
        span = end - anchor
        path = f"{_ROOT}/Posts/Arm_{index}"
        _cylinder(stage, path, brass, (anchor + end) * 0.5, 0.012, span.GetLength())
        arm = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        arm.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d.ZAxis(), span).GetQuat())


def _prepare_live_porch_lights(stage: Usd.Stage) -> tuple[_LightCue, ...]:
    """Keep the baked joint motion and let runtime control the lamps."""
    _mount_porch_light_hooks(stage)
    step = stage.GetPrimAtPath(f"{_ROOT}/Step")
    if step:
        position = step.GetAttribute("xformOp:translate")
        dimensions = step.GetAttribute("xformOp:scale")
        if position and dimensions:
            # Trim the end of the G1's step that faces the duck waiting area.
            x, y, z = position.Get()
            width, depth, height = dimensions.Get()
            trim = min(0.12, max(0.0, width - 0.30))
            position.Set(Gf.Vec3d(x - trim / 2.0, y, z))
            dimensions.Set(Gf.Vec3f(width - trim, depth, height))
    cues = []
    for index in range(len(_BULBS)):
        color = _VILLAGE_COLORS[index % len(_VILLAGE_COLORS)]
        name = f"StoryPorchBulb{index:02d}"
        material = _material(stage, name, tuple(0.27 * value for value in color), roughness=0.27)
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{_ROOT}/Bulbs/Glass_{index:02d}")).Bind(material)
        UsdGeom.Imageable.Get(stage, f"{_ROOT}/Bulbs/Glow_{index:02d}").MakeInvisible()
        cues.append(_LightCue(f"/Looks/{name}/Surface", 0.060 + 0.129 * index, 0.16, 0.0, 3.6, color))
    star = UsdGeom.Xform.Get(stage, f"{_ROOT}/PowerStar")
    transform = star.GetOrderedXformOps()[0]
    final = transform.Get(Usd.TimeCode(stage.GetEndTimeCode()))
    for sample in transform.GetAttr().GetTimeSamples():
        transform.GetAttr().ClearAtTime(Usd.TimeCode(sample))
    transform.Set(final)
    star_path = "/Looks/StarGlow/Surface"
    stage.GetPrimAtPath(f"{_ROOT}{star_path}").GetAttribute("inputs:emissiveColor").Set(Gf.Vec3f(0.0))
    cues.append(_LightCue(star_path, 1.24, 0.23, 0.0, 5.0, (1.0, 0.72, 0.27)))
    practical = UsdLux.SphereLight.Get(stage, f"{_ROOT}/PorchLight")
    practical.CreateIntensityAttr(80.0)
    cues.append(_LightCue("/PorchLight", 0.44, 0.68, 80.0, 235.0))
    return tuple(cues)


class RobotLightDecorator:
    """Publish the authored shot at render cadence after ``sim.reset()``.

    Pass shot-relative seconds to ``update`` for a stand-alone presentation.
    With ``press_duck``, the scene clock starts G1's hand motion on the porch
    approach, and the measured beak triggers the light wave after attachment.
    The arrangement then holds its pose and the lights stay on. Call ``close``
    before renderer shutdown. A baked shot avoids rebuilding the visual asset.
    """

    def __init__(
        self,
        sim,
        *,
        baked_path: str | Path | None = None,
        press_duck=None,
        village_lights: tuple[_LightCue, ...] = (),
    ):
        from isaaclab_visualizers.newton import NewtonRTXVisualizer

        self._resources = ExitStack()
        self._bindings = {}
        self._published = {}
        self._time = 0.0
        self._press_duck = press_duck
        self._hanging_at = None
        self._armed_at = None
        self._pressed_at = None
        self._press_pose_time = 0.0
        self._wave_time = 0.0
        self._last_contact_check = -math.inf
        self._switch_press_force = None
        self._closest_beak = None
        self._closest_distance = math.inf
        self._attribute_paths = {}
        if press_duck is not None:
            indices, _ = press_duck.find_bodies("jaw_soft")
            if len(indices) != 1:
                raise ValueError("The porch button needs exactly one live Microduck jaw_soft link.")
            self._jaw_id = indices[0]
            self._switch_contact = PorchSwitchContact(sim, press_duck)
        self._root = f"/ChristmasLightDecorator_{id(self)}"
        self._renderers = tuple(
            dict.fromkeys(
                renderer
                for visualizer in sim.visualizers
                if isinstance(visualizer, NewtonRTXVisualizer)
                for renderer in visualizer._renderers
            )
        )
        if not self._renderers:
            return
        directory = Path(self._resources.enter_context(TemporaryDirectory(prefix="isaaclab-christmas-decorator-")))
        if baked_path is None:
            baked_path = directory / "porch_lights.usdc"
            export_robot_light_shot(baked_path)
        self._stage = Usd.Stage.Open(str(Path(baked_path).resolve()))
        if press_duck is not None:
            added = _prepare_live_porch_lights(self._stage)
            cues = village_lights + tuple(replace(cue, path=self._root + cue.path) for cue in added)
            self._cue_groups = {
                "inputs:emissiveColor": tuple(cue for cue in cues if cue.color is not None),
                "inputs:intensity": tuple(cue for cue in cues if cue.color is None),
            }
            self._attribute_paths = {name: [cue.path for cue in cues] for name, cues in self._cue_groups.items()}
        self._source_paths = [
            prim.GetPath().pathString
            for prim in self._stage.Traverse()
            if prim.HasAttribute("xformOp:transform")
            and prim.GetAttribute("xformOp:transform").GetNumTimeSamples()
            and (press_duck is None or "/Bulbs/Glow_" not in prim.GetPath().pathString)
        ]
        self._xform_paths = [self._root + path.removeprefix(_ROOT) for path in self._source_paths]
        self._wire_path = self._root + "/LightString"
        self._wire = UsdGeom.Mesh.Get(self._stage, _ROOT + "/LightString").GetPointsAttr()

        # RTX time sampling otherwise overrides callback writes at the global scene time.
        # Sample the animation from the baked stage and reference only its initial pose in RTX.
        reference = Usd.Stage.Open(self._stage.Flatten())
        for prim in reference.Traverse():
            for attr in prim.GetAttributes():
                if attr.GetNumTimeSamples():
                    initial = attr.Get(Usd.TimeCode(0))
                    attr.Clear()
                    attr.Set(initial)
        self._asset = directory / "porch_render.usdc"
        reference.Export(str(self._asset))
        for renderer in self._renderers:
            renderer.geometry_callbacks[self] = self._publish

    @property
    def switch_pressed(self) -> bool:
        """Whether the beak pressed the rigid button."""
        return self._pressed_at is not None

    def diagnostics(self) -> dict:
        """Return the trigger time and closest measured beak for the rollout report."""
        return {
            "hanging_started_at_seconds": self._hanging_at,
            "armed_at_seconds": self._armed_at,
            "pressed_at_seconds": self._pressed_at,
            "button_center_w": SWITCH_PAD_CENTER,
            "button_contact_force_at_press_n": self._switch_press_force,
            "closest_beak_w": self._closest_beak,
            "closest_button_center_distance_m": self._closest_distance if self._closest_beak is not None else None,
        }

    def _record_beak_distance(self) -> None:
        pose = self._press_duck.data.body_link_pose_w.torch[0, self._jaw_id].tolist()
        rotation = Gf.Rotation(Gf.Quatd(pose[6], Gf.Vec3d(*pose[3:6])))
        tip = Gf.Vec3d(*pose[:3]) + rotation.TransformDir(Gf.Vec3d(*_BEAK_TIP))
        dx, dy, dz = tip - Gf.Vec3d(*SWITCH_PAD_CENTER)
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        if distance < self._closest_distance:
            self._closest_distance = distance
            self._closest_beak = tuple(tip)

    def update(
        self,
        time: float,
        *,
        begin_hanging: bool = False,
        arm_switch: bool = False,
    ) -> None:
        """Advance the scene cue and sample the physical beak during porch approach."""
        if self._press_duck is None:
            self._time = min(DECORATOR_DURATION, max(0.0, time))
            return
        if (begin_hanging or arm_switch) and self._hanging_at is None:
            self._hanging_at = time
        if arm_switch and self._armed_at is None:
            self._armed_at = time
        if self._hanging_at is None:
            return
        if self._pressed_at is not None:
            self._wave_time = min(VILLAGE_LIGHT_SHOW_DURATION, time - self._pressed_at)
            self._time = min(DECORATOR_DURATION, self._press_pose_time + self._wave_time)
            return
        self._time = min(2.88, time - self._hanging_at)
        if arm_switch and time - self._last_contact_check >= 0.016:
            self._last_contact_check = time
            self._record_beak_distance()
            force = self._switch_contact.inward_force()
            if force >= SWITCH_ARM_FORCE:
                self._pressed_at = time
                self._press_pose_time = self._time
                self._switch_press_force = force

    def _bind(self, renderer):
        if renderer._use_ovstage:
            import ovstage

            reference = ovstage.population.add_usd_reference(renderer.scene.stage, str(self._asset), self._root)
            self._resources.callback(renderer._remove_usd_reference, reference)
            ovstage.population.apply_usd_changes(renderer.scene.stage, ordinal=renderer.scene.ordinal)
            xforms = self._resources.enter_context(renderer.scene.query(self._xform_paths))
            wire = self._resources.enter_context(renderer.scene.query([self._wire_path]))
            attributes = {
                name: self._resources.enter_context(renderer.scene.query(paths))
                for name, paths in self._attribute_paths.items()
            }
            return xforms, wire, attributes

        from ovrtx import PrimMode, Semantic

        native = renderer.backend.renderer
        reference = native.add_usd_reference(str(self._asset), self._root)
        self._resources.callback(native.remove_usd, reference)
        binding = native.bind_attribute(
            self._xform_paths, "omni:xform", semantic=Semantic.XFORM_MAT4x4, prim_mode=PrimMode.MUST_EXIST
        )
        self._resources.callback(binding.unbind)
        return binding, None, {}

    def _publish_light_wave(self, renderer, attributes) -> None:
        values = {name: _cue_values(group, self._wave_time) for name, group in self._cue_groups.items()}
        if renderer._use_ovstage:
            for attribute, data in values.items():
                renderer.scene.stage.write_attribute(
                    attributes[attribute],
                    attribute,
                    ordinal=renderer.scene.ordinal,
                    tensors=data,
                    is_array=False,
                ).wait()
        else:
            native = renderer.backend.renderer
            for attribute, data in values.items():
                native.write_attribute(self._attribute_paths[attribute], attribute, data)

    def _publish(self, renderer) -> None:
        current = (self._time, self._wave_time)
        previous = self._published.get(renderer)
        if previous == current:
            return
        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("RTX renders failed before porch-light animation", errors)
        if renderer not in self._bindings:
            self._bindings[renderer] = self._bind(renderer)
        xforms, wire, attributes = self._bindings[renderer]
        if self._press_duck is not None and (previous is None or previous[1] != self._wave_time):
            self._publish_light_wave(renderer, attributes)
        if previous is None or previous[0] != self._time:
            self._publish_pose(renderer, xforms, wire)
        self._published[renderer] = current

    def _publish_pose(self, renderer, xforms, wire) -> None:
        time_code = Usd.TimeCode(self._time * self._stage.GetTimeCodesPerSecond())
        # The referenced layer inherits the authored porch placement.
        matrices = np.asarray(
            [
                UsdGeom.Xformable(self._stage.GetPrimAtPath(path)).GetLocalTransformation(time_code)
                for path in self._source_paths
            ],
            dtype=np.float64,
        )
        points = np.asarray(self._wire.Get(time_code), dtype=np.float32)
        if renderer._use_ovstage:
            import ovstage
            import warp as wp
            from isaaclab_ov.stage import points_tensor_from_warp, xform_tensor_from_numpy

            renderer.scene.stage.write_attribute(
                xforms,
                "omni:xform",
                ordinal=renderer.scene.ordinal,
                tensors=xform_tensor_from_numpy(matrices),
                is_array=False,
                semantic=ovstage.AttributeSemantic.MATRIX,
            ).wait()
            points_array = wp.array(points, dtype=wp.vec3, device="cpu")
            renderer.scene.stage.write_attribute(
                wire,
                "points",
                ordinal=renderer.scene.ordinal,
                tensors=[points_tensor_from_warp(points_array)],
                is_array=True,
                semantic=ovstage.AttributeSemantic.POINT,
            ).wait()
        else:
            xforms.write(matrices)
            renderer.backend.renderer.write_array_attribute([self._wire_path], "points", [points])

    def close(self) -> None:
        """Unregister the callbacks and release the referenced shot layer."""
        for renderer in self._renderers:
            renderer.geometry_callbacks.pop(self, None)
        self._resources.close()
