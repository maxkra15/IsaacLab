# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Festive robot costumes and rest-pose geometry for constrained sled riders."""

from __future__ import annotations

from functools import cache

import numpy as np
from _christmas_decor import _box, _material, _sphere

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

G1_LOAD_KG = 0.48
HILL_RIDER_MASS_KG = 0.737


def _hat(stage, path, center, radius, cloth, fur, *, elf=False):
    """Author a rounded brim and bent conical crown in local Z-up coordinates."""
    cap = UsdGeom.Xform.Define(stage, path)
    cap.AddTranslateOp().Set(Gf.Vec3d(*center))
    _sphere(stage, f"{path}/Brim", fur, (0.0, 0.0, 0.0), (radius, radius, 0.21 * radius))
    mesh = UsdGeom.Mesh.Define(stage, f"{path}/Crown")
    if elf:
        rings = ((0.0, 0.85, 0.08), (-0.10, 0.65, 0.56), (-0.45, 0.39, 1.14), (-0.90, 0.02, 1.53))
    else:
        rings = ((0.0, 0.85, 0.08), (0.05, 0.72, 0.52), (0.25, 0.39, 1.08), (0.70, 0.02, 1.28))
    angles = np.arange(16) * (2.0 * np.pi / 16)
    mesh.CreatePointsAttr(
        [
            (radius * (bend + width * np.cos(a)), radius * width * np.sin(a), radius * z)
            for bend, width, z in rings
            for a in angles
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4] * 48)
    mesh.CreateFaceVertexIndicesAttr(
        [
            i
            for row in range(3)
            for j in range(16)
            for i in (16 * row + j, 16 * row + (j + 1) % 16, 16 * (row + 1) + (j + 1) % 16, 16 * (row + 1) + j)
        ]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(cloth)
    bend, _, height = rings[-1]
    _sphere(stage, f"{path}/Pom", fur, (bend * radius, 0, height * radius), (0.22 * radius,) * 3)


def _palette(stage):
    return (
        _material(stage, "SantaScarlet", (0.64, 0.018, 0.032), roughness=0.74),
        _material(stage, "SantaEvergreen", (0.025, 0.32, 0.14), roughness=0.74),
        _material(stage, "SantaFur", (0.90, 0.85, 0.77), roughness=0.91),
    )


def dress_walking_ducks(stage, count):
    """Add alternating red and green scarves to the actual moving necks."""
    red, green, fur = _palette(stage)
    for index in range(count):
        root = stage.GetPrimAtPath(f"/World/envs/env_0/Microduck_{index}")
        (trunk,) = [p for p in Usd.PrimRange(root) if p.GetName() == "trunk_base" and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        path = str(trunk.GetPath().AppendChild("FestiveScarf"))
        cloth = (red, green)[index % 2]
        _sphere(stage, f"{path}/Wrap", cloth, (0.025, 0.0, 0.036), (0.028, 0.036, 0.009))
        _box(stage, f"{path}/Tail", cloth, (0.011, -0.031, 0.019), (0.020, 0.008, 0.043), (-22.0, 0.0, 0.0))
        _box(stage, f"{path}/Fringe", fur, (0.011, -0.037, 0.001), (0.021, 0.008, 0.006), (-22.0, 0.0, 0.0))


_DUCK_TRUNK_LINK = "trunk_base"
_DUCK_HEAD_LINK = "jaw_soft"
_DUCK_COAT_SHELLS = ("left_shell", "right_shell")


def _story_palette(
    stage: Usd.Stage, green_skin: bool
) -> tuple[UsdShade.Material, UsdShade.Material, UsdShade.Material]:
    """Use the same cloth, trim and gold on live and posed Microducks."""
    red = _material(stage, "StoryCranberryWool", (0.59, 0.022, 0.067), roughness=0.81)
    green = _material(stage, "StoryEvergreenWool", (0.018, 0.32, 0.118), roughness=0.81)
    ivory = _material(stage, "StoryIvoryFleece", (0.95, 0.88, 0.74), roughness=0.91)
    gold = _material(stage, "StoryGoldTrim", (0.86, 0.51, 0.12), roughness=0.58, metallic=0.12)
    return (green, gold, ivory) if green_skin else (red, ivory, gold)


def _story_coat(stage, path, cloth, trim, accent, green_skin):
    """Wrap the top edge of the torso and keep a scarf tail visible in side views."""
    side = 1.0 if green_skin else -1.0
    _sphere(stage, f"{path}/Wrap", cloth, (0.025, 0.0, 0.043), (0.028, 0.037, 0.009))
    _sphere(stage, f"{path}/Piping", trim, (0.025, 0.0, 0.046), (0.029, 0.038, 0.004))
    rotation = (20.0 * side, -8.0, 0.0)
    _box(stage, f"{path}/Tail", cloth, (0.010, 0.036 * side, 0.022), (0.018, 0.006, 0.044), rotation)
    _box(stage, f"{path}/Fringe", trim, (0.013, 0.043 * side, 0.001), (0.019, 0.007, 0.008), rotation)
    if green_skin:
        _box(stage, f"{path}/Stripe", accent, (0.011, 0.043 * side, 0.015), (0.020, 0.003, 0.005), rotation)
    # A small clasp reads from the rear platform camera as well as from the side.
    _sphere(stage, f"{path}/Clasp", accent, (-0.023, 0.0, 0.042), (0.006, 0.008, 0.004))


def _story_hat(stage, path, cloth, trim, accent, green_skin, head_pose):
    """Attach a Z-up hat to the Microduck head frame, whose local +X points up."""
    socket = UsdGeom.Xform.Define(stage, path)
    socket.AddTransformOp().Set(Gf.Matrix4d(0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0.037, 0, -0.021, 1) * head_pose)
    _hat(stage, f"{path}/Hat", (0.0, 0.0, 0.0), 0.042 if green_skin else 0.044, cloth, trim, elf=green_skin)
    if green_skin:
        for index, y in enumerate((-0.017, 0.0, 0.017)):
            _sphere(stage, f"{path}/Bell_{index}", accent, (0.031, y, -0.005), (0.0045,) * 3)


def dress_story_ducks(stage: Usd.Stage, indices: tuple[int, int]) -> None:
    """Dress two spawned Microducks as cranberry Santa and evergreen elf.

    Args:
        stage: Scene stage with authored Microduck links.
        indices: Spawn indices in cranberry Santa, evergreen elf order. If basic
            parade scarves are used, apply these costumes after those scarves.
    """
    for index, green_skin in zip(indices, (False, True), strict=True):
        root = stage.GetPrimAtPath(f"/World/envs/env_0/Microduck_{index}")
        if not root:
            raise ValueError(f"Story costume needs a spawned Microduck_{index}.")
        links = {
            prim.GetName(): prim
            for prim in Usd.PrimRange(root)
            if prim.GetName() in (_DUCK_TRUNK_LINK, _DUCK_HEAD_LINK) and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        if len(links) != 2:
            raise ValueError(f"Story costume needs trunk_base and jaw_soft on Microduck_{index}.")
        trunk, head = links[_DUCK_TRUNK_LINK], links[_DUCK_HEAD_LINK]
        cloth, trim, accent = _story_palette(stage, green_skin)
        scarf = trunk.GetChild("FestiveScarf")
        if scarf:
            UsdGeom.Imageable(scarf).MakeInvisible()
        for prim in Usd.PrimRange(trunk):
            if prim.GetName() in _DUCK_COAT_SHELLS and prim.IsA(UsdGeom.Mesh):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(cloth)
        _story_coat(stage, str(trunk.GetPath().AppendChild("StoryCoat")), cloth, trim, accent, green_skin)
        _story_hat(
            stage,
            str(head.GetPath().AppendChild("StoryHat")),
            cloth,
            trim,
            accent,
            green_skin,
            Gf.Matrix4d(1.0),
        )


def _joint_selection(kind):
    if kind == "g1":
        angles = {
            "hip_pitch_joint": -1.29,
            "knee_joint": 1.45,
            "ankle_pitch_joint": -0.14,
            "shoulder_pitch_joint": -0.20,
            "elbow_pitch_joint": 0.35,
        }
        return {f"{side}_{name}": value for side in ("left", "right") for name, value in angles.items()}
    angles = {"hip_pitch": -0.90, "knee": 0.98, "ankle": -0.17}
    return {
        "neck_pitch": 0.35,
        "head_pitch": 0.35,
        **{
            f"{side}_{name}": sign * value
            for side, sign in (("left", 1), ("right", -1))
            for name, value in angles.items()
        },
    }


def _pose_transforms(prims, authored, angles):
    """Evaluate local USD joint rotations without importing another articulation."""
    links = {}
    for prim in prims:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not parents or not children or parents[0] not in authored or children[0] not in authored:
            continue
        rotation = Gf.Matrix4d(1.0)
        angle = angles.get(prim.GetName(), 0.0)
        if angle and prim.IsA(UsdPhysics.RevoluteJoint):
            axis = dict(X=Gf.Vec3d(1, 0, 0), Y=Gf.Vec3d(0, 1, 0), Z=Gf.Vec3d(0, 0, 1))
            axis = axis[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()]
            child_frame = Gf.Matrix4d(1.0)
            child_frame.SetRotate(Gf.Quatd(joint.GetLocalRot1Attr().Get()))
            child_frame.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
            rotation.SetRotate(Gf.Rotation(axis, float(np.degrees(angle))))
            rotation = child_frame.GetInverse() * rotation * child_frame
        parent, child = parents[0], children[0]
        links[child] = (parent, rotation * authored[child] * authored[parent].GetInverse())

    @cache
    def pose(path):
        if path not in links:
            return authored[path]
        parent, local = links[path]
        return local * pose(parent)

    return {path: pose(path) for path in authored}


@cache
def _rider_shapes(kind, *, standing=False):
    """Read only the visible mesh topology from the same canonical robot assets."""
    from isaaclab.utils.assets import retrieve_file_path

    from isaaclab_assets import G1_CFG
    from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_BACKLASH_CFG

    cfg = G1_CFG if kind == "g1" else MICRODUCK_ALLCOLLISIONS_BACKLASH_CFG
    source = Usd.Stage.Open(retrieve_file_path(cfg.spawn.usd_path))
    world = UsdGeom.XformCache()
    prims = list(Usd.PrimRange(source.GetDefaultPrim(), Usd.TraverseInstanceProxies()))
    authored = {p.GetPath(): world.GetLocalToWorldTransform(p) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    angles = _joint_selection(kind)
    if standing:
        angles = {name: angle for name, angle in cfg.init_state.joint_pos.items() if "." not in name}
    posed = _pose_transforms(prims, authored, angles)
    shapes = []
    for prim in prims:
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible or mesh.ComputePurpose() in (
            UsdGeom.Tokens.guide,
            UsdGeom.Tokens.proxy,
        ):
            continue
        owner = prim.GetParent()
        while owner and owner.GetPath() not in authored:
            owner = owner.GetParent()
        if not owner:
            continue
        body = owner.GetPath()
        transform = world.GetLocalToWorldTransform(prim) * authored[body].GetInverse() * posed[body]
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        if not len(points):
            continue
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        if kind == "g1" and "visuals" not in prim.GetPath().pathString.split("/"):
            continue
        points = points @ np.asarray(transform)[:3, :3] + np.asarray(transform)[3, :3]
        points, counts, faces = _cluster_mesh(points, counts, faces, 0.005 if kind == "g1" else 0.0008)
        shapes.append((str(prim.GetPath()).lower(), points, counts.tolist(), faces.tolist()))
    if not shapes:
        raise ValueError(f"No {kind} visual meshes were found on the articulated links.")
    return shapes, {path.name: transform for path, transform in posed.items()}


def _cluster_mesh(points, counts, faces, spacing):
    """Keep millimetre-scale detail on the small riders without large authored meshes."""
    if len(points) < 2000 or not np.all(counts == 3):
        return points, counts, faces
    _, ids, population = np.unique(
        np.rint(points / spacing).astype(np.int32), axis=0, return_inverse=True, return_counts=True
    )
    vertices = np.stack([np.bincount(ids, weights=axis) / population for axis in points.T], axis=1)
    triangles = ids[faces].reshape(-1, 3)
    a, b, c = triangles.T
    triangles = triangles[(a != b) & (b != c) & (a != c)]
    _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    return vertices, np.full(len(first), 3), triangles[np.sort(first)].ravel()


def add_sled_rider(
    stage, path, kind, *, center_y, deck_z, scale, green_skin=False, standing=False, visitor_costume=False
):
    """Place figure geometry on a moving or static parent without extra contacts."""
    red, green, fur = _palette(stage)
    cloth = green if green_skin else red
    dark = _material(stage, "RiderGraphite", (0.055, 0.07, 0.09), roughness=0.47, metallic=0.22)
    shell = _material(stage, "RiderPorcelain", (0.76, 0.76, 0.72), roughness=0.45)
    gold = _material(stage, "RiderGold", (0.85, 0.48, 0.06), roughness=0.45)
    shapes, link_poses = _rider_shapes(kind, standing=standing)
    if kind == "duck":
        cloth, trim, accent = _story_palette(stage, green_skin)
        if visitor_costume:
            name, color = ("Indigo", (0.075, 0.185, 0.34)) if green_skin else ("Ochre", (0.59, 0.28, 0.075))
            cloth = _material(stage, f"VillageVisitor{name}", color, roughness=0.78)
    lower, upper = (
        function(np.concatenate([points for _, points, _, _ in shapes]), axis=0) for function in (np.min, np.max)
    )

    # Both robot assets face +X and the sled faces +Y.
    def orient(points):
        return scale * np.stack((-points[..., 1], points[..., 0], points[..., 2] - lower[2]), axis=-1)

    offset = np.array((0.0, center_y, deck_z))
    for index, (name, points, counts, faces) in enumerate(shapes):
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/Shell_{index:03d}")
        mesh.CreatePointsAttr((orient(points) + offset).astype(np.float32).tolist())
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateSubdivisionSchemeAttr("none")
        if kind == "g1":
            material = (
                cloth
                if "torso_link/visuals" in name
                else dark
                if any(part in name for part in ("ankle_roll", "palm_link", "head_link"))
                else shell
            )
        else:
            material = (
                gold
                if "/sole_" in name or "/foot_left/" in name or "/foot_right/" in name
                else dark
                if any(part in name for part in ("xl330", "mechanics", "bearing", "/lens/", "/leg/"))
                else cloth
                if any(name.endswith(f"/{shell_name}") for shell_name in _DUCK_COAT_SHELLS)
                else shell
            )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if kind == "duck":
        placement = Gf.Matrix4d(
            0, scale, 0, 0, -scale, 0, 0, 0, 0, 0, scale, 0, 0, center_y, deck_z - scale * lower[2], 1
        )
        coat = UsdGeom.Xform.Define(stage, f"{path}/StoryCoat")
        coat.AddTransformOp().Set(link_poses[_DUCK_TRUNK_LINK] * placement)
        _story_coat(stage, str(coat.GetPath()), cloth, trim, accent, green_skin)
        _story_hat(stage, f"{path}/StoryHat", cloth, trim, accent, green_skin, link_poses[_DUCK_HEAD_LINK] * placement)
        return
    high = np.concatenate([points[points[:, 2] > upper[2] - 0.038] for _, points, _, _ in shapes])
    hat = orient(np.array((np.median(high[:, 0]), np.median(high[:, 1]), upper[2]))) + offset
    hat[2] -= 0.006
    _hat(stage, f"{path}/SantaHat", hat, 0.032, cloth, fur)


def add_story_duck_character(stage: Usd.Stage, path: str, *, green_skin: bool = False) -> None:
    """Author a standing render-only story Microduck, facing +Y with grounded soles.

    Args:
        stage: Scene stage on which to place the figure.
        path: Figure root. Animate or position this transform to move the figure.
        green_skin: Use the evergreen elf outfit. The default is cranberry Santa.
    """
    UsdGeom.Xform.Define(stage, path)
    add_sled_rider(stage, path, "duck", center_y=0.0, deck_z=0.0, scale=1.0, green_skin=green_skin, standing=True)
