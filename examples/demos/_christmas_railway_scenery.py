# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Snowy railway scenery outside the plough and carriage sweep."""

from __future__ import annotations

import math

import numpy as np

from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# Stagger the larger firs outside the raised curve and two smaller trees in
# the infield. The closest bough stays over 25 cm from the track centreline.
_WOODLAND_FIRS = (
    (2.59, 1.73, 0.84),
    (2.04, 2.03, 0.61),
    (1.65, 2.46, 0.74),
    (0.42, 2.10, 0.64),
    (-0.13, 1.66, 0.68),
    (-0.36, 1.15, 0.49),
    (0.65, 1.03, 0.44),
    (0.48, 0.77, 0.33),
)


def _tunnel_sections(angles, across, elevations):
    """Return shell vertices in the same banked railway coordinate system."""
    from _christmas_railway import track_centerline_height, track_xy

    xy = track_xy(angles[:, None], across, mountain_route=True)
    z = track_centerline_height(angles, mountain_route=True)[:, None] + elevations
    return np.concatenate((xy, z[..., None]), axis=-1)


def _tunnel_mesh(stage, path, points, faces, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateFaceVertexCountsAttr([faces.shape[1]] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _grid_quads(rows: int, columns: int) -> np.ndarray:
    """Connect adjacent samples while preserving their winding around the bore."""
    ids = np.arange(rows * columns).reshape(rows, columns)
    return np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1).reshape(-1, 4)


def _add_mountain_ridge(stage, path, distances, rims, palette, snow, rock):
    """Loft rough slopes out from the portal cuts into the existing snowfield."""
    from _christmas_decor import _sphere, _tree
    from _christmas_railway import railway_landscape_height, track_azimuth, track_centerline_height, track_xy
    from _christmas_snow_visuals import set_resting_snow_uvs
    from scipy.interpolate import RegularGridInterpolator

    progress = np.linspace(0.0, 1.0, len(distances))
    cross = np.linspace(-1.0, 1.0, rims.shape[1])
    longitudinal = np.sin(math.pi * progress)
    side = np.where(cross < 0.0, 1.40, 1.75)
    shoulder = np.exp(-(((progress - 0.36) / 0.24) ** 2)) * longitudinal
    offsets = cross * (side + 0.40 * longitudinal[:, None] + 0.37 * shoulder[:, None] * (cross < 0.0))
    offsets += 0.25 * (1.0 - cross**2) * longitudinal[:, None] * np.sin(5.7 * progress[:, None] - 1.1)
    # Outside the opening the sides curl forward around each portal naturally.
    spread = 0.51 * (2.0 * progress[:, None] - 1.0) ** 3 * np.abs(cross) ** 1.7
    angles = track_azimuth(distances[:, None] + spread, mountain_route=True)
    xy = track_xy(angles, offsets, mountain_route=True)
    ground = railway_landscape_height(xy[..., 0], xy[..., 1], mountain_route=True) - 0.025
    crest = 0.96 + 0.82 * longitudinal**1.1
    crest += 0.16 * longitudinal**2 * np.cos(4.0 * math.pi * progress + 0.9)
    shape = (1.0 - np.abs(cross) ** 2.35) ** 1.58
    ridge = track_centerline_height(angles, mountain_route=True) + crest[:, None]
    relief = 0.078 * np.sin(16.0 * progress[:, None] + 8.2 * cross) * shape * longitudinal[:, None]
    bluff = 0.23 * shoulder[:, None] * shape * np.exp(-(((cross + 0.52) / 0.27) ** 2))
    elevation = ground + (ridge - ground) * shape + relief + bluff
    points = np.concatenate((xy, elevation[..., None]), axis=-1)
    faces = _grid_quads(*elevation.shape)[:, ::-1]
    mountain = _tunnel_mesh(stage, f"{path}/Ridge", points.reshape(-1, 3), faces, snow)
    forward, across = np.gradient(points, axis=(0, 1))
    normals = np.cross(across, forward)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    mountain.CreateNormalsAttr(normals.reshape(-1, 3).tolist())
    mountain.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    set_resting_snow_uvs(mountain, points.reshape(-1, 3))

    # Snow stays on the flatter crest. Two connected stripes expose the
    # underlying stone along steep, irregular sections of the slopes.
    along, side = np.meshgrid(0.5 * (progress[1:] + progress[:-1]), 0.5 * (cross[1:] + cross[:-1]), indexing="ij")
    ledge = np.abs(side) - (0.44 + 0.075 * np.sin(11.0 * along + 3.3 * side))
    bare = (along > 0.03) & (along < 0.97) & (ledge > 0.0) & (ledge < 0.24 + 0.06 * np.sin(8.5 * along))
    toe = np.abs(side) - (0.81 + 0.04 * np.sin(16.0 * along))
    bare |= (toe > 0.0) & (toe < 0.11)
    rock_faces = UsdShade.MaterialBindingAPI.Apply(mountain.GetPrim()).CreateMaterialBindSubset(
        "StoneLedges", np.flatnonzero(bare).tolist()
    )
    UsdShade.MaterialBindingAPI.Apply(rock_faces.GetPrim()).Bind(rock)

    for index, end in enumerate((0, -1)):
        # Reconstruct the cut slope from the masonry surround to the ground.
        # Only the narrow dressed stone ring is planar at the portal.
        weight = np.linspace(0.0, 1.0, 8)[:, None, None]
        apron = (1.0 - weight) * rims[index] + weight * points[end]
        portal_forward = points[1, len(cross) // 2, :2] - points[0, len(cross) // 2, :2]
        if index:
            portal_forward = points[-2, len(cross) // 2, :2] - points[-1, len(cross) // 2, :2]
        portal_forward /= np.linalg.norm(portal_forward)
        middle = np.sin(math.pi * weight[..., 0]) * np.sin(math.pi * (1.0 + cross) / 2.0)
        apron[..., :2] -= 0.07 * middle[..., None] * portal_forward
        apron[..., 2] += 0.052 * middle * np.sin(13.0 * cross + 10.0 * weight[..., 0] + index)
        apron_faces = _grid_quads(*apron.shape[:2])
        apron_faces = apron_faces[:, ::-1] if index == 0 else apron_faces
        cliff = _tunnel_mesh(stage, f"{path}/PortalCut_{index}", apron.reshape(-1, 3), apron_faces, rock)
        # Let snow spill over the upper lip of the cut, with stone visible at the mouth.
        snow_faces = np.arange(len(apron_faces)).reshape(apron.shape[0] - 1, -1)[-2:, 5:-5].reshape(-1)
        subset = UsdShade.MaterialBindingAPI.Apply(cliff.GetPrim()).CreateMaterialBindSubset(
            "Snow", snow_faces.tolist()
        )
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(snow)
        set_resting_snow_uvs(cliff, apron.reshape(-1, 3))
        for boulder, (row, column, size) in enumerate(((4, 5, 0.14), (6, 3, 0.20), (4, -6, 0.17), (6, -3, 0.19))):
            x, y, z = apron[row, column]
            _sphere(
                stage,
                f"{path}/PortalTalus_{index}_{boulder}",
                rock,
                (x, y, z - 0.055),
                (size, 0.72 * size, 0.62 * size),
            )

    surface = RegularGridInterpolator((progress, cross), points)
    tree_materials = {"wood": palette["Timber"][0], "fir": palette["Fir"][0], "snow": snow}
    for index, (longitudinal_fraction, transverse_fraction, height) in enumerate(
        ((0.20, 0.13, 0.58), (0.39, -0.26, 0.68), (0.54, 0.10, 0.83), (0.68, 0.29, 0.61), (0.82, -0.16, 0.52))
    ):
        x, y, z = surface([[longitudinal_fraction, transverse_fraction]])[0]
        _tree(stage, f"{path}/SummitFir_{index:02d}", tree_materials, x, y, height, base_z=z - 0.032)


def _add_tunnel_lamp(stage, path, stone_position, bulb_position, yaw, palette, amber, intensity):
    """Mount a caged lantern with a warm source in front of its mount."""
    from _christmas_decor import _box

    rotation = (0.0, 0.0, yaw)
    iron, bronze = palette["Charcoal"][0], palette["Gold"][0]
    _box(stage, f"{path}/Backplate", iron, stone_position, (0.025, 0.095, 0.103), rotation)
    _box(stage, f"{path}/Glass", amber, bulb_position, (0.034, 0.058, 0.055), rotation)
    for label, height in (("Cap", 0.034), ("Sill", -0.034)):
        _box(stage, f"{path}/{label}", bronze, bulb_position + (0.0, 0.0, height), (0.046, 0.072, 0.012), rotation)
    outward = np.array((math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0))
    side = np.dot(stone_position - bulb_position, outward)
    front = bulb_position - 0.022 * math.copysign(1.0, side) * outward
    light = UsdLux.SphereLight.Define(stage, f"{path}/Light")
    light.CreateRadiusAttr(0.029)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.73, 0.49))
    light.CreateIntensityAttr(intensity)
    light.CreateNormalizeAttr(True)
    UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*front))


def add_mountain_tunnel(stage, path, palette, *, fixed_body, shape) -> None:
    """Build a lit masonry tunnel through the snow-covered mountain."""
    from _christmas_decor import _material
    from _christmas_railway import (
        TUNNEL_ANGLES,
        TUNNEL_BORE_ARCH_HEIGHT,
        TUNNEL_BORE_HALF_WIDTH,
        TUNNEL_BORE_SPRING_HEIGHT,
        track_azimuth,
        track_centerline_height,
        track_distance,
        track_xy,
        track_yaw_offset,
    )
    from _christmas_snow_visuals import create_resting_snow_material

    fixed_body(stage, path)
    slate = _material(stage, "TunnelSlate", (0.15, 0.19, 0.225), roughness=0.92)
    inset = _material(stage, "TunnelSlateSeams", (0.102, 0.126, 0.145), roughness=0.93)
    mortar = _material(stage, "TunnelMortar", (0.115, 0.139, 0.158), roughness=0.94)
    stone_light = _material(stage, "TunnelMasonry", (0.29, 0.31, 0.34), roughness=0.87)
    stone_dark = _material(stage, "TunnelMasonryShadow", (0.22, 0.25, 0.28), roughness=0.9)
    talus = _material(stage, "TunnelTalus", (0.21, 0.25, 0.30), roughness=0.97)
    amber = _material(stage, "TunnelLanternGlass", (1.0, 0.66, 0.26), roughness=0.36, emission=4.0)
    snow = create_resting_snow_material(stage, f"{path}/SnowMaterial")
    first, last = track_distance(np.array(TUNNEL_ANGLES), mountain_route=True)
    distances = np.linspace(first, last, 33)
    length_axis = track_azimuth(distances, mountain_route=True)
    arch_axis = np.linspace(np.pi, 0.0, 17)
    jamb = np.linspace(-0.06, TUNNEL_BORE_SPRING_HEIGHT, 7)[:-1]
    inner_x = TUNNEL_BORE_HALF_WIDTH * np.r_[-np.ones(len(jamb)), np.cos(arch_axis), np.ones(len(jamb))]
    inner_z = np.r_[jamb, TUNNEL_BORE_SPRING_HEIGHT + TUNNEL_BORE_ARCH_HEIGHT * np.sin(arch_axis), jamb[::-1]]
    inner = _tunnel_sections(length_axis, inner_x, inner_z)
    faces = _grid_quads(*inner.shape[:2])
    liner = _tunnel_mesh(stage, f"{path}/Lining", inner.reshape(-1, 3), faces, slate)
    # Darker stone strips pick up the lamp shadows along the tunnel walls.
    strips = np.arange(len(faces)).reshape(len(length_axis) - 1, -1)[2::5].reshape(-1)
    subset = UsdShade.MaterialBindingAPI.Apply(liner.GetPrim()).CreateMaterialBindSubset(
        "SlateCourses", strips.tolist()
    )
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(inset)

    rim_x = np.r_[-0.413 * np.ones(len(jamb)), 0.413 * np.cos(arch_axis), 0.413 * np.ones(len(jamb))]
    rim_z = np.r_[jamb, TUNNEL_BORE_SPRING_HEIGHT + 0.287 * np.sin(arch_axis) + 0.055, jamb[::-1]]
    rims = _tunnel_sections(length_axis[[0, -1]], rim_x, rim_z)
    _add_mountain_ridge(stage, path, distances, rims, palette, snow, talus)

    ring_count = len(inner_x)
    portal_faces = _grid_quads(2, ring_count)[:, ::-1]
    wedge_faces = np.array(((0, 1, 2, 3), (7, 6, 5, 4), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)))
    for index, end in enumerate((0, -1)):
        angle = length_axis[end]
        heading = angle + track_yaw_offset(angle, mountain_route=True)
        yaw = math.degrees(heading)
        at_entry = index == 0
        forward = np.array((-math.sin(heading), math.cos(heading), 0.0))
        wall_out = (-1.0 if at_entry else 1.0) * forward
        label = "NorthPortal" if at_entry else "SouthPortal"
        portal_path = f"{path}/{label}"
        portal = np.concatenate((inner[end], rims[index]))
        _tunnel_mesh(
            stage, f"{portal_path}/Mortar", portal, portal_faces if at_entry else portal_faces[:, ::-1], mortar
        )
        for course, face in enumerate(portal_faces):
            stone = portal[face].copy()
            stone = stone if at_entry else stone[::-1]
            stone = 0.95 * stone + 0.05 * stone.mean(axis=0)
            thickness = 0.039 if course == (ring_count - 2) // 2 else 0.022
            vertices = np.concatenate((stone + thickness * wall_out, stone - 0.008 * wall_out))
            _tunnel_mesh(
                stage,
                f"{portal_path}/DressedStone_{course:02d}",
                vertices,
                wedge_faces,
                stone_dark if course % 4 == 0 else stone_light,
            )
        for side in (-1, 1):
            z = float(track_centerline_height(angle, mountain_route=True) + 0.40)
            xy = track_xy(angle, side * 0.351, mountain_route=True)
            mount = np.array((*xy, z)) + 0.043 * wall_out
            bulb = mount + 0.032 * wall_out
            _add_tunnel_lamp(stage, f"{portal_path}/Lamp_{side + 1}", mount, bulb, yaw + 90.0, palette, amber, 110.0)

    for index, distance in enumerate(np.linspace(first + 0.14, last - 0.14, 6)):
        angle = track_azimuth(distance, mountain_route=True)
        heading = angle + track_yaw_offset(angle, mountain_route=True)
        side = -1 if index % 2 == 0 else 1
        z = float(track_centerline_height(angle, mountain_route=True) + 0.436)
        mount = np.array((*track_xy(angle, side * 0.278, mountain_route=True), z))
        bulb = np.array((*track_xy(angle, side * 0.257, mountain_route=True), z))
        _add_tunnel_lamp(
            stage, f"{path}/InteriorLantern_{index:02d}", mount, bulb, math.degrees(heading), palette, amber, 420.0
        )

    # Solid boxes follow the lining's walls and crown. Its new surrounding
    # landscape and trees sit above these collision shapes.
    edges = np.linspace(*TUNNEL_ANGLES, 9)
    centers = (edges[:-1] + edges[1:]) * 0.5
    for index, angle in enumerate(centers):
        rail_height = float(track_centerline_height(angle, mountain_route=True))
        heading = math.degrees(angle + track_yaw_offset(angle, mountain_route=True))
        for part, offset, dz, width, height in (
            ("InnerWall", -TUNNEL_BORE_HALF_WIDTH - 0.054, 0.208, 0.096, 0.48),
            ("OuterWall", TUNNEL_BORE_HALF_WIDTH + 0.054, 0.208, 0.096, 0.48),
            ("Crown", 0.0, 0.677, 0.33, 0.079),
        ):
            xy = track_xy(angle, offset, mountain_route=True)
            endpoints = track_xy(edges[index : index + 2], offset, mountain_route=True)
            length = float(np.linalg.norm(endpoints[1] - endpoints[0])) + 0.011
            collider = shape(
                stage,
                f"{path}/{part}_{index:02d}",
                "box",
                (*xy, rail_height + dz),
                (width, length, height),
                palette["Charcoal"],
                rotation=(0.0, 0.0, heading),
                collision=True,
            )
            collider.MakeInvisible()


def _add_platform_details(stage, path, palette, *, passenger_service: bool):
    """Dress the existing platform with a clock, a step, and a luggage trolley."""
    from _christmas_decor import _box, _cylinder, _sphere
    from _christmas_train import PASSENGER_PLATFORM_TOP, TRAIN_CENTER, TRAIN_STATION_Y

    cx, _, _ = TRAIN_CENTER
    sy = TRAIN_STATION_Y
    iron = palette["Charcoal"][0]
    brass = palette["Gold"][0]
    timber = palette["Timber"][0]
    cream = palette["Snow"][0]
    green = palette["Fir"][0]
    deck_z = PASSENGER_PLATFORM_TOP if passenger_service else 0.055
    if passenger_service:
        # Raised boarding planks sit on solid piers. The rear stair is clear of the railway.
        for i, x in enumerate((cx - 0.448, cx + 0.448)):
            _box(stage, f"{path}/DeckPier_{i}", iron, (x, sy + 0.025, 0.065), (0.10, 0.38, 0.13))
        for i in range(4):
            height = 0.034 * (i + 1)
            y = sy - 0.375 + 0.048 * i
            _box(stage, f"{path}/Stair_{i}", timber, (cx, y, 0.5 * height), (0.44, 0.052, height))
            _box(stage, f"{path}/StairNosing_{i}", brass, (cx, y - 0.023, height), (0.43, 0.006, 0.004))
    else:
        _box(stage, f"{path}/Step", timber, (cx, sy - 0.249, 0.015), (0.44, 0.08, 0.030))
        _box(stage, f"{path}/StepNosing", brass, (cx, sy - 0.286, 0.029), (0.43, 0.008, 0.005))
        _box(stage, f"{path}/RailSideTrim", brass, (cx, sy + 0.196, deck_z + 0.002), (1.06, 0.009, 0.004))

    # Keep the clock below the roof plaque and leave the centre of the deck open.
    x, y, z = cx - 0.465, sy - 0.17, 0.388
    _cylinder(stage, f"{path}/Clock/Stem", iron, (x, y, 0.199), 0.008, 0.288)
    _sphere(stage, f"{path}/Clock/Rim", brass, (x, y, z), (0.059, 0.016, 0.059))
    _sphere(stage, f"{path}/Clock/Face", cream, (x, y - 0.013, z), (0.050, 0.006, 0.050))
    for i, (dx, dz) in enumerate(((0.0, 0.041), (0.041, 0.0), (0.0, -0.041), (-0.041, 0.0))):
        _sphere(stage, f"{path}/Clock/Mark_{i}", iron, (x + dx, y - 0.019, z + dz), (0.003, 0.002, 0.003))
    for name, angle, length in (("Hour", -55.0, 0.028), ("Minute", 60.0, 0.039)):
        direction = math.radians(angle)
        centre = (x + 0.5 * length * math.sin(direction), y - 0.020, z + 0.5 * length * math.cos(direction))
        _box(stage, f"{path}/Clock/{name}", iron, centre, (0.004, 0.004, length), (0.0, angle, 0.0))

    x, y = cx + 0.395, sy - 0.10
    _box(stage, f"{path}/LuggageTrolley/Deck", timber, (x, y, deck_z + 0.053), (0.158, 0.088, 0.014))
    for i, (dx, dy) in enumerate(((-0.054, -0.039), (-0.054, 0.039), (0.054, -0.039), (0.054, 0.039))):
        _sphere(
            stage, f"{path}/LuggageTrolley/Wheel_{i}", iron, (x + dx, y + dy, deck_z + 0.023), (0.023, 0.009, 0.023)
        )
    _box(stage, f"{path}/LuggageTrolley/Crate", green, (x - 0.021, y, deck_z + 0.086), (0.081, 0.064, 0.055))
    for i, dx in enumerate((-0.044, 0.002)):
        _box(stage, f"{path}/LuggageTrolley/CrateBand_{i}", brass, (x + dx, y, deck_z + 0.086), (0.007, 0.066, 0.057))
    _box(stage, f"{path}/LuggageTrolley/Handle", iron, (x + 0.069, y, deck_z + 0.088), (0.009, 0.048, 0.069))


def _add_cutting_details(stage, path, palette, snow, slate, *, mountain_route: bool):
    """Frame the climbing line with a low masonry wall and a wayside signal."""
    from _christmas_decor import _box, _cylinder, _sphere
    from _christmas_railway import TRACK_CENTER, railway_landscape_height, track_xy, track_yaw_offset
    from _christmas_train import TRAIN_STATION_Y

    cx, _, _ = TRACK_CENTER
    wall_offset = 0.31 if mountain_route else 0.258
    for i in range(11):
        angle = 0.18 + i * 0.062
        x, y = track_xy(angle, wall_offset, mountain_route=mountain_route)
        ground = railway_landscape_height(x, y, mountain_route=mountain_route)
        height = 0.038 + 0.047 * math.sin(math.pi * i / 10) ** 2
        heading = angle + track_yaw_offset(angle, mountain_route=mountain_route)
        rotation = (0.0, 0.0, math.degrees(heading))
        _box(
            stage,
            f"{path}/RetainingWall/Block_{i:02d}",
            slate,
            (x, y, ground + 0.5 * height - 0.008),
            (0.043, 0.085, height + 0.016),
            rotation,
        )
        _box(
            stage,
            f"{path}/RetainingWall/SnowCap_{i:02d}",
            snow,
            (x, y, ground + height + 0.006),
            (0.053, 0.088, 0.012),
            rotation,
        )

    iron = palette["Charcoal"][0]
    brass = palette["Gold"][0]
    green = palette["Green"][0]
    x, y = cx + 0.73, TRAIN_STATION_Y + 0.24
    z = railway_landscape_height(x, y)
    _box(stage, f"{path}/Semaphore/Foot", slate, (x, y, z + 0.016), (0.071, 0.067, 0.042))
    _cylinder(stage, f"{path}/Semaphore/Mast", iron, (x, y, z + 0.174), 0.013, 0.302)
    _box(
        stage,
        f"{path}/Semaphore/Blade",
        green,
        (x + 0.062, y - 0.006, z + 0.35),
        (0.140, 0.016, 0.029),
        (0.0, -32.0, 0.0),
    )
    _box(
        stage,
        f"{path}/Semaphore/BladeStripe",
        snow,
        (x + 0.097, y - 0.016, z + 0.372),
        (0.013, 0.005, 0.027),
        (0.0, -32.0, 0.0),
    )
    _sphere(stage, f"{path}/Semaphore/Pivot", brass, (x, y - 0.018, z + 0.314), (0.024, 0.011, 0.024))
    _sphere(stage, f"{path}/Semaphore/Lamp", palette["Lamp"][0], (x, y - 0.030, z + 0.314), (0.011, 0.007, 0.011))


def add_railway_scenery(
    stage: Usd.Stage,
    path: str,
    palette: dict[str, tuple[UsdShade.Material, tuple[float, float, float]]],
    *,
    passenger_service: bool = False,
) -> None:
    """Dress the railway with a station, a masonry cutting, and winter landscaping.

    These visual props sit beyond the ballast shoulders and physical drifts.
    Their heights come from the same landscape profile used to draw the hills.
    """
    from _christmas_decor import _box, _cylinder, _material, _sphere, _tree
    from _christmas_railway import (
        TUNNEL_ANGLES,
        railway_landscape_height,
        track_azimuth,
        track_centerline_height,
        track_distance,
        track_xy,
        track_yaw_offset,
    )
    from _christmas_snow_visuals import create_snow_material

    UsdGeom.Xform.Define(stage, path)
    snow = create_snow_material(stage, f"{path}/SnowMaterial")
    timber = palette["Timber"][0]
    tree_materials = {"wood": timber, "fir": palette["Fir"][0], "snow": snow}
    slate = _material(stage, "RailwaySlate", (0.17, 0.20, 0.22), roughness=0.91)
    _add_platform_details(stage, f"{path}/Platform", palette, passenger_service=passenger_service)
    _add_cutting_details(stage, f"{path}/Cutting", palette, snow, slate, mountain_route=passenger_service)

    # Short firs around the infield knoll leave the locomotive visible from
    # the station. Larger ones frame the eastern curve and its distant ridge.
    firs = (
        (1.56, 0.96, 0.28),
        (1.77, 0.97, 0.37),
        (1.62, 1.16, 0.34),
        (2.77, 0.90, 0.46),
        (3.05, 1.19, 0.66),
        (2.95, 1.48, 0.47),
        (3.54, 1.57, 0.56),
        (2.22, 2.42, 0.38),
        (2.53, 2.62, 0.64),
        (2.74, 2.91, 0.49),
        (2.20, 2.81, 0.49),
    )
    if passenger_service:
        # Follow the outer slopes with irregular pine stands, leaving the
        # inside of the railway open so the rods and wheels stay visible.
        firs += _WOODLAND_FIRS
        rng = np.random.default_rng(227)
        for first, last, count in ((1.00, 1.47, 11), (1.51, 2.68, 26), (3.25, 3.87, 17)):
            low, high = track_distance(np.array((first, last)), mountain_route=True)
            distances = np.linspace(low, high, count) + rng.uniform(-0.17, 0.17, count)
            angles = track_azimuth(distances, mountain_route=True)
            lateral = rng.uniform(0.55, 1.39, count)
            positions = track_xy(angles, lateral, mountain_route=True)
            firs += tuple((*position, height) for position, height in zip(positions, rng.uniform(0.51, 1.29, count)))

        lap_distances = np.linspace(0.0, track_distance(math.tau, mountain_route=True), 1100)
        course_centres = track_xy(track_azimuth(lap_distances, mountain_route=True), mountain_route=True)
        tunnel_centres = track_xy(np.linspace(*TUNNEL_ANGLES, 29), mountain_route=True)
        firs = tuple(
            (x, y, height)
            for x, y, height in firs
            if np.linalg.norm(course_centres - (x, y), axis=-1).min() > 0.33 + 0.16 * height
            and np.linalg.norm(tunnel_centres - (x, y), axis=-1).min() > 0.74
        )

        # A stone shoulder marks the sharp transition from the open ridge to
        # the shaded cutting. Short masonry blocks follow its actual tangent.
        first, last = track_distance(np.array((2.68, 2.91)), mountain_route=True)
        steps = np.linspace(first, last, 15)
        for index, angle in enumerate(track_azimuth(steps, mountain_route=True)):
            x, y = track_xy(angle, 0.26, mountain_route=True)
            z = track_centerline_height(angle, mountain_route=True)
            yaw = math.degrees(angle + track_yaw_offset(angle, mountain_route=True))
            course = 0.11 + 0.045 * math.sin(0.9 * index) ** 2
            centre = (x, y, z + 0.5 * course - 0.047)
            _box(stage, f"{path}/RidgeWall/Stone_{index:02d}", slate, centre, (0.092, 0.105, course), (0.0, 0.0, yaw))
            cap = (x, y, z + course - 0.045)
            _box(stage, f"{path}/RidgeWall/Snow_{index:02d}", snow, cap, (0.101, 0.111, 0.012), (0.0, 0.0, yaw))

    for index, (x, y, height) in enumerate(firs):
        tree_path = f"{path}/Fir_{index:02d}"
        tree = UsdGeom.Xform.Define(stage, tree_path)
        tree.AddTranslateOp().Set(
            Gf.Vec3d(x, y, railway_landscape_height(x, y, mountain_route=passenger_service) - 0.006)
        )
        tree.AddRotateZOp().Set(float(index * 47 % 360))
        _tree(stage, tree_path, tree_materials, 0.0, 0.0, height)
        if passenger_service:
            UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f"{tree_path}/Trunk"))

    for index, (x, y, rx, ry, height) in enumerate(
        (
            (1.47, 1.08, 0.056, 0.033, 0.034),
            (1.68, 0.97, 0.068, 0.043, 0.035),
            (1.82, 0.88, 0.082, 0.049, 0.038),
            (2.33, -0.29, 0.069, 0.041, 0.045),
            (2.59, 0.08, 0.073, 0.042, 0.043),
            (2.66, 0.63, 0.061, 0.040, 0.034),
            (2.65, 1.39, 0.100, 0.066, 0.056),
            (2.77, 1.52, 0.061, 0.080, 0.047),
            (2.88, 1.43, 0.086, 0.047, 0.054),
        )
    ):
        z = railway_landscape_height(x, y)
        rock_path = f"{path}/Outcrop_{index:02d}"
        _sphere(stage, f"{rock_path}/Stone", slate, (x, y, z + 0.15 * height), (rx, ry, height))
        _sphere(
            stage,
            f"{rock_path}/SnowCap",
            snow,
            (x - 0.12 * rx, y + 0.09 * ry, z + 0.76 * height),
            (0.74 * rx, 0.75 * ry, 0.48 * height),
        )

    iron = palette["Charcoal"][0]
    lamp = palette["Lamp"][0]
    brass = palette["Gold"][0]
    for index, (x, y) in enumerate(((1.86, 1.16), (2.38, -0.33))):
        z = railway_landscape_height(x, y)
        lantern = f"{path}/Lantern_{index:02d}"
        _cylinder(stage, f"{lantern}/Foot", slate, (x, y, z + 0.010), 0.031, 0.026)
        _cylinder(stage, f"{lantern}/Post", iron, (x, y, z + 0.134), 0.008, 0.246)
        _box(stage, f"{lantern}/Sill", brass, (x, y, z + 0.248), (0.054, 0.051, 0.009))
        _box(stage, f"{lantern}/Glass", lamp, (x, y, z + 0.274), (0.036, 0.033, 0.046))
        for corner, (dx, dy) in enumerate(((-0.020, -0.019), (-0.020, 0.019), (0.020, -0.019), (0.020, 0.019))):
            _cylinder(stage, f"{lantern}/Frame_{corner}", iron, (x + dx, y + dy, z + 0.274), 0.0025, 0.050)
        _box(stage, f"{lantern}/RainCap", iron, (x, y, z + 0.303), (0.059, 0.056, 0.010))
        _sphere(stage, f"{lantern}/SnowCap", snow, (x, y, z + 0.308), (0.029, 0.028, 0.007))
