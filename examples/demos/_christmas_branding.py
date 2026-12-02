# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A decorated Christmas entrance, chip parcels, and shared festive lights.

The geometry is visual only and authored in world metres beneath an unscaled
root. Train, robot, and snow physics remain owned by their scene assets.
Typography is baked into small RGB textures; the NVIDIA logo is the unchanged
official image already distributed with the repository documentation.
"""

from __future__ import annotations

import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

NVIDIA_GREEN = (0.1812, 0.4851, 0.0)
CHARCOAL = (0.015, 0.020, 0.025)
GOLD = (0.72, 0.40, 0.075)
IVORY = (0.88, 0.87, 0.78)


def _material(stage, root, name, color, *, metallic=0.0, emission=0.0):
    material = UsdShade.Material.Define(stage, f"{root}/Materials/{name}")
    shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42 if metallic else 0.64)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    emissive = shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
    emissive.Set(Gf.Vec3f(*color) * emission)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material, emissive


def _texture_material(stage, root, name, filename):
    """Use a standard USD Preview Surface network without alpha cutouts."""
    material, _ = _material(stage, root, name, (0.0, 0.0, 0.0))
    surface = UsdShade.Shader(stage.GetPrimAtPath(f"{material.GetPath()}/Surface"))
    reader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Image")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(filename)))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    surface.GetInput("diffuseColor").ConnectToSource(texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    return material


def _label(stage, path, material, center, width, height):
    """Place a two-sided textured rectangle facing the south village camera."""
    x, y, z = center
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(
        [
            (x - width / 2, y, z - height / 2),
            (x + width / 2, y, z - height / 2),
            (x + width / 2, y, z + height / 2),
            (x - width / 2, y, z + height / 2),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _chip(stage, path, materials, center, size):
    """Author one gift-top compute package with a merged gold pin mesh."""
    from _christmas_decor import _box

    x, y, z = center
    _box(stage, f"{path}/Substrate", materials["green"], center, (size, size, 0.012))
    _box(stage, f"{path}/Die", materials["charcoal"], (x, y, z + 0.012), (size * 0.65, size * 0.65, 0.016))
    _box(stage, f"{path}/DieStripe", materials["gold"], (x, y, z + 0.021), (size * 0.51, size * 0.09, 0.003))
    points, indices = [], []
    faces = (0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7)
    for side in range(4):
        for pin in range(5):
            along = (pin - 2) * size * 0.16
            outward = size * 0.54
            px, py = ((outward, along), (-outward, along), (along, outward), (along, -outward))[side]
            sx, sy = (size * 0.20, size * 0.06) if side < 2 else (size * 0.06, size * 0.20)
            first = len(points)
            points.extend(
                (x + px + dx * sx / 2, y + py + dy * sy / 2, z + dz * 0.002)
                for dx, dy, dz in (
                    (-1, -1, -1),
                    (1, -1, -1),
                    (1, 1, -1),
                    (-1, 1, -1),
                    (-1, -1, 1),
                    (1, -1, 1),
                    (1, 1, 1),
                    (-1, 1, 1),
                )
            )
            indices.extend(first + vertex for vertex in faces)
    pins = UsdGeom.Mesh.Define(stage, f"{path}/Pins")
    pins.CreatePointsAttr(points)
    pins.CreateFaceVertexCountsAttr([4] * (len(indices) // 4))
    pins.CreateFaceVertexIndicesAttr(indices)
    pins.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(pins.GetPrim()).Bind(materials["gold"])


def _garland(stage, path, materials, centers):
    """Cover one continuous evergreen rope with bough fans and upper snow patches."""
    from _christmas_decor import _wire

    _wire(stage, f"{path}/Core", materials["fir"], centers, radius=0.064)
    points, faces, snow_points, snow_faces = [], [], [], []
    for index, (x, y, z) in enumerate(centers):
        before, after = centers[max(0, index - 1)], centers[min(index + 1, len(centers) - 1)]
        dx, dz = after[0] - before[0], after[2] - before[2]
        length = math.hypot(dx, dz)
        tx, tz = dx / length, dz / length
        nx, nz = -tz, tx
        for side in (-1.0, 1.0):
            spread = 0.085 + 0.012 * math.sin(index * 2.4)
            fan = (
                (x - tx * 0.055, y - 0.031, z - tz * 0.055),
                (x + tx * 0.015 + side * nx * spread, y - 0.070, z + tz * 0.015 + side * nz * spread),
                (x + tx * 0.120 + side * nx * 0.047, y - 0.045, z + tz * 0.120 + side * nz * 0.047),
                (x + tx * 0.065, y - 0.077, z + tz * 0.065),
            )
            first = len(points)
            points.extend(fan)
            faces.extend((first, first + 1, first + 3, first + 1, first + 2, first + 3))
            if side * nz > 0.30 and index % 3 != 1:
                first = len(snow_points)
                snow_points.extend((px, py - 0.002, pz + 0.010) for px, py, pz in fan[1:])
                snow_faces.extend((first, first + 1, first + 2))
    for name, vertices, indices, material in (
        ("Boughs", points, faces, materials["needles"]),
        ("Snow", snow_points, snow_faces, materials["snow"]),
    ):
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/{name}")
        mesh.CreatePointsAttr(vertices)
        mesh.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _entrance_arch(stage, root, materials):
    """Frame both village approaches with one snowy, illuminated timber entrance."""
    from _christmas_decor import _box, _cylinder, _sphere, _star, _wire, _wood_board

    path = f"{root}/Entrance"
    center_x, plane_y, half_span, spring_z, rise = -0.10, -1.55, 2.90, 1.82, 1.02
    arc = [
        (center_x + half_span * math.cos(angle), plane_y, spring_z + rise * math.sin(angle))
        for angle in (math.pi * (1.0 - index / 64.0) for index in range(65))
    ]
    for index, side in enumerate((-1.0, 1.0)):
        x = center_x + side * half_span
        post = f"{path}/Post_{index}"
        _wood_board(stage, f"{post}/Timber", materials, (x, plane_y, spring_z / 2), (0.18, 0.24, spring_z), index)
        _box(stage, f"{post}/Foot", materials["charcoal"], (x, plane_y, 0.075), (0.22, 0.27, 0.15))
        for band, z in enumerate((0.18, 1.57)):
            _box(stage, f"{post}/BrassBand_{band}", materials["gold"], (x, plane_y - 0.004, z), (0.192, 0.25, 0.035))
        _sphere(stage, f"{post}/Snowdrift", materials["snow"], (x, plane_y, 0.026), (0.24, 0.19, 0.062))

        # Two lanterns light the entrance locally; the many small bulbs below
        # share emissive materials instead of adding individual shadow lights.
        lantern_x, lantern_y, lantern_z = x - side * 0.17, plane_y - 0.15, 1.38
        lantern = f"{post}/Lantern"
        _box(stage, f"{lantern}/Arm", materials["wood"], (x - side * 0.08, plane_y - 0.08, 1.62), (0.23, 0.07, 0.045))
        _cylinder(stage, f"{lantern}/Hanger", materials["gold"], (lantern_x, lantern_y, 1.54), 0.007, 0.14)
        _box(stage, f"{lantern}/Cap", materials["gold"], (lantern_x, lantern_y, lantern_z + 0.103), (0.13, 0.13, 0.025))
        _box(
            stage, f"{lantern}/Base", materials["gold"], (lantern_x, lantern_y, lantern_z - 0.103), (0.12, 0.12, 0.022)
        )
        _sphere(
            stage, f"{lantern}/Glow", materials["warm_lights"], (lantern_x, lantern_y, lantern_z), (0.038, 0.038, 0.080)
        )
        for bar, (dx, dy) in enumerate(((-0.048, -0.048), (-0.048, 0.048), (0.048, -0.048), (0.048, 0.048))):
            _cylinder(
                stage,
                f"{lantern}/Bar_{bar}",
                materials["charcoal"],
                (lantern_x + dx, lantern_y + dy, lantern_z),
                0.005,
                0.19,
            )
        light = UsdLux.SphereLight.Define(stage, f"{lantern}/Light")
        light.CreateColorAttr((1.0, 0.69, 0.36))
        light.CreateIntensityAttr(45.0)
        light.CreateRadiusAttr(0.075)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(lantern_x, lantern_y, lantern_z))

        bow_x, bow_z = x, 1.02
        for loop, sign in enumerate((-1.0, 1.0)):
            centers = [
                (
                    bow_x + sign * (0.075 - 0.075 * math.cos(angle)),
                    plane_y - 0.18 - 0.018 * math.sin(angle),
                    bow_z + 0.072 * math.sin(angle),
                )
                for angle in (math.tau * point / 24 for point in range(25))
            ]
            _wire(stage, f"{post}/Bow/Loop_{loop}", materials["ribbon"], centers, radius=0.025)
            _box(
                stage,
                f"{post}/Bow/Tail_{loop}",
                materials["ribbon"],
                (x + sign * 0.034, plane_y - 0.18, bow_z - 0.105),
                (0.055, 0.018, 0.18),
                (0.0, sign * 12.0, 0.0),
            )
        _sphere(stage, f"{post}/Bow/Knot", materials["gold"], (x, plane_y - 0.205, bow_z), (0.037, 0.022, 0.035))

    for rib, depth in enumerate((-0.075, 0.075)):
        _wire(
            stage, f"{path}/TimberArch_{rib}", materials["wood"], [(x, y + depth, z) for x, y, z in arc], radius=0.080
        )
    _wire(stage, f"{path}/BrassEdge", materials["gold"], [(x, y - 0.16, z - 0.06) for x, y, z in arc], radius=0.011)
    left = [(center_x - half_span, plane_y - 0.10, 0.24 + (spring_z - 0.24) * index / 12) for index in range(13)]
    right = [
        (center_x + half_span, plane_y - 0.10, spring_z - (spring_z - 0.24) * index / 12) for index in range(1, 13)
    ]
    _garland(stage, f"{path}/Garland", materials, [*left, *((x, y - 0.10, z) for x, y, z in arc[1:]), *right])
    for index, (x, y, z) in enumerate(arc[::2]):
        _sphere(
            stage,
            f"{path}/Lights/Bulb_{index:02d}",
            materials["green_lights" if index % 6 == 0 else "warm_lights"],
            (x, y - 0.215, z - 0.105),
            (0.024,) * 3,
        )
        if index % 3 == 1:
            _cylinder(stage, f"{path}/Baubles/Hanger_{index}", materials["gold"], (x, y - 0.16, z - 0.19), 0.003, 0.13)
            _sphere(
                stage,
                f"{path}/Baubles/Ornament_{index}",
                materials["ribbon" if index % 2 else "gold"],
                (x, y - 0.16, z - 0.285),
                (0.051,) * 3,
            )

    # Keep the identity and solver labels on the entrance itself. No separate
    # chalet billboard, station billboard, or freestanding signpost remains.
    plaque_z = 2.45
    _box(stage, f"{path}/Identity/Frame", materials["gold"], (center_x, plane_y - 0.12, plaque_z), (2.42, 0.105, 0.47))
    _box(
        stage, f"{path}/Identity/Timber", materials["wood"], (center_x, plane_y - 0.17, plaque_z), (2.36, 0.052, 0.415)
    )
    _box(
        stage, f"{path}/Identity/Face", materials["charcoal"], (center_x, plane_y - 0.20, plaque_z), (2.29, 0.022, 0.35)
    )
    _label(
        stage,
        f"{path}/Identity/NvidiaLogo",
        materials["logo"],
        (center_x - 0.83, plane_y - 0.214, plaque_z),
        0.43,
        0.242,
    )
    _label(
        stage, f"{path}/Identity/Title", materials["chalet"], (center_x + 0.28, plane_y - 0.214, plaque_z), 1.70, 0.31
    )
    for index, offset in enumerate((-0.89, 0.89)):
        _cylinder(
            stage,
            f"{path}/Identity/Hanger_{index}",
            materials["gold"],
            (center_x + offset, plane_y - 0.12, 2.73),
            0.005,
            0.22,
        )
    labels = ("mpm", "mjwarp")
    for index, name in enumerate(labels):
        x = center_x + (index - (len(labels) - 1) / 2) * 0.72
        _box(
            stage,
            f"{path}/Identity/{name}/Ribbon",
            materials["green"],
            (x, plane_y - 0.15, 2.105),
            (0.66, 0.034, 0.155),
        )
        _label(stage, f"{path}/Identity/{name}/Label", materials[name], (x, plane_y - 0.170, 2.105), 0.62, 0.134)
    _star(stage, f"{path}/Star", materials["warm_lights"], (center_x, plane_y - 0.05, spring_z + rise + 0.22), 0.14)
    return {
        "path": path,
        "post_centers_xy_m": [(center_x - half_span, plane_y), (center_x + half_span, plane_y)],
        "clear_span_m": 2.0 * half_span - 0.18,
        "spring_height_m": spring_z,
        "lantern_lights": 2,
        "integrated_solver_labels": labels,
    }


def spawn_festival_branding(
    stage: Usd.Stage,
    *,
    parent_path: str = "/World/ChristmasFestival",
) -> dict:
    """Add one festive village entrance and green holiday details.

    Call after the original Christmas decorations and before simulation reset.
    ``parent_path`` must have unit world scale.

    Returns:
        Bound emissive inputs for :func:`update_festival_branding` and a
        JSON-serializable ``report`` describing the visual assets.
    """
    from _christmas_decor import _box
    from _christmas_snow_visuals import create_snow_material
    from _christmas_train import TRAIN_CENTER, TRAIN_STATION_Y

    from isaaclab.paths import ISAACLAB_ROOT

    asset_dir = Path(__file__).resolve().parent / "assets/christmas_branding"
    logo_path = Path(ISAACLAB_ROOT) / "docs/source/_static/NVIDIA-logo-black.png"
    root = f"{parent_path}/Branding"
    UsdGeom.Xform.Define(stage, parent_path)
    UsdGeom.Xform.Define(stage, root)
    materials, light_inputs = {}, []
    for name, color, metal, emission in (
        ("green", NVIDIA_GREEN, 0.15, 0.0),
        ("charcoal", CHARCOAL, 0.25, 0.0),
        ("gold", GOLD, 0.72, 0.0),
        ("ivory", IVORY, 0.0, 0.0),
        ("wood", (0.25, 0.105, 0.042), 0.0, 0.0),
        ("grain", (0.11, 0.042, 0.016), 0.0, 0.0),
        ("fir", (0.014, 0.065, 0.038), 0.0, 0.0),
        ("needles", (0.028, 0.13, 0.068), 0.0, 0.0),
        ("ribbon", (0.48, 0.018, 0.035), 0.0, 0.0),
        ("green_lights", NVIDIA_GREEN, 0.0, 1.3),
        ("warm_lights", (1.0, 0.67, 0.22), 0.0, 1.1),
    ):
        materials[name], emissive = _material(stage, root, name, color, metallic=metal, emission=emission)
        if emission:
            light_inputs.append((emissive, color, emission))
    for index in range(6):
        factor = 0.82 + index * 0.065
        materials[f"timber_{index}"], _ = _material(
            stage, root, f"Timber_{index}", (0.30 * factor, 0.145 * factor, 0.055 * factor)
        )
    materials["snow"] = create_snow_material(stage, f"{root}/Materials/Snow")
    materials["logo"] = _texture_material(stage, root, "OfficialNvidiaLogo", logo_path)
    for name in ("chalet", "mpm", "mjwarp"):
        materials[name] = _texture_material(stage, root, name.title(), asset_dir / f"{name}.png")

    entrance = _entrance_arch(stage, root, materials)

    # Reuse the existing festoon geometry: alternating green and warm bulbs
    # need no extra sphere lights, shadow rays, or physical collision shapes.
    rebound_bulbs = 0
    for index in range(33):
        prim = stage.GetPrimAtPath(f"/World/Christmas/Festoon/Bulb_{index:02d}")
        if prim.IsValid():
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials["green_lights" if index % 3 == 0 else "warm_lights"])
            rebound_bulbs += 1

    for index, (offset_x, offset_y, size) in enumerate(((0.75, -0.10, 0.22), (1.02, -0.04, 0.19), (0.87, 0.19, 0.24))):
        x, y = TRAIN_CENTER[0] + offset_x, TRAIN_STATION_Y + offset_y
        path = f"{root}/ComputeParcels/Gift_{index}"
        height = size * (0.73 + 0.12 * index)
        z = height / 2 + 0.008
        _box(
            stage, f"{path}/Box", materials["charcoal" if index % 2 == 0 else "green"], (x, y, z), (size, size, height)
        )
        _box(stage, f"{path}/RibbonA", materials["gold"], (x, y, z), (size + 0.003, size * 0.10, height + 0.003))
        _box(stage, f"{path}/RibbonB", materials["gold"], (x, y, z), (size * 0.10, size + 0.003, height + 0.003))
        _chip(stage, f"{path}/ComputeBow", materials, (x, y, height + 0.022), size * 0.48)

    return {
        "emissive_inputs": light_inputs,
        "last_update_time": -math.inf,
        "report": {
            "root": root,
            "world_units": "metres",
            "identity": "NVIDIA / ISAAC LAB 3.0 / Christmas Express",
            "official_logo_source": str(logo_path),
            "text_assets": str(asset_dir),
            "reused_festoon_bulbs": rebound_bulbs,
            "compute_parcels": 3,
            "entrance_arch": entrance,
            "separate_signboards": 0,
            "physical_collision_shapes_added": 0,
            "scope": "Visual branding for the train and MPM snow",
        },
    }


def update_festival_branding(bindings: dict, time: float) -> None:
    """Pulse two shared decorative materials at at most ten updates per second."""
    if time - bindings["last_update_time"] < 0.1:
        return
    for index, (attribute, color, base_emission) in enumerate(bindings["emissive_inputs"]):
        brightness = base_emission * (0.90 + 0.10 * math.sin(time * 1.6 + index * 1.7))
        attribute.Set(Gf.Vec3f(*color) * brightness)
    bindings["last_update_time"] = time
