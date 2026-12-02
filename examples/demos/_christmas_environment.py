# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Original stylized winter sky, instanced fir trees and distant visual snow.

Call after scene creation and before ``sim.reset()``. RTX's camera configuration
must use ``background_color=None`` so its RenderProduct selects ``domeLight``.
The visible sky and fixed illumination use separate domes. Moving the clouds
does not change light on the robots. No near-field snow or collider is added.
"""

from __future__ import annotations

import hashlib
import math
from builtins import ExceptionGroup
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd

ENVIRONMENT_ROOT = "/World/ChristmasEnvironment"
SKY_DIMENSIONS = (1024, 512)
# Preserve the previous neutralized dome's measured solid-angle mean radiance,
# without retaining a photographic texture or its directional light variation.
ENVIRONMENT_LIGHT_COLOR = (0.795035844, 0.795035844, 0.795035844)
CHRISTMAS_LIGHTING_PROFILE = "soft_day"


def christmas_lighting_settings(profile: str | None = None) -> dict:
    """Return the selected winter sky, key and fill settings."""
    profile = CHRISTMAS_LIGHTING_PROFILE if profile is None else profile
    if profile == "winter_sun":
        return {
            **christmas_lighting_settings("soft_day"),
            "profile": profile,
            "key_intensity": 2200.0,
            "key_angle_degrees": 0.8,
            "fill_intensity": 250.0,
            "fill_color": (0.65, 0.78, 1.0),
        }
    if profile == "winter_glow":
        return {
            **christmas_lighting_settings("soft_day"),
            "profile": profile,
            "key_intensity": 2100.0,
            "key_color": (1.0, 0.88, 0.73),
            "key_angle_degrees": 14.0,
            "key_rotation": (0.0, 60.0, -28.0),
            "fill_intensity": 800.0,
            "fill_color": (0.67, 0.78, 0.95),
            "sky_horizon": (0.77, 0.83, 0.90),
            "sky_zenith": (0.29, 0.48, 0.70),
        }
    if profile == "christmas_evening":
        return {
            **christmas_lighting_settings("winter_glow"),
            "profile": profile,
            "key_intensity": 1725.0,
            "key_color": (1.0, 0.91, 0.76),
            "key_angle_degrees": 6.0,
            "key_rotation": (0.0, 69.0, -38.0),
            "fill_intensity": 585.0,
            "fill_color": (0.86, 0.89, 0.96),
            "sky_horizon": (0.94, 0.76, 0.63),
            "sky_zenith": (0.38, 0.47, 0.65),
        }
    if profile == "baseline":
        return {
            "profile": profile,
            "key_intensity": 2200.0,
            "key_color": (1.0, 1.0, 1.0),
            "key_angle_degrees": 12.0,
            "key_rotation": (0.0, 65.0, 0.0),
            "fill_intensity": 600.0,
            "fill_color": ENVIRONMENT_LIGHT_COLOR,
            "flat_sky_intensity": 300.0,
            "flat_sky_color": (1.0, 1.0, 1.0),
            "sky_horizon": (0.86, 0.90, 0.91),
            "sky_zenith": (0.42, 0.58, 0.69),
        }
    if profile == "soft_day":
        return {
            "profile": profile,
            "key_intensity": 1800.0,
            "key_color": (1.0, 0.98, 0.95),
            "key_angle_degrees": 35.0,
            "key_rotation": (0.0, 65.0, 0.0),
            "fill_intensity": 1000.0,
            "fill_color": ENVIRONMENT_LIGHT_COLOR,
            "flat_sky_intensity": 300.0,
            "flat_sky_color": (1.0, 1.0, 1.0),
            "sky_horizon": (0.70, 0.82, 0.92),
            "sky_zenith": (0.27, 0.49, 0.70),
        }
    raise ValueError(f"Unknown Christmas lighting profile: {profile!r}.")


def set_christmas_lighting_profile(profile: str) -> dict:
    """Select a look before decorations and environment are authored."""
    global CHRISTMAS_LIGHTING_PROFILE
    settings = christmas_lighting_settings(profile)
    CHRISTMAS_LIGHTING_PROFILE = profile
    return settings


def _sky_asset(cache_dir: Path, *, profile: str = "baseline") -> tuple[Path, dict]:
    """Cache a small original latlong gradient and broad cloud silhouettes."""
    import io

    import numpy as np
    from PIL import Image

    width, height = SKY_DIMENSIONS
    azimuth = (np.arange(width) + 0.5) * math.tau / width
    elevation = math.pi / 2.0 - (np.arange(height) + 0.5) * math.pi / height
    gradient = np.sin(np.maximum(elevation, 0.0))[:, None, None] ** 0.65
    settings = christmas_lighting_settings(profile)
    horizon, zenith = np.array(settings["sky_horizon"]), np.array(settings["sky_zenith"])
    linear = np.broadcast_to(horizon + gradient * (zenith - horizon), (height, width, 3)).copy()
    # Overlapping broad lobes keep the clouds graphic rather than photographic.
    cloud = np.zeros((height, width))
    # The story camera looks only a few degrees above the distant tree line.
    for longitude, altitude, span in ((0.3, 0.08, 0.55), (1.7, 0.11, 0.65), (3.1, 0.09, 0.50), (4.8, 0.12, 0.72)):
        for shift, rise, scale in ((-0.5, -0.01, 0.75), (0.0, 0.025, 1.0), (0.55, -0.005, 0.80)):
            dx = np.arctan2(np.sin(azimuth - longitude - shift * span), np.cos(azimuth - longitude - shift * span))
            ellipse = (dx[None] / (span * scale)) ** 2 + ((elevation[:, None] - altitude - rise) / (0.06 * scale)) ** 2
            cloud = np.maximum(cloud, np.clip((1.0 - ellipse) * 4.0, 0.0, 1.0))
    cloud *= cloud * (3.0 - 2.0 * cloud)
    linear += cloud[..., None] * (np.array((0.94, 0.955, 0.96)) - linear)
    # PNG is sRGB; encode the chosen linear radiance so native texture decoding
    # recovers it. The panorama has no photographed or externally fetched pixels.
    encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)
    pixels = np.rint(encoded.clip(0.0, 1.0) * 255.0).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", optimize=False, compress_level=6)
    data = buffer.getvalue()
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = {
        "baseline": "procedural_winter_sky_v2.png",
        "soft_day": "procedural_winter_sky_soft_day_v1.png",
        "winter_sun": "procedural_winter_sky_soft_day_v1.png",
        "winter_glow": "procedural_winter_sky_winter_glow_v1.png",
        "christmas_evening": "procedural_winter_sky_christmas_evening_v1.png",
    }[profile]
    path = cache_dir / filename
    if not path.exists() or path.read_bytes() != data:
        temporary = path.with_suffix(".png.part")
        temporary.write_bytes(data)
        temporary.replace(path)
    return path.resolve(), {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "dimensions": SKY_DIMENSIONS,
    }


def _add_distant_firs(stage: Usd.Stage, snow_material) -> dict:
    """Instance a distant evergreen belt without colliders or near-field cover."""
    import math
    import random

    from _christmas_decor import _tree

    from pxr import Gf, Sdf, UsdGeom, UsdShade

    root = f"{ENVIRONMENT_ROOT}/DistantFirs"
    instancer = UsdGeom.PointInstancer.Define(stage, root)
    prototypes = []
    for index, color in enumerate(((0.055, 0.115, 0.105), (0.070, 0.125, 0.120), (0.085, 0.140, 0.140))):
        materials = {"snow": snow_material}
        for name, diffuse in (("fir", color), ("wood", (0.12, 0.085, 0.065))):
            path = f"{ENVIRONMENT_ROOT}/TreeMaterials/{name}_{index}"
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(diffuse)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            materials[name] = material
        path = f"{root}/Prototypes/Fir_{index}"
        UsdGeom.Xform.Define(stage, path)
        _tree(stage, path, materials, 0.0, 0.0, 1.0)
        prototypes.append(Sdf.Path(path))
    instancer.CreatePrototypesRel().SetTargets(prototypes)
    rng = random.Random(20261111)
    positions, orientations, scales, indices = [], [], [], []
    for ring, (radius, count) in enumerate(((13.0, 32), (16.0, 36), (19.0, 40))):
        for index in range(count):
            angle = math.tau * (index + 0.37 * ring + rng.uniform(-0.22, 0.22)) / count
            distance = radius + rng.uniform(-0.6, 0.6)
            height = rng.uniform(2.5, 5.0)
            canopy_radius = rng.uniform(0.6, 1.2)
            yaw = rng.uniform(-math.pi, math.pi)
            positions.append((distance * math.cos(angle), distance * math.sin(angle), 0.0))
            orientations.append(Gf.Quath(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
            # Unit tree extends to z=.97, with a .309 m maximum scalloped radius.
            scales.append((canopy_radius / 0.309, canopy_radius / 0.309, height / 0.97))
            indices.append(ring)
    instancer.CreatePositionsAttr(positions)
    instancer.CreateOrientationsAttr(orientations)
    instancer.CreateScalesAttr(scales)
    instancer.CreateProtoIndicesAttr(indices)
    return {
        "instances": len(positions),
        "prototypes": len(prototypes),
        "ring_radii_m": [13.0, 16.0, 19.0],
        "height_range_m": [2.5, 5.0],
        "canopy_radius_range_m": [0.6, 1.2],
        "added_colliders": 0,
    }


def _add_alpine_backdrop(stage: Usd.Stage) -> dict:
    """Place two continuous, staggered ridgelines behind the village forest."""
    import numpy as np

    from pxr import Sdf, UsdGeom, UsdShade

    count = 128
    ridges = (
        ("Near", 37.0, 3.4, 0.0, (0.60, 0.71, 0.83)),
        ("Far", 72.0, 6.2, 1.8, (0.46, 0.59, 0.75)),
    )
    for name, radius, height, phase, color in ridges:
        points = []
        for radius_scale, height_scale in ((0.66, 0.0), (0.85, 0.30), (1.0, 1.0), (1.24, 0.0)):
            for index in range(count):
                angle = math.tau * index / count
                wave = math.cos(3.0 * angle + phase) + 0.36 * math.sin(7.0 * angle - phase)
                peak = max(0.40, 0.83 + 0.33 * wave + 0.16 * math.cos(11.0 * angle + phase))
                distance = radius * (radius_scale + 0.025 * wave)
                z = height * height_scale * peak - 0.06
                points.append((distance * math.cos(angle), distance * math.sin(angle), z))
        indices = []
        for row in range(3):
            for index in range(count):
                a = row * count + index
                b = row * count + (index + 1) % count
                indices.extend((a, a + count, b + count, b))
        path = f"{ENVIRONMENT_ROOT}/AlpineBackdrop/{name}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(points)
        rings = np.asarray(points).reshape(4, count, 3)
        around = np.roll(rings, -1, axis=1) - np.roll(rings, 1, axis=1)
        normals = np.cross(np.gradient(rings, axis=0), around)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        mesh.CreateNormalsAttr(normals.reshape(-1, 3).astype(np.float32))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateFaceVertexCountsAttr([4] * (len(indices) // 4))
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        material = UsdShade.Material.Define(stage, f"{path}/Snow")
        shader = UsdShade.Shader.Define(stage, f"{path}/Snow/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return {"ridges": len(ridges), "face_count": len(ridges) * 3 * count}


def configure_christmas_environment(
    stage: Usd.Stage,
    *,
    enabled: bool = True,
    cache_dir: str | Path = "outputs/christmas/environment_assets",
    background_intensity: float = 600.0,
    background_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lighting_intensity: float | None = None,
    lighting_profile: str | None = None,
    rotation_degrees: float = 0.0,
    sky_speed_degrees_per_second: float = 0.2,
) -> dict | None:
    """Add an original sky and forest, replacing the two flat dome lights.

    The generated sky has independent exposure and optional slow yaw animation.
    The hidden lighting dome has constant radiance. The existing broad
    directional key and warm chalet lights remain. Distant snow starts outside
    the existing 24 m square visual ground and never covers the physical bed.

    Returns:
        JSON-compatible asset provenance and authored lighting/geometry settings,
        or ``None`` when disabled. Disabling performs no asset I/O or USD edits.
    """
    if not enabled:
        return None

    from _christmas_snow_visuals import create_resting_snow_material, create_snow_material, set_resting_snow_uvs

    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    settings = christmas_lighting_settings(lighting_profile)
    lighting_intensity = settings["fill_intensity"] if lighting_intensity is None else lighting_intensity
    texture, texture_metadata = _sky_asset(Path(cache_dir), profile=settings["profile"])
    UsdGeom.Xform.Define(stage, ENVIRONMENT_ROOT)
    disabled_lights = []
    for path in ("/World/DomeLight", "/World/Christmas/Lighting/Sky"):
        light = UsdLux.DomeLight(stage.GetPrimAtPath(path))
        if light:
            light.CreateIntensityAttr(0.0)
            light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
            disabled_lights.append(path)
    domes = {}
    for name, intensity, color, visible, response in (
        ("Background", background_intensity, background_color, True, 0.0),
        ("Illumination", lighting_intensity, settings["fill_color"], False, 1.0),
    ):
        light = UsdLux.DomeLight.Define(stage, f"{ENVIRONMENT_ROOT}/{name}")
        light.CreateTextureFileAttr(Sdf.AssetPath(str(texture) if visible else ""))
        light.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        light.CreateIntensityAttr(intensity)
        light.CreateExposureAttr(0.0)
        light.CreateColorAttr(color)
        light.CreateDiffuseAttr(response)
        light.CreateSpecularAttr(response)
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(visible)
        # Native RTX already interprets this Z-up scene correctly. Adding
        # UsdLux's 90-degree Y-to-Z conversion rotates the horizon to the pole.
        UsdGeom.Xformable(light).AddRotateZOp().Set(rotation_degrees)
        domes[name] = {"intensity": intensity, "color": color, "visible_in_primary_ray": visible, "response": response}

    # Keep an explicitly selected environment profile consistent with the key
    # even if decorations were authored before the profile was selected.
    key = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Christmas/Lighting/Moon"))
    if key:
        key.CreateColorAttr(settings["key_color"])
        key.CreateIntensityAttr(settings["key_intensity"])
        key.CreateAngleAttr(settings["key_angle_degrees"])
        UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(*settings["key_rotation"]))

    if settings["profile"] == "christmas_evening":
        # Let the warm fixtures establish the cabin and the village entrance.
        for path, gain in (
            ("/World/Christmas/Chalet/PorchLight", 1.7),
            ("/World/Christmas/Chalet/InteriorLight", 1.2),
            ("/World/Christmas/Chalet/Fireplace/FireLight", 1.5),
            ("/World/Christmas/Chalet/Furniture/ReadingLantern/Light", 1.35),
            *((f"/World/Christmas/Lighting/Warm_{index}", 1.45) for index in range(4)),
        ):
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                intensity = prim.GetAttribute("inputs:intensity")
                intensity.Set(gain * intensity.Get())

    # Four distant quads meet the existing ground at its outer edge. They are
    # visual only, with the same snow shader and no overlap with simulated snow.
    inner, outer = 12.0, 200.0
    rectangles = (
        (-outer, outer, -outer, -inner),
        (-outer, outer, inner, outer),
        (-outer, -inner, -inner, inner),
        (inner, outer, -inner, inner),
    )
    points = [(x, y, 0.0) for x0, x1, y0, y1 in rectangles for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    ground = UsdGeom.Mesh.Define(stage, f"{ENVIRONMENT_ROOT}/DistantSnow")
    ground.CreatePointsAttr(points)
    ground.CreateFaceVertexCountsAttr([4] * 4)
    ground.CreateFaceVertexIndicesAttr(list(range(16)))
    ground.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    set_resting_snow_uvs(ground, points)
    resting_snow = create_resting_snow_material(stage, f"{ENVIRONMENT_ROOT}/RestingSnow")
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(resting_snow)
    material = create_snow_material(stage, f"{ENVIRONMENT_ROOT}/SnowMaterial")
    trees = _add_distant_firs(stage, material)
    mountains = _add_alpine_backdrop(stage) if settings["profile"] in ("winter_glow", "christmas_evening") else None
    return {
        "asset": "Original procedural winter sky and instanced fir trees",
        "source": "examples/demos/_christmas_environment.py",
        "external_assets": [],
        "network_requests": 0,
        "license": "BSD-3-Clause (generated from this demo's original source)",
        "texture_path": str(texture),
        "texture_sha256": texture_metadata["sha256"],
        "texture_bytes": texture_metadata["bytes"],
        "texture_dimensions": texture_metadata["dimensions"],
        "domes": domes,
        "lighting_profile": settings,
        "rotation_degrees": rotation_degrees,
        "disabled_flat_domes": disabled_lights,
        "background_source": "domeLight",
        "distant_visual_ground_half_extents": [inner, outer],
        "added_colliders": 0,
        "distant_firs": trees,
        "alpine_backdrop": mountains,
        "animation": {
            "sky_speed_degrees_per_second": sky_speed_degrees_per_second,
            "visible_sky_only": True,
            "illumination_fixed": True,
            "updates_at_render_cadence": True,
        },
    }


class ChristmasEnvironmentAnimation:
    """Rotate only the visible sky at render cadence, leaving illumination fixed.

    Create after ``sim.reset()``, call ``update(time)`` with simulation time, and
    ``close()`` before simulation shutdown. Setting the configured speed to zero
    disables registration. No particle, tree, texture or collider data is updated.
    """

    def __init__(self, sim, environment: dict | None):
        import numpy as np
        from isaaclab_visualizers.newton import NewtonRTXVisualizer

        self._resources = ExitStack()
        self._bindings = {}
        self._published = {}
        self._time = 0.0
        self._matrix = np.eye(4, dtype=np.float64)[None]
        self._angle = 0.0 if environment is None else environment["rotation_degrees"]
        self._speed = 0.0 if environment is None else environment["animation"]["sky_speed_degrees_per_second"]
        if self._speed == 0.0:
            return
        renderers = dict.fromkeys(
            renderer
            for visualizer in sim.visualizers
            if isinstance(visualizer, NewtonRTXVisualizer)
            for renderer in visualizer._renderers
        )
        for renderer in renderers:
            path = f"{ENVIRONMENT_ROOT}/Background"
            if renderer._use_ovstage:
                binding = self._resources.enter_context(renderer.scene.query([path]))
            else:
                from ovrtx import Semantic

                binding = renderer.backend.renderer.bind_attribute([path], "omni:xform", semantic=Semantic.XFORM_MAT4x4)
                self._resources.callback(binding.unbind)
            self._bindings[renderer] = binding
            renderer.geometry_callbacks[self] = self._publish

    def update(self, time: float) -> None:
        """Store simulation time; publication occurs only when a view renders."""
        self._time = time

    def _publish(self, renderer) -> None:
        if self._published.get(renderer) == self._time:
            return
        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("RTX renders failed before sky animation", errors)
        angle = math.radians(self._angle + self._speed * self._time)
        cosine, sine = math.cos(angle), math.sin(angle)
        self._matrix[0, :2, :2] = ((cosine, sine), (-sine, cosine))
        binding = self._bindings[renderer]
        if renderer._use_ovstage:
            import ovstage
            from isaaclab_ov.stage import xform_tensor_from_numpy

            renderer.scene.stage.write_attribute(
                binding,
                "omni:xform",
                ordinal=renderer.scene.ordinal,
                tensors=xform_tensor_from_numpy(self._matrix),
                is_array=False,
                semantic=ovstage.AttributeSemantic.MATRIX,
            ).wait()
        else:
            binding.write(self._matrix)
        self._published[renderer] = self._time

    def close(self) -> None:
        """Release borrowed callbacks and native attribute bindings."""
        for renderer in self._bindings:
            renderer.geometry_callbacks.pop(self, None)
        self._resources.close()
        self._bindings.clear()
        self._published.clear()
