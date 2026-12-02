# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared neutral snow material for static scenery and native live grains."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd, UsdShade

    from isaaclab.sim.spawners.materials.visual_materials_cfg import VisualMaterialCfg

SNOW_COLOR = (0.98, 0.98, 0.98)
SNOW_EMISSIVE_COLOR = (0.05, 0.05, 0.05)
SNOW_SPECULAR_COLOR = (0.012, 0.012, 0.012)
SNOW_ROUGHNESS = 1.0
SNOW_MATERIAL_PROFILE = "baseline"
RESTING_SNOW_TILE_M = 0.64
RESTING_SNOW_NORMAL_STRENGTH = 0.38
RESTING_SNOW_NORMAL = Path(__file__).with_name("assets") / "christmas_snow" / "resting_normal.png"
POWDER_SNOW_TILE_M = 0.184
POWDER_SNOW_NORMAL = RESTING_SNOW_NORMAL.with_name("powder_normal.png")


def set_snow_material_profile(profile: str) -> dict:
    """Select shared snow shading before any scenery or grain stage is authored."""
    global SNOW_MATERIAL_PROFILE
    diagnostics = snow_material_diagnostics(profile)
    SNOW_MATERIAL_PROFILE = profile
    return diagnostics


def snow_material_diagnostics(profile: str | None = None) -> dict:
    """Describe the shared opaque Preview Surface without a scattering claim."""
    profile = SNOW_MATERIAL_PROFILE if profile is None else profile
    if profile not in ("baseline", "transport", "powder"):
        raise ValueError(f"Unknown snow material profile: {profile!r}.")
    return {
        "profile": profile,
        "shader": "UsdPreviewSurface",
        "emissive_color": SNOW_EMISSIVE_COLOR if profile == "baseline" else (0.0, 0.0, 0.0),
        "intended_renderer": "RealTimePathTracing" if profile == "baseline" else "PathTracing",
        "diffuse_color": (0.94, 0.956, 0.973) if profile == "powder" else SNOW_COLOR,
        "specular_color": (0.024, 0.027, 0.030) if profile == "powder" else SNOW_SPECULAR_COLOR,
        "roughness": 0.86 if profile == "powder" else SNOW_ROUGHNESS,
        "physics_changes": False,
        "renderer_scattering_verified": False,
        "subsurface_scattering": False,
    }


def snow_render_settings(quality: str) -> dict[str, tuple[str, str | int | bool]]:
    """Return typed render-product settings for interactive preview or promo stills.

    The promo profile uses opaque-grain light transport with zero-emission snow
    from the ``transport`` material profile. It does not enable subsurface
    scattering. The scene visualizer explicitly accumulates to convergence;
    settings match the converged 64-sample comparison.
    """
    if quality == "preview":
        return {}
    if quality != "promo":
        raise ValueError(f"Unknown snow render quality: {quality!r}.")
    return {
        "omni:rtx:rendermode": ("Token", "PathTracing"),
        "omni:rtx:pt:limits:maxBounces": ("UInt", 16),
        "omni:rtx:pt:samplesPerPixel": ("UInt", 64),
        "omni:rtx:pt:samplesPerIteration": ("Int", 64),
        "omni:rtx:pt:radianceCache:enabled": ("Bool", False),
        "omni:rtx:pt:adaptiveSampling:enabled": ("Bool", False),
        "omni:rtx:quality": ("Int", 0),
    }


def create_snow_material(stage: Usd.Stage, prim_path: str, *, profile: str | None = None) -> UsdShade.Material:
    """Author the shared neutral opaque snow material.

    The main scenery and the renderer's separate grain stage call this same
    function. No display-color texture, primvar variation or geometry-specific
    brightness multiplier changes the shared material response.
    """
    from pxr import Sdf, UsdShade

    diagnostics = snow_material_diagnostics(profile)
    material = UsdShade.Material.Define(stage, prim_path)
    material.GetPrim().SetCustomDataByKey("christmas:snowProfile", diagnostics["profile"])
    material.GetPrim().SetCustomDataByKey("christmas:scatteringRendererVerified", False)
    shader = UsdShade.Shader.Define(stage, f"{prim_path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    for name, value in (
        ("diffuseColor", diagnostics["diffuse_color"]),
        ("emissiveColor", diagnostics["emissive_color"]),
        ("specularColor", diagnostics["specular_color"]),
    ):
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(value)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    for name, value in (
        ("roughness", diagnostics["roughness"]),
        ("metallic", 0.0),
        ("clearcoat", 0.0),
        ("opacity", 1.0),
    ):
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def create_resting_snow_material(
    stage: Usd.Stage, prim_path: str, *, profile: str | None = None, normal_path: Path | None = None
) -> UsdShade.Material:
    """Add projected surface detail to the shared snow shading."""
    from pxr import Sdf, UsdShade

    profile = SNOW_MATERIAL_PROFILE if profile is None else profile
    powder = profile == "powder"
    if normal_path is None:
        normal_path = POWDER_SNOW_NORMAL if powder else RESTING_SNOW_NORMAL
    material = create_snow_material(stage, prim_path, profile=profile)
    reader = UsdShade.Shader.Define(stage, f"{prim_path}/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, f"{prim_path}/NormalMap")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(normal_path.resolve())))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    strength = 1.0 if powder else RESTING_SNOW_NORMAL_STRENGTH
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2.0 * strength,) * 3 + (1.0,))
    texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-strength, -strength, 1.0 - 2.0 * strength, 0.0))
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    surface = UsdShade.Shader(stage.GetPrimAtPath(f"{prim_path}/Surface"))
    surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    return material


def create_snow_crystal_material(stage: Usd.Stage, prim_path: str) -> UsdShade.Material:
    """Author the reflective ice used on small, sparse facets."""
    from pxr import UsdShade

    material = create_snow_material(stage, prim_path, profile="transport")
    surface = UsdShade.Shader.Get(stage, f"{prim_path}/Surface")
    surface.GetInput("diffuseColor").Set((0.95, 0.97, 0.99))
    surface.GetInput("specularColor").Set((0.17, 0.19, 0.21))
    surface.GetInput("roughness").Set(0.17)
    return material


def set_resting_snow_uvs(mesh, projected_points, interpolation: str = "vertex") -> None:
    """Use projected world metres for a consistent texture scale and phase."""
    from pxr import Sdf, UsdGeom

    period = POWDER_SNOW_TILE_M if SNOW_MATERIAL_PROFILE == "powder" else RESTING_SNOW_TILE_M
    uv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation)
    uv.Set([(float(u) / period, float(v) / period) for u, v, *_ in projected_points])


def _spawn_snow_material(
    prim_path: str,
    cfg: VisualMaterialCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
) -> Usd.Prim:
    """Use the same material authoring for Isaac Lab's physical-point fallback."""
    from isaaclab.sim.utils.stage import get_current_stage

    return create_snow_material(get_current_stage(), prim_path).GetPrim()


def snow_visual_material_cfg() -> VisualMaterialCfg:
    """Return the standard visual-material spawner config for the snow shader."""
    from isaaclab.sim.spawners.materials.visual_materials_cfg import VisualMaterialCfg

    return VisualMaterialCfg(func=_spawn_snow_material)
