# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare RTX snow representations on one recorded Isaac Lab Newton MPM state.

Pass a recorded snow NPZ containing ``positions`` and ``radii`` in metres::

    uv run --no-sync python examples/demos/christmas_snow_rendering.py \
        saved_mpm_state.npz --output outputs/snow_lookdev

The default crop covers the retained-track section in the Christmas village
snapshot. All overview variants share the camera, light, and physical state.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import time
from pathlib import Path

import newton
import numpy as np
import ovrtx
import ovstage
import warp as wp
from _christmas_snow_visuals import (
    POWDER_SNOW_TILE_M,
    create_resting_snow_material,
    create_snow_crystal_material,
    create_snow_material,
)
from newton.geometry import ParticleSurface
from newton.solvers import SolverImplicitMPM
from ovrtx import Device, PrimMode, Renderer, RendererConfig, Semantic, TextureStreamingMode
from PIL import Image

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender, UsdShade, Vt

_PRODUCT = "/Render/Product"
_COLOR = "/Render/Color"


def read_patch(snapshot: Path, center: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Crop the walking bed, with a margin around the photographed area."""
    with np.load(snapshot, allow_pickle=False) as data:
        positions = data["positions"] - np.array((*center, 0.0), dtype=np.float32)
        radii = data["radii"]
    inside = (np.abs(positions) < (0.37, 0.45, 0.062)).all(axis=1) & (positions[:, 2] < 0.027) & (radii > 0.0)
    if not inside.any():
        raise ValueError("The selected crop has no snow particles.")
    return positions[inside].astype(np.float32), radii[inside].astype(np.float32)


def write_powder_normals(path: Path) -> None:
    """Create repeatable millimetre-scale optical texture in metres."""
    size = 768
    rng = np.random.default_rng(151)
    heights = np.zeros((size, size), dtype=np.float32)
    for cells, amplitude in ((28, 0.000090), (61, 0.000059), (127, 0.000026)):
        lattice = rng.normal(size=(cells, cells))
        coordinate = np.arange(size) * cells / size
        lower = coordinate.astype(int)
        upper = (lower + 1) % cells
        fraction = coordinate - lower
        weight = fraction * fraction * (3.0 - 2.0 * fraction)
        rows = lattice[:, lower] * (1.0 - weight) + lattice[:, upper] * weight
        heights += amplitude * (rows[lower] * (1.0 - weight[:, None]) + rows[upper] * weight[:, None])
    derivative = []
    for axis in (1, 0):
        derivative.append(-(np.roll(heights, -1, axis) - np.roll(heights, 1, axis)) * (0.5 * size / POWDER_SNOW_TILE_M))
    normals = np.stack((*derivative, np.ones_like(heights)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    Image.fromarray(np.round((normals[::-1] + 1.0) * 127.5).astype(np.uint8)).save(path)


def powder_material(stage: Usd.Stage, normal_path: Path) -> UsdShade.Material:
    """Shade the reconstructed bulk with fine detail and broad white highlights."""
    return create_resting_snow_material(stage, "/World/Looks/Powder", profile="powder", normal_path=normal_path)


def scattering_material(stage: Usd.Stage, normal_path: Path) -> UsdShade.Material:
    """Test shallow scattering on the closed Newton density mesh."""
    path = "/World/Looks/ScatteringSnow"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    mdl_path = Path(ovrtx.__file__).parent / "bin/library/mdl/Base/OmniSurface.mdl"
    shader.SetSourceAsset(str(mdl_path), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
    for name, value in (
        ("diffuse_reflection_color", (0.94, 0.956, 0.973)),
        ("subsurface_scattering_color", (0.69, 0.83, 1.0)),
    ):
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*value))
    shader.CreateInput("enable_diffuse_transmission", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("geometry_normal_image", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(normal_path)))
    for name, value in (
        ("diffuse_reflection_weight", 0.92),
        ("diffuse_reflection_roughness", 0.28),
        ("specular_reflection_ior", 1.31),
        ("specular_reflection_weight", 0.38),
        ("specular_reflection_roughness", 0.76),
        ("subsurface_weight", 0.32),
        ("subsurface_scale", 0.003),
        ("subsurface_anisotropy", 0.25),
        ("geometry_normal_strength", 0.9),
        ("geometry_normal_roughness_strength", 0.0),
    ):
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
    output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for name in ("surface", "volume", "displacement"):
        material.CreateOutput(f"mdl:{name}", Sdf.ValueTypeNames.Token).ConnectToSource(output)
    return material


def author_triangles(stage, path, vertices, triangles, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(triangles, dtype=np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def author_crystals(stage, vertices, triangles, normals, density: float) -> int:
    """Scatter a few reflective facets on exposed faces, weighted by surface area."""
    points = vertices[triangles]
    up = normals[triangles, 2].mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    area[(up < 0.65) | (points[:, :, 2].mean(axis=1) < 0.005)] = 0.0
    count = min(12_000, int(area.sum() * density))
    if count == 0:
        return 0
    rng = np.random.default_rng(841)
    faces = rng.choice(len(triangles), size=count, p=area.astype(np.float64) / area.sum(dtype=np.float64))
    uv = rng.uniform(size=(count, 2))
    uv[uv.sum(axis=1) > 1.0] = 1.0 - uv[uv.sum(axis=1) > 1.0]
    samples = points[faces]
    centers = samples[:, 0] + (samples[:, 1] - samples[:, 0]) * uv[:, :1] + (samples[:, 2] - samples[:, 0]) * uv[:, 1:]
    centers[:, 2] += 0.00028
    scale = rng.uniform(0.00023, 0.00065, (count, 1))
    angle = rng.uniform(0.0, 2.0 * np.pi, count)
    tangent = np.column_stack((np.cos(angle), np.sin(angle), rng.normal(0.0, 0.32, count)))
    bitangent = np.column_stack((-np.sin(angle), np.cos(angle), rng.normal(0.0, 0.32, count)))
    crystals = np.stack((centers - scale * tangent, centers + scale * tangent, centers + scale * bitangent), axis=1)
    author_crystal_facets(stage, crystals)
    return count


def author_crystal_facets(stage: Usd.Stage, crystals: np.ndarray) -> None:
    """Author the same reflective ice material for static and tracked facets."""
    material = create_snow_crystal_material(stage, "/World/Looks/Crystal")
    faces = np.arange(crystals.size // 3).reshape(-1, 3)
    author_triangles(stage, "/World/Crystals", crystals.reshape(-1, 3), faces, material)


def sample_grains(positions: np.ndarray, radii: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Sample sixteen Newton render grains on each exposed simulation parcel."""
    cells = np.floor((positions[:, :2] - positions[:, :2].min(axis=0)) / 0.015).astype(int)
    shape = tuple(cells.max(axis=0) + 1)
    cell_top = np.full(shape, -np.inf, dtype=np.float32)
    np.maximum.at(cell_top, tuple(cells.T), positions[:, 2])
    exposed = positions[:, 2] >= cell_top[tuple(cells.T)] - 0.014
    positions, radii = positions[exposed], radii[exposed]
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particles(
        positions.tolist(), [(0.0, 0.0, 0.0)] * len(positions), (300.0 * (2 * radii) ** 3).tolist(), radii.tolist()
    )
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(model, SolverImplicitMPM.Config())
    grains = solver.sample_render_grains(model.state(), 16).numpy().reshape(-1, 3)
    widths = np.repeat(2.0 * radii / np.cbrt(16.0), 16).astype(np.float32)
    return grains, widths


def create_stage(spp: int) -> tuple[Usd.Stage, UsdGeom.Camera]:
    """Build a low-angle winter lighting rig and a fixed RTX render product."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateIntensityAttr(280.0)
    dome.CreateColorAttr(Gf.Vec3f(0.78, 0.87, 1.0))
    key = UsdLux.DistantLight.Define(stage, "/World/Sun")
    key.CreateIntensityAttr(1700.0)
    key.CreateAngleAttr(4.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.89))
    direction = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(0.83, -0.43, -0.38))
    key.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(direction.GetQuat())
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.001, 20.0))
    product = UsdRender.Product.Define(stage, _PRODUCT)
    product.CreateCameraRel().SetTargets([camera.GetPath()])
    product.CreateResolutionAttr(Gf.Vec2i(1100, 720))
    color = UsdRender.Var.Define(stage, _COLOR)
    color.CreateSourceNameAttr("LdrColor")
    product.CreateOrderedVarsRel().SetTargets([color.GetPath()])
    prim = product.GetPrim()
    prim.CreateAttribute("deviceIds", Sdf.ValueTypeNames.UIntArray).Set([0])
    for name, dtype, value in (
        ("rendermode", Sdf.ValueTypeNames.Token, "PathTracing"),
        ("pt:samplesPerPixel", Sdf.ValueTypeNames.UInt, spp),
        ("pt:samplesPerIteration", Sdf.ValueTypeNames.Int, min(16, spp)),
        ("pt:limits:maxBounces", Sdf.ValueTypeNames.UInt, 10),
        ("pt:radianceCache:enabled", Sdf.ValueTypeNames.Bool, False),
        ("pt:adaptiveSampling:enabled", Sdf.ValueTypeNames.Bool, False),
    ):
        prim.CreateAttribute(f"omni:rtx:{name}", dtype).Set(value)
    floor = UsdGeom.Cube.Define(stage, "/World/Backing")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.077))
    floor.AddScaleOp().Set(Gf.Vec3f(1.8, 1.8, 0.054))
    material = create_snow_material(stage, "/World/Looks/Backing", profile="transport")
    UsdShade.Shader.Get(stage, "/World/Looks/Backing/Surface").GetInput("diffuseColor").Set(Gf.Vec3f(0.18, 0.22, 0.26))
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(material)
    return stage, camera


def render(renderer, stage, path) -> float:
    start = time.perf_counter()
    renderer.open_usd_from_string(stage.GetRootLayer().ExportToString())
    renderer.write_attribute(
        [_PRODUCT],
        "omni:rtx:rendermode",
        ["PathTracing"],
        semantic=Semantic.TOKEN_STRING,
        prim_mode=PrimMode.MUST_EXIST,
    )
    renderer.reset()
    for _ in range(24):
        result = renderer.step({_PRODUCT}, 0.0)
        frame = result[_PRODUCT].frames[-1]
        if frame.converged:
            with frame.render_vars[_COLOR].map(device=Device.CPU) as mapped:
                pixels = np.from_dlpack(mapped).copy()
            Image.fromarray(pixels[..., :3]).save(path)
            return time.perf_counter() - start
    raise RuntimeError("RTX path tracing did not converge.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--center", type=float, nargs=2, default=(-1.315, 0.205))
    parser.add_argument("--spp", type=int, default=48)
    parser.add_argument("--kernel_radius", type=float, default=0.021)
    parser.add_argument("--mesh_voxel_size", type=float, default=0.0035)
    parser.add_argument("--crystals_per_m2", type=float, default=4200.0)
    args = parser.parse_args()
    if not 1 <= args.spp <= 256:
        parser.error("--spp must be between 1 and 256.")
    if not np.isfinite(args.crystals_per_m2) or args.crystals_per_m2 < 0.0:
        parser.error("--crystals_per_m2 must be finite and nonnegative.")
    args.output.mkdir(parents=True, exist_ok=True)
    args.output = args.output.resolve()
    device = "cuda:0"
    positions, radii = read_patch(args.snapshot, tuple(args.center))
    density = ParticleSurface(
        voxel_size=args.mesh_voxel_size,
        kernel_radius=args.kernel_radius,
        threshold=0.30,
        smooth_lambda=0.0,
        device=device,
    )
    mesh = density.extract(
        wp.array(positions, dtype=wp.vec3, device=device), wp.array(radii, dtype=float, device=device)
    )
    vertices, indices, normals = (array.numpy() for array in mesh.to_arrays())
    triangles = indices.reshape(-1, 3)
    grains, widths = sample_grains(positions, radii, device)
    print(
        f"{len(positions)} source particles, {len(triangles)} density triangles, {len(grains)} render grains",
        flush=True,
    )
    stage, camera = create_stage(args.spp)
    camera_transform = camera.AddTransformOp()
    camera_transform.Set(Gf.Matrix4d().SetLookAt((0.27, -0.30, 0.22), (0.0, 0.012, 0.014), (0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(33.0)
    original = create_snow_material(stage, "/World/Looks/Neutral", profile="transport")
    surface = author_triangles(stage, "/World/Snow", vertices, triangles, original)
    surface.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    surface.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    uv = UsdGeom.PrimvarsAPI(surface.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(vertices[:, :2] / POWDER_SNOW_TILE_M)))
    points = UsdGeom.Points.Define(stage, "/World/Grains")
    points.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(grains))
    points.CreateWidthsAttr(Vt.FloatArray.FromNumpy(widths))
    UsdShade.MaterialBindingAPI.Apply(points.GetPrim()).Bind(original)
    normal_path = args.output / "powder_normal.png"
    write_powder_normals(normal_path)
    candidate = powder_material(stage, normal_path)
    scattering = scattering_material(stage, normal_path)
    count = author_crystals(stage, vertices, triangles, normals, args.crystals_per_m2)
    crystals = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Crystals"))
    if crystals:
        crystals.MakeInvisible()
    points.MakeInvisible()

    # The native renderer loads the OpenSubdiv CPU plug-in on this standalone path.
    dependency = Path(ovstage.__file__).parent / "bin/plugins/libosdCPU.so.3.6.0"
    if dependency.exists():
        ctypes.CDLL(str(dependency))
    renderer = Renderer(
        RendererConfig(
            active_cuda_gpus="0",
            log_level="warn",
            keep_system_alive=True,
            texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS,
            log_file_path=str(args.output / "renderer.log"),
            suppress_deprecation_warnings=True,
        )
    )
    timings = {}
    try:
        timings["smooth"] = render(renderer, stage, args.output / "smooth.png")
        surface.MakeInvisible()
        points.MakeVisible()
        timings["grains"] = render(renderer, stage, args.output / "grains.png")
        surface.MakeVisible()
        points.MakeInvisible()
        binding = UsdShade.MaterialBindingAPI.Apply(surface.GetPrim())
        binding.Bind(candidate)
        timings["powder"] = render(renderer, stage, args.output / "powder.png")
        if crystals:
            crystals.MakeVisible()
        timings["crystals"] = render(renderer, stage, args.output / "crystals.png")
        binding.Bind(scattering)
        timings["scattering"] = render(renderer, stage, args.output / "scattering.png")
        binding.Bind(candidate)
        camera_transform.Set(
            Gf.Matrix4d().SetLookAt((0.115, -0.100, 0.094), (0.015, 0.030, 0.013), (0, 0, 1)).GetInverse()
        )
        camera.GetFocalLengthAttr().Set(25.0)
        timings["macro"] = render(renderer, stage, args.output / "macro.png")
    finally:
        renderer.destroy()
    proof = {
        "source": str(args.snapshot),
        "center_m": args.center,
        "physics_steps": 0,
        "selected_positions_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
        "physics_particles": len(positions),
        "surface_triangles": len(triangles),
        "visible_sampled_grains": len(grains),
        "crystal_facets": count,
        "mesh_voxel_size_m": args.mesh_voxel_size,
        "density_kernel_m": args.kernel_radius,
        "spp": args.spp,
        "render_seconds_including_upload": timings,
    }
    (args.output / "comparison.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    main()
