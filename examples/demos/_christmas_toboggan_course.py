# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Banked alpine toboggan run for the continuous Christmas village story."""

from __future__ import annotations

import math
from functools import cache, partial

import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

COURSE_ROOT = "/World/AlpineToboggan"
COURSE_COLLIDER_PATTERN = f"{COURSE_ROOT}/Terrain"
COURSE_RELEASE_SECONDS = 11.56
COURSE_RUNNER_HALF_GAUGE = 0.190
_START_DISTANCE = 0.50
_GROOVE_HALF_WIDTH = 0.055
_GROOVE_RIM_WIDTH = 0.045
_MOUNTAIN_NORTH_EDGE = -2.0
_RUNOUT_CREST_LENGTH = 0.32
_RUNOUT_CURVATURE = 0.26
_FINISH_LENGTH = 2.24
_BRAKE_LENGTH = 1.15
_HULL_DEPTH = 0.085

# A gentle initial traverse, broad left turn, right-to-left S, and uphill runout.
_ROUTE = np.array(
    (
        (-1.15, -4.66),
        (-2.10, -5.24),
        (-3.49, -5.68),
        (-5.45, -6.03),
        (-6.90, -8.08),
        (-4.80, -10.25),
        (-2.05, -9.65),
        (0.30, -7.45),
        (2.95, -8.85),
        (5.75, -8.22),
        (5.45, -5.35),
        (4.25, -3.46),
        (3.00, -2.92),
        (2.15, -2.80),
    )
)
_KNOTS = np.r_[np.zeros(3), np.arange(len(_ROUTE) - 2), np.full(3, len(_ROUTE) - 3)]
_CENTER = BSpline(_KNOTS, _ROUTE, 3)
_PARAMS = np.linspace(0.0, len(_ROUTE) - 3, 8193)
_CENTERS = _CENTER(_PARAMS)
_ARCS = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(_CENTERS, axis=0), axis=1))]
COURSE_LENGTH = float(_ARCS[-1])
_GRADE_ARCS = (
    0.0,
    0.55,
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    12.0,
    14.0,
    16.0,
    17.5,
    19.0,
    20.3,
    22.0,
    23.7,
    25.25,
    COURSE_LENGTH - 1.05,
    COURSE_LENGTH,
)
_GRADE_Z = (
    4.85,
    4.72,
    4.20,
    3.29,
    2.90,
    2.56,
    2.03,
    1.72,
    1.56,
    1.34,
    1.152,
    0.956,
    0.775,
    0.56,
    0.25,
    0.07,
    0.045,
    0.15,
)
_GRADE = CubicSpline(_GRADE_ARCS, _GRADE_Z, bc_type=((1, -0.19), (1, 0.22)))
_RUNOUT_START = COURSE_LENGTH - 1.8


_BANK_ARCS = np.linspace(0.0, COURSE_LENGTH, 1401)
_bank_parameter = np.interp(_BANK_ARCS, _ARCS, _PARAMS)
_bank_tangent, _bank_second = _CENTER(_bank_parameter, 1), _CENTER(_bank_parameter, 2)
_bank_curvature = _bank_tangent[:, 0] * _bank_second[:, 1] - _bank_tangent[:, 1] * _bank_second[:, 0]
_bank_curvature /= np.linalg.norm(_bank_tangent, axis=-1) ** 3
_BANK_CURVATURE = gaussian_filter1d(_bank_curvature, 0.52 / (_BANK_ARCS[1] - _BANK_ARCS[0]))


def _smoothstep(progress: float | np.ndarray) -> float | np.ndarray:
    progress = np.clip(progress, 0.0, 1.0)
    return progress * progress * (3.0 - 2.0 * progress)


def _crest_rise(distance: float | np.ndarray) -> float | np.ndarray:
    """Round off the uphill grade as it reaches the top of the mound."""
    progress = np.clip(distance / _RUNOUT_CREST_LENGTH, 0.0, 1.0)
    final_grade = _GRADE(COURSE_LENGTH, 1) + _RUNOUT_CURVATURE * (COURSE_LENGTH - _RUNOUT_START)
    return final_grade * _RUNOUT_CREST_LENGTH * (progress - 0.5 * progress**2)


def course_frame(distance: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the route origin, forward direction, left direction and bank slope."""
    distance = np.clip(distance, 0.0, COURSE_LENGTH)
    parameter = np.interp(distance, _ARCS, _PARAMS)
    xy = _CENTER(parameter)
    first = _CENTER(parameter, 1)
    ds = np.linalg.norm(first, axis=-1)
    forward = first / ds[..., None]
    left = np.stack((-forward[..., 1], forward[..., 0]), axis=-1)
    curvature = np.interp(distance, _BANK_ARCS, _BANK_CURVATURE)
    # The track climbs the side of a snowbank so the sled spends its remaining
    # kinetic energy gaining height. The added grade starts with zero slope.
    runout_distance = np.maximum(distance - _RUNOUT_START, 0.0)
    height = _GRADE(distance) + 0.5 * _RUNOUT_CURVATURE * runout_distance**2
    nominal_speed_squared = 2 * 9.81 * np.maximum(0.0, _GRADE(_START_DISTANCE) - height - 0.108 * distance)
    modulation = np.minimum(1.0, np.maximum(0.0, (distance - 0.75) / 1.0))
    bank = (
        -0.83
        * np.tanh(nominal_speed_squared * curvature / (0.83 * 9.81))
        * modulation
        * np.clip((COURSE_LENGTH - distance - 0.60) / 3.0, 0.0, 1.0)
    )
    return np.concatenate((xy, height[..., None]), axis=-1), forward, left, bank


def course_surface(distance: float | np.ndarray, offset: float | np.ndarray) -> np.ndarray:
    """Evaluate the same bed used by the rendered surface and collision shapes."""
    distance, offset = np.broadcast_arrays(distance, offset)
    origin, _, left, bank = course_frame(distance)
    shoulder = (0.68 * abs(offset / 0.93) ** 2.7) * np.minimum(1.0, (COURSE_LENGTH - distance) / 0.65)
    # A rigid runner gauge is constant in the tilted surface frame. Its
    # horizontal projection narrows with the banking.
    half_gauge = COURSE_RUNNER_HALF_GAUGE / np.hypot(1.0, bank)
    runner_clearance = np.abs(np.abs(offset) - half_gauge)
    rim = np.clip((runner_clearance - _GROOVE_HALF_WIDTH) / _GROOVE_RIM_WIDTH, 0.0, 1.0)
    reversal = np.clip((distance - 11.2) / 1.55, 0.0, 1.0) * np.clip((23.0 - distance) / 1.50, 0.0, 1.0)
    groove = np.minimum(1.0, (COURSE_LENGTH - distance) / 0.55)
    lip = (0.061 - 0.029 * reversal) * rim * groove * np.clip((0.39 - abs(offset)) / 0.075, 0.0, 1.0)
    height = origin[..., 2] + bank * offset + shoulder + lip
    xy = origin[..., :2] + left * offset[..., None]
    return np.concatenate((xy, height[..., None]), axis=-1)


def _course_offsets(distance):
    """Tessellate the width exactly through each bank's projected groove rim."""
    bank = np.asarray(course_frame(distance)[3])
    half_gauge = COURSE_RUNNER_HALF_GAUGE / np.hypot(1.0, bank)
    half_rim = _GROOVE_HALF_WIDTH + _GROOVE_RIM_WIDTH
    positive = half_gauge[..., None] + np.array((-half_rim, -_GROOVE_HALF_WIDTH, _GROOVE_HALF_WIDTH, half_rim))
    shoulder = np.broadcast_to(np.array((0.42, 0.93)), (*bank.shape, 2))
    return np.concatenate((-shoulder[..., ::-1], -positive[..., ::-1], positive, shoulder), axis=-1)


@cache
def _course_tree() -> cKDTree:
    return cKDTree(_CENTERS)


def course_progress(position: np.ndarray) -> tuple[float, float]:
    """Measure nearest arc length and signed lateral displacement from a sled position."""
    xy = np.asarray(position)[:2]
    _, index = _course_tree().query(xy)
    origin, _, left, _ = course_frame(_ARCS[index])
    return float(_ARCS[index]), float(np.dot(xy - origin[:2], left))


def toboggan_start_pose() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Pose the runners along the release grade with positive local Y downhill."""
    origin, forward, left, _ = course_frame(_START_DISTANCE)
    slope = _GRADE(_START_DISTANCE, 1)
    forward = np.r_[forward, slope] / math.hypot(1.0, slope)
    right = np.r_[-left, 0.0]
    up = np.cross(right, forward)
    return tuple(origin + 0.014 * up), tuple(Rotation.from_matrix(np.column_stack((right, forward, up))).as_quat())


def _bed_hull_vertices(surface: np.ndarray) -> np.ndarray:
    roof = surface.reshape(-1, 3)
    return np.concatenate((roof, roof - (0.0, 0.0, _HULL_DEPTH)))


def _merged_collision_sections(arcs: np.ndarray, surface: np.ndarray):
    """Join nearly straight stretches while retaining each groove's cross section."""
    # Sample the original two roof triangles, including their edges. Hull
    # vertices alone cannot bound the rise of a bridged concave surface.
    weights = np.array([(a / 5, b / 5, (5 - a - b) / 5) for a in range(6) for b in range(6 - a)])
    for cross in range(surface.shape[1] - 1):
        strip = surface[:, cross : cross + 2]
        centers = strip[:, :, :2].mean(axis=1)
        height_tolerance = 0.0035 if 2 <= cross <= 8 else 0.015
        roof_samples = []
        for ring in range(len(arcs) - 1):
            vertices = _bed_hull_vertices(strip[ring : ring + 2])
            reference = ConvexHull(vertices)
            triangles = vertices[reference.simplices[reference.equations[:, 2] > 1e-8]]
            roof_samples.append((weights @ triangles).reshape(-1, 3))

        first = 0
        while first < len(arcs) - 1:
            for last in range(min(first + 6, len(arcs) - 1), first + 1, -1):
                chord = np.linspace(centers[first], centers[last], last - first + 1)
                if np.linalg.norm(centers[first : last + 1] - chord, axis=-1).max() > 0.031:
                    continue
                vertices = _bed_hull_vertices(strip[first : last + 1])
                hull = ConvexHull(vertices)
                roof = hull.equations[hull.equations[:, 2] > 1e-8]
                samples = np.concatenate(roof_samples[first:last])
                heights = (-(samples[:, :2] @ roof[:, :2].T + roof[:, 3]) / roof[:, 2]).min(axis=1)
                if (heights - samples[:, 2]).max() <= height_tolerance:
                    break
            else:
                last = first + 1
                vertices = _bed_hull_vertices(strip[first : last + 1])
            yield arcs[first], arcs[last], vertices
            first = last


def _collision_sections(*, simplify_colliders: bool = False):
    """Yield closed hulls for the bed and the original snow-coupled finish."""
    grade_samples = np.linspace(0.0, COURSE_LENGTH, math.ceil(COURSE_LENGTH / 0.23) + 1)
    offsets = _course_offsets(grade_samples)
    surface = course_surface(grade_samples[:, None], offsets)
    if simplify_colliders:
        finish_start = np.searchsorted(grade_samples, COURSE_LENGTH - _FINISH_LENGTH, side="right") - 1
        yield from _merged_collision_sections(grade_samples[: finish_start + 1], surface[: finish_start + 1])
        grade_samples = grade_samples[finish_start:]
        surface = surface[finish_start:]
    for index, (first, last) in enumerate(zip(grade_samples[:-1], grade_samples[1:], strict=True)):
        for cross in range(offsets.shape[1] - 1):
            yield first, last, _bed_hull_vertices(surface[index : index + 2, cross : cross + 2])


def course_camera_view(distance: float, position: np.ndarray) -> np.ndarray:
    """Follow the sled from above the outer bank, keeping its next curve in view."""
    trailing_distance = distance - 1.12
    rear, forward, left, _ = course_frame(trailing_distance)
    ahead, _, _, _ = course_frame(distance + 1.10)
    position = np.asarray(position)
    # Follow above the trough, keeping the runners in view over the outer bank.
    rear -= max(0.0, -trailing_distance) * np.r_[forward, 0.0]
    eye = rear + (*(-0.72 * left), 1.83)
    target = 0.77 * position + 0.23 * ahead + (0.0, 0.0, 0.18)
    return np.stack((eye, target))


def sample_course_finish(voxel_size: float) -> np.ndarray:
    """Sample a small physical powder drift across the broad, uphill runout."""
    spacing = voxel_size / 2.0
    axis = np.arange(-0.43 + spacing / 2, 0.43, spacing)
    across = np.arange(-0.235 + spacing / 2, 0.235, spacing)
    u, v = np.moveaxis(np.stack(np.meshgrid(axis, across, indexing="ij"), axis=-1).reshape(-1, 2), -1, 0)
    depth = 0.036 * np.maximum(0.0, 1.0 - (u / 0.43) ** 2 - (v / 0.235) ** 2)
    layers = np.floor(depth / spacing).astype(int)
    columns = np.repeat(np.arange(len(layers)), layers)
    levels = np.arange(len(columns)) - np.repeat(np.cumsum(layers) - layers, layers)
    rng = np.random.default_rng(42689)
    jitter = rng.uniform(-0.16, 0.16, size=(len(columns), 3)) * spacing
    points = course_surface(COURSE_LENGTH - 1.35 + u[columns] + jitter[:, 0], v[columns] + jitter[:, 1])
    # Leave the first particle layer above the rigid contact offset and let it settle naturally.
    points[:, 2] += (levels + 1.22) * spacing + jitter[:, 2]
    return points.astype(np.float32)


def create_toboggan_course_cfg(*, simplify_colliders: bool = False):
    """Register the course's authored static scenery and its closed collision hulls."""
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    return AssetBaseCfg(
        prim_path=COURSE_ROOT,
        spawn=SpawnerCfg(func=partial(_spawn_course, simplify_colliders=simplify_colliders)),
        collision_group=-1,
    )


def configure_toboggan_course_physics(physics) -> None:
    """Solve the entire course rigidly, and share only the snow-covered finish with MPM."""
    coupled = physics.solver_cfg
    rigid = next(entry for entry in coupled.entries if entry.name == "robots")
    rigid.bodies.extend((COURSE_COLLIDER_PATTERN, f"{COURSE_ROOT}/Finish"))
    for proxy in coupled.proxies:
        if proxy.source == "robots" and proxy.destination == "snow":
            proxy.bodies.append(f"{COURSE_ROOT}/Finish")
            break


def _surface_mesh(stage, path, vertices, faces, material, *, snow_texture=False):
    """Author a shared tin mesh with smooth rendering at its sampled normals."""
    from pxr import UsdGeom, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(vertices.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        triangle_normals = np.cross(b - a, c - a)
        normals = np.zeros_like(vertices)
        for side in faces.T:
            np.add.at(normals, side, triangle_normals)
        normals /= np.maximum(1.0e-9, np.linalg.norm(normals, axis=-1, keepdims=True))
        mesh.CreateNormalsAttr(normals.tolist())
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if snow_texture:
        from _christmas_snow_visuals import set_resting_snow_uvs

        set_resting_snow_uvs(mesh, vertices)
    return mesh


def _triangles_for_grid(rings, vertices_per_ring):
    rows = np.arange(rings * vertices_per_ring).reshape(rings, vertices_per_ring)
    a, b = rows[:-1, :-1], rows[1:, :-1]
    return np.stack((a, b, b + 1, a, b + 1, a + 1), axis=-1).reshape(-1, 3)


def _side_talus_height(xy, railway_tree):
    """Blend the snow-cut bank into the railway landscape without filling the rails."""
    from _christmas_village_boardwalk import station_apron_distance

    distance_to_course, index = _course_tree().query(xy)
    origins, forward, left, _ = course_frame(_ARCS[index])
    offset = np.einsum("ni,ni->n", xy - origins[:, :2], left)
    along = np.einsum("ni,ni->n", xy - origins[:, :2], forward)
    signed_z = course_surface(_ARCS[index], np.sign(offset) * 0.93)[:, 2]
    x, y = xy.T
    # Broad sloping shoulders taper towards the ground. Keep the main village
    # side steep, and keep the dips through the release and runout open.
    width = 2.2 + 0.65 * np.sin(0.59 * x - 0.33 * y) + 0.29 * np.sin(1.22 * y + x)
    outer = np.clip((distance_to_course - 0.77) / width, 0.0, 1.0)
    rail_clearance = railway_tree.query(xy)[0]
    rail = np.clip((rail_clearance - 0.42) / 0.68, 0.0, 1.0)
    # The high right edge stays west of the opening camera's village sightline.
    village_eye = np.clip((0.08 - x) / 0.85, 0.0, 1.0)
    west = np.clip((6.0 - signed_z) / 6.0 + village_eye, 0.0, 1.0)
    north = _smoothstep((_MOUNTAIN_NORTH_EDGE - y) / 0.38)
    apron = _smoothstep((station_apron_distance(xy) - 0.085) / 0.40)
    shape = (1.0 - outer * outer * (3.0 - 2.0 * outer)) * rail * west
    shape *= north * apron
    noise = (0.055 * np.sin(3.1 * x - 1.45 * y) + 0.06 * np.cos(1.8 * y + 0.72 * x)) * np.sin(math.pi * outer)
    # Continue the uphill face over its natural crest and roll the back of
    # the mound into the ground behind it.
    above_finish = (index == len(_ARCS) - 1) & (along > 0.0)
    signed_z[above_finish] += _crest_rise(along[above_finish])
    shape[above_finish] *= 1.0 - _smoothstep((along[above_finish] - 0.29) / 0.98)
    terrain = shape * (signed_z + noise) - 0.017
    beyond = ((index == 0) & (along < 0.0)) | above_finish
    # Tuck the snow shoulder beneath the course for a closed visual seam.
    # The overlap exceeds the terrain triangulation spacing.
    overlapping = (distance_to_course < 0.94) & ~beyond
    terrain[overlapping] = np.minimum(
        terrain[overlapping], course_surface(_ARCS[index[overlapping]], offset[overlapping])[:, 2] - 0.012
    )
    outside_lane = (distance_to_course > 0.74) | beyond
    return terrain, outside_lane, rail_clearance


def _add_mountain_snow(stage, material):
    """Create the connected snowy mountain shoulders outside the packed course."""
    from _christmas_railway import track_xy

    rail = track_xy(np.linspace(0.0, math.tau, 3500), mountain_route=True)
    railway_tree = cKDTree(rail)
    xs = np.arange(-9.1, 8.9, 0.104)
    ys = np.arange(-13.1, _MOUNTAIN_NORTH_EDGE + 0.104, 0.104)
    xy = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    heights, outside, _ = _side_talus_height(xy, railway_tree)
    vertices = np.column_stack((xy, heights))
    faces = _triangles_for_grid(len(xs), len(ys))
    keep = outside[faces].all(axis=1) & ((heights[faces] > -0.016).any(axis=1) | (xy[faces, 1] < -8.98).any(axis=1))
    _surface_mesh(stage, f"{COURSE_ROOT}/MountainSnow", vertices, faces[keep], material, snow_texture=True)
    return railway_tree


def _add_course_apron(stage, material, rails, arcs):
    """Weld the rendered lip to inset shoulders without touching contact geometry."""
    offsets = np.array((0.0, 0.036, 0.092, 0.172))
    arc_grid = arcs[:, None]
    blends = np.array((0.0, 0.104, 0.55, 1.0))

    skirts = []
    for side in (-1, 1):
        rings = course_surface(arc_grid, side * (0.93 + offsets)[None, :])
        support = _side_talus_height(rings[..., :2].reshape(-1, 2), rails)[0].reshape(rings.shape[:2])
        lip = rings[:, :1, 2]
        rings[:, :, 2] = lip + (support - lip - 0.025) * blends + np.array((0.0, 0.013, 0.000, 0.000))
        skirts.append(rings)
        triangles = _triangles_for_grid(len(arcs), len(blends))
        if side < 0:
            triangles = triangles[:, ::-1]
        _surface_mesh(
            stage,
            f"{COURSE_ROOT}/ShoulderApron/{'Right' if side < 0 else 'Left'}",
            rings.reshape(-1, 3),
            triangles,
            material,
            snow_texture=True,
        )

    tails = np.array((0.0, 0.052, 0.132, 0.245))
    for tag, index, side in (("Release", 0, -1), ("Runout", -1, 1)):
        distance = arcs[index]
        _, tangent, _, _ = course_frame(distance)
        across = np.r_[
            skirts[0][index, :0:-1], course_surface(distance, _course_offsets(distance)), skirts[1][index, 1:]
        ]
        tongue = across + side * tails[:, None, None] * np.r_[tangent, 0.0]
        support = _side_talus_height(tongue[..., :2].reshape(-1, 2), rails)[0].reshape(tongue.shape[:2])
        lip = across[None, :, 2]
        if side > 0:
            lip = lip + _crest_rise(tails[:, None])
            blend = _smoothstep(tails / tails[-1])[:, None]
        else:
            blend = np.array((0.0, 0.19, 0.59, 1.0))[:, None]
        tongue[..., 2] = (1.0 - blend) * lip + blend * (support - 0.020)
        triangles = _triangles_for_grid(len(tails), len(across))
        if side < 0:
            triangles = triangles[:, ::-1]
        _surface_mesh(
            stage, f"{COURSE_ROOT}/ShoulderApron/{tag}", tongue.reshape(-1, 3), triangles, material, snow_texture=True
        )


def _add_course_props(stage, snow, railway_tree):
    """Dress the release, finish and snowbound slopes in the village's materials."""
    from _christmas_decor import _box, _material, _sphere, _tree

    materials = {
        "wood": _material(stage, "TobogganTimber", (0.24, 0.105, 0.042), roughness=0.83),
        "fir": _material(stage, "TobogganFir", (0.034, 0.135, 0.092), roughness=0.94),
        "snow": snow,
    }
    red = _material(stage, "TobogganRed", (0.62, 0.035, 0.041), roughness=0.58)
    gold = _material(stage, "TobogganGold", (0.87, 0.53, 0.10), roughness=0.44, metallic=0.32)
    lamp = _material(stage, "TobogganLamp", (1.0, 0.64, 0.22), roughness=0.21, emission=4.8)
    rock = _material(stage, "TobogganGranite", (0.21, 0.28, 0.33), roughness=0.97)

    origin, forward, left, _ = course_frame(0.27)
    angle = math.degrees(math.atan2(left[1], left[0]))
    ground = course_surface(0.27, 0.0)[2]
    pole_height = 1.41
    for side, name in ((-1.0, "Right"), (1.0, "Left")):
        pos = origin + (*((side * 0.95) * left), 0.0)
        post = f"{COURSE_ROOT}/Start/{name}"
        _box(
            stage,
            f"{post}/Post",
            materials["wood"],
            (*pos[:2], ground + pole_height / 2),
            (0.115, 0.115, pole_height),
            (0, 0, angle),
        )
        _box(stage, f"{post}/Base", rock, (*pos[:2], ground + 0.07), (0.25, 0.23, 0.16), (0, 0, angle))
        _box(stage, f"{post}/LampFrame", gold, (*pos[:2], ground + pole_height), (0.16, 0.16, 0.12), (0, 0, angle))
        _sphere(stage, f"{post}/Lamp", lamp, (*pos[:2], ground + pole_height + 0.12), (0.061, 0.061, 0.075))
        board = pos + (*(-0.065 * forward), 0.0)
        _box(stage, f"{post}/StartMarker", red, (*board[:2], ground + 1.16), (0.24, 0.028, 0.16), (0, 0, angle))

    rng = np.random.default_rng(45662)
    samples = np.linspace(1.9, COURSE_LENGTH - 2.0, 22)
    origins, _, left, _ = course_frame(samples)
    # Trees are tucked on the uphill side of the trough, away from the tracking camera.
    trees_xy = origins[:, :2] + left * rng.uniform(1.18, 1.95, size=len(samples))[:, None]
    heights, _, rail_clearance = _side_talus_height(trees_xy, railway_tree)
    for index, ((x, y), z, rail_distance) in enumerate(zip(trees_xy, heights, rail_clearance, strict=True)):
        if z < 0.08 or rail_distance < 0.87:
            continue
        height = rng.uniform(0.47, 1.05)
        _tree(stage, f"{COURSE_ROOT}/Firs/Fir_{index:02d}", materials, x, y, height, base_z=z - 0.016)
        if index % 3 == 1:
            pos = np.array((x, y, z)) + (*(-0.24 * left[index]), 0.10)
            _sphere(stage, f"{COURSE_ROOT}/Talus/Rock_{index:02d}", rock, pos, (0.26, 0.19, 0.21))
            _sphere(stage, f"{COURSE_ROOT}/Talus/Cap_{index:02d}", snow, pos + (0, 0, 0.12), (0.24, 0.18, 0.12))


def _spawn_course(prim_path, cfg, translation=None, orientation=None, *, simplify_colliders=False, **kwargs):
    from _christmas_snow_visuals import create_resting_snow_material
    from _christmas_train import _fixed_scenery_body
    from _christmas_village_boardwalk import _convex_faces

    from pxr import UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim_utils

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    for name in ("Terrain", "Finish"):
        _fixed_scenery_body(stage, f"{prim_path}/{name}")
    snow = create_resting_snow_material(stage, f"{prim_path}/Looks/Snow")
    materials = []
    for label, friction in (("PackedTrack", 0.112), ("BrakeSnow", 0.50)):
        material = UsdShade.Material.Define(stage, f"{prim_path}/Looks/{label}")
        surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        surface.CreateStaticFrictionAttr(friction)
        surface.CreateDynamicFrictionAttr(friction)
        surface.CreateRestitutionAttr(0.0)
        materials.append(material)
    for index, (first, last, vertices) in enumerate(_collision_sections(simplify_colliders=simplify_colliders)):
        body = "Finish" if last > COURSE_LENGTH - _FINISH_LENGTH else "Terrain"
        collider = _surface_mesh(stage, f"{prim_path}/{body}/Bed{index:04d}", vertices, _convex_faces(vertices), None)
        collider.MakeInvisible()
        prim = collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdGeom.Tokens.none)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            materials[int(first >= COURSE_LENGTH - _BRAKE_LENGTH)], materialPurpose="physics"
        )
    arcs = np.linspace(0.0, COURSE_LENGTH, 425)
    offsets = _course_offsets(arcs)
    vertices = course_surface(arcs[:, None], offsets).reshape(-1, 3)
    faces = _triangles_for_grid(len(arcs), offsets.shape[1])
    _surface_mesh(stage, f"{prim_path}/SnowInTheChute", vertices, faces, snow, snow_texture=True)
    railway = _add_mountain_snow(stage, snow)
    _add_course_apron(stage, snow, railway, arcs)
    _add_course_props(stage, snow, railway)
    return root.GetPrim()
