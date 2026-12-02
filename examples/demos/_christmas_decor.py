# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Christmas scenery and a furnished, walk-in chalet with simple static contacts.

The articulated front door is owned by ``_christmas_house.py``. Tree foliage,
snow caps, and flames are visual; the chalet shell and furniture have a small
number of static collision shapes independent of the decorative timber boards.
"""

from __future__ import annotations

import math
from functools import cache

from _christmas_snow_visuals import create_resting_snow_material, create_snow_material, set_resting_snow_uvs

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

SCENERY_SCALE = 0.7
# Geometry below remains in template coordinates; this scale is applied once
# at the Christmas root. Robots and their external waypoints use world units.
HOUSE_CENTER = (-2.5, 4.4)
HOUSE_FACADE_Y = 2.7
HOUSE_FLOOR_Z = 0.04
HOUSE_DOOR_HINGE = (-3.04, 2.62, 0.97)
HOUSE_DOOR_CENTER = (-2.5, 2.62, 0.96)
DOOR_SIZE = (1.08, 0.065, 1.84)
HOUSE_DOOR_WIDTH = DOOR_SIZE[0]
HOUSE_DOOR_HEIGHT = DOOR_SIZE[2]
HOUSE_ENTRY = (-2.5, 2.25, HOUSE_FLOOR_Z)
HOUSE_INNER_ENTRY = (-2.5, 3.3, HOUSE_FLOOR_Z)
WORLD_HOUSE_INNER_ENTRY = (
    HOUSE_CENTER[0] * SCENERY_SCALE,
    HOUSE_INNER_ENTRY[1] * SCENERY_SCALE,
    HOUSE_FLOOR_Z * SCENERY_SCALE,
)
FIREPLACE_SEATS = (
    (-3.4, 4.75, HOUSE_FLOOR_Z),
    (-2.5, 4.75, HOUSE_FLOOR_Z),
    (-1.6, 4.75, HOUSE_FLOOR_Z),
    (-3.4, 4.05, HOUSE_FLOOR_Z),
    (-2.5, 4.05, HOUSE_FLOOR_Z),
    (-1.6, 4.05, HOUSE_FLOOR_Z),
)
PARADE_FIREPLACE_SEATS = ((-1.84, 4.68, HOUSE_FLOOR_Z), (-2.68, 4.45, HOUSE_FLOOR_Z))
CHALET_RUG_CENTER = (HOUSE_CENTER[0], 4.40, 0.041)
CHALET_RUG_SIZE = (2.48, 1.80, 0.011)
FIREPLACE_LIGHT_PATH = "/World/Christmas/Chalet/Fireplace/FireLight"
FIREPLACE_FLAMES_PATH = "/World/Christmas/Chalet/Fireplace/Flames"
HOUSE_ROOF_PATH = "/World/Christmas/Chalet/Roof"

# The walking snow is a volume, not a surface coating. Both the rigid backing
# and the decorative snowfield leave this opening free for dynamic MPM snow.
SNOW_BED_BOUNDS = ((-1.97, -0.35), (-0.97, 1.435))
SNOW_BACKING_Z = -0.080
SNOW_SURFACE_Z = 0.024
SNOW_TRANSITION_START = 1.15
SNOW_EXIT_BACKING_Z = -0.030
SNOW_EXIT_SURFACE_Z = -0.005
SNOW_FRINGE_END_Y = 1.10


def snow_ground_boxes(half_extent: float = 9.0, *, south_edge: float | None = None, rigid_snow: bool = False) -> tuple:
    """Return the ground boxes for the particle bed or its rigid replacement."""
    thickness = 0.20
    if rigid_snow:
        return (("SolidSnow", (0.0, 0.0, -thickness / 2), (2.0 * half_extent, 2.0 * half_extent, thickness)),)
    (x0, y0), (x1, y1) = SNOW_BED_BOUNDS
    y0 = y0 if south_edge is None else south_edge
    regions = (
        ("West", -half_extent, x0, -half_extent, half_extent, 0.0),
        ("East", x1, half_extent, -half_extent, half_extent, 0.0),
        ("South", x0, x1, -half_extent, y0, 0.0),
        ("North", x0, x1, y1, half_extent, 0.0),
        ("Backing", x0, x1, y0, y1, SNOW_BACKING_Z),
    )
    return tuple(
        (name, ((left + right) / 2, (front + back) / 2, top - thickness / 2), (right - left, back - front, thickness))
        for name, left, right, front, back, top in regions
    )


def snow_bed_transition(y: float) -> float:
    """Return the interpolation weight of the deep bed at the timber entry ramp."""
    return max(0.0, min(1.0, (SNOW_BED_BOUNDS[1][1] - y) / (SNOW_BED_BOUNDS[1][1] - SNOW_TRANSITION_START)))


def snow_bed_heights(y: float) -> tuple[float, float]:
    """Return the backing and nominal snow surface heights within the bed.

    The exit retains packed particles instead of thinning to an empty strip.
    At the default lattice spacing, its upper center at -11 mm and the 10 mm
    robot MPM margin meet the wooden ramp near zero height.
    """
    fraction = snow_bed_transition(y)
    return (
        SNOW_EXIT_BACKING_Z + (SNOW_BACKING_Z - SNOW_EXIT_BACKING_Z) * fraction,
        SNOW_EXIT_SURFACE_Z + (SNOW_SURFACE_Z - SNOW_EXIT_SURFACE_Z) * fraction,
    )


def snow_ground_transition_points() -> tuple:
    """Return the closed backing wedge beneath the finite-depth exit snow."""
    (x0, _), (x1, y1) = SNOW_BED_BOUNDS
    y0, bottom = SNOW_TRANSITION_START, SNOW_BACKING_Z - 0.20
    start_backing, _ = snow_bed_heights(y0)
    end_backing, _ = snow_bed_heights(y1)
    return (
        (x0, y0, bottom),
        (x1, y0, bottom),
        (x1, y1, bottom),
        (x0, y1, bottom),
        (x0, y0, start_backing),
        (x1, y0, start_backing),
        (x1, y1, end_backing),
        (x0, y1, end_backing),
    )


# New woodland geometry is authored in world metres, independently of the
# existing chalet's template scale. The MPM veneer samples this same slope.
WOODLAND_BODY_PATH = "/World/Christmas/Woodland"
WOODLAND_BODY_PATTERN = r"/World/Christmas/Woodland(?:Hill|Mound_[0-9]{2})?"
HILL_BOUNDS = ((-3.8, 0.50), (-1.90, 1.20))
HILL_CREST_X = -4.0
HILL_HEIGHT = 0.65
HILL_ROLLING_Y = 0.85
HILL_LANE_HALF_WIDTH = 0.18
# The lane bounds above select the fine MPM sampling region, not a rectangular
# terrain footprint. The asymmetric main cap and low overlapping shoulders
# form a rounded bank; its toe still ends beside the existing duck crossing.
HILL_MAIN_CENTER = (-3.70, HILL_ROLLING_Y, 0.0)
HILL_MAIN_RADII = (1.25, 1.60, 1.20, 0.65)  # west, east, south, north
HILL_SHOULDER_MOUNDS = (
    ((-3.65, -0.02, 0.0), (1.00, 0.55, 0.22)),
    ((-4.25, 1.00, 0.0), (0.80, 0.45, 0.14)),
    ((-2.45, HILL_ROLLING_Y, 0.0), (0.55, 0.35, 0.08)),
)


# The fringe sampler shares conservative footprint circles with the authored
# props. Tree foliage has no collider; rock rings vary by at most nine percent.
WOODLAND_FIR_SPECS = (
    (-2.62, -1.55, 0.50),
    (-1.12, -1.25, 0.37),
    (-2.40, -0.65, 0.33),
    (-0.88, -0.25, 0.56),
    (-2.72, -0.25, 0.43),
    (-0.85, 0.42, 0.62),
    (-2.75, 1.57, 0.32),
)
WOODLAND_ROCK_SPECS = (
    (-2.40, -1.90, 0.14, 0.10, 0.10),
    (-0.90, -0.65, 0.14, 0.10, 0.09),
    (-2.35, -0.10, 0.12, 0.10, 0.08),
    (-0.63, 1.46, 0.17, 0.12, 0.13),
    (-3.95, 1.68, 0.22, 0.15, 0.17),
)
WOODLAND_PEBBLE_POSITIONS = ((-2.16, -1.25), (-2.20, -0.92), (-1.00, -0.97), (-0.86, 0.13), (-2.30, 1.30))
SNOW_FRINGE_OBSTACLES = (
    *((x, y, 0.045 * height) for x, y, height in WOODLAND_FIR_SPECS),
    *((x, y, 1.09 * max(rx, ry)) for x, y, rx, ry, _ in WOODLAND_ROCK_SPECS),
    *((x, y, 1.09 * 1.3 * (0.025 + 0.005 * (index % 3))) for index, (x, y) in enumerate(WOODLAND_PEBBLE_POSITIONS)),
)


@cache
def snow_bank_geometry() -> tuple:
    """Return matching visible/contact hulls outside the open particle bed.

    The western bank and northern east-bank segment remain fixed. Shallow
    particle snow replaces the south bank and the eastern segment below
    ``SNOW_FRINGE_END_Y``; no fixed surface covers the walking snow.
    """
    import numpy as np
    from scipy.spatial import ConvexHull

    (x0, y0), (x1, y1) = SNOW_BED_BOUNDS
    west_end = HILL_BOUNDS[0][1] - 0.25
    shapes = []
    for name, edge, direction, end, taper in (
        ("West", x0, -1.0, west_end, west_end - 0.06),
        ("East", x1, 1.0, y1, SNOW_TRANSITION_START),
    ):
        points = []
        for y in sorted({y0, (y0 + end) / 2.0, taper, end}):
            fraction = (y - y0) / (end - y0)
            width = 0.045 + 0.030 * 4.0 * fraction * (1.0 - fraction)
            height = (
                max(0.0, snow_bed_heights(y)[1])
                if name == "East"
                else SNOW_SURFACE_Z * min(1.0, max(0.0, (end - y) / (end - taper)))
            )
            outer = edge + direction * width
            points.extend(((edge, y, height), (outer, y, 0.0), (edge, y, -0.004), (outer, y, -0.004)))
        shapes.append((name, points))
    result = []
    for name, points in shapes:
        vertices = np.unique(np.asarray(points), axis=0)
        hull = ConvexHull(vertices)
        if name == "East":
            # Clip the original hull rather than recomputing its width from a
            # shorter interval, preserving the existing northern contact face.
            clipped = vertices[vertices[:, 1] >= SNOW_FRINGE_END_Y].tolist()
            for face in hull.simplices:
                for a, b in zip(face, np.roll(face, 1), strict=True):
                    first, second = vertices[a], vertices[b]
                    if (first[1] - SNOW_FRINGE_END_Y) * (second[1] - SNOW_FRINGE_END_Y) < 0.0:
                        fraction = (SNOW_FRINGE_END_Y - first[1]) / (second[1] - first[1])
                        point = first + fraction * (second - first)
                        point[1] = SNOW_FRINGE_END_Y
                        clipped.append(point)
            vertices = np.unique(np.asarray(clipped), axis=0)
            hull = ConvexHull(vertices)
        remap = {vertex: index for index, vertex in enumerate(hull.vertices)}
        triangles = []
        for indices, equation in zip(hull.simplices, hull.equations, strict=True):
            a, b, c = vertices[indices]
            if np.dot(np.cross(b - a, c - a), equation[:3]) < 0.0:
                indices = indices[::-1]
            triangles.extend(remap[index] for index in indices)
        result.append((name, tuple(map(tuple, vertices[hull.vertices])), tuple(triangles)))
    return tuple(result)


@cache
def hill_collider_geometry() -> tuple:
    """Return the four closed convex caps and their exact local upper planes.

    Each entry contains ``(body_suffix, center, vertices, triangles, planes)``.
    The radial power cap is concave as a height function, so its solid support
    is convex. Asymmetric radii broaden the visible shoulders without moving
    the chalet, woodland props, or the toe into the walking aisle.
    """
    import numpy as np
    from scipy.spatial import ConvexHull

    west, east, south, north = HILL_MAIN_RADII
    # A narrow Minkowski extrusion removes the transverse crown instability
    # along the rolling lane while retaining curved downhill and side slopes.
    core_radii = (west, east, south - HILL_LANE_HALF_WIDTH, north - HILL_LANE_HALF_WIDTH)
    specifications = [("Hill", HILL_MAIN_CENTER, core_radii, HILL_HEIGHT)]
    specifications += [
        (f"Mound_{index:02d}", center, (rx, rx, ry, ry), height)
        for index, (center, (rx, ry, height)) in enumerate(HILL_SHOULDER_MOUNDS)
    ]
    result = []
    for suffix, center, (west, east, south, north), height in specifications:
        points = [(0.0, 0.0, height)]
        for radius in (0.05, 0.12, 0.22, 0.35, 0.50, 0.66, 0.83, 1.0):
            for angle in np.arange(48) * (2.0 * math.pi / 48):
                cosine, sine = math.cos(angle), math.sin(angle)
                points.append(
                    (
                        radius * cosine * (east if cosine >= 0.0 else west),
                        radius * sine * (north if sine >= 0.0 else south),
                        height * (1.0 - radius**1.6),
                    )
                )
        # Close below the ground; there is no exposed vertical side wall.
        points.append((0.0, 0.0, -0.04))
        points = np.asarray(points, dtype=np.float32).astype(np.float64)
        if suffix == "Hill":
            shift = np.asarray((0.0, HILL_LANE_HALF_WIDTH, 0.0))
            points = np.concatenate((points - shift, points + shift)).astype(np.float32).astype(np.float64)
        hull = ConvexHull(points)
        # Discard interior extrusion samples before USD/native convex import.
        points = points[hull.vertices]
        hull = ConvexHull(points)
        triangles = []
        planes = {}
        for triangle, equation in zip(hull.simplices, hull.equations, strict=True):
            indices = [int(index) for index in triangle]
            a, b, c = points[indices]
            if np.dot(np.cross(b - a, c - a), equation[:3]) < 0.0:
                indices.reverse()
            triangles.extend(indices)
            if equation[2] > 1.0e-10:
                plane = tuple(equation[[0, 1, 3]] / equation[2] * (1.0, 1.0, -1.0))
                planes[tuple(round(value, 10) for value in plane)] = plane
        result.append((suffix, center, tuple(map(tuple, points)), tuple(triangles), tuple(planes.values())))
    return tuple(result)


@cache
def hill_support_planes() -> tuple:
    """Return ``(center, upper_planes)`` for every independently proxied cap.

    Local planes ``(a, b, c)`` give ``z <= c - a*x - b*y``. Take their minimum
    per hull, then the maximum over hulls and ground zero. The same data drives
    the authored collision meshes, physical MPM cover, and GPU diagnostics.
    """
    return tuple((center, planes) for _, center, _, _, planes in hill_collider_geometry())


@cache
def hill_support_bounds() -> tuple:
    """Return the world XY bounds of each convex cap, in support-plane order."""
    import numpy as np

    result = []
    for _, center, points, _, _ in hill_collider_geometry():
        xy = np.asarray(points)[:, :2] + np.asarray(center)[:2]
        result.append((tuple(xy.min(axis=0)), tuple(xy.max(axis=0))))
    return tuple(result)


def hill_support_heights(xy):
    """Query the exact tessellated terrain roof for an array of world XY points."""
    import numpy as np

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    result = np.zeros(len(xy))
    for (center, planes), (lower, upper) in zip(hill_support_planes(), hill_support_bounds(), strict=True):
        selected = np.flatnonzero(((xy >= lower) & (xy <= upper)).all(axis=1))
        coefficients = np.asarray(planes)
        for first in range(0, len(selected), 2048):
            indices = selected[first : first + 2048]
            local = xy[indices] - np.asarray(center)[:2]
            roof = (coefficients[:, 2] - local @ coefficients[:, :2].T).min(axis=1)
            result[indices] = np.maximum(result[indices], roof)
    return result


def hill_surface_height(x: float) -> float:
    """Return the rounded bank's rolling centerline height in world metres."""
    return hill_support_height(x, HILL_ROLLING_Y)


def hill_support_height(x: float, y: float) -> float:
    """Return the exact union of the four closed terrain caps and ground."""
    return float(hill_support_heights(((x, y),))[0])


@cache
def hill_shoulder_support_planes() -> tuple:
    """Return the three low caps' planes; use ``hill_support_planes`` for all terrain."""
    return hill_support_planes()[1:]


def scenery_point(point: tuple[float, ...]) -> tuple[float, ...]:
    """Convert a template-space scenery position or size to world metres."""
    return tuple(component * SCENERY_SCALE for component in point)


def _material(
    stage: Usd.Stage,
    name: str,
    color: tuple[float, float, float],
    roughness: float = 0.65,
    metallic: float = 0.0,
    emission: float = 0.0,
) -> UsdShade.Material:
    """Author a portable Preview Surface material."""
    material = UsdShade.Material.Define(stage, f"/World/Christmas/Materials/{name}")
    shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color) * emission)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _finish_shape(
    shape: UsdGeom.Gprim,
    material: UsdShade.Material,
    position: tuple[float, float, float],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Place and shade a visual primitive without adding physics schemas."""
    transform = UsdGeom.Xformable(shape)
    transform.AddTranslateOp().Set(Gf.Vec3d(*position))
    transform.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
    transform.AddScaleOp().Set(Gf.Vec3f(*scale))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)


def _box(stage, path, material, position, size, rotation=(0.0, 0.0, 0.0)) -> None:
    """Create a box with full side lengths in metres."""
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.0)
    _finish_shape(shape, material, position, size, rotation)


def _snowfield_box(stage, path, material, center, size) -> None:
    """Keep the ground-box bounds and project the snow texture in world metres."""
    x0, y0, z0 = (value - width / 2 for value, width in zip(center, size, strict=True))
    x1, y1, z1 = (value + width / 2 for value, width in zip(center, size, strict=True))
    points = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    # Each projection points its tangent-space Z along the outward face normal.
    axes = ((0, 1, 1, -1), (0, 1, 1, 1), (0, 2, 1, 1), (1, 2, 1, 1), (0, 2, -1, 1), (1, 2, -1, 1))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([tuple(value / SCENERY_SCALE for value in point) for point in points])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    set_resting_snow_uvs(
        mesh,
        [
            (su * points[index][u], sv * points[index][v])
            for face, (u, v, su, sv) in zip(faces, axes, strict=True)
            for index in face
        ],
        UsdGeom.Tokens.faceVarying,
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _ellipsoid_geometry(scale):
    """Return one closed convex polygon mesh for rendering and support queries."""
    segments, rings = 32, 12
    points = [(0.0, 0.0, scale[2])]
    for ring in range(1, rings):
        latitude = math.pi * ring / rings
        for index in range(segments):
            angle = math.tau * index / segments
            points.append(
                (
                    scale[0] * math.sin(latitude) * math.cos(angle),
                    scale[1] * math.sin(latitude) * math.sin(angle),
                    scale[2] * math.cos(latitude),
                )
            )
    points.append((0.0, 0.0, -scale[2]))
    triangles = []
    for index in range(segments):
        following = (index + 1) % segments
        triangles.extend((0, index + 1, following + 1))
        for ring in range(rings - 2):
            a = 1 + ring * segments + index
            b = 1 + ring * segments + following
            triangles.extend((a, a + segments, b, b, a + segments, b + segments))
        triangles.extend((len(points) - 1, 1 + (rings - 2) * segments + following, 1 + (rings - 2) * segments + index))
    return points, triangles


def _sphere(stage, path, material, position, scale) -> None:
    """Bake ellipsoid radii into mesh vertices for consistent GL/RTX geometry."""
    if scale[0] == scale[1] == scale[2]:
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(scale[0])
        _finish_shape(shape, material, position)
        return
    points, triangles = _ellipsoid_geometry(scale)
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreatePointsAttr(points)
    shape.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
    shape.CreateFaceVertexIndicesAttr(triangles)
    shape.CreateSubdivisionSchemeAttr("none")
    normals = [Gf.Vec3f(*(point[axis] / scale[axis] ** 2 for axis in range(3))).GetNormalized() for point in points]
    shape.CreateNormalsAttr(normals)
    shape.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    _finish_shape(shape, material, position)


def _cylinder(stage, path, material, position, radius, height) -> None:
    """Create an upright cylinder."""
    shape = UsdGeom.Cylinder.Define(stage, path)
    shape.CreateRadiusAttr(radius)
    shape.CreateHeightAttr(height)
    shape.CreateAxisAttr("Z")
    _finish_shape(shape, material, position)


def _wire(stage, path, material, centers, radius=0.006) -> None:
    """Connect a planar hanging light string with one thin tube mesh."""
    points, normals, triangles = [], [], []
    segments = 6
    for ring, center in enumerate(centers):
        tangent = Gf.Vec3f(*centers[min(ring + 1, len(centers) - 1)]) - Gf.Vec3f(*centers[max(0, ring - 1)])
        normal = Gf.Vec3f(-tangent[2], 0.0, tangent[0]).GetNormalized()
        for vertex in range(segments):
            angle = math.tau * vertex / segments
            radial = normal * math.cos(angle) + Gf.Vec3f(0.0, math.sin(angle), 0.0)
            points.append(Gf.Vec3f(*center) + radius * radial)
            normals.append(radial)
            if ring:
                a = (ring - 1) * segments + vertex
                b = (ring - 1) * segments + (vertex + 1) % segments
                triangles.extend((a, a + segments, b, b, a + segments, b + segments))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
    mesh.CreateFaceVertexIndicesAttr(triangles)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr("none")
    _finish_shape(mesh, material, (0.0, 0.0, 0.0))


def _icicle(stage, path, material, position, length) -> None:
    """Make a small faceted taper hanging below a snowy eave."""
    points, triangles = [], []
    for z, radius in ((0.0, 0.014), (-length * 0.3, 0.009)):
        for vertex in range(6):
            angle = math.tau * vertex / 6.0
            points.append((radius * math.cos(angle), radius * math.sin(angle), z))
    points.extend(((0.004, 0.0, -length), (0.0, 0.0, 0.0)))
    for vertex in range(6):
        following = (vertex + 1) % 6
        triangles.extend((vertex, vertex + 6, following, following, vertex + 6, following + 6))
        triangles.extend((vertex + 6, 12, following + 6, 13, vertex, following))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
    mesh.CreateFaceVertexIndicesAttr(triangles)
    mesh.CreateSubdivisionSchemeAttr("none")
    _finish_shape(mesh, material, position)


def _fir_layer(stage, path, material, snow_material, position, radius, height, phase) -> None:
    """Build adjoining snow and foliage surfaces without overlapping faces."""
    segments = 40
    points = [(0.0, 0.0, height)]
    for ring in range(3):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            scallop = 1.0 + 0.065 * math.sin(7.0 * angle + phase)
            radial = radius * (0.33, 0.72, 1.0)[ring] * scallop
            z = height * (0.70, 0.30, 0.0)[ring]
            z += height * 0.035 * math.cos(7.0 * angle + phase)
            points.append((radial * math.cos(angle), radial * math.sin(angle), z))
    points.append((0.0, 0.0, 0.0))
    foliage_triangles, snow_triangles = [], []
    for index in range(segments):
        following = (index + 1) % segments
        snow_triangles.extend((0, index + 1, following + 1))
        for ring in range(2):
            a = 1 + ring * segments + index
            b = 1 + ring * segments + following
            triangles = snow_triangles if ring == 0 else foliage_triangles
            triangles.extend((a, a + segments, b, b, a + segments, b + segments))
        foliage_triangles.extend((len(points) - 1, 1 + 2 * segments + following, 1 + 2 * segments + index))
    surfaces = (("Foliage", foliage_triangles, material), ("Snow", snow_triangles, snow_material))
    if snow_material is None:
        surfaces = (("Foliage", foliage_triangles + snow_triangles, material),)
    for name, triangles, surface_material in surfaces:
        shape = UsdGeom.Mesh.Define(stage, f"{path}/{name}")
        shape.CreatePointsAttr(points)
        shape.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
        shape.CreateFaceVertexIndicesAttr(triangles)
        shape.CreateSubdivisionSchemeAttr("none")
        _finish_shape(shape, surface_material, position)


def _star(stage, path, material, position, radius) -> None:
    """Create a five-point ornament facing the showcase camera."""
    points = [(0.0, -0.035, 0.0), (0.0, 0.035, 0.0)]
    for index in range(10):
        angle = math.pi / 2.0 + index * math.pi / 5.0
        length = radius if index % 2 == 0 else radius * 0.43
        points.append((length * math.cos(angle), 0.0, length * math.sin(angle)))
    triangles = []
    for index in range(10):
        a, b = index + 2, (index + 1) % 10 + 2
        triangles.extend((0, a, b, 1, b, a))
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreatePointsAttr(points)
    shape.CreateFaceVertexCountsAttr([3] * 20)
    shape.CreateFaceVertexIndicesAttr(triangles)
    shape.CreateSubdivisionSchemeAttr("none")
    _finish_shape(shape, material, position)


def _tree(stage, path, materials, x, y, height, decorated=False, *, base_z=0.0, snow_covered=True) -> None:
    """Create layered evergreen boughs, snow caps, and optional ornaments."""
    _cylinder(stage, f"{path}/Trunk", materials["wood"], (x, y, base_z + 0.35 * height), 0.045 * height, 0.7 * height)
    for tier in range(5):
        radius = height * (0.29 - 0.047 * tier)
        base = height * (0.12 + 0.15 * tier)
        layer_height = height * (0.39 - 0.035 * tier)
        _fir_layer(
            stage,
            f"{path}/Bough_{tier}",
            materials["fir"],
            materials["snow"] if snow_covered else None,
            (x, y, base_z + base),
            radius,
            layer_height,
            tier * 0.7,
        )
    if not decorated:
        return
    ornament_count = 70 if snow_covered else 23
    for index in range(ornament_count):
        fraction = index / (ornament_count - 1)
        angle = fraction * math.tau * 4.0
        radius = height * (0.28 * (1.0 - fraction) + 0.014)
        position = (
            x + radius * math.cos(angle),
            y + radius * math.sin(angle),
            base_z + height * (0.16 + 0.76 * fraction),
        )
        bulb_radius = (0.028 if index % 3 else 0.045) * (1.0 if snow_covered else 0.57)
        material = materials["light"] if index % 3 else materials["red"]
        _sphere(stage, f"{path}/Ornament_{index:03d}", material, position, (bulb_radius,) * 3)
    _star(stage, f"{path}/Star", materials["light"], (x, y, base_z + height * 1.02), height * 0.095)


def _gift(stage, path, materials, position, size, color) -> None:
    """Wrap a parcel with crossing golden ribbon."""
    _box(stage, f"{path}/Parcel", materials[color], position, size)
    for index, ribbon_size in enumerate(
        ((size[0] + 0.008, 0.065, size[2] + 0.008), (0.065, size[1] + 0.008, size[2] + 0.012))
    ):
        _box(stage, f"{path}/Ribbon_{index}", materials["gold"], position, ribbon_size)
    x, y, z = position
    for index, angle in enumerate((-35.0, 35.0)):
        _box(
            stage,
            f"{path}/Bow_{index}",
            materials["gold"],
            (x, y, z + size[2] / 2 + 0.045),
            (0.23, 0.06, 0.045),
            (0.0, 0.0, angle),
        )


def _wood_board(stage, path, materials, position, size, variant, face_axis=None) -> None:
    """Author a timber board with fine, gently wandering geometric grain."""
    _box(stage, path, materials[f"timber_{variant % 6}"], position, size)
    thin_axis = min(range(3), key=lambda axis: size[axis]) if face_axis is None else face_axis
    long_axis = max(range(3), key=lambda axis: size[axis])
    cross_axis = next(axis for axis in range(3) if axis not in (thin_axis, long_axis))
    points, indices = [], []
    for side in (-1, 1):
        for strand in range(4):
            for segment in range(14):
                for end in (0, 1):
                    fraction = (segment + end) / 14.0
                    wave = math.sin(fraction * 11.0 + variant + strand) * size[cross_axis] * 0.035
                    cross = size[cross_axis] * (-0.33 + strand * 0.22) + wave
                    for edge in (-1, 1):
                        point = [0.0, 0.0, 0.0]
                        point[thin_axis] = side * (size[thin_axis] / 2.0 + 0.0008)
                        point[long_axis] = (fraction - 0.5) * size[long_axis] * 0.94
                        point[cross_axis] = cross + edge * 0.0012
                        points.append(tuple(point))
                start = len(points) - 4
                indices.extend((start, start + 2, start + 3, start, start + 3, start + 1))
    grain = UsdGeom.Mesh.Define(stage, f"{path}_Grain")
    grain.CreatePointsAttr(points)
    grain.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
    grain.CreateFaceVertexIndicesAttr(indices)
    grain.CreateSubdivisionSchemeAttr("none")
    grain.CreateDoubleSidedAttr(True)
    _finish_shape(grain, materials["grain"], position)


def _static_box(stage, path, material, position, size) -> None:
    """Author one simple visible static collider."""
    _box(stage, path, material, position, size)
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))


def _timber_wall(stage, path, materials, position, size, seed=0) -> None:
    """Keep contact geometry coarse while exposing individual timber boards."""
    _static_box(stage, f"{path}/Core", materials["wood"], position, size)
    count = max(1, round(size[2] / 0.16))
    for index in range(count):
        z = position[2] - size[2] / 2 + (index + 0.5) * size[2] / count
        board_size = (size[0] + 0.006, size[1] + 0.006, size[2] / count - 0.009)
        _wood_board(
            stage,
            f"{path}/Board_{index:02d}",
            materials,
            (position[0], position[1], z),
            board_size,
            seed + index,
            face_axis=1 if size[0] > size[1] else 0,
        )


def _gable_prism(stage, path, material, polygon, position, depth):
    """Extrude a convex XZ polygon into a closed timber mesh along Y."""
    points = [(px, side * depth / 2.0, pz) for side in (-1, 1) for px, pz in polygon]
    count = len(polygon)
    indices = []
    for index in range(1, count - 1):
        indices.extend((0, index, index + 1, count, count + index + 1, count + index))
    for index in range(count):
        following = (index + 1) % count
        indices.extend((index, count + index, count + following, index, count + following, following))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    _finish_shape(mesh, material, position)
    return mesh


def _timber_gable(stage, path, materials, x, y, seed):
    """Close the roof triangle with one fixed core and clipped timber boards."""
    slope = math.tan(math.radians(30.0))
    # The existing roof boards are 14 cm thick along their rotated local Z.
    # A 1 mm overlap into their underside prevents a visible light-leak seam.
    ridge = 2.73 + 1.08 * slope - 0.07 / math.cos(math.radians(30.0)) + 0.001
    bottom, half_width = 2.135, 1.9
    eave = ridge - half_width * slope
    polygon = ((-half_width, bottom), (half_width, bottom), (half_width, eave), (0.0, ridge), (-half_width, eave))
    core = _gable_prism(stage, f"{path}/Core", materials["wood"], polygon, (x, y, 0.0), 0.16)
    UsdPhysics.CollisionAPI.Apply(core.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(core.GetPrim()).CreateApproximationAttr("convexHull")

    rows = math.ceil((ridge - bottom) / 0.16)
    for row in range(rows):
        low = bottom + row * (ridge - bottom) / rows + 0.003
        high = bottom + (row + 1) * (ridge - bottom) / rows - 0.003
        low_width = min(half_width, (ridge - low) / slope)
        high_width = min(half_width, (ridge - high) / slope)
        board = ((-low_width, low), (low_width, low), (high_width, high), (-high_width, high))
        _gable_prism(
            stage, f"{path}/Board_{row:02d}", materials[f"timber_{(row + seed) % 6}"], board, (x, y, 0.0), 0.174
        )
        points, indices = [], []
        for side in (-1, 1):
            for strand in range(3):
                height = low + (high - low) * (strand + 1) / 4.0
                width = min(half_width - 0.01, (ridge - height - 0.006) / slope)
                for segment in range(16):
                    for end in (0, 1):
                        fraction = (segment + end) / 16.0
                        px = (2.0 * fraction - 1.0) * width
                        pz = height + 0.003 * math.sin(fraction * 12.0 + row + strand)
                        points.extend(((px, side * 0.0878, pz - 0.0008), (px, side * 0.0878, pz + 0.0008)))
                    start = len(points) - 4
                    indices.extend((start, start + 2, start + 3, start, start + 3, start + 1))
        grain = UsdGeom.Mesh.Define(stage, f"{path}/Grain_{row:02d}")
        grain.CreatePointsAttr(points)
        grain.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
        grain.CreateFaceVertexIndicesAttr(indices)
        grain.CreateSubdivisionSchemeAttr("none")
        grain.CreateDoubleSidedAttr(True)
        _finish_shape(grain, materials["grain"], (x, y, 0.0))


def _chalet_foundation(stage, root, materials, ramp_east_toe, ramp_east_top) -> None:
    """Dress existing walls and the timber ramp without covering active snow."""
    for side, (left, right) in enumerate(((-4.40, -3.10), (-1.90, -0.60))):
        for row in range(2):
            for block in range(4):
                width = (right - left) / 4.0
                _box(
                    stage,
                    f"{root}/Foundation/Stone_{side}_{row}_{block}",
                    materials["stone_light" if (block + row) % 3 else "stone"],
                    (left + (block + 0.5) * width, 2.688, 0.105 + row * 0.13),
                    (width - 0.016, 0.032, 0.118),
                )
        _box(
            stage,
            f"{root}/Foundation/Flashing_{side}",
            materials["iron"],
            ((left + right) / 2.0, 2.672, 0.315),
            (right - left, 0.055, 0.026),
        )
        # A shallow dark reveal reads as drainage at the wall's foot. It stays
        # behind the porch toe, outside the dynamic snow and walking corridor.
        _box(
            stage,
            f"{root}/Foundation/Drain_{side}",
            materials["iron"],
            ((left + right) / 2.0, 2.657, 0.022),
            (right - left, 0.075, 0.012),
        )

    def edge(y):
        return ramp_east_toe + (y - 2.05) / 0.65 * (ramp_east_top - ramp_east_toe)

    def height(y):
        return (y - 2.05) * 0.04 / 0.65 + 0.0006

    for index in range(8):
        front = 2.05 + index * 0.65 / 8.0 + 0.003
        back = 2.05 + (index + 1) * 0.65 / 8.0 - 0.003
        board = UsdGeom.Mesh.Define(stage, f"{root}/Porch/Board_{index:02d}")
        board.CreatePointsAttr(
            [
                (-3.06, front, height(front)),
                (edge(front), front, height(front)),
                (edge(back), back, height(back)),
                (-3.06, back, height(back)),
            ]
        )
        board.CreateFaceVertexCountsAttr([4])
        board.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        board.CreateSubdivisionSchemeAttr("none")
        _finish_shape(board, materials[f"timber_{index % 6}"], (0.0, 0.0, 0.0))
        for strand in range(3):
            y = front + (back - front) * (strand + 1) / 4.0
            points = []
            for segment in range(13):
                fraction = segment / 12.0
                x = -3.04 + (edge(y) + 3.02) * fraction
                wave = 0.0015 * math.sin(fraction * 14.0 + strand + index)
                points.extend(((x, y + wave - 0.0006, height(y) + 0.0005), (x, y + wave + 0.0006, height(y) + 0.0005)))
            grain = UsdGeom.Mesh.Define(stage, f"{root}/Porch/Grain_{index}_{strand}")
            grain.CreatePointsAttr(points)
            grain.CreateFaceVertexCountsAttr([4] * 12)
            grain.CreateFaceVertexIndicesAttr([v for j in range(12) for v in (2 * j, 2 * j + 2, 2 * j + 3, 2 * j + 1)])
            grain.CreateSubdivisionSchemeAttr("none")
            _finish_shape(grain, materials["grain"], (0.0, 0.0, 0.0))
    for side in (0, 1):
        points = []
        for y in (2.05, 2.70):
            x = -3.06 if side == 0 else edge(y)
            points.extend(((x, y, height(y)), (x, y, -0.045)))
        trim = UsdGeom.Mesh.Define(stage, f"{root}/Porch/SideFascia_{side}")
        trim.CreatePointsAttr(points)
        trim.CreateFaceVertexCountsAttr([4])
        trim.CreateFaceVertexIndicesAttr([0, 1, 3, 2])
        trim.CreateDoubleSidedAttr(True)
        trim.CreateSubdivisionSchemeAttr("none")
        _finish_shape(trim, materials["wood"], (0.0, 0.0, 0.0))


def _hearth_log(stage, path, materials, position, radius, length) -> None:
    """Make a round bark log with visible cut ends and fine growth rings."""
    x, y, z = position
    bark = UsdGeom.Cylinder.Define(stage, f"{path}/Bark")
    bark.CreateRadiusAttr(radius)
    bark.CreateHeightAttr(length)
    bark.CreateAxisAttr("Y")
    _finish_shape(bark, materials["bark"], position)
    for side in (-1, 1):
        end_y = y + side * (length / 2.0 + 0.001)
        cap = UsdGeom.Cylinder.Define(stage, f"{path}/End_{side + 1}")
        cap.CreateRadiusAttr(radius * 0.90)
        cap.CreateHeightAttr(0.002)
        cap.CreateAxisAttr("Y")
        _finish_shape(cap, materials["timber_3"], (x, end_y, z))
        for ring in range(3):
            points, indices = [], []
            for vertex in range(24):
                angle = vertex * math.tau / 24.0
                for offset in (-0.001, 0.001):
                    r = radius * (0.27 + ring * 0.24) + offset
                    points.append((x + r * math.cos(angle), end_y + side * 0.0015, z + r * math.sin(angle)))
                a, b = 2 * vertex, 2 * ((vertex + 1) % 24)
                indices.extend((a, b, b + 1, a, b + 1, a + 1))
            growth = UsdGeom.Mesh.Define(stage, f"{path}/Rings_{side + 1}_{ring}")
            growth.CreatePointsAttr(points)
            growth.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
            growth.CreateFaceVertexIndicesAttr(indices)
            growth.CreateDoubleSidedAttr(True)
            growth.CreateSubdivisionSchemeAttr("none")
            _finish_shape(growth, materials["bark"], (0.0, 0.0, 0.0))


def _chalet_reading_corner(stage, root, materials) -> None:
    """Furnish the existing bench corners, leaving the duck seating area clear."""
    for side, x in enumerate((-3.99, -1.01)):
        for index, y in enumerate((4.18, 5.08)):
            _sphere(
                stage,
                f"{root}/Furniture/Pillow_{side}_{index}",
                materials["fabric_teal" if index else "cream"],
                (x, y, 0.44),
                (0.17, 0.20, 0.10),
            )
    shelf = f"{root}/Furniture/ReadingShelf"
    for index, z in enumerate((0.10, 0.55, 0.95)):
        _wood_board(stage, f"{shelf}/Shelf_{index}", materials, (-1.02, 5.61, z), (0.56, 0.34, 0.045), index)
    for side in (-1, 1):
        _wood_board(
            stage,
            f"{shelf}/Side_{side + 1}",
            materials,
            (-1.02 + side * 0.27, 5.61, 0.53),
            (0.04, 0.34, 0.90),
            side + 3,
        )
    for row in range(2):
        for index in range(5):
            height = 0.23 + 0.045 * ((index + row) % 3)
            x, base = -1.22 + index * 0.085, 0.13 + row * 0.45
            book = f"{shelf}/Book_{row}_{index}"
            _box(
                stage,
                book,
                materials[("fabric_teal", "fabric_red", "cream")[(index + row) % 3]],
                (x, 5.60, base + height / 2.0),
                (0.065, 0.27, height),
            )
            for band_index, band in enumerate((0.035, height - 0.035)):
                _box(
                    stage,
                    f"{book}_SpineBand_{band_index}",
                    materials["gold"],
                    (x, 5.462, base + band),
                    (0.052, 0.004, 0.008),
                )
    lantern = f"{root}/Furniture/ReadingLantern"
    _box(stage, f"{lantern}/Base", materials["gold"], (-1.02, 5.61, 1.00), (0.21, 0.18, 0.035))
    _box(stage, f"{lantern}/Cap", materials["gold"], (-1.02, 5.61, 1.29), (0.22, 0.19, 0.035))
    for index, (dx, dy) in enumerate(((-0.085, -0.07), (-0.085, 0.07), (0.085, -0.07), (0.085, 0.07))):
        _cylinder(stage, f"{lantern}/Post_{index}", materials["gold"], (-1.02 + dx, 5.61 + dy, 1.145), 0.009, 0.27)
    _cylinder(stage, f"{lantern}/Candle", materials["cream"], (-1.02, 5.61, 1.095), 0.042, 0.15)
    _sphere(stage, f"{lantern}/Glow", materials["light"], (-1.02, 5.61, 1.19), (0.022, 0.022, 0.045))


def _chalet_rug(stage, root, materials) -> None:
    """Lay a low wool rug with a Nordic stitched border over the floorboards."""
    path = f"{root}/Furniture/Rug"
    x, y, z = CHALET_RUG_CENTER
    width, depth, thickness = CHALET_RUG_SIZE
    _static_box(stage, path, materials["fabric_red"], CHALET_RUG_CENTER, CHALET_RUG_SIZE)
    surface = z + thickness / 2 + 0.0008
    for side in (-1, 1):
        _box(
            stage,
            f"{path}TrimShort_{side + 1}",
            materials["gold"],
            (x, y + side * (depth / 2 - 0.042), surface),
            (width - 0.09, 0.014, 0.002),
        )
        _box(
            stage,
            f"{path}TrimLong_{side + 1}",
            materials["gold"],
            (x + side * (width / 2 - 0.042), y, surface),
            (0.014, depth - 0.09, 0.002),
        )
    points = []
    for side in (-1, 1):
        for index in range(15):
            px = x + (index - 7) * 0.145
            py = y + side * (depth / 2 - 0.145)
            # The small diamonds make a woven repeat outside the seating area.
            for dx, dy, size in ((0.0, 0.0, 0.04), (-0.045, 0.0, 0.013), (0.045, 0.0, 0.013)):
                points.extend(
                    (px + dx + vx, py + dy + vy, surface)
                    for vx, vy in ((size, 0.0), (0.0, size), (-size, 0.0), (0.0, -size))
                )
    for side in (-1, 1):
        for index in range(9):
            px = x + side * (width / 2 - 0.13)
            py = y + (index - 4) * 0.15
            points.extend((px + dx, py + dy, surface) for dx, dy in ((0.028, 0), (0, 0.047), (-0.028, 0), (0, -0.047)))
    stitches = UsdGeom.Mesh.Define(stage, f"{path}Stitches")
    stitches.CreatePointsAttr(points)
    stitches.CreateFaceVertexCountsAttr([4] * (len(points) // 4))
    stitches.CreateFaceVertexIndicesAttr(list(range(len(points))))
    stitches.CreateSubdivisionSchemeAttr("none")
    _finish_shape(stitches, materials["cream"], (0.0, 0.0, 0.0))


def _decorate_hearth(stage, root, fireplace, materials) -> None:
    """Add a mantel garland, stockings, a wreath, and a small decorated fir."""
    x = HOUSE_CENTER[0]
    trim = f"{fireplace}/ChristmasTrim"
    garland = [(x + (index - 9) * 0.075, 5.388, 1.26 + 0.04 * ((index - 9) / 9) ** 2) for index in range(19)]
    _wire(stage, f"{trim}/MantelGarland", materials["fir"], garland, radius=0.029)
    for index, (px, py, pz) in enumerate(garland):
        _sphere(stage, f"{trim}/Bough_{index}", materials["fir"], (px, py, pz), (0.057, 0.036, 0.035))
        if index % 2 == 0:
            _sphere(stage, f"{trim}/Berry_{index}", materials["red"], (px, py - 0.031, pz - 0.01), (0.018,) * 3)
    for index, offset in enumerate((-0.45, 0.0, 0.45)):
        path = f"{trim}/Stocking_{index}"
        px, py = x + offset, 5.37
        wool = materials["fabric_teal" if index == 1 else "fabric_red"]
        _box(stage, f"{path}/Leg", wool, (px, py, 1.105), (0.13, 0.055, 0.205), (0, 7, 0))
        _sphere(stage, f"{path}/Toe", wool, (px + 0.043, py, 1.024), (0.108, 0.036, 0.058))
        _box(stage, f"{path}/Cuff", materials["cream"], (px - 0.013, py, 1.20), (0.154, 0.070, 0.049))

    wreath = [
        (x + 0.26 * math.cos(i * math.tau / 32), 5.875, 1.74 + 0.26 * math.sin(i * math.tau / 32)) for i in range(33)
    ]
    _wire(stage, f"{trim}/Wreath", materials["fir"], wreath, radius=0.031)
    for index, (px, py, pz) in enumerate(wreath[:-1]):
        _sphere(stage, f"{trim}/WreathLeaf_{index}", materials["fir"], (px, py, pz), (0.053, 0.036, 0.05))
        if index % 4 == 0:
            _sphere(stage, f"{trim}/WreathBerry_{index}", materials["red"], (px, py - 0.03, pz), (0.024,) * 3)
    for side in (-1, 1):
        _box(
            stage,
            f"{trim}/WreathRibbon_{side + 1}",
            materials["red"],
            (x + side * 0.060, 5.821, 1.493),
            (0.144, 0.035, 0.075),
            (0, -side * 21, 0),
        )
    _sphere(stage, f"{trim}/WreathKnot", materials["gold"], (x, 5.793, 1.493), (0.042,) * 3)

    tree_x, tree_y = -3.91, 5.64
    tree = f"{root}/Furniture/HolidayFir"
    _cylinder(stage, f"{tree}/Pot", materials["fabric_teal"], (tree_x, tree_y, 0.16), 0.14, 0.235)
    _cylinder(stage, f"{tree}/PotRim", materials["gold"], (tree_x, tree_y, 0.266), 0.151, 0.021)
    _tree(stage, f"{tree}/Boughs", materials, tree_x, tree_y, 0.90, decorated=True, base_z=0.269, snow_covered=False)
    for index, (px, py, color) in enumerate(((-3.74, 5.49, "red"), (-3.55, 5.70, "teal"))):
        _gift(stage, f"{tree}/Gift_{index}", materials, (px, py, 0.14), (0.24, 0.21, 0.19), color)


def _add_chalet(stage, materials) -> None:
    """Build an open doorway, a furnished interior, and a removable roof."""
    root = "/World/Christmas/Chalet"
    x, y = HOUSE_CENTER
    shell = UsdGeom.Xform.Define(stage, root).GetPrim()
    rigid = UsdPhysics.RigidBodyAPI.Apply(shell)
    rigid.CreateKinematicEnabledAttr(False)
    anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Christmas/ChaletAnchor")
    anchor.CreateBody1Rel().SetTargets([shell.GetPath()])
    mass = UsdPhysics.MassAPI.Apply(shell)
    mass.CreateMassAttr(1000.0)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1000.0))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
    # One floor collider; the twenty boards and their grain are visual only.
    _static_box(stage, f"{root}/Floor/Core", materials["wood"], (x, y, -0.025), (3.8, 3.4, 0.13))
    for index in range(20):
        px = x - 1.9 + (index + 0.5) * 0.19
        # Keep the visible board tops 2 mm above the coarse contact slab.
        _wood_board(stage, f"{root}/Floor/Board_{index:02d}", materials, (px, y, 0.036), (0.186, 3.394, 0.012), index)
    # The east edge supports the turn off the snow and the stance beside the
    # wall switch. The taper joins the same ground-to-floor slope at the door.
    ramp_east_toe = -1.17 / SCENERY_SCALE
    ramp_east_top = -1.26 / SCENERY_SCALE
    points = [
        (-3.06, 2.05, -0.06),
        (ramp_east_toe, 2.05, -0.06),
        (ramp_east_top, 2.70, -0.06),
        (-3.06, 2.70, -0.06),
        (-3.06, 2.05, 0.0),
        (ramp_east_toe, 2.05, 0.0),
        (ramp_east_top, 2.70, 0.04),
        (-3.06, 2.70, 0.04),
    ]
    ramp = UsdGeom.Mesh.Define(stage, f"{root}/EntryRamp")
    ramp.CreatePointsAttr(points)
    ramp.CreateFaceVertexCountsAttr([4] * 6)
    ramp.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    ramp.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(ramp.GetPrim()).Bind(materials["wood"])
    UsdPhysics.CollisionAPI.Apply(ramp.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(ramp.GetPrim()).CreateApproximationAttr("convexHull")
    _chalet_foundation(stage, root, materials, ramp_east_toe, ramp_east_top)

    _timber_wall(stage, f"{root}/Walls/Back", materials, (x, 6.02, 1.09), (3.8, 0.16, 2.1))
    _timber_wall(stage, f"{root}/Walls/Left", materials, (-4.32, y, 1.09), (0.16, 3.4, 2.1), seed=2)
    # A broad right-hand window lets the three-quarter camera see the fireplace.
    _timber_wall(stage, f"{root}/Walls/RightSill", materials, (-0.68, y, 0.34), (0.16, 3.4, 0.6), seed=3)
    _timber_wall(stage, f"{root}/Walls/RightHeader", materials, (-0.68, y, 1.965), (0.16, 3.4, 0.35), seed=4)
    for index, py in enumerate((2.80, 6.00)):
        _static_box(stage, f"{root}/Walls/RightPost_{index}", materials["wood"], (-0.68, py, 1.20), (0.18, 0.18, 1.2))

    # Front windows sit beside a real 1.12 m opening; the articulated leaf is
    # created by the simulation, never duplicated by this decoration helper.
    for index, px in enumerate((-3.73, -1.27)):
        _timber_wall(stage, f"{root}/Facade/Sill_{index}", materials, (px, 2.78, 0.36), (1.34, 0.16, 0.64), seed=index)
        _timber_wall(
            stage, f"{root}/Facade/Header_{index}", materials, (px, 2.78, 1.87), (1.34, 0.16, 0.54), seed=index + 3
        )
        _box(stage, f"{root}/Facade/WindowCross_{index}", materials["wood"], (px, 2.68, 1.14), (1.24, 0.065, 0.055))
        _box(stage, f"{root}/Facade/WindowMullion_{index}", materials["wood"], (px, 2.68, 1.14), (0.055, 0.065, 0.92))
    for index, px in enumerate((-4.32, -3.10, -1.90, -0.68)):
        _static_box(stage, f"{root}/Facade/Post_{index}", materials["wood"], (px, 2.78, 1.09), (0.08, 0.18, 2.1))
    _static_box(stage, f"{root}/Facade/DoorLintel", materials["wood"], (x, 2.78, 2.04), (1.16, 0.18, 0.2))
    # Corner timbers and a shallow porch canopy give depth to the facade.
    _box(stage, f"{root}/Facade/PorchBeam", materials["wood"], (x, 2.51, 2.12), (3.98, 0.18, 0.16))
    _timber_gable(stage, f"{root}/Gables/Front", materials, x, 2.78, seed=1)
    _timber_gable(stage, f"{root}/Gables/Back", materials, x, 6.02, seed=3)

    UsdGeom.Xform.Define(stage, HOUSE_ROOF_PATH)
    for index, sign in enumerate((-1, 1)):
        rotation = (0.0, sign * 30.0, 0.0)
        _box(
            stage,
            f"{HOUSE_ROOF_PATH}/Timber_{index}",
            materials["roof"],
            (x + sign * 1.08, y, 2.73),
            (2.62, 4.00, 0.14),
            rotation,
        )
        _box(
            stage,
            f"{HOUSE_ROOF_PATH}/Snow_{index}",
            materials["snow"],
            (x + sign * 1.08, y, 2.84),
            (2.67, 4.06, 0.10),
            rotation,
        )
        for icicle in range(6):
            length = 0.10 + 0.09 * (0.5 + 0.5 * math.sin(icicle * 2.3 + index))
            _icicle(
                stage,
                f"{HOUSE_ROOF_PATH}/Icicle_{index}_{icicle}",
                materials["ice"],
                (x + sign * 2.22, 2.66 + icicle * 0.64, 2.17),
                length,
            )
    _box(stage, f"{HOUSE_ROOF_PATH}/Ridge", materials["snow"], (x, y, 3.42), (0.20, 4.08, 0.12))
    _box(stage, f"{HOUSE_ROOF_PATH}/Chimney", materials["stone"], (x, 5.70, 3.20), (0.48, 0.52, 1.0))
    _box(stage, f"{HOUSE_ROOF_PATH}/ChimneyCap", materials["snow"], (x, 5.70, 3.74), (0.60, 0.64, 0.10))

    # Side benches leave a wide route to the floor-level sitting spots.
    for index, px in enumerate((-3.99, -1.01)):
        _static_box(stage, f"{root}/Furniture/Bench_{index}", materials["wood"], (px, 4.65, 0.18), (0.38, 1.45, 0.28))
        _wood_board(
            stage, f"{root}/Furniture/BenchTop_{index}", materials, (px, 4.65, 0.33), (0.42, 1.50, 0.04), index + 2
        )
        _box(stage, f"{root}/Furniture/Cushion_{index}", materials["fabric_red"], (px, 4.65, 0.37), (0.35, 1.34, 0.05))
    _chalet_rug(stage, root, materials)
    _static_box(stage, f"{root}/Furniture/SideTable", materials["wood"], (-3.94, 3.45, 0.24), (0.42, 0.48, 0.4))
    _wood_board(stage, f"{root}/Furniture/TableTop", materials, (-3.94, 3.45, 0.46), (0.48, 0.54, 0.05), 4)
    for index in range(3):
        _box(
            stage,
            f"{root}/Furniture/Book_{index}",
            materials[("teal", "red", "cream")[index]],
            (-3.94, 3.45, 0.50 + index * 0.035),
            (0.22, 0.29, 0.03),
        )
    _chalet_reading_corner(stage, root, materials)

    fireplace = f"{root}/Fireplace"
    _static_box(stage, f"{fireplace}/Hearth", materials["stone"], (x, 5.67, 0.10), (1.30, 0.72, 0.12))
    for index, px in enumerate((x - 0.52, x + 0.52)):
        _static_box(stage, f"{fireplace}/Pier_{index}", materials["stone"], (px, 5.76, 0.67), (0.24, 0.48, 1.02))
        for course in range(6):
            _box(
                stage,
                f"{fireplace}/Stone_{index}_{course}",
                materials["stone_light" if course % 2 else "stone"],
                (px, 5.505, 0.24 + course * 0.16),
                (0.245, 0.055, 0.145),
            )
    _static_box(stage, f"{fireplace}/Lintel", materials["stone"], (x, 5.76, 1.12), (1.28, 0.50, 0.20))
    _wood_board(stage, f"{fireplace}/Mantel", materials, (x, 5.73, 1.26), (1.46, 0.65, 0.12), 1)
    _box(stage, f"{fireplace}/FireboxBack", materials["iron"], (x, 5.92, 0.65), (0.80, 0.035, 0.95))
    for index in range(3):
        _hearth_log(stage, f"{fireplace}/Log_{index}", materials, (x - 0.20 + index * 0.20, 5.71, 0.235), 0.075, 0.40)
    for index in range(5):
        _box(
            stage,
            f"{fireplace}/Grate_{index}",
            materials["iron"],
            (x - 0.32 + index * 0.16, 5.70, 0.175),
            (0.025, 0.45, 0.026),
        )
    for index in range(14):
        angle = index * 2.4
        _sphere(
            stage,
            f"{fireplace}/Ember_{index}",
            materials["fire_core"],
            (x + 0.31 * math.cos(angle), 5.71 + 0.15 * math.sin(angle), 0.183),
            (0.025, 0.018, 0.012),
        )
    UsdGeom.Xform.Define(stage, FIREPLACE_FLAMES_PATH)
    for index in range(7):
        px = x - 0.28 + index * 0.09
        flame = UsdGeom.Mesh.Define(stage, f"{FIREPLACE_FLAMES_PATH}/Flame_{index}")
        height = 0.24 + 0.12 * (0.5 + 0.5 * math.sin(index * 2.7))
        points, triangles = [], []
        for ring, (fraction, radius) in enumerate(
            ((0.0, 0.045), (0.25, 0.065), (0.55, 0.047), (0.82, 0.022), (1.0, 0.001))
        ):
            bend = 0.045 * math.sin(fraction * 2.2 + index) * fraction
            for vertex in range(8):
                angle = vertex * math.tau / 8.0
                points.append((bend + radius * math.cos(angle), 0.7 * radius * math.sin(angle), fraction * height))
                if ring:
                    a, b = (ring - 1) * 8 + vertex, (ring - 1) * 8 + (vertex + 1) % 8
                    triangles.extend((a, b, a + 8, b, b + 8, a + 8))
        flame.CreatePointsAttr(points)
        flame.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
        flame.CreateFaceVertexIndicesAttr(triangles)
        flame.CreateSubdivisionSchemeAttr("none")
        flame.CreateDoubleSidedAttr(True)
        _finish_shape(flame, materials["fire" if index % 2 else "fire_core"], (px, 5.63, 0.27))
    for index, px in enumerate((x - 0.48, x + 0.48)):
        _cylinder(stage, f"{fireplace}/Candle_{index}", materials["cream"], (px, 5.68, 1.42), 0.035, 0.20)
        _sphere(stage, f"{fireplace}/CandleGlow_{index}", materials["light"], (px, 5.68, 1.54), (0.018, 0.018, 0.035))
    _decorate_hearth(stage, root, fireplace, materials)

    for path, position, intensity, radius, color in (
        (f"{root}/PorchLight", (-2.5, 2.40, 1.90), 450.0, 0.12, (1.0, 0.48, 0.16)),
        (f"{root}/InteriorLight", (-2.5, 4.35, 1.85), 12000.0, 0.35, (1.0, 0.78, 0.55)),
        (f"{root}/Furniture/ReadingLantern/Light", (-1.02, 5.61, 1.19), 180.0, 0.04, (1.0, 0.62, 0.29)),
        (f"{root}/Furniture/HolidayFir/Light", (-3.69, 5.50, 1.16), 85.0, 0.05, (1.0, 0.57, 0.25)),
        (FIREPLACE_LIGHT_PATH, (-2.5, 5.42, 0.60), 1800.0, 0.22, (1.0, 0.36, 0.07)),
    ):
        light = UsdLux.SphereLight.Define(stage, path)
        light.CreateColorAttr(color)
        light.CreateIntensityAttr(intensity)
        light.CreateRadiusAttr(radius)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*position))
    _sphere(stage, f"{root}/PorchLampBulb", materials["light"], (-2.5, 2.43, 1.90), (0.045,) * 3)


def set_house_roof_visible(stage: Usd.Stage, visible: bool) -> None:
    """Toggle the visual roof for an interior cutaway, leaving contacts intact."""
    roof = UsdGeom.Imageable(stage.GetPrimAtPath(HOUSE_ROOF_PATH))
    roof.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)


def _woodland_rock(stage, path, material, position, radii, phase) -> None:
    """Author one low-poly stone whose convex collision hull matches its surface."""
    segments = 9
    points = [(0.0, 0.0, radii[2])]
    for latitude, radius_factor in ((0.35, 0.85), (-0.45, 1.0)):
        for index in range(segments):
            angle = math.tau * index / segments
            variation = 1.0 + 0.09 * math.sin(3.0 * angle + phase)
            points.append(
                (
                    radii[0] * radius_factor * variation * math.cos(angle),
                    radii[1] * radius_factor * variation * math.sin(angle),
                    radii[2] * latitude,
                )
            )
    points.append((0.0, 0.0, -radii[2]))
    triangles = []
    for index in range(segments):
        a, b = index + 1, (index + 1) % segments + 1
        triangles.extend((0, a, b, a, a + segments, b, b, a + segments, b + segments))
        triangles.extend((len(points) - 1, b + segments, a + segments))
    rock = UsdGeom.Mesh.Define(stage, path)
    rock.CreatePointsAttr(points)
    rock.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
    rock.CreateFaceVertexIndicesAttr(triangles)
    rock.CreateSubdivisionSchemeAttr("none")
    _finish_shape(rock, material, position)
    UsdPhysics.CollisionAPI.Apply(rock.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(rock.GetPrim()).CreateApproximationAttr("convexHull")


def _fixed_woodland_body(stage: Usd.Stage, path: str) -> None:
    """Anchor one independently rasterized woodland collider body to the world."""
    woodland = UsdGeom.Xform.Define(stage, path)
    # Cancel the chalet template scale, keeping the shared hill contract in
    # world metres for USD contacts, native MPM sampling, and camera motion.
    woodland.AddScaleOp().Set(Gf.Vec3f(1.0 / SCENERY_SCALE))
    UsdPhysics.RigidBodyAPI.Apply(woodland.GetPrim()).CreateKinematicEnabledAttr(False)
    mass = UsdPhysics.MassAPI.Apply(woodland.GetPrim())
    mass.CreateMassAttr(1000.0)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1000.0))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{path}Anchor")
    anchor.CreateBody1Rel().SetTargets([woodland.GetPath()])


def _add_woodland(stage, materials, *, snow_south_edge: float | None = None, mountain_railway: bool = False) -> None:
    """Add a fixed rolling hill and small collidable props beside the duck aisle."""
    root = WOODLAND_BODY_PATH
    _fixed_woodland_body(stage, root)

    # Independent convex caps keep overlapping terrain SDFs separate. Their
    # curved, asymmetric roofs are shared exactly with the physical snow sampler.
    for suffix, center, points, triangles, _ in hill_collider_geometry():
        body = f"{root}{suffix}"
        _fixed_woodland_body(stage, body)
        mesh_name = "RollingHill" if suffix == "Hill" else "Surface"
        hill = UsdGeom.Mesh.Define(stage, f"{body}/{mesh_name}")
        hill.CreatePointsAttr(points)
        hill.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
        hill.CreateFaceVertexIndicesAttr(triangles)
        hill.CreateSubdivisionSchemeAttr("none")
        _finish_shape(hill, materials["ground_snow"], center)
        prim = hill.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        # Preserve every authored cap vertex in Newton's native collider mesh.
        prim.ApplyAPI("NewtonMeshCollisionAPI")
        prim.GetAttribute("newton:maxHullVertices").Set(512)

    # Keep these on the separately proxied Woodland body. Merging overlapping
    # banks and ground boxes into one triangle SDF would leave internal faces.
    for name, points, indices in snow_bank_geometry():
        bank = UsdGeom.Mesh.Define(stage, f"{root}/SnowBanks/{name}")
        bank.CreatePointsAttr(points)
        bank.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
        bank.CreateFaceVertexIndicesAttr(indices)
        bank.CreateSubdivisionSchemeAttr("none")
        _finish_shape(bank, materials["ground_snow"], (0.0, 0.0, 0.0))
        UsdPhysics.CollisionAPI.Apply(bank.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(bank.GetPrim()).CreateApproximationAttr("convexHull")

    # All trunks and stones leave x=[-1.99, -1.51] clear. The articulated shrub
    # owns its separate contact area x=[-2.25, -1.40], y=[0.32, 0.78].
    for index, (x, y, height) in enumerate(WOODLAND_FIR_SPECS):
        if snow_south_edge is not None:
            (x0, previous_south), (x1, _) = SNOW_BED_BOUNDS
            if x0 < x < x1 and y < previous_south:
                if mountain_railway:
                    # Keep the displaced fir clear of the returning train and sled lane.
                    x, y = x1 + 0.45, snow_south_edge - 0.08
                else:
                    x, y = x1 + 0.23, snow_south_edge + 0.43
        path = f"{root}/SmallFirs/Fir_{index:02d}"
        _tree(stage, path, materials, x, y, height)
        UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f"{path}/Trunk"))

    for index, (x, y, rx, ry, rz) in enumerate(WOODLAND_ROCK_SPECS):
        _woodland_rock(
            stage,
            f"{root}/Stones/Boulder_{index:02d}",
            materials["stone_light" if index % 2 else "stone"],
            (x, y, rz * 0.83),
            (rx, ry, rz),
            index * 1.3,
        )
    for index, (x, y) in enumerate(WOODLAND_PEBBLE_POSITIONS):
        radius = 0.025 + 0.005 * (index % 3)
        _woodland_rock(
            stage,
            f"{root}/Stones/Pebble_{index:02d}",
            materials["stone_light"],
            (x, y, radius * 0.45),
            (radius * 1.3, radius, radius * 0.6),
            index * 0.9,
        )


def add_christmas_decorations(
    stage: Usd.Stage,
    *,
    gift_row_offset_y: float = 0.0,
    decorated_tree_offset_y: float = 0.0,
    snow_south_edge: float | None = None,
    mountain_railway: bool = False,
    rigid_snow: bool = False,
) -> None:
    """Author a snow-covered clearing with a decorated fir and little chalet.

    Call before ``sim.reset()`` so both Newton's visual model and USD renderers
    discover the geometry. The chalet and woodland provide fixed collision
    shapes; the caller owns the dynamic door, shrub, and irregular MPM snow.

    The optional offsets clear the railway. The mountain route also moves
    large firs clear of the extended line. The sleigh lane extends the snow
    opening south and places its foreground fir beside the course.
    """
    root = "/World/Christmas"
    UsdGeom.Xform.Define(stage, root).AddScaleOp().Set(Gf.Vec3f(SCENERY_SCALE))
    snow_material = create_snow_material(stage, f"{root}/Materials/Snow")
    materials = {
        "snow": snow_material,
        "ground_snow": snow_material,
        "ice": _material(stage, "FrostedIce", (0.65, 0.82, 0.98), roughness=0.18),
        "fir": _material(stage, "Fir", (0.018, 0.11, 0.065)),
        "wood": _material(stage, "Wood", (0.20, 0.075, 0.035)),
        "bark": _material(stage, "CharredBark", (0.075, 0.035, 0.018), roughness=0.98),
        "roof": _material(stage, "Roof", (0.12, 0.045, 0.025)),
        "red": _material(stage, "Cranberry", (0.65, 0.025, 0.045), roughness=0.27),
        "teal": _material(stage, "Teal", (0.018, 0.26, 0.24), roughness=0.3),
        "fabric_red": _material(stage, "RedWool", (0.38, 0.018, 0.028), roughness=0.98),
        "fabric_teal": _material(stage, "TealWool", (0.018, 0.16, 0.14), roughness=0.98),
        "gold": _material(stage, "Gold", (0.85, 0.48, 0.08), roughness=0.24, metallic=0.7),
        "light": _material(stage, "WarmLights", (1.0, 0.64, 0.20), roughness=0.25, emission=5.0),
        "iron": _material(stage, "Iron", (0.025, 0.04, 0.055), roughness=0.4, metallic=0.65),
        "grain": _material(stage, "TimberGrain", (0.13, 0.055, 0.018), roughness=0.6),
        "cream": _material(stage, "Cream", (0.75, 0.60, 0.38), roughness=0.8),
        "stone": _material(stage, "Slate", (0.20, 0.23, 0.25), roughness=0.92),
        "stone_light": _material(stage, "SlateLight", (0.32, 0.35, 0.36), roughness=0.92),
        "fire": _material(stage, "Fire", (1.0, 0.12, 0.008), roughness=0.5, emission=1.7),
        "fire_core": _material(stage, "FireCore", (1.0, 0.50, 0.07), roughness=0.5, emission=2.2),
    }
    for index in range(6):
        factor = 0.82 + index * 0.065
        materials[f"timber_{index}"] = _material(
            stage, f"Timber_{index}", (0.30 * factor, 0.145 * factor, 0.055 * factor), roughness=0.48
        )
    # Leave the walking volume open in the rendered blanket as well as physics;
    # a hidden z=0 plane would otherwise fill every depression with rigid-looking snow.
    resting_snow = create_resting_snow_material(stage, f"{root}/Materials/RestingSnow")
    for name, center, size in snow_ground_boxes(half_extent=12.0, south_edge=snow_south_edge, rigid_snow=rigid_snow):
        path = f"{root}/Snowfield/{name}"
        if name == "Backing":
            _box(
                stage,
                path,
                materials["ground_snow"],
                tuple(value / SCENERY_SCALE for value in center),
                tuple(value / SCENERY_SCALE for value in size),
            )
        else:
            _snowfield_box(stage, path, resting_snow, center, size)
    if not rigid_snow:
        transition = UsdGeom.Mesh.Define(stage, f"{root}/Snowfield/EntryTransition")
        transition.CreatePointsAttr(
            [tuple(value / SCENERY_SCALE for value in point) for point in snow_ground_transition_points()]
        )
        transition.CreateFaceVertexCountsAttr([4] * 6)
        transition.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        transition.CreateSubdivisionSchemeAttr("none")
        UsdShade.MaterialBindingAPI.Apply(transition.GetPrim()).Bind(materials["ground_snow"])
    _add_woodland(stage, materials, snow_south_edge=snow_south_edge, mountain_railway=mountain_railway)
    trees = (
        (1.5, 3.8, 3.6),
        (-6.4, 3.2, 2.7),
        (4.6, 3.3, 3.1),
        (-7.0, 5.3, 4.1),
        (6.0, 5.5, 4.3),
        (-2.0, 8.3, 4.0),
        (1.6, 7.5, 4.5),
        (4.2, 7.2, 3.7),
        (-5.4, -0.8, 2.7),
        (5.8, -0.2, 2.5),
        (-7.2, 7.5, 4.8),
    )
    railway_clearances = {1: (0.60, -0.06), 2: (0.30, 0.0), 3: (-0.60, 0.18), 5: (-0.18, 1.12), 6: (0.98, 1.20)}
    if mountain_railway:
        from _christmas_railway import railway_landscape_height

    for index, (x, y, height) in enumerate(trees):
        if index == 0:
            y += decorated_tree_offset_y / SCENERY_SCALE
        if mountain_railway and index in railway_clearances:
            dx, dy = railway_clearances[index]
            x += dx / SCENERY_SCALE
            y += dy / SCENERY_SCALE
        base_z = 0.0
        if mountain_railway:
            base_z = railway_landscape_height(x * SCENERY_SCALE, y * SCENERY_SCALE, mountain_route=True) / SCENERY_SCALE
        _tree(stage, f"{root}/Trees/Tree_{index:02d}", materials, x, y, height, decorated=index == 0, base_z=base_z)
        if base_z < 0.08:
            _sphere(
                stage,
                f"{root}/Drifts/Tree_{index:02d}",
                materials["snow"],
                (x, y, base_z - 0.025),
                (height * 0.32, height * 0.25, 0.14 + 0.008 * (index % 4)),
            )

    _add_chalet(stage, materials)

    for index, (px, py, size, color) in enumerate(
        (
            (0.55, 2.7, (0.48, 0.42, 0.38), "red"),
            (1.20, 2.6, (0.42, 0.40, 0.54), "teal"),
            (2.05, 2.65, (0.58, 0.42, 0.34), "red"),
            (2.55, 3.05, (0.36, 0.38, 0.49), "teal"),
        )
    ):
        position = (px, py + gift_row_offset_y / SCENERY_SCALE, size[2] / 2 + 0.025)
        _gift(stage, f"{root}/Gifts/Gift_{index}", materials, position, size, color)

    # Keep the whole festoon in front of the roof overhang and above the route.
    festoon_y = 2.25
    for index, px in enumerate((-3.4, 4.0)):
        _cylinder(stage, f"{root}/Festoon/Post_{index}", materials["wood"], (px, festoon_y, 1.65), 0.055, 3.3)
    wire_centers = [
        (-3.4 + 7.4 * index / 64.0, festoon_y, 3.255 - 0.60 * math.sin(math.pi * index / 64.0)) for index in range(65)
    ]
    _wire(stage, f"{root}/Festoon/Wire", materials["iron"], wire_centers)
    for index in range(33):
        fraction = index / 32.0
        px = -3.4 + 7.4 * fraction
        pz = 3.2 - 0.60 * math.sin(math.pi * fraction)
        _cylinder(
            stage, f"{root}/Festoon/Socket_{index:02d}", materials["iron"], (px, festoon_y, pz + 0.043), 0.009, 0.025
        )
        _sphere(
            stage, f"{root}/Festoon/Bulb_{index:02d}", materials["light"], (px, festoon_y, pz), (0.035, 0.035, 0.045)
        )

    # Portable USD lights for RTX. Newton GL uses its configured directional light.
    from _christmas_environment import christmas_lighting_settings

    lighting = christmas_lighting_settings()
    dome = UsdLux.DomeLight.Define(stage, f"{root}/Lighting/Sky")
    # Neutral fill keeps snow white. A broad, low side light reveals the shallow
    # foot impressions without increasing snow emission or sharpening shadows.
    dome.CreateColorAttr(lighting["flat_sky_color"])
    dome.CreateIntensityAttr(lighting["flat_sky_intensity"])
    key = UsdLux.DistantLight.Define(stage, f"{root}/Lighting/Moon")
    key.CreateColorAttr(lighting["key_color"])
    key.CreateIntensityAttr(lighting["key_intensity"])
    key.CreateAngleAttr(lighting["key_angle_degrees"])
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*lighting["key_rotation"]))
    for index, position in enumerate(((1.5, 3.2, 2.5), (-2.5, 2.3, 2.2), (0.0, -3.0, 3.0))):
        light = UsdLux.SphereLight.Define(stage, f"{root}/Lighting/Warm_{index}")
        light.CreateColorAttr((1.0, 0.65, 0.30))
        light.CreateIntensityAttr(150.0 if index < 2 else 100.0)
        light.CreateRadiusAttr(0.4)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*position))
