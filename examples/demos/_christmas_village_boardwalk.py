# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Author the station's timber grade crossing and adjoining village path."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from _christmas_decor import SNOW_FRINGE_OBSTACLES
from _christmas_railway import (
    TRACK_RADIUS,
    TRACK_RAIL_RADII,
    rail_surface_height,
    track_azimuth,
    track_distance,
    track_xy,
)
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull, cKDTree

STATION = "/World/ChristmasTrainScenery/Station"
DIRECTORY = f"{STATION}/VillageWalk"
DECK_DEPTH = 0.020
PLANK_LENGTH = 0.060
CROSSING_ANGLE = 4.125
_CROSSING_HALF_WIDTH = 0.56
_CROSSING_HALF_SPAN = 0.27
_JOIN_HALF_SPAN = 0.218
_JOIN_HEIGHT = 0.004
_GRAIN_TEXTURE = Path(__file__).with_name("assets") / "christmas_village" / "boardwalk_timber.png"
_WALK_TEXTURE = _GRAIN_TEXTURE.with_name("boardwalk_planks.png")

_crossing_center = track_distance(CROSSING_ANGLE, mountain_route=True)
_join_angles = track_azimuth(_crossing_center + _JOIN_HALF_SPAN * np.array((-1.0, 1.0)), mountain_route=True)
_seam = track_xy(_join_angles, -_CROSSING_HALF_WIDTH, mountain_route=True).mean(axis=0)
KNOTS = np.asarray(
    (
        (*_seam, _JOIN_HALF_SPAN, _JOIN_HEIGHT),
        (-0.77, -1.015, 0.235, 0.016),
        (-0.70, -0.83, 0.175, 0.019),
        (-0.57, -0.58, 0.163, 0.020),
        (-0.50, -0.30, 0.160, 0.024),
        (-0.49, 0.20, 0.157, 0.026),
        (-0.49, 0.79, 0.157, 0.026),
        (-0.51, 1.015, 0.166, 0.026),
        (-0.672, 1.129, 0.158, 0.026),
        (-0.88, 1.263, 0.155, 0.027),
        (-1.055, 1.304, 0.151, 0.026),
        (-1.30, 1.31, 0.151, 0.022),
        (-1.49, 1.385, 0.145, 0.011),
        (-1.66, 1.448, 0.145, 0.004),
    )
)
DISTANCES = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(KNOTS[:, :2], axis=0), axis=1))]
ROAD = PchipInterpolator(DISTANCES, KNOTS, axis=0)
LANDMARKS = np.asarray(SNOW_FRINGE_OBSTACLES)


def _smoothstep(value: np.ndarray) -> np.ndarray:
    progress = np.clip(value, 0.0, 1.0)
    return progress * progress * (3.0 - 2.0 * progress)


def crossing_surface(fractions: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Sample the rail-height panels and eased approaches in rail coordinates."""
    fractions = fractions[:, None]
    offsets = offsets[None, :]
    end_blend = _smoothstep((abs(offsets) - 0.33) / (_CROSSING_HALF_WIDTH - 0.33))
    span = _CROSSING_HALF_SPAN + (_JOIN_HALF_SPAN - _CROSSING_HALF_SPAN) * end_blend
    angles = track_azimuth(_crossing_center + fractions * span, mountain_route=True)
    xy = track_xy(angles, offsets, mountain_route=True)
    # Join the first walking planks along a single straight end seam.
    start, stop = track_xy(_join_angles[:, None], offsets, mountain_route=True)
    chord = (start + stop) / 2.0 + (stop - start) / 2.0 * fractions[..., None]
    xy += end_blend[..., None] * (chord - xy)
    rail_height = rail_surface_height(TRACK_RADIUS + offsets, angles, mountain_route=True)
    edge_relief = 0.006 * np.maximum(1.0 - span * (1.0 - abs(fractions)) / 0.080, 0.0)
    z = rail_height - 0.006 - edge_relief
    blend = _smoothstep((abs(offsets) - 0.150) / (_CROSSING_HALF_WIDTH - 0.150))
    z += blend * (_JOIN_HEIGHT - z)
    return np.concatenate((xy, z[..., None]), axis=-1)


def sections(distance):
    """Return edge-trimmed right/left top and bottom vertices of each section."""
    samples = ROAD(distance)
    behind = ROAD(np.clip(distance - 0.17, 0.0, DISTANCES[-1]))[:, :2]
    ahead = ROAD(np.clip(distance + 0.17, 0.0, DISTANCES[-1]))[:, :2]
    tangent = ahead - behind
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    corner = np.clip((distance - (DISTANCES[6] - 0.16)) / 0.34, 0.0, 1.0)[:, None]
    tangent = (1.0 - corner) * np.array((0.0, 1.0)) + corner * tangent
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    deltas = LANDMARKS[None, :, :2] - samples[:, None, :2]
    lateral = np.einsum("nki,ni->nk", deltas, normal)
    longitudinal = np.einsum("nki,ni->nk", deltas, tangent)
    radius = LANDMARKS[:, 2] + 0.014
    intrusion = np.sqrt(np.maximum(0.0, radius**2 - longitudinal**2))
    widths = []
    for side in (-1.0, 1.0):
        free_distance = np.where(
            (side * lateral > 0.0) & (np.abs(longitudinal) < radius), side * lateral - intrusion, np.inf
        )
        width = samples[:, 2]
        if side > 0.0:
            # Give the ducks room to turn without stepping off the inner edge.
            start = np.clip((samples[:, 1] - 0.43) / 0.22, 0.0, 1.0)
            end = np.clip((1.22 - samples[:, 1]) / 0.22, 0.0, 1.0)
            extension = 0.14 * (start * start * (3.0 - 2.0 * start)) * (end * end * (3.0 - 2.0 * end))
            width = width + extension
        widths.append(np.minimum(width, free_distance.min(axis=1)))
    deck = np.empty((len(distance), 4, 3))
    deck[:, 0, :2] = samples[:, :2] - widths[0][:, None] * normal
    deck[:, 1, :2] = samples[:, :2] + widths[1][:, None] * normal
    deck[:, :2, 2] = samples[:, 3, None]
    seam = crossing_surface(np.array((1.0, -1.0)), np.array((-_CROSSING_HALF_WIDTH,)))[:, 0, :2] - _seam
    blend = _smoothstep(1.0 - distance / 0.21)[:, None, None]
    deck[:, :2, :2] += blend * (samples[:, None, :2] + seam[None, :] - deck[:, :2, :2])
    deck[:, 2:, :2] = deck[:, [1, 0], :2]
    deck[:, 2:, 2] = deck[:, [1, 0], 2] - DECK_DEPTH
    return deck


@lru_cache
def plank_rings() -> np.ndarray:
    """Use common end rings so adjoining planks meet across their full depth."""
    count = int(np.ceil(DISTANCES[-1] / PLANK_LENGTH))
    return sections(np.linspace(0.0, DISTANCES[-1], count + 1))


def _convex_faces(points: np.ndarray) -> np.ndarray:
    """Orient the small convex hull's triangles outward."""
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    backwards = np.einsum("ni,ni->n", np.cross(b - a, c - a), hull.equations[:, :3]) < 0.0
    faces[backwards] = faces[backwards, ::-1]
    return faces


def _wood_materials(stage):
    """Share a small, metre-scaled wood texture across the crossing and walk."""
    from _christmas_decor import _material

    from pxr import Sdf, UsdShade

    colors = ((0.26, 0.133, 0.062), (0.28, 0.144, 0.068), (0.25, 0.127, 0.059), (0.26, 0.133, 0.062))
    materials = []
    for index, color in enumerate(colors):
        material = _material(stage, f"VillageWalkTimber{index}", color, roughness=0.77)
        path = material.GetPath()
        reader = UsdShade.Shader.Define(stage, f"{path}/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, f"{path}/WoodGrain")
        texture.CreateIdAttr("UsdUVTexture")
        texture_path = _WALK_TEXTURE if index == 3 else _GRAIN_TEXTURE
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture_path.resolve())))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tint = (0.99, 1.06, 0.94, 1.0)[index]
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((tint, tint, tint, 1.0))
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        surface = UsdShade.Shader.Get(stage, f"{path}/Surface")
        surface.GetInput("diffuseColor").ConnectToSource(texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        materials.append(material)
    return colors, materials


def _panel(stage, path, top, depth, *, uv=None, finish=None):
    """Close a sampled deck over its two side faces and end cuts."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    bottom = top[:, ::-1].copy()
    bottom[..., 2] -= depth
    rings = np.concatenate((top, bottom), axis=1)
    ids = np.arange(rings.shape[0] * rings.shape[1]).reshape(rings.shape[:2])
    across = np.roll(ids, -1, axis=1)
    sides = np.stack((ids[:-1], across[:-1], across[1:], ids[1:]), axis=-1).reshape(-1, 4)
    # Close each contoured end with vertical strips, including their footings.
    columns = top.shape[1]
    first = np.column_stack(
        (ids[0, 1:columns], ids[0, : columns - 1], ids[0, :columns:-1], ids[0, -2 : columns - 1 : -1])
    )
    last = np.column_stack(
        (ids[-1, : columns - 1], ids[-1, 1:columns], ids[-1, -2 : columns - 1 : -1], ids[-1, :columns:-1])
    )
    faces = np.concatenate((sides, first, last))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(rings.reshape(-1, 3).tolist())
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if finish is not None:
        color, material = finish
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if uv is not None:
        st = np.concatenate((uv, uv[:, ::-1]), axis=1)
        UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
            st.reshape(-1, 2).tolist()
        )
    return mesh


def _crossing_ranges():
    inboard, outboard = (radius - TRACK_RADIUS for radius in TRACK_RAIL_RADII)
    # Keep the previously measured flange and lateral suspension envelope open.
    return (
        ("VillageApron", -_CROSSING_HALF_WIDTH, inboard - 0.031, 5),
        ("BetweenRails", inboard + 0.042, outboard - 0.042, 1),
        ("StationApron", outboard + 0.031, _CROSSING_HALF_WIDTH, 5),
    )


def _author_crossing(stage, path, fixed_body, finishes) -> None:
    from pxr import UsdPhysics

    fixed_body(stage, path)
    fractions = np.unique(np.r_[np.linspace(-1.0, 1.0, 19), -0.63, 0.63])
    for section, (name, lower, upper, boards) in enumerate(_crossing_ranges()):
        widths = np.linspace(lower, upper, boards + 1)
        offsets = np.linspace(lower, upper, boards * 4 + 1)
        collider = _panel(stage, f"{path}/{name}Collider", crossing_surface(fractions, offsets), 0.045)
        collider.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr("none")
        for index, (start, end) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            # The 0.6 mm board joints sit over the same continuous bearing surface.
            offsets = np.linspace(start + (0.0003 if index else 0.0), end - (0.0003 if index + 1 < boards else 0.0), 5)
            u, v = np.meshgrid(fractions * 0.32 + 0.13 * (index + section), offsets / 0.22, indexing="ij")
            _panel(
                stage,
                f"{path}/{name}Board_{index:02d}",
                crossing_surface(fractions, offsets),
                0.033,
                uv=np.stack((u, v), axis=-1),
                finish=finishes[(index + section) % len(finishes)],
            )


@lru_cache
def _station_rings(ramp_x: float, ramp_y: float, ramp_width: float) -> np.ndarray:
    """Turn the snow-covered ramp landing into a drained timber approach."""
    seam = crossing_surface(np.array((-1.0, 1.0)), np.array((_CROSSING_HALF_WIDTH,)))[:, 0]
    center = seam[:, :2].mean(axis=0)
    knots = np.array(((*center, 0.21), (0.29, -1.945, 0.17), (0.41, -1.969, 0.15), (ramp_x, ramp_y, ramp_width)))
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(knots[:, :2], axis=0), axis=1))]
    distance = np.linspace(0.0, distances[-1], int(np.ceil(distances[-1] / PLANK_LENGTH)) + 1)
    road = PchipInterpolator(distances, knots, axis=0)
    samples = road(distance)
    tangent = road.derivative()(distance)[:, :2]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    perpendicular = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    edges = np.empty((len(distance), 2, 3))
    edges[:, :, :2] = (
        samples[:, None, :2] + (samples[:, 2, None] * perpendicular)[:, None, :] * np.array((-1, 1))[None, :, None]
    )
    edges[:, :, 2] = _JOIN_HEIGHT + 0.0015 * np.sin(np.pi * distance / distances[-1])[:, None]
    transition = _smoothstep(1.0 - distance / 0.21)[:, None, None]
    edges[:, :, :2] += transition * (samples[:, None, :2] + seam[None, :, :2] - center - edges[:, :, :2])
    # The east-facing approach meets the west side of the merge apron.
    edges[-1] = ((ramp_x, ramp_y - ramp_width, 0.006), (ramp_x, ramp_y + ramp_width, 0.006))
    bottom = edges[:, ::-1].copy()
    bottom[..., 2] -= DECK_DEPTH
    return np.concatenate((edges, bottom), axis=1)


def _author_walk(stage, path, rings, finish) -> None:
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    UsdGeom.Xform.Define(stage, path)
    widths = np.linalg.norm(rings[:, 0] - rings[:, 1], axis=1)
    color, material = finish

    # Individual timber slats follow the turns without bending the grain.
    for index, (start, end) in enumerate(zip(rings[:-1], rings[1:], strict=True)):
        points = np.concatenate((start, end))
        faces = _convex_faces(points)
        plank = UsdGeom.Mesh.Define(stage, f"{path}/Support_{index:02d}")
        plank.CreatePointsAttr(points.tolist())
        plank.CreateFaceVertexCountsAttr([3] * len(faces))
        plank.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        plank.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        plank.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdShade.MaterialBindingAPI.Apply(plank.GetPrim()).Bind(material)
        phase = (index * 0.237) % 1.0
        right_edge = np.repeat(widths[index : index + 2] / 0.72, 4)
        u = phase + right_edge * np.tile((1.0, 0.0, 0.0, 1.0), 2)
        st = np.column_stack((u, np.repeat((0.0, 1.0), 4)))
        UsdGeom.PrimvarsAPI(plank.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
            st.tolist()
        )
        UsdPhysics.CollisionAPI.Apply(plank.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(plank.GetPrim()).CreateApproximationAttr("convexHull")


def author(stage, crossing_path, fixed_body, *, ramp_landing: tuple[float, float, float]):
    """Author the crossing and approaches and return the approach timber finish."""
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg

    from isaaclab.sim.schemas import apply_collision_properties

    finishes = tuple(zip(*_wood_materials(stage), strict=True))
    station_path = f"{STATION}/CrossingApproach"
    _author_crossing(stage, crossing_path, fixed_body, finishes[:3])
    _author_walk(stage, DIRECTORY, plank_rings(), finishes[-1])
    _author_walk(stage, station_path, _station_rings(*ramp_landing), finishes[-1])
    for path in (f"{crossing_path}/.*Collider", f"{DIRECTORY}/Support_.*", f"{station_path}/Support_.*"):
        apply_collision_properties(path, [NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.0)], stage=stage)
    return finishes[-1][1]


def _station_apron_bounds() -> np.ndarray:
    from _christmas_train_passengers import _STATION_APRON_SOUTH_Y, _STATION_APRON_X, station_ramp_landing

    _, apron_y, half_width = station_ramp_landing()
    return np.asarray(((_STATION_APRON_X[0], _STATION_APRON_SOUTH_Y), (_STATION_APRON_X[1], apron_y + half_width)))


def station_apron_distance(xy: np.ndarray) -> np.ndarray:
    """Return distances to the solid lower deck footprint for snow landscaping."""
    lower, upper = _station_apron_bounds()
    return np.linalg.norm(np.maximum(np.maximum(lower - xy, xy - upper), 0.0), axis=-1)


@lru_cache
def _carve_data():
    from _christmas_train_passengers import station_ramp_landing

    apron_x, apron_y, half_width = station_ramp_landing()
    apron_x_bounds, apron_y_bounds = _station_apron_bounds().T
    apron = np.asarray([[(x, y, 0.006) for y in apron_y_bounds] for x in apron_x_bounds])
    decks = [
        (plank_rings()[:, :2], DECK_DEPTH),
        (_station_rings(apron_x, apron_y, half_width)[:, :2], DECK_DEPTH),
        (apron, 0.024),
    ]
    for _, lower, upper, boards in _crossing_ranges():
        top = crossing_surface(np.linspace(-1.0, 1.0, 29), np.linspace(lower, upper, 7 * boards + 1))
        decks.append((top, 0.045))
    surfaces = []
    for top, depth in decks:
        xy = top[..., :2]
        footprint = np.concatenate((xy[:, 0], xy[-1, 1:], xy[-2::-1, -1], xy[0, -2:0:-1]), axis=0)
        # Midpoints keep nearest-depth lookups away from the edges of wide walks.
        samples = np.concatenate((top.reshape(-1, 3), top.mean(axis=1)))
        surfaces.append((footprint, cKDTree(samples[:, :2]), samples[:, 2], depth))
    return surfaces


def _inside_footprint(xy: np.ndarray, footprint: np.ndarray, padding: float) -> np.ndarray:
    """Test the joined outline and its narrow contact clearance."""
    edge_start = footprint
    edge_end = np.roll(footprint, -1, axis=0)
    edge = edge_end - edge_start
    edge_squared = np.einsum("ni,ni->n", edge, edge)
    rise = np.where(edge[:, 1] != 0.0, edge[:, 1], 1.0)
    inside = np.zeros(len(xy), dtype=bool)
    for start in range(0, len(xy), 1024):
        points = xy[start : start + 1024]
        delta = points[:, None] - edge_start
        crosses_height = (edge_start[:, 1] > points[:, 1, None]) != (edge_end[:, 1] > points[:, 1, None])
        crosses_right = delta[..., 0] < delta[..., 1] * edge[:, 0] / rise
        crossed_odd = np.count_nonzero(crosses_height & crosses_right, axis=1) % 2 != 0
        fraction = np.clip(np.einsum("nki,ki->nk", delta, edge) / edge_squared, 0.0, 1.0)
        separation = delta - fraction[..., None] * edge
        near_edge = (np.einsum("nki,nki->nk", separation, separation) <= padding**2).any(axis=1)
        inside[start : start + len(points)] = crossed_odd | near_edge
    return inside


def clear_particles(scene) -> dict[str, int]:
    """Remove only centres within a particle radius of the coupled planks."""
    surfaces = _carve_data()
    counts = {}
    for name, asset in vars(scene).items():
        if not name.startswith("snow_"):
            continue
        positions = np.asarray(getattr(asset.spawn, "positions", None))
        if positions.ndim != 2 or not len(positions):
            continue
        keep = np.ones(len(positions), dtype=bool)
        for footprint, tree, heights, depth in surfaces:
            low, high = footprint.min(axis=0) - 0.006, footprint.max(axis=0) + 0.006
            in_xy = ((positions[:, :2] >= low) & (positions[:, :2] <= high)).all(axis=1)
            in_z = (positions[:, 2] > heights.min() - depth - 0.006) & (positions[:, 2] < heights.max() + 0.008)
            candidates = np.flatnonzero(in_xy & in_z & keep)
            nearby = positions[candidates]
            over_deck = _inside_footprint(nearby[:, :2], footprint, padding=0.006)
            tops = heights[tree.query(nearby[:, :2])[1]]
            intersects = over_deck & (nearby[:, 2] > tops - depth - 0.006) & (nearby[:, 2] < tops + 0.008)
            keep[candidates[intersects]] = False
        if keep.all():
            continue
        for field in ("positions", "velocities", "mass", "radius"):
            values = getattr(asset.spawn, field, None)
            if values is not None and np.ndim(values) and len(values) == len(positions):
                setattr(asset.spawn, field, np.asarray(values)[keep].tolist())
        counts[name] = int((~keep).sum())
    return counts


@lru_cache(maxsize=1)
def centerline() -> np.ndarray:
    """Sample the centerline shared by visible planks and their colliders."""
    return ROAD(np.linspace(0.0, DISTANCES[-1], 300))[:, :2]
