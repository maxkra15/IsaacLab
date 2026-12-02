# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Snow material and two-way robot coupling for the Christmas village demo."""

from __future__ import annotations

import math
from functools import cache, partial

import numpy as np
from _christmas_decor import WOODLAND_BODY_PATTERN
from _christmas_hill import HILL_BASE_DEPTH, HILL_SURFACE_DEPTH, sample_hill_cover
from _christmas_snow_visuals import SNOW_COLOR, create_snow_material, snow_visual_material_cfg

ROBOT_PATTERN = r"/World/envs/env_.*/(Microduck_[^/]+|HouseDoor|Shrub|RollingSnowCore|SnowStartGate)"
GROUND_PATTERN = r"/World/envs/env_.*/SnowGround"
HOUSE_PATTERN = r"/World/Christmas/Chalet"
WOODLAND_PATTERN = WOODLAND_BODY_PATTERN
SNOWBALL_RADII = (0.10,)
# Let the seed settle and roll under gravity from the first physics tick.
# Holding it inactive above settling snow made the opening visibly hover.
SNOWBALL_RELEASE_TIME = 0.0
SNOWBALL_INITIAL_JP = 0.975
SNOW_HILL_DEPTH = HILL_BASE_DEPTH + HILL_SURFACE_DEPTH
SNOW_BASE_INITIAL_JP = 0.90
SNOW_SURFACE_INITIAL_JP = 0.95
SNOW_HILL_INITIAL_JP = 0.99
HILL_SUBSTRATE_ADHESION_PA = 3000.0
SNOW_LAYER_INTERFACE_Z = 0.004
SNOW_ENTRY_SURFACE_START_Y = 1.10
SNOWFALL_BOUNDS = ((-3.9, -1.9, 1.8), (-1.15, 1.25, 3.0))
SNOWFALL_COUNT = 16384
SNOWFALL_RADIUS = 0.0025
SNOWFALL_DENSITY = 20.0
SNOWFALL_PARKING = (0.0, 0.0, -10.0)
_CLEARING_PRIM = "SnowCarpetClearing"


def _rollout_surface_mask(points: np.ndarray) -> np.ndarray:
    """Select a rounded flat runout patch without changing its particle geometry."""
    from _christmas_decor import HILL_BOUNDS, SNOW_BED_BOUNDS

    half_width = 0.18
    start = HILL_BOUNDS[1][0] + half_width
    end = SNOW_BED_BOUNDS[1][0] - 0.10 - half_width
    if end <= start:
        raise ValueError("The snow apron is too short for the rounded runout patch.")
    nearest_x = points[:, 0].clip(start, end)
    return (points[:, 0] - nearest_x) ** 2 + (points[:, 1] - 0.86) ** 2 <= half_width**2


def _powder_samples(voxel_size, *, south_edge=None, include_hill=True):
    """Sample a resolved walking pack with a firm base and a yielding surface."""
    from _christmas_decor import (
        HILL_BOUNDS,
        HILL_CREST_X,
        SNOW_BACKING_Z,
        SNOW_BED_BOUNDS,
        SNOW_FRINGE_OBSTACLES,
        SNOW_SURFACE_Z,
        SNOW_TRANSITION_START,
        hill_support_heights,
        snow_bed_heights,
    )
    from _christmas_shrub import SHRUB_POSITION, SHRUB_STEM_CENTER_Z, SHRUB_STEM_LENGTH, SHRUB_STEM_RADIUS

    spacing = voxel_size / 2.0

    def box(lower, upper):
        lower, upper = np.asarray(lower), np.asarray(upper)
        count = np.ceil((upper - lower) / spacing).astype(int)
        cell = (upper - lower) / count
        axes = [lower[i] + (np.arange(count[i]) + 0.5) * cell[i] for i in range(3)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        return points, float(np.prod(cell))

    # Retain the first edge column while leaving the particle sphere and its
    # bounded jitter clear of the rigid side walls. Z layering is unchanged;
    # box() derives the represented volume from the adjusted XY cell sizes.
    edge_inset = 0.002
    (x0, original_south), (x1, y1) = SNOW_BED_BOUNDS
    y0 = original_south if south_edge is None else south_edge
    lower = (x0 + edge_inset, y0 + edge_inset, SNOW_BACKING_Z + 0.004)
    upper = (*(value - edge_inset for value in SNOW_BED_BOUNDS[1]), SNOW_SURFACE_Z)
    carpet, carpet_volume = box(lower, upper)
    backing, surface = np.asarray([snow_bed_heights(y) for y in carpet[:, 1]]).T
    radius_margin = 0.5 * np.cbrt(carpet_volume) + 0.15 * spacing
    depth = upper[2] - lower[2]
    half_cell_height = 0.5 * depth / math.ceil(depth / spacing)
    slope = (snow_bed_heights(SNOW_BED_BOUNDS[1][1])[0] - SNOW_BACKING_Z) / (
        SNOW_BED_BOUNDS[1][1] - SNOW_TRANSITION_START
    )
    backing_margin = radius_margin * np.where(carpet[:, 1] > SNOW_TRANSITION_START, math.sqrt(1.0 + slope**2), 1.0)
    keep = (carpet[:, 2] - backing_margin >= backing + 0.001) & (carpet[:, 2] <= surface - half_cell_height + 1.0e-8)
    keep &= (carpet[:, 0] >= x0 + radius_margin) & (carpet[:, 0] <= x1 - radius_margin)
    keep &= (carpet[:, 1] >= y0 + radius_margin) & (carpet[:, 1] <= y1 - radius_margin)
    # The convex hill includes tapered shoulders outside the rolling lane.
    # Exclude their full footprint, allowing for particle radius and jitter;
    # otherwise ground-level snow would start deeply inside the collider.
    margin = 0.5 * np.cbrt(carpet_volume) + 0.15 * spacing
    columns, column_index = np.unique(carpet[:, :2], axis=0, return_inverse=True)
    inside_hill = np.zeros(len(columns), dtype=bool)
    for offset in ((0.0, 0.0), (-margin, -margin), (-margin, margin), (margin, -margin), (margin, margin)):
        inside_hill |= hill_support_heights(columns + offset) > 0.0
    if south_edge is not None:
        extension = columns[:, 1] < original_south
        for x, y, radius in SNOW_FRINGE_OBSTACLES:
            inside_hill |= extension & (np.linalg.norm(columns - (x, y), axis=1) < radius + margin)
    carpet = carpet[keep & ~inside_hill[column_index]]
    samples = {
        "snow_base": (carpet[carpet[:, 2] < SNOW_LAYER_INTERFACE_Z], carpet_volume),
        "snow_carpet": (carpet[carpet[:, 2] >= SNOW_LAYER_INTERFACE_Z], carpet_volume),
    }
    if include_hill:
        (_, hill_y0), (hill_x1, hill_y1) = HILL_BOUNDS
        hill, hill_volume = box(
            (HILL_CREST_X, hill_y0 + 0.02, 0.004),
            (hill_x1, hill_y1 - 0.02, 0.004 + HILL_BASE_DEPTH),
        )
        hill[:, 2] += hill_support_heights(hill[:, :2])
        samples["snow_hill"] = hill, hill_volume
    stem_center = np.asarray(SHRUB_POSITION) + (0.0, 0.0, SHRUB_STEM_CENTER_Z)
    for name, (points, volume) in samples.items():
        relative = points - stem_center
        relative[:, 2] -= relative[:, 2].clip(-SHRUB_STEM_LENGTH / 2.0, SHRUB_STEM_LENGTH / 2.0)
        # Distance to the capsule's axis segment. The Euclidean jitter bound
        # protects the complete representative particle sphere after sampling.
        clearance = SHRUB_STEM_RADIUS + 0.5 * np.cbrt(volume) + math.sqrt(3.0) * 0.15 * spacing
        samples[name] = points[np.linalg.norm(relative, axis=1) > clearance], volume
    return samples


def _fringe_samples(voxel_size, *, south_edge=None):
    """Sample shallow, irregular edge snow without altering the deep walking bed.

    The south/east fringe rests on the existing exterior ground at zero height.
    Its depth tapers outward; shortened cells carry their actual represented
    volume. A separate random stream preserves every original scene particle.
    """
    from _christmas_decor import SNOW_BED_BOUNDS, SNOW_FRINGE_END_Y, SNOW_FRINGE_OBSTACLES, snow_bank_geometry
    from scipy.spatial import ConvexHull

    spacing = voxel_size / 2.0
    (x0, y0), (x1, _) = SNOW_BED_BOUNDS
    y0 = y0 if south_edge is None else south_edge
    axes = (
        np.arange(x0 + spacing / 2.0, x1 + 0.08, spacing),
        np.arange(y0 - 0.08 + spacing / 2.0, SNOW_FRINGE_END_Y, spacing),
    )
    xy = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    x, y = xy.T
    south_width = 0.06 + 0.015 * np.cos(math.tau * (x - x0) / 0.52) + 0.005 * np.sin(math.tau * (x - x0) / 0.25)
    east_width = 0.06 + 0.015 * np.cos(math.tau * (y - y0) / 0.59) + 0.005 * np.sin(math.tau * (y - y0) / 0.29)
    banks = snow_bank_geometry()
    east_vertices = np.asarray(next(vertices for name, vertices, _ in banks if name == "East"))
    junction = east_vertices[np.isclose(east_vertices[:, 1], SNOW_FRINGE_END_Y)]
    junction_width = junction[:, 0].max() - x1
    blend = np.clip((SNOW_FRINGE_END_Y - y) / 0.15, 0.0, 1.0)
    east_width = blend * east_width + (1.0 - blend) * junction_width
    south_distance, east_distance = y0 - y, x - x1
    south = (x < x1) & (south_distance > 0.0) & (south_distance < south_width)
    east = (y >= y0) & (east_distance > 0.0) & (east_distance < east_width)
    fraction = np.maximum(
        np.where(south, 1.0 - south_distance / south_width, 0.0),
        np.where(east, 1.0 - east_distance / np.maximum(east_width, 1.0e-8), 0.0),
    )
    # Continue around the outside southeast corner instead of leaving a sharp
    # empty quadrant between the two edge strips. Match their endpoint widths.
    corner = (east_distance > 0.0) & (south_distance > 0.0)
    corner_south_width = (
        0.06 + 0.015 * math.cos(math.tau * (x1 - x0) / 0.52) + 0.005 * math.sin(math.tau * (x1 - x0) / 0.25)
    )
    corner_fraction = 1.0 - np.hypot(east_distance / 0.075, south_distance / corner_south_width)
    fraction = np.maximum(fraction, np.where(corner, corner_fraction, 0.0))
    depth = 0.02 * fraction
    keep = depth >= 0.005
    xy, depth = xy[keep], depth[keep]
    count = np.ceil(depth / spacing).astype(int)
    dz = depth / count
    columns = np.repeat(np.arange(len(xy)), count)
    levels = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    volume = spacing**2 * dz[columns]
    radius = 0.5 * np.cbrt(volume)
    jitter = 0.15 * spacing
    # Leave the complete sphere clear of the exterior z=0 plane, including
    # its bounded vertical jitter. At the default grid the layer starts at 4 mm.
    bottom = np.maximum(0.004, radius + jitter + 0.001 - dz[columns] / 2.0)
    points = np.column_stack((xy[columns], bottom + (levels + 0.5) * dz[columns]))
    clearance = radius + math.sqrt(3.0) * jitter + 0.001
    keep = np.ones(len(points), dtype=bool)
    for obstacle_x, obstacle_y, obstacle_radius in SNOW_FRINGE_OBSTACLES:
        keep &= np.linalg.norm(points[:, :2] - (obstacle_x, obstacle_y), axis=1) > obstacle_radius + clearance
    for _, vertices, _ in banks:
        planes = ConvexHull(vertices).equations
        # Separating-plane rejection is conservative at convex corners and
        # guarantees clearance from the retained northern and western banks.
        keep &= (points @ planes[:, :3].T + planes[:, 3]).max(axis=1) > clearance
    points, volume = points[keep], volume[keep]
    points += np.random.default_rng(42043).uniform(-jitter, jitter, points.shape)
    if not len(points):
        raise ValueError(f"voxel_size={voxel_size} leaves the shallow snow fringe empty; reduce voxel_size.")
    return points.astype(np.float32), volume


@cache
def _mountain_track_tree():
    """Sample the route at 1 cm intervals for conservative initial snow clearance."""
    from _christmas_railway import track_azimuth, track_distance, track_xy
    from scipy.spatial import cKDTree

    distances = np.arange(0.0, track_distance(math.tau, mountain_route=True), 0.01)
    return cKDTree(track_xy(track_azimuth(distances, mountain_route=True), mountain_route=True))


def _mountain_rail_snow_mask(points: np.ndarray, clearance: float | np.ndarray) -> np.ndarray:
    """Keep background snow off the rails, plank deck, and renderer's edge halo."""
    from _christmas_railway import level_crossing_mask

    x, y = points[:, :2].T
    distance, _ = _mountain_track_tree().query(points[:, :2])
    return (distance <= 0.15 + clearance) | level_crossing_mask(x, y, clearance=clearance)


def _clearing_samples(
    voxel_size: float,
    hill_samples: dict[str, tuple[np.ndarray, float | np.ndarray]],
    *,
    south_edge: float | None,
    mountain_railway: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a thin packed layer on the flat, open part of the exterior clearing."""
    from _christmas_decor import (
        SCENERY_SCALE,
        SNOW_BED_BOUNDS,
        SNOW_FRINGE_OBSTACLES,
        WOODLAND_FIR_SPECS,
    )
    from _christmas_hill import expanded_hill_roof
    from _christmas_railway import TRACK_CENTER, TRACK_RADIUS, railway_landscape_height
    from scipy.spatial import cKDTree

    # One wider cell across the shallow layer keeps its cost bounded as the
    # high-contact walking and hill regions refine with the solver grid.
    pitch = max(0.026, voxel_size / 2.0)
    axes = (np.arange(-4.55 + pitch / 2.0, -0.13, pitch), np.arange(-3.25 + pitch / 2.0, 1.37, pitch))
    xy = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    rng = np.random.default_rng(76402)
    xy += rng.uniform(-0.25 * pitch, 0.25 * pitch, xy.shape)
    x, y = xy.T
    depth = 0.010 + 0.003 * np.cos(3.1 * x + y) * np.cos(4.7 * y - 0.8 * x)
    volume = pitch**2 * depth
    radius = 0.5 * np.cbrt(volume)
    clearance = radius + 0.001

    # Reserve the complete trench, its irregular fringe and the rigid side
    # banks. The northern extent also stops before the timber toe at y=1.435 m.
    (x0, original_south), (x1, north) = SNOW_BED_BOUNDS
    south = original_south if south_edge is None else south_edge
    border = 0.08 + clearance
    outside_bed = (x < x0 - border) | (x > x1 + border) | (y < south - border) | (y > north + border)

    # Keep the terrain and the hill's normal-depth mantle continuous.
    hill_offset = 0.05 + radius
    keep = outside_bed & (expanded_hill_roof(xy, hill_offset) <= hill_offset + 1.0e-8)
    for ox, oy, obstacle_radius in SNOW_FRINGE_OBSTACLES:
        keep &= np.hypot(x - ox, y - oy) > obstacle_radius + clearance
    if south_edge is not None:
        for fx, fy, height in WOODLAND_FIR_SPECS:
            if x0 < fx < x1 and fy < original_south:
                keep &= np.hypot(x - (x1 + 0.23), y - (south_edge + 0.43)) > 0.045 * height + clearance

    # The pre-existing snow drift under the large west fir and the railway
    # embankment rise above the flat backing and retain their own snow cover.
    drift_x = (x / SCENERY_SCALE + 5.4) / (2.7 * 0.32 + clearance / SCENERY_SCALE)
    drift_y = (y / SCENERY_SCALE + 0.8) / (2.7 * 0.25 + clearance / SCENERY_SCALE)
    keep &= drift_x**2 + drift_y**2 > 1.0
    if mountain_railway:
        keep &= ~_mountain_rail_snow_mask(xy, clearance + 0.02)
    else:
        track_distance = np.hypot(x - TRACK_CENTER[0], y - TRACK_CENTER[1])
        keep &= track_distance > TRACK_RADIUS + 0.22 + clearance
    keep &= railway_landscape_height(x, y, mountain_route=mountain_railway) == 0.0

    # Leave the full representative particle sphere above the z=0 backing.
    z = clearance + rng.uniform(0.0, 0.002, len(xy))
    points = np.column_stack((xy, z))
    # Some stratified mantle parcels extend past the hull's snow skirt. Use
    # their actual positions and bound each group's largest particle radius.
    for hill_points, hill_volume in hill_samples.values():
        ids = np.flatnonzero(keep)
        hill_radius = 0.5 * np.cbrt(np.max(hill_volume))
        distances, _ = cKDTree(hill_points).query(points[ids])
        keep[ids] = distances > clearance[ids] + hill_radius
    return points[keep].astype(np.float32), volume[keep]


def _spawn_snow_ground(
    prim_path, cfg, translation=None, orientation=None, *, physics_material, south_edge=None, rigid_snow=False, **kwargs
):
    """Author one fixed backing body whose colliders leave the walking pack open."""
    from _christmas_decor import snow_ground_boxes, snow_ground_transition_points

    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim_utils

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    quat = orientation or (0.0, 0.0, 0.0, 1.0)
    root.AddOrientOp().Set(Gf.Quatf(quat[3], Gf.Vec3f(*quat[:3])))
    if not rigid_snow:
        # The MPM backing owns a proxy body. The continuous rigid floor can
        # weld straight to the world with the stationary railway and terrain.
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
        mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))
    material = UsdShade.Material.Define(stage, f"{prim_path}/Material")
    properties = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    properties.CreateStaticFrictionAttr(physics_material.static_friction)
    properties.CreateDynamicFrictionAttr(physics_material.dynamic_friction)
    properties.CreateRestitutionAttr(physics_material.restitution)
    visual_material = create_snow_material(stage, f"{prim_path}/SnowVisualMaterial")

    shapes = []
    for name, center, size in snow_ground_boxes(south_edge=south_edge, rigid_snow=rigid_snow):
        box = UsdGeom.Cube.Define(stage, f"{prim_path}/{name}")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*center))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        shapes.append(box.GetPrim())
    if not rigid_snow:
        ramp = UsdGeom.Mesh.Define(stage, f"{prim_path}/BackingTransition")
        ramp.CreatePointsAttr(snow_ground_transition_points())
        ramp.CreateFaceVertexCountsAttr([4] * 6)
        ramp.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        ramp.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.MeshCollisionAPI.Apply(ramp.GetPrim()).CreateApproximationAttr("convexHull")
        shapes.append(ramp.GetPrim())
    for shape in shapes:
        UsdPhysics.CollisionAPI.Apply(shape)
        UsdShade.MaterialBindingAPI.Apply(shape).Bind(material, materialPurpose="physics")
        UsdShade.MaterialBindingAPI(shape).Bind(visual_material)
        # Scenery owns the visible snowfield; no duplicate plane may occlude prints.
        UsdGeom.Imageable(shape).CreateVisibilityAttr("invisible")
    return root.GetPrim()


def create_snow_ground_cfg(physics_material, *, south_edge=None, rigid_snow: bool = False):
    """Create the recessed backing or a continuous rigid snow floor."""
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    ground_cfg = AssetBaseCfg if rigid_snow else RigidObjectCfg
    return ground_cfg(
        prim_path="{ENV_REGEX_NS}/SnowGround",
        spawn=SpawnerCfg(
            func=partial(
                _spawn_snow_ground, physics_material=physics_material, south_edge=south_edge, rigid_snow=rigid_snow
            )
        ),
    )


def configure_hill_adhesion(solver) -> dict:
    """Apply finite native contact adhesion only to the four fixed hill hulls.

    Configure before graph capture or reservoir freezing. The three-centimetre
    mantle's nominal weight is about 108 N/m², but PIC27 applies adhesion only
    at active contact samples. Its force budget scales with contacting material
    volume divided by grid spacing. The 3 kPa setting models a finite substrate
    bond validated for this discretization; it is not calibrated snow sintering.
    Particles retain their native dynamics, geometry, and mass.
    """
    from _christmas_snowball import set_collider_adhesion

    expected = {"WoodlandHill", *(f"WoodlandMound_{index:02d}" for index in range(3))}
    indices = [index for index, label in enumerate(solver.model.body_label) if label.rsplit("/", 1)[-1] in expected]
    labels = [solver.model.body_label[index] for index in indices]
    if len(indices) != 4 or {label.rsplit("/", 1)[-1] for label in labels} != expected:
        raise ValueError(f"Expected four separate fixed hill bodies for substrate adhesion; found {labels}.")
    result = set_collider_adhesion(solver, indices, HILL_SUBSTRATE_ADHESION_PA)
    if result.get("geometry_and_proxy_inertia_preserved") is not True:
        raise RuntimeError("Native hill adhesion did not confirm preservation of geometry and proxy inertia.")
    result["terrain_body_labels"] = labels
    return result


def initialize_snow_history(sim, *, local_snow: bool = False) -> None:
    """Initialize compaction in every coupled state before capturing any steps."""
    import warp as wp

    backend = sim.backend_manager.backend
    states = [backend.state_0, backend.state_1]
    states += [backend.solver.entry_state("snow", phase=phase) for phase in ("input", "output")]
    histories = {
        "SnowBase": SNOW_BASE_INITIAL_JP,
        "SnowCarpet": SNOW_SURFACE_INITIAL_JP,
        "SnowCarpetRollout": SNOW_SURFACE_INITIAL_JP,
        "SnowCarpetEntry": SNOW_SURFACE_INITIAL_JP,
        "SnowCarpetFringe": SNOW_SURFACE_INITIAL_JP,
        "SnowHillBase": SNOW_BASE_INITIAL_JP,
        "SnowHillPowder": SNOW_HILL_INITIAL_JP,
        "SnowHillBaseOuter": SNOW_BASE_INITIAL_JP,
        "SnowHillOuter": SNOW_HILL_INITIAL_JP,
        "SnowCarpetBermBase": SNOW_BASE_INITIAL_JP,
        "SnowCarpetBermPowder": SNOW_SURFACE_INITIAL_JP,
        "SnowCarpetAlpineFinish": SNOW_SURFACE_INITIAL_JP,
        _CLEARING_PRIM: SNOW_BASE_INITIAL_JP,
    }
    if local_snow:
        for prim_name in ("SnowCarpetFringe", "SnowHillBase", "SnowHillPowder", "SnowHillBaseOuter", "SnowHillOuter"):
            del histories[prim_name]
    for prim_name, history in histories.items():
        matches = [value for path, value in backend.particle_ranges.items() if f"/{prim_name}/" in path]
        if (
            prim_name in (_CLEARING_PRIM, "SnowCarpetBermBase", "SnowCarpetBermPowder", "SnowCarpetAlpineFinish")
            and not matches
        ):
            continue
        if len(matches) != 1:
            raise ValueError(f"Expected one particle range for {prim_name}; found {matches}.")
        start, count = matches[0]
        for state in states:
            wp.to_torch(state.mpm.particle_Jp)[start : start + count] = history


def configure_walking_snow_compaction(
    sim, *, include_runout: bool = False, surface_hardening: float | None = None, surface_dilatancy: float = 0.25
) -> dict:
    """Configure the compacting support row and walking surface before graph capture.

    Update the native snow ModelView directly because its material arrays may be
    copies. Preserve particle identities, geometry, mass, and initial history.
    Include the old snowball runout in walking snow when no ball is present;
    the entry retains its original support. Optional surface hardening matches
    the reference skin's initial yield limits while changing its compaction curve.
    """
    import newton
    import torch
    import warp as wp

    if surface_hardening is not None and (not math.isfinite(surface_hardening) or not 1.0 < surface_hardening <= 14.0):
        raise ValueError("Surface hardening must be finite and in (1, 14].")
    if not math.isfinite(surface_dilatancy) or surface_dilatancy < 0.0:
        raise ValueError("Surface dilatancy must be finite and nonnegative.")
    backend = sim.backend_manager.backend
    solver = backend.solver.solver("snow")
    model = solver.model
    if backend.graph is not None or wp.get_device(model.device).is_capturing:
        raise RuntimeError("Configure walking snow compaction before graph capture.")
    indices = backend.solver._entries["snow"].particle_local_to_global.numpy()
    if not np.array_equal(indices, np.arange(len(indices), dtype=indices.dtype)):
        raise RuntimeError("Walking snow compaction requires original global particle ordering.")
    for field in ("particle_q", "particle_mass", "particle_radius", "particle_flags"):
        local = getattr(model, field).numpy()
        original = getattr(backend.model, field).numpy()
        if len(local) != len(indices) or not np.array_equal(local, original):
            raise RuntimeError(f"Snow ModelView particle layout differs from the original model: {field}.")
    current = backend.solver.entry_state("snow")
    positions = current.particle_q.numpy()
    if not np.array_equal(positions, model.particle_q.numpy()):
        raise RuntimeError("Configure walking snow compaction before advancing particles.")
    matches = [bounds for path, bounds in backend.particle_ranges.items() if "/SnowBase/" in path]
    if len(matches) != 1:
        raise ValueError(f"Expected one original SnowBase range; found {matches}.")
    start, count = matches[0]
    points = positions[start : start + count]
    # At coarser spacing the upper row may straddle the old fixed cutoff.
    # Use half a sample spacing below its highest jittered center in that case.
    packed_row_min_z = min(-0.006, float(points[:, 2].max()) - 0.25 * solver.voxel_size)
    selected = (points[:, 2] >= packed_row_min_z) & (points[:, 1] < SNOW_ENTRY_SURFACE_START_Y)
    if not include_runout:
        selected &= ~_rollout_surface_mask(points)
    if not selected.any() or selected.all():
        raise ValueError("Walking compaction must select a nonempty proper subset of the packed base.")
    particle_ids = start + np.flatnonzero(selected)
    surface_groups = ("SnowCarpet", "SnowCarpetRollout") if include_runout else ("SnowCarpet",)
    surface_ids = []
    for prim_name in surface_groups:
        matches = [bounds for path, bounds in backend.particle_ranges.items() if f"/{prim_name}/" in path]
        if len(matches) != 1:
            raise ValueError(f"Expected one original {prim_name} range; found {matches}.")
        surface_start, surface_count = matches[0]
        surface_ids.append(np.arange(surface_start, surface_start + surface_count, dtype=np.int64))
    surface_ids = np.sort(np.concatenate(surface_ids))
    histories = current.mpm.particle_Jp.numpy()
    history = histories[particle_ids]
    if not np.all(history == np.float32(SNOW_BASE_INITIAL_JP)) or not np.all(
        histories[surface_ids] == np.float32(SNOW_SURFACE_INITIAL_JP)
    ):
        raise RuntimeError("Initialize snow history before configuring walking compaction.")
    # Lower plastic volume/shear coupling in both walking layers. This combined
    # support-row shear strength and surface material retained walking in trials.
    parameters = {"yield_pressure": 8000.0, "hardening": 14.0, "dilatancy": 0.25, "yield_stress": 500.0}
    original_values = {"yield_pressure": 1.4e6, "hardening": 5.0, "dilatancy": 1.0, "yield_stress": 0.0}
    surface_parameters = {"dilatancy": surface_dilatancy}
    hardening_report = None
    if surface_hardening is not None:
        initial_jp = float(histories[surface_ids[0]])
        initial_cap = 10000.0 * math.sinh(-math.log(initial_jp))
        yield_pressure = initial_cap / math.sinh(-surface_hardening * math.log(initial_jp))
        surface_parameters.update(yield_pressure=yield_pressure, hardening=surface_hardening)
        hardening_report = {
            "selected_particles": int(len(surface_ids)),
            "hardening": surface_hardening,
            "yield_pressure_pa": float(np.float32(yield_pressure)),
            "initial_Jp": initial_jp,
            "matched_initial_compressive_cap_pa": initial_cap,
            "selection": f"All original {' and '.join(surface_groups)} particles; support and deeper base unchanged",
            "scope": (
                "Two material parameters; retain initial tensile/friction limits, elastic stiffness and all masses"
            ),
        }
    before = {name: getattr(model.mpm, name).numpy().copy() for name in parameters}
    for name, expected in original_values.items():
        if not np.all(before[name][particle_ids] == expected):
            raise RuntimeError(f"Selected native {name} differs from the original packed-base material.")
    for name, expected in {"yield_pressure": 1.0e4, "hardening": 1.0, "dilatancy": 1.0}.items():
        if not np.all(before[name][surface_ids] == expected):
            raise RuntimeError(f"Selected native {name} differs from the original walking-surface material.")
    aliases = {name: getattr(model.mpm, name).ptr == getattr(backend.model.mpm, name).ptr for name in parameters}
    pointers = {name: int(getattr(model.mpm, name).ptr) for name in parameters}
    device = wp.to_torch(model.particle_q).device
    target_ids = torch.as_tensor(particle_ids, dtype=torch.long, device=device)
    for name, value in parameters.items():
        wp.to_torch(getattr(model.mpm, name))[target_ids] = value
    surface_target_ids = torch.as_tensor(surface_ids, dtype=torch.long, device=device)
    for name, value in surface_parameters.items():
        wp.to_torch(getattr(model.mpm, name))[surface_target_ids] = value
    wp.synchronize_device(model.device)
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    actual = {}
    for name, value in parameters.items():
        values = getattr(model.mpm, name).numpy()
        expected = before[name]
        expected[particle_ids] = value
        if name in surface_parameters:
            expected[surface_ids] = surface_parameters[name]
        if not np.array_equal(values, expected):
            raise RuntimeError(f"Native walking compaction changed unexpected {name} entries.")
        if getattr(solver._mpm_model.material_parameters, name).ptr != pointers[name]:
            raise RuntimeError(f"Native material binding changed unexpectedly: {name}.")
        actual[name] = [float(values[particle_ids].min()), float(values[particle_ids].max())]
    maximum_hardening = float(solver._mpm_model.max_hardening)
    if maximum_hardening != parameters["hardening"]:
        raise RuntimeError(f"Native hardening cache was not refreshed: {maximum_hardening}.")
    report = {
        "selection": "Upper part of original SnowBase below the entry; runout selected when no ball is present",
        "include_runout": include_runout,
        "entry_threshold_y_m": SNOW_ENTRY_SURFACE_START_Y,
        "packed_row_min_z_m": packed_row_min_z,
        "selected_particles": int(len(particle_ids)),
        "selected_mass_kg": float(model.particle_mass.numpy()[particle_ids].sum(dtype=np.float64)),
        "position_min_m": points[selected].min(axis=0).tolist(),
        "position_max_m": points[selected].max(axis=0).tolist(),
        "surface_groups": list(surface_groups),
        "surface_selected_particles": int(len(surface_ids)),
        "surface_dilatancy": surface_dilatancy,
        "original_global_particle_order": True,
        "native_arrays_alias_global_model": aliases,
        "original_material_values": original_values,
        "actual_native_material_ranges": actual,
        "initial_Jp": float(history[0]),
        "native_max_hardening": maximum_hardening,
        "source_config_note": "Regional native overrides; scalar asset configs retain their original materials.",
    }
    if hardening_report is not None:
        report["surface_hardening_experiment"] = hardening_report
    return report


def snow_state_is_finite(sim) -> bool:
    """Check the current MPM state and material inputs with one scalar readback."""
    import torch
    import warp as wp

    coupled = sim.backend_manager.backend.solver
    state = coupled.entry_state("snow")
    material = coupled.solver("snow").model.mpm
    values = (state.particle_q, state.particle_qd, state.mpm.particle_Jp, material.yield_pressure, material.hardening)
    return bool(torch.stack([torch.isfinite(wp.to_torch(value)).all() for value in values]).all().item())


def snow_material_diagnostics(sim, scene) -> dict:
    """Measure physical particle state and compaction history at low cadence."""
    from isaaclab_newton.assets import MPMObject

    backend = sim.backend_manager.backend
    history = backend.solver.entry_state("snow").mpm.particle_Jp.numpy()
    masses = backend.model.particle_mass.numpy()
    native_material = backend.solver.solver("snow").model.mpm
    yield_pressure = native_material.yield_pressure.numpy()
    hardening = native_material.hardening.numpy()
    result = {"all_finite": True, "materials": {}}
    for name, asset in scene.deformable_objects.items():
        if not isinstance(asset, MPMObject):
            continue
        prim_name = asset.cfg.prim_path.rsplit("/", 1)[1]
        ((start, count),) = [value for path, value in backend.particle_ranges.items() if f"/{prim_name}/" in path]
        values = history[start : start + count]
        state = asset.data.particle_state_w.torch.cpu().numpy()
        finite_history = values[np.isfinite(values)]
        native_pressure = yield_pressure[start : start + count]
        native_hardening = hardening[start : start + count]
        material_finite = np.isfinite(native_pressure) & np.isfinite(native_hardening)
        finite = bool(np.isfinite(state).all() and len(finite_history) == count and material_finite.all())
        result["all_finite"] &= finite
        result["materials"][name] = {
            "count": count,
            "mass_kg": float(masses[start : start + count].sum()),
            "finite": finite,
            "nonfinite_history_count": int(count - len(finite_history)),
            "nonfinite_native_material_count": int(count - np.count_nonzero(material_finite)),
            "native_yield_pressure_range_pa": (
                [float(native_pressure[material_finite].min()), float(native_pressure[material_finite].max())]
                if material_finite.any()
                else []
            ),
            "native_hardening_range": (
                [float(native_hardening[material_finite].min()), float(native_hardening[material_finite].max())]
                if material_finite.any()
                else []
            ),
            "Jp_quantiles_min_p05_p50_p95_max": (
                np.quantile(finite_history, [0, 0.05, 0.5, 0.95, 1]).tolist() if len(finite_history) else []
            ),
            "history_above_1e6_count": int(np.count_nonzero(values > 1.0e6)),
        }
    return result


def _snowball_center():
    """Place the seed above the powder with clearance normal to the slope."""
    from _christmas_decor import HILL_BOUNDS, hill_support_height

    (x0, y0), (_, y1) = HILL_BOUNDS
    # Start on the descending shoulder, clear of the rounded crest.
    x = x0 + 0.60
    y = (y0 + y1) / 2.0
    delta = 0.001
    gradient = np.array(
        (
            (hill_support_height(x + delta, y) - hill_support_height(x - delta, y)) / (2.0 * delta),
            (hill_support_height(x, y + delta) - hill_support_height(x, y - delta)) / (2.0 * delta),
        )
    )
    normal = np.array((-gradient[0], -gradient[1], 1.0))
    normal /= np.linalg.norm(normal)
    # The curved support and sampled sphere envelopes need this offset. At the
    # default grid it leaves 1.63 mm clearance, rather than a staged air gap.
    return np.array((x, y, hill_support_height(x, y))) + normal * (SNOWBALL_RADII[0] + SNOW_HILL_DEPTH + 0.015)


def create_snow_assets(
    voxel_size: float,
    seed: int,
    *,
    grains_per_particle: int = 0,
    snowfall: bool = True,
    include_seed: bool = True,
    south_edge: float | None = None,
    clearing_snow: bool = False,
    mountain_railway: bool = False,
    toboggan_berm: bool = False,
    toboggan_course_finish: bool = False,
    local_snow: bool = False,
) -> dict:
    """Build a compacted base, imprint-holding surface, and a particle snowball.

    The seed starts at its visible hill position and releases from rest. Only
    the finite snowfall supply is parked offscreen. The hill has dynamic MPM
    cover: a compacted, zero-tension lower layer and a thin cohesive surface.
    The walking skin and runout use the firmer material of the completed V13
    route over its full packed base. Surface-role partitions retain the current
    particle samples, while the shallow exterior fringe remains unchanged.
    Enable ``clearing_snow`` to add a thin packed layer over the open exterior.
    Enable ``toboggan_berm`` to add a layered MPM bank at the sled's runout.
    Enable ``toboggan_course_finish`` for loose MPM snow at the alpine runout.
    ``local_snow`` keeps the walking bed and sled interaction patches, using
    the existing snow-covered terrain for the resting clearing and ball hill.
    """
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg, MPMPointsCfg

    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and positive.")
    if local_snow and include_seed:
        raise ValueError("The rolling snowball requires the full MPM hill cover.")
    spacing = voxel_size / 2.0
    rng = np.random.default_rng(seed)
    # Retain Newton's snow rheology, with pressure scales appropriate to a
    # Microduck foot. The softer top can compact and retain an impression;
    # the precompacted lower particles carry the load above the rigid backing.
    powder_material = MPMParticleMaterialCfg(
        density=300.0,
        young_modulus=1.4e5,
        poisson_ratio=0.3,
        friction=0.5,
        damping=0.01,
        yield_pressure=6.0e4,
        tensile_yield_ratio=0.1,
        yield_stress=0.0,
        viscosity=0.0,
        hardening=1.0,
        dilatancy=1.0,
        hardening_rate=1.0,
        # Preserve acquired packing rather than erasing it through plastic
        # dilation. Elastic rebound remains active; this is a chosen compaction
        # model, not a calibrated model of snow fracture or thermal sintering.
        softening_rate=0.0,
    )
    # Match Newton's maintained rolling-snow example for the packed seed only.
    # The earlier weak tensile ratio allowed it to flatten into a frictional pile.
    packed_material = powder_material.replace(
        density=400.0,
        young_modulus=1.4e6,
        yield_pressure=1.4e6,
        friction=0.5,
        tensile_yield_ratio=0.2,
        hardening=5.0,
    )
    # Preserve the exterior fringe; restore the completed V13 walking material
    # throughout ordinary snow, the runout role, and the entry role.
    surface_material = powder_material.replace(yield_pressure=6.0e3)
    walking_material = surface_material.replace(yield_pressure=1.0e4)
    materials = {"snow_base": packed_material, "snow_carpet": surface_material, "snow_hill": powder_material}

    def asset(
        name,
        points,
        *,
        origin=(0.0, 0.0, 0.0),
        material=powder_material,
        cell_volume=None,
        jitter=True,
        clear_railway=False,
    ):
        points = np.asarray(points, dtype=np.float32)
        if jitter:
            points += rng.uniform(-0.15 * spacing, 0.15 * spacing, points.shape).astype(np.float32)
        volume = np.asarray(spacing**3 if cell_volume is None else cell_volume)
        radius = 0.5 * np.cbrt(volume)
        if clear_railway and mountain_railway:
            # Carve after jitter so the remaining particles are unchanged.
            keep = ~_mountain_rail_snow_mask(points, radius + 0.02)
            points = points[keep]
            if volume.ndim:
                volume = volume[keep]
                radius = radius[keep]
        mass = volume * material.density
        return MPMObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=MPMPointsCfg(
                positions=points.tolist(),
                mass=float(mass) if mass.ndim == 0 else mass.tolist(),
                # Newton derives represented volume as (2 * radius)**3. Keep
                # density consistent when a shallow layer has shorter z cells.
                radius=float(radius) if radius.ndim == 0 else radius.tolist(),
                material=material,
                visual_color=SNOW_COLOR,
                visual_material=snow_visual_material_cfg(),
                visible=grains_per_particle == 0,
            ),
            init_state=MPMObjectCfg.InitialStateCfg(pos=origin),
        )

    prim_names = {"snow_base": "SnowBase", "snow_carpet": "SnowCarpet", "snow_hill": "SnowHillPowder"}
    initial_samples = _powder_samples(voxel_size, south_edge=south_edge, include_hill=not local_snow)
    for name in ("snow_base", "snow_carpet"):
        if not len(initial_samples[name][0]):
            raise ValueError(f"voxel_size={voxel_size} leaves required walking layer {name} empty; reduce voxel_size.")
    assets = {
        name: asset(
            prim_names[name],
            points,
            cell_volume=volume,
            material=materials[name],
            clear_railway=name in ("snow_base", "snow_carpet"),
        )
        for name, (points, volume) in initial_samples.items()
    }
    if not local_snow:
        # Consume the original fine hill's jitter before adding new layers, so
        # walking snow, the seed, and the snowfall retain their existing RNG draws.
        lower = np.asarray(assets.pop("snow_hill").spawn.positions, dtype=np.float32)
        template, volume = initial_samples["snow_hill"]
        hill_samples = sample_hill_cover(voxel_size, lower, template, volume)
        hill_names = {
            "snow_hill_base": "SnowHillBase",
            "snow_hill": "SnowHillPowder",
            "snow_hill_base_outer": "SnowHillBaseOuter",
            "snow_hill_outer": "SnowHillOuter",
        }
        hill_materials = {
            "snow_hill_base": packed_material.replace(tensile_yield_ratio=0.0),
            "snow_hill": powder_material,
            # Weak cohesion carries the steep side sections from the crest.
            "snow_hill_base_outer": packed_material.replace(tensile_yield_ratio=0.01),
            "snow_hill_outer": powder_material,
        }
        for name, (points, volume) in hill_samples.items():
            assets[name] = asset(
                hill_names[name], points, cell_volume=volume, material=hill_materials[name], jitter=False
            )
    for index, radius in enumerate(SNOWBALL_RADII):
        axis = np.arange(-radius + spacing / 2.0, radius, spacing)
        points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        points = points[np.linalg.norm(points, axis=1) <= radius]
        if not len(points):
            raise ValueError("Snowball sampling is empty; reduce voxel_size.")
        if include_seed:
            assets[f"snowball_{index}"] = asset(
                f"Snowball_{index}", points, origin=tuple(_snowball_center()), material=packed_material
            )
        else:
            # Keep the remaining scene's samples identical when the ball is
            # omitted. No seed asset, particles or reservoir are allocated.
            rng.uniform(-0.15 * spacing, 0.15 * spacing, points.shape)
    if snowfall:
        # Each parcel carries its represented snow mass; the emitter releases
        # it once and keeps any deposit. The reservoir is hidden below ground.
        points = rng.uniform(*SNOWFALL_BOUNDS, size=(SNOWFALL_COUNT, 3))
        assets["snowfall"] = asset(
            "Snowfall",
            points,
            origin=SNOWFALL_PARKING,
            material=powder_material.replace(density=SNOWFALL_DENSITY, tensile_yield_ratio=0.0),
            cell_volume=(2.0 * SNOWFALL_RADIUS) ** 3,
        )
    # Partition only after all original jitter draws have been consumed. The
    # hill, seed and snowfall retain their exact positions and RNG sequence.
    # Splitting by material changes carpet ordering, not its physical samples.
    surface = assets["snow_carpet"]
    points = np.asarray(surface.spawn.positions, dtype=np.float32)
    runout = _rollout_surface_mask(points)
    entry = (points[:, 1] >= SNOW_ENTRY_SURFACE_START_Y) & ~runout
    if not runout.any() or runout.all():
        raise ValueError("The walking skin and runout patch must both contain particles; reduce voxel_size.")

    def partition_materials(source, regions):
        """Split existing samples by material without resampling or changing mass."""
        positions = np.asarray(source.spawn.positions, dtype=np.float32)
        parts = {}
        for name, prim_name, keep, material in regions:
            if not keep.any():
                raise ValueError(f"The walking snow region {name} is empty; reduce voxel_size.")
            properties = {}
            for field in ("mass", "radius"):
                value = np.asarray(getattr(source.spawn, field))
                properties[field] = value[keep].tolist() if value.ndim else float(value)
            parts[name] = source.replace(
                prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
                spawn=source.spawn.replace(positions=positions[keep].tolist(), material=material, **properties),
            )
        return parts

    # Reuse the completed V13 route's full packed base and homogeneous walking
    # material. Keep the named surface roles for diagnostics and identity ranges.
    surface_parts = partition_materials(
        surface,
        (
            ("snow_carpet", "SnowCarpet", ~(runout | entry), walking_material),
            (
                "snow_carpet_rollout",
                "SnowCarpetRollout",
                runout,
                walking_material,
            ),
            (
                "snow_carpet_entry",
                "SnowCarpetEntry",
                entry,
                walking_material,
            ),
        ),
    )
    result = {}
    for name, config in assets.items():
        if name == "snow_carpet":
            result.update(surface_parts)
        else:
            result[name] = config
    # Append after the original assets: their particle ranges, random draws,
    # material assignments and reservoir identities remain unchanged.
    if not local_snow:
        fringe_points, fringe_volume = _fringe_samples(voxel_size, south_edge=south_edge)
        result["snow_carpet_fringe"] = asset(
            "SnowCarpetFringe",
            fringe_points,
            material=surface_material,
            cell_volume=fringe_volume,
            jitter=False,
            clear_railway=True,
        )
    if clearing_snow and not local_snow:
        clearing_points, clearing_volume = _clearing_samples(
            voxel_size, hill_samples, south_edge=south_edge, mountain_railway=mountain_railway
        )
        if not len(clearing_points):
            raise ValueError(f"voxel_size={voxel_size} leaves the clearing snow empty; reduce voxel_size.")
        result["snow_carpet_clearing"] = asset(
            _CLEARING_PRIM,
            clearing_points,
            material=packed_material.replace(tensile_yield_ratio=0.01, dilatancy=0.05),
            cell_volume=clearing_volume,
            jitter=False,
        )
    if toboggan_berm:
        from _christmas_hill import sample_toboggan_berm

        berm_materials = {
            "base": packed_material.replace(yield_pressure=3.2e4, hardening=5.0, dilatancy=0.12),
            "powder": walking_material.replace(yield_pressure=6.5e3, hardening=3.0, dilatancy=0.15),
        }
        for name, points in sample_toboggan_berm(voxel_size).items():
            if not len(points):
                raise ValueError(f"voxel_size={voxel_size} leaves the toboggan bank's {name} layer empty.")
            result[f"snow_berm_{name}"] = asset(
                f"SnowCarpetBerm{name.title()}", points, material=berm_materials[name], jitter=False
            )
    if toboggan_course_finish:
        from _christmas_toboggan_course import sample_course_finish

        points = sample_course_finish(voxel_size)
        if not len(points):
            raise ValueError(f"voxel_size={voxel_size} leaves the alpine finish snow empty; reduce voxel_size.")
        result["snow_course_finish"] = asset(
            "SnowCarpetAlpineFinish",
            points,
            material=walking_material.replace(yield_pressure=2200.0, hardening=2.0, dilatancy=0.12),
            jitter=False,
        )
    return result


def create_coupled_physics(
    voxel_size: float,
    disable_cuda_graph: bool = False,
    *,
    grains_per_particle: int = 0,
    grain_advection: str = "particle_affine",
    snowfall: bool = True,
    include_seed: bool = True,
    grid_cell_capacity: int = 0,
    grid_leaf_capacity: int = 0,
    stress_solver: str = "gauss-seidel",
    max_iterations: int = 150,
    south_edge: float | None = None,
    coupling_substeps: int = 4,
    rigid_substeps: int = 1,
    snow_enabled: bool = True,
    local_snow: bool = False,
):
    """Own every robot in MJWarp and return snow reaction forces through proxies.

    Use the native lagged coupling with unfiltered feedback. Filtering forces
    across substeps delays contact release and can keep lifting these light
    robots after their feet have separated from the stiff lower snow layer.
    Optional inner rigid substeps preserve MJWarp's smaller integration step
    while holding each harvested snow force over one coupled interval.
    """
    from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg

    from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

    if coupling_substeps < 1 or rigid_substeps < 1:
        raise ValueError("Coupled and rigid substep counts must be positive.")
    rigid_bodies = [ROBOT_PATTERN, HOUSE_PATTERN, WOODLAND_PATTERN]
    if snow_enabled:
        rigid_bodies.insert(1, GROUND_PATTERN)
    rigid = CouplerEntryCfg(
        name="robots",
        # Keep the rigid integration stable for stiff actuator dynamics.
        solver_cfg=MJWarpSolverCfg(
            use_mujoco_contacts=True,
            integrator="implicitfast",
            cone="elliptic",
            impratio=100.0,
            njmax=4096,
            nconmax=2048,
        ),
        bodies=rigid_bodies,
        include_static_shapes=True,
        substeps=rigid_substeps,
    )
    if not snow_enabled:
        return NewtonCfg(
            solver_cfg=CouplerProxyCfg(entries=[rigid]),
            num_substeps=coupling_substeps,
            use_cuda_graph=not disable_cuda_graph,
        )
    if stress_solver not in ("gauss-seidel", "gauss-seidel-soa") or max_iterations <= 0:
        raise ValueError("Use a supported Gauss-Seidel stress solver and a positive iteration ceiling.")
    mpm_type = MPMSolverCfg
    if grains_per_particle or snowfall:
        from _christmas_grains import SnowMPMSolverCfg

        mpm_type = SnowMPMSolverCfg
    # Use measured headroom for the default resolution. Other resolutions keep
    # the conservative count bound, including tiny, widely spread snowfall;
    # its small aggregate volume alone would underbudget cells.
    if grid_cell_capacity < 0 or grid_leaf_capacity < 0:
        raise ValueError("Sparse grid capacity overrides must be nonnegative.")
    measured_grid = (
        not local_snow and south_edge is None and math.isclose(voxel_size, 0.02, rel_tol=0.0, abs_tol=1.0e-9)
    )
    preview_grid = local_snow and math.isclose(voxel_size, 0.025, rel_tol=0.0, abs_tol=1.0e-9)
    capacity = grid_cell_capacity or (65536 if preview_grid else 131072 if measured_grid else 0)
    if not capacity:
        samples = _powder_samples(voxel_size, south_edge=south_edge, include_hill=not local_snow)
        if not local_snow:
            lower, volume = samples.pop("snow_hill")
            samples.update(sample_hill_cover(voxel_size, lower, lower, volume))
        count = sum(len(points) for points, _ in samples.values())
        if not local_snow:
            count += len(_fringe_samples(voxel_size, south_edge=south_edge)[0])
        if include_seed:
            count += sum(math.ceil(4.0 * radius / voxel_size) ** 3 for radius in SNOWBALL_RADII)
        count += SNOWFALL_COUNT if snowfall else 0
        capacity = max(8192, math.ceil(1.25 * count / 1024) * 1024)
    measured_capacity = (measured_grid and capacity == 131072) or (preview_grid and capacity == 65536)
    leaf_capacity = max(1024, math.ceil(capacity / (16 if measured_capacity else 8)))
    mpm = mpm_type(
        voxel_size=voxel_size,
        grid_type="sparse",
        grid_padding=0,
        max_active_cell_count=capacity,
        max_leaf_node_count=grid_leaf_capacity or leaf_capacity,
        max_lower_node_count=1024,
        max_upper_node_count=256,
        max_iterations=max_iterations,
        tolerance=1.0e-4,
        solver=("conjugate-gradient", stress_solver),
        warmstart_mode="auto",
        transfer_scheme="apic",
        strain_basis="P0",
        velocity_basis="Q1",
        collider_basis="pic27",
        collider_velocity_mode="forward",
        air_drag=1.0,
        separate_worlds=True,
    )
    if grains_per_particle or snowfall:
        mpm.grains_per_particle = grains_per_particle
        mpm.grain_advection = grain_advection
    return NewtonCfg(
        solver_cfg=CouplerProxyCfg(
            entries=[
                rigid,
                CouplerEntryCfg(
                    name="snow",
                    solver_cfg=mpm,
                    all_particles=True,
                    include_child_joints=False,
                    in_place=True,
                    substeps=1,
                ),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source="robots",
                    destination="snow",
                    bodies=[ROBOT_PATTERN, GROUND_PATTERN, HOUSE_PATTERN, WOODLAND_PATTERN],
                    mode="lagged",
                    proxy_relaxation=1.0,
                    mass_scale=1.0,
                    collision_pipeline=None,
                )
            ],
            iterations=1,
        ),
        # Harvest each MPM impulse over its own interval. The pinned native
        # solver exposes the most recent MPM step's impulse field, so hidden
        # MPM-only substeps would lose earlier impulses from proxy feedback.
        num_substeps=coupling_substeps,
        use_cuda_graph=not disable_cuda_graph,
    )


def configure_snow_patches(sim, launcher, snowfall, *, mode: str, particle_capacity: int = 0):
    """Configure native patches after parked supplies are excluded from eligibility."""
    from _christmas_mpm_patches import SnowPatchRuntime

    runtime = SnowPatchRuntime(sim, mode=mode, particle_capacity=particle_capacity)
    for source in (launcher, snowfall):
        reservoir = getattr(source, "_reservoir", None)
        if reservoir is not None:
            reservoir.bind_particle_activity()
    return runtime


class _ParticleReservoir:
    """Activate preallocated MPM particles without disturbing deposited material."""

    def __init__(self, sim, asset, prim_name):
        import warp as wp
        from isaaclab_newton.physics.mpm_solver import implicit_mpm_solvers
        from newton import ParticleFlags

        if asset.num_instances != 1:
            raise ValueError("The Christmas particle reservoirs require a single scene instance.")
        self._wp = wp
        self._asset = asset
        self._active = int(ParticleFlags.ACTIVE)
        backend = sim.backend_manager.backend
        self._solvers = list(implicit_mpm_solvers(backend.solver))
        self._flags = [wp.to_torch(backend.model.particle_flags)]
        self._material_volumes = []
        for solver in self._solvers:
            if solver.model.particle_count != backend.model.particle_count:
                raise ValueError("Particle reservoirs require the MPM entry to own all scene particles.")
            # These cached masks are separate allocations. Mutate their existing
            # buffers so captured physics graphs keep valid addresses.
            self._flags.extend(
                wp.to_torch(flags)
                for flags in (
                    solver.model.particle_flags,
                    solver._mpm_model.particle_flags,
                    solver._mpm_model.material_particle_flags,
                )
            )
            self._material_volumes.append(wp.to_torch(solver._mpm_model.material_particle_volume))
        matches = [value for path, value in backend.particle_ranges.items() if f"/{prim_name}/" in path]
        if len(matches) != 1:
            raise ValueError(f"Expected one particle range for {prim_name}; found {matches}.")
        self.start, self.count = matches[0]
        end = self.start + self.count
        self._parked_volumes = [volume[self.start : end].clone() for volume in self._material_volumes]
        for volume in self._material_volumes:
            volume[self.start : end] = 0.0
        for flags in self._flags:
            flags[self.start : end] &= ~self._active

    def bind_particle_activity(self) -> None:
        """Preserve releases in the activity controller's canonical eligibility masks.

        Bind after enabling sleeping, before capture. Mutating these existing
        arrays avoids refreshing the controller and invalidating captured pointers
        for each snowfall batch. Releases at tick boundaries align with the
        four-substep planning cadence; arbitrary off-phase releases may wait
        until the next ordinary planning pass.
        """
        for solver in self._solvers:
            activity = getattr(solver, "_particle_activity", None)
            if activity is not None:
                self._flags.extend(
                    self._wp.to_torch(flags)
                    for flags in (activity.base_flags, activity.base_material_flags, activity.advect_flags)
                )

    def release(self, first: int, last: int, positions, velocities) -> None:
        """Release one previously unused slice; keep every other particle's state."""
        from _christmas_grains import SnowSolver

        # Read current state, not defaults: earlier snowfall batches may already
        # be resting on a robot or the ground. This write does not reset strain.
        state = self._asset.data.particle_state_w.torch.clone()
        offsets = positions - state[0, first:last, :3]
        state[0, first:last, :3] = positions
        state[0, first:last, 3:] = velocities
        self._asset.write_particle_state_to_sim_index(state)
        start, end = self.start + first, self.start + last
        for solver in self._solvers:
            if isinstance(solver, SnowSolver) and solver.grains is not None:
                self._wp.to_torch(solver.grains)[start:end] += offsets[:, None, :]
        self.activate(first, last)

    def activate(self, first: int, last: int) -> None:
        """Restore participation and represented volume without writing motion."""
        start, end = self.start + first, self.start + last
        for flags in self._flags:
            flags[start:end] |= self._active
        for volume, parked in zip(self._material_volumes, self._parked_volumes, strict=True):
            volume[start:end] = parked[first:last]


class SnowballLauncher:
    """Release one visible packed seed from rest and measure its physical motion.

    Construct after ``sim.reset()`` and before the first simulation step. Call
    ``update(step, dt, decimation)`` each physics tick. Activation changes only
    participation flags and represented volume, never position, velocity, or
    mass. The prepacked seed starts with the maintained Newton snow example's
    plastic volume ratio; surface and base layers retain their own histories.
    """

    def __init__(self, sim, scene):
        import torch
        import warp as wp
        from _christmas_decor import hill_support_planes

        self._scene = scene
        self._ball = scene["snowball_0"]
        self._reservoir = _ParticleReservoir(sim, self._ball, "Snowball_0")
        self._released = False
        self._last_sample = None
        self._angular_travel = 0.0
        self._initialize_material_tracking(sim, scene)
        self._hill_planes = [
            (center, torch.tensor(planes, dtype=torch.float32, device=sim.device))
            for center, planes in hill_support_planes()
        ]
        backend = sim.backend_manager.backend
        states = [backend.state_0, backend.state_1]
        states += [backend.solver.entry_state("snow", phase=phase) for phase in ("input", "output")]
        start, end = self._reservoir.start, self._reservoir.start + self._reservoir.count
        for state in states:
            wp.to_torch(state.mpm.particle_Jp)[start:end] = SNOWBALL_INITIAL_JP

    def _initialize_material_tracking(self, sim, scene) -> None:
        """Track every walking-surface group and preserve original hill identities."""
        import torch

        hill_names = sorted(name for name in scene.deformable_objects if name.startswith("snow_hill"))
        surface_names = sorted(name for name in scene.deformable_objects if name.startswith("snow_carpet"))
        self._hill_origins = {
            name: scene[name].data.default_particle_state_w.torch[0, :, :3].clone() for name in hill_names
        }
        self._loose_residence = {
            name: torch.zeros(scene[name].particles_per_object, device=sim.device)
            for name in (*surface_names, *hill_names)
        }
        self._loose_masses = {
            name: torch.as_tensor(scene[name].cfg.spawn.mass, dtype=torch.float32, device=sim.device).expand(
                scene[name].particles_per_object
            )
            for name in self._loose_residence
        }

    def update(self, step: int, dt: float, decimation: int) -> dict | None:
        """Release on the scene timeline, without assigning any launch motion."""
        if self._released or step * dt < SNOWBALL_RELEASE_TIME:
            return None
        self._reservoir.activate(0, self._reservoir.count)
        self._released = True
        state = self._ball.data.particle_state_w.torch[0]
        return {
            "index": 0,
            "step": step,
            "target": "duck_0",
            "mode": "gravity_roll",
            "center": state[:, :3].mean(0).cpu().tolist(),
            "velocity": state[:, 3:].mean(0).cpu().tolist(),
            "seed_mass_kg": self._reservoir.count * self._ball.cfg.spawn.mass,
        }

    def diagnostics(self, time: float) -> dict:
        """Measure rotation and persistent loose-material transport, not adhesion.

        One criterion requires lifted, co-moving material for 0.3 seconds.
        A second tracks hill particle identities transported at least 0.25 m
        from upstream origins, including particles rotating through the bottom
        of a coat. Neither criterion alone proves a new cohesive bond.
        """
        import torch

        state = self._ball.data.particle_state_w.torch[0]
        center, velocity = state[:, :3].mean(0), state[:, 3:].mean(0)
        offsets, relative_velocity = state[:, :3] - center, state[:, 3:] - velocity
        identity = torch.eye(3, device=state.device)
        inertia = (offsets.square().sum() * identity - offsets.T @ offsets) + 1.0e-8 * identity
        omega = torch.linalg.solve(inertia, torch.linalg.cross(offsets, relative_velocity).sum(0))
        radius = torch.quantile(torch.linalg.vector_norm(offsets, dim=1), 0.95)
        residual = relative_velocity - torch.linalg.cross(omega.expand_as(offsets), offsets)
        elapsed = max(0.0, time - self._last_sample) if self._last_sample is not None else 0.0
        self._last_sample = time
        self._angular_travel += float(omega[1].item()) * elapsed

        def support_height(points):
            # Match the exact convex cap planes used for terrain and sampling.
            height = torch.zeros(len(points), dtype=points.dtype, device=points.device)
            for center, planes in self._hill_planes:
                xy = points[:, :2] - points.new_tensor(center[:2])
                roof = (planes[:, 2] - xy @ planes[:, :2].T).amin(dim=1).clamp_min(0.0)
                height = torch.maximum(height, roof)
            return height

        nearby_mass, carried_mass = 0.0, 0.0
        transported_mass, upper_coat_mass = 0.0, 0.0
        hill_materials = {}
        for name, residence in self._loose_residence.items():
            loose = self._scene[name]
            masses = self._loose_masses[name]
            points = loose.data.particle_state_w.torch[0]
            delta = points[:, :3] - center
            fitted_velocity = velocity + torch.linalg.cross(omega.expand_as(delta), delta)
            candidate = torch.linalg.vector_norm(delta, dim=1) < radius + 0.035
            candidate &= self._released & (torch.linalg.vector_norm(velocity) > 0.05)
            initial_depth = SNOW_HILL_DEPTH if name in self._hill_origins else 0.02
            nearby = torch.nonzero(candidate, as_tuple=True)[0]
            if len(nearby):
                candidate[nearby] &= points[nearby, 2] > support_height(points[nearby, :3]) + initial_depth + 0.02
            candidate &= torch.linalg.vector_norm(points[:, 3:] - fitted_velocity, dim=1) < 0.35
            residence.copy_(torch.where(candidate, residence + elapsed, 0.0))
            nearby_mass += masses[candidate].sum().item()
            carried_mass += masses[residence >= 0.3].sum().item()
            if name in self._hill_origins:
                origins = self._hill_origins[name]
                transported = origins[:, 0] < center[0] - 0.25
                transported &= torch.linalg.vector_norm(points[:, :2] - origins[:, :2], dim=1) >= 0.25
                transported &= torch.linalg.vector_norm(delta, dim=1) < radius + 0.035
                transported &= torch.linalg.vector_norm(points[:, 3:] - fitted_velocity, dim=1) < 0.35
                group_transported_mass = masses[transported].sum().item()
                # Material on the upper half cannot be a merely local snowbank
                # pushed ahead at ground level. Track original identities too.
                group_upper_mass = masses[transported & (delta[:, 2] > 0.015)].sum().item()
                transported_mass += group_transported_mass
                upper_coat_mass += group_upper_mass
                hill_materials[name] = {
                    "particle_count": len(points),
                    "particle_mass_range_kg": [masses.min().item(), masses.max().item()],
                    "total_mass_kg": masses.sum().item(),
                    "transported_hill_mass_near_seed_kg": group_transported_mass,
                    "transported_hill_mass_on_upper_seed_kg": group_upper_mass,
                }
        gap = state[:, 2] - support_height(state[:, :3]) - self._ball.cfg.spawn.radius
        return {
            "released": self._released,
            "seed_mass_kg": self._reservoir.count * self._ball.cfg.spawn.mass,
            "center": center.cpu().tolist(),
            "linear_velocity": velocity.cpu().tolist(),
            "angular_velocity": omega.cpu().tolist(),
            "angular_travel_y_rad": self._angular_travel,
            "radius_95_m": radius.item(),
            "rigid_velocity_fit_rms": residual.square().sum(1).mean().sqrt().item(),
            "minimum_surface_gap_m": gap.min().item(),
            "co_moving_lifted_powder_mass_kg": nearby_mass,
            "persistent_co_moving_powder_mass_kg": carried_mass,
            "transported_hill_mass_near_seed_kg": transported_mass,
            "transported_hill_mass_on_upper_seed_kg": upper_coat_mass,
            "hill_materials": hill_materials,
            "hill_particle_count": sum(group["particle_count"] for group in hill_materials.values()),
            "hill_total_mass_kg": sum(group["total_mass_kg"] for group in hill_materials.values()),
        }


class SnowfallEmitter:
    """Release a finite MPM snowfall supply and retain all deposited snow.

    The particles begin in an inactive reservoir. Emission transfers their
    existing mass into active simulation; it never recycles deposited snow or
    deletes particles. Actor contacts use the same full force-feedback proxies
    as the powder bed. Call ``update(time)`` before each physics step.
    """

    def __init__(self, sim, scene, *, enabled: bool = True, particles_per_second: float = 256.0):
        self._reservoir = None
        self._rate = particles_per_second if enabled else 0.0
        self._released = 0
        self._last_batch = -1
        if not enabled:
            return
        if not math.isfinite(particles_per_second) or particles_per_second <= 0.0:
            raise ValueError("particles_per_second must be finite and positive.")
        import torch
        from _christmas_grains import SnowSolver

        self._asset = scene["snowfall"]
        self._reservoir = _ParticleReservoir(sim, self._asset, "Snowfall")
        indices = np.arange(self._reservoir.start, self._reservoir.start + self._reservoir.count, dtype=np.int32)
        for solver in self._reservoir._solvers:
            if not isinstance(solver, SnowSolver):
                raise ValueError("Aerodynamic snowfall requires SnowMPMSolverCfg, including when grains are disabled.")
            solver.configure_snowfall_drag(indices, wind=(0.1, 0.0, 0.0), air_density=1.225, drag_coefficient=1.2)
        self._positions = self._asset.data.default_particle_state_w.torch[0, :, :3].clone()
        self._positions -= torch.tensor(SNOWFALL_PARKING, device=sim.device)
        self._velocity = torch.tensor((0.08, 0.0, -0.25), device=sim.device)

    def update(self, time: float) -> None:
        """Activate small batches at 10 Hz without changing physics allocations."""
        if self._reservoir is None or self._released == self._reservoir.count:
            return
        batch = math.floor((time + 1.0e-9) * 10.0)
        if batch <= self._last_batch:
            return
        self._last_batch = batch
        end = min(self._reservoir.count, math.floor((batch + 1) * 0.1 * self._rate))
        if end > self._released:
            self._reservoir.release(self._released, end, self._positions[self._released : end], self._velocity)
            self._released = end

    def diagnostics(self) -> dict:
        """Report reservoir accounting; released snow remains part of the world."""
        count = self._reservoir.count if self._reservoir is not None else 0
        mass = self._asset.cfg.spawn.mass if self._reservoir is not None else 0.0
        return {
            "enabled": self._reservoir is not None,
            "capacity": count,
            "released_particles": self._released,
            "remaining_particles": count - self._released,
            "particles_per_second": self._rate,
            "released_mass_kg": self._released * mass,
            "reservoir_mass_kg": (count - self._released) * mass,
        }
