# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Banked railway, graded ballast bed, and surrounding winter terrain."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy.interpolate import make_interp_spline

TRACK_CENTER = (1.18, 0.67, 0.0)
TRACK_RADIUS = 1.16
TRACK_HALF_GAUGE = 0.083
TRACK_HALF_WHEELBASE = 0.115
TRACK_BANK_RAD = math.radians(2.0)
TRACK_TOP_Z = 0.046
TRACK_RAIL_RADII = tuple(
    math.hypot(TRACK_RADIUS + side * TRACK_HALF_GAUGE * math.cos(TRACK_BANK_RAD), TRACK_HALF_WHEELBASE)
    for side in (-1, 1)
)

_SLEEPER_TOP_Z = 0.020
_SLEEPER_THICKNESS = 0.016
_RAIL_WIDTH = 0.026
_RAIL_HEIGHT = TRACK_TOP_Z - _SLEEPER_TOP_Z
RAIL_INCLINATION_RAD = math.atan(1.0 / 40.0)
RAIL_CROWN_RADIUS = 0.030
_RAIL_SEGMENT_COUNT = 112
_SLEEPER_COUNT = 80
_RAILBED_SECTORS = 12
_RAILBED_SHOULDER = 0.208
_HILL_RISE = 0.040
_HILL_START, _CREST_START, _CREST_END, _HILL_END = 0.14, 1.25, 1.38, 2.80
# The east cutting opens into a north ridge traverse and a long western
# descent before the return to the original station approach. End slopes and
# second derivatives match the original radius through dispatch and docking.
_EXTENDED_ANGLES = (
    0.18,
    0.40,
    0.61,
    0.84,
    1.13,
    1.43,
    1.75,
    2.13,
    2.45,
    2.72,
    2.95,
    3.22,
    3.48,
    3.72,
    3.89,
    4.01,
    4.11,
    4.24,
    4.36,
    4.50,
    4.67,
)
_EXTENDED_RADII = (
    TRACK_RADIUS,
    1.205141,
    1.376329,
    1.878080,
    2.996431,
    4.094634,
    4.987113,
    5.681441,
    6.049583,
    6.274184,
    6.451941,
    6.664203,
    6.813458,
    6.732651,
    6.060368,
    4.935383,
    2.892925,
    1.536115,
    1.292548,
    1.189273,
    TRACK_RADIUS,
)
_RADIUS_SPLINE = make_interp_spline(
    _EXTENDED_ANGLES,
    _EXTENDED_RADII,
    k=5,
    bc_type=([(1, 0.0), (2, 0.0)], [(1, 0.0), (2, 0.0)]),
)
# These long ramps change elevation gradually even at the narrow approach.
_MOUNTAIN_GRADES = ((0.80, 1.29, 1.51, 1.96, 0.105), (2.39, 2.96, 3.18, 3.63, 0.143))
TUNNEL_ANGLES = (2.93, 3.16)
TUNNEL_BORE_HALF_WIDTH = 0.285
TUNNEL_BORE_SPRING_HEIGHT = 0.48
TUNNEL_BORE_ARCH_HEIGHT = 0.18
_LEVEL_CROSSING_ANGLE = 4.0270683
_LEVEL_CROSSING_HALF_LENGTH = 0.50
_LEVEL_CROSSING_HALF_WIDTH = 0.34


def _extended_radius(angle: float | np.ndarray, derivative: int = 0) -> float | np.ndarray:
    """Evaluate the radius spline between its two original-circle joins."""
    angle = np.remainder(angle, math.tau)
    first, last = _EXTENDED_ANGLES[0], _EXTENDED_ANGLES[-1]
    value = _RADIUS_SPLINE(np.clip(angle, first, last), nu=derivative)
    return np.where((angle > first) & (angle < last), value, 0.0 if derivative else TRACK_RADIUS)


def track_radius(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Return the centreline radius about the passive guide's world pivot."""
    return _extended_radius(angle) if mountain_route else np.full_like(angle, TRACK_RADIUS, dtype=float)


def track_yaw_offset(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Rotate the radial frame so local +Y follows the noncircular track."""
    if not mountain_route:
        return np.zeros_like(angle, dtype=float)
    radius, radius_rate = _extended_radius(angle), _extended_radius(angle, 1)
    return -np.arctan2(radius_rate, radius)


def track_speed_per_radian(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Return horizontal metres travelled for a radian of guide rotation."""
    if not mountain_route:
        return np.full_like(angle, TRACK_RADIUS, dtype=float)
    radius, radius_rate = _extended_radius(angle), _extended_radius(angle, 1)
    return np.hypot(radius, radius_rate)


def track_curvature(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Return signed horizontal turning rate per metre of rail centreline."""
    if not mountain_route:
        return np.full_like(angle, 1.0 / TRACK_RADIUS, dtype=float)
    radius = _extended_radius(angle)
    first, second = _extended_radius(angle, 1), _extended_radius(angle, 2)
    return (radius**2 + 2.0 * first**2 - radius * second) / np.hypot(radius, first) ** 3


def track_bank(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Return the signed cross slope of the pair of rails about the running line."""
    if not mountain_route:
        return np.full_like(angle, TRACK_BANK_RAD, dtype=float)
    curvature = track_curvature(angle, mountain_route=True)
    # Preserve the existing station bank and blend through zero into reverse curves.
    return TRACK_BANK_RAD * np.tanh(TRACK_RADIUS * curvature) / math.tanh(1.0)


@cache
def _extended_arc_lengths() -> tuple[np.ndarray, np.ndarray]:
    """Build the common arc-length table for rolling stock and centred track sections."""
    angles = np.linspace(0.0, math.tau, 16_385)
    speeds = track_speed_per_radian(angles, mountain_route=True)
    spacing = angles[1] - angles[0]
    distances = np.r_[0.0, np.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * spacing)]
    return angles, distances


def track_distance(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Convert an unwrapped azimuth to signed horizontal distance from dispatch."""
    if not mountain_route:
        return TRACK_RADIUS * angle
    angles, distances = _extended_arc_lengths()
    laps = np.floor(angle / math.tau)
    return laps * distances[-1] + np.interp(np.remainder(angle, math.tau), angles, distances)


def track_azimuth(distance: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Map signed horizontal distance to an unwrapped route azimuth."""
    if not mountain_route:
        return distance / TRACK_RADIUS
    angles, distances = _extended_arc_lengths()
    length = distances[-1]
    laps = np.floor(distance / length)
    return laps * math.tau + np.interp(np.remainder(distance, length), distances, angles)


def track_xy(
    angle: float | np.ndarray, lateral_offset: float | np.ndarray = 0.0, *, mountain_route: bool = False
) -> np.ndarray:
    """Map route azimuth and an outward lateral offset to world XY."""
    radius = track_radius(angle, mountain_route=mountain_route)
    heading = angle + track_yaw_offset(angle, mountain_route=mountain_route)
    cx, cy, _ = TRACK_CENTER
    return np.stack(
        (
            cx + radius * np.cos(angle) + lateral_offset * np.cos(heading),
            cy + radius * np.sin(angle) + lateral_offset * np.sin(heading),
        ),
        axis=-1,
    )


def level_crossing_mask(
    x: float | np.ndarray, y: float | np.ndarray, *, clearance: float | np.ndarray = 0.0
) -> bool | np.ndarray:
    """Select the snow clearance footprint of the mountain route's timber crossing."""
    center_x, center_y = track_xy(_LEVEL_CROSSING_ANGLE, mountain_route=True)
    heading = _LEVEL_CROSSING_ANGLE + track_yaw_offset(_LEVEL_CROSSING_ANGLE, mountain_route=True)
    dx, dy = x - center_x, y - center_y
    across = dx * math.cos(heading) + dy * math.sin(heading)
    along = -dx * math.sin(heading) + dy * math.cos(heading)
    # Cover the swept deck as it bends with the rails through this straight approach.
    return (np.abs(along) <= _LEVEL_CROSSING_HALF_LENGTH + 0.027 + clearance) & (
        np.abs(across) <= _LEVEL_CROSSING_HALF_WIDTH + 0.018 + clearance
    )


def _incline_progress(angle: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    angle = np.remainder(angle, math.tau)
    climb = np.clip((angle - _HILL_START) / (_CREST_START - _HILL_START), 0.0, 1.0)
    descent = np.clip((angle - _CREST_END) / (_HILL_END - _CREST_END), 0.0, 1.0)
    return climb, descent


def _smooth_ramp(progress: float | np.ndarray) -> float | np.ndarray:
    return progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)


def track_centerline_height(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Return centreline rail elevation for a counterclockwise world azimuth in radians."""
    climb, descent = _incline_progress(angle)
    height = TRACK_TOP_Z + _HILL_RISE * (_smooth_ramp(climb) - _smooth_ramp(descent))
    if mountain_route:
        angle = np.remainder(angle, math.tau)
        for start, crest, descent_start, end, rise in _MOUNTAIN_GRADES:
            climb = np.clip((angle - start) / (crest - start), 0.0, 1.0)
            descent = np.clip((angle - descent_start) / (end - descent_start), 0.0, 1.0)
            height += rise * (_smooth_ramp(climb) - _smooth_ramp(descent))
    return height


def track_grade(angle: float | np.ndarray, *, mountain_route: bool = False) -> float | np.ndarray:
    """Return the rise per metre along the counterclockwise track centreline."""
    climb, descent = _incline_progress(angle)
    uphill = (climb * (1.0 - climb)) ** 2 / (_CREST_START - _HILL_START)
    downhill = (descent * (1.0 - descent)) ** 2 / (_HILL_END - _CREST_END)
    height_rate = 30.0 * _HILL_RISE * (uphill - downhill)
    if mountain_route:
        angle = np.remainder(angle, math.tau)
        for start, crest, descent_start, end, rise in _MOUNTAIN_GRADES:
            climb = np.clip((angle - start) / (crest - start), 0.0, 1.0)
            descent = np.clip((angle - descent_start) / (end - descent_start), 0.0, 1.0)
            uphill = (climb * (1.0 - climb)) ** 2 / (crest - start)
            downhill = (descent * (1.0 - descent)) ** 2 / (end - descent_start)
            height_rate += 30.0 * rise * (uphill - downhill)
    return height_rate / track_speed_per_radian(angle, mountain_route=mountain_route)


def rail_surface_height(
    radial_distance: float | np.ndarray, angle: float | np.ndarray = 0.0, *, mountain_route: bool = False
) -> float | np.ndarray:
    """Return banked tread height for an azimuth and a nominal radius before bending."""
    bank = track_bank(angle, mountain_route=mountain_route)
    crossfall = (radial_distance - TRACK_RADIUS) * np.tan(bank)
    return track_centerline_height(angle, mountain_route=mountain_route) + crossfall


def railway_landscape_height(
    x: float | np.ndarray, y: float | np.ndarray, *, mountain_route: bool = False
) -> float | np.ndarray:
    """Return the snow-covered ground around the railway, below its exposed ballast."""
    cx, cy, _ = TRACK_CENTER
    radius = np.hypot(x - cx, y - cy)
    angle = np.arctan2(y - cy, x - cx)
    center_radius = track_radius(angle, mountain_route=mountain_route)
    # A radial cross section overestimates distance from the track where the
    # centreline is nearly straight. Project to its local lateral direction.
    offset = (
        np.abs(radius - center_radius) * center_radius / track_speed_per_radian(angle, mountain_route=mountain_route)
    )
    # The low snow shoulder feathers the raised ballast into the snowfield.
    shoulder = _smooth_ramp(np.clip((0.46 - offset) / (0.46 - _RAILBED_SHOULDER), 0.0, 1.0))
    height = 0.70 * (track_centerline_height(angle, mountain_route=mountain_route) - TRACK_TOP_Z) * shoulder
    # Compact, overlapping lobes form an irregular ridge and a small infield rise.
    # The near edge opens into a shallow cutting with clear railway shoulders.
    hills = np.zeros_like(height)
    lobes = (
        (1.49, 1.02, 0.54, 0.46, 0.075),
        (2.86, 0.64, 0.78, 0.78, 0.21),
        (2.49, 2.58, 0.94, 0.72, 0.34),
        (3.28, 2.30, 0.96, 0.95, 0.55),
        (3.60, 1.69, 0.93, 0.92, 0.39),
    )
    if mountain_route:
        lobes += (
            (3.13, 4.45, 1.44, 1.75, 0.42),
            (0.22, 6.34, 2.27, 1.11, 0.55),
            (-2.47, 6.01, 1.89, 1.46, 0.72),
            (-4.40, 4.91, 1.45, 1.39, 0.60),
            (-6.11, 1.39, 1.39, 1.66, 0.82),
            (-6.14, -1.58, 1.32, 1.67, 0.68),
            (-4.47, -3.80, 1.68, 1.29, 0.56),
        )
    for px, py, width, length, rise in lobes:
        distance_squared = ((x - px) / width) ** 2 + ((y - py) / length) ** 2
        hills += rise * np.maximum(0.0, 1.0 - distance_squared) ** 3
    clearance = _smooth_ramp(np.clip((offset - 0.23) / 0.30, 0.0, 1.0))
    return np.maximum(0.0, height + clearance * hills - 0.002)


def _banked_box_pose(angle, radius, top_z, thickness, *, mountain_route=False, inclination=0.0):
    """Tangent-align a box top to the bank and longitudinal grade."""
    bank = float(track_bank(angle, mountain_route=mountain_route)) + inclination
    offset = radius - TRACK_RADIUS
    rail_stretch = 1.0 + offset * track_curvature(angle, mountain_route=mountain_route)
    pitch = math.atan(track_grade(angle, mountain_route=mountain_route) / rail_stretch * math.cos(bank))
    heading = angle + float(track_yaw_offset(angle, mountain_route=mountain_route))
    # Rz(azimuth) Ry(-bank) Rx(pitch). The top plane has the exact transverse
    # and longitudinal derivatives of rail_surface_height.
    sin_bank, cos_bank = math.sin(-0.5 * bank), math.cos(0.5 * bank)
    sin_pitch, cos_pitch = math.sin(0.5 * pitch), math.cos(0.5 * pitch)
    sin_yaw, cos_yaw = math.sin(0.5 * heading), math.cos(0.5 * heading)
    orientation = (
        cos_yaw * cos_bank * sin_pitch - sin_yaw * sin_bank * cos_pitch,
        cos_yaw * sin_bank * cos_pitch + sin_yaw * cos_bank * sin_pitch,
        sin_yaw * cos_bank * cos_pitch - cos_yaw * sin_bank * sin_pitch,
        cos_yaw * cos_bank * cos_pitch + sin_yaw * sin_bank * sin_pitch,
    )
    normal_radial = -math.sin(bank) * math.cos(pitch)
    normal_tangent = -math.sin(pitch)
    normal_vertical = math.cos(bank) * math.cos(pitch)
    cos_angle, sin_angle = math.cos(heading), math.sin(heading)
    half_height = 0.5 * thickness
    x, y = track_xy(angle, offset, mountain_route=mountain_route)
    position = (
        x - half_height * (normal_radial * cos_angle - normal_tangent * sin_angle),
        y - half_height * (normal_radial * sin_angle + normal_tangent * cos_angle),
        top_z - half_height * normal_vertical,
    )
    return position, orientation


def _detailed_track_region(distances: np.ndarray, lap_length: float) -> np.ndarray:
    """Select fine track geometry near the station, crossings, and snow drifts."""
    from _christmas_festival import PARADE_DRIFT_ANGLES
    from _christmas_village_boardwalk import CROSSING_ANGLE

    # Keep individual sleeper and rail contacts wherever a robot or the
    # plough shares the right of way. Distances are measured along the track.
    zones = (
        (0.0, 0.55),
        (1.5 * math.pi, 1.15),
        (_LEVEL_CROSSING_ANGLE, 0.70),
        (CROSSING_ANGLE, 0.55),
        *((angle, 0.55) for angle in PARADE_DRIFT_ANGLES),
    )
    centers = track_distance(np.array([angle for angle, _ in zones]), mountain_route=True)
    radii = np.array([radius for _, radius in zones])
    offset = np.abs((distances[..., None] - centers + 0.5 * lap_length) % lap_length - 0.5 * lap_length)
    return (offset <= radii).any(axis=-1)


def _simplified_rail_span_indices(edges: np.ndarray) -> list[int]:
    """Merge tangent boxes only where the swept rail head stays within tolerance."""
    lateral_offsets = np.array((-0.5 * _RAIL_WIDTH, 0.0, 0.5 * _RAIL_WIDTH))
    fractions = np.linspace(0.0, 1.0, 17)

    def fits(start: float, stop: float) -> bool:
        distances = start + fractions * (stop - start)
        if _detailed_track_region(distances, edges[-1]).any():
            return False
        angles = track_azimuth(distances, mountain_route=True)
        mid_index = len(angles) // 2
        mid_angle = angles[mid_index]
        heading = mid_angle + track_yaw_offset(mid_angle, mountain_route=True)
        radial = np.array((math.cos(heading), math.sin(heading)))
        tangent = np.array((-radial[1], radial[0]))
        bank = track_bank(angles, mountain_route=True)
        grade = track_grade(mid_angle, mountain_route=True)
        curvature = track_curvature(mid_angle, mountain_route=True)
        for side, radius in zip((-1, 1), TRACK_RAIL_RADII, strict=True):
            offset = radius - TRACK_RADIUS
            center = track_xy(mid_angle, offset, mountain_route=True)
            displacement = track_xy(angles[:, None], offset + lateral_offsets, mountain_route=True) - center
            across, along = displacement @ radial, displacement @ tangent
            rail_bank = np.tan(bank + side * RAIL_INCLINATION_RAD)
            height = rail_surface_height(radius, angles, mountain_route=True)[:, None]
            height = height + rail_bank[:, None] * lateral_offsets
            plane = height[mid_index, 1] + rail_bank[mid_index] * across + grade / (1.0 + offset * curvature) * along
            # The cap controls curve alignment and keeps the tread height error submillimetric.
            if np.max(np.abs(across - lateral_offsets)) > 0.00125 or np.max(np.abs(height - plane)) > 0.00035:
                return False
        return True

    # Keep the original segment boundaries where the route cannot be merged.
    # A bounded span also limits contact pairs and proxy extent along the rail.
    selected = [0]
    while selected[-1] < len(edges) - 1:
        start = selected[-1]
        stop = min(start + 5, len(edges) - 1)
        while stop > start + 1 and not fits(edges[start], edges[stop]):
            stop -= 1
        selected.append(stop)
    return selected


def _rail_sections(angles: np.ndarray, radius: float, side: int) -> np.ndarray:
    """Sweep a crowned rail profile with its head inclined into the gauge."""
    half_width = 0.5 * _RAIL_WIDTH
    crown_x = np.linspace(-0.010, 0.010, 7)
    crown_z = np.sqrt(RAIL_CROWN_RADIUS**2 - crown_x**2) - RAIL_CROWN_RADIUS
    profile = np.array(
        (
            (-half_width, -_RAIL_HEIGHT),
            (-half_width, -0.021),
            (-0.005, -0.019),
            (-0.005, -0.008),
            (-half_width, -0.005),
            *zip(crown_x, crown_z, strict=True),
            (half_width, -0.005),
            (0.005, -0.008),
            (0.005, -0.019),
            (half_width, -0.021),
            (half_width, -_RAIL_HEIGHT),
        )
    )
    # Cross-slope raises one rail relative to the other. Inclination rotates
    # each individual section inward relative to that already banked pair.
    tilt = track_bank(angles, mountain_route=True) + side * RAIL_INCLINATION_RAD
    transverse = profile[:, 0] * np.cos(tilt[:, None]) - profile[:, 1] * np.sin(tilt[:, None])
    vertical = profile[:, 0] * np.sin(tilt[:, None]) + profile[:, 1] * np.cos(tilt[:, None])
    xy = track_xy(angles[:, None], radius - TRACK_RADIUS + transverse, mountain_route=True)
    z = rail_surface_height(radius, angles, mountain_route=True)[:, None] + vertical
    return np.concatenate((xy, z[..., None]), axis=-1)


def _add_rail_segment(stage, path, rings, surface) -> None:
    """Author one visible crowned piece at the analytic running surface."""
    from pxr import Gf, UsdGeom, UsdShade

    count = rings.shape[1]
    sides = [(i, (i + 1) % count, (i + 1) % count + count, i + count) for i in range(count)]
    # Split each cap into the head, web and foot so its faces stay convex.
    cap = (tuple(range(3, count - 3)), (2, 3, count - 4, count - 3), (0, 1, 2, count - 3, count - 2, count - 1))
    faces = sides + [tuple(reversed(face)) for face in cap] + [tuple(i + count for i in face) for face in cap]
    mesh = UsdGeom.Mesh.Define(stage, path)
    origin = rings.mean(axis=(0, 1))
    mesh.AddTranslateOp().Set(Gf.Vec3d(*origin))
    mesh.CreatePointsAttr((rings - origin).reshape(-1, 3).tolist())
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*surface[1])])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface[0])


def _add_railbed(stage, path, *, fixed_body, mountain_route=False):
    """Author a continuous ballast surface and overlapped fixed snow supports."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    ballast = UsdShade.Material.Define(stage, f"{path}/BallastMaterial")
    shader = UsdShade.Shader.Define(stage, f"{ballast.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    color = Gf.Vec3f(0.24, 0.225, 0.21)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.94)
    ballast.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    half_crown = 0.145
    offsets = np.array((-_RAILBED_SHOULDER, -half_crown, half_crown, _RAILBED_SHOULDER))
    radii = TRACK_RADIUS + offsets
    segments_per_sector = 10
    lap_length = float(track_distance(math.tau, mountain_route=mountain_route))
    sector_count = math.ceil(lap_length / 0.72) if mountain_route else _RAILBED_SECTORS
    distances = np.linspace(0.0, lap_length, sector_count * segments_per_sector, endpoint=False)
    angles = track_azimuth(distances, mountain_route=mountain_route)
    x, y = np.moveaxis(track_xy(angles[:, None], offsets, mountain_route=mountain_route), -1, 0)
    z = rail_surface_height(radii, angles[:, None], mountain_route=mountain_route) - _RAIL_HEIGHT - _SLEEPER_THICKNESS
    shoulders = railway_landscape_height(x[:, [0, -1]], y[:, [0, -1]], mountain_route=mountain_route) + 0.002
    z[:, [0, -1]] = np.minimum(z[:, [0, -1]] - 0.002, shoulders)
    roof = np.stack((x, y, z), axis=-1)
    underside = roof[:, [-1, 0]].copy()
    underside[:, :, 2] = np.minimum(-0.025, underside[:, :, 2] - 0.025) if mountain_route else -0.025
    collision_sections = np.concatenate((roof, underside), axis=1)
    section_width = collision_sections.shape[1]

    # Draw the roof once. The overlapping closed collision sectors below
    # share its samples and have independent signed-distance queries in MPM.
    rows = np.arange(roof.shape[0])
    display_vertices = np.arange(roof.shape[0] * roof.shape[1]).reshape(x.shape)
    near = display_vertices[:, :-1]
    far = display_vertices[(rows + 1) % len(rows), :-1]
    roof_indices = np.stack((near, near + 1, far, near + 1, far + 1, far), axis=-1).reshape(-1)
    visible = UsdGeom.Mesh.Define(stage, f"{path}/Surface")
    visible.CreatePointsAttr(roof.reshape(-1, 3).tolist())
    visible.CreateFaceVertexCountsAttr([3] * (len(roof_indices) // 3))
    visible.CreateFaceVertexIndicesAttr(roof_indices.tolist())
    visible.CreateSubdivisionSchemeAttr("none")
    visible.CreateDisplayColorAttr([color])
    UsdShade.MaterialBindingAPI.Apply(visible.GetPrim()).Bind(ballast)

    # The extra section at each end keeps the closest internal end cap far
    # below the active snow surface when the solver unions neighbouring SDFs.
    sections = segments_per_sector + 3
    section_indices = np.arange(sections * section_width).reshape(sections, section_width)
    next_edge = np.roll(section_indices, -1, axis=1)
    indices = (
        np.stack(
            (
                section_indices[:-1],
                next_edge[:-1],
                section_indices[1:],
                next_edge[:-1],
                next_edge[1:],
                section_indices[1:],
            ),
            axis=-1,
        )
        .reshape(-1)
        .tolist()
    )
    last = (sections - 1) * section_width
    for index in range(1, section_width - 1):
        indices.extend((0, index + 1, index, last, last + index, last + index + 1))
    for sector in range(sector_count):
        body_path = f"{path}/Sector_{sector:02d}"
        fixed_body(stage, body_path)
        sample_ids = (sector * segments_per_sector + np.arange(sections) - 1) % len(angles)
        bed = UsdGeom.Mesh.Define(stage, f"{body_path}/Ballast")
        bed.CreatePointsAttr(collision_sections[sample_ids].reshape(-1, 3).tolist())
        bed.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
        bed.CreateFaceVertexIndicesAttr(indices)
        bed.CreateSubdivisionSchemeAttr("none")
        bed.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(bed.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(bed.GetPrim()).CreateApproximationAttr("none")


def _add_railway_landscape(stage, path, *, mountain_route=False):
    """Lay a smooth, material-matched snow blanket over the distant hills."""
    from _christmas_snow_visuals import SNOW_COLOR, create_resting_snow_material, set_resting_snow_uvs

    from pxr import Gf, UsdGeom, UsdShade

    x_axis = np.linspace(-7.31, 4.58, 265) if mountain_route else np.linspace(-0.50, 4.58, 138)
    y_axis = np.linspace(-5.0, 7.47, 275) if mountain_route else np.linspace(-0.91, 3.34, 116)
    x, y = np.meshgrid(x_axis, y_axis, indexing="xy")
    z = railway_landscape_height(x, y, mountain_route=mountain_route)
    # Pass below the existing snowfield where the new landscape blends out.
    z = np.where(z > 0.0, z, -0.001)
    dy, dx = np.gradient(z, y_axis, x_axis)
    normals = np.stack((-dx, -dy, np.ones_like(z)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    points = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    ids = np.arange(z.size).reshape(z.shape)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
    indices = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1)
    snow = UsdGeom.Mesh.Define(stage, f"{path}/Surface")
    snow.CreatePointsAttr(points.tolist())
    snow.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
    snow.CreateFaceVertexIndicesAttr(indices.tolist())
    snow.CreateSubdivisionSchemeAttr("none")
    snow.CreateNormalsAttr(normals.reshape(-1, 3).tolist())
    snow.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    snow.CreateDisplayColorAttr([Gf.Vec3f(*SNOW_COLOR)])
    set_resting_snow_uvs(snow, points)
    material = create_resting_snow_material(stage, f"{path}/SnowMaterial")
    UsdShade.MaterialBindingAPI.Apply(snow.GetPrim()).Bind(material)


def _add_level_crossing(
    stage,
    path,
    *,
    fixed_body,
    center_angle: float = _LEVEL_CROSSING_ANGLE,
    half_length: float = _LEVEL_CROSSING_HALF_LENGTH,
    half_width: float = _LEVEL_CROSSING_HALF_WIDTH,
    deck_clearance: float = 0.013,
) -> None:
    """Lay timber panels through the gauge with open, continuous flangeways."""
    from _christmas_decor import _material
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg

    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    from isaaclab.sim.schemas import apply_collision_properties

    def panel_mesh(panel_path, distances, offsets, *, material=None, color=None):
        """Build a closed deck panel along the curved and banked railway."""
        angles = track_azimuth(distances, mountain_route=True)
        lateral = np.asarray(offsets)
        xy = track_xy(angles[:, None], lateral, mountain_route=True)
        z = rail_surface_height(TRACK_RADIUS + lateral, angles[:, None], mountain_route=True) - deck_clearance
        # Ease down the leading and trailing board edges before the flanges can
        # meet an abrupt timber face as the train sweeps into the crossing.
        end_clearance = half_length - np.abs(distances - center)
        z -= (0.006 * np.maximum(1.0 - end_clearance / 0.080, 0.0))[:, None]
        ramp_tips = np.abs(lateral) == half_width
        if ramp_tips.any():
            x, y = np.moveaxis(xy[:, ramp_tips], -1, 0)
            z[:, ramp_tips] = railway_landscape_height(x, y, mountain_route=True) + 0.002
        roof = np.concatenate((xy, z[..., None]), axis=-1)
        # Keep the panel grounded through the skid entrance and below rail sleepers.
        bottom = roof[:, [-1, 0]].copy()
        bottom[..., 2] = -0.014
        rings = np.concatenate((roof, bottom), axis=1)
        ids = np.arange(rings.shape[0] * rings.shape[1]).reshape(rings.shape[:2])
        next_ids = np.roll(ids, -1, axis=1)
        sides = np.stack((ids[:-1], next_ids[:-1], next_ids[1:], ids[1:]), axis=-1).reshape(-1, 4)
        mesh = UsdGeom.Mesh.Define(stage, panel_path)
        mesh.CreatePointsAttr(rings.reshape(-1, 3).tolist())
        mesh.CreateFaceVertexCountsAttr([4] * len(sides) + [rings.shape[1]] * 2)
        mesh.CreateFaceVertexIndicesAttr(np.concatenate((sides.ravel(), ids[0, ::-1], ids[-1])).tolist())
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        if material is not None:
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return mesh

    fixed_body(stage, path)
    inboard, outboard = (radius - TRACK_RADIUS for radius in TRACK_RAIL_RADII)
    # Allow the 22.5 mm inboard flange envelope to travel across the complete
    # clearance joint with the approach yaw and lateral suspension travel.
    widths = (
        ("InnerApron", (-half_width, -0.146, inboard - 0.031)),
        ("Deck", (inboard + 0.042, outboard - 0.042)),
        ("OuterApron", (outboard + 0.031, 0.151, half_width)),
    )
    colors = ((0.241, 0.119, 0.056), (0.293, 0.158, 0.079), (0.267, 0.139, 0.064))
    materials = [_material(stage, f"CrossingTimber{i}", color, roughness=0.8) for i, color in enumerate(colors)]
    center = track_distance(center_angle, mountain_route=True)
    plank_count = max(3, math.ceil(half_length * 30.0))
    distances = center + np.linspace(-half_length, half_length, plank_count + 1)
    for section, (name, offsets) in enumerate(widths):
        collider = panel_mesh(f"{path}/{name}Collider", distances, offsets)
        collider.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr("none")
        for index, (start, end) in enumerate(zip(distances[:-1], distances[1:], strict=True)):
            finish = (index * 7 + index // 4 + section) % len(materials)
            panel_mesh(
                f"{path}/{name}Plank_{index:02d}",
                np.array((start + 0.0006, end - 0.0006)),
                offsets,
                material=materials[finish],
                color=colors[finish],
            )
    apply_collision_properties(
        f"{path}/.*Collider", [NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.0)], stage=stage
    )


def add_banked_track(
    stage, path, palette, *, fixed_body, shape, mountain_route: bool = False, simplify_colliders: bool = False
):
    """Author the railway, giving the rails and their bed matching visible contacts."""
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg
    from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

    from pxr import UsdShade

    from isaaclab.sim.schemas import apply_collision_properties
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg, spawn_physics_material

    steel = UsdShade.Material(
        spawn_physics_material(
            f"{path}/RailContactMaterial",
            [
                UsdPhysicsRigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.5, restitution=0.0),
                NewtonMaterialCfg(torsional_friction=0.001, rolling_friction=0.00035),
            ],
            stage=stage,
        )
    )
    _add_railway_landscape(stage, f"{path}/Landscape", mountain_route=mountain_route)
    _add_railbed(stage, f"{path}/Railbed", fixed_body=fixed_body, mountain_route=mountain_route)
    lap_length = float(track_distance(math.tau, mountain_route=mountain_route))
    sleepers = f"{path}/Sleepers"
    fixed_body(stage, sleepers)
    sleeper_count = math.ceil(lap_length / 0.095) if mountain_route else _SLEEPER_COUNT
    sleeper_distances = np.linspace(0.0, lap_length, sleeper_count, endpoint=False)
    simplified = mountain_route and simplify_colliders
    sleeper_contacts = (
        _detailed_track_region(sleeper_distances, lap_length) if simplified else np.ones(sleeper_count, dtype=bool)
    )
    for index, angle in enumerate(track_azimuth(sleeper_distances, mountain_route=mountain_route)):
        radius = TRACK_RADIUS
        top_z = track_centerline_height(angle, mountain_route=mountain_route) - _RAIL_HEIGHT
        position, orientation = _banked_box_pose(
            angle, radius, top_z, _SLEEPER_THICKNESS, mountain_route=mountain_route
        )
        shape(
            stage,
            f"{sleepers}/Sleeper_{index:02d}",
            "box",
            position,
            (0.260, 0.032, _SLEEPER_THICKNESS),
            palette["Timber"],
            orientation=orientation,
            collision=bool(sleeper_contacts[index]),
        )

    segment_count = math.ceil(lap_length / 0.082) if mountain_route else _RAIL_SEGMENT_COUNT
    profile_edges = np.linspace(0.0, lap_length, segment_count + 1)
    profile_angles = track_azimuth(profile_edges, mountain_route=mountain_route)
    span_indices = _simplified_rail_span_indices(profile_edges) if simplified else list(range(len(profile_edges)))
    edges = profile_edges[span_indices]
    middle_distances = 0.5 * (edges[:-1] + edges[1:])
    angles = track_azimuth(middle_distances, mountain_route=mountain_route)
    edge_angles = profile_angles[span_indices]
    for side, name, radius in zip((-1, 1), ("Inner", "Outer"), TRACK_RAIL_RADII, strict=True):
        rail = f"{path}/{name}Rail"
        fixed_body(stage, rail)
        if mountain_route:
            sections = _rail_sections(profile_angles, radius, side)
            for index, angle in enumerate(angles):
                for profile in range(span_indices[index], span_indices[index + 1]):
                    _add_rail_segment(
                        stage, f"{rail}/RailProfile_{profile:02d}", sections[profile : profile + 2], palette["Silver"]
                    )
                section_path = f"{rail}/Segment_{index:02d}"
                offset = radius - TRACK_RADIUS
                xy = track_xy(
                    np.array((edge_angles[index], angle, edge_angles[index + 1])), offset, mountain_route=True
                )
                half_length = float(np.linalg.norm(xy[[0, 2]] - xy[1], axis=-1).max()) + 0.0015
                top_z = rail_surface_height(radius, angle, mountain_route=True)
                position, orientation = _banked_box_pose(
                    angle, radius, top_z, _RAIL_HEIGHT, mountain_route=True, inclination=side * RAIL_INCLINATION_RAD
                )
                segment = shape(
                    stage,
                    section_path,
                    "box",
                    position,
                    (_RAIL_WIDTH, 2.0 * half_length, _RAIL_HEIGHT),
                    palette["Silver"],
                    orientation=orientation,
                    collision=True,
                )
                segment.MakeInvisible()
                UsdShade.MaterialBindingAPI.Apply(segment.GetPrim()).Bind(steel, materialPurpose="physics")
        else:
            # Legacy circular demos use overlapping tangent-aligned flat rail heads.
            half_length = (radius + 0.5 * _RAIL_WIDTH) * math.tan(math.pi / segment_count) + 0.0005
            for index, angle in enumerate(angles):
                top_z = rail_surface_height(radius, angle)
                position, orientation = _banked_box_pose(angle, radius, top_z, _RAIL_HEIGHT)
                segment = shape(
                    stage,
                    f"{rail}/Segment_{index:02d}",
                    "box",
                    position,
                    (_RAIL_WIDTH, 2.0 * half_length, _RAIL_HEIGHT),
                    palette["Silver"],
                    orientation=orientation,
                    collision=True,
                )
                UsdShade.MaterialBindingAPI.Apply(segment.GetPrim()).Bind(steel, materialPurpose="physics")
        # Use the tread material on wheel contacts even when a wheel carries a
        # generic rigid material. A six-dimensional cone includes rolling loss.
        apply_collision_properties(f"{rail}/Segment_.*", [MujocoCollisionCfg(condim=6, priority=1)], stage=stage)

    if mountain_route:
        from _christmas_railway_scenery import add_mountain_tunnel

        _add_level_crossing(stage, f"{path}/LevelCrossing", fixed_body=fixed_body)
        add_mountain_tunnel(stage, f"{path}/MountainTunnel", palette, fixed_body=fixed_body, shape=shape)
