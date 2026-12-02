# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Railway video poses as a pure function of physical railway guide progress."""

import math

import numpy as np
from _christmas_railway import TUNNEL_ANGLES, track_azimuth, track_centerline_height, track_distance, track_xy
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


def _tunnel_camera_keys():
    """Lead the engine through the bore and move aside beyond the exit portal."""
    portal_in, portal_out = track_distance(np.asarray(TUNNEL_ANGLES), mountain_route=True)
    distances = np.linspace(portal_in - 1.53, portal_out + 0.81, 61)
    angles = track_azimuth(distances, mountain_route=True)
    # Stay inside the usable bore until the camera itself is clear of the rock.
    # The side move then reveals the rods and the rest of the steam train.
    clearance = np.clip((distances - portal_out + 0.20) / 1.05, 0.0, 1.0)
    clearance = clearance**3 * (10.0 + clearance * (-15.0 + 6.0 * clearance))
    lead = 0.62 + 0.10 * clearance
    eye_angles = track_azimuth(distances + lead, mountain_route=True)
    target_angles = track_azimuth(distances + 0.03, mountain_route=True)
    eye = np.column_stack(
        (
            track_xy(eye_angles, -0.09 - 0.76 * clearance, mountain_route=True),
            track_centerline_height(eye_angles, mountain_route=True) + 0.42 + 0.53 * clearance,
        )
    )
    target = np.column_stack(
        (
            track_xy(target_angles, mountain_route=True),
            track_centerline_height(target_angles, mountain_route=True) + 0.32,
        )
    )
    return tuple(zip(angles, eye, target, strict=True))


def railway_shot_curve() -> PchipInterpolator:
    """World-space eye and aim splines, sampled by actual leading engine progress.

    Lead the blade into both drifts, move down to the exposed rods, then crane
    through the forest and tunnel before stopping at the station.
    """
    # Progress, camera eye, world look target. The final four rows ride with the station approach.
    keys = (
        (0.00, (1.04, -0.39, 1.05), (2.23, 0.91, 0.34)),
        (0.10, (1.35, 0.60, 0.92), (2.30, 1.08, 0.25)),
        (0.17, (1.49, 0.94, 0.68), (2.28, 1.16, 0.19)),
        (0.25, (1.58, 1.34, 0.46), (2.30, 1.22, 0.126)),
        (0.34, (1.57, 1.61, 0.47), (2.30, 1.37, 0.125)),
        (0.44, (1.59, 1.77, 0.44), (2.29, 1.48, 0.12)),
        (0.55, (1.60, 1.94, 0.44), (2.32, 1.60, 0.125)),
        (0.62, (1.65, 2.03, 0.42), (2.36, 1.71, 0.14)),
        (0.69, (1.66, 2.00, 0.34), (2.35, 1.72, 0.151)),
        # Below the boiler and on the near side of the train, the coupled
        # cranks, main rod and pistons all sit in the same unobstructed view.
        (0.78, (1.73, 2.01, 0.24), (2.31, 1.96, 0.15)),
        (0.86, (1.85, 2.24, 0.36), (2.37, 2.21, 0.155)),
        (0.91, (2.02, 2.42, 0.57), (2.39, 2.39, 0.20)),
        (0.97, (2.09, 2.71, 0.91), (2.42, 2.58, 0.26)),
        (1.02, (2.08, 2.91, 1.19), (2.42, 2.83, 0.29)),
        (1.09, (1.99, 3.14, 1.54), (2.36, 3.15, 0.33)),
        (1.16, (1.80, 3.33, 1.86), (2.35, 3.25, 0.34)),
        (1.35, (2.49, 3.30, 2.61), (1.76, 4.11, 0.40)),
        (1.63, (1.10, 3.88, 3.14), (0.55, 4.72, 0.43)),
        (1.92, (-0.42, 4.70, 3.20), (-0.96, 5.48, 0.37)),
        (2.16, (-1.60, 4.91, 3.35), (-2.24, 5.31, 0.35)),
        (2.34, (-2.50, 4.85, 2.85), (-3.09, 4.85, 0.35)),
        (2.43, (-2.91, 4.80, 2.46), (-3.49, 4.53, 0.38)),
        (2.50, (-3.57, 4.65, 1.78), (-3.70, 4.30, 0.42)),
        (2.55, (-4.04, 4.02, 1.38), (-3.92, 4.05, 0.43)),
        (2.60, (-4.31, 3.47, 0.92), (-4.13, 3.86, 0.45)),
        (2.65, (-4.54, 3.05, 0.68), (-4.29, 3.61, 0.45)),
        *_tunnel_camera_keys(),
        (3.36, (-4.10, -1.67, 1.28), (-5.31, -0.77, 0.35)),
        # The distant exit view includes the full summit and the lit south portal.
        (3.50, (-2.20, -3.70, 1.30), (-5.60, -0.85, 1.20)),
        (3.73, (-2.10, -2.75, 2.45), (-4.36, -3.01, 0.42)),
        # Pass below the entrance arch and look back across the timber deck.
        (3.82, (-2.25, -2.05, 1.80), (-3.85, -3.17, 0.40)),
        (3.89, (-2.42, -1.22, 1.72), (-3.32, -3.29, 0.37)),
        (3.96, (-2.44, -0.70, 2.23), (-2.77, -3.27, 0.37)),
        (4.03, (-1.72, -0.36, 2.10), (-1.61, -2.67, 0.36)),
        (4.14, (-0.13, 0.06, 1.58), (-0.03, -1.36, 0.30)),
        (4.41, (0.87, 0.61, 0.94), (0.86, -0.51, 0.32)),
        (4.73, (1.28, 0.38, 0.81), (1.09, -0.58, 0.28)),
        (4.99, (1.72, 0.26, 0.76), (1.28, -0.73, 0.22)),
        (5.14, (1.82, 0.12, 0.90), (1.15, -0.82, 0.20)),
    )
    return PchipInterpolator([entry[0] for entry in keys], [entry[1:] for entry in keys], axis=0)


def complete_lap_shot_curve() -> PchipInterpolator:
    """Follow a departure from the platform, then the entire line back to it.

    Use arc length as the parameter so the tightly curved station approach and
    the long mountain traverse have comparable camera response to rail speed.
    """
    departure = (
        (5.04, (1.31, 0.13, 0.92), (1.42, -0.52, 0.27)),
        (5.23, (1.38, 0.16, 1.05), (1.44, -0.48, 0.27)),
        (5.45, (1.48, 0.24, 1.17), (1.67, -0.23, 0.29)),
        (5.71, (1.46, 0.35, 1.15), (1.92, -0.01, 0.29)),
        (5.96, (1.43, 0.48, 1.02), (2.08, 0.26, 0.31)),
        (6.15, (1.42, 0.61, 0.91), (2.17, 0.59, 0.33)),
    )
    route = railway_shot_curve()
    route_poses = route(route.x)
    route_poses[:8] = (
        ((1.44, 0.73, 0.84), (2.23, 0.77, 0.34)),
        ((1.46, 0.88, 0.77), (2.26, 0.96, 0.29)),
        ((1.49, 1.00, 0.70), (2.28, 1.08, 0.23)),
        ((1.53, 1.15, 0.58), (2.30, 1.22, 0.17)),
        ((1.56, 1.32, 0.49), (2.30, 1.37, 0.13)),
        ((1.59, 1.51, 0.45), (2.29, 1.48, 0.12)),
        ((1.62, 1.71, 0.43), (2.32, 1.60, 0.125)),
        ((1.65, 1.86, 0.39), (2.36, 1.71, 0.14)),
    )
    # Keep the stack and the plough together in the running-gear view.
    detail = (route.x >= 0.17) & (route.x <= 1.02)
    route_poses[detail, 1, 2] = np.maximum(route_poses[detail, 1, 2], 0.26)
    route_poses[-3:] = (
        ((1.35, 0.38, 0.99), (1.11, -0.57, 0.27)),
        ((1.32, 0.17, 0.94), (1.17, -0.60, 0.24)),
        ((1.26, 0.09, 0.91), (1.17, -0.67, 0.22)),
    )
    angles = np.concatenate(([key[0] for key in departure], math.tau + route.x))
    poses = np.concatenate(([key[1:] for key in departure], route_poses))
    distances = track_distance(angles, mountain_route=True)
    camera = PchipInterpolator(distances, poses, axis=0)

    # Arc around the engine's approach to the tunnel. Passing straight over
    # the aim point here would make the Z-up camera whip around near vertical.
    start, end = track_distance(math.tau + np.array((2.25, 2.72)), mountain_route=True)
    arc = np.unique(np.r_[np.linspace(start, end, 49), distances[(distances > start) & (distances < end)]])
    arc_poses = camera(arc)
    sight = arc_poses[:, 1, :2] - arc_poses[:, 0, :2]
    radius = np.linalg.norm(sight, axis=1)
    limits = sight[[0, -1]]
    velocities = camera.derivative()([start, end])
    rates = velocities[:, 1, :2] - velocities[:, 0, :2]
    yaw = np.arctan2(limits[:, 1], limits[:, 0])
    yaw[1] = yaw[0] + (yaw[1] - yaw[0]) % math.tau
    yaw_rates = (limits[:, 0] * rates[:, 1] - limits[:, 1] * rates[:, 0]) / radius[[0, -1]] ** 2
    yaw = CubicHermiteSpline((start, end), yaw, yaw_rates)(arc)
    progress = (arc - start) / (end - start)
    offset = 0.55 * 16.0 * progress**2 * (1.0 - progress) ** 2
    direction = np.column_stack((np.cos(yaw), np.sin(yaw)))
    arc_poses[:, 0, :2] = arc_poses[:, 1, :2] - np.hypot(radius, offset)[:, None] * direction

    before, after = distances < start, distances > end
    distances = np.concatenate((distances[before], arc, distances[after]))
    poses = np.concatenate((poses[before], arc_poses, poses[after]))
    return PchipInterpolator(distances, poses, axis=0)
