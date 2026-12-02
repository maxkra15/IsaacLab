# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compliant guidance transverse to the rail, with free longitudinal travel."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import warp as wp

_GUIDE_SAMPLES = 4096
_GUIDE_SEARCH = 24
_GUIDE_FORCE_LIMIT = 18.0
_GUIDE_TORQUE_LIMIT = 2.2


def carriage_guide_names(carriage: str) -> tuple[str, str, str]:
    """Name the planar degrees of freedom on one winding-route carriage."""
    return tuple(f"{carriage}_track_{axis}" for axis in ("x", "y", "heading"))


@cache
def _rail_geometry(half_wheelbase: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample wheelbase chords against the actual rail offsets."""
    from _christmas_railway import TRACK_RADIUS, TRACK_RAIL_RADII, track_azimuth, track_distance, track_xy

    length = float(track_distance(math.tau, mountain_route=True))
    distances = np.linspace(0.0, length, _GUIDE_SAMPLES, endpoint=False)
    rail_bias = float(np.mean(TRACK_RAIL_RADII)) - TRACK_RADIUS
    front = track_xy(track_azimuth(distances + half_wheelbase, mountain_route=True), rail_bias, mountain_route=True)
    rear = track_xy(track_azimuth(distances - half_wheelbase, mountain_route=True), rail_bias, mountain_route=True)
    chord = front - rear
    chord /= np.linalg.norm(chord, axis=1, keepdims=True)
    return (0.5 * (front + rear)).astype(np.float32), chord.astype(np.float32), length


def _closest_progress(points: np.ndarray, position: np.ndarray) -> tuple[float, np.ndarray]:
    """Project a point onto a cyclic sequence of finite line segments."""
    segment = np.roll(points, -1, axis=0) - points
    offset = position - points
    blend = np.clip(np.einsum("ij,ij->i", offset, segment) / np.einsum("ij,ij->i", segment, segment), 0.0, 1.0)
    residual = offset - blend[:, None] * segment
    i = int(np.argmin(np.einsum("ij,ij->i", residual, residual)))
    return i + float(blend[i]), segment[i] / np.linalg.norm(segment[i])


def measured_rail_progress(position: np.ndarray, velocity: np.ndarray) -> tuple[float, float]:
    """Return a locomotive's unwrapped azimuth and forward speed at observation cadence."""
    from _christmas_historic_steam import DRIVING_AXLE_HALF_BASE
    from _christmas_railway import track_azimuth

    points, _, length = _rail_geometry(DRIVING_AXLE_HALF_BASE)
    parameter, direction = _closest_progress(points, position)
    distance = parameter * length / len(points)
    if distance > length - 0.65:
        distance -= length
    return float(track_azimuth(distance, mountain_route=True)), float(velocity @ direction)


@wp.kernel(enable_backward=False)
def _guide_force(
    q: wp.array2d[float],
    qd: wp.array2d[float],
    joint_ids: wp.array[int],
    origins: wp.array[wp.vec2],
    rest_heading: wp.array[float],
    points: wp.array2d[wp.vec2],
    tangents: wp.array2d[wp.vec2],
    progress: wp.array2d[float],
    effort: wp.array2d[float],
):
    env, carriage = wp.tid()
    x, y, yaw = joint_ids[3 * carriage], joint_ids[3 * carriage + 1], joint_ids[3 * carriage + 2]
    position = origins[carriage] + wp.vec2(q[env, x], q[env, y])
    velocity = wp.vec2(qd[env, x], qd[env, y])
    center = int(wp.floor(progress[env, carriage]))
    samples = points.shape[1]
    best = float(1.0e6)
    nearest = int(0)
    nearest_parameter = float(0.0)
    nearest_blend = float(0.0)
    nearest_point = wp.vec2(0.0)
    for offset in range(-wp.static(_GUIDE_SEARCH), wp.static(_GUIDE_SEARCH) + 1):
        candidate = center + offset
        sample = (candidate % samples + samples) % samples
        start = points[carriage, sample]
        segment = points[carriage, (sample + 1) % samples] - start
        blend = wp.clamp(wp.dot(position - start, segment) / wp.dot(segment, segment), 0.0, 1.0)
        target = start + blend * segment
        residual = position - target
        error = wp.dot(residual, residual)
        if error < best:
            best = error
            nearest = sample
            nearest_parameter = float(candidate) + blend
            nearest_blend = blend
            nearest_point = target
    progress[env, carriage] = nearest_parameter
    tangent = wp.normalize(
        wp.lerp(tangents[carriage, nearest], tangents[carriage, (nearest + 1) % samples], nearest_blend)
    )
    across = wp.vec2(tangent[1], -tangent[0])
    # The virtual axlebox only supplies lateral forces. Rail contacts and
    # physical couplers move the consist along the track.
    cross_error = wp.dot(nearest_point - position, across)
    cross_speed = wp.dot(velocity, across)
    force = wp.clamp(
        1100.0 * cross_error - 14.0 * cross_speed, -wp.static(_GUIDE_FORCE_LIMIT), wp.static(_GUIDE_FORCE_LIMIT)
    )
    heading = wp.atan2(-tangent[0], tangent[1]) - rest_heading[carriage] - q[env, yaw]
    heading = wp.atan2(wp.sin(heading), wp.cos(heading))
    torque = wp.clamp(
        7.0 * heading - 0.45 * qd[env, yaw], -wp.static(_GUIDE_TORQUE_LIMIT), wp.static(_GUIDE_TORQUE_LIMIT)
    )
    effort[env, 3 * carriage] = force * across[0]
    effort[env, 3 * carriage + 1] = force * across[1]
    effort[env, 3 * carriage + 2] = torque


def track_guide_actuators() -> dict:
    """Expose the measured planar guide forces to the rigid solver."""
    from isaaclab.actuators import ImplicitActuatorCfg

    return {
        "track_lateral": ImplicitActuatorCfg(
            joint_names_expr=[".*_track_[xy]"], stiffness=0.0, damping=0.0, joint_effort_limit=_GUIDE_FORCE_LIMIT
        ),
        "track_steering": ImplicitActuatorCfg(
            joint_names_expr=[".*_track_heading"], stiffness=0.0, damping=0.0, joint_effort_limit=_GUIDE_TORQUE_LIMIT
        ),
    }


class TrackGuide:
    """Guide the wheels across the rails while leaving the train free to roll."""

    def __init__(self, train):
        from _christmas_historic_steam import DRIVING_AXLE_HALF_BASE
        from _christmas_railway import TRACK_HALF_WHEELBASE, track_xy
        from _christmas_train import _DRAWBAR_PHASE, train_body_proxy_shapes

        self._train = train
        carriages = tuple(train_body_proxy_shapes(passenger_service=True))
        names = [name for carriage in carriages for name in carriage_guide_names(carriage)]
        joint_ids, resolved = train.find_joints(names, preserve_order=True)
        if resolved != names:
            raise ValueError(f"Winding railway guidance requires the planar carriage joints. Found {resolved}.")
        self._joint_ids = wp.array(joint_ids, dtype=wp.int32, device=train.device)
        phases = -_DRAWBAR_PHASE * np.arange(len(carriages))
        origins = track_xy(phases, mountain_route=True).astype(np.float32)
        samples = [
            _rail_geometry(base) for base in (DRIVING_AXLE_HALF_BASE, *((TRACK_HALF_WHEELBASE,) * (len(carriages) - 1)))
        ]
        points = np.stack([path for path, _, _ in samples])
        tangents = np.stack([direction for _, direction, _ in samples])
        positions = train.data.joint_pos.torch[:, joint_ids].cpu().numpy().reshape(-1, len(carriages), 3)
        start = np.asarray(
            [
                [
                    _closest_progress(path, origins[i] + body[:2])[0]
                    for i, (path, body) in enumerate(zip(points, world, strict=True))
                ]
                for world in positions
            ],
            dtype=np.float32,
        )
        self._origins = wp.array(origins, dtype=wp.vec2, device=train.device)
        self._headings = wp.array(phases.astype(np.float32), dtype=float, device=train.device)
        self._points = wp.array(points, dtype=wp.vec2, device=train.device)
        self._tangents = wp.array(tangents, dtype=wp.vec2, device=train.device)
        self._progress = wp.array(start, dtype=float, device=train.device)
        self._effort = wp.zeros((train.num_instances, len(names)), dtype=float, device=train.device)

    def update(self) -> None:
        """Sample each carriage's local rail segment and apply its reaction."""
        wp.launch(
            _guide_force,
            dim=self._progress.shape,
            inputs=[
                self._train.data.joint_pos.warp,
                self._train.data.joint_vel.warp,
                self._joint_ids,
                self._origins,
                self._headings,
                self._points,
                self._tangents,
                self._progress,
                self._effort,
            ],
            device=self._effort.device,
        )
        self._train.actuators.target_command.set_effort_index(value=self._effort, joint_ids=self._joint_ids)
