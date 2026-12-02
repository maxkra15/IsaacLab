# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""One continuous camera move through the parade and into its cabin finale."""

from __future__ import annotations

import bisect
import math

import numpy as np
from _christmas_camera import _smooth_vector
from _christmas_hill import TOBOGGAN_BERM_CENTER
from _christmas_parade import CABIN_START_SECONDS
from _christmas_railway import track_azimuth, track_distance
from scipy.interpolate import PchipInterpolator

PARADE_CAMERA_EYE = (1.4, -7.8, 3.0)
PARADE_CAMERA_TARGET = (-0.1, 0.3, 0.85)
PARADE_CAMERA_FOCAL_LENGTH = 22.0

# Each row gives the simulation time, eye, and point of interest. The final
# move follows the walkers through the open doorway and lowers onto the rug.
_VIEWS = (
    (0.0, PARADE_CAMERA_EYE, PARADE_CAMERA_TARGET),
    (1.9, (1.35, -7.45, 2.88), (-0.16, 0.20, 0.82)),
    (5.8, (0.52, -3.88, 1.56), (-1.33, -1.20, 0.42)),
    (7.7, (0.20, -2.70, 1.16), (-1.50, -1.31, 0.37)),
    (9.65, (-0.18, -1.95, 0.94), (-1.51, -1.34, 0.30)),
    (10.65, (-0.64, -1.21, 1.02), (-1.99, -0.22, 0.37)),
    (11.95, (-1.14, -0.69, 1.23), (-2.57, 0.68, 0.50)),
    (13.55, (-1.77, -0.62, 1.17), (-3.02, 0.88, 0.67)),
    (14.12, (-1.18, -0.20, 1.11), (-2.54, 0.88, 0.49)),
    (14.56, (-0.40, 0.14, 0.94), (-1.82, 0.89, 0.24)),
    (15.10, (-0.20, 0.39, 0.68), (-0.96, 0.93, 0.11)),
    (15.62, (-0.10, 0.34, 0.81), (-0.90, 0.93, 0.12)),
    (16.16, (0.28, 0.45, 0.99), (0.20, 1.30, 0.23)),
    (16.6, (0.74, 0.60, 1.12), (1.18, 1.36, 0.29)),
    (17.45, (0.71, 0.76, 0.94), (1.28, 1.76, 0.24)),
    (18.8, (0.71, 0.64, 0.94), (1.07, 1.72, 0.25)),
    (19.65, (0.81, 0.57, 0.93), (0.62, 1.58, 0.22)),
    # Follow the train into the north portal. Stay east of the ridge and
    # open the view down the outbound rails before the station approach.
    (20.7, (1.31, 0.55, 1.30), (0.63, 1.25, 0.31)),
    (21.55, (1.10, 1.36, 1.06), (0.15, 1.02, 0.37)),
    (22.3, (1.21, 0.96, 1.06), (0.19, 0.77, 0.34)),
    (23.35, (1.16, -0.27, 1.08), (0.24, 0.26, 0.33)),
    (24.05, (1.33, -0.45, 1.05), (0.37, 0.02, 0.27)),
    (25.0, (1.60, 0.40, 0.99), (0.54, -0.38, 0.17)),
    (27.65, (2.16, 0.25, 1.08), (1.20, -0.61, 0.16)),
    (29.9, (2.23, 0.08, 0.99), (1.20, -0.77, 0.17)),
    (33.5, (1.82, 0.12, 0.90), (1.12, -0.82, 0.17)),
    (35.1, (1.12, 0.28, 1.10), (0.31, 0.20, 0.37)),
    # Rise above the ridge before crossing west to the cabin.
    (36.15, (0.38, 0.52, 1.48), (-0.63, 1.02, 0.33)),
    (36.8, (-0.12, 0.70, 1.42), (-1.26, 1.43, 0.26)),
    (37.65, (-0.87, 1.09, 0.79), (-1.74, 1.80, 0.19)),
    (38.85, (-1.22, 1.29, 0.74), (-1.75, 2.05, 0.19)),
    (40.4, (-1.54, 1.37, 0.70), (-1.73, 2.28, 0.20)),
    (41.65, (-1.69, 1.57, 0.74), (-1.70, 2.40, 0.14)),
    (43.3, (-1.67, 2.01, 0.78), (-1.66, 2.69, 0.12)),
    (44.75, (-1.13, 2.23, 0.87), (-1.73, 3.10, 0.30)),
    (45.40, (-0.98, 2.40, 0.73), (-1.72, 3.23, 0.30)),
    (46.5, (-0.91, 2.53, 0.57), (-1.71, 3.30, 0.31)),
    (54.0, (-0.99, 2.62, 0.51), (-1.71, 3.30, 0.29)),
)
_MOUNTAIN_VILLAGE_OPENING = (
    (0.0, (0.82, -5.10, 7.46), (-0.25, 0.12, 0.54)),
    (1.9, (1.37, -4.47, 6.12), (-0.48, -0.10, 0.50)),
    (3.8, (1.57, -3.32, 2.65), (-0.91, -0.49, 0.48)),
    (5.8, (0.54, -2.92, 1.66), (-1.33, -1.20, 0.42)),
)
_CHAPTERS = (
    (0.0, "entrance"),
    (4.0, "sleigh"),
    (7.15, "sleigh feet"),
    (8.8, "sleigh"),
    (10.5, "downhill"),
    (16.4, "plough"),
    (21.0, "mountain railway"),
    (27.0, "station"),
    (34.3, "cabin"),
    (46.5, "hearth"),
)
# Reference positions approximate the release and arrival curves. Offsets to
# the measured positions keep the scene framed if contact changes their pace.
_HILL_REFERENCE = (
    (13.5, (-3.20, 0.86, 0.58)),
    (14.0, (-2.89, 0.86, 0.44)),
    (14.8, (-1.76, 0.88, 0.13)),
    (15.5, (-0.72, 0.91, 0.01)),
    (16.4, (-0.72, 0.91, 0.00)),
)
_ENGINE_REFERENCE = (
    (16.25, (1.40, 1.80, 0.19)),
    (17.45, (1.08, 1.81, 0.19)),
    (19.65, (0.42, 1.52, 0.16)),
    (22.5, (0.18, 0.54, 0.17)),
    (25.0, (0.51, -0.27, 0.15)),
    (27.65, (1.45, -0.46, 0.15)),
    (29.9, (1.67, -0.38, 0.15)),
)


def _spline(keys):
    """Fit a local monotone cubic without overshooting the authored coordinates."""
    times = [key[0] for key in keys]
    values = [key[1:] for key in keys]
    return PchipInterpolator(times, values, axis=0)


def _ease(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value**3 * (10.0 + value * (-15.0 + 6.0 * value))


def _follow_weight(time: float, start: float, enter: float, leave: float, end: float) -> float:
    return _ease((time - start) / (enter - start)) * _ease((end - time) / (end - leave))


def _actor_offset(position, reference, limits):
    """Bound tracking independently of the camera's authored clearances."""
    if position is None:
        return np.zeros(3)
    return np.clip(np.asarray(position) - reference, -np.asarray(limits), limits)


class ParadeCamera:
    """Dolly continuously between physical events on the village timeline."""

    def __init__(self, sim, *, tow_close_end: float = 9.8, mountain_toboggan: bool = False):
        self._sim = sim
        views = (*_MOUNTAIN_VILLAGE_OPENING, *_VIEWS[3:]) if mountain_toboggan else _VIEWS
        self._views = _spline(views)
        from _christmas_railway_camera import railway_shot_curve

        self._railway = railway_shot_curve()
        self._railway_distance = None
        self._tow_focus = None
        self._tow_close_end = tow_close_end
        self._tow_velocity = [0.0, 0.0, 0.0]
        self._hill = _spline(_HILL_REFERENCE)
        self._engine = _spline(_ENGINE_REFERENCE)
        self._chapter_times = [chapter[0] for chapter in _CHAPTERS]
        self._time = None
        self._eye_offset = [0.0, 0.0, 0.0]
        self._aim_offset = [0.0, 0.0, 0.0]
        self._eye_velocity = [0.0, 0.0, 0.0]
        self._aim_velocity = [0.0, 0.0, 0.0]

    def _tracking_offsets(self, time: float, roots: dict, parade_state: dict):
        """Keep measured actors in frame with bounded follow-through between cues."""
        sled_reference = (-1.48, -2.14 + 0.07 * max(0.0, time - 2.0), 0.03)
        tow = _follow_weight(time, 4.3, 6.1, 9.35, 11.4) * _actor_offset(
            parade_state.get("sleigh"), sled_reference, (0.32, 0.62, 0.12)
        )
        hill_reference = self._hill(np.clip(time, self._hill.x[0], self._hill.x[-1]))[0]
        downhill = _follow_weight(time, 11.4, 12.9, 15.65, 17.1) * _actor_offset(
            parade_state.get("toboggan"), hill_reference, (1.10, 0.42, 0.28)
        )
        engine_reference = self._engine(np.clip(time, self._engine.x[0], self._engine.x[-1]))[0]
        train = _follow_weight(time, 15.95, 17.1, 27.2, 29.35) * _actor_offset(
            parade_state.get("engine"), engine_reference, (0.56, 0.42, 0.12)
        )
        passengers = parade_state.get("station_passengers")
        platform_focus = np.mean(passengers, axis=0) if passengers is not None and len(passengers) else None
        station = _follow_weight(time, 28.9, 30.4, 33.6, 35.1) * _actor_offset(
            platform_focus, (1.15, -0.74, 0.22), (0.30, 0.24, 0.12)
        )
        walkers = [roots[name][0] for name in ("duck_8", "duck_9") if name in roots]
        cabin_focus = np.mean(walkers, axis=0) if walkers else None
        cabin = _follow_weight(time, 36.4, 37.5, 42.9, 44.65) * _actor_offset(
            cabin_focus, (-1.75, 1.87 + 0.12 * (time - 37.0), 0.14), (0.15, 0.35, 0.08)
        )
        # Eye corrections are smaller than aim corrections and taper out
        # before the station roof and the cabin's exterior corner.
        eye = 0.32 * tow + 0.34 * downhill + 0.18 * train
        aim = 0.90 * tow + downhill + 0.82 * train + 0.70 * station + 0.80 * cabin
        return eye, aim

    def update(self, time: float, root_positions: dict, *, parade_state: dict | None = None, **_unused) -> dict:
        """Publish one pose and record its continuous camera path in the rollout."""
        if self._time is not None and time < self._time:
            raise ValueError("Camera simulation time must be monotonic.")
        dt = 0.0 if self._time is None else time - self._time
        self._time = time

        state = parade_state or {}
        cabin_delay = CABIN_START_SECONDS - 32.0
        story_time = time if time < 19.65 else max(19.65, time - cabin_delay)
        eye, target = self._views(np.clip(story_time, self._views.x[0], self._views.x[-1]))
        eye_delta, aim_delta = self._tracking_offsets(story_time, root_positions, state)
        close = 0.0
        if "duck_3" in root_positions and time <= self._tow_close_end:
            # Stabilize aim on the footfall region across each stride.
            feet = state.get("tow_feet")
            foot_center = (
                np.mean(feet, axis=0) if feet is not None else np.asarray(root_positions["duck_3"][0]) - (0, 0, 0.096)
            )
            if self._tow_focus is None:
                self._tow_focus = foot_center.tolist()
            self._tow_focus, self._tow_velocity = _smooth_vector(
                self._tow_focus, self._tow_velocity, foot_center, dt, 0.18, 1.2
            )
            focus = np.asarray(self._tow_focus)
            close = _follow_weight(time, 5.30, 7.12, self._tow_close_end - 1.18, self._tow_close_end)
            # Keep the low camera behind the footfalls and clear of the infield fir.
            eye = (1.0 - close) * eye + close * (focus + (0.19, -0.43, 0.19))
            target = (1.0 - close) * target + close * (focus + (0.0, 0.02, 0.012))
            eye_delta *= 1.0 - close
            aim_delta *= 1.0 - close
        if 14.30 <= time <= 16.12 and (sled := state.get("toboggan")) is not None:
            # Keep both the moving runners and the deforming snow bank framed.
            runout = _follow_weight(time, 14.30, 14.94, 15.48, 16.12)
            center = 0.50 * (np.asarray(sled[:2]) + TOBOGGAN_BERM_CENTER)
            contact = np.array((*center, 0.11 + 0.30 * sled[2]))
            target = (1.0 - runout) * target + runout * contact
            aim_delta *= 1.0 - runout
        railway_weight = 0.0
        azimuth = state.get("train_azimuth")
        if azimuth is not None:
            distance = track_distance(azimuth, mountain_route=True)
            if self._railway_distance is None:
                self._railway_distance = distance
            else:
                self._railway_distance += -math.expm1(-dt / 0.10) * (distance - self._railway_distance)
            camera_azimuth = track_azimuth(self._railway_distance, mountain_route=True)
            # Join the measured railway glide after the toboggan shot. The
            # last railway key shares the position of the station handoff.
            railway_weight = _follow_weight(time, 15.58, 16.78, CABIN_START_SECONDS + 1.8, CABIN_START_SECONDS + 3.5)
            rail_eye, rail_target = self._railway(np.clip(camera_azimuth, self._railway.x[0], self._railway.x[-1]))
            eye = (1.0 - railway_weight) * eye + railway_weight * rail_eye
            target = (1.0 - railway_weight) * target + railway_weight * rail_target
        self._eye_offset, self._eye_velocity = _smooth_vector(
            self._eye_offset, self._eye_velocity, eye_delta, dt, 0.60, 0.65
        )
        self._aim_offset, self._aim_velocity = _smooth_vector(
            self._aim_offset, self._aim_velocity, aim_delta, dt, 0.42, 1.55
        )
        eye = (eye + (1.0 - railway_weight) * np.asarray(self._eye_offset)).tolist()
        target = (target + (1.0 - railway_weight) * np.asarray(self._aim_offset)).tolist()
        phase = _CHAPTERS[max(0, bisect.bisect_right(self._chapter_times, story_time) - 1)][1]
        if close >= 0.5:
            phase = "sleigh feet"
        if azimuth is not None and railway_weight > 0.5:
            if azimuth > 4.7:
                phase = "station"
            elif azimuth > 1.09:
                phase = "mountain railway"
            elif azimuth > 0.74:
                phase = "running gear"
            else:
                phase = "plough"
        self._sim.set_camera_view(eye=eye, target=target)
        return {
            "phase": phase,
            "eye": eye,
            "target": target,
            "hearth_dwell_seconds": max(0.0, story_time - _CHAPTERS[-1][0]),
        }
