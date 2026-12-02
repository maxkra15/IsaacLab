# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Continuous, measured-progress camera motion for the Microduck woodland demo.

The director consumes the rollout's existing CPU diagnostics. It changes only
the viewing camera: no robot state, simulation time, or recorded frame is altered.
"""

from __future__ import annotations

import math

from _christmas_decor import FIREPLACE_SEATS, HOUSE_CENTER, SCENERY_SCALE, scenery_point

WOODLAND_CAMERA_EYE = (-1.10, -1.50, 1.10)
WOODLAND_CAMERA_TARGET = (-2.10, 0.45, 0.25)
WOODLAND_CAMERA_FOCAL_LENGTH = 16.0
WALKING_CAMERA_EYE = (-1.10, -1.50, 0.80)
WALKING_CAMERA_TARGET = (-1.53, 0.425, 0.12)
_HILL_CAMERA_EYE = (-1.10, -1.50, 1.10)
_HILL_CAMERA_TARGET = (-2.10, 0.45, 0.25)
HEARTH_CAMERA_EYE = (HOUSE_CENTER[0] * SCENERY_SCALE, 2.40, 1.40)
HEARTH_CAMERA_TARGET = (HOUSE_CENTER[0] * SCENERY_SCALE, 3.55, 0.30)


class ChristmasShowcaseCameraDirector:
    """Establish the village, then continuously approach all outdoor ducks.

    This short exterior shot uses measured group bounds for framing. It changes
    only the camera and does not imply that the ducks have reached the cabin.
    """

    def __init__(self, sim):
        self._sim = sim
        self._eye = [1.6, -3.8, 3.6]
        self._target = [-2.0, 1.5, 0.75]
        self._eye_velocity = [0.0] * 3
        self._target_velocity = [0.0] * 3
        self._time = None

    def update(self, time: float, root_positions: dict, **_unused) -> dict:
        """Hold the opening for one second and approach the group over five."""
        if self._time is not None and time < self._time:
            raise ValueError("Camera simulation time must be monotonic.")
        dt = 0.0 if self._time is None else time - self._time
        self._time = time
        positions = WoodlandCameraDirector._positions(root_positions)
        group = [point for point in positions.values() if point[1] < 2.23] or list(positions.values())
        phase = min(max((time - 1.0) / 5.0, 0.0), 1.0)
        blend = phase * phase * (3.0 - 2.0 * phase)
        desired_eye, desired_target = [1.6, -3.8, 3.6], [-2.0, 1.5, 0.75]
        if group:
            x = sum(point[0] for point in group) / len(group)
            y = sum(point[1] for point in group) / len(group)
            span = max(max(point[i] for point in group) - min(point[i] for point in group) for i in (0, 1))
            distance = max(1.0, span / 1.1)
            close_eye = (x + 0.6 * distance, min(y - 1.7 * distance, 1.25), 1.05 * distance)
            close_target = (x, y, 0.15)
            desired_eye = [a + blend * (b - a) for a, b in zip(desired_eye, close_eye, strict=True)]
            desired_target = [a + blend * (b - a) for a, b in zip(desired_target, close_target, strict=True)]
        self._eye, self._eye_velocity = _smooth_vector(self._eye, self._eye_velocity, desired_eye, dt, 0.5, 2.0)
        self._target, self._target_velocity = _smooth_vector(
            self._target, self._target_velocity, desired_target, dt, 0.5, 2.0
        )
        self._sim.set_camera_view(eye=self._eye, target=self._target)
        return {
            "phase": "establishing" if time <= 1.0 else "approach" if phase < 1.0 else "snow_details",
            "focus": "all_ducks",
            "eye": self._eye.copy(),
            "target": self._target.copy(),
            "hearth_dwell_seconds": 0.0,
        }


def _smooth_vector(current, velocity, target, dt, smooth_time, max_speed):
    """Integrate a critically damped camera spring and bound translation speed."""
    omega = 2.0 / smooth_time
    decay = math.exp(-omega * dt)
    displacement = [current[i] - target[i] for i in range(3)]
    impulse = [(velocity[i] + omega * displacement[i]) * dt for i in range(3)]
    position = [target[i] + (displacement[i] + impulse[i]) * decay for i in range(3)]
    next_velocity = [(velocity[i] - omega * impulse[i]) * decay for i in range(3)]
    step = math.dist(position, current)
    if step > max_speed * dt:
        factor = max_speed * dt / step
        position = [current[i] + (position[i] - current[i]) * factor for i in range(3)]
        next_velocity = [component * factor for component in next_velocity]
    return position, next_velocity


class WoodlandCameraDirector:
    """Frame the hill or walking group, then the hearth without cutting time.

    Call :meth:`update` at every captured frame with the already-read robot root
    positions and policy/choreography diagnostics. Pass the actual door hinge
    angle in radians; without it the camera safely remains outside the chalet.
    Configure the viewer with the exported initial eye, target, and focal length.
    With ``snowball_enabled=False``, use ``WALKING_CAMERA_EYE`` and
    ``WALKING_CAMERA_TARGET`` and follow the walking group immediately.
    """

    def __init__(self, sim, snowball_enabled: bool = True):
        self._sim = sim
        self._snowball_enabled = snowball_enabled
        self._eye = list(WOODLAND_CAMERA_EYE if snowball_enabled else WALKING_CAMERA_EYE)
        self._target = list(WOODLAND_CAMERA_TARGET if snowball_enabled else WALKING_CAMERA_TARGET)
        self._eye_velocity = [0.0] * 3
        self._target_velocity = [0.0] * 3
        self._time = None
        self._phase = "rolling_hill" if snowball_enabled else "walking_queue"
        self._focus = "duck_0"
        self._recovery_seen = False
        self._hearth_started_at = None
        self._walking_started_at = None
        self._entry_x = HOUSE_CENTER[0] * SCENERY_SCALE
        self._seat_y = scenery_point(FIREPLACE_SEATS[0])[1]

    @staticmethod
    def _positions(roots):
        """Accept either one world XYZ vector or the rollout's one-env XYZ list."""
        positions = {}
        for name, value in roots.items():
            if not name.startswith("duck_"):
                continue
            position = value[0] if len(value) == 1 else value
            if len(position) == 3 and all(math.isfinite(float(component)) for component in position):
                positions[name] = tuple(float(component) for component in position)
        return positions

    def update(
        self,
        time: float,
        root_positions: dict,
        choreography: dict | None = None,
        policy_state: dict | None = None,
        door_angle: float | None = None,
    ) -> dict:
        """Advance the camera using measured positions, recovery, and door state.

        Args:
            time: Current simulation time in seconds, never wall-clock time.
            root_positions: Articulation names mapped to world root positions.
            choreography: Existing choreography diagnostics, if enabled.
            policy_state: Existing policy diagnostics, including recovery state.
            door_angle: Measured hinge angle in radians, or ``None``.

        Returns:
            Serializable camera phase, focus, eye, and target for the rollout log.
        """
        if self._time is not None and time < self._time:
            raise ValueError("Camera simulation time must be monotonic.")
        dt = 0.0 if self._time is None else time - self._time
        self._time = time
        positions = self._positions(root_positions)
        choreography = choreography or {}
        recovery = (policy_state or {}).get("microduck_recovery", {})
        first_state = recovery.get("duck_0", {})
        recovering = first_state.get("mode", "walk") in ("settling", "recovering")
        self._recovery_seen |= recovering

        if self._phase == "rolling_hill" and recovering:
            self._phase = "recovery"
        if (
            self._phase == "rolling_hill"
            and time >= 4.0
            and choreography.get("stage") in ("walking", "indoors", "seating", "seated")
        ):
            self._phase = "walking_queue"
        if self._phase == "recovery" and not recovering:
            posture = first_state.get("measured_posture", {})
            if posture.get("classification") == "standing" or first_state.get("completions", 0):
                self._phase = "walking_queue"

        if self._phase == "walking_queue" and self._walking_started_at is None:
            self._walking_started_at = time

        near_hearth = any(position[1] >= self._seat_y - 0.45 for position in positions.values())
        all_inside = bool(positions) and all(position[1] >= 2.23 for position in positions.values())
        door_open = door_angle is not None and abs(door_angle) >= 1.2
        if self._phase == "walking_queue" and near_hearth and all_inside and door_open:
            self._phase = "door_align"

        # Establish the ducks and full rolling lane, then move closer before
        # the early footprint pass. The same spring/speed limit applies;
        # no extra simulation time or discontinuous camera cut is introduced.
        desired_eye = _HILL_CAMERA_EYE if self._snowball_enabled else WALKING_CAMERA_EYE
        desired_target = _HILL_CAMERA_TARGET if self._snowball_enabled else WALKING_CAMERA_TARGET
        if self._phase in ("recovery", "walking_queue") and positions:
            # Frame from the rearmost outdoor duck so a front duck's recovery
            # does not crop the two companions continuing along the path.
            outdoor = [name for name, position in positions.items() if position[1] < 2.23]
            candidates = outdoor or list(positions)
            focus = min(candidates, key=lambda name: positions[name][1])
            self._focus = "duck_0" if self._phase == "recovery" else focus
            x, y, z = positions.get(focus, next(iter(positions.values())))
            desired_eye = (x + 0.95, min(y - 1.45, 1.25), 0.88)
            desired_target = (x, y + 0.55, max(0.12, z + 0.045))
            if not self._snowball_enabled:
                # Keep all outdoor companions and their footing in one view;
                # no hill hold or timed switch is needed without the ball.
                group = [positions[name] for name in candidates]
                desired_eye = (x + 0.14, min(y - 1.45, 1.25), 0.80)
                desired_target = (
                    sum(position[0] for position in group) / len(group),
                    (min(position[1] for position in group) + max(position[1] for position in group)) / 2.0,
                    0.12,
                )
            elif self._phase == "walking_queue" and time - self._walking_started_at <= 5.0 and outdoor:
                # A low trailing pass shows the loaded soles and retained
                # impressions. Approach from the open aisle, clear of the trees.
                desired_eye = (x - 0.55, y - 0.80, 0.42)
                desired_target = (x, y + 0.14, max(0.025, z - 0.10))

        if self._phase == "door_align":
            desired_eye = (self._entry_x, 1.25, 0.88)
            desired_target = (self._entry_x, 3.35, 0.38)
            if (
                math.dist(self._eye, desired_eye) < 0.025
                and math.sqrt(sum(component**2 for component in self._eye_velocity)) < 0.06
                and door_open
            ):
                self._phase = "doorway"
        if self._phase in ("doorway", "hearth"):
            # Clear the inward leaf's silhouette when framing the seated group.
            # The view includes head and foot envelopes, not only root poses.
            desired_eye = HEARTH_CAMERA_EYE
            desired_target = HEARTH_CAMERA_TARGET
            if math.dist(self._eye, desired_eye) < 0.025:
                self._phase = "hearth"
            self._focus = "all_ducks"

        if self._phase == "hearth" and self._hearth_started_at is None:
            self._hearth_started_at = time

        # Give position and aim similar damping so a doorway or focus change
        # does not whip the view around a slowly moving camera. Bounded
        # substeps preserve the complete interval between captured frames.
        remaining = dt
        while remaining > 1.0e-9:
            elapsed = min(remaining, 0.05)
            self._eye, self._eye_velocity = _smooth_vector(
                self._eye, self._eye_velocity, desired_eye, elapsed, 1.6, 0.45
            )
            self._target, self._target_velocity = _smooth_vector(
                self._target, self._target_velocity, desired_target, elapsed, 1.4, 0.55
            )
            remaining -= elapsed
        self._sim.set_camera_view(eye=tuple(self._eye), target=tuple(self._target))
        return {
            "phase": self._phase,
            "focus": self._focus,
            "eye": list(self._eye),
            "target": list(self._target),
            "recovery_observed": self._recovery_seen,
            "hearth_dwell_seconds": 0.0 if self._hearth_started_at is None else time - self._hearth_started_at,
        }
