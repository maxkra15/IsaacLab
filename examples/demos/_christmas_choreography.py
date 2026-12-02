# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Follow flowing walking paths with the learned Microduck velocity and sitting actors."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from _christmas_policies import ChristmasPolicyController


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def walking_spawn_poses(num_ducks: int, lane_x: float = -1.75) -> tuple[tuple[float, float, float], ...]:
    """Keep the impact duck in place and stagger entry and trailing approaches."""
    if not 1 <= num_ducks <= 3:
        raise ValueError("The compact walking layout supports one to three Microducks.")
    # The front duck approaches the snow-to-wood transition nearly northbound.
    # The trailing duck has space behind the physical impact/get-up area.
    # Both start walking immediately; recovery remains a measured stop.
    return (
        (lane_x, 0.35, math.pi / 2),
        (lane_x + 0.15, 0.90, math.pi / 2),
        (lane_x + 0.51, -0.05, math.pi / 2),
    )[:num_ducks]


def _bezier(points: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Sample a cubic path segment; controls determine its continuous endpoint tangents."""
    t = np.linspace(0.0, 1.0, 80)[:, None]
    p = np.asarray(points)
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]


def _walking_route(
    lane_x: float, outdoor_x: float, first_y: float, inner_y: float, seat
) -> tuple[np.ndarray, np.ndarray]:
    """Join each outdoor lane smoothly to the doorway and the existing mat path."""
    merge_start_y, merge_end_y = 0.75, 2.10
    approach_span = merge_start_y - first_y
    merge_span = merge_end_y - merge_start_y
    entry_span = inner_y - merge_end_y
    segments = [
        _bezier(
            (
                (outdoor_x, first_y),
                (outdoor_x, first_y + approach_span / 3),
                (outdoor_x, first_y + 2 * approach_span / 3),
                (outdoor_x, merge_start_y),
            )
        ),
        _bezier(
            (
                (outdoor_x, merge_start_y),
                (outdoor_x, merge_start_y + merge_span / 3),
                (lane_x, merge_start_y + 2 * merge_span / 3),
                (lane_x, merge_end_y),
            )
        ),
        _bezier(
            (
                (lane_x, merge_end_y),
                (lane_x, merge_end_y + entry_span / 3),
                (lane_x, merge_end_y + 2 * entry_span / 3),
                (lane_x, inner_y),
            )
        ),
        _bezier(
            (
                (lane_x, inner_y),
                (lane_x, inner_y + 0.48),
                (seat[0] - 0.35 * (seat[0] - lane_x), seat[1] - 0.35 * (seat[1] - inner_y)),
                seat,
            )
        ),
    ]
    points = np.concatenate([segments[0], *(segment[1:] for segment in segments[1:])])
    points = points[np.concatenate(([True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8))]
    distances = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return points, distances


def _project_path(position, points: np.ndarray, distances: np.ndarray) -> float:
    """Measure route progress from the closest projection, including after a real fall."""
    segments = np.diff(points, axis=0)
    fractions = np.clip(
        np.sum((np.asarray(position) - points[:-1]) * segments, axis=1) / np.sum(segments**2, axis=1), 0, 1
    )
    projections = points[:-1] + fractions[:, None] * segments
    index = int(np.argmin(np.sum((projections - position) ** 2, axis=1)))
    return float(distances[index] + fractions[index] * (distances[index + 1] - distances[index]))


def _point_at(distance: float, points: np.ndarray, distances: np.ndarray) -> tuple[float, float]:
    return tuple(float(np.interp(distance, distances, points[:, axis])) for axis in range(2))


def _segment_clearance(start, end, center) -> float:
    """Return the closest center distance along a straight movement segment."""
    start, end, center = np.asarray(start), np.asarray(end), np.asarray(center)
    direction = end - start
    fraction = np.clip(np.dot(center - start, direction) / max(np.dot(direction, direction), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(start + fraction * direction - center))


class ChristmasChoreography:
    """Follow measured lookahead points using forward walking and bounded yaw commands.

    Spawn headway or measured single-file entry provides doorway spacing.
    Recovery, entry heading alignment, a blocked movement heading and final mat
    alignment can require stops. A contacting duck may briefly back out using
    its learned gait; this helper never writes root poses or changes forces.
    """

    def __init__(
        self,
        controller: ChristmasPolicyController,
        house_entry: tuple[float, float, float],
        fireplace_seats: tuple[tuple[float, float, float], ...],
        house_inner_entry: tuple[float, float, float] | None = None,
        fireplace: tuple[float, float] | None = None,
        start_time: float = 0.0,
        names: tuple[str, ...] | None = None,
        seat_tolerance: float = 0.18,
        single_file_entry: bool = False,
    ):
        from _christmas_snow import SNOWBALL_RELEASE_TIME

        self.controller = controller
        self.house_entry = house_entry[:2]
        self.house_inner_entry = (house_inner_entry or (house_entry[0], house_entry[1] + 1.05, 0.04))[:2]
        self.fireplace = fireplace or (house_entry[0], 5.75)
        self.start_time = start_time
        self._seat_tolerance = seat_tolerance
        self._next_update = start_time
        self._time = 0.0
        self._startup_started_at = None
        self._obstacle = None
        self._interception_deadline = SNOWBALL_RELEASE_TIME + 3.5
        self._ducks = {}
        self._routes = {}
        if names is None:
            names = tuple(name for name in controller.scene.articulations if name.startswith("duck_"))
        if len(names) > len(fireplace_seats):
            raise ValueError("Every Microduck needs a separate fireplace seating spot.")
        self._entry_predecessors = dict(zip(names[1:], names[:-1], strict=True)) if single_file_entry else {}
        self._spawn_positions = {name: controller.scene[name].data.root_pos_w.torch[0, :2].tolist() for name in names}
        first_y = min(position[1] for position in self._spawn_positions.values()) - 0.30
        for index, name in enumerate(names):
            seat = fireplace_seats[index][:2]
            self._routes[name] = _walking_route(
                house_entry[0], self._spawn_positions[name][0], first_y, self.house_inner_entry[1], seat
            )
            self._ducks[name] = {
                "phase": "approach",
                "seat": seat,
                "goal": None,
                "distance_to_goal": None,
                "path_progress": 0.0,
                "path_remaining": None,
                "last_position": None,
                "last_progress": start_time,
                "recovering": False,
                "was_recovering": False,
                "recovery_alignment": False,
                "heading_alignment": False,
                "blocked_by": None,
                "stop_reason": None,
                "ball_bypass": False,
                "ball_escape_active": False,
                "intercept_active": False,
                "intercept_finished": False,
                "intercept_end_reason": None,
                "forward_boost": False,
                "forward_boost_reason": None,
                "goalward_stalled_seconds": 0.0,
                "boost_anchor": None,
                "boost_direction": None,
                "boost_progress_time": None,
                "boost_last_update": None,
                "boost_started_at": None,
                "bypass_reason": None,
                "obstacle_avoidance": None,
                "goal_segment_clearance_m": None,
                "sit_requested_at": None,
                "sit_ready_since": None,
                "sit_retries": 0,
            }
        controller.enable_sitting()

    def update(self, time: float) -> None:
        """Update walking at 10 Hz; call before the controller's physics-step hook."""
        self._time = time
        if time < self._next_update:
            return
        self._next_update = time + 0.1
        if self._startup_started_at is None:
            # House-only playback supplies an offset timeline. Begin this
            # transition on the first control update, not at absolute time zero.
            self._startup_started_at = time
        positions = {name: self.controller.scene[name].data.root_pos_w.torch[0, :2].tolist() for name in self._ducks}
        recovering = {name: self.controller.is_recovering(name) for name in self._ducks}
        self._obstacle = self._measure_ball()
        for name, state in self._ducks.items():
            position = positions[name]
            heading = self.controller.scene[name].data.heading_w.torch[0].item()
            state["recovering"] = recovering[name]
            state["blocked_by"] = None
            state["stop_reason"] = None
            state["forward_boost"] = False
            state["forward_boost_reason"] = None
            state["goalward_stalled_seconds"] = 0.0
            state["obstacle_avoidance"] = None
            state["goal_segment_clearance_m"] = None
            state["intercept_active"] = self._interception_active(name, state, position, time)
            previous = state["last_position"]
            if previous is None or math.dist(position, previous) >= 0.05:
                state["last_position"] = position
                state["last_progress"] = time
            if recovering[name]:
                state["was_recovering"] = True
                state["heading_alignment"] = False
                state["sit_ready_since"] = None
                if state["phase"] == "sitting_requested":
                    self.controller.cancel_sit(name)
                    state["phase"] = "seat"
                    state["sit_retries"] += 1
                state["stop_reason"] = "learned_recovery"
                self.controller.set_command(name, (0.0, 0.0, 0.0))
                continue
            if state["phase"] == "sitting_requested":
                if not self.controller.sit_stalled(name):
                    state["stop_reason"] = "learned_sitting"
                    continue
                self.controller.cancel_sit(name)
                state["phase"] = "seat"
                state["sit_ready_since"] = None
                state["sit_retries"] += 1
            seat_distance = math.dist(position, state["seat"])
            if seat_distance < self._seat_tolerance:
                state["phase"] = "face_fire"
            elif state["phase"] == "face_fire" and seat_distance > self._seat_tolerance + 0.07:
                state["phase"] = "seat"
            if state["phase"] == "face_fire":
                state["goal"] = state["seat"]
                state["distance_to_goal"] = seat_distance
                error = _wrap_angle(
                    math.atan2(self.fireplace[1] - position[1], self.fireplace[0] - position[0]) - heading
                )
                state["stop_reason"] = "final_mat_alignment"
                if abs(error) < 0.35:
                    self.controller.set_command(name, (0.0, 0.0, 0.0))
                    state["stop_reason"] = "settle_before_sit"
                    if self.controller.ready_to_sit(name):
                        if state["sit_ready_since"] is None:
                            state["sit_ready_since"] = time
                        if time - state["sit_ready_since"] >= 0.25:
                            self.controller.request_sit(name)
                            state["phase"] = "sitting_requested"
                            state["sit_requested_at"] = time
                            state["was_recovering"] = False
                    else:
                        state["sit_ready_since"] = None
                else:
                    state["sit_ready_since"] = None
                    self.controller.set_command(name, (0.0, 0.0, max(-0.4, min(0.4, 1.6 * error))))
                continue
            state["sit_ready_since"] = None
            points, distances = self._route_around_ball(name, state, position, time)
            progress = _project_path(position, points, distances)
            lookahead = min(progress + 0.42, distances[-1])
            # Do not cut toward an outer mat before the body clears the facade.
            if position[1] < self.house_inner_entry[1] - 0.15:
                lookahead = min(lookahead, _project_path(self.house_inner_entry, points, distances))
            goal = _point_at(lookahead, points, distances)
            goal, direction = self._ball_safe_goal(state, position, heading, goal)
            state["goal"] = goal
            state["path_progress"] = progress
            state["path_remaining"] = float(distances[-1] - progress)
            state["distance_to_goal"] = math.dist(position, goal)
            state["phase"] = (
                "seat"
                if position[1] >= self.house_inner_entry[1] - 0.15
                else "inside"
                if position[1] >= self.house_entry[1] + 0.15
                else "entry"
                if position[1] >= self.house_entry[1] - 0.25
                else "approach"
            )
            error = _wrap_angle(math.atan2(goal[1] - position[1], goal[0] - position[0]) - heading)
            if direction < 0:
                error = _wrap_angle(error + math.pi)
            if state["was_recovering"]:
                state["recovery_alignment"] = abs(error) > 0.9
                state["was_recovering"] = False
            if state["recovery_alignment"]:
                if abs(error) > 0.45:
                    state["stop_reason"] = "recovery_heading_alignment"
                    self.controller.set_command(name, (0.0, 0.0, max(-0.4, min(0.4, 1.6 * error))))
                    continue
                state["recovery_alignment"] = False
            align_entry = (
                direction > 0
                and not state["ball_escape_active"]
                and state["phase"]
                in (
                    "entry",
                    "inside",
                )
            )
            if not align_entry or abs(error) < 0.30:
                state["heading_alignment"] = False
            elif abs(error) > 0.75:
                state["heading_alignment"] = True
            # Both escape gears protect their actual motion ray. The outward
            # target can lie behind a body that is already turning away from it.
            movement_goal = (
                (
                    position[0] + direction * 0.42 * math.cos(heading),
                    position[1] + direction * 0.42 * math.sin(heading),
                )
                if state["ball_escape_active"]
                else goal
            )
            blocker, stop_reason = self._blocking_neighbor(name, position, movement_goal, positions, recovering)
            if blocker is not None:
                state["blocked_by"] = blocker
                state["stop_reason"] = stop_reason
                if direction < 0 and state["ball_escape_active"]:
                    from _christmas_decor import SNOW_BED_BOUNDS

                    # A stopped follower may prevent retreat. Turn toward the
                    # outward goal only when the complete upright body can turn
                    # without reaching another body, the ball, or the bed edge.
                    rotation_clear = all(
                        math.dist(position, neighbor) >= (0.48 if recovering[other] else 0.22)
                        for other, neighbor in positions.items()
                        if other != name
                    )
                    rotation_clear &= (
                        math.dist(position, self._obstacle["center"][:2]) >= self._obstacle["physical_clearance_m"]
                    )
                    rotation_clear &= all(
                        SNOW_BED_BOUNDS[0][axis] + 0.11 <= position[axis] <= SNOW_BED_BOUNDS[1][axis] - 0.11
                        for axis in range(2)
                    )
                    if rotation_clear:
                        outward_error = _wrap_angle(error - math.pi)
                        state["stop_reason"] = "blocked_escape_alignment"
                        state["obstacle_avoidance"] = "escape_heading_alignment"
                        self.controller.set_command(name, (0.0, 0.0, max(-0.4, min(0.4, 1.6 * outward_error))))
                        continue
                self.controller.set_command(name, (0.0, 0.0, 0.0))
                continue
            if direction == 0:
                state["stop_reason"] = "obstacle_heading_alignment"
                self.controller.set_command(name, (0.0, 0.0, max(-0.4, min(0.4, 1.6 * error))))
                continue
            if state["heading_alignment"]:
                state["stop_reason"] = "entry_heading_alignment"
                # The trailing duck finishes its switch retreat facing the
                # porch. Overcome the stationary turn deadband in front of
                # the doorway, where it has clearance to pivot.
                yaw_limit = 0.65 if name in self._entry_predecessors and position[1] < self.house_entry[1] else 0.4
                self.controller.set_command(name, (0.0, 0.0, max(-yaw_limit, min(yaw_limit, 1.6 * error))))
                continue
            speed = 0.32 - 0.04 * min(abs(error) / 0.8, 1.0)
            if direction > 0:
                speed = self._forward_boost(name, state, position, goal, error, positions, time, speed)
            progress = min(1.0, max(0.0, (time - self._startup_started_at) / 2.0))
            blend = progress * progress * (3.0 - 2.0 * progress)
            # Ease into the gait while initial contacts settle. The command
            # stays nonzero; measured motion can still be small at low speeds.
            speed = 0.10 + blend * (speed - 0.10)
            if direction < 0:
                speed = -min(speed, 0.25)
            yaw_rate = blend * max(-0.4, min(0.4, 1.6 * error))
            self.controller.set_command(name, (speed, 0.0, yaw_rate))

    def _interception_active(self, name, state, position, time) -> bool:
        """Let the designated moving target meet the rolling seed once.

        Only ball avoidance is suspended; recovery and neighboring robots keep
        priority. End the pass on measured recovery or passage, or a deadline
        if the seed never arrives. No motion or impact force is prescribed.
        """
        obstacle = self._obstacle
        if name != "duck_0" or obstacle is None or obstacle["asset"] != "snowball_0" or state["intercept_finished"]:
            return False
        reason = None
        if state["recovering"] or state["was_recovering"]:
            reason = "learned_recovery"
        elif time >= self._interception_deadline:
            reason = "interception_deadline"
        elif obstacle["center"][0] > position[0] + 0.20:
            reason = "ball_passed_target"
        elif position[1] > obstacle["center"][1] + 0.20:
            reason = "target_passed_crossing"
        if reason is not None:
            state["intercept_finished"] = True
            state["intercept_end_reason"] = reason
            return False
        return True

    def _forward_boost(self, name, state, position, goal, error, positions, time, speed) -> float:
        """Raise the forward command after a measured hesitation on a clear path."""
        from _christmas_decor import SNOW_BED_BOUNDS

        dx, dy = goal[0] - position[0], goal[1] - position[1]
        length = math.hypot(dx, dy)
        direction = (dx / max(length, 1e-9), dy / max(length, 1e-9))
        clear = length > 0.1
        heading = math.atan2(dy, dx) - error
        heading_direction = (math.cos(heading), math.sin(heading))
        motion = (position[0] + 0.40 * 0.35 * heading_direction[0], position[1] + 0.40 * 0.35 * heading_direction[1])
        # The north end joins the physical backing transition, entry ramp and
        # exterior ground. Only the trench sides and south end bound support.
        clear &= all(
            SNOW_BED_BOUNDS[0][0] + 0.11 <= point[0] <= SNOW_BED_BOUNDS[1][0] - 0.11
            and point[1] >= SNOW_BED_BOUNDS[0][1] + 0.11
            for point in (position, motion)
        )
        for other, neighbor in positions.items():
            if other == name:
                continue
            offset = (neighbor[0] - position[0], neighbor[1] - position[1])
            ahead = offset[0] * direction[0] + offset[1] * direction[1]
            across = abs(offset[0] * direction[1] - offset[1] * direction[0])
            clear &= not (0.0 < ahead < 0.50 and across < 0.24)
            heading_ahead = offset[0] * heading_direction[0] + offset[1] * heading_direction[1]
            heading_across = abs(offset[0] * heading_direction[1] - offset[1] * heading_direction[0])
            clear &= not (0.0 < heading_ahead < 0.50 and heading_across < 0.24)
        obstacle = self._obstacle
        if obstacle is not None:
            distance = math.dist(position, obstacle["center"][:2])
            clear &= obstacle["settled"] or distance >= 1.0
            # The planning circle shapes the route; physical segment clearance
            # decides whether the higher command is safe from the measured pose.
            clear &= _segment_clearance(position, goal, obstacle["center"][:2]) >= obstacle["physical_clearance_m"]
            clear &= _segment_clearance(position, motion, obstacle["center"][:2]) >= obstacle["physical_clearance_m"]
        allowed = state["phase"] == "approach" and not state["ball_escape_active"] and abs(error) < 0.25 and clear
        allowed &= time - self._startup_started_at >= 2.0
        allowed &= not state["intercept_active"]
        interrupted = state["boost_last_update"] is None or time - state["boost_last_update"] > 0.15
        state["boost_last_update"] = time
        if not allowed or interrupted or state["boost_anchor"] is None:
            state["boost_anchor"] = tuple(position)
            state["boost_direction"] = direction
            state["boost_progress_time"] = time
            state["boost_started_at"] = None
            return speed
        offset = (position[0] - state["boost_anchor"][0], position[1] - state["boost_anchor"][1])
        progress = sum(a * b for a, b in zip(offset, state["boost_direction"]))
        active = state["boost_started_at"] is not None
        if progress >= 0.03:
            state["boost_anchor"] = tuple(position)
            state["boost_direction"] = direction
            state["boost_progress_time"] = time
            if not active:
                return speed
        state["goalward_stalled_seconds"] = time - state["boost_progress_time"]
        if not active and state["goalward_stalled_seconds"] >= 1.5:
            state["boost_started_at"] = time
            state["boost_anchor"] = tuple(position)
            state["boost_direction"] = direction
        if state["boost_started_at"] is None:
            return speed
        fraction = min(1.0, max(0.0, (time - state["boost_started_at"]) / 0.5))
        blend = fraction * fraction * (3.0 - 2.0 * fraction)
        state["forward_boost"] = True
        state["forward_boost_reason"] = "aligned_clear_path_without_goalward_progress"
        return speed + blend * (0.40 - speed)

    def _measure_ball(self) -> dict | None:
        """Read six mean particle-state values at navigation cadence, never change them."""
        from _christmas_decor import SNOW_BED_BOUNDS

        for asset_name in ("snowball_core", "snowball_0"):
            try:
                asset = self.controller.scene[asset_name]
            except KeyError:
                continue
            if asset_name == "snowball_0":
                # Reduce the seed's roughly 4k particles on its own device before
                # transferring the mean position and velocity, once per 100 ms.
                mean = asset.data.particle_state_w.torch[0].mean(dim=0).tolist()
                center, velocity = mean[:3], mean[3:6]
            else:
                center = asset.data.root_pos_w.torch[0].tolist()
                velocity = asset.data.root_lin_vel_w.torch[0].tolist()
            if not all(math.isfinite(value) for value in (*center, *velocity)):
                raise RuntimeError("The walking route received a non-finite snowball state.")
            speed = math.sqrt(sum(value * value for value in velocity))
            # Reserve 13.5 cm for seed/coating, 10 cm for the body and 1 cm
            # for MPM contact skin, plus 10.5 cm for planned path clearance.
            clearance = 0.35
            east_x = max(self.house_entry[0], center[0] + clearance)
            safe_east_x = SNOW_BED_BOUNDS[1][0] - 0.11
            overlaps_route = (
                abs(center[0] - self.house_entry[0]) < clearance
                and 0.0 < center[1] < self.house_entry[1] - 0.25
                and 0.0 < center[2] < 0.4
            )
            return {
                "asset": asset_name,
                "center": center,
                "linear_velocity": velocity,
                "speed": speed,
                "settled": speed < 0.04,
                "overlaps_route": overlaps_route,
                "center_clearance_m": clearance,
                "physical_clearance_m": 0.245,
                "east_tangent_x": east_x,
                "safe_east_root_x": safe_east_x,
                # Keep the body envelope and native MPM skin inside the bed.
                "fits_bed": east_x <= safe_east_x,
            }
        return None

    def _route_around_ball(self, name, state, position, time) -> tuple[np.ndarray, np.ndarray]:
        """Bend the forward path around a measured, settled ball without corner stops."""
        points, distances = self._routes[name]
        obstacle = self._obstacle
        state["bypass_reason"] = None
        if state["intercept_active"]:
            state["ball_bypass"] = False
            state["bypass_reason"] = "moving_target_interception"
            return points, distances
        if obstacle is None or not obstacle["overlaps_route"]:
            state["ball_bypass"] = False
            return points, distances
        if not obstacle["settled"] or not obstacle["fits_bed"]:
            state["ball_bypass"] = False
            state["bypass_reason"] = "ball_moving" if not obstacle["settled"] else "insufficient_bed_clearance"
            return points, distances
        ball_y = obstacle["center"][1]
        exit_y = min(ball_y + 0.80, self.house_entry[1] + 0.12)
        if position[1] >= exit_y:
            state["ball_bypass"] = False
            return points, distances
        state["ball_bypass"] = True
        state["bypass_reason"] = "settled_ball_ahead"
        # A cubic ease has continuous northward tangents at both ends. Keeping
        # a broad middle section avoids cutting into the coat at closest approach.
        enter = np.clip((points[:, 1] - (ball_y - 0.90)) / 0.70, 0.0, 1.0)
        leave = np.clip((exit_y - points[:, 1]) / (exit_y - ball_y - 0.20), 0.0, 1.0)
        weight = enter**2 * (3.0 - 2.0 * enter) * leave**2 * (3.0 - 2.0 * leave)
        points = points.copy()
        required_x = self.house_entry[0] + (obstacle["east_tangent_x"] - self.house_entry[0]) * weight
        points[:, 0] = np.where(weight > 0.0, np.maximum(points[:, 0], required_x), points[:, 0])
        distances = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        return points, distances

    def _ball_safe_goal(self, state, position, heading, goal) -> tuple[tuple[float, float], int]:
        """Steer from the measured pose without cutting through a settled ball.

        A contacting duck can briefly walk backward when its current forward
        heading points inward. All targets remain learned velocity commands.
        """
        from _christmas_decor import SNOW_BED_BOUNDS

        obstacle = self._obstacle
        if state["intercept_active"]:
            state["ball_escape_active"] = False
            return goal, 1
        if obstacle is None or not all(obstacle[key] for key in ("settled", "overlaps_route", "fits_bed")):
            state["ball_escape_active"] = False
            return goal, 1
        point = np.asarray(position)
        center = np.asarray(obstacle["center"][:2])
        offset = point - center
        distance = float(np.linalg.norm(offset))
        radius = obstacle["center_clearance_m"]
        hard_radius = obstacle["physical_clearance_m"]
        if state["ball_escape_active"]:
            state["ball_escape_active"] = distance < radius + 0.03
        elif distance < hard_radius + 0.015:
            state["ball_escape_active"] = True
        clearance = _segment_clearance(point, goal, center)
        state["goal_segment_clearance_m"] = clearance
        forward = np.array((math.cos(heading), math.sin(heading)))
        heading_clearance = _segment_clearance(point, point + 0.32 * 0.35 * forward, center)
        if (
            not state["ball_escape_active"]
            and distance >= radius
            and clearance >= radius
            and heading_clearance >= hard_radius
        ):
            return goal, 1
        radial = offset / distance if distance > 1e-8 else np.array((0.0, -1.0))
        lower = np.asarray(SNOW_BED_BOUNDS[0]) + 0.11
        upper = np.asarray(SNOW_BED_BOUNDS[1]) - 0.11
        if state["ball_escape_active"]:
            target = np.clip(point + 0.42 * radial, lower, upper)
            direction = 1 if np.dot(forward, radial) >= 0.0 else -1
            state["obstacle_avoidance"] = "forward_escape" if direction > 0 else "reverse_escape"
        else:
            # Counterclockwise circulation passes the south, east and north
            # sides. Extend the tangent as a ray: its chord clears the circle.
            tangent_radius = min(radius, distance)
            angle = math.atan2(radial[1], radial[0]) + math.acos(min(1.0, tangent_radius / distance))
            tangent = center + tangent_radius * np.array((math.cos(angle), math.sin(angle))) - point
            length = float(np.linalg.norm(tangent))
            tangent = tangent / length if length > 1e-8 else np.array((-radial[1], radial[0]))
            if distance < radius:
                # A perpendicular tangent alone preserves the smaller circle.
                # Restore the planning margin with at most 21.8 degrees of
                # outward bias, fading continuously to zero at that margin.
                tangent += min(0.40, (radius - distance) / 0.10) * radial
                tangent /= np.linalg.norm(tangent)
            target = point + 0.42 * tangent
            direction = 1
            state["obstacle_avoidance"] = "east_tangent"
            length = 0.42
            for axis in range(2):
                if abs(tangent[axis]) > 1e-8:
                    edge = upper[axis] if tangent[axis] > 0 else lower[axis]
                    length = min(length, max(0.0, (edge - point[axis]) / tangent[axis]))
            target = point + length * tangent
            if length < 1e-6:
                direction = 0
        # Check the current heading as well as the requested tangent. A safe
        # target cannot justify pressing forward while the body still faces
        # the ball. The short ray uses command speed, not an assumed gait ratio.
        motion = point + direction * 0.32 * 0.35 * forward
        supported = bool(np.all(motion >= lower) and np.all(motion <= upper))
        non_inward = not state["ball_escape_active"] or np.dot(direction * forward, radial) >= 0.0
        clears_body = state["ball_escape_active"] or _segment_clearance(point, motion, center) >= hard_radius
        if not supported or not non_inward or not clears_body:
            direction = 0
            state["obstacle_avoidance"] = "heading_alignment"
            if state["ball_escape_active"] and not supported:
                # Turn along the boundary rather than aiming farther outside
                # the physical snow when a radial retreat reaches its edge.
                target = np.clip(point + 0.42 * np.array((-radial[1], radial[0])), lower, upper)
        state["goal_segment_clearance_m"] = _segment_clearance(point, target, center)
        return tuple(float(value) for value in target), direction

    def _blocking_neighbor(self, name, position, goal, positions, recovering) -> tuple[str | None, str | None]:
        """Report a duck holding the doorway or occupying the immediate path."""
        predecessor = self._entry_predecessors.get(name)
        if predecessor is not None:
            if positions[predecessor][1] < self.house_inner_entry[1]:
                return predecessor, "waiting_for_clear_doorway"
            del self._entry_predecessors[name]
        dx, dy = goal[0] - position[0], goal[1] - position[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return None, None
        direction = (dx / length, dy / length)
        for other, neighbor in positions.items():
            if other == name:
                continue
            offset = (neighbor[0] - position[0], neighbor[1] - position[1])
            ahead = offset[0] * direction[0] + offset[1] * direction[1]
            across = abs(offset[0] * direction[1] - offset[1] * direction[0])
            protected = recovering[other] or self._ducks[other]["ball_escape_active"]
            if 0 < ahead < (0.48 if protected else 0.28) and across < (0.22 if protected else 0.18):
                return other, "blocked_by_recovery" if recovering[other] else "blocked_by_robot"
        return None, None

    def diagnostics(self) -> dict:
        """Report measured path progress and every reason for a stationary command."""
        inside_count = sum(
            state["phase"] in ("seat", "face_fire", "sitting_requested") for state in self._ducks.values()
        )
        sitting_count = sum(state["phase"] == "sitting_requested" for state in self._ducks.values())
        stage = (
            "seated"
            if sitting_count == len(self._ducks)
            else "seating"
            if sitting_count
            else "indoors"
            if inside_count
            else "walking"
        )
        return {
            "stage": stage,
            "inside_count": inside_count,
            "sitting_requested_count": sitting_count,
            "all_sitting_requested": sitting_count == len(self._ducks),
            "walking_style": "forward_path_following",
            "rolling_obstacle": self._obstacle,
            "initial_positions_xy": self._spawn_positions,
            "minimum_initial_pair_separation_m": min(
                (
                    math.dist(position, other_position)
                    for index, position in enumerate(self._spawn_positions.values())
                    for other_position in list(self._spawn_positions.values())[index + 1 :]
                ),
                default=None,
            ),
            "start_time": self.start_time,
            "startup_started_at": self._startup_started_at,
            "startup_duration_seconds": 2.0,
            "interception_target": "duck_0",
            "interception_deadline": self._interception_deadline,
            "house_entry": self.house_entry,
            "house_inner_entry": self.house_inner_entry,
            "fireplace": self.fireplace,
            "ducks": {
                name: {**state, "stalled_seconds": max(0.0, self._time - state["last_progress"])}
                for name, state in self._ducks.items()
            },
        }
