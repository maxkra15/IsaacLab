# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Control the Microduck passengers and observe their physical deck contacts."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from _christmas_switch import SWITCH_CENTER, SWITCH_PAD_CENTER
from _christmas_train import (
    PASSENGER_DECK_HALF_SIZE,
    PASSENGER_DECK_TOP,
    PASSENGER_PLATFORM_TOP,
    PASSENGER_TANGENT_OFFSETS,
    PASSENGER_WAGON,
    TRAIN_CENTER,
    TRAIN_RADIUS,
    TRAIN_STATION_STOP_ANGLE,
    TRAIN_STATION_Y,
    train_route_progress,
)
from _christmas_village_boardwalk import CROSSING_ANGLE as _STATION_FOOT_CROSSING_ANGLE

from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_inv, quat_mul

if TYPE_CHECKING:
    from _christmas_train import TrainAnimation

TRAIN_PASSENGER_DUCKS = ("duck_10", "duck_11")
_RESTRAINT_FORCE_LIMIT = 6.5
_SEAT_BELT_SLACK = 0.035
_BERTH_LEVEL_TOLERANCE = math.cos(math.radians(3.0))
_BOARDING_LANES = (-0.073, 0.093)
_BOARDING_OFFSET = 0.260
_STATION_SETTLE_SECONDS = 0.35
_STATION_BOARDING_JOINTS = ("track_x", "track_y", "track_heading", "vertical", "pitch", "roll")
# Static starting configuration measured with an empty, parked train. Each row
# gives the carriage's two planar slides, yaw, heave, pitch, and roll.
_STATION_CARRIAGE_POSE = {
    "engine": (-0.712959, -1.074793, -1.190786, 0.001793, 0.000935, -0.020091),
    "gift_1": (-1.086700, -0.691757, -1.176001, -0.000509, 0.000276, 0.000013),
    "gift_2": (-1.271822, -0.388749, -0.296890, -0.000511, -0.000298, -0.000102),
    "gift_3": (-1.231726, -0.007924, 0.496718, -0.000535, 0.000187, 0.000046),
}
_STATION_DRAWBAR_POSE = ((0.056957, -0.033641), (0.198681, 0.000095), (0.752758, -0.001269))
_STATION_RAMP_UPPER_Y = TRAIN_STATION_Y - 0.210
_STATION_RAMP_TOE_Y = -1.82
_STATION_APRON_SOUTH_Y = -2.28
_STATION_APRON_X = (0.52, 1.50)
_STATION_APRON_HEIGHT = 0.006
# A stationary learned gait may stay planted at the lower reverse command.
_STATION_REVERSE_SPEED = 0.30
_STATION_WALK_PHASES = ("village", "porch", "waiting_for_cranberry", "switch", "leaving_switch")
_G1_HANGING_SECONDS = 2.88


def station_boarding_poses() -> tuple[tuple[float, float, float, float], ...]:
    """Stage the two lead ducks on the boarding planks facing the empty wagon."""
    return tuple(
        (TRAIN_CENTER[0] + lateral, TRAIN_STATION_Y + 0.214 - 0.004 * lane, PASSENGER_PLATFORM_TOP, 1.549)
        for lane, lateral in enumerate((-0.106, 0.060))
    )


def initialize_station_departure(scene, sim) -> None:
    """Place the articulated train and lead ducks at the berth before starting physics."""
    from _christmas_train import _PLOW_LIFT_METRES

    train = scene["train"]
    joints = {
        f"{carriage}_{name}": value
        for carriage, pose in _STATION_CARRIAGE_POSE.items()
        for name, value in zip(_STATION_BOARDING_JOINTS, pose, strict=True)
    }
    for index, (yaw, pitch) in enumerate(_STATION_DRAWBAR_POSE):
        joints[f"Drawbar_{index}_yaw"] = yaw
        joints[f"Drawbar_{index}_pitch"] = pitch
    joints["engine_plow_lift"] = _PLOW_LIFT_METRES
    ids, names = train.find_joints(tuple(joints), preserve_order=True)
    if tuple(names) != tuple(joints):
        raise RuntimeError("The passenger station requires all fitted suspension, drawbar and plough joints.")
    position = train.data.default_joint_pos.torch.clone()
    position[:, ids] = position.new_tensor(list(joints.values()))
    train.write_joint_position_to_sim_index(position=position)
    train.write_joint_velocity_to_sim_index(velocity=train.data.default_joint_vel.torch.clone().zero_())
    sim.forward()
    scene.update(0.0)

    (wagon_id,), _ = train.find_bodies(PASSENGER_WAGON)
    wagon = train.data.body_link_pose_w.torch[:, wagon_id]
    inward = quat_apply(wagon[:, 3:], wagon.new_tensor([[-1.0, 0.0, 0.0]]))
    yaw = torch.atan2(inward[:, 1], inward[:, 0])
    for name, tangent in zip(TRAIN_PASSENGER_DUCKS, _BOARDING_LANES, strict=True):
        rider = scene[name]
        pose = rider.data.default_root_pose.torch.clone()
        local = wagon.new_tensor([[TRAIN_RADIUS + _BOARDING_OFFSET, tangent, PASSENGER_DECK_TOP]])
        pose[:, :2] = (wagon[:, :3] + quat_apply(wagon[:, 3:], local))[:, :2]
        pose[:, 3:5].zero_()
        pose[:, 5] = torch.sin(0.5 * yaw)
        pose[:, 6] = torch.cos(0.5 * yaw)
        rider.write_root_pose_to_sim_index(root_pose=pose)
        rider.write_root_velocity_to_sim_index(root_velocity=rider.data.default_root_vel.torch.clone().zero_())
    sim.forward()
    scene.update(0.0)


def add_station_egress(stage) -> None:
    """Connect the station to the village by a wooden ramp and a short level crossing."""
    from _christmas_train import TRAIN_SCENERY_PATH, _fixed_scenery_body
    from _christmas_village_boardwalk import _convex_faces
    from _christmas_village_boardwalk import author as author_village_boardwalk

    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade

    station = f"{TRAIN_SCENERY_PATH}/Station"
    ramp_path = f"{station}/ExitRamp"
    upper_y = _STATION_RAMP_UPPER_Y
    lower_y = _STATION_RAMP_TOE_Y
    upper_z = PASSENGER_PLATFORM_TOP
    lower_z = _STATION_APRON_HEIGHT
    timber = author_village_boardwalk(
        stage,
        f"{TRAIN_SCENERY_PATH}/Track/StationFootCrossing",
        _fixed_scenery_body,
        ramp_landing=station_ramp_landing(),
    )

    def solid_piece(path, top, depth):
        """Use the same convex member for timber and contact."""
        top = np.asarray(top)
        points = np.concatenate((top, top - (0.0, 0.0, depth)))
        faces = _convex_faces(points)
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(points.tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        uvs = (points[:, :2] - (_STATION_APRON_X[0], lower_y)) / (0.72, 0.060)
        UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
            uvs.tolist()
        )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(timber)

    middle_y = 0.5 * (upper_y + lower_y)
    middle_z = 0.5 * (upper_z + lower_z)
    sections = (
        (lower_y, lower_z, *_STATION_APRON_X),
        (middle_y, middle_z, 0.57, 1.51),
        (upper_y, upper_z, TRAIN_CENTER[0] - 0.496 - 0.123 / 2.0, 1.52),
    )
    UsdGeom.Xform.Define(stage, ramp_path)
    for name, start, end in zip(("Slope", "Mouth"), sections[:-1], sections[1:], strict=True):
        top = [(x, y, z) for y, z, left, right in (start, end) for x in (left, right)]
        solid_piece(f"{ramp_path}/{name}", top, 0.032)

    apron = [(x, y, lower_z) for y in (_STATION_APRON_SOUTH_Y, lower_y) for x in _STATION_APRON_X]
    solid_piece(f"{ramp_path}/MergeApron", apron, 0.024)

    # A single wide exit replaces the decorative steps and opens both walking lanes.
    platform = f"{TRAIN_SCENERY_PATH}/Landscape/Platform"
    for index in range(4):
        for member in ("Stair", "StairNosing"):
            stage.RemovePrim(f"{platform}/{member}_{index}")
    stage.RemovePrim(f"{station}/Bench")


def station_ramp_landing() -> tuple[float, float, float]:
    """Return the x, center y and half-width of the west apron seam."""
    half_width = 0.15
    return _STATION_APRON_X[0], _STATION_RAMP_TOE_Y - half_width, half_width


def _apply_berth_wrench(train, wagon_id: int, parked_center: torch.Tensor, parked_rotation: torch.Tensor) -> None:
    """Hold the wagon at the station with a bounded parking force and torque."""
    train_data = train.data
    center = train_data.body_com_pos_w.torch[0, wagon_id]
    rotation = train_data.body_link_pose_w.torch[0, wagon_id, 3:]
    velocity = train_data.body_com_vel_w.torch[0, wagon_id]
    force = (2600.0 * (parked_center - center) - 70.0 * velocity[:3]).clamp(-22.0, 22.0)
    rotation_error = axis_angle_from_quat(quat_mul(parked_rotation, quat_inv(rotation)))
    torque = (14.0 * rotation_error - 0.65 * velocity[3:]).clamp(-2.0, 2.0)
    train.instantaneous_wrench_composer.add_forces_and_torques_index(
        forces=force.view(1, 1, 3), torques=torque.view(1, 1, 3), body_ids=[wagon_id], is_global=True
    )


class TrainPassengers:
    """Keep the riders' weight on the wagon and brake before releasing them.

    The restraints apply paired forces and reaction torques to the rider trunk
    and physical wagon. Deck contacts support both riders' weight while the
    seat belts have slack in the direction normal to the deck.
    Upon a measured stop they walk off the deck with their locomotion policies.
    """

    def __init__(
        self,
        scene,
        controller,
        names: tuple[str, str] = TRAIN_PASSENGER_DUCKS,
        *,
        lap_train: TrainAnimation | None = None,
    ):
        self._controller = controller
        self._names = names
        self._riders = tuple(scene[name] for name in names)
        self._train = scene["train"]
        self._lap_train = lap_train
        self._trunk_ids = tuple(robot.find_bodies("trunk_base")[0][0] for robot in self._riders)
        self._wagon_id = self._train.find_bodies(PASSENGER_WAGON)[0][0]
        device = self._train.device
        self._seat_anchors = torch.tensor(
            [(TRAIN_RADIUS, t, PASSENGER_DECK_TOP + 0.115) for t in PASSENGER_TANGENT_OFFSETS], device=device
        )
        self._outward = torch.tensor((1.0, 0.0, 0.0), device=device).expand(len(names), -1)
        self._upward = torch.tensor((0.0, 0.0, 1.0), device=device).expand(len(names), -1)
        self._peak_force = torch.zeros(len(names), device=device)
        self._parked_since = None
        self._parked_center = None
        self._parked_rotation = None
        self._released_at = None
        self._phase = ["riding"] * len(names)
        if self._controller is not None:
            for name in names:
                self._controller.set_command(name, (0.0, 0.0, 0.0))

    def before_step(self, time: float, step: int) -> None:
        """Apply physical restraints, then policy commands at the station."""
        if step % 20 == 0:
            self._check_stop_and_set_commands(time)
        if self._parked_center is not None:
            self._hold_berth()
        if self._released_at is None or time < self._released_at:
            strength = 1.0 if self._released_at is None else min(1.0, (self._released_at - time) / 0.25)
            self._apply_restraints(strength)

    def _check_stop_and_set_commands(self, time: float) -> None:
        if self._released_at is None:
            if self._lap_train is None:
                angle, speed = train_route_progress(self._train)
                aligned = abs(angle - TRAIN_STATION_STOP_ANGLE) < 0.04 and abs(speed) < 0.018
            else:
                aligned = self._lap_train.is_berthed()
            train_data = self._train.data
            rotation = train_data.body_link_pose_w.torch[0, self._wagon_id, 3:]
            level = float(quat_apply(rotation, self._upward[0])[2]) >= _BERTH_LEVEL_TOLERANCE
            if not (aligned and level):
                self._parked_since = None
                self._parked_center = None
                self._parked_rotation = None
            elif self._parked_since is None:
                self._parked_since = time
                self._parked_center = train_data.body_com_pos_w.torch[0, self._wagon_id].clone()
                self._parked_rotation = rotation.clone()
            elif time - self._parked_since >= 0.35 and self._controller is not None:
                self._released_at = time + 0.25
        if self._released_at is None or time < self._released_at:
            return

        for index, (name, rider, tangent) in enumerate(
            zip(self._names, self._riders, PASSENGER_TANGENT_OFFSETS, strict=True)
        ):
            x, y, z = rider.data.root_link_pos_w.torch[0].tolist()
            if y < TRAIN_STATION_Y + 0.155 and z > PASSENGER_PLATFORM_TOP + 0.055:
                self._phase[index] = "platform"
                self._controller.set_command(name, (0.0, 0.0, 0.0))
                continue
            self._phase[index] = "walking"
            aim_x = TRAIN_CENTER[0] + tangent - 0.022
            heading = math.atan2(TRAIN_STATION_Y + 0.060 - y, aim_x - x)
            error = heading - float(rider.data.heading_w.torch[0])
            error = math.atan2(math.sin(error), math.cos(error))
            speed = 0.24 * max(0.0, math.cos(error))
            self._controller.set_command(name, (speed, 0.0, float(np.clip(1.65 * error, -0.8, 0.8))))

    def _hold_berth(self) -> None:
        """Apply the station's parking restraint to the loaded wagon."""
        _apply_berth_wrench(self._train, self._wagon_id, self._parked_center, self._parked_rotation)

    def _apply_restraints(self, strength: float) -> None:
        train_data = self._train.data
        pose = train_data.body_link_pose_w.torch[0, self._wagon_id]
        center = train_data.body_com_pos_w.torch[0, self._wagon_id]
        velocity = train_data.body_com_vel_w.torch[0, self._wagon_id]
        wagon_rotation = pose[3:].expand(len(self._riders), -1)
        anchors = pose[:3] + quat_apply(wagon_rotation, self._seat_anchors)
        arm = anchors - center
        anchor_speed = velocity[:3] + torch.linalg.cross(velocity[3:].expand_as(arm), arm)

        centers = torch.stack(
            [
                rider.data.body_com_pos_w.torch[0, body]
                for rider, body in zip(self._riders, self._trunk_ids, strict=True)
            ]
        )
        velocities = torch.stack(
            [
                rider.data.body_com_vel_w.torch[0, body]
                for rider, body in zip(self._riders, self._trunk_ids, strict=True)
            ]
        )
        rotations = torch.stack([rider.data.root_link_pose_w.torch[0, 3:] for rider in self._riders])
        deck_normal = quat_apply(wagon_rotation, self._upward)
        displacement = anchors - centers
        relative_speed = anchor_speed - velocities[:, :3]
        normal_displacement = (displacement * deck_normal).sum(dim=1)
        normal_speed = (relative_speed * deck_normal).sum(dim=1)
        planar_force = 64.0 * displacement + 6.5 * relative_speed
        planar_force -= (planar_force * deck_normal).sum(dim=1, keepdim=True) * deck_normal
        norm = torch.linalg.vector_norm(planar_force, dim=1)
        planar_force *= (_RESTRAINT_FORCE_LIMIT / norm.clamp_min(_RESTRAINT_FORCE_LIMIT))[:, None]
        belt_extension = normal_displacement - normal_displacement.clamp(-_SEAT_BELT_SLACK, _SEAT_BELT_SLACK)
        belt_force = (220.0 * belt_extension + 8.0 * normal_speed) * (belt_extension != 0.0)
        forces = strength * (planar_force + belt_force.clamp(-14.0, 14.0)[:, None] * deck_normal)
        self._peak_force = torch.maximum(self._peak_force, torch.linalg.vector_norm(forces, dim=1))

        facing = quat_apply(rotations, self._outward)
        goal = quat_apply(wagon_rotation, self._outward)
        yaw_error = torch.atan2(torch.linalg.cross(facing, goal)[:, 2], torch.sum(facing[:, :2] * goal[:, :2], dim=1))
        torques = torch.zeros_like(forces)
        torques[:, 2] = strength * (0.7 * yaw_error + 0.045 * (velocity[5] - velocities[:, 5])).clamp(-0.18, 0.18)
        for index, (rider, body) in enumerate(zip(self._riders, self._trunk_ids, strict=True)):
            rider.instantaneous_wrench_composer.add_forces_and_torques_index(
                forces=forces[None, index : index + 1],
                torques=torques[None, index : index + 1],
                body_ids=[body],
                is_global=True,
            )
        # Opposite forces at the same world positions conserve the pair's total wrench.
        reaction_moment = torch.linalg.cross(centers - center, -forces) - torques
        self._train.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=(-forces.sum(dim=0)).view(1, 1, 3),
            torques=reaction_moment.sum(dim=0).view(1, 1, 3),
            body_ids=[self._wagon_id],
            is_global=True,
        )

    def diagnostics(self) -> dict:
        """Report measured platform arrivals and the restraint load history."""
        return {
            "released": self._released_at is not None and any(phase != "riding" for phase in self._phase),
            "release_time_s": self._released_at,
            "platform_count": self._phase.count("platform"),
            "passenger_positions_w": {
                name: rider.data.root_link_pos_w.torch[0].tolist()
                for name, rider in zip(self._names, self._riders, strict=True)
            },
            "peak_restraint_n": self._peak_force.tolist(),
            "phase_by_name": dict(zip(self._names, self._phase, strict=True)),
        }


class ThroughTrainPassengers:
    """Board, stand, and back off with the learned gait, then walk to the hearth."""

    def __init__(
        self,
        sim,
        scene,
        controller,
        *,
        lap_train: TrainAnimation,
        boarding_start: float = 0.68,
        departure_not_before: float = 17.0,
        porch_switch_waypoint: tuple[float, float] = (SWITCH_PAD_CENTER[0], SWITCH_PAD_CENTER[1] - 0.046),
    ):
        from _christmas_village_boardwalk import centerline

        self._controller = controller
        self._lap_train = lap_train
        self._boarding_start = boarding_start
        self._departure_not_before = departure_not_before
        self._porch_switch_waypoint = porch_switch_waypoint
        self._riders = tuple(scene[name] for name in TRAIN_PASSENGER_DUCKS)
        self._train = scene["train"]
        self._wagon_id = self._train.find_bodies(PASSENGER_WAGON)[0][0]
        train_data = self._train.data
        self._parked_center = train_data.body_com_pos_w.torch[0, self._wagon_id].clone()
        self._parked_rotation = train_data.body_link_pose_w.torch[0, self._wagon_id, 3:].clone()
        self._parked_since = None
        self._arrival_time = None
        self.departure_time_s: float | None = None
        self.switch_pressed = False
        self.cabin_choreography = None
        self._phase = ["boarding", "boarding"]
        self._boarded_at = [None, None]
        self._platform_at = [None, None]
        self._ramp_toe_at = [None, None]
        self._support_streak = [0, 0]
        self._maximum_berth_displacement = [0.0, 0.0]
        self._ride_samples = 0
        self._ride_supported = [0, 0]
        self._ride_upright = [0, 0]
        self._max_ride_offset = [(0.0, 0.0), (0.0, 0.0)]
        self._deck_loads = (0.0, 0.0)
        self._maximum_deck_loads = (0.0, 0.0)
        self._boardwalk = centerline()
        self._boardwalk_distances = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(self._boardwalk, axis=0), axis=1)))
        )
        self._boardwalk_progress = [0.0, 0.0]
        self._boardwalk_leader = None
        self._porch_hanging_at = None
        self._both_near_porch = False
        self._next_waypoint = [0, 0]
        self._walk_routes = self._station_walk_routes()
        self._contact_solver = sim.backend_manager.backend.solver.solver("robots")
        mj_model = self._contact_solver.mj_model
        labels = np.array([mj_model.geom(index).name.replace("/", "_") for index in range(mj_model.ngeom)])
        self._deck = np.char.find(labels, f"_Train_{PASSENGER_WAGON}_Contact_0") >= 0
        ankle = (np.char.find(labels, "ankle_") >= 0) | (np.char.find(labels, "sole_") >= 0)
        self._feet = [
            ankle & (np.char.find(labels, f"Microduck_{name.removeprefix('duck_')}_") >= 0)
            for name in TRAIN_PASSENGER_DUCKS
        ]
        if not self._deck.any() or not all(foot.any() for foot in self._feet):
            raise RuntimeError("The passenger take requires native contact shapes for the wooden deck and both ducks.")
        for name in TRAIN_PASSENGER_DUCKS:
            controller.set_command(name, (0.0, 0.0, 0.0))

    @property
    def arm_switch(self) -> bool:
        """Allow the Evergreen duck to push the switch after the ride."""
        return self._phase[1] == "switch"

    @property
    def near_porch(self) -> bool:
        """Cue the G1 only once both riders have joined the porch scene."""
        return self._both_near_porch

    def before_step(self, time: float, step: int) -> None:
        """Advance policy commands and operate only the parked wagon's brake."""
        if self._parked_center is not None:
            _apply_berth_wrench(self._train, self._wagon_id, self._parked_center, self._parked_rotation)
        if self.cabin_choreography is not None:
            self.cabin_choreography.update(time)
            return
        if step % 4 or time < self._boarding_start:
            return
        if all(phase in _STATION_WALK_PHASES for phase in self._phase):
            self._walk_village(time)
            return

        wagon = self._train.data.body_link_pose_w.torch[0, self._wagon_id]
        roots = torch.stack([rider.data.root_link_pos_w.torch[0] for rider in self._riders])
        offsets = quat_apply(quat_inv(wagon[3:]).expand(len(self._riders), -1), roots - wagon[:3])
        if step % 20 == 0:
            self._measure_station_and_deck(time, wagon, offsets)
        if all(phase == "riding" for phase in self._phase):
            return
        # The first duck can continue backing while its partner leaves the wagon.
        if "village" in self._phase:
            self._walk_village(time)
        inward = quat_apply(wagon[3:], wagon.new_tensor([-1.0, 0.0, 0.0]))[:2]
        inward_x, inward_y = inward.tolist()
        approach_yaw = math.atan2(inward_y, inward_x)
        for index, (name, rider, tangent) in enumerate(
            zip(TRAIN_PASSENGER_DUCKS, self._riders, _BOARDING_LANES, strict=True)
        ):
            phase = self._phase[index]
            if phase not in ("boarding", "backing_off"):
                continue
            unloading = phase == "backing_off"
            radial_target = TRAIN_RADIUS + (_BOARDING_OFFSET + 0.023 if unloading else -0.010)
            goal = wagon[:3] + quat_apply(wagon[3:], wagon.new_tensor([radial_target, tangent, PASSENGER_DECK_TOP]))
            dx, dy = (goal[:2] - roots[index, :2]).tolist()
            depth, lateral = dx * inward_x + dy * inward_y, -dx * inward_y + dy * inward_x
            error = math.remainder(approach_yaw - float(rider.data.heading_w.torch[0]), math.tau)
            forward = float(
                np.clip(2.75 * depth, -_STATION_REVERSE_SPEED if unloading else -0.07, 0.0 if unloading else 0.24)
            )
            if not unloading and depth > 0.0 and self._deck_loads[index] < 1.0:
                forward = max(0.085, forward)
            sideways = float(np.clip(3.6 * lateral, -0.095, 0.095))
            if unloading and abs(error) > 0.42:
                forward = 0.0
                sideways = 0.0
            self._controller.set_command(
                name,
                (
                    forward * math.cos(error) - sideways * math.sin(error),
                    forward * math.sin(error) + sideways * math.cos(error),
                    float(np.clip(1.65 * error, -0.50, 0.50)),
                ),
            )

    def _measure_station_and_deck(self, time: float, wagon: torch.Tensor, offsets: torch.Tensor) -> None:
        self._deck_loads = self._measure_live_deck_loads()
        self._maximum_deck_loads = tuple(map(max, self._maximum_deck_loads, self._deck_loads))
        positions = offsets.tolist()
        upright = [float(rider.data.projected_gravity_b.torch[0, 2]) < -0.85 for rider in self._riders]
        if self._parked_center is not None:
            center = self._train.data.body_com_pos_w.torch[0, self._wagon_id]
            drift = float(torch.linalg.vector_norm(center - self._parked_center))
            berth = int(self.departure_time_s is not None)
            self._maximum_berth_displacement[berth] = max(self._maximum_berth_displacement[berth], drift)
        if self.departure_time_s is None:
            half_width, half_length, _ = PASSENGER_DECK_HALF_SIZE
            for index, ((x, y, z), tangent) in enumerate(zip(positions, _BOARDING_LANES, strict=True)):
                radial_offset = abs(x - TRAIN_RADIUS)
                supported = upright[index] and z > PASSENGER_DECK_TOP + 0.075 and self._deck_loads[index] > 1.0
                centered = radial_offset < 0.045 and abs(y - tangent) < 0.068
                if supported and centered and self._phase[index] == "boarding":
                    self._phase[index] = "standing"
                    self._controller.set_command(TRAIN_PASSENGER_DUCKS[index], (0.0, 0.0, 0.0))
                if self._phase[index] == "standing":
                    # Once aboard, measure support within the deck's edges.
                    # The arrival lanes leave room for stepping onto the wagon.
                    safe_stance = radial_offset < half_width - 0.04 and abs(y) < half_length - 0.04
                    self._support_streak[index] = self._support_streak[index] + 1 if supported and safe_stance else 0
                    if self._support_streak[index] >= 4 and self._boarded_at[index] is None:
                        self._boarded_at[index] = time
            if time >= self._departure_not_before and min(self._support_streak) >= 4:
                self.departure_time_s = time
                self._phase[:] = ["riding", "riding"]
                self._parked_center = None
                self._parked_rotation = None
            return

        if self._arrival_time is None:
            self._ride_samples += 1
            for index, (x, y, _) in enumerate(positions):
                lateral_offset, tangent_offset = self._max_ride_offset[index]
                self._max_ride_offset[index] = (max(lateral_offset, abs(x - TRAIN_RADIUS)), max(tangent_offset, abs(y)))
                self._ride_supported[index] += self._deck_loads[index] > 1.0
                self._ride_upright[index] += upright[index]
            up = quat_apply(wagon[3:], wagon.new_tensor([0.0, 0.0, 1.0]))
            if not self._lap_train.is_berthed() or float(up[2]) < _BERTH_LEVEL_TOLERANCE:
                self._parked_since = None
                self._parked_center = None
                self._parked_rotation = None
                return
            if self._parked_since is None:
                self._parked_since = time
                self._parked_center = self._train.data.body_com_pos_w.torch[0, self._wagon_id].clone()
                self._parked_rotation = wagon[3:].clone()
            elif time - self._parked_since >= _STATION_SETTLE_SECONDS:
                self._arrival_time = time
                self._phase[:] = ["backing_off", "backing_off"]
            return

        for index, (x, _, z) in enumerate(positions):
            if (
                self._phase[index] == "backing_off"
                and x > TRAIN_RADIUS + 0.232
                and z > PASSENGER_DECK_TOP + 0.065
                and self._deck_loads[index] < 0.15
                and upright[index]
            ):
                self._platform_at[index] = time
                self._phase[index] = "village"

    def _measure_live_deck_loads(self) -> tuple[float, float]:
        import mujoco_warp
        import warp as wp

        solver = self._contact_solver
        data = solver.mjw_data
        count = int(data.nacon.numpy()[0])
        if count == 0:
            return 0.0, 0.0
        pairs = data.contact.geom.numpy()[:count]
        valid = (pairs >= 0).all(axis=1)
        geom_a, geom_b = np.maximum(pairs, 0).T
        loads = []
        for foot in self._feet:
            match = (self._deck[geom_a] & foot[geom_b]) | (foot[geom_a] & self._deck[geom_b])
            rows = np.flatnonzero(valid & match).astype(np.int32)
            load = 0.0
            if len(rows):
                with wp.ScopedDevice(solver.model.device):
                    force = wp.empty(len(rows), dtype=wp.spatial_vector)
                    mujoco_warp.contact_force(solver.mjw_model, data, wp.array(rows, dtype=int), True, force)
                load = float(np.abs(force.numpy()[:, 2]).sum())
            loads.append(load)
        return loads[0], loads[1]

    def _station_walk_routes(self) -> tuple:
        from _christmas_railway import track_xy

        x, y = TRAIN_CENTER[0], TRAIN_STATION_Y
        crossing_out, crossing_in = track_xy(_STATION_FOOT_CROSSING_ANGLE, np.array([0.40, -0.40]), mountain_route=True)
        turning_y = y - 0.005
        common = (
            tuple(crossing_out),
            tuple(crossing_in),
            tuple(self._boardwalk[-1]),
        )
        apron_y = station_ramp_landing()[1]

        def approach(lane: float) -> tuple:
            return ((lane, turning_y), (lane, _STATION_RAMP_UPPER_Y + 0.055), (lane, apron_y))

        button_x, button_y = self._porch_switch_waypoint
        return (
            (*approach(x - 0.12), *common, (-1.92, 1.54)),
            (*approach(x + 0.10), *common, (button_x, button_y - 0.105)),
        )

    @staticmethod
    def _walk_waypoint_reached(position: tuple[float, float], route: tuple, waypoint: int) -> bool:
        """Advance through supported corridors before a missed point forces a turn back."""
        target = route[waypoint]
        if waypoint in (3, 4):
            dx, dy = route[4][0] - route[3][0], route[4][1] - route[3][1]
            span = math.hypot(dx, dy)
            x, y = position[0] - target[0], position[1] - target[1]
            inward = (x * dx + y * dy) / span
            sideways = abs(x * dy - y * dx) / span
            if waypoint == 3:
                # Start the rail-normal gait once both feet fit on the outer apron.
                return inward >= -0.10 and sideways <= 0.14
            # The terminal plane is already on the inboard apron. Use the wider
            # corridor once the feet can leave the timber without returning to rail.
            if (inward >= 0.0 and sideways <= 0.24) or (inward >= 0.16 and sideways <= 0.32):
                return True
        elif waypoint == 2:
            # Finish the descent on the flat apron before turning across it.
            return (
                position[1] <= target[1] + 0.025
                and _STATION_APRON_X[0] + 0.045 <= position[0] <= _STATION_APRON_X[1] - 0.045
            )
        elif waypoint == 5:
            return False
        if waypoint in (0, 1, 3):
            tolerance = 0.035
        elif waypoint <= 4 or waypoint == len(route) - 1:
            tolerance = 0.057
        else:
            tolerance = 0.16
        return math.dist(position, target) < tolerance

    @staticmethod
    def _walk_guidance(position: tuple[float, float], route: tuple, waypoint: int, target: tuple) -> tuple:
        """Choose a short, supported lookahead on the ramp, apron, or crossing."""
        dx, dy = target[0] - position[0], target[1] - position[1]
        distance = math.hypot(dx, dy)
        if waypoint == 2:
            dy = max(target[1], position[1] - 0.24) - position[1]
        elif waypoint == 3:
            seam_x, seam_y, _ = station_ramp_landing()
            if position[0] > seam_x - 0.10:
                # Cross the flat apron westward before aiming toward the rails.
                dx, dy = seam_x - 0.13 - position[0], seam_y - position[1]
        elif waypoint == 4:
            start_x, start_y = route[waypoint - 1]
            segment_x, segment_y = target[0] - start_x, target[1] - start_y
            segment_length = math.hypot(segment_x, segment_y)
            tangent_x, tangent_y = segment_x / segment_length, segment_y / segment_length
            along = (position[0] - start_x) * tangent_x + (position[1] - start_y) * tangent_y
            lookahead = min(segment_length, max(0.0, along) + 0.22)
            dx = start_x + lookahead * tangent_x - position[0]
            dy = start_y + lookahead * tangent_y - position[1]
        return dx, dy, distance

    def _walk_village(self, time: float) -> None:
        from _christmas_choreography import _point_at, _project_path

        positions = [tuple(rider.data.root_link_pos_w.torch[0, :2].tolist()) for rider in self._riders]
        measured_progress = [None, None]
        for index, position in enumerate(positions):
            if self._next_waypoint[index] != 5:
                continue
            distance = _project_path(position, self._boardwalk, self._boardwalk_distances)
            measured_progress[index] = distance
            self._boardwalk_progress[index] = max(self._boardwalk_progress[index], distance)
            if distance >= self._boardwalk_distances[-1] - 0.075 and math.dist(position, self._boardwalk[-1]) < 0.14:
                self._next_waypoint[index] = 6
        walking_together = all(waypoint == 5 for waypoint in self._next_waypoint)
        waiting_duck = None
        if walking_together:
            if self._boardwalk_leader is None:
                self._boardwalk_leader = int(self._boardwalk_progress[1] > self._boardwalk_progress[0])
            leader = self._boardwalk_leader
            follower = 1 - leader
            headway = self._boardwalk_progress[leader] - self._boardwalk_progress[follower]
            if headway < 0.24 and math.dist(*positions) < 0.31:
                waiting_duck = follower
        self._both_near_porch = all(
            distance >= self._boardwalk_distances[-1] - 0.55 and math.dist(position, self._boardwalk[-1]) < 0.66
            for distance, position in zip(self._boardwalk_progress, positions, strict=True)
        )
        if self._porch_hanging_at is None and self.near_porch:
            self._porch_hanging_at = time
        for index, (name, rider, position, route) in enumerate(
            zip(TRAIN_PASSENGER_DUCKS, self._riders, positions, self._walk_routes, strict=True)
        ):
            phase = self._phase[index]
            if phase not in _STATION_WALK_PHASES or phase == "porch":
                continue
            if phase == "waiting_for_cranberry":
                ready_to_press = (
                    self._phase[0] == "porch"
                    and self._porch_hanging_at is not None
                    and time - self._porch_hanging_at >= _G1_HANGING_SECONDS
                )
                if ready_to_press:
                    self._phase[index] = "switch"
                self._controller.set_command(name, (0.0, 0.0, 0.0))
                continue
            if phase == "switch":
                if self.switch_pressed:
                    self._phase[index] = "leaving_switch"
                else:
                    self._approach_switch(name, rider, position)
                    continue
                phase = self._phase[index]
            if phase == "leaving_switch":
                # Back clear of the pad and wait on this side of the porch.
                # Cranberry crosses the doorway before Evergreen joins the cabin lane.
                if position[1] > SWITCH_CENTER[1] - 0.18:
                    heading_error = math.remainder(math.pi / 2 - float(rider.data.heading_w.torch[0]), math.tau)
                    self._controller.set_command(name, (-0.24, 0.0, float(np.clip(1.8 * heading_error, -0.60, 0.60))))
                    continue
                self._phase[index] = "porch"
                self._controller.set_command(name, (0.0, 0.0, 0.0))
                continue
            waypoint = self._next_waypoint[index]
            target = route[waypoint]
            if self._walk_waypoint_reached(position, route, waypoint):
                if waypoint == 2:
                    self._ramp_toe_at[index] = time
                waypoint += 1
                self._next_waypoint[index] = waypoint
                if waypoint == len(route):
                    self._phase[index] = "porch" if index == 0 else "waiting_for_cranberry"
                    self._controller.set_command(name, (0.0, 0.0, 0.0))
                    continue
                target = route[waypoint]
            boardwalk = waypoint == 5
            if boardwalk:
                distance_along_path = measured_progress[index]
                if distance_along_path is None:
                    distance_along_path = _project_path(position, self._boardwalk, self._boardwalk_distances)
                lookahead = 0.20 + min(0.12, 0.50 * distance_along_path)
                target = _point_at(
                    min(self._boardwalk_distances[-1], distance_along_path + lookahead),
                    self._boardwalk,
                    self._boardwalk_distances,
                )
            dx, dy, distance = self._walk_guidance(position, route, waypoint, target)
            crossing = waypoint == 4
            open_path = 4 < waypoint < len(route) - 1
            heading = math.atan2(dy, dx)
            # Continue walking backward from the deck to the safe turning
            # space on the platform before taking the ramp forward.
            reverse = waypoint == 0
            steering_yaw = heading + math.pi if reverse else heading
            error = math.remainder(steering_yaw - float(rider.data.heading_w.torch[0]), math.tau)
            neighbor_dx = positions[1 - index][0] - position[0]
            neighbor_dy = positions[1 - index][1] - position[1]
            ahead = neighbor_dx * math.cos(heading) + neighbor_dy * math.sin(heading)
            across = -neighbor_dx * math.sin(heading) + neighbor_dy * math.cos(heading)
            shared_lane = waypoint in (5, 6)
            following_distance = 0.23 if shared_lane else 0.20
            following_width = 0.135 if shared_lane else 0.10
            blocked = 0 < ahead < following_distance and abs(across) < following_width
            speed_limit = _STATION_REVERSE_SPEED if reverse else 0.36 if open_path else 0.30
            if waypoint == 2:
                speed_limit = 0.22
            # The longer timber ramps are shallow enough for a full stride.
            # Use it only while straight through the open flangeways.
            if crossing and abs(error) < 0.25:
                speed_limit = 0.38
            turn_gate = 0.48 if waypoint in (1, 2) else 0.55 if crossing else 0.85
            alignment = max(0.0, math.cos(error)) if open_path or abs(error) < turn_gate else 0.0
            speed = 0.0 if blocked else min(speed_limit, max(0.12, 3.2 * distance)) * alignment
            if boardwalk:
                speed = min(speed, 0.33 if self._boardwalk_progress[index] < 0.30 else 0.26)
                if index == waiting_duck or walking_together and index != self._boardwalk_leader and speed < 1.0e-4:
                    self._controller.set_command(name, (0.0, 0.0, 0.0))
                    continue
            yaw_limit = 0.88 if crossing else 0.78 if open_path else 0.68
            self._controller.set_command(
                name,
                (-speed if reverse else speed, 0.0, float(np.clip(2.0 * error, -yaw_limit, yaw_limit))),
            )
        if all(phase == "porch" for phase in self._phase):
            self._start_cabin_walk(time)

    def _approach_switch(self, name, rider, position: tuple[float, float]) -> None:
        button_x, button_y = self._porch_switch_waypoint
        # The beak reaches the cap ahead of the trunk. Keep the last steering
        # target ahead of the duck so the beak stays pointed into the switch face.
        forward_error = button_y + 0.025 - position[1]
        approach_heading = math.atan2(max(0.09, forward_error), button_x - position[0])
        heading_error = math.remainder(approach_heading - float(rider.data.heading_w.torch[0]), math.tau)
        speed = float(np.clip(2.5 * forward_error, 0.055, 0.155))
        forward = speed * max(0.0, math.cos(heading_error)) if abs(heading_error) < 0.48 else 0.0
        self._controller.set_command(name, (forward, 0.0, float(np.clip(2.3 * heading_error, -0.65, 0.65))))

    def _start_cabin_walk(self, time: float) -> None:
        from _christmas_choreography import ChristmasChoreography
        from _christmas_decor import (
            HOUSE_CENTER,
            HOUSE_ENTRY,
            PARADE_FIREPLACE_SEATS,
            WORLD_HOUSE_INNER_ENTRY,
            scenery_point,
        )

        self.cabin_choreography = ChristmasChoreography(
            self._controller,
            scenery_point(HOUSE_ENTRY),
            tuple(scenery_point(seat) for seat in PARADE_FIREPLACE_SEATS),
            WORLD_HOUSE_INNER_ENTRY,
            fireplace=scenery_point((HOUSE_CENTER[0], 5.75)),
            start_time=time,
            names=TRAIN_PASSENGER_DUCKS,
            seat_tolerance=0.11,
            single_file_entry=True,
        )
        self._phase[:] = ["cabin", "cabin"]

    def diagnostics(self) -> dict:
        """Report contact loads, route handoffs, and actual cabin seating progress."""
        return {
            "released": self._arrival_time is not None,
            "release_time_s": self._arrival_time,
            "departure_time_s": self.departure_time_s,
            "platform_count": sum(time is not None for time in self._platform_at),
            "boarded_count": sum(time is not None for time in self._boarded_at),
            "boarded_at_s": dict(zip(TRAIN_PASSENGER_DUCKS, self._boarded_at, strict=True)),
            "platform_at_s": dict(zip(TRAIN_PASSENGER_DUCKS, self._platform_at, strict=True)),
            "station_ramp_toe_at_s": dict(zip(TRAIN_PASSENGER_DUCKS, self._ramp_toe_at, strict=True)),
            "station_reverse_speed_limit_m_s": _STATION_REVERSE_SPEED,
            "passenger_positions_w": {
                name: rider.data.root_link_pos_w.torch[0].tolist()
                for name, rider in zip(TRAIN_PASSENGER_DUCKS, self._riders, strict=True)
            },
            "phase_by_name": dict(zip(TRAIN_PASSENGER_DUCKS, self._phase, strict=True)),
            "peak_restraint_n": [0.0, 0.0],
            "peak_boarding_wagon_displacement_mm": 1000.0 * self._maximum_berth_displacement[0],
            "peak_unloading_wagon_displacement_mm": 1000.0 * self._maximum_berth_displacement[1],
            "native_deck_load_n": dict(zip(TRAIN_PASSENGER_DUCKS, self._deck_loads, strict=True)),
            "peak_native_deck_load_n": dict(zip(TRAIN_PASSENGER_DUCKS, self._maximum_deck_loads, strict=True)),
            "ride_samples": self._ride_samples,
            "ride_supported_samples": dict(zip(TRAIN_PASSENGER_DUCKS, self._ride_supported, strict=True)),
            "ride_upright_samples": dict(zip(TRAIN_PASSENGER_DUCKS, self._ride_upright, strict=True)),
            "ride_max_offset_xy_m": dict(zip(TRAIN_PASSENGER_DUCKS, self._max_ride_offset, strict=True)),
            "walk_waypoint_by_name": dict(zip(TRAIN_PASSENGER_DUCKS, self._next_waypoint, strict=True)),
            "switch_armed": self.arm_switch,
            "switch_pressed": self.switch_pressed,
            "boardwalk_progress_m": dict(zip(TRAIN_PASSENGER_DUCKS, self._boardwalk_progress, strict=True)),
            "hanging_cue_time_s": self._porch_hanging_at,
            "cabin_choreography": None if self.cabin_choreography is None else self.cabin_choreography.diagnostics(),
        }
