# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lay out and film the combined holiday village sequence."""

from __future__ import annotations

import math

import numpy as np
import torch

CABIN_DUCKS = ("duck_8", "duck_9")
CABIN_START_SECONDS = 68.0
PARADE_DOOR_START = 0.65
HILL_RELEASE_SECONDS = 13.5
PARADE_TRAIN_START_SECONDS = 15.25
PARADE_DURATION_SECONDS = 94.0


def parade_duck_poses(entry_x: float, tow_poses: tuple[tuple[float, float, float], ...]):
    """Stage two porch walkers separately from the eight harnessed ducks."""
    return (*tow_poses, (entry_x, 1.65, math.pi / 2), (entry_x + 0.045, 1.23, math.pi / 2))


def create_hill_toboggan_cfg(*, supporting_cast: bool = False):
    """Stage a lightweight gift toboggan along the measured snowy grade."""
    from _christmas_sleigh import TOBOGGAN_PRIM, create_sleigh_cfg

    if supporting_cast:
        from _christmas_toboggan_course import toboggan_start_pose

        position, orientation = toboggan_start_pose()
        return create_sleigh_cfg(
            name=TOBOGGAN_PRIM,
            position=position,
            orientation=orientation,
            scale=0.92,
            riders="village_visitors",
            downhill_underframe=True,
        )

    from _christmas_decor import hill_support_height
    from _christmas_hill import HILL_BASE_DEPTH, HILL_SURFACE_DEPTH

    x, y = -3.21, 0.86
    slope = (hill_support_height(x + 0.04, y) - hill_support_height(x - 0.04, y)) / 0.08
    pitch = 0.5 * math.atan(slope)
    yaw = -math.pi / 4
    orientation = (
        math.cos(yaw) * math.sin(pitch),
        math.sin(yaw) * math.sin(pitch),
        math.sin(yaw) * math.cos(pitch),
        math.cos(yaw) * math.cos(pitch),
    )
    z = hill_support_height(x, y) + HILL_BASE_DEPTH + HILL_SURFACE_DEPTH + 0.021
    return create_sleigh_cfg(
        name=TOBOGGAN_PRIM,
        position=(x, y, z),
        orientation=orientation,
        scale=0.92,
        riders="ducks",
    )


class HillDispatch:
    """Hold a physically supported toboggan on a spring line until release."""

    def __init__(self, scene, *, course: bool = False, rigid_solver=None):
        self._sled = scene["toboggan"]
        self._home = self._sled.data.root_com_pos_w.torch[0, :2].clone()
        self._start = self._sled.data.root_link_pos_w.torch[0].clone()
        self._hold_force = torch.zeros((1, 1, 3), device=self._sled.device)
        self._course = course
        self._release_time = HILL_RELEASE_SECONDS
        self._released = False
        self._berm = {name: snow for name, snow in scene.deformable_objects.items() if name.startswith("snow_berm_")}
        self._resting_berm = {}
        self._course_finished_at = None
        self._time = 0.0
        self._rigid_solver = rigid_solver
        if course:
            from _christmas_toboggan_course import COURSE_RELEASE_SECONDS, COURSE_ROOT

            self._release_time = COURSE_RELEASE_SECONDS
            self._berm = {name: snow for name, snow in scene.deformable_objects.items() if name == "snow_course_finish"}
            if rigid_solver is not None:
                model = rigid_solver.mj_model
                names = [model.geom(index).name for index in range(model.ngeom)]
                self._runner_shapes = np.array(["HillToboggan/" in name and "Runner" in name for name in names])
                self._course_shapes = np.array([f"{COURSE_ROOT}/" in name and "/Bed" in name for name in names])

    def before_step(self, time: float) -> None:
        """Pay out the uphill tether by clearing its force at release."""
        self._time = time
        if time >= self._release_time and not self._released:
            self._resting_berm = {name: snow.data.particle_pos_w.torch.clone() for name, snow in self._berm.items()}
            self._released = True
        if self._released:
            self._hold_force.zero_()
        else:
            extension = self._sled.data.root_com_pos_w.torch[0, :2] - self._home
            speed = self._sled.data.root_com_lin_vel_w.torch[0, :2]
            pull = (340.0 * extension + 8.0 * speed).clamp(-15.0, 15.0)
            self._hold_force[0, 0, :2] = -pull
        self._sled.instantaneous_wrench_composer.add_forces_and_torques_index(forces=self._hold_force, is_global=True)

    def diagnostics(self):
        """Report physical downhill travel and the current hold-line load."""
        pose = self._sled.data.root_link_pos_w.torch[0]
        rotation = self._sled.data.root_link_quat_w.torch[0]
        velocity = self._sled.data.root_com_lin_vel_w.torch[0]
        berm_deformation = {}
        for name, reference in self._resting_berm.items():
            delta = self._berm[name].data.particle_pos_w.torch - reference
            distance = torch.linalg.vector_norm(delta, dim=-1)
            berm_deformation[name] = {
                "particles_displaced_over_15mm": int(torch.count_nonzero(distance >= 0.015).item()),
                "maximum_displacement_m": float(distance.max().item()),
            }
        report = {
            "released": self._released,
            "position_w": pose.tolist(),
            "orientation_xyzw_w": rotation.tolist(),
            "com_linear_velocity_m_s": velocity.tolist(),
            "downhill_travel_m": float(pose[0] - self._start[0]),
            "hold_force_x_n": float(self._hold_force[0, 0, 0]),
            "berm_deformation": berm_deformation,
        }
        if self._course:
            from _christmas_toboggan_course import COURSE_LENGTH, course_progress

            arc, lateral = course_progress(report["position_w"])
            speed = math.hypot(*report["com_linear_velocity_m_s"])
            x, y, _, _ = report["orientation_xyzw_w"]
            if self._course_finished_at is None and arc > COURSE_LENGTH - 1.64 and abs(lateral) < 0.30 and speed < 0.15:
                self._course_finished_at = self._time
            report["course"] = {
                "route_length_m": COURSE_LENGTH,
                "arc_metres": arc,
                "lateral_metres": lateral,
                "up_dot_world_z": 1.0 - 2.0 * (x * x + y * y),
                "released_at_s": self._release_time if self._released else None,
                "finished_at_s": self._course_finished_at,
                "downhill_duration_s": (
                    self._course_finished_at - self._release_time if self._course_finished_at is not None else None
                ),
            }
            if self._rigid_solver is not None:
                import mujoco_warp
                import warp as wp

                data = self._rigid_solver.mjw_data
                count = int(data.nacon.numpy()[0])
                pair = data.contact.geom.numpy()[:count]
                rows = np.flatnonzero(
                    (pair >= 0).all(axis=1)
                    & self._runner_shapes[pair].any(axis=1)
                    & self._course_shapes[pair].any(axis=1)
                )
                if len(rows):
                    with wp.ScopedDevice(self._rigid_solver.model.device):
                        indices = wp.array(rows.astype(np.int32), dtype=wp.int32)
                        forces = wp.empty(len(rows), dtype=wp.spatial_vector)
                        mujoco_warp.contact_force(self._rigid_solver.mjw_model, data, indices, False, forces)
                    normal_load = forces.numpy()[:, 0]
                else:
                    normal_load = np.zeros(0)
                report["course"]["runner_course_contacts"] = int(np.count_nonzero(normal_load > 0.05))
                report["course"]["runner_normal_load_n"] = float(normal_load.sum())
        return report
