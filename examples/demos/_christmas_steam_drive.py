# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Author and drive the locomotive's physical slider-crank mechanisms."""

from __future__ import annotations

import math

import numpy as np
import warp as wp
from _christmas_historic_steam import (
    DRIVING_AXLE_JOINT,
    HISTORIC_CRANK_RADIUS,
    HISTORIC_MAIN_ROD_LENGTH,
    HISTORIC_PISTON_RADIUS,
)

_CRANK_RADIUS = 0.018
_CONNECTING_ROD_LENGTH = 0.076
_PISTON_AREA = math.pi * 0.014**2
_BOILER_GAUGE_PRESSURE = 80_000.0
_REGULATED_CYLINDER_PRESSURE = 30_000.0
_BOILER_CAPACITY = 8.0
_BURNER_POWER = 4.5
_MAX_PLOW_LEVERAGE_GAIN = 8.0
_HISTORIC_AXLE_MAX_TORQUE = 0.672
_HISTORIC_GOVERNOR_GAIN = 0.1755
_PHASE_OFFSETS = (0.0, math.pi / 2.0)
PISTON_FORCE_LIMIT = _BOILER_GAUGE_PRESSURE * _PISTON_AREA
HISTORIC_PISTON_FORCE_LIMIT = _BOILER_GAUGE_PRESSURE * math.pi * HISTORIC_PISTON_RADIUS**2
PISTON_JOINT_NAMES = ("engine_inner_piston", "engine_outer_piston")
AUXILIARY_PISTON_JOINT_NAME = "engine_inner_aux_piston"
CRANK_JOINT_NAMES = ("engine_wheel_inner_front_spin", "engine_wheel_outer_front_spin")


def spawn_slider_crank(
    stage,
    train_path,
    carriage,
    wheel,
    carriage_pos,
    carriage_rot,
    wheel_pos,
    wheel_rot,
    side,
    palette,
    *,
    auxiliary=False,
):
    """Mount a valve-driven crosshead and a closed connecting rod on one wheel."""
    from _christmas_train import _body, _shape, _train_joint
    from scipy.spatial.transform import Rotation

    from pxr import Gf, Sdf, UsdPhysics

    side_index = 0 if side == "inner" else 1
    phase = math.pi / 2.0 if auxiliary else _PHASE_OFFSETS[side_index]
    axial = 0.024 if auxiliary or side == "outer" else -0.024
    pin_y = _CRANK_RADIUS * math.cos(phase)
    pin_z = _CRANK_RADIUS * math.sin(phase)
    forward = math.sqrt(_CONNECTING_ROD_LENGTH**2 - pin_z**2)
    pin = np.asarray((axial, pin_y, pin_z))
    crosshead_local = np.asarray((axial, pin_y + forward, 0.0))
    crosshead_pos = wheel_pos + wheel_rot.apply(crosshead_local)
    rod_rot = Rotation.from_rotvec((math.atan2(-pin_z, forward), 0.0, 0.0))
    prefix = f"{train_path}/engine_{side}{'_aux' if auxiliary else ''}"
    piston_joint = AUXILIARY_PISTON_JOINT_NAME if auxiliary else PISTON_JOINT_NAMES[side_index]

    crosshead = _body(
        stage,
        f"{prefix}_crosshead",
        0.008,
        (0.0, 0.018, 0.0),
        (3.0e-6, 1.0e-6, 3.0e-6),
        position=crosshead_pos,
        orientation=wheel_rot.as_quat(),
    )
    _train_joint(
        stage,
        f"{train_path}/{piston_joint}",
        carriage,
        crosshead,
        parent_anchor=carriage_rot.inv().apply(crosshead_pos - carriage_pos),
        orientation=(carriage_rot.inv() * wheel_rot).as_quat(),
        axis="Y",
        slide=True,
        limits=(-0.042, 0.042),
    )
    rod = _body(
        stage,
        f"{prefix}_connecting_rod",
        0.007,
        (0.0, _CONNECTING_ROD_LENGTH / 2.0, 0.0),
        (3.5e-6, 1.0e-6, 3.5e-6),
        position=wheel_pos + wheel_rot.apply(pin),
        orientation=(wheel_rot * rod_rot).as_quat(),
    )
    _train_joint(stage, f"{prefix}_crank_pin", wheel, rod, parent_anchor=pin, orientation=rod_rot.as_quat(), axis="X")

    # MuJoCo reads the point on the rod and derives the opposing anchor from
    # the coincident crosshead in the authored reset. Both ends carry reaction forces.
    wrist = UsdPhysics.SphericalJoint.Define(stage, f"{prefix}_wrist_pin")
    wrist.CreateBody0Rel().SetTargets([rod.GetPath()])
    wrist.CreateBody1Rel().SetTargets([crosshead.GetPath()])
    wrist.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, _CONNECTING_ROD_LENGTH, 0.0))
    wrist.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
    wrist.CreateExcludeFromArticulationAttr().Set(True)
    wrist.CreateCollisionEnabledAttr().Set(False)
    wrist.GetPrim().AddAppliedSchema("MjcEqualityConnectAPI")
    wrist.GetPrim().CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.009, 1.0])
    wrist.GetPrim().CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set([0.97, 0.99, 0.001, 0.5, 2.0])

    shell_pos = wheel_pos + wheel_rot.apply((axial, _CONNECTING_ROD_LENGTH + 0.041, 0.0))
    shell_center = carriage_rot.inv().apply(shell_pos - carriage_pos)
    shell_orientation = (carriage_rot.inv() * wheel_rot).as_quat()
    shell_name = "AuxiliarySteamCylinder" if auxiliary else f"{side.title()}SteamCylinder"
    shell_path = f"{carriage.GetPath()}/{shell_name}"
    _shape(
        stage,
        shell_path,
        "cylinder",
        shell_center,
        (0.017, 0.054),
        palette["Charcoal"],
        axis="Y",
        orientation=shell_orientation,
    )
    for sign, name in ((-1.0, "Rear"), (1.0, "Front")):
        cap_center = shell_center + (carriage_rot.inv() * wheel_rot).apply((0.0, sign * 0.025, 0.0))
        _shape(
            stage,
            f"{shell_path}{name}Cap",
            "cylinder",
            cap_center,
            (0.0185, 0.006),
            palette["Gold"],
            axis="Y",
            orientation=shell_orientation,
        )
    _shape(
        stage,
        f"{crosshead.GetPath()}/PistonRod",
        "cylinder",
        (0.0, 0.026, 0.0),
        (0.005, 0.052),
        palette["Silver"],
        axis="Y",
    )
    _shape(stage, f"{crosshead.GetPath()}/Crosshead", "box", (0.0, 0.0, 0.0), (0.021, 0.018, 0.015), palette["Gold"])
    _shape(
        stage,
        f"{rod.GetPath()}/Rod",
        "box",
        (0.0, _CONNECTING_ROD_LENGTH / 2.0, 0.0),
        (0.010, _CONNECTING_ROD_LENGTH, 0.012),
        palette["Silver"],
    )
    pin_name = "AuxiliaryCrankPin" if auxiliary else "CrankPin"
    _shape(stage, f"{wheel.GetPath()}/{pin_name}", "cylinder", pin, (0.010, 0.016), palette["Gold"], axis="X")


def couple_rear_wheel(stage, train_path, side: str) -> None:
    """Constrain a passive rear wheel to its driven same-side front wheel."""
    from pxr import Sdf

    rear = stage.GetPrimAtPath(f"{train_path}/engine_wheel_{side}_back_spin")
    rear.AddAppliedSchema("NewtonMimicAPI")
    rear.CreateRelationship("newton:mimicJoint").SetTargets([Sdf.Path(f"{train_path}/engine_wheel_{side}_front_spin")])
    rear.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Double).Set(1.0)


@wp.kernel(enable_backward=False)
def _meter_cylinder_steam(
    positions: wp.array2d(dtype=float),
    velocities: wp.array2d(dtype=float),
    speed_targets: wp.array2d(dtype=float),
    piston_ids: wp.array(dtype=int),
    shaft_ids: wp.array(dtype=int),
    phase_offsets: wp.array(dtype=float),
    historic_axle: bool,
    reserve_envelope: float,
    reset: bool,
    burner_work: float,
    maximum_torque: float,
    governor_gain: float,
    crank_radius: float,
    rod_length: float,
    piston_area: float,
    last_piston: wp.array2d(dtype=float),
    force: wp.array2d(dtype=float),
    plow_reserve: wp.array2d(dtype=float),
    crank_angle: wp.array2d(dtype=float),
    exhaust: wp.array2d(dtype=float),
    energy: wp.array(dtype=float),
    total_work: wp.array(dtype=float),
):
    env = wp.tid()
    cylinders = piston_ids.shape[0]
    net_speed = float(0.0)
    target = float(0.0)
    for shaft in range(shaft_ids.shape[0]):
        net_speed -= velocities[env, shaft_ids[shaft]]
        target -= speed_targets[env, shaft]
    target /= float(shaft_ids.shape[0])
    speed_ratio = net_speed / float(shaft_ids.shape[0]) / wp.max(target, 0.01)
    reserve = float(0.0)
    if target > 3.0:
        reserve = reserve_envelope * wp.clamp((0.65 - speed_ratio) / 0.45, 0.0, 1.0)

    # Positive stroke work draws down the boiler. Braking cannot recharge it.
    work = float(0.0)
    leverage = float(0.0)
    valve_demands = wp.vec3()
    levers = wp.vec3()
    for cylinder in range(cylinders):
        piston = positions[env, piston_ids[cylinder]]
        if not reset:
            work += wp.max(force[env, cylinder] * (piston - last_piston[env, cylinder]), 0.0)
        last_piston[env, cylinder] = piston

        # The quartered historic axle serves both cylinders. The auxiliary
        # cylinder on the independent-axle engine shares the inner shaft.
        shaft = int(0)
        if not historic_axle:
            shaft = cylinder % 2
        angle = positions[env, shaft_ids[shaft]] + phase_offsets[cylinder]
        crank_angle[env, cylinder] = angle
        sine, cosine = wp.sin(angle), wp.cos(angle)
        forward = wp.sqrt(rod_length * rod_length - (crank_radius * sine) * (crank_radius * sine))
        lever = -crank_radius * sine * (1.0 + crank_radius * cosine / forward)
        levers[cylinder] = lever

        shaft_speed = velocities[env, shaft_ids[shaft]]
        demand = (speed_targets[env, shaft] - shaft_speed) * governor_gain
        valve_reserve = float(0.0)
        if demand < 0.0:
            valve_reserve = reserve
        plow_reserve[env, cylinder] = valve_reserve
        reserve_gain = 1.0 + valve_reserve
        demand = wp.clamp(demand * reserve_gain, -maximum_torque * reserve_gain, maximum_torque)
        if cylinder == 2:
            demand *= valve_reserve
            leverage += lever * lever * valve_reserve
        else:
            leverage += lever * lever
        valve_demands[cylinder] = demand
        exhaust[env, cylinder] = (
            wp.exp(-6.0 * sine * sine)
            * wp.clamp(wp.abs(shaft_speed) / 8.0, 0.0, 1.0)
            * wp.clamp(wp.abs(demand) / maximum_torque, 0.0, 1.0)
        )

    if reset:
        energy[env] = _BOILER_CAPACITY
        total_work[env] = 0.0
    total_work[env] += work
    energy[env] = wp.clamp(energy[env] + burner_work - work, 0.0, _BOILER_CAPACITY)
    base_force_limit = (_REGULATED_CYLINDER_PRESSURE * piston_area / _BOILER_CAPACITY) * energy[env]
    pressure_ratio = _BOILER_GAUGE_PRESSURE / _REGULATED_CYLINDER_PRESSURE - 1.0
    radius_squared = crank_radius * crank_radius
    leverage_gain = wp.max(radius_squared / wp.max(leverage, radius_squared / _MAX_PLOW_LEVERAGE_GAIN), 1.0)
    for cylinder in range(cylinders):
        valve_reserve = plow_reserve[env, cylinder]
        distribution = valve_demands[cylinder] * levers[cylinder]
        if historic_axle:
            distribution /= leverage
        else:
            distribution *= (2.0 / radius_squared) * (1.0 + (leverage_gain - 1.0) * valve_reserve)
        force_limit = base_force_limit * (1.0 + pressure_ratio * valve_reserve)
        force[env, cylinder] = wp.clamp(distribution, -force_limit, force_limit)


class SteamCylinderDrive:
    """Meter a reduced boiler energy store into the prismatic piston joints."""

    def __init__(
        self,
        train,
        max_wheel_torque: float,
        wheel_damping: float,
        *,
        plow_reserve: bool = False,
        loaded_route_reserve: bool = False,
    ):
        self._train = train
        self._historic_axle = DRIVING_AXLE_JOINT in train.joint_names
        self._auxiliary = AUXILIARY_PISTON_JOINT_NAME in train.joint_names
        piston_joints = (*PISTON_JOINT_NAMES, AUXILIARY_PISTON_JOINT_NAME) if self._auxiliary else PISTON_JOINT_NAMES
        self._piston_ids, _ = train.find_joints(piston_joints, preserve_order=True)
        crank_joints = (DRIVING_AXLE_JOINT,) if self._historic_axle else CRANK_JOINT_NAMES
        self._crank_ids, _ = train.find_joints(crank_joints, preserve_order=True)
        self._reserve_enabled = plow_reserve
        self._loaded_route_reserve = loaded_route_reserve
        piston = train.data.joint_pos.torch[:, self._piston_ids]
        device = train.data.joint_pos.warp.device
        offsets = (*_PHASE_OFFSETS, math.pi / 2.0) if self._auxiliary else _PHASE_OFFSETS
        self._piston_indices = wp.array(self._piston_ids, dtype=int, device=device)
        self._shaft_indices = wp.array(self._crank_ids, dtype=int, device=device)
        self._phase_offsets = wp.array(offsets, dtype=float, device=device)
        self._last_piston = wp.from_torch(piston)
        self._force = wp.zeros_like(self._last_piston)
        self._plow_reserve = wp.zeros_like(self._last_piston)
        self._crank_angle = wp.zeros_like(self._last_piston)
        self._exhaust_intensity = wp.zeros_like(self._last_piston)
        self.exhaust_intensity = wp.to_torch(self._exhaust_intensity)
        self._energy = wp.full(piston.shape[0], _BOILER_CAPACITY, dtype=float, device=device)
        self._work = wp.zeros_like(self._energy)
        self._time = 0.0
        self._max_torque = _HISTORIC_AXLE_MAX_TORQUE if self._historic_axle else 2.0 * max_wheel_torque
        self._governor_gain = _HISTORIC_GOVERNOR_GAIN if self._historic_axle else 2.0 * wheel_damping
        self._crank_radius = HISTORIC_CRANK_RADIUS if self._historic_axle else _CRANK_RADIUS
        self._rod_length = HISTORIC_MAIN_ROD_LENGTH if self._historic_axle else _CONNECTING_ROD_LENGTH
        self._piston_area = math.pi * HISTORIC_PISTON_RADIUS**2 if self._historic_axle else _PISTON_AREA

    def update(self, time: float, wheel_speed_target, *, route_angle: float = 0.0) -> None:
        """Time opposing cylinder pressures from the measured shaft and governor demand."""
        envelope = 0.0
        if self._reserve_enabled:
            start, rise, end, fall = (0.07, 0.10, 1.30, 0.17) if self._historic_axle else (0.65, 0.13, 2.14, 0.19)
            envelope = min(max((route_angle - start) / rise, 0.0), 1.0) * min(max((end - route_angle) / fall, 0.0), 1.0)
            envelope = envelope**2 * (3.0 - 2.0 * envelope)
            if self._historic_axle and self._loaded_route_reserve:
                # Admit extra steam when loaded wheels fall behind the travelling setpoint.
                envelope = max(envelope, 0.38)
        burner_power = 7.0 if self._historic_axle else _BURNER_POWER
        wp.launch(
            _meter_cylinder_steam,
            dim=self._energy.shape[0],
            inputs=[
                self._train.data.joint_pos.warp,
                self._train.data.joint_vel.warp,
                wp.from_torch(wheel_speed_target),
                self._piston_indices,
                self._shaft_indices,
                self._phase_offsets,
                self._historic_axle,
                envelope,
                time < self._time,
                burner_power * max(0.0, time - self._time),
                self._max_torque,
                self._governor_gain,
                self._crank_radius,
                self._rod_length,
                self._piston_area,
                self._last_piston,
                self._force,
                self._plow_reserve,
                self._crank_angle,
                self._exhaust_intensity,
                self._energy,
                self._work,
            ],
            device=self._energy.device,
        )
        self._time = time
        self._train.actuators.target_command.set_effort_index(value=self._force, joint_ids=self._piston_indices)

    def diagnostics(self) -> dict:
        """Return measured motion and reduced boiler state at capture cadence."""
        piston = self._train.data.joint_pos.torch[0, self._piston_ids]
        return {
            "boiler_pressure_pa": float(self._energy.numpy()[0] * (_BOILER_GAUGE_PRESSURE / _BOILER_CAPACITY)),
            "piston_force_n": self._force.numpy()[0].tolist(),
            "piston_displacement_m": piston.tolist(),
            "crank_angle_rad": self._crank_angle.numpy()[0].tolist(),
            "exhaust_intensity": self.exhaust_intensity[0].tolist(),
            "plow_reserve_fraction": self._plow_reserve.numpy()[0].tolist(),
            "positive_cylinder_work_j": float(self._work.numpy()[0]),
        }
