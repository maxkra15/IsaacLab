# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Continuous camera and live mechanical views for the Christmas village."""

from __future__ import annotations

import math
from builtins import ExceptionGroup
from contextlib import ExitStack

import numpy as np
from _christmas_historic_steam import (
    _AXLE_Z,
    _CYLINDER_LENGTH,
    _CYLINDER_SIDE,
    _CYLINDER_Y,
    DRIVING_AXLE_HALF_BASE,
)
from _christmas_parade_camera import ParadeCamera, _ease, _follow_weight
from _christmas_railway import TRACK_HALF_GAUGE, TRACK_RADIUS, track_azimuth, track_distance
from _christmas_railway_camera import complete_lap_shot_curve
from _christmas_toboggan_course import COURSE_LENGTH, COURSE_RELEASE_SECONDS, course_camera_view, course_progress
from _christmas_train import TRAIN_CENTER, TRAIN_STATION_Y
from _christmas_wheel_section import WheelSection
from scipy.spatial.transform import Rotation

_MARKER_ROOT = "/World/ChristmasWheelContactView"
_MARKER_PATHS = tuple(f"{_MARKER_ROOT}/{kind}{index}" for kind in ("Tread", "Flange") for index in range(3))
_BOARDING_VIEW = np.array(((0.91, 0.065, 0.845), (1.153, -0.655, 0.269)))
_PORCH_VIEW = np.array(((-0.90, 0.52, 0.66), (-1.66, 1.69, 0.45)))
_HANGING_VIEW = np.array(((-0.64, 0.27, 0.81), (-1.93, 1.62, 0.60)))
_PAD_VIEW = np.array(((-0.98, 1.10, 0.48), (-1.59, 1.72, 0.25)))
_VILLAGE_VIEW = np.array(((0.03, -0.30, 1.65), (-1.43, 1.67, 0.73)))
_HEARTH_VIEW = np.array(((-0.96, 2.45, 0.59), (-1.71, 3.30, 0.29)))
_TOW_CAMERA_EXIT = 9.85
_COURSE_CAMERA_ENTRY = 9.38
_STATION_CAMERA_ENTRY = 21.60
_STATION_CAMERA_SETTLED = 24.36


def author_wheel_contact_markers(stage) -> None:
    """Author render-only dots for native tread and flange contacts."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    UsdGeom.Xform.Define(stage, _MARKER_ROOT)
    for kind, color in (("Tread", (0.12, 0.77, 0.66)), ("Flange", (1.0, 0.48, 0.11))):
        material = UsdShade.Material.Define(stage, f"{_MARKER_ROOT}/Looks/{kind}")
        shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        for path in _MARKER_PATHS:
            if f"/{kind}" in path:
                sphere = UsdGeom.Sphere.Define(stage, path)
                sphere.CreateRadiusAttr(1.0)
                sphere.AddScaleOp().Set(Gf.Vec3f(0.00001))
                UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)


class WheelRailContacts:
    """Read loaded wheel contacts from MJWarp in world and axle coordinates."""

    def __init__(self, sim, train):
        self._solver = sim.backend_manager.backend.solver.solver("robots")
        model = self._solver.mj_model
        self._labels = [model.geom(index).name for index in range(model.ngeom)]
        self._rail = np.array(["Rail/Segment_" in label for label in self._labels])
        self._tyre = np.array(
            ["engine_axle_" in label and ("Tyre" in label or "WheelFlange" in label) for label in self._labels]
        )
        self._train = train
        self._axles = {}
        for end in ("front", "back"):
            ids, _ = train.find_bodies(f"engine_axle_{end}")
            self._axles[end] = ids[0]
        if not self._rail.any() or not self._tyre.any():
            raise RuntimeError("The mechanical view needs native locomotive tyre and rail-head collision geometry.")

    def sample(self) -> list[dict]:
        """Report actual native contact points with positive normal load."""
        import mujoco_warp
        import warp as wp

        data = self._solver.mjw_data
        count = int(data.nacon.numpy()[0])
        if not count:
            return []
        geometries = data.contact.geom.numpy()[:count]
        sides = self._tyre[geometries]
        candidates = (geometries >= 0).all(axis=1) & sides.any(axis=1) & self._rail[geometries].any(axis=1)
        rows = np.flatnonzero(candidates).astype(np.int32)
        if not rows.size:
            return []
        with wp.ScopedDevice(self._solver.model.device):
            indices = wp.array(rows, dtype=wp.int32)
            values = wp.empty(len(rows), dtype=wp.spatial_vector)
            mujoco_warp.contact_force(self._solver.mjw_model, data, indices, False, values)
        points = data.contact.pos.numpy()[rows]
        forces = values.numpy()[:, 0]
        poses = {end: self._train.data.body_link_pose_w.torch[0, index].tolist() for end, index in self._axles.items()}
        contacts = []
        for row, point, force in zip(rows, points, forces, strict=True):
            if force <= 0.10:
                continue
            index = geometries[row, np.argmax(sides[row])]
            label = self._labels[index]
            end = "front" if "axle_front" in label else "back"
            pose = poses[end]
            local = Rotation.from_quat(pose[3:]).inv().apply(point - pose[:3])
            contacts.append(
                {
                    "axle": end,
                    "side": "inner" if "Inner" in label else "outer",
                    "flange": "Flange" in label,
                    "position_w": point.tolist(),
                    "lateral_m": float(local[0]),
                    "rolling_radius_m": float(np.linalg.norm(local[1:])),
                    "normal_load_n": float(force),
                }
            )
        return contacts


class MechanicalView:
    """Animate the cylinder shell and illuminate only measured contact positions."""

    def __init__(self, sim, train_path):
        from isaaclab_visualizers.newton import NewtonRTXVisualizer

        self._resources = ExitStack()
        self._renderers = tuple(
            dict.fromkeys(
                renderer
                for viewer in sim.visualizers
                if isinstance(viewer, NewtonRTXVisualizer)
                for renderer in viewer._renderers
            )
        )
        self._bindings = {}
        self._matrix = np.repeat(np.eye(4, dtype=np.float64)[None], len(_MARKER_PATHS) + 1, axis=0)
        self._matrix[1:, :3, :3] *= 0.00001
        self._paths = (
            f"{train_path}/engine/InnerSteamCylinder/Outboard",
            *_MARKER_PATHS,
        )
        self._dirty = {renderer: True for renderer in self._renderers}
        for renderer in self._renderers:
            renderer.geometry_callbacks[self] = self._publish

    def update(self, amount: float, weight: float, contacts: list[dict]) -> None:
        """Sweep the near casing toward its front face while the mechanism runs."""
        matrix = np.repeat(np.eye(4, dtype=np.float64)[None], len(self._matrix), axis=0)
        # Keep the visible front edge fixed during the reveal.
        front_y = _CYLINDER_Y + _CYLINDER_LENGTH / 2
        matrix[0, 1, 1] = 1.0 - 0.998 * amount
        matrix[0, 3, 1] = front_y * (1.0 - matrix[0, 1, 1])
        matrix[1:, :3, :3] *= 0.00001
        for group, flange in enumerate((False, True)):
            selected = sorted(
                (point for point in contacts if point["side"] == "inner" and point["flange"] == flange),
                key=lambda point: (point["axle"] == "front", point["normal_load_n"]),
                reverse=True,
            )
            for index, point in enumerate(selected[:3], start=1 + group * 3):
                matrix[index, :3, :3] = np.eye(3) * max(0.00001, 0.0031 * weight)
                matrix[index, 3, :3] = np.asarray(point["position_w"]) + (0.0, 0.0, 0.0015)
        if np.array_equal(self._matrix, matrix):
            return
        self._matrix = matrix
        self._dirty = dict.fromkeys(self._renderers, True)

    def _publish(self, renderer) -> None:
        if not self._dirty[renderer]:
            return
        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("RTX renders failed before mechanical view update", errors)
        if renderer._use_ovstage:
            import ovstage
            from isaaclab_ov.stage import xform_tensor_from_numpy

            if renderer not in self._bindings:
                self._bindings[renderer] = self._resources.enter_context(renderer.scene.query(self._paths))
            renderer.scene.stage.write_attribute(
                self._bindings[renderer],
                "omni:xform",
                ordinal=renderer.scene.ordinal,
                tensors=xform_tensor_from_numpy(self._matrix),
                is_array=False,
                semantic=ovstage.AttributeSemantic.MATRIX,
            ).wait()
        else:
            from ovrtx import PrimMode, Semantic

            if renderer not in self._bindings:
                binding = renderer.backend.renderer.bind_attribute(
                    self._paths, "omni:xform", semantic=Semantic.XFORM_MAT4x4, prim_mode=PrimMode.MUST_EXIST
                )
                self._resources.callback(binding.unbind)
                self._bindings[renderer] = binding
            self._bindings[renderer].write(self._matrix)
        self._dirty[renderer] = False

    def close(self) -> None:
        """Release the optional RTX view bindings."""
        for renderer in self._renderers:
            renderer.geometry_callbacks.pop(self, None)
        self._resources.close()


class ContinuousStoryCamera:
    """Follow the sleds, locomotive, and passengers from one simulation clock."""

    def __init__(self, sim, scene, festival):
        self._sim = sim
        self._train = scene["train"]
        self._festival = festival
        self._opening = ParadeCamera(sim, tow_close_end=_TOW_CAMERA_EXIT, mountain_toboggan=True)
        self._railway = complete_lap_shot_curve()
        self._engine_id = self._train.find_bodies("engine")[0][0]
        self._contacts = WheelRailContacts(sim, self._train)
        train_path = f"{scene.env_prim_paths[0]}/{self._train.cfg.prim_path.rsplit('/', 1)[-1]}"
        self._view = MechanicalView(sim, train_path)
        self._wheel_section = WheelSection(sim, self._train, train_path)
        self._last_time = None
        self._distance = None
        self._arrival = None
        self._walk_start = None
        self._focus = None
        self._duck_separation = 0.0
        self._hearth_start = None
        self._course_focus = None

    def update(self, time, root_positions, *, parade_state=None, **_unused) -> dict:
        """Move continuously between cues based on each actor's measured motion."""
        dt = 0.0 if self._last_time is None else max(0.0, time - self._last_time)
        self._last_time = time
        passengers = self._festival.passengers
        left, right = (np.asarray(root_positions[name][0]) for name in ("duck_10", "duck_11"))
        actor_center = (left + right) * 0.5 + (0.0, 0.0, 0.06)
        smoothing = 1.0 if self._focus is None else -math.expm1(-dt / 0.34)
        self._focus = actor_center if self._focus is None else self._focus + smoothing * (actor_center - self._focus)
        separation = math.dist(left[:2], right[:2])
        self._duck_separation += smoothing * (separation - self._duck_separation)
        cut = wheel = 0.0
        contacts = []
        sled_progress = None
        departure = passengers.departure_time_s
        if time <= _STATION_CAMERA_SETTLED:
            state = {name: value for name, value in parade_state.items() if name != "train_azimuth"}
            view, phase, sled_progress = self._toboggan_sequence(time, dt, root_positions, state)
        elif departure is None:
            view = self._boarding_view(time)
            phase = "station boarding"
        else:
            angle = self._festival.train_route_angle
            distance = float(track_distance(angle, mountain_route=True))
            self._distance = (
                distance
                if self._distance is None
                else self._distance + -math.expm1(-dt / 0.14) * (distance - self._distance)
            )
            phase_angle = float(track_azimuth(self._distance, mountain_route=True)) - math.tau
            view = self._railway(np.clip(self._distance, *self._railway.x[[0, -1]]))
            blend = _ease((time - departure) / 2.2)
            view = (1.0 - blend) * self._boarding_view(time) + blend * view
            phase = "snow plough" if 0.1 <= phase_angle < 0.72 else "mountain railway"
            if phase_angle < 0.0:
                carry = _follow_weight(phase_angle, -1.09, -0.82, -0.60, -0.04)
                view[1] = (1.0 - carry) * view[1] + carry * self._focus
                phase = "passengers leaving"
            cut = _follow_weight(phase_angle, 0.71, 0.86, 1.30, 1.48)
            wheel = _follow_weight(phase_angle, 1.30, 1.48, 1.80, 2.16)
            if cut > 0.0 or wheel > 0.0:
                engine = self._train.data.body_link_pose_w.torch[0, self._engine_id].tolist()
                rotation = Rotation.from_quat(engine[3:])
                bore = TRACK_RADIUS - _CYLINDER_SIDE
                tread = TRACK_RADIUS - TRACK_HALF_GAUGE
                cylinder_view = np.asarray(engine[:3]) + rotation.apply(
                    ((bore - 0.45, 0.05, 0.18), (bore, 0.13, _AXLE_Z))
                )
                wheel_view = np.asarray(engine[:3]) + rotation.apply(
                    ((tread - 0.27, -0.05, 0.095), (tread, DRIVING_AXLE_HALF_BASE - 0.025, 0.025))
                )
                view = max(0.0, 1.0 - cut - wheel) * view + cut * cylinder_view + wheel * wheel_view
                phase = "piston cutaway" if cut > wheel else "wheel–rail contact"
                if wheel > 0.10:
                    contacts = self._contacts.sample()
            if self._arrival is None and passengers.diagnostics()["released"]:
                self._arrival = time
            if self._arrival is not None:
                view, phase = self._station_and_cabin(time, view, passengers)
        self._view.update(cut, wheel, contacts)
        self._wheel_section.update(wheel, contacts)
        eye, aim = view.tolist()
        self._sim.set_camera_view(eye=eye, target=aim)
        return {
            "phase": phase,
            "eye": eye,
            "target": aim,
            "cutaway": cut,
            "wheel_contacts": contacts,
            "toboggan_progress_m": sled_progress,
            "hearth_dwell_seconds": 0.0 if self._hearth_start is None else time - self._hearth_start,
        }

    def _boarding_view(self, time):
        view = _BOARDING_VIEW.copy()
        weight = _ease((time - _STATION_CAMERA_SETTLED) / 1.5)
        view[1] += weight * np.clip(self._focus - view[1], -0.20, 0.20)
        return view

    def _toboggan_sequence(self, time, dt, root_positions, state):
        if time < _COURSE_CAMERA_ENTRY:
            opening = self._opening.update(time, root_positions, parade_state=state)
            return np.asarray((opening["eye"], opening["target"])), opening["phase"], None

        measured = np.asarray(state["toboggan"])
        weight = -math.expm1(-dt / 0.08)
        self._course_focus = (
            measured if self._course_focus is None else self._course_focus + weight * (measured - self._course_focus)
        )
        distance, _ = course_progress(self._course_focus)
        view = course_camera_view(distance, self._course_focus)
        phase = "mountain toboggan" if distance < 0.93 * COURSE_LENGTH else "toboggan runout"
        if time < COURSE_RELEASE_SECONDS:
            opening = self._opening.update(time, root_positions, parade_state=state)
            tow = np.asarray((opening["eye"], opening["target"]))
            mix = _ease((time - _COURSE_CAMERA_ENTRY) / (COURSE_RELEASE_SECONDS - _COURSE_CAMERA_ENTRY))
            view = (1.0 - mix) * tow + mix * view
            clearance = _follow_weight(time, 10.20, 10.83, 11.17, COURSE_RELEASE_SECONDS)
            view[0, 2] += 0.58 * clearance
            view[1, 2] += 0.88 * clearance
            phase = opening["phase"] if mix < 0.5 else phase
        if time > _STATION_CAMERA_ENTRY:
            mix = _ease((time - _STATION_CAMERA_ENTRY) / (_STATION_CAMERA_SETTLED - _STATION_CAMERA_ENTRY))
            view = (1.0 - mix) * view + mix * _BOARDING_VIEW
            view[0, 2] += 0.95 * math.sin(math.pi * mix) ** 2
            flight = _follow_weight(
                time,
                _STATION_CAMERA_ENTRY,
                _STATION_CAMERA_ENTRY + 1.0,
                _STATION_CAMERA_ENTRY + 1.52,
                _STATION_CAMERA_SETTLED,
            )
            view[0] += np.array((0.32, 0.0, 0.68)) * flight
            view[1, 2] += 0.84 * _follow_weight(time - _STATION_CAMERA_ENTRY, 0.12, 1.14, 1.84, 2.73)
            if mix > 0.65:
                phase = "station boarding"
        return view, phase, distance

    def _station_and_cabin(self, time, railway, passengers):
        state = passengers.diagnostics()
        unload = _BOARDING_VIEW.copy()
        unload[1] = self._focus
        exit_weight = _ease((time - self._arrival) / 2.1)
        unload = (1.0 - exit_weight) * railway + exit_weight * unload
        if state["platform_count"] < 2:
            return unload, "backing off"
        if self._walk_start is None:
            self._walk_start = time
        # Travel on the open side of the village. The camera never crosses the cabin wall.
        x, y, z = self._focus
        path_weight = _ease((time - self._walk_start) / 2.7)
        west = _ease((0.70 - x) / 0.20)
        platform_eye = np.array((x - 1.0, y + 0.10, max(z + 0.28, 0.50)))
        # Lower into the open shelter bay before following the ducks under the
        # canopy. Sweep west only after the eye clears the lanterns to the south.
        lower = _ease((TRAIN_STATION_Y + 0.13 - y) / 0.26)
        advance = _ease((TRAIN_STATION_Y + 0.06 - y) / 0.34)
        past_shelter = _ease((TRAIN_STATION_Y - 0.19 - y) / 0.52)
        bay_eye = np.array((max(TRAIN_CENTER[0], x) - 0.32, y + 0.67 - 0.27 * advance, 0.76 - 0.25 * lower))
        platform_eye = (1.0 - past_shelter) * bay_eye + past_shelter * platform_eye
        village_eye = np.array((x - 0.15, y - 0.58, max(z + 0.73, 1.10)))
        eye = (1.0 - west) * platform_eye + west * village_eye
        # Look across both rail heads so the timber tread and loaded feet share the frame.
        crossing = _follow_weight(y, -1.92, -1.66, -1.25, -0.92) * _ease((0.30 - x) / 0.30)
        crossing_eye = np.array((x + 0.64, y - 0.62, z + 0.60))
        eye = (1.0 - crossing) * eye + crossing * crossing_eye
        wider = 0.65 * _ease((self._duck_separation - 0.46) / 1.05)
        walk = np.array((eye + wider * (eye - self._focus), self._focus))
        walk = (1.0 - path_weight) * unload + path_weight * walk
        porch_weight = _ease((y - 0.71) / 0.79) * _ease((-0.44 - x) / 0.90)
        porch = (1.0 - porch_weight) * walk + porch_weight * _PORCH_VIEW
        lights = self._festival.light_show.diagnostics()
        hanging = lights["hanging_started_at_seconds"]
        if hanging is not None:
            wide = _follow_weight(time, hanging, hanging + 0.55, hanging + 2.55, hanging + 3.45)
            porch = (1.0 - wide) * porch + wide * _HANGING_VIEW
        cue = lights["pressed_at_seconds"]
        armed = lights["armed_at_seconds"]
        if armed is not None:
            press = _ease((time - armed) / 1.05)
            if cue is not None:
                press *= 1.0 - _ease((time - cue - 0.36) / 1.05)
            porch = (1.0 - press) * porch + press * _PAD_VIEW
        if cue is None:
            if porch_weight > 0.20:
                return porch, "hanging lights"
            return porch, "timber crossing" if crossing > 0.5 else "walking to the village"
        reveal = _follow_weight(time, cue + 0.65, cue + 2.55, cue + 4.30, cue + 6.35)
        porch = (1.0 - reveal) * porch + reveal * _VILLAGE_VIEW
        threshold = np.array(((-1.63, 1.70, 0.66), (-1.69, 2.68, 0.22)))
        entry = _ease((y - 1.66) / 0.84) * _ease((time - cue - 3.1) / 2.1)
        view = (1.0 - entry) * porch + entry * threshold
        # Move through the door before turning toward the rug and its fire.
        interior = _ease((y - 2.40) / 0.73)
        if interior > 0.0:
            gate = np.array(((-1.66, 2.09, 0.62), (-1.70, 3.02, 0.23)))
            through = _ease(interior / 0.54)
            settle = _ease((interior - 0.38) / 0.62)
            view = (1.0 - through) * view + through * gate
            view = (1.0 - settle) * view + settle * _HEARTH_VIEW
            if interior > 0.90 and self._hearth_start is None:
                self._hearth_start = time
        return view, "fireplace" if interior > 0.20 else "village lights"

    def close(self) -> None:
        """Release the live mechanical views."""
        self._view.close()
        self._wheel_section.close()
