# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A render-only section through the locomotive's native near-side wheel profile."""

from __future__ import annotations

import math
from builtins import ExceptionGroup
from contextlib import ExitStack

import numpy as np
from _christmas_historic_steam import (
    DRIVING_WHEEL_RADIUS,
    TRAIN_FLANGE_PROFILE,
    TRAIN_TREAD_CONICITY,
    TRAIN_TREAD_HALF_WIDTH,
)
from _christmas_railway import TRACK_HALF_GAUGE
from scipy.spatial.transform import Rotation

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

_ROOT = "/World/ChristmasWheelSection"
_RIM_NAMES = ("InnerTyreRim", "InnerTyreFlangeRim")
_RIM_PATHS = tuple(f"{_ROOT}/{name}" for name in _RIM_NAMES)
_RING_STEPS = 48
_HIDDEN_SCALE = 0.00001
_WEDGE_SHIFT = math.radians(-4.0)
_WEDGE_WIDTH = math.radians(42.0)
_TREAD_AXIAL = np.asarray((-TRAIN_TREAD_HALF_WIDTH, TRAIN_TREAD_HALF_WIDTH))
_FLANGE = np.asarray(TRAIN_FLANGE_PROFILE)
_PROFILES = (
    (_TREAD_AXIAL, DRIVING_WHEEL_RADIUS + TRAIN_TREAD_CONICITY * _TREAD_AXIAL, DRIVING_WHEEL_RADIUS - 0.014),
    (_FLANGE[:, 0], DRIVING_WHEEL_RADIUS + _FLANGE[:, 1], DRIVING_WHEEL_RADIUS - 0.006),
)


def _section_points(angles: np.ndarray, profile: tuple) -> np.ndarray:
    """Sample the native tread and flange profiles around a cut radial sector."""
    axial, radii, bore = profile
    ring_radii = np.concatenate((radii, (bore, bore)))
    positions = np.concatenate((axial, axial[[0, -1]])) - TRACK_HALF_GAUGE
    points = np.empty((len(positions), len(angles), 3), dtype=np.float32)
    points[:, :, 0] = positions[:, None]
    points[:, :, 1] = ring_radii[:, None] * np.cos(angles)
    points[:, :, 2] = ring_radii[:, None] * np.sin(angles)
    return points.reshape(-1, 3)


def _ring_faces(outer_ring_count: int) -> tuple[list[tuple[int, ...]], list[int]]:
    """Join the outer, bore and milled end faces into a closed annular sector."""
    count = _RING_STEPS + 1
    last = outer_ring_count - 1
    faces = []
    for row in range(last):
        first = row * count
        second = first + count
        faces.extend(
            (first + index, first + index + 1, second + index + 1, second + index) for index in range(_RING_STEPS)
        )
    low, high = outer_ring_count * count, (outer_ring_count + 1) * count
    for index in range(_RING_STEPS):
        nxt = index + 1
        faces.extend(
            (
                (index, low + index, low + nxt, nxt),
                (last * count + index, last * count + nxt, high + nxt, high + index),
                (low + index, high + index, high + nxt, low + nxt),
            )
        )
    cut = [index * count for index in range(outer_ring_count)] + [high, low]
    cut_faces = [len(faces), len(faces) + 1]
    faces.append(tuple(cut))
    faces.append(tuple(index + count - 1 for index in reversed(cut)))
    return faces, cut_faces


def author_wheel_section(stage: Usd.Stage) -> None:
    """Author hidden render meshes and the exposed machined section faces before reset."""
    body = UsdGeom.Xform.Define(stage, _ROOT)
    # The callback submits simulation-world axle poses. The village's common
    # scenery transform scales authored props but must not affect the section.
    body.SetResetXformStack(True)
    body.AddTransformOp().Set(Gf.Matrix4d(1).SetScale(_HIDDEN_SCALE))
    materials = []
    for name, color, metallic, roughness in (
        ("TreadSteel", (0.055, 0.065, 0.073), 0.72, 0.31),
        ("MachinedFaces", (0.58, 0.45, 0.30), 0.48, 0.40),
    ):
        material = UsdShade.Material.Define(stage, f"{_ROOT}/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials.append(material)
    angles = np.linspace(_WEDGE_WIDTH / 2, math.tau - _WEDGE_WIDTH / 2, _RING_STEPS + 1)
    for path, profile in zip(_RIM_PATHS, _PROFILES, strict=True):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(_section_points(angles, profile))
        faces, cut_faces = _ring_faces(len(profile[0]))
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        binding.Bind(materials[0])
        subset = binding.CreateMaterialBindSubset("MachinedFaces", cut_faces)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(materials[1])


class WheelSection:
    """Open the inner front rim alongside the measured rolling contact."""

    def __init__(self, sim, train, train_path: str):
        from isaaclab_visualizers.newton import NewtonRTXVisualizer

        self._resources = ExitStack()
        self._train = train
        self._axle = train.find_bodies("engine_axle_front")[0][0]
        self._bindings = {}
        self._active = False
        self._points = ()
        self._matrix = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
        self._matrix[0, :3, :3] *= _HIDDEN_SCALE
        axle_path = f"{train_path}/engine_axle_front"
        self._paths = (_ROOT, *(f"{axle_path}/{name}" for name in _RIM_NAMES))
        self._dirty = dict.fromkeys(
            (
                renderer
                for visualizer in sim.visualizers
                if isinstance(visualizer, NewtonRTXVisualizer)
                for renderer in visualizer._renderers
            ),
            False,
        )
        for renderer in self._dirty:
            renderer.geometry_callbacks[self] = self._publish

    def update(self, amount: float, contacts: list[dict]) -> None:
        """Open a growing radial sector around the live contact."""
        amount = min(1.0, max(0.0, amount))
        active = amount > 0.02
        if not self._dirty or not (active or self._active):
            return
        self._matrix[:] = np.eye(4)
        self._active = active
        if active:
            pose = self._train.data.body_link_pose_w.torch[0, self._axle].tolist()
            rotation = Rotation.from_quat(pose[3:])
            position = np.asarray(pose[:3])
            contact = max(
                (point for point in contacts if point["axle"] == "front" and point["side"] == "inner"),
                key=lambda point: point["normal_load_n"],
                default=None,
            )
            radial = np.asarray((0.0, 0.0, -1.0)) if contact is None else np.asarray(contact["position_w"]) - position
            # Use the true axle rotation so the cut stays beside the rail while the spokes turn.
            local = rotation.inv().apply(radial)
            angle = math.atan2(local[2], local[1]) + _WEDGE_SHIFT
            half_width = 0.5 * amount * _WEDGE_WIDTH
            angles = np.linspace(angle + half_width, angle + math.tau - half_width, _RING_STEPS + 1)
            self._points = tuple(_section_points(angles, profile) for profile in _PROFILES)
            self._matrix[0, :3, :3] = rotation.as_matrix().T
            self._matrix[0, 3, :3] = position
            self._matrix[1:, :3, :3] *= _HIDDEN_SCALE
        else:
            self._matrix[0, :3, :3] *= _HIDDEN_SCALE
        for renderer in self._dirty:
            self._dirty[renderer] = True

    def _publish(self, renderer) -> None:
        if not self._dirty[renderer]:
            return
        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("RTX renders failed before wheel cutaway update", errors)
        if renderer._use_ovstage:
            import ovstage
            from isaaclab_ov.stage import OVSTAGE_POINT_DTYPE, xform_tensor_from_numpy

            if renderer not in self._bindings:
                self._bindings[renderer] = (
                    self._resources.enter_context(renderer.scene.query(self._paths)),
                    self._resources.enter_context(renderer.scene.query(_RIM_PATHS)),
                )
            stage, ordinal = renderer.scene.stage, renderer.scene.ordinal
            transforms, rim_points = self._bindings[renderer]
            stage.write_attribute(
                transforms,
                "omni:xform",
                ordinal=ordinal,
                tensors=xform_tensor_from_numpy(self._matrix),
                is_array=False,
                semantic=ovstage.AttributeSemantic.MATRIX,
            ).wait()
            if self._active:
                stage.write_attribute(
                    rim_points,
                    "points",
                    ordinal=ordinal,
                    is_array=True,
                    semantic=ovstage.AttributeSemantic.POINT,
                    tensors=[
                        ovstage.make_dltensor(points, dtype=OVSTAGE_POINT_DTYPE, shape=[len(points)])
                        for points in self._points
                    ],
                ).wait()
        else:
            from ovrtx import PrimMode, Semantic

            native = renderer.backend.renderer
            if renderer not in self._bindings:
                binding = native.bind_attribute(
                    self._paths, "omni:xform", semantic=Semantic.XFORM_MAT4x4, prim_mode=PrimMode.MUST_EXIST
                )
                self._resources.callback(binding.unbind)
                self._bindings[renderer] = binding
            self._bindings[renderer].write(self._matrix)
            if self._active:
                native.write_array_attribute(_RIM_PATHS, "points", list(self._points))
        self._dirty[renderer] = False

    def close(self) -> None:
        """Release the geometry callback and bindings."""
        for renderer in self._dirty:
            renderer.geometry_callbacks.pop(self, None)
        self._resources.close()
