# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RTX steam from measured locomotive valves and an optional sparse air grid."""

from __future__ import annotations

from builtins import ExceptionGroup
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from math import expm1
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import warp as wp

_CAPACITY = 192
_LIFETIME = 1.48
_NOZZLE_SAMPLES = 16
_NOZZLE_FRACTIONS = np.linspace(0.0, 1.0, _NOZZLE_SAMPLES)
_WAKE_SAMPLES = 18
_WAKE_FRACTIONS = np.linspace(0.0, 1.0, _WAKE_SAMPLES + 1)[1:]
_TRACER_CAPACITY = _CAPACITY - _NOZZLE_SAMPLES - _WAKE_SAMPLES
_AGE_TILES = 48
_SHAPE_TILES = 4
_TILE_SIZE = 64
_PARKED = (0.0, 0.0, -1000.0)
_RIM_VERTICES = 20
_ANGLES = 2.0 * np.pi * np.arange(_RIM_VERTICES) / _RIM_VERTICES
_VERTICES = np.vstack((np.zeros(2), np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))))
_PUFF_UVS = 0.5 + 0.47 * _VERTICES


@dataclass(frozen=True)
class _Puff:
    birth_time: float
    origin: np.ndarray
    horizontal_velocity: np.ndarray
    strength: float
    variation: int


def _write_opacity_atlas(path: Path, peak_alpha: float) -> None:
    """Bake compact steam density into a softly varying opacity texture."""
    from PIL import Image

    axis = np.linspace(-1.0, 1.0, _TILE_SIZE, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    radial_distance = np.hypot(x, y)
    border = np.clip((0.94 - radial_distance) / 0.59, 0.0, 1.0)
    border *= border * (3.0 - 2.0 * border)
    atlas = np.zeros((_SHAPE_TILES * _TILE_SIZE, _AGE_TILES * _TILE_SIZE), dtype=np.uint8)
    rng = np.random.default_rng(28361)
    for shape in range(_SHAPE_TILES):
        density = 0.42 * np.exp(-3.8 * radial_distance**2)
        for _ in range(12):
            angle = rng.uniform(0.0, 2.0 * np.pi)
            radius = rng.uniform(0.16, 0.57)
            width = rng.uniform(0.018, 0.075)
            density += np.exp(-((x - radius * np.cos(angle)) ** 2 + (y - radius * np.sin(angle)) ** 2) / width)
        cloud = border**1.65 * (1.0 - np.exp(-0.65 * density))
        for age in range(_AGE_TILES):
            fraction = (age + 0.5) / _AGE_TILES
            condensation = 0.45 + 0.55 * min(1.0, fraction / 0.10)
            alpha = peak_alpha * condensation * (1.0 - fraction) ** 1.8
            top = (_SHAPE_TILES - 1 - shape) * _TILE_SIZE
            left = age * _TILE_SIZE
            opacity = alpha * cloud
            # RTX's MDL texture input decodes RGB intensity to linear opacity.
            encoded = np.where(opacity <= 0.0031308, 12.92 * opacity, 1.055 * opacity ** (1.0 / 2.4) - 0.055)
            atlas[top : top + _TILE_SIZE, left : left + _TILE_SIZE] = np.rint(255.0 * encoded)
    Image.fromarray(atlas).convert("RGB").save(path)


def _author_steam_mesh(
    path: Path, texture_path: Path, points: np.ndarray, uvs: np.ndarray, *, emission_nits: float = 38.0
) -> None:
    """Author one shape and one soft opacity shader for the entire plume."""
    import ovrtx

    from pxr import Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, "/Steam")
    stage.SetDefaultPrim(mesh.GetPrim())
    rim = np.arange(_RIM_VERTICES, dtype=np.int32) + 1
    fan = np.column_stack((np.zeros_like(rim), rim, np.roll(rim, -1)))
    offsets = len(_VERTICES) * np.arange(_CAPACITY, dtype=np.int32)
    indices = offsets[:, None, None] + fan
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * (indices.size // 3))
    mesh.CreateFaceVertexIndicesAttr(indices.reshape(-1))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    primvars = UsdGeom.PrimvarsAPI(mesh)
    primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(uvs)
    primvars.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)

    material = UsdShade.Material.Define(stage, "/Steam/Material")
    shader = UsdShade.Shader.Define(stage, "/Steam/Material/Surface")
    mdl_path = Path(ovrtx.__file__).parent / "bin/library/mdl/Base/OmniPBR.mdl"
    shader.SetSourceAsset(str(mdl_path), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set((0.95, 0.97, 1.0))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("enable_opacity_texture", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture_path)))
    shader.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set((0.92, 0.95, 1.0))
    shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(emission_nits)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for output in ("surface", "volume", "displacement"):
        material.CreateOutput(f"mdl:{output}", Sdf.ValueTypeNames.Token).ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Export(str(path))


class SteamExhaust:
    """Render condensation at the chimney mouth and in the moving wake."""

    def __init__(self, sim, train, drive):
        from isaaclab_visualizers.newton import NewtonRTXVisualizer

        self._resources = ExitStack()
        visualizers = [visualizer for visualizer in sim.visualizers if isinstance(visualizer, NewtonRTXVisualizer)]
        self._renderers = tuple(
            dict.fromkeys(renderer for visualizer in visualizers for renderer in visualizer._renderers)
        )
        self._bindings = {}
        self._train = train
        self._drive = drive
        self._puffs: deque[_Puff] = deque(maxlen=_TRACER_CAPACITY)
        self._last_time: float | None = None
        self._last_tip = np.zeros(3)
        self._latched = np.zeros(drive.exhaust_intensity.shape[-1], dtype=bool)
        self._output = 0.0
        self._motion_speed = 0.0
        self._nozzle_frames = 0
        self._emitted = 0
        self._peak_cards = 0
        self._visible = False
        self._grid = None
        if not self._renderers:
            return
        self._visualizer = visualizers[0]

        from _christmas_historic_steam import (
            DRIVING_AXLE_JOINT,
            HISTORIC_CHIMNEY_RIM_CENTER,
            HISTORIC_CHIMNEY_RIM_THICKNESS,
        )
        from _christmas_train import TRAIN_RADIUS

        from pxr import Gf, Usd, UsdGeom

        from isaaclab.sim.utils.stage import get_current_stage

        self._engine_id = train.find_bodies("engine")[0][0]
        stage = get_current_stage()
        body_label = train.root_view.body_labels[train.backend_body_names.index("engine")]
        rim = UsdGeom.Boundable.Get(stage, f"{body_label}/ChimneyRim")
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(rim, Usd.TimeCode.Default()) if rim else None
        if extent:
            lower, upper = extent
            top = Gf.Vec3d(0.5 * (lower[0] + upper[0]), 0.5 * (lower[1] + upper[1]), upper[2])
            self._stack_tip = np.asarray(UsdGeom.Xformable(rim).GetLocalTransformation().Transform(top))
        elif DRIVING_AXLE_JOINT in train.joint_names:
            self._stack_tip = np.array(HISTORIC_CHIMNEY_RIM_CENTER)
            self._stack_tip[2] += 0.5 * HISTORIC_CHIMNEY_RIM_THICKNESS
        else:
            # A runtime clone may lack the visual children at the physics path.
            self._stack_tip = np.array((TRAIN_RADIUS, 0.130, 0.383))
        self._has_tunnel = any(prim.GetName() == "MountainTunnel" for prim in stage.Traverse())
        import newton

        if "SolverSmoke" in newton.solvers.__all__:
            from _christmas_steam_grid import SteamGrid

            self._grid = SteamGrid(stage, train.device, _TRACER_CAPACITY, _LIFETIME)
        self._name = f"/ChristmasSteam_{id(self)}"
        directory = Path(self._resources.enter_context(TemporaryDirectory(prefix="isaaclab-steam-")))
        self._usd_path = directory / "steam.usdc"
        texture_path = directory / "steam_opacity.png"
        peak_alpha, emission_nits = (0.34, 38.0) if self._grid is None else (0.72, 72.0)
        _write_opacity_atlas(texture_path, peak_alpha)
        card = np.column_stack((_VERTICES, np.zeros(len(_VERTICES)))) * 0.002 + np.array(_PARKED)
        self._parked_points = np.tile(card, (_CAPACITY, 1)).astype(np.float32)
        self._point_values = self._parked_points.copy()
        self._uv_values = np.zeros((len(self._point_values), 2), dtype=np.float32)
        _author_steam_mesh(
            self._usd_path, texture_path, self._point_values, self._uv_values, emission_nits=emission_nits
        )
        self._points = wp.array(self._point_values, dtype=wp.vec3, device=train.device)
        self._uvs = wp.array(self._uv_values, dtype=wp.vec2, device=train.device)

    def _emit(self, time: float, tip: np.ndarray, intensity: np.ndarray) -> None:
        elapsed = 0.0 if self._last_time is None else time - self._last_time
        carry = (tip - self._last_tip)[:2] / elapsed if 0.0 < elapsed < 0.2 else np.zeros(2)
        while self._puffs and time - self._puffs[0].birth_time >= _LIFETIME:
            self._puffs.popleft()
        pulses = (intensity >= 0.016) & ~self._latched
        self._latched = np.where(pulses, True, self._latched & (intensity >= 0.0125))
        if self._has_tunnel:
            from _christmas_railway import TRACK_CENTER, TUNNEL_ANGLES

            dx, dy = tip[:2] - np.asarray(TRACK_CENTER[:2])
            azimuth = np.arctan2(dy, dx) % (2.0 * np.pi)
            # The vapor inside the bore is hidden off camera. Keep the
            # approach and emergence puffs out of the masonry roof.
            if TUNNEL_ANGLES[0] <= azimuth <= TUNNEL_ANGLES[1]:
                return
        for cylinder in np.flatnonzero(pulses):
            strength = float(np.sqrt(np.clip(3.0 * intensity[cylinder], 0.0, 1.0)))
            for side in (-1, 1):
                velocity = 0.20 * carry + np.array((0.085 * side, -0.04 * side))
                self._puffs.append(_Puff(time, tip.copy(), velocity, strength, self._emitted % _SHAPE_TILES))
                self._emitted += 1

    def _ballistic_cards(self, time: float, tip: np.ndarray, intensity: np.ndarray):
        self._emit(time, tip, intensity)
        centers = np.array([puff.origin for puff in self._puffs], dtype=np.float64).reshape(-1, 3)
        ages = np.array([time - puff.birth_time for puff in self._puffs])
        strength = np.array([puff.strength for puff in self._puffs])
        velocity = np.array([puff.horizontal_velocity for puff in self._puffs], dtype=np.float64).reshape(-1, 2)
        centers[:, :2] += ages[:, None] * (velocity + np.array((0.04, -0.055)))
        centers[:, 2] += 0.012 + (0.43 + 0.09 * strength) * ages - 0.052 * ages**2
        return centers, ages, np.array([puff.variation for puff in self._puffs], dtype=np.int32)

    def _nozzle_cards(
        self,
        time: float,
        tip: np.ndarray,
        axis: np.ndarray,
        tip_velocity: np.ndarray,
        wake_centers: np.ndarray,
        wake_ages: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Resolve the chimney mouth and blend its narrow jet into the wake."""
        fraction = _NOZZLE_FRACTIONS
        strength = np.sqrt(self._output)
        transit = (0.30 + 0.08 * strength) * fraction
        height = 0.009 + (0.62 + 0.30 * self._output) * transit * (1.0 - 0.21 * fraction)
        # The vapor moves with the mouth on exit. The air bends it back as
        # the engine advances and the jet entrains the surrounding air.
        drift = (0.10 + 0.71 * fraction**1.65)[:, None] * tip_velocity - np.array((0.04, -0.055, 0.0))
        centers = tip + height[:, None] * axis - transit[:, None] * drift
        centers[:, 0] += 0.015 * fraction**1.7 * np.sin(12.0 * time - 5.0 * fraction)
        centers[:, 1] += 0.010 * fraction**1.7 * np.cos(9.0 * time - 4.0 * fraction)
        # Blend the end of the jet toward the young wake within its expected
        # spread. Distance weights keep disconnected older puffs from pulling it.
        wake_delta = wake_centers - centers[-1]
        age_weight = ((wake_ages - transit[-1]) / 0.14) ** 2
        distance_weight = np.einsum("ij,ij->i", wake_delta, wake_delta) / 0.13**2
        weight = np.exp(-age_weight - distance_weight)
        bend = np.sum(weight[:, None] * wake_delta, axis=0) / (0.9 + weight.sum())
        centers += fraction[:, None] ** 2.4 * bend
        radii = (0.017 + 0.086 * fraction**1.32) * (0.84 + 0.20 * strength)
        # Soft overlap with the young wake at the outlet and a smooth fade as
        # the boiler falls quiet. The compressed vapor is visible at the rim.
        optical_ages = _LIFETIME * (0.09 + 0.40 * fraction + 0.42 * (1.0 - strength) ** 2)
        variants = np.arange(_NOZZLE_SAMPLES, dtype=np.int32)
        if wake_ages.size:
            progress = _WAKE_FRACTIONS
            sample_age = transit[-1] + (_LIFETIME - 0.10 - transit[-1]) * progress
            # The tracers curl around scenery and retain each chuff's motion.
            # Reconstruct a thin continuous core through them by advection age.
            width = 0.075 + 0.055 * progress
            weights = np.exp(-0.5 * ((wake_ages[None, :] - sample_age[:, None]) / width[:, None]) ** 2)
            support = weights.sum(axis=1)
            average = weights @ wake_centers / np.maximum(support[:, None], 1.0e-12)
            extrapolated = centers[-1] + _NOZZLE_SAMPLES * (centers[-1] - centers[-2]) * progress[:, None]
            blend = np.clip(4.0 * progress, 0.0, 1.0) * np.clip(support, 0.0, 1.0)
            blend = blend**2 * (3.0 - 2.0 * blend)
            wake = extrapolated + blend[:, None] * (average - extrapolated)
            steps = np.linalg.norm(np.diff(np.vstack((centers[-1], wake)), axis=0), axis=1)
            wake_radii = np.minimum(0.16, np.maximum(0.069 + 0.047 * progress, 0.85 * steps))
            # Unsupported ages fade out, as does the core left after the last chuff.
            coverage = np.clip(0.7 * support, 0.0, 1.0) * min(1.0, 2.8 * strength)
            texture_age = 1.0 - coverage * (0.53 - 0.32 * progress)
            centers = np.vstack((centers, wake))
            optical_ages = np.concatenate((optical_ages, _LIFETIME * texture_age))
            variants = np.arange(len(centers), dtype=np.int32)
            radii = np.concatenate((radii, wake_radii))
        return centers, optical_ages, variants, radii

    def _place_cards(
        self, centers: np.ndarray, ages: np.ndarray, variants: np.ndarray, nozzle_radii: np.ndarray
    ) -> None:
        self._point_values[:] = self._parked_points
        life = ages / _LIFETIME
        variants = variants % _SHAPE_TILES
        radii = (0.024 + 0.091 * life**0.78) * (0.89 + 0.065 * variants)
        radii[: len(nozzle_radii)] = nozzle_radii
        eye = np.asarray(self._visualizer.cfg.eye)
        normals = eye - centers
        distances = np.linalg.norm(normals, axis=1)
        live = distances > 0.12
        centers, ages, variants, life = centers[live], ages[live], variants[live], life[live]
        # Fade the cards before culling them when the camera passes through the vapor.
        proximity = np.clip((distances[live] - 0.12) / 0.16, 0.0, 1.0)
        proximity = proximity**2 * (3.0 - 2.0 * proximity)
        optical_life = 1.0 - proximity * (1.0 - life)
        normals = normals[live] / distances[live, None]
        right = np.cross((0.0, 0.0, 1.0), normals)
        right[np.linalg.norm(right, axis=1) < 1.0e-6] = (1.0, 0.0, 0.0)
        right /= np.linalg.norm(right, axis=1)[:, None]
        up = np.cross(normals, right)
        rotation = (0.38 + 0.64 * variants + 0.62 * ages)[:, None]
        axis_u = np.cos(rotation) * right + np.sin(rotation) * up
        axis_v = 1.26 * (-np.sin(rotation) * right + np.cos(rotation) * up)
        offsets = _VERTICES[:, :1] * axis_u[:, None] + _VERTICES[:, 1:] * axis_v[:, None]
        vertices = centers[:, None] + radii[live, None, None] * offsets
        count = vertices.shape[0] * len(_VERTICES)
        self._point_values[:count] = vertices.reshape(-1, 3)
        corners = np.column_stack((np.minimum(_AGE_TILES - 1, (optical_life * _AGE_TILES).astype(np.int32)), variants))
        local_uv = (0.5 + (_TILE_SIZE - 1) * _PUFF_UVS) / _TILE_SIZE
        atlas_uv = (corners[:, None] + local_uv) / np.array((_AGE_TILES, _SHAPE_TILES))
        self._uv_values[:count] = atlas_uv.reshape(-1, 2)
        self._peak_cards = max(self._peak_cards, len(centers))

    def _write(self, renderer) -> None:
        import ovstage
        from isaaclab_ov.stage import points_tensor_from_warp
        from ovrtx import DataAccess

        if renderer not in self._bindings:
            if renderer._use_ovstage:
                reference = ovstage.population.add_usd_reference(renderer.scene.stage, str(self._usd_path), self._name)
                self._resources.callback(renderer._remove_usd_reference, reference)
                ovstage.population.apply_usd_changes(renderer.scene.stage, ordinal=renderer.scene.ordinal)
                query = self._resources.enter_context(renderer.scene.query([self._name]))
            else:
                native = renderer.backend.renderer
                reference = native.add_usd_reference(str(self._usd_path), self._name)
                self._resources.callback(native.remove_usd, reference)
                query = None
            self._bindings[renderer] = query
        stream = wp.get_stream(self._points.device).cuda_stream or 1
        for name, data in (("points", self._points), ("primvars:st", self._uvs)):
            if renderer._use_ovstage:
                if name == "points":
                    tensor = points_tensor_from_warp(data)
                    semantic = ovstage.AttributeSemantic.POINT
                else:
                    dtype = ovstage.DLDataType(code=ovstage.DLDataTypeCode.kDLFloat, bits=32, lanes=2)
                    tensor = ovstage.make_dltensor(data, dtype=dtype)
                    semantic = ovstage.AttributeSemantic.TEXTURE_COORDINATE
                renderer.scene.stage.write_attribute(
                    self._bindings[renderer],
                    name,
                    ordinal=renderer.scene.ordinal,
                    tensors=[tensor],
                    is_array=True,
                    semantic=semantic,
                    cuda_stream=stream,
                ).wait()
            else:
                renderer.backend.renderer.write_array_attribute(
                    [self._name], name, [data], data_access=DataAccess.ASYNC, cuda_stream=stream
                )

    def publish(self, sim_time: float) -> None:
        """Advance the visual plume from cylinder pulses at render cadence."""
        if not self._renderers or sim_time == self._last_time:
            return
        from scipy.spatial.transform import Rotation

        pose = self._train.data.body_link_pose_w.torch[0, self._engine_id].detach().cpu().numpy()
        rotation = Rotation.from_quat(pose[3:])
        tip = pose[:3] + rotation.apply(self._stack_tip)
        axis = rotation.apply((0.0, 0.0, 1.0))
        pulses = self._drive.exhaust_intensity[0].detach().cpu().numpy()
        if self._last_time is None or not 0.0 <= sim_time - self._last_time <= 0.25:
            self._puffs.clear()
            self._latched.fill(False)
            self._output = 0.0
            self._motion_speed = 0.0
            if self._grid is not None:
                self._grid.reset()
            self._last_time = sim_time
            self._last_tip = tip
        elapsed = sim_time - self._last_time
        tip_velocity = (tip - self._last_tip) / elapsed if elapsed > 0.0 else np.zeros(3)
        speed = float(np.linalg.norm(tip_velocity[:2]))
        self._motion_speed += (speed - self._motion_speed) * -expm1(-elapsed / 0.14)
        # Expanded vapor remains visible between the stronger exhaust beats.
        # Tie the background flow to measured motion so it tapers as the train parks.
        moving = float(np.clip((self._motion_speed - 0.018) / 0.15, 0.0, 1.0))
        base_flow = 0.32 * moving**2 * (3.0 - 2.0 * moving)
        valve_output = -expm1(-4.5 * float(pulses.sum()))
        desired = base_flow + (1.0 - base_flow) * valve_output
        response = 0.045 if desired > self._output else 0.27
        self._output += (desired - self._output) * -expm1(-elapsed / response)
        if self._grid is None:
            centers, ages, variants = self._ballistic_cards(sim_time, tip, pulses)
        else:
            centers, ages, variants = self._grid.advance(
                sim_time, self._last_time, tip, self._last_tip, self._output, axis=axis
            )
        nozzle_radii = np.empty(0)
        if self._output > 0.015:
            nozzle_centers, nozzle_ages, nozzle_variants, nozzle_radii = self._nozzle_cards(
                sim_time, tip, axis, tip_velocity, centers, ages
            )
            centers = np.concatenate((nozzle_centers, centers))
            ages = np.concatenate((nozzle_ages, ages))
            variants = np.concatenate((nozzle_variants, variants))
            self._nozzle_frames += 1
        self._last_time = sim_time
        self._last_tip = tip
        if not len(centers) and not self._visible:
            return
        for renderer in self._renderers:
            errors = renderer.drain_pending_renders()
            if errors:
                raise ExceptionGroup("RTX renders failed before the steam update", errors)
        self._place_cards(centers, ages, variants, nozzle_radii)
        self._points.assign(self._point_values)
        self._uvs.assign(self._uv_values)
        for renderer in self._renderers:
            self._write(renderer)
        self._visible = bool(len(centers))

    def diagnostics(self) -> dict:
        """Report the solver and maximum number of simultaneously visible cards."""
        report = {} if self._grid is None else self._grid.diagnostics()
        return {"solver": "ballistic", "peak_cards": self._peak_cards, "nozzle_frames": self._nozzle_frames, **report}

    def close(self) -> None:
        """Release the transient render mesh while the renderer is alive."""
        with self._resources:
            for renderer in self._bindings:
                errors = renderer.drain_pending_renders()
                if errors:
                    raise ExceptionGroup("RTX renders failed before steam cleanup", errors)
        self._bindings.clear()
        self._renderers = ()
