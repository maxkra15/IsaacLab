# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compose the holiday railway, porch light show, and NVIDIA scenery.

The main coupler owns MJWarp rigid bodies and MPM snow. The porch switch and
the train are part of the rigid-body solve.
"""

from __future__ import annotations

import numpy as np

TRAIN_POWDER_PRIM = "SnowCarpetTrainSweep"
TRAIN_POWDER_INITIAL_JP = 0.95
TRAIN_SNOW_SETTLING_SECONDS = 1.5
PARADE_DRIFT_ANGLES = (0.42, 0.69)


def _parade_powder_positions(spacing: float, vertical_spacing: float, depth_scale: float) -> np.ndarray:
    """Sample the drifts along the new railway tangent and bank."""
    from _christmas_railway import TRACK_RADIUS, rail_surface_height, track_speed_per_radian, track_xy

    rng = np.random.default_rng(38)
    drifts = []
    for center, length, offset, width, depth in zip(
        PARADE_DRIFT_ANGLES, (0.116, 0.231), (0.04, 0.015), (0.12, 0.135), (0.055, 0.105), strict=True
    ):
        across = np.arange(-width + spacing / 2, width, spacing)
        along = np.arange(-length + spacing / 2, length, spacing)
        u, v = (axis.reshape(-1) for axis in np.meshgrid(across, along, indexing="ij"))
        thickness = depth * (1.0 - (u / width) ** 2) * (1.0 - (v / length) ** 2)
        layers = np.floor(thickness / vertical_spacing + 0.5).astype(np.int32)
        column = np.repeat(np.arange(len(u)), layers)
        layer = np.arange(len(column)) - np.repeat(np.cumsum(layers) - layers, layers)
        jitter = rng.uniform(-1.0, 1.0, size=(len(column), 3)) * (0.4 * spacing, 0.4 * spacing, 0.35 * vertical_spacing)
        transverse = offset + u[column] + jitter[:, 0]
        angles = center + (v[column] + jitter[:, 1]) / track_speed_per_radian(center, mountain_route=True)
        xy = track_xy(angles, transverse, mountain_route=True)
        rail_z = rail_surface_height(TRACK_RADIUS + transverse, angles, mountain_route=True)
        drop_z = rail_z + 0.084 + depth_scale * ((layer + 0.5) * vertical_spacing + jitter[:, 2])
        drifts.append(np.column_stack((xy, drop_z)))
    return np.concatenate(drifts)


def _train_powder_positions(spacing: float, *, vertical_spacing: float | None = None) -> np.ndarray:
    """Sample two falling drifts on the northern approach to the curtain."""
    from _christmas_railway import TRACK_CENTER, TRACK_RADIUS, rail_surface_height

    if vertical_spacing is None:
        vertical_spacing = spacing
    extent = TRACK_RADIUS + 0.18
    axis = np.arange(-extent + spacing / 2, extent, spacing)
    xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    radius = np.linalg.norm(xy, axis=1)
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    thickness = np.zeros(len(xy))
    # Let the plough graze a small windrow before entering the deeper drift.
    # Offsetting their crests leaves different amounts on either rail shoulder.
    for center, half_length, offset, width, depth in (
        (0.96, 0.116, 0.04, 0.12, 0.055),
        (1.58, 0.231, 0.015, 0.135, 0.105),
    ):
        transverse = np.maximum(0.0, 1.0 - ((radius - TRACK_RADIUS - offset) / width) ** 2)
        along = np.maximum(0.0, 1.0 - (((angle - center) * TRACK_RADIUS) / half_length) ** 2)
        thickness += depth * transverse * along
    layers = np.floor(thickness / vertical_spacing + 0.5).astype(np.int32)

    # Start both drifts above the banked rail heads and let gravity place them.
    column = np.repeat(np.arange(len(xy)), layers)
    layer = np.arange(len(column)) - np.repeat(np.cumsum(layers) - layers, layers)
    # Spread samples across each lattice cell to soften the visible rows.
    # Keeping each sample within its cell preserves the represented mass.
    jitter_bounds = np.array((0.40 * spacing, 0.40 * spacing, 0.35 * vertical_spacing))
    jitter = np.random.default_rng(38).uniform(-jitter_bounds, jitter_bounds, size=(len(column), 3))
    scattered_xy = xy[column] + jitter[:, :2]
    rail_z = rail_surface_height(
        np.linalg.norm(scattered_xy, axis=1), np.arctan2(scattered_xy[:, 1], scattered_xy[:, 0])
    )
    return np.column_stack(
        (scattered_xy + TRACK_CENTER[:2], rail_z + 0.084 + (layer + 0.5) * vertical_spacing + jitter[:, 2])
    )


def add_festival_assets(
    scene,
    *,
    voxel_size: float,
    grains_per_particle: int,
    sampling_scale: float = 1.0,
    vertical_sampling_scale: float = 1.0,
    powder_dilatancy: float = 0.0,
    drift_depth_scale: float = 1.0,
    parade_traction: bool = False,
    passenger_service: bool = False,
    cylinder_cutaway: str | None = None,
    snow_enabled: bool = True,
) -> None:
    """Add the railway and localized physical drifts for the plough pass."""
    from _christmas_train import TRAIN_SCENERY_PATH, create_train_cfg

    from isaaclab.assets import AssetBaseCfg

    scene.train = create_train_cfg(
        parade_traction=parade_traction,
        passenger_service=passenger_service,
        steam_drive=passenger_service,
        cylinder_cutaway=cylinder_cutaway,
    )
    scene.railway_scenery = AssetBaseCfg(prim_path=TRAIN_SCENERY_PATH, collision_group=-1)
    if not snow_enabled:
        return
    from _christmas_snow_visuals import SNOW_COLOR, snow_visual_material_cfg
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg, MPMPointsCfg

    scales = (sampling_scale, vertical_sampling_scale, drift_depth_scale)
    if any(not np.isfinite(scale) or scale <= 0.0 for scale in scales):
        raise ValueError("Railway snow sampling scales must be finite and positive.")
    reference_spacing = voxel_size / 2.0
    vertical_spacing = reference_spacing * vertical_sampling_scale
    spacing = reference_spacing * sampling_scale
    points = (
        _parade_powder_positions(spacing, vertical_spacing, drift_depth_scale)
        if passenger_service
        else _train_powder_positions(spacing, vertical_spacing=vertical_spacing)
    )
    if drift_depth_scale != 1.0 and not passenger_service:
        from _christmas_railway import TRACK_CENTER, rail_surface_height

        xy = points[:, :2] - TRACK_CENTER[:2]
        bottom = rail_surface_height(np.linalg.norm(xy, axis=1), np.arctan2(xy[:, 1], xy[:, 0])) + 0.084
        points[:, 2] = bottom + drift_depth_scale * (points[:, 2] - bottom)
    volume_scale = sampling_scale**2 * vertical_sampling_scale * drift_depth_scale
    parcel_volume = reference_spacing**3 * volume_scale
    parcel_radius = reference_spacing * np.cbrt(volume_scale) / 2.0
    material = MPMParticleMaterialCfg(
        density=120.0,
        young_modulus=5.0e4,
        poisson_ratio=0.25,
        friction=0.45,
        damping=0.01,
        yield_pressure=500.0,
        tensile_yield_ratio=0.0,
        yield_stress=0.0,
        hardening=3.0,
        dilatancy=powder_dilatancy,
        softening_rate=0.0,
    )
    scene.snow_train = MPMObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{TRAIN_POWDER_PRIM}",
        spawn=MPMPointsCfg(
            positions=points.astype(np.float32).tolist(),
            mass=material.density * parcel_volume,
            radius=parcel_radius,
            material=material,
            visual_color=SNOW_COLOR,
            visual_material=snow_visual_material_cfg(),
            visible=grains_per_particle == 0,
        ),
        init_state=MPMObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )


def configure_festival_physics(physics) -> None:
    """Expose moving train parts and fixed railway supports to the snow solver."""
    from _christmas_train import TRAIN_PATTERN, TRAIN_SCENERY_COLLIDER_PATTERN, TRAIN_TRACK_PATTERN

    coupled = physics.solver_cfg
    rigid = next(entry for entry in coupled.entries if entry.name == "robots")
    railway_bodies = (TRAIN_PATTERN, TRAIN_TRACK_PATTERN, TRAIN_SCENERY_COLLIDER_PATTERN)
    rigid.bodies.extend(railway_bodies)
    for mapping in coupled.proxies:
        if mapping.source == "robots" and mapping.destination == "snow":
            mapping.bodies.extend(railway_bodies)


def add_festival_scenery(
    stage, *, passenger_service: bool = False, continuous_story: bool = False, simplify_colliders: bool = False
) -> dict:
    """Author unscaled signage and railway scenery."""
    from _christmas_branding import spawn_festival_branding
    from _christmas_train import add_train_scenery

    add_train_scenery(stage, passenger_service=passenger_service, simplify_colliders=simplify_colliders)
    if continuous_story:
        from _christmas_train_passengers import add_station_egress

        add_station_egress(stage)
    return spawn_festival_branding(stage)


class ChristmasFestival:
    """Own the train controls and festival visuals."""

    def __init__(
        self,
        sim,
        scene,
        branding: dict,
        *,
        station_stop: bool = False,
        controller=None,
        complete_lap: bool = False,
        continuous_story: bool = False,
    ):
        import warp as wp
        from _christmas_steam_exhaust import SteamExhaust
        from _christmas_train import TrainAnimation

        self._sim = sim
        self._scene = scene
        self._branding = branding
        self._continuous_story = continuous_story
        self._train = TrainAnimation(scene, station_stop=station_stop, complete_lap=complete_lap or continuous_story)
        self.light_show = None
        self._steam_exhaust = None
        if self._train.steam_drive is not None and sim.visualizers:
            self._steam_exhaust = SteamExhaust(sim, scene["train"], self._train.steam_drive)
        self._track_guide = None
        self._settle = TRAIN_SNOW_SETTLING_SECONDS
        self._passengers = None
        if station_stop:
            from _christmas_parade import PARADE_TRAIN_START_SECONDS
            from _christmas_track_guide import TrackGuide
            from _christmas_train_passengers import TRAIN_PASSENGER_DUCKS, ThroughTrainPassengers, TrainPassengers

            self._track_guide = TrackGuide(scene["train"])
            self._settle = PARADE_TRAIN_START_SECONDS
            if continuous_story:
                self._passengers = ThroughTrainPassengers(
                    sim, scene, controller, lap_train=self._train, boarding_start=24.0, departure_not_before=29.2
                )
            elif controller is not None:
                self._passengers = TrainPassengers(
                    scene, controller, names=TRAIN_PASSENGER_DUCKS, lap_train=self._train if complete_lap else None
                )
        self._powder_initial = None
        if "snow_train" in scene.deformable_objects:
            backend = sim.backend_manager.backend
            ((start, count),) = [
                value for path, value in backend.particle_ranges.items() if f"/{TRAIN_POWDER_PRIM}/" in path
            ]
            states = [backend.state_0, backend.state_1]
            states += [backend.solver.entry_state("snow", phase=phase) for phase in ("input", "output")]
            for state in states:
                wp.to_torch(state.mpm.particle_Jp)[start : start + count] = TRAIN_POWDER_INITIAL_JP
            self._powder_initial = scene["snow_train"].data.particle_state_w.torch[..., :3].clone()

    @property
    def passengers(self):
        """Return the active passenger choreography."""
        return self._passengers

    @property
    def train_route_angle(self) -> float:
        """Return the locomotive's azimuth with the dispatch turn preserved."""
        return self._train.route_angle

    def before_step(self, time: float, step: int = 0) -> None:
        """Set native motor targets and advance the festival cues."""
        from _christmas_branding import update_festival_branding

        if self._track_guide is not None:
            self._track_guide.update()
        if self._continuous_story:
            self._passengers.before_step(time, step)
            departure = self._passengers.departure_time_s
            self._train.update(0.0 if departure is None else max(0.0, time - departure))
            self.light_show.update(
                time,
                begin_hanging=self._passengers.near_porch,
                arm_switch=self._passengers.arm_switch,
            )
            self._passengers.switch_pressed = self.light_show.switch_pressed
        else:
            self._train.update(max(0.0, time - self._settle))
            if self._passengers is not None:
                self._passengers.before_step(time, step)
        update_festival_branding(self._branding, time)

    def update_visuals(self) -> None:
        """Publish chimney exhaust at render cadence."""
        if self._steam_exhaust is not None:
            self._steam_exhaust.publish(self._sim.get_physics_step_count() * self._sim.cfg.dt)

    def diagnostics(self) -> dict:
        """Measure solver motion, feedback, and actual snow displacement."""
        from _christmas_train import train_diagnostics

        return {
            "branding": self._branding["report"],
            "train": train_diagnostics(self._scene),
            "lap": self._train.lap_diagnostics() if self._continuous_story else None,
            "steam_drive": None if self._train.steam_drive is None else self._train.steam_drive.diagnostics(),
            "steam_exhaust": None if self._steam_exhaust is None else self._steam_exhaust.diagnostics(),
            "passengers": None if self._passengers is None else self._passengers.diagnostics(),
            "light_show": None if self.light_show is None else self.light_show.diagnostics(),
            "train_powder": self._powder_diagnostics(),
            "coupling": (
                "MJWarp and MPM exchange native proxy forces."
                if self._powder_initial is not None
                else "MJWarp solves rigid snow contacts."
            ),
        }

    def _powder_diagnostics(self) -> dict | None:
        if self._powder_initial is None:
            return None
        import torch

        state = self._scene["snow_train"].data.particle_state_w.torch
        particles, velocities = state[..., :3], state[..., 3:]
        offset = particles - self._powder_initial
        displacement = torch.linalg.vector_norm(offset, dim=-1)
        horizontal_displacement = torch.linalg.vector_norm(offset[..., :2], dim=-1)
        return {
            "particle_count": int(displacement.numel()),
            "state_finite": bool(torch.isfinite(state).all().item()),
            "settling_seconds_before_train_start": (
                self._passengers.departure_time_s if self._continuous_story else self._settle
            ),
            "height_range_m": [float(particles[..., 2].min().item()), float(particles[..., 2].max().item())],
            "mean_height_m": float(particles[..., 2].mean().item()),
            "mean_absolute_vertical_speed_m_s": float(velocities[..., 2].abs().mean().item()),
            "maximum_displacement_m": float(displacement.max().item()),
            "particles_displaced_over_2cm": int(torch.count_nonzero(displacement > 0.02).item()),
            "maximum_horizontal_displacement_m": float(horizontal_displacement.max().item()),
            "particles_horizontal_displacement_over_5cm": int(
                torch.count_nonzero(horizontal_displacement > 0.05).item()
            ),
            "initial_plastic_volume_ratio": TRAIN_POWDER_INITIAL_JP,
        }

    def close(self) -> None:
        """Release the task-owned renderer references."""
        if self._steam_exhaust is not None:
            self._steam_exhaust.close()
