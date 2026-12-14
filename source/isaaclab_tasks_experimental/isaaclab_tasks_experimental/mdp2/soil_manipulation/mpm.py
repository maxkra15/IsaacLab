# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Coupled Newton soil for the shared MDP2 teacher, with a bounded particle archive."""

from functools import partial
from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp
from isaaclab_experimental.envs.mdp2_env_cfg import Stage, Step
from isaaclab_newton.physics import reset_mpm_solver_state

from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env import FrankaSandShapeEnv, FrankaShaperArm
from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import MPM_ENTRY, configure_sand_resolution
from isaaclab_tasks.contrib.franka_sand_shaping.streaming.cfg import FrankaSandStrokeEnvCfg
from isaaclab_tasks.contrib.franka_sand_shaping.streaming.compact_contacts import configure_contacts
from isaaclab_tasks.contrib.franka_sand_shaping.streaming.gpu_window import GpuWindow
from isaaclab_tasks.contrib.franka_sand_shaping.streaming.substrate import WindowSpec, install_window

from .config import SHAPE, SoilManipulationEnvCfg, SoilTeacherPPORunnerCfg
from .env import SoilManipulationEnv


def _page_soil(env):
    env._window.update()


@configclass
class MpmSoilManipulationEnvCfg(SoilManipulationEnvCfg):
    """Use the same robot and policy as the analytical task with bounded native MPM."""

    scene = replace(FrankaSandStrokeEnvCfg().scene, num_envs=2)
    sim = FrankaSandStrokeEnvCfg().sim
    flat_state_file = "datasets/franka_auer_crate/flat.npz"
    record_visited = False
    window_particle_capacity: int = 540_000
    footprint_capacity: int = 245_000
    sparse_reserve_per_world: tuple[int, int, int, int] = (131_072, 4_096, 256, 128)
    step = [Stage(_page_soil, capturable=False), Step.PHYSICS, Step.EVALUATE, Step.RESET]


@configclass
class MpmSoilTeacherPPORunnerCfg(SoilTeacherPPORunnerCfg):
    """Use the same policy and PPO as the analytical teacher, with a separate run name."""

    experiment_name = "franka_soil_mdp2_teacher_mpm"


class _MpmArchiveHost(FrankaShaperArm):
    """Supply the existing pager with geometry, particle views, and a surface raster."""

    _shape_particle_rows = FrankaSandShapeEnv._shape_particle_rows
    _map_only = True

    def __init__(self, env, cfg):
        self.cfg, self.scene, self.sim = cfg, env.scene, env.sim
        self.device, self.num_envs = env.device, env.num_envs
        self._init_arm()
        self.media = self.scene["media"]
        self._backend = self.sim.backend_manager.backend
        self._coupled = self._backend.solver
        self._mpm = self._coupled.solver(MPM_ENTRY)
        model = self._mpm.model
        self._particle_radius = wp.to_torch(model.particle_radius).amax()
        self._grain_mass = wp.to_torch(model.particle_mass).mean()
        tray = cfg.scene.trays.spawn
        self._bed_x, self._bed_y, self._bed_floor_z, self._sand_top_z = (
            tray.bed_x,
            tray.bed_y,
            tray.bed_floor_z,
            tray.sand_top_z,
        )
        self._escape_x = max(0.96, max(map(abs, self._bed_x)) + 0.12)
        self._escape_y = max(0.96, max(map(abs, self._bed_y)) + 0.12)
        self.surface = env.surface
        self._settled_surface = torch.empty_like(self.surface)
        self._episode_flat_surface = torch.empty_like(self.surface)
        self._depth_layers = self.surface.new_zeros((self.num_envs, 2, 2 * SHAPE[0], 2 * SHAPE[1]))
        self._outside_bed_mass = self.surface.new_zeros(self.num_envs)
        self._shape_surface_motion = torch.zeros_like(self._outside_bed_mass)
        self._invalid = env.invalid


def _mpm_workspace(cfg, spec):
    """Use the crate snapshot resolution and reserve sparse storage before scene construction."""
    with np.load(spec.snapshot_path, allow_pickle=False) as data:
        layout = data["bed_layout"]
    if layout.shape != (8,) or not np.isfinite(layout).all() or (layout[-2:] <= 0).any():
        raise ValueError("Expected a settled AUER crate snapshot with positive MPM resolution.")
    voxel, ppc = map(float, layout[-2:])
    workspace = FrankaSandStrokeEnvCfg(scene=cfg.scene, sim=cfg.sim, heightmap_shape=SHAPE)
    workspace.scene.media.spawn.particles_per_cell = ppc
    workspace.scene.env_spacing = 2 * round(1.0 / voxel) * voxel
    configure_sand_resolution(workspace, voxel)
    install_window(workspace, spec)
    media = next(entry for entry in workspace.sim.physics.solver_cfg.entries if entry.name == MPM_ENTRY).solver_cfg
    if "reuse_grid_topology" not in vars(newton.solvers.SolverImplicitMPM.Config()):
        media.reuse_grid_topology = False
    names = ("max_active_cell_count", "max_leaf_node_count", "max_lower_node_count", "max_upper_node_count")
    for name, capacity in zip(names, cfg.sparse_reserve_per_world, strict=True):
        if capacity < 1:
            raise ValueError(f"The per-world MPM {name} reserve must be positive.")
        setattr(media, name, capacity * cfg.scene.num_envs)
    material = workspace.scene.media.spawn.material
    if material.hardening != 0:
        raise ValueError("The archive requires non-hardening sand.")
    material.hardening_rate = material.softening_rate = 0.0
    configure_contacts(workspace)
    return workspace


class MpmSoilManipulationEnv(SoilManipulationEnv):
    """Train the shared full-state goal policy with coupled, streaming MPM."""

    reset_soil_capturable = False

    def __init__(self, cfg: MpmSoilManipulationEnvCfg, **kwargs):
        cfg = cfg.copy()
        device = torch.device(cfg.sim.device)
        if device.type != "cuda":
            raise ValueError("Streamed MPM requires a CUDA simulation device.")
        if cfg.record_visited:
            raise ValueError("MPM cannot record height-only resets without particle and material history.")
        if cfg.flat_state_file is None or not Path(cfg.flat_state_file).is_file():
            raise FileNotFoundError("Prepare a settled AUER crate snapshot and set env.flat_state_file to its path.")
        self.native_flat_file = cfg.flat_state_file
        self._mpm_spec = WindowSpec(cfg.window_particle_capacity, Path(cfg.flat_state_file))
        self._mpm_cfg = _mpm_workspace(cfg, self._mpm_spec)
        cfg.scene, cfg.sim = self._mpm_cfg.scene, self._mpm_cfg.sim
        with torch.cuda.device(device), wp.ScopedDevice(str(device)):
            super().__init__(cfg, **kwargs)

    def _init_soil(self):
        self._archive_host = _MpmArchiveHost(self, self._mpm_cfg)
        self._window = GpuWindow(
            self._archive_host, self._mpm_spec, footprint_capacity=self.cfg.footprint_capacity, sensor_aligned=True
        )
        self._height = self.surface
        self._window.check_status()
        self._world_mask = torch.zeros(self.num_envs + 1, dtype=torch.bool, device=self.device)
        self._world_mask_wp = wp.from_torch(self._world_mask)

    def _step_work(self):
        # The coupled sparse solver owns its physics capture. Dispatch its native
        # graphs outside the MDP2 capture that covers events and observations.
        self._physics_capturable = False
        return super()._step_work()

    def _read_surface(self):
        self._archive_host._update_surface()
        self.invalid.logical_or_(
            (self._archive_host._outside_bed_mass > 0.025) | ~torch.isfinite(self.tool_pose).all(1)
        )

    def _reset_work(self, mask, render=False):
        work = super()._reset_work(mask, render=render)
        # Committing joints runs coupled forward. Its single-world MPM path
        # reads the reset mask on the host, and a reset may clear solver faults.
        return [
            (False if isinstance(fn, partial) and fn.func == self._commit else capturable, fn)
            for capturable, fn in work
        ]

    def _commit(self, mask):
        self._check_mpm_status()
        super()._commit(mask)

    def _initialize_material_reset(self, mask):
        # Native material is restored by the eager archive reset after arm commit.
        pass

    def _reset_soil(self, mask):
        # This runs after the checked arm commit and restores the archive for the same mask.
        ids = mask.torch.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        self._world_mask[:-1].copy_(mask.torch)
        reset_mpm_solver_state(
            self._archive_host._backend,
            world_mask=self._world_mask_wp,
            flags=newton.StateFlags.BODY | newton.StateFlags.PARTICLE,
        )
        self._window.reset_from_source(ids, 0)
        # Both procedural and paired targets encode a change relative to the stored flat map.
        # The paged particle raster may differ from that map even before the first step.
        self.target[ids] = self.surface[ids] + (self.target[ids] - self._height0)

    def _check_mpm_status(self):
        self._archive_host._mpm.check_sparse_grid_rebuild_status()
        self._window.check_status()

    def step(self, action):
        transition = super().step(action)
        self._check_mpm_status()
        return transition
