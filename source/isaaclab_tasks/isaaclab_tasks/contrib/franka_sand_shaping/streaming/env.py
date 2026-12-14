# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Full-control tabletop with solver storage reserved per environment."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from isaaclab_newton.physics import defer_mpm_status_checks

from ..sand_shaping_env import FrankaSandShapeEnv
from ..sand_shaping_env_cfg import MPM_ENTRY, configure_sand_resolution
from .cfg import FrankaSandStrokeEnvCfg
from .gpu_window import GpuWindow
from .resets import load_reset_sources
from .substrate import WindowSpec, install_window


class BoundedFrankaWorkspace(FrankaSandShapeEnv):
    """Use a fixed MPM pool for either prescribed control replay or reinforcement learning."""

    def _configure_mpm(self) -> None:
        super()._configure_mpm()
        media = next(entry for entry in self.cfg.sim.physics.solver_cfg.entries if entry.name == MPM_ENTRY)
        names = ("max_active_cell_count", "max_leaf_node_count", "max_lower_node_count", "max_upper_node_count")
        for name, value in zip(names, self.cfg.sparse_reserve_per_world, strict=True):
            if value <= 0:
                raise ValueError(f"{name} per tabletop must be positive.")
            setattr(media.solver_cfg, name, value * self.cfg.scene.num_envs)

    def _capture_reset_material(self):
        # Each reset restores its source through the bounded tile archive.
        return None, None


class StreamedFranka(BoundedFrankaWorkspace):
    """GPU window lifecycle shared by both stroke and height-map control."""

    cfg: FrankaSandStrokeEnvCfg

    def __init__(self, cfg: FrankaSandStrokeEnvCfg, **kwargs):
        self.training_window = None
        self._rollout = None
        self._rollout_steps = 0
        self._collected = 0
        flat_path = Path(cfg.flat_state_file)
        if not flat_path.is_file():
            raise FileNotFoundError(
                f"The settled AUER tray snapshot {flat_path} is missing. Run "
                "scripts/environments/state_machine/prepare_franka_sand_stroke.py --output <path> "
                "and set flat_state_file to that path."
            )
        if (cfg.host_bank_file is None) != (cfg.goal_library_file is None):
            raise ValueError("Provide host_bank_file and goal_library_file together for physical reset sampling.")
        if cfg.reset_bank_file is not None:
            raise ValueError("Set host_bank_file for streamed reset sources.")
        if not 0 <= cfg.reset_bank_probability <= 1 or (cfg.reset_bank_probability and cfg.host_bank_file is None):
            raise ValueError("A nonzero reset_bank_probability requires a physical bank and must lie in [0, 1].")
        with np.load(flat_path, allow_pickle=False) as flat:
            layout = flat["bed_layout"]
        if layout.shape != (8,) or not np.isfinite(layout).all() or (layout[-2:] <= 0).any():
            raise ValueError("Expected a tabletop reset with positive voxel size and particles per cell.")
        voxel, ppc = map(float, layout[-2:])
        # Coarser emitters need fewer unique seed sites before the archive restores the actual bed.
        sparse_bed = voxel / ppc > 0.003001
        if cfg.window_particle_capacity is None:
            cfg.window_particle_capacity = 270_000
        if cfg.footprint_capacity is None:
            cfg.footprint_capacity = 90_000
        cfg.scene.media.spawn.particles_per_cell = ppc
        configure_sand_resolution(cfg, voxel)
        if sparse_bed and cfg.initial_site_limit is not None:
            cfg.initial_site_limit = min(cfg.initial_site_limit, 4096)
        cfg.scene.env_spacing = 2 * round(1.0 / voxel) * voxel
        material = cfg.scene.media.spawn.material
        if material.hardening != 0:
            raise ValueError("The tile archive requires non-hardening sand.")
        material.hardening_rate = material.softening_rate = 0.0
        spec = WindowSpec(cfg.window_particle_capacity, flat_path)
        install_window(cfg, spec)
        if cfg.rigid_contact_nodes_per_tray is not None or cfg.skip_mpm_proxy_broadphase:
            from .compact_contacts import configure_contacts

            configure_contacts(cfg)
        # Initialize on an emitter-sized scene. A staged bank targets the *full* bed, so its
        # particle state is installed in the archive after construction, never in the fixed slot pool.
        goal_file = cfg.goal_library_file
        cfg.goal_library_file = None
        cfg.pattern_stages = 1
        super().__init__(cfg, **kwargs)
        try:
            self.reset(seed=cfg.seed)
            self.training_window = GpuWindow(
                self,
                spec,
                footprint_capacity=cfg.footprint_capacity,
                compact_sources=cfg.compact_reset_sources,
                sensor_aligned=cfg.sensor_aligned_archive,
            )
            load_reset_sources(self, self.training_window, goal_file, cfg.host_bank_file, flat_path)
            self._install_command()
            self.training_window.check_status()
        except BaseException:
            self.close()
            raise

    def _restore_shape_history(self, env_ids, history, source_rows):
        if self.training_window is not None:
            labels = self._source_ids[source_rows] if history is not None and history is self._shape_reset_bank else 0
            self.training_window.reset_from_source(env_ids, labels)

    def _pre_physics_step(self, actions):
        self.training_window.update()
        super()._pre_physics_step(actions)

    @contextmanager
    def validate_rollouts(self, num_steps: int):
        """Defer status checks until each rollout ends. Eager resets check before native state can be cleared."""
        if self._rollout is not None or num_steps < 1:
            raise ValueError("Use one positive-length collection interval per environment.")
        with ExitStack() as stack:
            self._rollout = stack
            self._rollout_steps = num_steps
            self._collected = 0
            try:
                yield
                if self._collected:
                    stack.close()
                    self.training_window.check_status()
            finally:
                self._rollout = None

    def step(self, action):
        if self._rollout is not None and self._collected == 0:
            self._rollout.enter_context(
                defer_mpm_status_checks(self.sim.backend_manager, solvers=(self.training_window.mpm,))
            )
        result = super().step(action)
        if self._rollout is None:
            self.training_window.check_status()
        else:
            self._collected += 1
            if self._collected == self._rollout_steps:
                self._rollout.close()
                self.training_window.check_status()
                self._collected = 0
        return result

    def _reset_idx(self, env_ids):
        if self.training_window is not None:
            self.training_window.check_status()
        super()._reset_idx(env_ids)
