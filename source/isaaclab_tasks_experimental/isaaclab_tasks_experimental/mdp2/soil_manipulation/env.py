# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP2 state teacher for shaping a settled bed toward a target surface."""

from functools import partial

import numpy as np
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv

from isaaclab.utils import replace
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.contrib.franka_sand_shaping.goals import heightmap_cell_centers, sample_shape_target
from isaaclab_tasks.contrib.franka_sand_shaping.height_field import HeightFieldSoil
from isaaclab_tasks.contrib.franka_sand_shaping.height_field_env import _apply_soil_wrench, _read_tcp
from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import (
    FLANGE_LINK,
    SHAPER_OFFSET,
    SHAPER_PAD_LENGTH,
    SHAPER_PAD_RADIUS,
    SHAPER_ROT,
    SHAPER_TCP,
)
from isaaclab_tasks.contrib.franka_sand_shaping.surface_goals import surface_goal_statistics

from .config import SHAPE, SoilManipulationEnvCfg


@wp.kernel(enable_backward=False)
def _restore_map(mask: wp.array[bool], source: wp.array2d[float], height: wp.array3d[float]):
    world, row, column = wp.tid()
    if mask[world]:
        height[world, row, column] = source[row, column]


@wp.kernel(enable_backward=False)
def _sample_target(
    mask: wp.array[bool],
    epoch: wp.array[wp.int64],
    goals: wp.array3d[float],
    target: wp.array3d[float],
):
    world, row, column = wp.tid()
    if mask[world]:
        item = (wp.int64(world) + wp.int64(1571) * epoch[world]) % wp.int64(goals.shape[0])
        target[world, row, column] = goals[item, row, column]


class SoilManipulationEnv(MDP2RLEnv):
    """Own the shared state terms and the analytic, GPU-resident soil step."""

    cfg: SoilManipulationEnvCfg
    reset_soil_capturable = True
    native_flat_file: str | None = None

    def _build(self, task, previous=None):
        if previous is None:
            self._init_teacher()
        if self.cfg.reset_bank is not None and "soil_bank" not in task.events:
            from .resets import reset_event

            bank = reset_event(
                self.cfg.reset_bank,
                record_visited=self.cfg.record_visited,
                native_flat_file=self.native_flat_file,
                step=self._curriculum_step,
                uniform_step=self.cfg.uniform_reset_step,
            )
            task = replace(task, events={**task.events, "soil_bank": bank})
        super()._build(task, previous)

    def _init_teacher(self):
        tray = self.cfg.scene.trays.spawn
        self._bed_x, self._bed_y = tray.bed_x, tray.bed_y
        self._bed_floor_z = tray.bed_floor_z
        self._rest_height = tray.sand_top_z - self._bed_floor_z
        self._height0 = torch.full(SHAPE, self._rest_height, device=self.device)
        if self.cfg.flat_state_file is not None:
            with np.load(self.cfg.flat_state_file, allow_pickle=False) as state:
                layout = (*self._bed_x, *self._bed_y, self._bed_floor_z, tray.sand_top_z)
                if not np.allclose(state["bed_layout"][:6], layout):
                    raise ValueError("The flat start must use the task's crate geometry.")
                surface = torch.as_tensor(state["flat_surface"], device=self.device)
                if surface.shape != SHAPE or not torch.isfinite(surface).all() or (surface < 0.0).any():
                    raise ValueError("Expected finite, nonnegative flat depths on the policy grid.")
                self._height0.copy_(surface)
        self._fine0 = self._height0.repeat_interleave(2, 0).repeat_interleave(2, 1)
        self.surface = self._height0.expand(self.num_envs, *SHAPE).clone()
        self.target = self.surface.clone()
        self._previous_surface = self.surface.clone()
        self._start_surface = self.surface.clone()
        self._reward = torch.zeros(self.num_envs, device=self.device)
        if not 0.0 <= self.cfg.partial_reward < 1.0:
            raise ValueError("The partial reward must be nonnegative and smaller than the completion reward.")
        self._partial = torch.zeros_like(self._reward)
        self._error = torch.zeros_like(self._reward)
        self._start_error = torch.ones_like(self._reward)
        self._potential = torch.zeros_like(self._reward)
        self._previous_potential = torch.zeros_like(self._reward)
        self._recordable = torch.zeros_like(self._reward)
        self._success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.invalid = torch.zeros_like(self._success)
        if self.cfg.uniform_reset_step < 0:
            raise ValueError("uniform_reset_step must be nonnegative.")
        self._curriculum_step = (
            torch.zeros(1, dtype=torch.int32, device=self.device) if self.cfg.uniform_reset_step else None
        )
        self._epoch = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._worlds = torch.arange(self.num_envs, device=self.device)
        if self.cfg.goal_split not in ("train", "heldout"):
            raise ValueError("goal_split must be 'train' or 'heldout'.")
        heldout = self.cfg.goal_split == "heldout"
        seed = 710213 if heldout else self._seed % (2**31 - 1)
        cells = heightmap_cell_centers(self._bed_x, self._bed_y, SHAPE, device=self.device)
        draws = torch.quasirandom.SobolEngine(10, scramble=True, seed=seed).draw_base2(12).to(self.device)
        start = cells.new_tensor((0.505, -0.015)).expand(len(draws), 2)
        changes = [
            sample_shape_target(cells, batch, xy, heldout=heldout)[0]
            for batch, xy in zip(draws.split(256), start.split(256), strict=True)
        ]
        self._goals = wp.from_torch(self._height0 + torch.cat(changes))

        self._backend = self.sim.backend_manager.backend
        model = self._backend.model
        flanges = sorted(
            (int(world), index)
            for index, (world, label) in enumerate(zip(model.body_world.numpy(), model.body_label, strict=True))
            if label.rsplit("/", 1)[-1] == FLANGE_LINK
        )
        if [world for world, _ in flanges] != list(range(self.num_envs)):
            raise ValueError("Expected one Panda flange in every soil world.")
        self._flanges = wp.array([index for _, index in flanges], dtype=wp.int32, device=self.device)
        origins = self.scene.env_origins + self.surface.new_tensor((0.0, 0.0, self._bed_floor_z))
        self._origins = wp.from_torch(origins.contiguous(), dtype=wp.vec3)
        self._rotation = wp.quat(*SHAPER_ROT)
        self._offset = wp.vec3(*SHAPER_OFFSET) + wp.quat_rotate(self._rotation, wp.vec3(*SHAPER_TCP))
        self.tool_pose = self.surface.new_zeros((self.num_envs, 7))
        self._native_pose = wp.from_torch(self.tool_pose)
        self._init_soil()
        self._bind_soil_fields()

    def _bind_soil_fields(self):
        views = {
            "surface": self.surface,
            "height": self._height,
            "target": self.target,
            "tool_pose": self.tool_pose,
            "success": self._success,
            "invalid": self.invalid,
            "reward": self._reward,
            "error": self._error,
            "partial": self._partial,
            "start_error": self._start_error,
            "potential": self._potential,
            "previous_potential": self._previous_potential,
            "recordable": self._recordable,
        }
        dimensions = {
            "surface": ("rows", "columns"),
            "target": ("rows", "columns"),
            "height": ("fine_rows", "fine_columns"),
            "tool_pose": ("pose_components",),
        }
        names = {
            dim: tuple(map(str, range(size)))
            for name, axes in dimensions.items()
            for dim, size in zip(axes, views[name].shape[1:], strict=True)
        }
        arrays = {name: ProxyArray(wp.from_torch(value)) for name, value in views.items()}
        fields = {
            name: mdp2.FieldSchema(dimensions.get(name, ()), value.warp.dtype, writable=name in ("height", "target"))
            for name, value in arrays.items()
        }
        self.scene_data._views["soil"] = arrays
        self.scene_data.schema.entities["soil"] = mdp2.EntitySchema(names, fields)

    def _init_soil(self):
        self.soil = HeightFieldSoil(
            self.num_envs,
            self._fine0.shape,
            self._bed_x,
            self._bed_y,
            self._rest_height,
            SHAPER_PAD_RADIUS,
            SHAPER_PAD_LENGTH,
            self.device,
            self.physics_dt,
            deterministic=self._backend.deterministic_mode != wp.DeterministicMode.NOT_GUARANTEED,
        )
        self._height = self.soil.height
        self._reaction = wp.from_torch(self.soil.reaction)
        manager = self.sim.backend_manager
        manager.register_pre_actuator_callback(self._advance_soil)
        manager.register_state_force_callback(self._apply_soil)

    def _read_pose(self):
        wp.launch(
            _read_tcp,
            self.num_envs,
            [
                self._backend.state_0.body_q,
                self._flanges,
                self._origins,
                self._offset,
                self._rotation,
                self._native_pose,
            ],
            device=self.device,
        )

    def _advance_soil(self):
        self._read_pose()
        self.soil.step(self._native_pose)

    def _apply_soil(self, state):
        wp.launch(
            _apply_soil_wrench,
            self.num_envs,
            [state.body_q, self._backend.model.body_com, self._flanges, self._offset, self._reaction, state.body_f],
            device=self.device,
        )

    def _read_surface(self):
        h, w = SHAPE
        self.surface.copy_(self._height.view(self.num_envs, h, 2, w, 2).mean((2, 4)))
        self.invalid.copy_(~torch.isfinite(self.surface).all((1, 2)) | ~torch.isfinite(self.tool_pose).all(1))

    def _simulate(self):
        super()._simulate()
        if self._curriculum_step is not None:
            self._curriculum_step.add_(1)
        self._update_teacher()

    def _update_teacher(self):
        self._read_pose()
        self._read_surface()
        settled = (self.surface - self._previous_surface).abs().amax((1, 2)) < 0.001
        self._previous_surface.copy_(self.surface)
        h, w = SHAPE
        x, y, z = self.tool_pose[:, :3].unbind(dim=-1)
        ix = ((x - self._bed_x[0]) * w / (self._bed_x[1] - self._bed_x[0])).long().clamp(0, w - 1)
        iy = ((y - self._bed_y[0]) * h / (self._bed_y[1] - self._bed_y[0])).long().clamp(0, h - 1)
        clear = z > self.surface[self._worlds, iy, ix] + SHAPER_PAD_RADIUS + 0.002
        error, match = surface_goal_statistics(self._start_surface, self.target, self.surface)
        self._error.copy_(1000.0 * error)
        self._previous_potential.copy_(self._potential)
        potential = (1.0 - error / self._start_error.clamp_min(1e-5)).clamp(-1.0, 1.0)
        self._potential.copy_(torch.where(self.invalid, 0.0, potential))
        self._success.copy_(match & clear & settled & ~self.invalid)
        self._reward.copy_(self._success / self.step_dt)
        joint_speed = self.scene["robot"].data.joint_vel.torch.abs().amax(1)
        changed = (self.surface - self._start_surface).abs().amax((1, 2)) >= 0.002
        # Credit only the final, released shape. A repeated cut/undo cycle earns no extra reward.
        improved = clear & settled & changed & ~match & ~self.invalid & (potential > 0.0)
        self._partial.copy_(torch.where(improved, potential * (self.cfg.partial_reward / self.step_dt), 0.0))
        self._recordable.copy_(improved & (joint_speed < 0.15))

    def _reset_work(self, mask, render=False):
        work = super()._reset_work(mask, render=render)
        # A sensed post-reset surface must be ready for the new episode's first observation.
        commit = next(
            index for index, (_, fn) in enumerate(work) if isinstance(fn, partial) and fn.func == self._commit
        )
        work.insert(commit + 1, (self.reset_soil_capturable, partial(self._finish_reset, mask)))
        return [(True, partial(self._prepare_reset, mask)), *work]

    def _prepare_reset(self, mask):
        active = mask.torch
        wp.launch(
            _sample_target,
            self.target.shape,
            [mask.warp, wp.from_torch(self._epoch), self._goals, wp.from_torch(self.target)],
            device=self.device,
        )
        self._epoch.add_(active)
        self._initialize_material_reset(mask)

    def _initialize_material_reset(self, mask):
        wp.launch(
            _restore_map,
            self._height.shape,
            [mask.warp, wp.from_torch(self._fine0), wp.from_torch(self._height)],
            device=self.device,
        )

    def _finish_reset(self, mask):
        self._read_pose()
        self._reset_soil(mask)
        active = mask.torch[:, None, None]
        self._previous_surface.copy_(torch.where(active, self.surface, self._previous_surface))
        self._start_surface.copy_(torch.where(active, self.surface, self._start_surface))
        start_error = (self.target - self.surface).abs().mean((1, 2))
        self._start_error.copy_(torch.where(mask.torch, start_error, self._start_error))
        self._potential.masked_fill_(mask.torch, 0.0)

    def _reset_soil(self, mask):
        active = mask.torch[:, None]
        self.soil.reaction.masked_fill_(active, 0.0)
        self.soil.previous_pose.copy_(torch.where(active, self.tool_pose, self.soil.previous_pose))
        self._read_surface()

    def step_buffers(self):
        return {**super().step_buffers(), "height": self._height, "target": self.target, "tool_pose": self.tool_pose}
