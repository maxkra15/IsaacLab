# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Goal-conditioned sand shaping with a Franka tool and coupled Newton MPM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import newton
import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import (
    MPMWorkingSetCfg,
    configure_mpm_sleeping,
    configure_mpm_working_set,
    defer_mpm_status_checks,
    reset_mpm_solver_state,
)

from isaaclab.envs import DirectRLEnv
from isaaclab.envs.common import VecEnvObs
from isaaclab.envs.reset import ResetStateSampler
from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat, quat_apply

from .goals import (
    heightmap_cell_centers,
    sample_achieved_displacements,
    sample_achieved_patterns,
    sample_surface_displacements,
)
from .overhead_observation import pack_surface_observation, visible_surface
from .sand_shaping_env_cfg import (
    ARM_JOINT_NAMES,
    FLANGE_LINK,
    MPM_ENTRY,
    SHAPER_FLANGE_RADIUS,
    SHAPER_LINK,
    SHAPER_OFFSET,
    SHAPER_PAD_LENGTH,
    SHAPER_PAD_RADIUS,
    SHAPER_PLATE,
    SHAPER_ROT,
    SHAPER_SHAFT,
    SHAPER_TCP,
    FrankaSandShapeWorkspaceEnvCfg,
    configure_mpm_capacities,
)
from .shape_reset_bank import MPM_SNAPSHOT_FIELDS, bed_layout, load_shape_reset_bank

_SHAPER_CLEARANCE = 0.004


class FrankaShaperArm:
    """Common Panda action, flange and TCP convention for each sand model."""

    def _init_arm(self) -> None:
        if (
            self.cfg.integrate_joint_targets or self.cfg.absolute_joint_positions
        ) and self.cfg.joint_position_step <= 0.0:
            raise ValueError("Rate-limited joint targets require a positive joint_position_step.")
        self.robot = self.scene["robot"]
        joint_ids, _ = self.robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
        self._joint_ids = torch.tensor(joint_ids, dtype=torch.int32, device=self.device)
        self._flange_id = self.robot.find_bodies(FLANGE_LINK)[0][0]
        if getattr(self.cfg, "overhead_camera_position", None) is not None:
            link_names = [f"panda_link{i}" for i in range(8)]
            link_ids, _ = self.robot.find_bodies(link_names, preserve_order=True)
            self._camera_link_ids = torch.tensor(link_ids, device=self.device)
        self._joint_limits = self.robot.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self._home_joints = self.robot.data.default_joint_pos.torch[:, self._joint_ids].clone()
        self._joint_target = self._home_joints.clone()
        self._tool_rotation = torch.tensor(SHAPER_ROT, device=self.device).expand(self.num_envs, -1)
        contact_point = torch.tensor(SHAPER_TCP, device=self.device).expand(self.num_envs, -1)
        self._tool_offset = torch.tensor(SHAPER_OFFSET, device=self.device) + quat_apply(
            self._tool_rotation, contact_point
        )

        self._actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)

    @property
    def tool_pose_e(self) -> torch.Tensor:
        """Tool contact-point position and XYZW orientation in each tray frame."""
        flange = self.robot.data.body_link_pose_w.torch[:, self._flange_id]
        position, rotation = combine_frame_transforms(
            flange[:, :3] - self.scene.env_origins, flange[:, 3:7], self._tool_offset, self._tool_rotation
        )
        return torch.cat((position, rotation), dim=-1)

    @property
    def surface_in_tray_frame(self) -> torch.Tensor:
        """Surface Z values in the same frame as the tool and overhead camera."""
        return self.surface

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if not self.cfg.absolute_joint_positions:
            actions = actions.clamp(-1.0, 1.0)
        self._actions.copy_(actions)
        joints = self.robot.data.joint_pos.torch[:, self._joint_ids]
        lower, upper = self._joint_limits.unbind(dim=-1)
        track_reference = self.cfg.integrate_joint_targets or self.cfg.absolute_joint_positions
        reference = self._joint_target if track_reference else joints
        if self.cfg.absolute_joint_positions:
            target = actions
        elif self.cfg.joint_position_step > 0.0:
            delta = actions * self.cfg.joint_position_step
            if self.cfg.integrate_joint_targets:
                # Limit further windup against contact. A zero command always holds,
                # even when an external force pushes the arm past the tracking bound.
                error = reference - joints
                delta = delta.clamp((-0.08 - error).clamp_max(0.0), (0.08 - error).clamp_min(0.0))
            target = reference + delta
        else:
            scale = torch.where(actions >= 0.0, upper - self._home_joints, self._home_joints - lower)
            target = self._home_joints + actions * scale
        max_step = min(self.cfg.joint_position_step, 0.08) if self.cfg.absolute_joint_positions else 0.08
        target = (reference + (target - reference).clamp(-max_step, max_step)).clamp(lower, upper)
        if self.cfg.tool_speed_limit:
            # Scale the joint step using the linearized motion bound for any point on the tool.
            jacobian = self.robot.data.body_link_jacobian_w.torch[:, self._flange_id - 1, :, self._joint_ids]
            delta = target - reference
            motion = (jacobian @ delta[..., None]).squeeze(-1)
            distance = motion[:, :3].norm(dim=-1) + SHAPER_FLANGE_RADIUS * motion[:, 3:].norm(dim=-1)
            scale = (self.cfg.tool_speed_limit * self.step_dt / distance.clamp_min(1.0e-6)).clamp_max(1.0)
            target = (reference + scale[:, None] * delta).clamp(lower, upper)
        self._joint_target.copy_(target)

    def observe_surface(self, tip: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return tray-frame soil heights and visibility from the configured overhead camera."""
        if self.cfg.overhead_camera_position is None:
            raise ValueError("Set overhead_camera_position to request a partially observed surface.")
        links = self.robot.data.body_link_pose_w.torch[:, self._camera_link_ids, :3] - self.scene.env_origins[:, None]
        return visible_surface(
            self.surface_in_tray_frame,
            self._cells,
            links,
            self.tool_pose_e if tip is None else tip,
            self.cfg.overhead_camera_position,
            self.cfg.overhead_camera_fov,
        )

    def _shape_map_observations(self):
        joints = self.robot.data.joint_pos.torch[:, self._joint_ids]
        # Make the held joint references observable in units of one command step.
        feedback = (
            (self._joint_target - joints) / self.cfg.joint_position_step
            if self.cfg.integrate_joint_targets or self.cfg.absolute_joint_positions
            else self._actions
        )
        velocity = self.robot.data.joint_vel.torch[:, self._joint_ids]
        tip = self.tool_pose_e
        if self.cfg.overhead_camera_position is not None:
            height, valid = self.observe_surface(tip)
            policy = pack_surface_observation(
                joints,
                velocity,
                feedback,
                tip,
                height,
                self.shape_task.target,
                valid,
                datum=self.cfg.scene.trays.spawn.sand_top_z,
            )
            return {"policy": policy}
        remaining = (
            1.0 - self.episode_length_buf / self.max_episode_length
            if self.cfg.observe_episode_time
            else self.surface.new_ones(self.num_envs)
        )
        return {
            "policy": self.shape_task.observations(
                self.surface_in_tray_frame,
                joints,
                velocity,
                feedback,
                tip,
                remaining,
            )
        }

    def _apply_action(self) -> None:
        self.robot.actuators.target_command.set_position_index(value=self._joint_target, joint_ids=self._joint_ids)

    def _init_tool_clearance(self, subcell_shape: tuple[int, int]) -> None:
        self._subcell_centers = heightmap_cell_centers(self._bed_x, self._bed_y, subcell_shape, device=self.device)
        self._subcell_half_size = self.surface.new_tensor(
            (
                (self._bed_x[1] - self._bed_x[0]) / (2 * subcell_shape[1]),
                (self._bed_y[1] - self._bed_y[0]) / (2 * subcell_shape[0]),
            )
        )
        shaft_z, shaft_radius, shaft_height = SHAPER_SHAFT
        plate_z, plate_radius, plate_height = SHAPER_PLATE
        self._shaper_center_z = self.surface.new_tensor(
            (SHAPER_PAD_RADIUS, shaft_z - SHAPER_TCP[2], plate_z - SHAPER_TCP[2])
        )
        self._shaper_axes = torch.tensor((1, 2, 2), dtype=torch.long, device=self.device)
        self._shaper_radius = self.surface.new_tensor((SHAPER_PAD_RADIUS, shaft_radius, plate_radius))
        self._shaper_half_length = self.surface.new_tensor((SHAPER_PAD_LENGTH, shaft_height, plate_height)) * 0.5

    def _shaper_clearance(
        self, pose_e: torch.Tensor | None = None, *, tops: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Lower bound on vertical separation from sand beneath each tool component, in meters."""
        tip, quaternion = (self.tool_pose_e if pose_e is None else pose_e).split((3, 4), dim=-1)
        rotation = matrix_from_quat(quaternion)
        up = rotation[:, :, 2]
        centers = tip[:, None] + self._shaper_center_z[None, :, None] * up[:, None]
        # The round pad has its long axis along tool Y. Both cylinders run along tool Z.
        vertical = rotation[:, 2, self._shaper_axes].abs()
        horizontal = (1.0 - vertical.square()).clamp_min(0.0).sqrt()
        radial_z = torch.cat((torch.ones_like(horizontal[:, :1]), horizontal[:, 1:]), dim=1)
        bottom = centers[:, :, 2] - self._shaper_half_length * vertical - self._shaper_radius * radial_z
        # Each disk encloses the full XY projection. Include grain radius and the requested
        # gap in XY so grains beside a nearly horizontal tool also prevent a false clearance.
        radius = self._shaper_radius + self._shaper_half_length * horizontal + self._particle_radius + _SHAPER_CLEARANCE
        # Clamping is distance-contracting. Using it for both exterior grains and the tool
        # preserves possible contacts in the edge bins, including just outside the tray.
        lower = self._subcell_centers[0, 0] - self._subcell_half_size
        upper = self._subcell_centers[-1, -1] + self._subcell_half_size
        xy = centers[..., :2].clamp(min=lower, max=upper)
        to_cell = ((xy[:, :, None, None] - self._subcell_centers).abs() - self._subcell_half_size).clamp_min(0.0)
        inside = to_cell.square().sum(-1) <= radius[:, :, None, None].square()
        if tops is None:
            tops = self._depth_layers.amax(1)
        local_top = torch.where(inside, tops[:, None], 0.0).amax((2, 3)) + self._bed_floor_z
        return (bottom - local_top).amin(1)


class FrankaSandShapeEnv(FrankaShaperArm, DirectRLEnv):
    """Excavate a target heightmap with seven Panda joint position commands.

    Heights are measured in meters above the fixed tray floor.
    """

    cfg: FrankaSandShapeWorkspaceEnvCfg

    @property
    def surface_in_tray_frame(self) -> torch.Tensor:
        return self.surface + self._bed_floor_z

    def _configure_mpm(self) -> None:
        configure_mpm_capacities(self.cfg)

    def _init_sim(self, render_mode: str | None = None, **kwargs) -> None:
        training_mpm = self.cfg.training_mpm_mode
        if training_mpm not in ("full", "sleeping", "compact", "paged"):
            raise ValueError(f"Unsupported SandShape training MPM mode {training_mpm!r}.")
        if training_mpm != "full" and self.cfg.streaming_capacity:
            raise ValueError("Adaptive SandShape training requires joint control and automatic reset-safe capacity.")
        if training_mpm != "full" and not self.cfg.sleeping.enabled:
            raise ValueError("Adaptive SandShape training requires particle sleeping to be enabled.")
        if training_mpm == "paged" and self.cfg.streaming_page_size <= 0:
            raise ValueError("Paged SandShape training requires a positive streaming_page_size.")
        workcell = self.cfg.scene.trays.spawn
        self._bed_x, self._bed_y = workcell.bed_x, workcell.bed_y
        # Allow a spill beyond the rim before terminating an escaped world.
        self._escape_x = max(0.96, max(map(abs, self._bed_x)) + 0.12)
        self._escape_y = max(0.96, max(map(abs, self._bed_y)) + 0.12)
        self._bed_floor_z, self._sand_top_z = workcell.bed_floor_z, workcell.sand_top_z
        self.cfg.observation_space = 2 * math.prod(self.cfg.heightmap_shape) + 35
        self._configure_mpm()
        if not hasattr(newton.solvers.SolverImplicitMPM, "set_particle_sleeping"):
            if self.cfg.streaming_capacity or training_mpm != "full":
                raise RuntimeError("Bounded sand shaping requires the native Newton MPM working-set build.")
            self.cfg.sim.physics.solver_cfg.entries[1].solver_cfg.reuse_grid_topology = False
        super()._init_sim(render_mode, **kwargs)
        self._init_arm()
        self.media = self.scene["media"]
        self._backend = self.sim.backend_manager.backend
        self._coupled = self._backend.solver
        self._mpm = self._coupled.solver(MPM_ENTRY)
        model = self._mpm.model
        self._tool_bodies = torch.tensor(
            [label.rsplit("/", 1)[-1] == SHAPER_LINK for label in model.body_label], device=self.device
        )
        self._body_world = wp.to_torch(model.body_world).long().clamp_min(0)
        self._particle_radius = wp.to_torch(self._mpm.model.particle_radius).amax()
        self._grain_mass = wp.to_torch(self._mpm.model.particle_mass).sum() / (
            self.num_envs * self.media.particles_per_object
        )
        self._streaming_prepared = False

        rows, columns = self.cfg.heightmap_shape
        self.surface = torch.zeros((self.num_envs, rows, columns), device=self.device)
        self.goal_surface = torch.zeros_like(self.surface)
        self._cells = heightmap_cell_centers(self._bed_x, self._bed_y, (rows, columns), device=self.device)
        self._init_shape_goals()
        self.surface_error = torch.zeros(self.num_envs, device=self.device)
        self._previous_error = torch.zeros_like(self.surface_error)
        self._invalid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._world_mask = torch.zeros(self._backend.model.world_count + 1, dtype=torch.bool, device=self.device)
        self._flat_arm_reset: dict[str, torch.Tensor] | None = None
        self._auto_reset = False

        if self.cfg.settle_at_home:
            # The expanded bed extends under the approach from the solver's initial joint pose.
            self.robot.write_joint_position_to_sim_index(position=self._home_joints, joint_ids=self._joint_ids)
            self.robot.write_joint_velocity_to_sim_index(
                velocity=torch.zeros_like(self._home_joints), joint_ids=self._joint_ids
            )
            _ = self.robot.data.body_link_pose_w
            reset_mpm_solver_state(self._backend, flags=newton.StateFlags.BODY)
        self._hold(math.ceil(self.cfg.settle_time / self.physics_dt))
        self._settled_particles, self._settled_history = self._capture_reset_material()
        self._update_surface()
        self._settled_surface = self.surface.clone()
        self._episode_flat_surface = self._settled_surface.clone()
        for goals in (self._goal_map, self._goal_library):
            if goals is not None and (self._settled_surface.amin(dim=0) + goals < 0.0).any():
                raise ValueError("A loaded goal extends below the tray floor.")
        self._shape_origin = self.tool_pose_e[:, :2].clone()
        self._sample_shape_goals(torch.arange(self.num_envs, device=self.device))
        if training_mpm != "full":
            self.prepare_streaming()
        self._update_surface()
        if self.cfg.goal_approach_weight:
            self._previous_goal_proximity.copy_(self._goal_proximity())
        self._shape_start_error.copy_(self.surface_error)
        self._previous_region_errors.copy_(self._region_errors)

    def _capture_reset_material(self) -> tuple[torch.Tensor | None, dict[str, torch.Tensor] | None]:
        """Save the settled bed for reset. Environments with an external material archive can omit both snapshots."""
        particles = self.media.data.particle_state_w.torch.clone()
        _, rows = self._shape_particle_rows(torch.arange(self.num_envs, device=self.device))
        settled = self._coupled.entry_state(MPM_ENTRY).mpm
        history = {f"mpm_{name}": wp.to_torch(getattr(settled, name))[rows] for name in MPM_SNAPSHOT_FIELDS}
        return particles, history

    def _init_shape_goals(self) -> None:
        if not math.isfinite(self.cfg.goal_depth) or not 0.002 <= self.cfg.goal_depth <= 0.025:
            raise ValueError("The shaping goal depth must be between 2 and 25 mm.")
        if not math.isfinite(self.cfg.tool_speed_limit) or self.cfg.tool_speed_limit < 0.0:
            raise ValueError("The tool speed limit must be finite and nonnegative.")
        if self.cfg.goal_curriculum_level is not None and self.cfg.goal_curriculum_level not in range(4):
            raise ValueError("The shaping goal curriculum level must be 0, 1, 2, 3, or None.")
        if self.cfg.goal_map_file and self.cfg.goal_library_file:
            raise ValueError("Choose either a fixed goal map or an achieved goal library.")
        self._goal_rng = torch.Generator(device=self.device)
        if self.cfg.seed is None:
            self._goal_rng.seed()
        else:
            self._goal_rng.manual_seed(self.cfg.seed)
        self._goal_map = None
        if self.cfg.goal_map_file is not None:
            delta = torch.from_numpy(np.load(self.cfg.goal_map_file, allow_pickle=False)).to(self.surface)
            if delta.shape != self.cfg.heightmap_shape or not torch.isfinite(delta).all():
                raise ValueError("The NPY goal must be a finite displacement map matching heightmap_shape.")
            if not (delta.min() < -0.002 and delta.max() > 0.002 and delta.abs().max() <= 0.035):
                raise ValueError("The goal must contain a cut and a pile, each between 2 and 35 mm.")
            if delta.sum().abs() > 0.05 * delta.abs().sum():
                raise ValueError("The cut and pile volumes must agree within 10 percent of their mean.")
            self._goal_map = delta
        self._pattern_library = None
        if self.cfg.pattern_stages < 1 or (self.cfg.pattern_stages > 1 and not self.cfg.goal_library_file):
            raise ValueError("Multi-stage SandShape requires a measured pattern library and a positive stage count.")
        self._goal_library = None
        if self.cfg.goal_library_file is not None:
            library = torch.from_numpy(np.load(self.cfg.goal_library_file, allow_pickle=False)).to(self.surface)
            if self.cfg.pattern_stages > 1:
                if library.ndim != 4 or library.shape[1:] != (self.cfg.pattern_stages, *self.cfg.heightmap_shape):
                    raise ValueError(
                        "Expected cumulative targets [pattern, stage, row, column] on the observation grid."
                    )
                increments = torch.diff(library, dim=1, prepend=torch.zeros_like(library[:, :1]))
                if not ((increments.amin(dim=(-2, -1)) < -0.002) & (increments.amax(dim=(-2, -1)) > 0.002)).all():
                    raise ValueError("Every pattern stage must add a measurable cut and fill.")
                self._pattern_library = library
                self._pattern_plan = self.surface.new_zeros((self.num_envs, *library.shape[1:]))
                self._pattern_origin = self.surface.clone()
                self._pattern_stage = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
                self._stages_completed = torch.zeros_like(self._pattern_stage)
                self._pattern_complete = torch.zeros_like(self._pattern_stage, dtype=torch.bool)
                self._flat_stage_successes = self.surface.new_zeros(())
                self._bank_stage_successes = self.surface.new_zeros(())
                self._prior_weights = self.surface.new_zeros(
                    (self.num_envs, self.cfg.pattern_stages, 2, *self.cfg.heightmap_shape)
                )
                self._prior_tolerance = self.surface.new_zeros((self.num_envs, self.cfg.pattern_stages, 2))
                self._retained_match = torch.ones_like(self._pattern_stage, dtype=torch.bool)
                library = library.flatten(0, 1)
            if library.ndim != 3 or library.shape[1:] != self.cfg.heightmap_shape or len(library) == 0:
                raise ValueError("The goal library must be a nonempty array of signed displacement maps.")
            if (
                not torch.isfinite(library).all()
                or not ((library.amin(dim=(1, 2)) < -0.002) & (library.amax(dim=(1, 2)) > 0.002)).all()
            ):
                raise ValueError("Every achieved goal needs finite values and at least 2 mm of cut and fill.")
            self._goal_library = library
        self._goal_work_area = None
        if self.cfg.goal_radii is not None:
            inner, outer = self.cfg.goal_radii
            if not 0 <= inner < outer:
                raise ValueError("Workspace goal radii must be nonnegative and ordered.")
            radius = self._cells.norm(dim=-1)
            self._goal_work_area = (self._cells[..., 0] >= 0) & (radius >= inner) & (radius <= outer)
            for source in (self._goal_map, self._goal_library):
                if source is not None and (source[..., ~self._goal_work_area] != 0).any():
                    raise ValueError("The goal footprint extends outside the forward tool workspace.")
        if not 0.0 <= self.cfg.reset_bank_probability <= 1.0:
            raise ValueError("The SandShape reset bank probability must be in [0, 1].")
        self._shape_reset_bank = None
        self._shape_bank_sampler = None
        self._shape_from_bank = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._requested_bank_state_ids = None
        self._bank_draw_remainder = self._initial_bank_phase()
        if self.cfg.reset_bank_file is not None and self.cfg.reset_bank_probability > 0:
            if self._goal_library is None:
                raise ValueError("Physical SandShape resets require joint control and an achieved-goal library.")
            self._shape_reset_bank = load_shape_reset_bank(
                self.cfg.reset_bank_file,
                self._goal_library,
                bed_layout(self.cfg),
                self.media.particles_per_object,
                len(self._joint_ids),
            )
            self._shape_bank_sampler = ResetStateSampler(
                self.cfg.reset_bank_sampler.replace(seed=self._goal_rng.initial_seed()),
                self.num_envs,
                len(self._shape_reset_bank["goal_index"]),
                self.device,
            )
        self._curriculum_level = torch.tensor(self.cfg.goal_curriculum_level or 0, device=self.device)
        self._episode_level = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._paired_goal = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._pair_match = torch.zeros_like(self._paired_goal)
        self._pair_initial_error = self.surface.new_zeros((self.num_envs, 2, 2))
        self._pair_attempts = self.surface.new_zeros(())
        self._pair_successes = self.surface.new_zeros(())
        self._level_attempts = torch.zeros((), device=self.device)
        self._level_successes = torch.zeros_like(self._level_attempts)
        self._flat_attempts = torch.zeros_like(self._level_attempts)
        self._flat_successes = torch.zeros_like(self._level_attempts)
        self._flat_level_sum = torch.zeros_like(self._level_attempts)
        self._bank_attempts = torch.zeros_like(self._level_attempts)
        self._bank_successes = torch.zeros_like(self._level_attempts)
        rows, cols = self.cfg.heightmap_shape
        subcell_shape = (2 * rows, 2 * cols)
        self._depth_layers = self.surface.new_zeros((self.num_envs, 2, *subcell_shape))
        self._init_tool_clearance(subcell_shape)
        self._shape_regions = torch.zeros(
            (self.num_envs, 3, *self.cfg.heightmap_shape), dtype=torch.bool, device=self.device
        )
        self._region_weights = self._shape_regions.float()
        self._region_coefficients = torch.tensor((0.4, 0.4, 0.2), device=self.device)
        self._region_errors = torch.zeros((self.num_envs, 3), device=self.device)
        self._initial_region_errors = torch.zeros_like(self._region_errors)
        self._previous_region_errors = torch.zeros_like(self._region_errors)
        self._shape_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._outside_bed_mass = torch.zeros(self.num_envs, device=self.device)
        self._previous_goal_proximity = torch.zeros_like(self._outside_bed_mass)
        self._shape_start_error = torch.zeros_like(self._outside_bed_mass)
        self._shape_surface_motion = torch.zeros_like(self._outside_bed_mass)

    def _draw_shape_goals(self, env_ids: torch.Tensor, levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._goal_library is not None:
            return sample_achieved_displacements(self._cells, self._goal_library, levels, generator=self._goal_rng)
        delta = sample_surface_displacements(
            self._cells,
            len(env_ids),
            self.cfg.goal_depth,
            generator=self._goal_rng,
            levels=levels,
            start_xy=self._shape_origin[env_ids],
        )
        return delta, torch.zeros_like(levels, dtype=torch.bool)

    def _sample_shape_goals(
        self, env_ids: torch.Tensor, delta: torch.Tensor | None = None, flat_surface: torch.Tensor | None = None
    ) -> None:
        self._paired_goal.index_fill_(0, env_ids.long(), False)
        if delta is None:
            if self._pattern_library is not None:
                self._pattern_plan[env_ids] = sample_achieved_patterns(
                    self._cells, self._pattern_library, len(env_ids), self._goal_work_area, generator=self._goal_rng
                )
                self._pattern_stage[env_ids] = 0
                self._pattern_origin[env_ids] = self._settled_surface[env_ids]
                delta = self._pattern_plan[env_ids, 0]
            elif self._goal_map is not None:
                delta = self._goal_map.expand(len(env_ids), -1, -1)
            else:
                levels = self._curriculum_level.expand(len(env_ids))
                if self.cfg.goal_curriculum_level is None:
                    # Revisit earlier objectives after promotion.
                    draws = torch.rand((2, len(env_ids)), generator=self._goal_rng, device=self.device)
                    levels = torch.where(draws[0] < 0.2, (draws[1] * levels).long(), levels)
                self._episode_level[env_ids] = levels
                delta, paired = self._draw_shape_goals(env_ids, levels)
                if self._goal_work_area is not None:
                    # Each entire footprint must fit, including both strokes of a paired goal.
                    # A level-zero demonstration provides a known reachable fallback.
                    for attempt in range(9):
                        rejected = (delta[:, ~self._goal_work_area] != 0).any(dim=1).nonzero().flatten()
                        if not len(rejected):
                            break
                        draw_levels = levels[rejected] if attempt < 8 else torch.zeros_like(rejected)
                        delta[rejected], paired[rejected] = self._draw_shape_goals(env_ids[rejected], draw_levels)
                        self._episode_level[env_ids[rejected]] = draw_levels
                self._paired_goal[env_ids] = paired
        flat_surface = self._settled_surface[env_ids] if flat_surface is None else flat_surface
        self._episode_flat_surface[env_ids] = flat_surface
        self.goal_surface[env_ids] = flat_surface + delta
        # Do not classify single-grain roughness in an achieved goal as intentional work.
        signs = torch.stack((-delta, delta), dim=1)
        peak = signs.amax(dim=(2, 3), keepdim=True)
        south, north = signs.split((self.surface.shape[1] // 2, (self.surface.shape[1] + 1) // 2), dim=2)
        stroke_peaks = torch.cat(
            [half.amax(dim=(2, 3), keepdim=True).expand_as(half) for half in (south, north)], dim=2
        )
        peak = torch.where(self._paired_goal[env_ids, None, None, None], stroke_peaks, peak)
        cut, fill = (signs > (0.15 * peak).clamp(0.001, 0.003).minimum(0.5 * peak)).unbind(dim=1)
        regions = torch.stack((cut, fill, ~(cut | fill)), dim=1)
        self._shape_regions[env_ids] = regions
        weights = regions / regions.sum(dim=(2, 3), keepdim=True).clamp_min(1)
        self._region_weights[env_ids] = weights
        errors = delta[:, None].abs() * weights
        self._initial_region_errors[env_ids] = errors.sum(dim=(2, 3))
        self._pair_initial_error[env_ids] = self._half_stroke_errors(errors)
        self._shape_success.index_fill_(0, env_ids.long(), False)

    def _set_pattern_stage(self, ids: torch.Tensor) -> None:
        """Target the cumulative geometry while scoring the new cut and fill separately."""
        stages = self._pattern_stage[ids]
        plan = self._pattern_plan[ids]
        increments = torch.diff(plan, dim=1, prepend=torch.zeros_like(plan[:, :1]))
        previous = self._pattern_plan[ids, (stages - 1).clamp_min(0)] * (stages > 0)[:, None, None]
        self._sample_shape_goals(
            ids, increments[torch.arange(len(ids), device=self.device), stages], self._pattern_origin[ids] + previous
        )
        signs = torch.stack((-increments, increments), dim=2)
        peak = signs.amax(dim=(-2, -1), keepdim=True)
        mask = signs > (0.15 * peak).clamp(0.001, 0.003).minimum(0.5 * peak)
        mask &= (
            torch.arange(plan.shape[1], device=self.device)[None, :, None, None, None]
            < stages[:, None, None, None, None]
        )
        weights = mask / mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
        self._prior_weights[ids] = weights
        self._prior_tolerance[ids] = 0.5 * (weights * signs).sum(dim=(-2, -1))

    def set_shape_pattern(
        self, displacements: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Set cumulative displacements relative to the current sand and return the updated policy observations.

        This changes only the goal. Continuous playback sets terminate_on_success=False and chooses an
        episode length large enough for its rollout. Targets have shape (worlds, stages, rows, columns), in meters.
        """
        if self._pattern_library is None:
            raise RuntimeError("Continuous pattern assignment requires a configured multi-stage shaping task.")
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        plan = torch.as_tensor(displacements, dtype=self.surface.dtype, device=self.device)
        if (
            plan.shape != (len(env_ids), self.cfg.pattern_stages, *self.cfg.heightmap_shape)
            or not torch.isfinite(plan).all()
        ):
            raise ValueError("Supply one finite cumulative goal sequence per selected environment.")
        increments = torch.diff(plan, dim=1, prepend=torch.zeros_like(plan[:, :1]))
        if not ((increments.amin(dim=(-2, -1)) < -0.002) & (increments.amax(dim=(-2, -1)) > 0.002)).all():
            raise ValueError("Every stage needs a measurable cut and fill.")
        if (plan + self.surface[env_ids, None] < 0).any() or (
            self._goal_work_area is not None and (plan[..., ~self._goal_work_area] != 0).any()
        ):
            raise ValueError("A requested cut extends outside the workspace or below the floor.")
        self._pattern_plan[env_ids] = plan
        self._pattern_origin[env_ids] = self.surface[env_ids]
        self._pattern_stage[env_ids] = 0
        self._stages_completed[env_ids] = 0
        self._pattern_complete[env_ids] = False
        self._set_pattern_stage(env_ids)
        self._refresh_pattern_errors(env_ids)
        return self._get_observations()

    @property
    def pattern_complete(self) -> torch.Tensor:
        """Whether each world has completed the final stage since its last goal assignment or reset."""
        return self._pattern_complete.clone()

    def _refresh_pattern_errors(self, ids: torch.Tensor) -> None:
        error = (self.goal_surface[ids] - self.surface[ids]).abs()
        if self._pattern_library is not None:
            prior_errors = (error[:, None, None] * self._prior_weights[ids]).sum(dim=(-2, -1))
            self._retained_match[ids] = (prior_errors <= self._prior_tolerance[ids]).all(dim=(1, 2))
        self._region_errors[ids] = (error[:, None] * self._region_weights[ids]).sum(dim=(-2, -1))
        self.surface_error[ids] = self._region_errors[ids] @ self._region_coefficients
        self._previous_region_errors[ids] = self._region_errors[ids]
        self._previous_goal_proximity[ids] = self._goal_proximity()[ids]
        self._previous_error[ids] = self.surface_error[ids]
        self._shape_start_error[ids] = self.surface_error[ids]

    def _record_shape_outcomes(self, env_ids: torch.Tensor, success: torch.Tensor) -> None:
        bank = self._shape_from_bank[env_ids]
        self._flat_attempts += (~bank).sum()
        self._flat_successes += (~bank & success).sum()
        self._flat_level_sum += (self._episode_level[env_ids] * ~bank).sum()
        self._bank_attempts += bank.sum()
        self._bank_successes += (bank & success).sum()
        if self._pattern_library is not None:
            completed = self._stages_completed[env_ids] > 0
            self._flat_stage_successes += (~bank & completed).sum()
            self._bank_stage_successes += (bank & completed).sum()
        paired = ~bank & self._paired_goal[env_ids]
        self._pair_attempts += paired.sum()
        self._pair_successes += (paired & success).sum()
        if (
            self.cfg.goal_curriculum_level is not None
            or self._goal_map is not None
            or self._pattern_library is not None
        ):
            return
        current = ~bank & (self._episode_level[env_ids] == self._curriculum_level)
        self._level_attempts += current.sum()
        self._level_successes += (current & success).sum()
        # Use disjoint batches of completed episodes, evaluated on the frontier only.
        window_full = self._level_attempts >= 32
        promote = window_full & (self._level_successes >= 0.35 * self._level_attempts)
        self._curriculum_level.add_(promote.long()).clamp_max_(3)
        self._level_attempts.masked_fill_(window_full, 0)
        self._level_successes.masked_fill_(window_full, 0)

    def _shape_reward(self) -> torch.Tensor:
        scale = self._initial_region_errors.clamp_min(0.002).clone()
        scale[:, 2] = self.cfg.goal_depth
        reward = ((self._previous_region_errors - self._region_errors) / scale) @ self._region_coefficients
        self._previous_region_errors.copy_(self._region_errors)
        if self.cfg.goal_approach_weight:
            proximity = self._goal_proximity()
            reward += self.cfg.goal_approach_weight * (proximity - self._previous_goal_proximity)
            self._previous_goal_proximity.copy_(proximity)
        return reward

    def _goal_proximity(self) -> torch.Tensor:
        """Measure normalized proximity of the tool tip to remaining cut or fill work."""
        tip = self.tool_pose_e[:, :3]
        remaining = (self.surface - self.goal_surface).abs() > min(0.002, self.cfg.goal_depth / 4)
        work = self._shape_regions[:, :2].any(dim=1) & remaining
        dxy_square = (self._cells - tip[:, None, None, :2]).square().sum(dim=-1)
        dz_square = (self.surface + self._bed_floor_z - tip[:, 2, None, None]).square()
        distance = torch.where(work, dxy_square + dz_square, torch.inf).amin(dim=(1, 2)).sqrt()
        distance = torch.where(work.any(dim=(1, 2)) & ~self._shape_matches_goal(), distance, 0.0)
        return 1.0 - torch.tanh(distance / 0.12)

    def _half_stroke_errors(self, errors: torch.Tensor) -> torch.Tensor:
        """Return cut and fill errors in each bed half for disjoint two-stroke targets."""
        south, north = errors[:, :2].split((self.surface.shape[1] // 2, (self.surface.shape[1] + 1) // 2), dim=2)
        return torch.stack((south.sum(dim=(2, 3)), north.sum(dim=(2, 3))), dim=1)

    def _shape_matches_goal(self) -> torch.Tensor:
        tolerance = 0.50 * self._initial_region_errors[:, :2]
        shape_match = (self._region_errors[:, :2] <= tolerance).all(dim=1)
        shape_match &= ~self._paired_goal | self._pair_match
        if self._pattern_library is not None:
            shape_match &= self._retained_match
        return shape_match & (self._region_errors[:, 2] <= 0.0035) & (self._outside_bed_mass <= 0.025)

    def _shape_particle_rows(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map the media object's particle order to both the parent and MPM entry states."""
        offsets = wp.to_torch(self.media._particle_offsets)[env_ids, None]
        rows = offsets + torch.arange(self.media.particles_per_object, device=self.device)
        mapping = wp.to_torch(self._coupled._entries[MPM_ENTRY].particle_global_to_local)
        return rows, mapping[rows].long()

    def get_shape_reset_snapshot(self, env_id: int = 0) -> dict[str, np.ndarray]:
        """Capture the arm, particles and live constitutive state of one full-bed shaping world."""
        if self._streaming_prepared or self._settled_particles is None:
            raise RuntimeError("Capturing a material snapshot requires full-bed MPM.")
        particles = self.media.data.particle_state_w.torch[env_id].clone()
        particles[:, :3] -= self.scene.env_origins[env_id]
        snapshot = {
            "particles": particles,
            "particle_radius_m": self._particle_radius,
            "grain_mass_kg": self._grain_mass,
            "surface": self.surface[env_id],
            "joint_position_all": self.robot.data.joint_pos.torch[env_id],
            "joint_velocity_all": self.robot.data.joint_vel.torch[env_id],
            "joint_position": self.robot.data.joint_pos.torch[env_id, self._joint_ids],
            "joint_velocity": self.robot.data.joint_vel.torch[env_id, self._joint_ids],
            "joint_target": self._joint_target[env_id],
            "action": self._actions[env_id],
            "flat_surface": self._episode_flat_surface[env_id],
        }
        _, rows = self._shape_particle_rows(torch.tensor([env_id], device=self.device))
        state = self._coupled.entry_state(MPM_ENTRY).mpm
        for name in MPM_SNAPSHOT_FIELDS:
            snapshot[f"mpm_{name}"] = wp.to_torch(getattr(state, name))[rows[0]]
        arrays = {name: value.detach().cpu().numpy().copy() for name, value in snapshot.items()}
        arrays["bed_layout"] = bed_layout(self.cfg)
        return arrays

    def _restore_shape_history(
        self, env_ids: torch.Tensor, history: dict[str, torch.Tensor] | None, source_rows: torch.Tensor
    ) -> None:
        if history is None:
            return
        parent_rows, entry_rows = self._shape_particle_rows(env_ids)
        buffers = (
            (self._backend.state_0, parent_rows),
            (self._backend.state_1, parent_rows),
            (self._coupled.entry_state(MPM_ENTRY, phase="input"), entry_rows),
            (self._coupled.entry_state(MPM_ENTRY, phase="output"), entry_rows),
        )
        written = set()
        for state, rows in buffers:
            if state is None or id(state) in written:
                continue
            for name in MPM_SNAPSHOT_FIELDS:
                wp.to_torch(getattr(state.mpm, name))[rows] = history[f"mpm_{name}"][source_rows]
            written.add(id(state))

    def _initial_bank_phase(self) -> float:
        # With one tray per rank, a random starting phase spreads early assisted resets across workers.
        if self._pattern_library is not None and 0 < self.cfg.reset_bank_probability < 1:
            return float(torch.rand((), generator=self._goal_rng, device=self.device))
        return 0.0

    def _select_bank_starts(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Credit completed assisted episodes, then allocate the configured share of fresh starts."""
        sampler = self._shape_bank_sampler
        sampler.reset(
            env_ids=env_ids,
            success=(self._shape_success if self._pattern_library is None else self._stages_completed > 0)
            if self._auto_reset
            else None,
            valid=self._shape_from_bank,
            state_ids=self._requested_bank_state_ids,
        )
        # Carry the fractional draw across asynchronous singleton resets. This guarantees the
        # flat-start fraction over episodes even when a bank episode finishes in a single step.
        quota = self._bank_draw_remainder + len(env_ids) * self.cfg.reset_bank_probability
        count = math.floor(quota)
        self._bank_draw_remainder = quota - count
        rows = torch.randperm(len(env_ids), generator=self._goal_rng, device=self.device)[:count]
        self._shape_from_bank[env_ids] = False
        self._shape_from_bank[env_ids[rows]] = True
        return rows, sampler.indices.torch[env_ids[rows]].long()

    def _hold(self, steps: int) -> None:
        manager = self.sim.backend_manager
        guarded = getattr(self._mpm, "step_status", None) is not None
        with defer_mpm_status_checks(manager) if guarded else nullcontext():
            for _ in range(steps):
                self._apply_action()
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(self.physics_dt)

    def prepare_streaming(self, *, working_set: MPMWorkingSetCfg | None = None) -> None:
        """Classify settled material and optionally install calibrated native buffers for a continuous rollout.

        Training sizes its particle buffers for simultaneous resets. A continuous rollout can supply
        measured particle, cell and leaf capacities after its initial full-bed reset.
        """
        if self._streaming_prepared:
            raise RuntimeError("The MPM evaluation layout has already been prepared.")
        manager = self.sim.backend_manager
        mode = self.cfg.training_mpm_mode
        capacity, page = self.cfg.streaming_capacity, self.cfg.streaming_page_size
        if working_set is not None and mode != "full":
            raise ValueError("Explicit rollout capacities require a full-MPM environment at preparation time.")
        if mode in ("compact", "paged"):
            page = 0 if mode == "compact" else page
            # A masked reset wakes every grain in the selected worlds. All worlds can reset together.
            alignment = max(1, page)
            capacity = ((self._mpm.model.particle_count + alignment - 1) // alignment) * alignment
        if working_set is None and capacity:
            working_set = MPMWorkingSetCfg(particle_capacity=capacity, page_size=page)
        if working_set is not None or mode == "sleeping":
            configure_mpm_sleeping(manager, self.cfg.sleeping, solver=self._mpm)
        self._hold(math.ceil((self.cfg.sleeping.sleep_time + 0.25) / self.physics_dt))
        if working_set is not None:
            configure_mpm_working_set(
                manager,
                working_set,
                solver=self._mpm,
                state=self._coupled.entry_state(MPM_ENTRY, phase="input"),
            )
        # The first step allocates/captures outside the timed comparison.
        self._hold(1)
        self._streaming_prepared = True
        self._update_surface()
        self._previous_error.copy_(self.surface_error)

    def _update_surface(self) -> None:
        particles = self.media.data.particle_pos_w.torch - self.scene.env_origins[:, None, :]
        x, y, z = particles.unbind(dim=-1)
        # Average four depth samples per shaping pixel. A single flying grain
        # then has one quarter of the leverage it has in a whole-pixel maximum.
        raster = self._depth_layers[:, 0]
        rows, columns = raster.shape[1:]
        ix = ((x - self._bed_x[0]) * columns / (self._bed_x[1] - self._bed_x[0])).floor().long()
        iy = ((y - self._bed_y[0]) * rows / (self._bed_y[1] - self._bed_y[0])).floor().long()
        in_bed = (ix >= 0) & (ix < columns) & (iy >= 0) & (iy < rows)
        valid = in_bed & torch.isfinite(z) & (z < self._sand_top_z + 0.05)
        indices = iy.clamp(0, rows - 1) * columns + ix.clamp(0, columns - 1)
        heights = (z + self._particle_radius - self._bed_floor_z).clamp_min(0.0)
        # The observation omits airborne and exterior grains. Keep their tops in a second
        # layer for clearance, binning exterior XY at the tray edge in the same scatter.
        indices = torch.where(valid, indices, indices + rows * columns)
        self._depth_layers.zero_().flatten(1).scatter_reduce_(1, indices, heights, reduce="amax")
        height = raster.view(self.num_envs, rows // 2, 2, columns // 2, 2).mean(dim=(2, 4))
        motion = (height - self.surface).abs()
        self._shape_surface_motion[:] = (motion[:, None] * self._region_weights[:, :2]).sum((2, 3)).amax(1)
        self.surface.copy_(height)
        height_error = (self.surface - self.goal_surface).abs()
        if self._pattern_library is not None:
            prior_errors = (height_error[:, None, None] * self._prior_weights).sum(dim=(-2, -1))
            self._retained_match[:] = (prior_errors <= self._prior_tolerance).all(dim=(1, 2))
        errors = height_error[:, None] * self._region_weights
        self._region_errors[:] = errors.sum(dim=(2, 3))
        self._pair_match[:] = (self._half_stroke_errors(errors) <= 0.5 * self._pair_initial_error).all(dim=(1, 2))
        self.surface_error[:] = self._region_errors @ self._region_coefficients
        self._outside_bed_mass[:] = (~in_bed).sum(dim=1) * self._grain_mass
        # Reset escaped worlds before far-away grains continue expanding the sparse grid.
        escaped = (x.abs() > self._escape_x) | (y.abs() > self._escape_y) | (z < -0.30) | (z > 0.8)
        self._invalid[:] = ~torch.isfinite(particles).all(dim=(1, 2)) | escaped.any(dim=1)

    def mpm_tool_wrench(self) -> torch.Tensor:
        """Return the latest sand-on-tool force and moment at the contact point in world axes."""
        state = self._coupled.entry_state(MPM_ENTRY)
        impulses, positions, collider_ids = self._mpm.collect_collider_impulses(state)
        ids = wp.to_torch(collider_ids).long()
        body_index = wp.to_torch(self._mpm.collider_body_index)
        bodies = body_index[ids.clamp(0, body_index.numel() - 1)].long()
        valid = (ids >= 0) & (ids < body_index.numel()) & (bodies >= 0) & self._tool_bodies[bodies.clamp_min(0)]
        world = self._body_world[bodies.clamp_min(0)]
        force = torch.where(valid[:, None], wp.to_torch(impulses) / self.physics_dt, 0.0)
        tip_w = self.tool_pose_e[:, :3] + self.scene.env_origins
        lever = torch.where(valid[:, None], wp.to_torch(positions) - tip_w[world], 0.0)
        wrench = torch.cat((force, torch.linalg.cross(lever, force)), dim=-1)
        return torch.zeros((self.num_envs, 6), device=self.device).index_add_(0, world, wrench)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        proprioception = (
            self.robot.data.joint_pos.torch[:, self._joint_ids],
            0.1 * self.robot.data.joint_vel.torch[:, self._joint_ids],
            self._actions,
        )
        proprioception += (self.tool_pose_e,)
        tip = self.tool_pose_e[:, :3]
        residual = self.goal_surface - self.surface
        # Vectors to the remaining cut and fill centers in the tray frame.
        # They are computed from the same two images available to the policy.
        remaining = torch.stack(((-residual).clamp_min(0), residual.clamp_min(0)), dim=1)
        remaining *= self._shape_regions[:, :2]
        # Center both vectors on the same neighborhood. With two strokes
        # the midpoint between them can have no work at all.
        distances = (self._cells - tip[:, None, None, :2]).square().sum(dim=-1)
        desired_change = (self.goal_surface - self._episode_flat_surface).abs()
        pending = remaining.amax(dim=1) > (0.5 * desired_change).clamp_min(0.001)
        seed = torch.where(pending, distances, torch.inf).flatten(1).argmin(dim=1)
        anchor = self._cells.flatten(0, 1)[seed]
        offsets = self._cells - anchor[:, None, None]
        local_weight = torch.exp(-offsets.square().sum(dim=-1) / (2 * 0.05**2))
        remaining *= torch.where(pending.any(dim=(1, 2))[:, None, None], local_weight, 1.0)[:, None]
        total = remaining.sum(dim=(2, 3), keepdim=True)
        weight = remaining / total.clamp_min(1.0e-6)
        xy = (weight[..., None] * self._cells).sum(dim=(2, 3))
        z = (weight * self.surface[:, None]).sum(dim=(2, 3)) + self._bed_floor_z
        vectors = (torch.cat((xy, z[..., None]), dim=-1) - tip[:, None]) / 0.12
        vectors = torch.where(total.flatten(2) > 1.0e-6, vectors, 0.0)
        nearest = distances.flatten(1).argmin(dim=1, keepdim=True)
        clearance = tip[:, 2:3] - self._bed_floor_z - self.surface.flatten(1).gather(1, nearest)
        proprioception += (vectors.flatten(1), clearance / 0.06)
        heightmaps = (
            (self.surface - self._episode_flat_surface).flatten(1) / self.cfg.goal_depth,
            (self.goal_surface - self.surface).flatten(1) / self.cfg.goal_depth,
        )
        return {"policy": torch.cat((*proprioception, *heightmaps), dim=-1)}

    def _get_rewards(self) -> torch.Tensor:
        reward = self._shape_reward()
        reward += self._shape_success & self.cfg.terminate_on_success
        self._previous_error.copy_(self.surface_error)
        if self._pattern_library is not None:
            self._stages_completed += self._shape_success & ~self._pattern_complete
            self._pattern_complete |= self._shape_success & (self._pattern_stage == self.cfg.pattern_stages - 1)
            self._advance_pattern(self._shape_success & (self._pattern_stage < self.cfg.pattern_stages - 1))
        return torch.where(self._invalid, -1.0, reward)

    def _advance_pattern(self, mask: torch.Tensor) -> None:
        advance = mask.nonzero().flatten()
        if len(advance):
            self._pattern_stage[advance] += 1
            self._set_pattern_stage(advance)
            self._refresh_pattern_errors(advance)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.extras.pop("log", None)
        self._update_surface()
        clear = self._shaper_clearance() > _SHAPER_CLEARANCE
        stable = self._shape_surface_motion < 0.0005
        self._shape_success.copy_(self._shape_matches_goal() & clear & stable & ~self._invalid)
        success = self._shape_success & self.cfg.terminate_on_success
        if self._pattern_library is not None:
            success &= self._pattern_stage == self.cfg.pattern_stages - 1
        return success | self._invalid, self.episode_length_buf >= self.max_episode_length - 1

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[VecEnvObs, dict]:
        """Reset the scene, optionally replaying one explicit bank row per world in an all-bank evaluation."""
        requested = None if options is None else options.get("bank_state_ids")
        if requested is not None:
            if self._shape_bank_sampler is None or self.cfg.reset_bank_probability != 1:
                raise ValueError("bank_state_ids require a loaded SandShape bank and reset_bank_probability=1.")
            requested = torch.as_tensor(requested, device=self.device)
            if requested.shape != (self.num_envs,) or requested.dtype not in (torch.int32, torch.int64):
                raise ValueError("bank_state_ids must contain one integer bank row per environment.")
            if ((requested < 0) | (requested >= self._shape_bank_sampler.num_states)).any():
                raise ValueError("A requested bank_state_ids row is outside the loaded bank.")
        if seed is not None:
            seed = self.seed(seed)
            self._goal_rng.manual_seed(seed)
            if self._shape_bank_sampler is not None:
                self._shape_bank_sampler.reseed(seed)
                self._bank_draw_remainder = self._initial_bank_phase()
            seed = None
        if requested is None:
            return super().reset(seed=seed, options=options)
        self._requested_bank_state_ids = requested
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self._requested_bank_state_ids = None

    def _reset_envs_from_buffer(self) -> torch.Tensor | None:
        self._auto_reset = True
        try:
            return super()._reset_envs_from_buffer()
        finally:
            self._auto_reset = False

    def _log_shape_reset(self, env_ids: Sequence[int]) -> None:
        bank = self._shape_reset_bank
        if self.common_step_counter:
            errors = self.surface_error[env_ids]
            goal_errors = self._region_errors[env_ids].mean(dim=0) * 1000.0
            initial_errors = self._shape_start_error[env_ids]
            progress = 1.0 - errors / initial_errors.clamp_min(1.0e-6)
            success = self._shape_success[env_ids]
            self.extras["log"] = {
                "Shape/goal_error_mm": 1000.0 * errors.mean(),
                "Shape/start_error_mm": 1000.0 * initial_errors.mean(),
                "Shape/relative_error_reduction": progress.mean(),
                "Shape/cut_error_mm": goal_errors[0],
                "Shape/fill_error_mm": goal_errors[1],
                "Shape/background_error_mm": goal_errors[2],
                "Shape/outside_bed_mass_g": 1000.0 * self._outside_bed_mass[env_ids].mean(),
                "Shape/goal_success": success.float().mean(),
                "Shape/surface_motion_mm": self._shape_surface_motion[env_ids].mean() * 1000.0,
                "Shape/invalid_end": self._invalid[env_ids].float().mean(),
            }
            if self._pattern_library is not None:
                self.extras["log"]["Shape/stages_completed"] = self._stages_completed[env_ids].float().mean()
                self.extras["log"]["Shape/first_stage_success"] = (self._stages_completed[env_ids] > 0).float().mean()
            if self._auto_reset:
                self._record_shape_outcomes(env_ids, success)
            if self._pattern_library is not None:
                self.extras["log"]["Shape/flat_first_stage_success"] = (
                    self._flat_stage_successes / self._flat_attempts.clamp_min(1)
                )
                self.extras["log"]["Shape/bank_assigned_stage_success"] = (
                    self._bank_stage_successes / self._bank_attempts.clamp_min(1)
                )
            self.extras["log"].update(
                {
                    "Shape/flat_goal_success": self._flat_successes / self._flat_attempts.clamp_min(1),
                    "Shape/flat_episode_count": self._flat_attempts.clone(),
                    "Shape/goal_level": self._flat_level_sum / self._flat_attempts.clamp_min(1),
                    "Shape/paired_goal_fraction": self._pair_attempts / self._flat_attempts.clamp_min(1),
                    "Shape/paired_goal_success": self._pair_successes / self._pair_attempts.clamp_min(1),
                    "Shape/paired_episode_count": self._pair_attempts.clone(),
                    "Shape/unlocked_goal_level": self._curriculum_level.float(),
                    "Shape/cut_reduction": (
                        1.0
                        - self._region_errors[env_ids, 0] / self._initial_region_errors[env_ids, 0].clamp_min(1.0e-6)
                    ).mean(),
                    "Shape/fill_reduction": (
                        1.0
                        - self._region_errors[env_ids, 1] / self._initial_region_errors[env_ids, 1].clamp_min(1.0e-6)
                    ).mean(),
                }
            )
            if bank is not None:
                self.extras["log"].update(
                    {
                        "Shape/bank_goal_success": self._bank_successes / self._bank_attempts.clamp_min(1),
                        "Shape/bank_episode_count": self._bank_attempts.clone(),
                        "Shape/bank_start_fraction": (
                            self._bank_attempts / (self._bank_attempts + self._flat_attempts).clamp_min(1)
                        ),
                    }
                )

    def _reset_idx(self, env_ids: Sequence[int]) -> None:
        self._log_shape_reset(env_ids)
        bank = self._shape_reset_bank
        super()._reset_idx(env_ids)
        joints = self.robot.data.default_joint_pos.torch[env_ids]
        joint_velocities = self.robot.data.default_joint_vel.torch[env_ids]
        particles = self._settled_particles[env_ids] if self._settled_particles is not None else None
        targets = joints[:, self._joint_ids]
        flat_env_ids = env_ids
        flat_rows = slice(None)
        if bank is not None:
            bank_rows, bank_indices = self._select_bank_starts(env_ids)
            bank_env_ids = env_ids[bank_rows]
            flat_rows = (~self._shape_from_bank[env_ids]).nonzero().flatten()
            flat_env_ids = env_ids[flat_rows]
            joints[bank_rows[:, None], self._joint_ids] = bank["joint_position"][bank_indices]
            joint_velocities[bank_rows[:, None], self._joint_ids] = bank["joint_velocity"][bank_indices]
            targets[bank_rows] = bank["joint_target"][bank_indices]
            if particles is not None:
                restored = bank["particles"][bank_indices]
                restored[..., :3] += self.scene.env_origins[bank_env_ids, None, :]
                particles[bank_rows] = restored
        flat = self._flat_arm_reset
        if flat is not None and len(flat_env_ids):
            rows = flat_rows[:, None] if bank is not None else flat_rows
            joints[rows, self._joint_ids] = flat["joint_position"]
            joint_velocities[rows, self._joint_ids] = flat["joint_velocity"]
            targets[flat_rows] = flat["joint_target"]
        self.robot.write_joint_position_to_sim_index(position=joints, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_velocities, env_ids=env_ids)
        self._joint_target[env_ids] = targets
        self.robot.actuators.target_command.set_position_index(
            value=self._joint_target[env_ids], joint_ids=self._joint_ids, env_ids=env_ids
        )
        if particles is not None:
            self.media.write_nodal_state_to_sim_index(particles, env_ids=env_ids)
        # Update link transforms before resetting the coupler's previous collider poses.
        _ = self.robot.data.body_link_pose_w
        self._world_mask.zero_()
        self._world_mask[env_ids] = True
        reset_mpm_solver_state(
            self._backend,
            world_mask=wp.from_torch(self._world_mask, dtype=wp.bool),
            flags=newton.StateFlags.BODY | newton.StateFlags.PARTICLE,
        )
        self._actions[flat_env_ids] = 0.0 if flat is None else flat["action"]
        if self._pattern_library is not None:
            self._stages_completed[env_ids] = 0
            self._pattern_complete[env_ids] = False
            self._prior_weights[env_ids] = 0.0
            self._prior_tolerance[env_ids] = 0.0
        if len(flat_env_ids):
            self._sample_shape_goals(flat_env_ids)
            self._restore_shape_history(flat_env_ids, self._settled_history, flat_env_ids)
        if bank is not None and len(bank_rows):
            self._actions[bank_env_ids] = bank["action"][bank_indices]
            self._episode_level[bank_env_ids] = 0
            goal_ids = bank["goal_index"][bank_indices]
            if self._pattern_library is None:
                self._sample_shape_goals(bank_env_ids, self._goal_library[goal_ids], bank["flat_surface"][bank_indices])
            else:
                self._pattern_plan[bank_env_ids] = self._pattern_library[goal_ids // self.cfg.pattern_stages]
                self._pattern_stage[bank_env_ids] = goal_ids % self.cfg.pattern_stages
                self._pattern_origin[bank_env_ids] = bank["flat_surface"][bank_indices]
                self._set_pattern_stage(bank_env_ids)
            self._restore_shape_history(bank_env_ids, bank, bank_indices)
        self._update_surface()
        if self.cfg.goal_approach_weight:
            self._previous_goal_proximity[env_ids] = self._goal_proximity()[env_ids]
        self._shape_start_error[env_ids] = self.surface_error[env_ids]
        self._previous_region_errors[env_ids] = self._region_errors[env_ids]
        self._previous_error[env_ids] = self.surface_error[env_ids]
