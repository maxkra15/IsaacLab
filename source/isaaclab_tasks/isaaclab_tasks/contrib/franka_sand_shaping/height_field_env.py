# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rigid Panda coupled to a GPU-resident conservative sand height field."""

from __future__ import annotations

import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

from isaaclab.envs import DirectRLEnv
from isaaclab.envs.reset import ResetStateSampler, ResetStateSamplerCfg
from isaaclab.envs.reset.sampling_scores_cfg import BetaSamplingScoreCfg
from isaaclab.utils import configclass, replace

from .goals import heightmap_cell_centers
from .height_field import HeightFieldSoil
from .sand_shaping_env import FrankaShaperArm
from .sand_shaping_env_cfg import (
    FLANGE_LINK,
    SHAPER_PAD_LENGTH,
    SHAPER_PAD_RADIUS,
    SHAPER_ROT,
    FrankaSandShapeSceneCfg,
    FrankaSandShapeWorkspaceEnvCfg,
)
from .shape_task import RESET_STAGE_NAMES, SoilShapeTask


@configclass
class FrankaHeightFieldEnvCfg(FrankaSandShapeWorkspaceEnvCfg):
    """Same Panda, tray, actuators and shaping goals without particle allocation."""

    scene = replace(FrankaSandShapeSceneCfg(num_envs=32, env_spacing=2.004), media=None)
    sim = replace(
        FrankaSandShapeWorkspaceEnvCfg().sim,
        physics=NewtonCfg(
            num_substeps=3,
            use_cuda_graph=True,
            collision_cfg=NewtonCollisionPipelineCfg(soft_contact_max=0),
            solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, integrator="implicitfast", njmax=256, nconmax=512),
        ),
    )
    observation_space = SoilShapeTask.observation_size((28, 32))
    episode_length_s = 8.0
    goal_split: str = "train"
    training_goals_file: str | None = None
    """Optional measured training displacements mixed equally with procedural goals."""
    require_pass_progress: bool = False
    """Enable two-pass completion for manually assigned physical evaluation targets."""
    overhead_camera_position: tuple[float, float, float] | None = None
    """Optional tray-frame XYZ of a down-looking depth camera for the policy observation."""
    overhead_camera_fov: tuple[float, float] = (80.0, 65.0)
    """Full field of view in degrees along tray X and Y."""
    shaping_discount: float = 0.99
    integrate_joint_targets = True
    capture_shape_step: bool = True
    is_finite_horizon = True
    compute_final_obs = True
    contact_reset_file: str | None = None
    """Optional bank of measured contact starts and their goals, with optional separate flat-start goals."""
    contact_reset_sgs: bool = False
    """Adapt bank selection to recent binary success, independently within each available reset stage."""
    binary_shape_reward: bool = False
    """Award one terminal reward for a sufficiently accurate, settled cut and deposit."""
    flexible_shape_receivers: bool = False
    """Score volume in the receiving region instead of exact pile shape there."""
    cut_only_shape: bool = False
    """Score the requested cut and limit extra excavation, with unassigned deposition."""
    flat_state_file: str | None = None
    """Use the measured MPM flat surface and arm reset when a matched snapshot is available."""


@configclass
class FrankaSoilManipulationEnvCfg(FrankaHeightFieldEnvCfg):
    """Excavate goal-conditioned cuts using a direct, 15 Hz joint controller."""

    decimation = 8
    episode_length_s = 64.0 / 15.0
    observation_space = SoilShapeTask.observation_size((28, 32), cut_only=True)
    binary_shape_reward = True
    cut_only_shape = True
    reset_bank_probability = 1.0


@wp.kernel
def _read_tcp(
    body_q: wp.array[wp.transform],
    flanges: wp.array[int],
    origins: wp.array[wp.vec3],
    offset: wp.vec3,
    rotation: wp.quat,
    pose: wp.array2d[float],
):
    world = wp.tid()
    body_pose = body_q[flanges[world]]
    position = wp.transform_point(body_pose, offset) - origins[world]
    orientation = wp.transform_get_rotation(body_pose) * rotation
    for axis in range(3):
        pose[world, axis] = position[axis]
    for axis in range(4):
        pose[world, axis + 3] = orientation[axis]


@wp.kernel
def _apply_soil_wrench(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    flanges: wp.array[int],
    offset: wp.vec3,
    reaction: wp.array2d[float],
    body_f: wp.array[wp.spatial_vector],
):
    world = wp.tid()
    body = flanges[world]
    force = wp.vec3(reaction[world, 0], reaction[world, 1], reaction[world, 2])
    lever = wp.quat_rotate(wp.transform_get_rotation(body_q[body]), offset - body_com[body])
    body_f[body] = body_f[body] + wp.spatial_vector(force, wp.cross(lever, force))


class FrankaHeightFieldEnv(FrankaShaperArm, DirectRLEnv):
    """The native rigid step samples actual flange motion and applies the soil reaction."""

    def _init_sim(self, render_mode=None, **kwargs):
        if (
            self.cfg.flexible_shape_receivers or self.cfg.cut_only_shape
        ) and self.cfg.overhead_camera_position is not None:
            raise ValueError("Masked shape goals require full surface observations.")
        self.cfg.observation_space = SoilShapeTask.observation_size(
            self.cfg.heightmap_shape,
            overhead=self.cfg.overhead_camera_position is not None,
            flexible_receivers=self.cfg.flexible_shape_receivers,
            cut_only=self.cfg.cut_only_shape,
        )
        super()._init_sim(render_mode, **kwargs)
        self._init_arm()
        workcell = self.cfg.scene.trays.spawn
        self._bed_x, self._bed_y = workcell.bed_x, workcell.bed_y
        self._bed_floor_z = workcell.bed_floor_z
        self._particle_radius = 0.0
        h, w = self.cfg.heightmap_shape
        fine = (2 * h, 2 * w)
        self.soil = HeightFieldSoil(
            self.num_envs,
            fine,
            self._bed_x,
            self._bed_y,
            workcell.sand_top_z - self._bed_floor_z,
            SHAPER_PAD_RADIUS,
            SHAPER_PAD_LENGTH,
            self.device,
            self.physics_dt,
        )
        self.surface = self.soil.height.new_full((self.num_envs, h, w), workcell.sand_top_z)
        self._initial_surface = self.surface[0].clone()
        self._initial_arm = None
        if self.cfg.flat_state_file is not None:
            with np.load(self.cfg.flat_state_file, allow_pickle=False) as data:
                layout = np.asarray((*self._bed_x, *self._bed_y, self._bed_floor_z, workcell.sand_top_z))
                if "bed_layout" not in data or not np.allclose(data["bed_layout"][:6], layout):
                    raise ValueError("The height-field start must describe the same tabletop geometry.")
                key = "surface" if "surface" in data else "flat_surface"
                raw = torch.as_tensor(data[key], device=self.device)
                # Native MPM snapshots store column height above the crate floor.
                if "particles" in data:
                    raw = raw + self._bed_floor_z
                if raw.shape != (h, w) or not torch.isfinite(raw).all() or (raw < self._bed_floor_z).any():
                    raise ValueError("Expected the canonical tabletop surface in metres on the observation grid.")
                self._initial_surface.copy_(raw)
                self._initial_arm = {
                    k: torch.as_tensor(data[k], device=self.device).reshape(1, len(self._joint_ids))
                    for k in ("joint_position", "joint_velocity", "joint_target", "action")
                }
        self._initial_fine = (self._initial_surface - self._bed_floor_z).repeat_interleave(2, 0).repeat_interleave(2, 1)
        self._init_tool_clearance(fine)
        self._cells = heightmap_cell_centers(self._bed_x, self._bed_y, (h, w), device=self.device)
        self.shape_task = SoilShapeTask(
            self._cells,
            self.num_envs,
            seed=self.cfg.seed or 0,
            split=self.cfg.goal_split,
            discount=self.cfg.shaping_discount,
            training_goals_file=self.cfg.training_goals_file,
            require_pass_progress=self.cfg.require_pass_progress,
            binary_reward=self.cfg.binary_shape_reward,
            flexible_receivers=self.cfg.flexible_shape_receivers,
            cut_only=self.cfg.cut_only_shape,
        )
        self._contact_bank = None
        self._contact_sampler = None
        self._auto_reset = False
        if self.cfg.contact_reset_sgs and self.cfg.contact_reset_file is None:
            raise ValueError("Success-guided sampling requires a measured contact reset bank.")
        if self.cfg.contact_reset_file is not None:
            if self.cfg.require_pass_progress or self.cfg.training_goals_file:
                raise ValueError("The contact bank supplies complete paired goals for both flat and contact starts.")
            if not 0.0 <= self.cfg.reset_bank_probability <= 1.0:
                raise ValueError("reset_bank_probability must be in [0, 1].")
            self._contact_bank = self._load_contact_starts(self.cfg.contact_reset_file)
            self.shape_task.enable_contact_statistics()
            self.contact_start = self.shape_task.contact_start
            # Each tray's nth episode draws the same row for flat and contact control experiments,
            # independently of the order in which other trays finish.
            sampler = torch.quasirandom.SobolEngine(2, scramble=True, seed=self.cfg.seed or 0)
            self._contact_draws = sampler.draw_base2(15).to(self.device)
            self._contact_draw_index = torch.arange(self.num_envs, device=self.device)
            if self.cfg.contact_reset_sgs:
                # The normalized Beta score is 2*sqrt(p*(1-p)) when kappa=1.
                score = BetaSamplingScoreCfg(target=0.5, kappa=1.0, weight=0.5)
                config = ResetStateSamplerCfg(scores=[score], seed=self.cfg.seed or 0)
                num_stages = 1
                groups = None
                catalog = None
                if "reset_stage" in self._contact_bank:
                    num_stages = len(RESET_STAGE_NAMES)
                    stages = self._contact_bank["reset_stage"].cpu()
                    counts = stages.bincount(minlength=num_stages)
                    if not (counts == len(stages) // num_stages).all():
                        raise ValueError("Success-guided sampling requires equal bank counts in all reset stages.")
                    groups = torch.arange(self.num_envs, dtype=torch.int32, device=self.device).remainder(num_stages)
                    catalog = stages.argsort(stable=True).to(self.device)
                self._contact_sampler = ResetStateSampler(
                    config,
                    self.num_envs,
                    len(self._contact_bank["height"]),
                    self.device,
                    group_ids=groups,
                    num_groups=num_stages,
                    state_ids=catalog,
                )
            if "reset_stage" in self._contact_bank:
                self.shape_task.enable_stage_statistics()
            if "reset_kind" in self._contact_bank:
                self._reset_kind = torch.zeros(self.num_envs, dtype=torch.uint8, device=self.device)
        self._previous_surface = self.surface.clone()
        self._map_tip = self.tool_pose_e.clone()
        self._map_graph = None

        # Resolve native flange indices once. The force callback sees the
        # solver's current state even when its substeps alternate state buffers.
        manager = self.sim.backend_manager
        self._backend = manager.backend
        model = self._backend.model
        by_world = sorted(
            (int(world), i)
            for i, (world, name) in enumerate(zip(model.body_world.numpy(), model.body_label, strict=True))
            if name.rsplit("/", 1)[-1] == FLANGE_LINK
        )
        if [world for world, _ in by_world] != list(range(self.num_envs)):
            raise RuntimeError("Expected exactly one Panda flange per native Newton world.")
        self._flanges = wp.array([index for _, index in by_world], dtype=wp.int32, device=model.device)
        # Native contact heights are measured above the bed floor.
        origins = self.scene.env_origins + self.surface.new_tensor((0.0, 0.0, self._bed_floor_z))
        self._origins = wp.from_torch(origins.contiguous(), dtype=wp.vec3)
        self._offset = wp.vec3(*self._tool_offset[0].tolist())
        self._rotation = wp.quat(*SHAPER_ROT)
        self._native_pose = wp.zeros((self.num_envs, 7), dtype=float, device=model.device)
        self._reaction = wp.from_torch(self.soil.reaction)
        self.soil.previous_pose.copy_(self.tool_pose_e)
        self.soil.previous_pose[:, 2] -= self._bed_floor_z
        manager.register_pre_actuator_callback(self._advance_soil)
        manager.register_state_force_callback(self._apply_soil)

    def _load_contact_starts(self, path):
        with np.load(path, allow_pickle=False) as data:
            bounds = (*self._bed_x, *self._bed_y, self._bed_floor_z)
            if not np.allclose(data["bed_bounds"], bounds) or not np.isclose(data["control_dt"], self.step_dt):
                raise ValueError("The contact bank must use the same tray and control interval.")
            if not np.allclose(data["flat_surface"], self._initial_surface.cpu().numpy(), atol=1e-6, rtol=0.0):
                raise ValueError("The contact bank and configured flat snapshot describe different beds.")
            n = len(data["case_id"])
            shapes = {
                "height": self.soil.height.shape[1:],
                "target": self.surface.shape[1:],
                "joint_position": (7,),
                "joint_velocity": (7,),
                "joint_target": (7,),
                "action": (7,),
                "previous_pose": (7,),
                "reaction": (3,),
            }
            if "goal_initial_surface" in data:
                shapes["goal_initial_surface"] = self.surface.shape[1:]
            bank = {}
            for name, tail in shapes.items():
                array = data[name]
                if not n or array.shape != (n, *tail) or array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError(f"Invalid physical contact bank array: {name}.")
                bank[name] = torch.as_tensor(array, device=self.device)
            if "reset_kind" in data:
                kind = data["reset_kind"]
                if kind.shape != (n,) or kind.dtype != np.uint8 or (kind > 1).any():
                    raise ValueError("Expected uint8 reset kinds (0 for near-bed, 1 for in-contact).")
                bank["reset_kind"] = torch.as_tensor(kind, device=self.device)
            if "reset_stage" in data:
                stage = data["reset_stage"]
                if (
                    stage.shape != (n,)
                    or not np.issubdtype(stage.dtype, np.integer)
                    or np.any((stage < 0) | (stage >= len(RESET_STAGE_NAMES)))
                ):
                    raise ValueError("Expected one valid integer reset stage per bank row.")
                bank["reset_stage"] = torch.as_tensor(stage.astype(np.int64), device=self.device)
            if "flat_targets" in data:
                flat_targets = data["flat_targets"]
                if (
                    flat_targets.ndim != 3
                    or flat_targets.shape[1:] != self.surface.shape[1:]
                    or len(flat_targets) == 0
                    or flat_targets.dtype != np.float32
                    or not np.isfinite(flat_targets).all()
                    or (flat_targets < self._bed_floor_z).any()
                ):
                    raise ValueError("Expected nonempty, finite flat-start targets on the same height grid.")
                bank["flat_targets"] = torch.as_tensor(flat_targets, device=self.device)
        requires_contact = bank["reset_kind"] == 1 if "reset_kind" in bank else True
        if ((bank["reaction"][:, 2] <= 0) & requires_contact).any() or (bank["height"] < 0).any():
            raise ValueError("Contact rows require positive soil reaction and all column heights must be nonnegative.")
        if "reset_kind" in bank or "goal_initial_surface" in bank:
            # Equal-area averages preserve volume between the simulation and observation grids.
            average_height = bank["height"].mean((-1, -2), dtype=torch.float64) + self._bed_floor_z
            average_target = bank["target"].mean((-1, -2), dtype=torch.float64)
            if (bank["target"] < self._bed_floor_z).any() or not torch.allclose(
                average_height, average_target, rtol=0.0, atol=1.0e-6
            ):
                raise ValueError("Measured targets must stay above the floor and conserve the height-field volume.")
            if "goal_initial_surface" in bank:
                reference = bank["goal_initial_surface"]
                average_reference = reference.mean((-1, -2), dtype=torch.float64)
                if (reference < self._bed_floor_z).any() or not torch.allclose(
                    average_reference, average_target, rtol=0.0, atol=1.0e-6
                ):
                    raise ValueError("Goal references must stay above the floor and conserve the target volume.")
        return bank

    def _advance_soil(self):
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
            device=self._native_pose.device,
        )
        self.soil.step(self._native_pose)

    def _apply_soil(self, state):
        wp.launch(
            _apply_soil_wrench,
            self.num_envs,
            [state.body_q, self._backend.model.body_com, self._flanges, self._offset, self._reaction, state.body_f],
            device=self._native_pose.device,
        )

    def _get_observations(self):
        return self._shape_map_observations()

    def _evaluate_map(self):
        h, w = self.cfg.heightmap_shape
        self.surface.copy_(self.soil.height.view(self.num_envs, h, 2, w, 2).mean((2, 4)) + self._bed_floor_z)
        pose = self._map_tip
        invalid = ~torch.isfinite(self.surface).all((1, 2)) | ~torch.isfinite(pose).all(1)
        settled = (self.surface - self._previous_surface).abs().amax((1, 2)) <= 0.0015
        self._previous_surface.copy_(self.surface)
        clear = self._shaper_clearance(pose, tops=self.soil.height) > 0.004
        timeout = self.episode_length_buf >= self.max_episode_length
        reward, success = self.shape_task.advance(self.surface, clear, settled, invalid, timeout)
        metrics = self.shape_task.metrics(success, self.shape_task.invalid)
        if self.cfg.binary_shape_reward:
            metrics["shape_clear_settled"] = clear & settled
        if self._contact_bank is not None:
            metrics["shape_contact_start"] = self.contact_start.clone()
            if "reset_kind" in self._contact_bank:
                metrics["shape_reset_kind"] = self._reset_kind.clone()
            if self.shape_task.reset_stage is not None:
                metrics["shape_reset_stage"] = self.shape_task.reset_stage.clone()
        return reward, success | self.shape_task.invalid, timeout, metrics

    def _get_dones(self):
        self._map_tip.copy_(self.tool_pose_e)
        if self.cfg.capture_shape_step and self.surface.is_cuda:
            if self._map_graph is None:
                self._map_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._map_graph):
                    self._map_output = self._evaluate_map()
            self._map_graph.replay()
            result = self._map_output
        else:
            result = self._evaluate_map()
        self._shape_reward, terminated, timeout, metrics = result
        self.extras.update(metrics)
        return terminated, timeout

    def _get_rewards(self):
        return self._shape_reward

    def _reset_envs_from_buffer(self):
        self._auto_reset = True
        try:
            return super()._reset_envs_from_buffer()
        finally:
            self._auto_reset = False

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = torch.as_tensor(env_ids, dtype=torch.int32, device=self.device)
        count = len(ids)
        q = self._home_joints[ids]
        v = self.robot.data.default_joint_vel.torch[ids][:, self._joint_ids]
        self._joint_target[ids] = q
        self._actions[ids] = 0.0
        if self._initial_arm is not None:
            q = self._initial_arm["joint_position"].expand(count, -1).contiguous()
            v = self._initial_arm["joint_velocity"].expand(count, -1).contiguous()
            self._joint_target[ids] = self._initial_arm["joint_target"]
            self._actions[ids] = self._initial_arm["action"]
        bank = self._contact_bank
        if bank is not None:
            draws = self._contact_draws[self._contact_draw_index[ids] % len(self._contact_draws)]
            self._contact_draw_index[ids] += self.num_envs
            if self._contact_sampler is None:
                rows = (draws[:, 0] * len(bank["height"])).long()
            else:
                assigned = self._contact_sampler.reset(
                    env_ids=ids,
                    success=self.extras["shape_success"] if self._auto_reset else None,
                    valid=self.contact_start,
                )
                rows = assigned.torch[ids]
            contact = draws[:, 1] < self.cfg.reset_bank_probability
            self.contact_start[ids] = contact
            if "reset_kind" in bank:
                self._reset_kind[ids] = torch.where(contact, bank["reset_kind"][rows] + 1, 0)
            if self.shape_task.reset_stage is not None:
                self.shape_task.reset_stage[ids] = torch.where(contact, bank["reset_stage"][rows], -1)
            q = torch.where(contact[:, None], bank["joint_position"][rows], q)
            v = torch.where(contact[:, None], bank["joint_velocity"][rows], v)
            self._joint_target[ids] = torch.where(contact[:, None], bank["joint_target"][rows], self._joint_target[ids])
            self._actions[ids] = torch.where(contact[:, None], bank["action"][rows], self._actions[ids])
        self.robot.write_joint_position_to_sim_index(position=q.contiguous(), joint_ids=self._joint_ids, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=v.contiguous(), joint_ids=self._joint_ids, env_ids=ids)
        self.robot.actuators.target_command.set_position_index(
            value=self._joint_target[ids], joint_ids=self._joint_ids, env_ids=ids
        )
        pose = self.tool_pose_e
        previous = pose[ids].clone()
        previous[:, 2] -= self._bed_floor_z
        if bank is None:
            self.soil.height[ids] = self._initial_fine
            self.soil.reaction[ids] = 0.0
            self.surface[ids] = self._initial_surface
            self.soil.previous_pose[ids] = previous
            self.shape_task.reset(ids, self.surface, pose[:, :2])
        else:
            fine = torch.where(contact[:, None, None], bank["height"][rows], self._initial_fine)
            self.soil.height[ids] = fine
            self.soil.reaction[ids] = torch.where(contact[:, None], bank["reaction"][rows], 0.0)
            self.soil.previous_pose[ids] = torch.where(contact[:, None], bank["previous_pose"][rows], previous)
            h, w = self.cfg.heightmap_shape
            self.surface[ids] = fine.view(count, h, 2, w, 2).mean((2, 4)) + self._bed_floor_z
            surface = self.surface[ids]
            target = bank["target"][rows]
            goal_initial = None
            if "goal_initial_surface" in bank:
                goal_initial = torch.where(contact[:, None, None], bank["goal_initial_surface"][rows], surface)
            if "flat_targets" in bank:
                flat_rows = (draws[:, 0] * len(bank["flat_targets"])).long()
                target = torch.where(contact[:, None, None], target, bank["flat_targets"][flat_rows])
                rows = torch.where(contact, rows, len(bank["height"]) + flat_rows)
            self.shape_task.case_ids[ids] = rows
            self.shape_task.family[ids] = 6
            self.shape_task.reset_target(ids, surface, target, goal_initial=goal_initial)
        self._previous_surface[ids] = self.surface[ids]

    def step(self, action):
        observation, reward, done, timeout, extras = super().step(action)
        extras.setdefault("final_obs", observation)
        return observation, reward, done, timeout, extras
