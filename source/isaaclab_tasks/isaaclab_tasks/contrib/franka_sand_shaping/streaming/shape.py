# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train directly against a target height map with a bounded Newton MPM soil patch."""

import torch
import warp as wp

from isaaclab.utils import configclass

from ..shape_task import SoilShapeTask
from .cfg import FrankaSandStrokeEnvCfg
from .env import StreamedFranka


@configclass
class FrankaStreamShapeEnvCfg(FrankaSandStrokeEnvCfg):
    """Use attainable short goals and compositional targets with a common finite-horizon objective."""

    observation_space = SoilShapeTask.observation_size((28, 32))
    flat_state_file: str = "datasets/franka_soil_shape/flat_6mm_2ppc.npz"
    window_particle_capacity = None
    footprint_capacity = None
    sparse_reserve_per_world = (65_536, 2_048, 128, 64)
    rigid_contact_nodes_per_tray = 16_384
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
    goal_radii = None
    goal_approach_weight = 0.0
    goal_curriculum_level = 0


class StreamedSoilShapeEnv(StreamedFranka):
    """Seven joint commands and two bed-wide maps with no prescribed end-effector motion."""

    cfg: FrankaStreamShapeEnvCfg
    _map_only = True

    def _configure_gym_env_spaces(self):
        self.cfg.observation_space = SoilShapeTask.observation_size(
            self.cfg.heightmap_shape, overhead=self.cfg.overhead_camera_position is not None
        )
        super()._configure_gym_env_spaces()

    def _install_command(self):
        self.shape_task = SoilShapeTask(
            self._cells,
            self.num_envs,
            seed=self.cfg.seed or 0,
            split=self.cfg.goal_split,
            discount=self.cfg.shaping_discount,
            training_goals_file=self.cfg.training_goals_file,
            require_pass_progress=self.cfg.require_pass_progress,
        )
        self._map_graphs = {}
        self._map_tip = self.tool_pose_e.clone()
        self._map_reward = self.surface.new_zeros(self.num_envs)
        self.shape_task.reset(torch.arange(self.num_envs, device=self.device), self.surface, self.tool_pose_e[:, :2])

    def _log_shape_reset(self, env_ids):
        # This task records final whole-bed metrics before resetting physical state.
        pass

    def _sample_shape_goals(self, env_ids, delta=None, flat_surface=None):
        if not hasattr(self, "shape_task"):
            super()._sample_shape_goals(env_ids, delta, flat_surface)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "shape_task"):
            self.shape_task.reset(env_ids, self.surface, self.tool_pose_e[:, :2])

    def _get_observations(self):
        if not hasattr(self, "shape_task"):
            return {"policy": self.surface.new_zeros(self.num_envs, self.cfg.observation_space)}
        return self._shape_map_observations()

    def _evaluate_map(self):
        self._update_surface()
        clear = self._shaper_clearance(self._map_tip) > 0.004
        settled = self._shape_surface_motion <= 0.0015
        invalid = self._invalid | (self._outside_bed_mass > 0.025)
        timeout = self.episode_length_buf >= self.max_episode_length
        reward, success = self.shape_task.advance(self.surface, clear, settled, invalid, timeout)
        self._shape_success.copy_(success)
        metrics = self.shape_task.metrics(success, self.shape_task.invalid)
        return reward, success | self.shape_task.invalid, timeout, metrics

    def _get_dones(self):
        self.extras.pop("log", None)
        self._map_tip.copy_(self.tool_pose_e)
        if self.cfg.capture_shape_step:
            # Newton's parent particle state can alternate. Terrain, episode and
            # target buffers have stable addresses, including across partial resets.
            key = self._backend.state_0.particle_q.ptr
            if key not in self._map_graphs:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = self._evaluate_map()
                self._map_graphs[key] = graph, result
            graph, result = self._map_graphs[key]
            graph.replay()
        else:
            result = self._evaluate_map()
        self._map_reward, terminated, timeout, metrics = result
        self.extras.update(metrics)
        return terminated, timeout

    def _get_rewards(self):
        return self._map_reward

    def step(self, action):
        result = super().step(action)
        if self.cfg.compute_final_obs:
            result[-1].setdefault("final_obs", result[0])
        return result


def make_env(cfg: FrankaStreamShapeEnvCfg, **kwargs) -> StreamedSoilShapeEnv:
    device = torch.device(cfg.sim.device)
    if device.type != "cuda":
        raise ValueError("Streamed MPM requires CUDA.")
    with torch.cuda.device(device), wp.ScopedDevice(str(device)):
        return StreamedSoilShapeEnv(cfg.copy(), **kwargs)
