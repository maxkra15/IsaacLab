# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Control the Franka joints to cut and fill a directed segment in the current sand surface."""

import math

import torch
import warp as wp

from .cfg import FrankaSandStrokeEnvCfg
from .env import StreamedFranka

STROKE_X = (0.35, 0.68)
STROKE_Y = (-0.22, 0.22)
STROKE_LENGTH = (0.04, 0.10)
_CUT_M = 0.003
_FILL_M = 0.002


class StrokeFranka(StreamedFranka):
    """A single physical stroke per episode. Commands can also be chained on live soil."""

    def _configure_gym_env_spaces(self):
        # The native sand task ordinarily declares two images before constructing its Gym spaces.
        self.cfg.observation_space = 74
        super()._configure_gym_env_spaces()

    def _install_command(self):
        n = self.num_envs
        if self._pattern_library is None:
            self._pattern_complete = torch.zeros(n, dtype=torch.bool, device=self.device)
            self._stages_completed = torch.zeros(n, dtype=torch.long, device=self.device)
        self.stroke_start = self.surface.new_zeros((n, 3))
        self.stroke_end = torch.zeros_like(self.stroke_start)
        self.stroke_progress = self.surface.new_zeros((n, 2))
        self.stroke_sweep = self.surface.new_zeros((n,))
        self._stroke_entered = torch.zeros_like(self.stroke_sweep, dtype=torch.bool)
        self._stroke_potential = torch.zeros_like(self.stroke_sweep)
        self._stroke_direction = self.surface.new_zeros((n, 2))
        self._stroke_length = torch.ones_like(self.stroke_sweep)
        self._stroke_readouts = torch.zeros((n, 18), dtype=torch.long, device=self.device)
        self._stroke_target = self.surface.new_tensor((_CUT_M, _FILL_M))
        self._stroke_lower = self.surface.new_tensor((STROKE_X[0], STROKE_Y[0]))
        self._stroke_upper = self.surface.new_tensor((STROKE_X[1], STROKE_Y[1]))
        offsets = self.surface.new_tensor((-0.025, 0.0, 0.025))
        self._preview_offsets = torch.cartesian_prod(offsets, offsets)
        self._sample_stroke(torch.arange(n, device=self.device))

    @property
    def stroke_complete(self) -> torch.Tensor:
        """Latched success since the latest stroke command. Invalid physics always terminates an episode."""
        return self.pattern_complete

    def set_stroke(
        self, start_xy: torch.Tensor, end_xy: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Assign tray-frame endpoints in metres against the current terrain and return the policy observation."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        start = torch.as_tensor(start_xy, dtype=self.surface.dtype, device=self.device)
        end = torch.as_tensor(end_xy, dtype=self.surface.dtype, device=self.device)
        if start.shape != (len(ids), 2) or end.shape != start.shape:
            raise ValueError("Supply a pair of XY endpoints per selected environment.")
        endpoints = torch.stack((start, end))
        length = (end - start).norm(dim=1)
        valid = (endpoints >= self._stroke_lower - 1e-6) & (endpoints <= self._stroke_upper + 1e-6)
        if not valid.all() or not ((length >= STROKE_LENGTH[0] - 1e-6) & (length <= STROKE_LENGTH[1] + 1e-6)).all():
            raise ValueError("Stroke endpoints or length are outside the training workspace.")
        self._assign_stroke(ids, start, end)
        return self._get_observations()

    def _sample_stroke(self, ids):
        # Most early assignments begin nearby, including genuinely flat beds. The uniform component
        # exposes all headings and longer repositioning even before the flat-start curriculum advances.
        r = torch.rand((len(ids), 8), device=self.device, generator=self._goal_rng)
        mastery = (self._flat_successes / self._flat_attempts.clamp_min(20) / 0.5).clamp(0, 1)
        max_length = torch.where(r[:, 0] < 0.20, STROKE_LENGTH[1], 0.065 + 0.035 * mastery)
        length = STROKE_LENGTH[0] + r[:, 1] * (max_length - STROKE_LENGTH[0])
        angle = torch.where(r[:, 2] < 0.5, (r[:, 3] - 0.5) * 1.6, (r[:, 3] - 0.5) * 2 * math.pi)
        delta = length[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)
        lower = self._stroke_lower - delta.clamp_max(0)
        upper = self._stroke_upper - delta.clamp_min(0)
        nearby = self.tool_pose_e[ids, :2] + (r[:, 5:7] - 0.5) * (0.024 + 0.046 * r[:, 7:8])
        anywhere = lower + r[:, 5:7] * (upper - lower)
        start = torch.where(r[:, 4:5] < 0.15 + 0.35 * mastery, anywhere, nearby.clamp(lower, upper))
        self._assign_stroke(ids, start, start + delta)

    def _assign_stroke(self, ids, start, end, baseline=None):
        delta = end - start
        length = delta.norm(dim=1)
        direction = delta / length[:, None]
        normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
        xy = self._cells - start[:, None, None]
        along = (xy * direction[:, None, None]).sum(-1)
        across = (xy * normal[:, None, None]).sum(-1)
        segment = length[:, None, None]
        # The measured tabletop pusher leaves its deepest cut behind the tip and its ridge ~25 mm in front.
        cut = torch.exp(-0.5 * (((along - 0.38 * segment) / (0.28 * segment)).square() + (across / 0.019).square()))
        fill = torch.exp(-0.5 * (((along - segment - 0.025) / 0.018).square() + (across / 0.026).square()))
        weights = torch.stack((cut, fill), dim=1)
        weights *= weights >= 0.15 * weights.amax((-2, -1), keepdim=True)
        weights /= weights.sum((-2, -1), keepdim=True)
        start_surface = self.surface[ids] if baseline is None else baseline
        self._sample_shape_goals(
            ids, (weights[:, 1] - weights[:, 0]) * (0.012 / weights[:, 0].amax((-2, -1), keepdim=True)), start_surface
        )
        self._region_weights[ids, :2] = weights
        self._stages_completed[ids] = 0
        self._pattern_complete[ids] = False
        if self._pattern_library is not None:
            self._prior_weights[ids] = 0
            self._retained_match[ids] = True
            self._pattern_stage[ids] = self.cfg.pattern_stages - 1
        self._refresh_pattern_errors(ids)
        self.stroke_start[ids, :2] = start
        self.stroke_end[ids, :2] = end
        self._stroke_direction[ids] = direction
        self._stroke_length[ids] = length
        self.stroke_progress[ids] = 0
        self.stroke_sweep[ids] = 0
        self._stroke_entered[ids] = False
        anchors = torch.stack((start, end), dim=1)
        offsets = self._preview_offsets[:, :1] * direction[:, None] + self._preview_offsets[:, 1:] * normal[:, None]
        preview = (anchors[:, :, None] + offsets[:, None]).reshape(len(ids), 18, 2)
        indices = (self._cells.flatten(0, 1) - preview[:, :, None]).square().sum(-1).argmin(-1)
        self._stroke_readouts[ids] = indices
        heights = start_surface.flatten(1).gather(1, indices[:, (4, 13)]) + self._bed_floor_z
        self.stroke_start[ids, 2] = heights[:, 0] - 0.014
        self.stroke_end[ids, 2] = heights[:, 1] - 0.014
        self._stroke_potential[ids] = self._potential()[ids]

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "stroke_start"):
            self._sample_stroke(env_ids)

    def _get_observations(self):
        if not hasattr(self, "stroke_start"):
            return {"policy": self.surface.new_zeros((self.num_envs, 74))}
        tip = self.tool_pose_e
        cells = self._stroke_readouts
        surface = self.surface.flatten(1).gather(1, cells)
        base = self._episode_flat_surface.flatten(1).gather(1, cells)
        flat = self._settled_surface.flatten(1).gather(1, cells)
        obs = (
            self.robot.data.joint_pos.torch[:, self._joint_ids],
            0.1 * self.robot.data.joint_vel.torch[:, self._joint_ids],
            self._actions,
            tip,
            (self.stroke_start - tip[:, :3]) / 0.10,
            (self.stroke_end - tip[:, :3]) / 0.10,
            (self.stroke_progress / self._stroke_target).clamp(-3, 3),
            self._stroke_entered[:, None],
            self.stroke_sweep[:, None],
            (surface - flat) / 0.02,
            (surface - base) / 0.02,
        )
        return {"policy": torch.cat(obs, dim=1)}

    def _potential(self):
        tip = self.tool_pose_e[:, :3]
        reach = 1 - torch.tanh((tip - self.stroke_start).norm(dim=1) / 0.10)
        material = (self.stroke_progress / self._stroke_target).clamp(-1, 1)
        ready = (material.amin(dim=1) >= 0.9) & (self.stroke_sweep >= 0.55)
        rise = ((tip[:, 2] - self.stroke_end[:, 2]) / 0.065).clamp(0, 1)
        return (
            torch.where(self._stroke_entered, 1.0, reach)
            + self.stroke_sweep
            + 1.5 * material.mean(dim=1)
            + 2.0 * material.amin(dim=1)
            + 0.5 * ready * rise
        )

    def _get_dones(self):
        if not hasattr(self, "stroke_start"):
            return super()._get_dones()
        self.extras.pop("log", None)
        self._update_surface()
        tip = self.tool_pose_e[:, :3]
        offset = tip[:, :2] - self.stroke_start[:, :2]
        along = (offset * self._stroke_direction).sum(dim=1)
        cross = offset - along[:, None] * self._stroke_direction
        position = (along / self._stroke_length).clamp(0, 1)
        depth_z = torch.lerp(self.stroke_start[:, 2], self.stroke_end[:, 2], position)
        in_soil = (tip[:, 2] >= depth_z - 0.025) & (tip[:, 2] <= depth_z + 0.012)
        self._stroke_entered |= (offset.norm(dim=1) < 0.027) & in_soil
        engaged = self._stroke_entered & in_soil & (cross.norm(dim=1) < 0.028)
        self.stroke_sweep.copy_(torch.maximum(self.stroke_sweep, torch.where(engaged, position, 0.0)))
        difference = self.surface - self._episode_flat_surface
        averaged = (difference[:, None] * self._region_weights[:, :2]).sum((-2, -1))
        self.stroke_progress.copy_(torch.stack((-averaged[:, 0], averaged[:, 1]), dim=1))
        self._shape_success.copy_(
            (self.stroke_progress >= self._stroke_target).all(dim=1)
            & (self.stroke_sweep >= 0.55)
            & (self._shaper_clearance() > 0.004)
            & (self._shape_surface_motion < 0.0015)
            & (self._region_errors[:, 2] < 0.0035)
            & (self._outside_bed_mass <= 0.025)
            & ~self._invalid
        )
        return (
            self._shape_success & self.cfg.terminate_on_success
        ) | self._invalid, self.episode_length_buf >= self.max_episode_length - 1

    def _get_rewards(self):
        if not hasattr(self, "stroke_start"):
            return super()._get_rewards()
        potential = self._potential()
        completed = self._shape_success & ~self._pattern_complete
        reward = potential - self._stroke_potential + 4.0 * completed
        self._stroke_potential.copy_(potential)
        self._stages_completed += completed
        self._pattern_complete |= completed
        return torch.where(self._invalid, -2.0, reward)


def make_env(cfg: FrankaSandStrokeEnvCfg, **kwargs) -> StrokeFranka:
    """Construct the fixed pool on the selected CUDA device, including rank-local multi-GPU devices."""
    device = torch.device(cfg.sim.device)
    if device.type != "cuda":
        raise ValueError("The moving tile archive requires CUDA.")
    with torch.cuda.device(device), wp.ScopedDevice(str(device)):
        return StrokeFranka(cfg.copy(), **kwargs)
