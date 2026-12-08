# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared target-map observation, finite-horizon reward, and evaluation for both soil models."""

import math

import numpy as np
import torch

from .goals import sample_shape_target
from .surface_goals import (
    cut_goal_statistics,
    settled_surface_success,
    surface_cut_mask,
    surface_goal_statistics,
    surface_receiver_mask,
)

RESET_STAGE_NAMES = ("Approach", "EarlyContact", "MidCut", "Finish")


class SoilShapeTask:
    """A short or composite deposition target on one continuous physical sand bed."""

    def __init__(
        self,
        cells: torch.Tensor,
        num_envs: int,
        *,
        seed: int,
        split: str,
        discount: float,
        training_goals_file: str | None = None,
        require_pass_progress: bool = False,
        binary_reward: bool = False,
        flexible_receivers: bool = False,
        cut_only: bool = False,
    ):
        if split not in ("train", "heldout"):
            raise ValueError("goal_split must be 'train' or 'heldout'.")
        if not 0.0 < discount <= 1.0:
            raise ValueError("shaping_discount must match the learner discount and lie in (0, 1].")
        if cut_only and flexible_receivers:
            raise ValueError("Select either a cut-only goal or a flexible receiver.")
        if (flexible_receivers or cut_only) and not binary_reward:
            raise ValueError("Flexible receivers and cut-only goals require binary reward.")
        self.cells = cells
        self.heldout = split == "heldout"
        self.discount = discount
        self.binary_reward = binary_reward
        # A deterministic scrambled design spans target poses, depth, width and geometry.
        # The held-out geometry families use a fixed design independent of rank and training seed.
        design_seed = 710_213 if self.heldout else int(seed) % (2**31 - 1)
        design = torch.quasirandom.SobolEngine(10, scramble=True, seed=design_seed)
        self._draws = design.draw_base2(14).to(cells)
        self._achieved = None
        self._first_pass = None
        if training_goals_file and not self.heldout:
            with np.load(training_goals_file, allow_pickle=False) as data:
                changes = data["displacements_m"]
                if "first_pass_displacements_m" in data:
                    first = data["first_pass_displacements_m"]
                    if first.shape != changes.shape or not np.isfinite(first).all():
                        raise ValueError("Expected one finite first-pass displacement per final training displacement.")
                    self._first_pass = torch.as_tensor(first, dtype=cells.dtype, device=cells.device)
            if changes.ndim != 3 or changes.shape[1:] != cells.shape[:2] or not len(changes):
                raise ValueError("Expected training displacements [case, row, column] on the policy grid.")
            if not np.isfinite(changes).all() or np.any(np.abs(changes).mean(axis=(1, 2)) < 1e-6):
                raise ValueError("Each training displacement must be finite with a measurable surface change.")
            self._achieved = torch.as_tensor(changes, dtype=cells.dtype, device=cells.device)
            # Use each measured case equally often (to within one), independently
            # of Sobol geometry. Negative indices designate the procedural half.
            order = torch.randperm(len(self._draws), generator=torch.Generator().manual_seed(design_seed + 1))
            self._goal_source = torch.where(order % 2 == 0, (order // 2) % len(changes), -1).to(cells.device)
        self._ids = torch.arange(num_envs, device=cells.device)
        self._epoch = torch.zeros_like(self._ids)
        self.case_ids = torch.zeros_like(self._ids)
        self.family = torch.zeros_like(self._ids)
        self.target = cells.new_zeros((num_envs, *cells.shape[:2]))
        self._initial_surface = torch.zeros_like(self.target) if binary_reward else None
        self.receiver_mask = torch.zeros_like(self.target, dtype=torch.bool) if flexible_receivers else None
        self.cut_mask = torch.zeros_like(self.target, dtype=torch.bool) if cut_only else None
        # Allocate before graph capture. One-pass workloads skip both the buffers and the per-step region reduction.
        if require_pass_progress or self._first_pass is not None:
            self._pass_weights = cells.new_zeros((num_envs, 2, *cells.shape[:2]))
            self._pass_resolved = torch.ones(num_envs, dtype=torch.bool, device=cells.device)
        else:
            self._pass_weights = None
        self.initial_error_mm = cells.new_zeros(num_envs)
        self.error_mm = torch.zeros_like(self.initial_error_mm)
        self.progress = torch.zeros_like(self.initial_error_mm)
        self._potential = torch.zeros_like(self.initial_error_mm)
        self.invalid = torch.zeros_like(self._ids, dtype=torch.bool)
        # Cumulative counts and endpoint sums. Logging reads these at rollout
        # boundaries without imposing a host synchronization on each control.
        self.episode_totals = torch.zeros(6, dtype=torch.float64, device=cells.device)
        self.contact_start = None
        self.contact_episode_totals = None
        self.reset_stage = None
        self.stage_episode_totals = None

    def enable_contact_statistics(self):
        """Count physical endpoints separately for lanes restored in contact with the sand."""
        self.contact_start = torch.zeros_like(self.invalid)
        self.contact_episode_totals = torch.zeros_like(self.episode_totals)

    def enable_stage_statistics(self):
        """Count completed episodes by the physical stage at which each was restored."""
        self.reset_stage = torch.full_like(self._ids, -1)
        self.stage_episode_totals = self.episode_totals.new_zeros((len(RESET_STAGE_NAMES), len(self.episode_totals)))
        self._stages = torch.arange(len(RESET_STAGE_NAMES), device=self._ids.device)

    @staticmethod
    def observation_size(
        shape: tuple[int, int], *, overhead: bool = False, flexible_receivers: bool = False, cut_only: bool = False
    ) -> int:
        return 3 * math.prod(shape) + 28 if overhead else (2 + (flexible_receivers or cut_only)) * math.prod(shape) + 29

    def reset(self, ids, surface, tool_xy, *, case_ids=None):
        """Assign target changes from the restored physical bed, with no cross-episode reward."""
        if case_ids is None:
            case_ids = self._ids[ids] + len(self._ids) * self._epoch[ids]
        case_ids = case_ids.remainder(len(self._draws))
        self.case_ids[ids] = case_ids
        self._epoch[ids] += 1
        delta, families = sample_shape_target(self.cells, self._draws[case_ids], tool_xy[ids], heldout=self.heldout)
        if self._pass_weights is not None and self._first_pass is None:
            self._pass_weights[ids] = 0.0
            self._pass_resolved[ids] = True
        if self._achieved is not None:
            source = self._goal_source[case_ids]
            delta = torch.where((source >= 0)[:, None, None], self._achieved[source.clamp_min(0)], delta)
            families = torch.where(source >= 0, 5, families)
            if self._first_pass is not None:
                self._set_pass_regions(ids, delta, self._first_pass[source.clamp_min(0)], source >= 0)
        self.family[ids] = families
        self.reset_target(ids, surface[ids], surface[ids] + delta)

    def reset_target(self, ids, initial, target, *, goal_initial=None):
        """Reset progress at the measured start while optionally preserving the goal reference."""
        self.target[ids] = target
        if goal_initial is None:
            goal_initial = initial
        if self._initial_surface is not None:
            self._initial_surface[ids] = goal_initial
        if self.cut_mask is not None:
            cut = surface_cut_mask(goal_initial, target)
            self.cut_mask[ids] = cut
            error, _ = cut_goal_statistics(goal_initial, target, initial, cut)
        elif self.receiver_mask is not None:
            receiver = surface_receiver_mask(goal_initial, target)
            self.receiver_mask[ids] = receiver
            error, _ = surface_goal_statistics(goal_initial, target, initial, receiver)
        else:
            error = (target - initial).abs().mean((-1, -2))
        self.initial_error_mm[ids] = 1000.0 * error
        self.error_mm[ids] = self.initial_error_mm[ids]
        self.progress[ids] = 0.0
        self._potential[ids] = 0.0
        self.invalid[ids] = False

    def set_pass_reference(self, initial_surface, first_pass_surface, target):
        """Install evaluation regions from a measured intermediate surface after assigning the target.

        Pass references are used solely by the completion test. Enable
        ``require_pass_progress`` before constructing the evaluation environment.
        """
        if self._pass_weights is None:
            raise ValueError("Enable require_pass_progress before constructing the environment.")
        if any(surface.shape != self.target.shape for surface in (initial_surface, first_pass_surface, target)):
            raise ValueError("Expected matching initial, first-pass and target maps for every tray.")
        self._set_pass_regions(self._ids, target - initial_surface, first_pass_surface - initial_surface, None)

    def _set_pass_regions(self, ids, delta, first_delta, measured):
        significant = delta.abs() >= 0.001
        first_dominates = first_delta.abs() >= (delta - first_delta).abs()
        regions = torch.stack((significant & first_dominates, significant & ~first_dominates), dim=1)
        resolved = (regions.sum((-2, -1)) >= 2).all(dim=1)
        mass = (regions * delta.abs()[:, None]).sum((-2, -1), keepdim=True)
        weights = regions / mass.clamp_min(1e-8)
        if measured is not None:
            weights = weights * measured[:, None, None, None]
            resolved = resolved | ~measured
        self._pass_weights[ids] = weights
        self._pass_resolved[ids] = resolved

    def observations(self, surface, joint_pos, joint_vel, joint_feedback, tip, remaining_fraction):
        """Return measured bed height, the signed remaining height error, and observable robot state."""
        residual = self.target - surface
        if self.cut_mask is not None:
            residual = residual * self.cut_mask
        parts = (
            joint_pos,
            0.1 * joint_vel,
            joint_feedback,
            tip,
            remaining_fraction.reshape(-1, 1),
            (surface / 0.05).flatten(1),
            (residual / 0.02).flatten(1),
        )
        if self.receiver_mask is not None:
            parts += (self.receiver_mask.flatten(1),)
        if self.cut_mask is not None:
            parts += (self.cut_mask.flatten(1),)
        return torch.cat(parts, dim=1)

    def metrics(self, success, invalid):
        """Snapshot this transition's measurements before same-step autoreset."""
        return {
            "shape_error_m": self.error_mm * 0.001,
            "shape_initial_error_m": self.initial_error_mm * 0.001,
            "shape_success": success.clone(),
            "shape_invalid": invalid.clone(),
            "shape_case_id": self.case_ids.clone(),
            "shape_family": self.family.clone(),
        }

    def advance(self, surface, clear, settled, invalid, timeout):
        """Score the post-physics state once and require persistent deformation for terminal credit.

        The discounted return of gamma*potential(next) - potential(now) telescopes
        from zero at reset to discounted terminal utility. A closed shaping loop
        earns no extra return, including when a negative transition is delayed.
        Invalid exits and timeouts with the tool still in the sand forfeit the
        terminal utility and receive the minimum score. A valid timeout earns its achieved partial score.
        """
        absolute_error = (surface - self.target).abs()
        if self.cut_mask is not None:
            error, within_tolerance = cut_goal_statistics(self._initial_surface, self.target, surface, self.cut_mask)
        elif self.receiver_mask is not None:
            error, within_tolerance = surface_goal_statistics(
                self._initial_surface, self.target, surface, self.receiver_mask
            )
        else:
            error = absolute_error.mean((-1, -2))
        error = 1000.0 * error
        finite = torch.isfinite(error)
        self.error_mm.copy_(torch.where(finite, error, self.initial_error_mm))
        self.progress.copy_(1.0 - self.error_mm / self.initial_error_mm.clamp_min(1e-6))
        self.invalid.copy_(invalid | ~finite)
        valid = ~self.invalid
        persistent = valid & clear & settled
        if self._initial_surface is None:
            success = persistent & (self.progress >= 0.55)
        elif self.receiver_mask is not None or self.cut_mask is not None:
            success = persistent & within_tolerance
        else:
            success = persistent & settled_surface_success(self._initial_surface, self.target, surface)
        if self._pass_weights is not None:
            remaining = (absolute_error[:, None] * self._pass_weights).sum((-2, -1))
            success &= self._pass_resolved & (remaining <= 0.45).all(dim=1)
        if self.binary_reward:
            reward = success.to(self.progress.dtype)
        else:
            # Severe damage can still earn credit for a genuine recovery.
            potential = self.progress / (1.0 + (-self.progress).clamp_min(0.0))
            terminal_score = torch.where(valid & (~timeout | persistent), potential, -1.0)
            reward = self.discount * terminal_score - self._potential
            self._potential.copy_(terminal_score)
        done = success | self.invalid | timeout
        endpoint = torch.stack(
            (done, success, self.invalid, self.initial_error_mm * done, self.error_mm * done, self.progress * done)
        )
        self.episode_totals.add_(endpoint.sum(1, dtype=torch.float64))
        if self.contact_start is not None:
            self.contact_episode_totals.add_((endpoint * self.contact_start).sum(1, dtype=torch.float64))
        if self.reset_stage is not None:
            stage_mask = self.reset_stage == self._stages[:, None]
            total = (endpoint[None] * stage_mask[:, None]).sum(2, dtype=torch.float64)
            self.stage_episode_totals.add_(total)
        return reward, success
