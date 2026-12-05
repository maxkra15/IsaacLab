# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared target-map observation, finite-horizon reward, and evaluation for both soil models."""

import math

import numpy as np
import torch

from .goals import sample_shape_target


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
    ):
        if split not in ("train", "heldout"):
            raise ValueError("goal_split must be 'train' or 'heldout'.")
        if not 0.0 < discount <= 1.0:
            raise ValueError("shaping_discount must match the learner discount and lie in (0, 1].")
        self.cells = cells
        self.heldout = split == "heldout"
        self.discount = discount
        # A deterministic scrambled design spans target poses, depth, width and geometry.
        # The held-out geometry families use a fixed design independent of rank and training seed.
        design_seed = 710_213 if self.heldout else int(seed) % (2**31 - 1)
        design = torch.quasirandom.SobolEngine(10, scramble=True, seed=design_seed)
        self._draws = design.draw_base2(14).to(cells)
        self._achieved = None
        if training_goals_file and not self.heldout:
            with np.load(training_goals_file, allow_pickle=False) as data:
                changes = data["displacements_m"]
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
        self.initial_error_mm = cells.new_zeros(num_envs)
        self.error_mm = torch.zeros_like(self.initial_error_mm)
        self.progress = torch.zeros_like(self.initial_error_mm)
        self._potential = torch.zeros_like(self.initial_error_mm)
        self.invalid = torch.zeros_like(self._ids, dtype=torch.bool)
        # Cumulative counts and endpoint sums. Logging reads these at rollout
        # boundaries without imposing a host synchronization on each control.
        self.episode_totals = torch.zeros(6, dtype=torch.float64, device=cells.device)

    @staticmethod
    def observation_size(shape: tuple[int, int]) -> int:
        return 2 * math.prod(shape) + 29

    def reset(self, ids, surface, tool_xy, *, case_ids=None):
        """Assign target changes from the restored physical bed, with no cross-episode reward."""
        if case_ids is None:
            case_ids = self._ids[ids] + len(self._ids) * self._epoch[ids]
        case_ids = case_ids.remainder(len(self._draws))
        self.case_ids[ids] = case_ids
        self._epoch[ids] += 1
        delta, families = sample_shape_target(self.cells, self._draws[case_ids], tool_xy[ids], heldout=self.heldout)
        if self._achieved is not None:
            source = self._goal_source[case_ids]
            delta = torch.where((source >= 0)[:, None, None], self._achieved[source.clamp_min(0)], delta)
            families = torch.where(source >= 0, 5, families)
        self.target[ids] = surface[ids] + delta
        self.family[ids] = families
        self.initial_error_mm[ids] = 1000.0 * delta.abs().mean((-1, -2))
        self.error_mm[ids] = self.initial_error_mm[ids]
        self.progress[ids] = 0.0
        self._potential[ids] = 0.0
        self.invalid[ids] = False

    def observations(self, surface, joint_pos, joint_vel, joint_feedback, tip, remaining_fraction):
        """Return measured bed height, the signed remaining height error, and observable robot state."""
        return torch.cat(
            (
                joint_pos,
                0.1 * joint_vel,
                joint_feedback,
                tip,
                remaining_fraction.reshape(-1, 1),
                (surface / 0.05).flatten(1),
                ((self.target - surface) / 0.02).flatten(1),
            ),
            dim=1,
        )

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
        error = 1000.0 * (surface - self.target).abs().mean((-1, -2))
        finite = torch.isfinite(error)
        self.error_mm.copy_(torch.where(finite, error, self.initial_error_mm))
        self.progress.copy_(1.0 - self.error_mm / self.initial_error_mm.clamp_min(1e-6))
        self.invalid.copy_(invalid | ~finite)
        valid = ~self.invalid
        persistent = valid & clear & settled
        success = persistent & (self.progress >= 0.55)
        # Map negative progress monotonically into (-1, 0). Severe damage must
        # still earn credit for a genuine recovery rather than saturating.
        potential = self.progress / (1.0 + (-self.progress).clamp_min(0.0))
        terminal_score = torch.where(valid & (~timeout | persistent), potential, -1.0)
        reward = self.discount * terminal_score - self._potential
        self._potential.copy_(terminal_score)
        done = success | self.invalid | timeout
        endpoint = torch.stack(
            (done, success, self.invalid, self.initial_error_mm * done, self.error_mm * done, self.progress * done)
        )
        self.episode_totals.add_(endpoint.sum(1, dtype=torch.float64))
        return reward, success
