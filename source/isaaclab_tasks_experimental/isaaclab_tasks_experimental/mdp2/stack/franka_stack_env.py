# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Control timing and table-start metrics for the Franka stacking task."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_experimental.mdp2 import mdp

from .mdp import initialize_actions, visited_reset_gate

if TYPE_CHECKING:
    from .stack_env_cfg import FrankaStackEnvCfg


class FrankaStackEnv(MDP2RLEnv):
    """Refresh gravity compensation per physics tick and track success from table resets."""

    def __init__(self, cfg: FrankaStackEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        cfg = copy.copy(cfg)
        events = cfg.reset_events()
        quantities = cfg.task.quantities
        if cfg.record_visited_resets:
            seconds = cfg.task.terminations["time_out"].episode_length_s
            gate = visited_reset_gate(math.ceil(seconds / (cfg.sim.dt * cfg.decimation)))
            quantities = {**quantities, "recordable": gate}
        cfg.task = replace(cfg.task, events=events, quantities=quantities)
        super().__init__(cfg, render_mode=render_mode, **kwargs)

    def _init_sim(self) -> None:
        super()._init_sim()
        # Refresh gravity compensation at the next physics step using the latest solver state.
        self.sim.backend_manager.set_decimation(1)
        self._substeps = 1
        self._table_attempts = torch.zeros((), dtype=torch.int64, device=self.device)
        self._table_successes = torch.zeros_like(self._table_attempts)
        if self.cfg.record_visited_resets:
            self._record_writes = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
            self._table_reset_starts = torch.zeros_like(self._table_attempts)
            self._demo_reset_starts = torch.zeros_like(self._table_attempts)
            self._live_reset_starts = torch.zeros_like(self._table_attempts)

    def _bind(self) -> None:
        super()._bind()
        initialize_actions(self.state, self.scene["robot"])
        self._demo_bank = mdp.get_reset_states(self.state, "events.demo") if "demo" in self.cfg.task.events else None
        if self.cfg.record_visited_resets:
            self._recorded_slots = self.cfg.task.events["demo"].params["record"].num_states
            self._seed_slots = self._demo_bank.size - self._recorded_slots
            # Native RecordVisited supplies the per-world write mask on each step.
            self._recording_mask = wp.to_torch(self._demo_bank._recording)

    def _step_work(self) -> list[tuple[bool, Callable[[], None]]]:
        work = super()._step_work()
        if self.cfg.record_visited_resets:
            work.append((True, self._after_restore))
        return work

    def _after_evaluate(self) -> None:
        super()._after_evaluate()
        done = self.transition.done.torch
        if self._demo_bank is not None:
            done = done & (self._demo_bank.started_from < 0)
        succeeded = self.state.arrays[mdp2.quantities.success].torch > 0
        self._table_attempts.add_(done.sum())
        self._table_successes.add_((done & succeeded).sum())

    def _after_restore(self) -> None:
        self._record_writes.add_(self._recording_mask)
        slots = self._demo_bank.started_from
        filled_until = self._seed_slots + self._record_writes.clamp_max(self._recorded_slots)
        live = (slots >= self._seed_slots) & (slots < filled_until)
        reset = self._resets.torch
        self._live_reset_starts.add_((reset & live).sum())
        self._demo_reset_starts.add_((reset & (slots >= 0) & ~live).sum())
        self._table_reset_starts.add_((reset & (slots < 0)).sum())

    def step_buffers(self) -> dict[str, torch.Tensor]:
        buffers = {
            **super().step_buffers(),
            "table_attempts": self._table_attempts,
            "table_successes": self._table_successes,
        }
        if self.cfg.record_visited_resets:
            buffers.update(
                record_writes=self._record_writes,
                table_reset_starts=self._table_reset_starts,
                demo_reset_starts=self._demo_reset_starts,
                live_reset_starts=self._live_reset_starts,
            )
        return buffers

    def _episode_log(self) -> dict[str, torch.Tensor]:
        metrics = {
            **super()._episode_log(),
            "Metrics/table_attempts": self._table_attempts.float(),
            "Metrics/table_success": self._table_successes / self._table_attempts.clamp_min(1),
        }
        if self.cfg.record_visited_resets:
            metrics.update(
                {
                    "Metrics/live_reset_records": self._record_writes.sum().float(),
                    "Metrics/live_reset_starts": self._live_reset_starts.float(),
                    "Metrics/demo_reset_starts": self._demo_reset_starts.float(),
                    "Metrics/table_reset_starts": self._table_reset_starts.float(),
                }
            )
        return metrics
