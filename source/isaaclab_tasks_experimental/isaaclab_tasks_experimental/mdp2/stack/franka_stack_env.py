# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Control timing and table-start metrics for the Franka stacking task."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_experimental.mdp2 import mdp

from .mdp import initialize_actions

if TYPE_CHECKING:
    from .stack_env_cfg import FrankaStackEnvCfg


class FrankaStackEnv(MDP2RLEnv):
    """Refresh gravity compensation per physics tick and track success from table resets."""

    def __init__(self, cfg: FrankaStackEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        cfg = copy.copy(cfg)
        cfg.task = replace(cfg.task, events=cfg.reset_events())
        super().__init__(cfg, render_mode=render_mode, **kwargs)

    def _init_sim(self) -> None:
        super()._init_sim()
        # Refresh gravity compensation at the next physics step using the latest solver state.
        self.sim.backend_manager.set_decimation(1)
        self._substeps = 1
        self._table_attempts = torch.zeros((), dtype=torch.int64, device=self.device)
        self._table_successes = torch.zeros_like(self._table_attempts)

    def _bind(self) -> None:
        super()._bind()
        initialize_actions(self.state, self.scene["robot"])
        self._demo_bank = mdp.get_reset_states(self.state, "events.demo") if "demo" in self.cfg.task.events else None

    def _after_evaluate(self) -> None:
        super()._after_evaluate()
        done = self.transition.done.torch
        if self._demo_bank is not None:
            done = done & (self._demo_bank.started_from < 0)
        succeeded = self.state.arrays[mdp2.quantities.success].torch > 0
        self._table_attempts.add_(done.sum())
        self._table_successes.add_((done & succeeded).sum())

    def step_buffers(self) -> dict[str, torch.Tensor]:
        return {
            **super().step_buffers(),
            "table_attempts": self._table_attempts,
            "table_successes": self._table_successes,
        }

    def _episode_log(self) -> dict[str, torch.Tensor]:
        return {
            **super()._episode_log(),
            "Metrics/table_attempts": self._table_attempts.float(),
            "Metrics/table_success": self._table_successes / self._table_attempts.clamp_min(1),
        }
