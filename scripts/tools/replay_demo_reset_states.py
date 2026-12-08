# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay shared MDP2 reset-state candidates in a running task."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from isaaclab_experimental.mdp2 import mdp

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2Env


@torch.no_grad()
def replay_demo_reset_states(
    env: MDP2Env, event: str, check_batch: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Validate every row of a shared native reset bank on the task's simulator.

    Args:
        env: Initialized environment whose reset event contains the candidate bank.
        event: Full name of the reset event, such as ``events.demo``.
        check_batch: Task-specific check that may step the environment after a reset. Takes one slot
            index per world on the environment device and returns a Boolean tensor of that shape.
            The final batch repeats its last slot if there are fewer candidates than worlds.

    Returns:
        A CPU Boolean mask in the original bank's row order.

    Raises:
        ValueError: The bank is not shared, or the callback returned an invalid mask.
        RuntimeError: The requested candidates were not restored by the reset event.
    """
    reset_states = mdp.get_reset_states(env.state, event)
    if not reset_states.shared:
        raise ValueError(f"{event} must use a shared reset-state bank.")

    valid = torch.empty(reset_states.size, dtype=torch.bool)
    worlds = torch.arange(env.num_envs, device=env.device)
    try:
        for start in range(0, reset_states.size, env.num_envs):
            stop = min(start + env.num_envs, reset_states.size)
            slots = (worlds + start).clamp_max(stop - 1)
            reset_states.pin(slots)
            env.reset()
            if not torch.equal(reset_states.started_from, slots):
                raise RuntimeError(f"{event} did not restore the pinned rows {start} through {stop - 1}.")
            accepted = check_batch(slots)
            if accepted.shape != slots.shape or accepted.dtype != torch.bool:
                raise ValueError("The replay check must return one Boolean value per world.")
            valid[start:stop] = accepted[: stop - start].cpu()
    finally:
        reset_states.unpin()
    return valid
