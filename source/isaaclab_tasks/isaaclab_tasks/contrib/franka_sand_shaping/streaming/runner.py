# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect bounded intervals of streamed MPM controls with the standard RSL-RL runner."""

from rsl_rl.runners import OnPolicyRunner


class SandStrokeRunner(OnPolicyRunner):
    """Check the native solver and tile capacity once per collected rollout."""

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        with self.env.unwrapped.validate_rollouts(self.cfg["num_steps_per_env"]):
            super().learn(num_learning_iterations, init_at_random_ep_len=init_at_random_ep_len)
