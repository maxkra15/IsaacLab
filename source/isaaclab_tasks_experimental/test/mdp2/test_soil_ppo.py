# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check joint policy improvement and demonstration retention in the same PPO update."""

import numpy as np
import pytest
import torch

pytest.importorskip("rsl_rl")

from isaaclab_tasks_experimental.mdp2.soil_manipulation.ppo import SoilPPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

pytestmark = pytest.mark.kitless


def test_soil_actor_learns_from_demonstrations_and_returns(tmp_path):
    """The demonstration opposes the reward on joint one and is neutral on joint two."""
    path = tmp_path / "examples.npz"
    np.savez(path, obs=np.zeros((2, 3), dtype=np.float16), target=np.array([[0.5, 0.0]] * 2))
    obs = TensorDict({"policy": torch.zeros(256, 3)}, batch_size=[256])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        actor = MLPModel(
            obs,
            groups,
            "actor",
            2,
            hidden_dims=[8],
            distribution_cfg={
                "class_name": "isaaclab_tasks_experimental.mdp2.soil_manipulation.policy:JointDistribution",
                "init_std": 0.1,
            },
        )
        algorithm = SoilPPO(
            actor,
            MLPModel(obs, groups, "critic", 1, hidden_dims=[8]),
            RolloutStorage("rl", len(obs), 1, obs, [2]),
            num_learning_epochs=1,
            num_mini_batches=1,
            schedule="fixed",
            demonstrations=str(path),
            demonstration_weight=1000.0,
        )
        with torch.no_grad():
            action = algorithm.act(obs)
            reward = action[:, 1] - action[:, 0]
            algorithm.process_env_step(obs, reward, torch.ones_like(reward, dtype=torch.bool), {})
            algorithm.compute_returns(obs)
        algorithm.update()
        predicted = actor(obs)[0]
        assert 0 < predicted[0] < 0.5
        assert predicted[1] > 0


def test_reset_probabilities_converge_with_unequal_success_histories():
    """Every bank entry becomes equally likely even when success rates stay different."""
    from isaaclab_tasks_experimental.mdp2.soil_manipulation.resets import reset_event

    from isaaclab.envs.reset import ResetStateSampler

    step = torch.zeros(1, dtype=torch.int32)
    event = reset_event("", record_visited=False, step=step, uniform_step=100)
    sampler = ResetStateSampler(event.params["sampler"], 30, 3, "cpu")
    sampler.reset(state_ids=torch.arange(3, dtype=torch.int32).repeat_interleave(10))
    sampler.reset(success=torch.arange(30) >= 17)  # Three states with 0, 3 and 10 successes.
    early = sampler.probabilities.torch.clone()
    assert early[1] > early[0] and early[1] > early[2]
    step.fill_(75)
    sampler.reset()
    assert 1 / 3 < sampler.probabilities.torch[1] < early[1]
    step.fill_(100)
    sampler.reset()
    torch.testing.assert_close(sampler.probabilities.torch, torch.full((3,), 1 / 3), atol=0, rtol=0)
