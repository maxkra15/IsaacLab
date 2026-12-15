# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keep demonstrated joint corrections in the soil teacher's PPO objective."""

import math

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from torch import nn


def load_demonstrations(path: str, obs_dim: int, action_dim: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Load policy observations and normalized joint offsets once, keeping stored half precision on device."""
    with np.load(path, allow_pickle=False) as data:
        obs = torch.as_tensor(data["obs"], device=device)
        actions = torch.as_tensor(data["target"], dtype=torch.float32, device=device)
    if obs.shape != (len(actions), obs_dim) or actions.shape != (len(obs), action_dim):
        raise ValueError("Expected one policy observation and one joint offset vector per demonstration sample.")
    if len(obs) < 2 or not torch.isfinite(obs).all() or not (actions.abs() <= 1.0).all():
        raise ValueError("Expected finite demonstrations and joint offsets in [-1, 1].")
    return obs, actions


class SoilPPO(PPO):
    """Optimize PPO and behavior cloning together, without adding demonstrations to on-policy returns."""

    def __init__(self, actor, critic, storage, *, demonstrations=None, demonstration_weight=0.0, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        if not math.isfinite(demonstration_weight) or demonstration_weight < 0:
            raise ValueError("demonstration_weight must be finite and nonnegative.")
        self.demonstrations = demonstrations
        self.demonstration_weight = demonstration_weight
        self._examples = None
        if demonstration_weight:
            if not demonstrations:
                raise ValueError("A positive demonstration_weight requires a demonstrations file.")
            if (
                self.schedule != "fixed"
                or actor.is_recurrent
                or critic.is_recurrent
                or self.rnd
                or self.symmetry
                or self.use_mixed_precision
                or self.normalize_advantage_per_mini_batch
                or not self.use_clipped_value_loss
            ):
                raise ValueError("Demonstrations require the soil teacher's fixed-rate feedforward PPO configuration.")

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Add a fresh demonstration minibatch before gradient averaging and clipping."""
        if not self.demonstration_weight:
            return super().update()
        if self._examples is None:
            # Inference and checkpoint export need only the actor weights.
            self._examples = load_demonstrations(
                self.demonstrations, self.actor.obs_dim, self.storage.actions.shape[-1], self.device
            )
        obs, targets = self._examples
        totals = torch.zeros(4, device=self.device)
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            self.actor(batch.observations, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
            clipped = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
            advantage = batch.advantages.squeeze(-1)
            surrogate = -torch.minimum(advantage * ratio, advantage * clipped).mean()
            entropy = -self.actor.output_entropy.mean()

            values = self.critic(batch.observations)
            limited = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
            value = torch.maximum((values - batch.returns).square(), (limited - batch.returns).square()).mean()

            ids = torch.randint(len(obs), (1024,), device=self.device)
            predicted = self.actor({"policy": obs[ids].float()})
            demonstration = nn.functional.mse_loss(predicted, targets[ids])
            loss = surrogate + self.value_loss_coef * value + self.entropy_coef * entropy
            loss = loss + self.demonstration_weight * demonstration

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            totals += torch.stack((value, surrogate, entropy, demonstration)).detach()

        self.actor.update_normalization(self.storage.observations.flatten(0, 1))
        self.critic.update_normalization(self.storage.observations.flatten(0, 1))
        self.storage.clear()
        totals /= self.num_mini_batches * self.num_learning_epochs
        if self.is_multi_gpu:
            torch.distributed.all_reduce(totals)
            totals /= self.gpu_world_size
        losses = dict(zip(("value", "surrogate", "entropy", "demonstration"), totals.tolist(), strict=True))
        stats = {
            "Optimizer/learning_rate": self.learning_rate,
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
            "Demonstration/action_rmse": math.sqrt(losses["demonstration"]),
        }
        return losses, stats
