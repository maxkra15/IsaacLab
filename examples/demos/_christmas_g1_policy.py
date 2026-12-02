# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play the published Newton G1 actor in the Christmas scene's shared physics world.

The original task managers preserve observation order, previous actions, default
joint offsets, and action scaling. This helper does not change robot mechanics or
reset a fallen robot.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from isaaclab.managers import ActionManager, ObservationManager
from isaaclab.utils import to_dict

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

TASK = "Isaac-Velocity-Flat-G1"


def load_policy_configs() -> tuple:
    """Resolve the published actor's maintained Newton task and agent configurations."""
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config

    return resolve_task_config(
        TASK,
        "rsl_rl_cfg_entry_point",
        play_mode=True,
        overrides=("physics=newton_mjwarp",),
    )


class _Commands:
    """Hold a user command with the trained observation term's manager interface."""

    def __init__(self, device: str):
        self.velocity = torch.zeros((1, 3), device=device)

    def get_command(self, name: str) -> torch.Tensor:
        if name != "base_velocity":
            raise KeyError(name)
        return self.velocity


class G1PolicyController:
    """Own the published G1 actor and its original observation/action managers.

    Initialize after ``sim.reset()``. Call :meth:`step` before every physics tick,
    then :meth:`apply_actions` before ``scene.write_data_to_sim()``. Targets are
    held between the policy's trained 50 Hz updates. The scene articulation must
    retain the Newton task's default joint pose and native MJWarp joint ordering.

    Args:
        scene: Initialized scene containing the G1 articulation.
        sim: Initialized simulation context.
        configs: Task and agent configurations from :func:`load_policy_configs`.
        checkpoint: Optional local checkpoint; defaults to the published Newton actor.
        robot_name: Name of the G1 articulation in the scene.
        command_speed: Initial body-frame forward velocity command in m/s.
    """

    def __init__(
        self,
        scene: InteractiveScene,
        sim: SimulationContext,
        configs: tuple,
        checkpoint: str | None = None,
        *,
        robot_name: str = "g1",
        command_speed: float = 0.3,
    ):
        from rsl_rl.utils import resolve_class

        cfg, agent_cfg = copy.deepcopy(configs)
        self.scene = scene
        self.sim = sim
        self.robot_name = robot_name
        self.period = cfg.sim.dt * cfg.decimation
        self._decimation = round(self.period / sim.get_physics_dt())
        if self._decimation < 1 or not math.isclose(self._decimation * sim.get_physics_dt(), self.period, abs_tol=1e-9):
            raise ValueError("The G1 policy period must be a multiple of the scene physics timestep.")
        robot = scene[robot_name]
        if robot.joint_names != robot.backend_joint_names:
            raise ValueError("The published Newton G1 actor requires native MJWarp joint ordering.")
        self._commands = _Commands(sim.device)
        self._context = SimpleNamespace(
            scene={"robot": robot},
            sim=sim,
            cfg=cfg,
            device=sim.device,
            num_envs=1,
            step_dt=self.period,
            physics_dt=sim.get_physics_dt(),
            common_step_counter=0,
            command_manager=self._commands,
        )
        self._context.action_manager = ActionManager(cfg.actions, self._context)
        self._context.observation_manager = ObservationManager(
            {name: getattr(cfg.observations, name) for name in agent_cfg.obs_groups["actor"]}, self._context
        )
        observation = TensorDict(self._context.observation_manager.compute(), batch_size=[1])
        if (
            observation["proprio"].shape != (1, 123)
            or self._context.action_manager.total_action_dim != 37
            or not math.isclose(self.period, 0.02, abs_tol=1e-9)
        ):
            raise ValueError("The published Newton G1 actor requires 123 observations, 37 actions, and 50 Hz.")
        actor_class, actor_cfg = resolve_class(to_dict(agent_cfg.actor))
        self.actor = actor_class(
            observation,
            agent_cfg.obs_groups,
            "actor",
            self._context.action_manager.total_action_dim,
            **actor_cfg,
        ).to(sim.device)
        if checkpoint is None:
            from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

            checkpoint = get_published_pretrained_checkpoint("rsl_rl", TASK, "newtonmjwarp", "none")
            if checkpoint is None:
                raise FileNotFoundError(f"No published Newton checkpoint is available for {TASK}.")
        self.checkpoint_path = str(Path(checkpoint).expanduser().resolve(strict=True))
        state = torch.load(self.checkpoint_path, map_location=sim.device, weights_only=False)
        self.actor.load_state_dict(state["actor_state_dict"], strict=True)
        self.actor.eval()
        self._clip_actions = agent_cfg.clip_actions
        self._physics_step = 0
        self._health_interval = max(1, round(1.0 / sim.get_physics_dt()))
        self._actions_finite = torch.ones((), dtype=torch.bool, device=sim.device)
        self._context.observation_manager.reset()
        self._context.action_manager.reset()
        self.actor.reset()
        self.set_command((command_speed, 0.0, 0.0))

    @torch.inference_mode()
    def step(self) -> None:
        """Infer at the trained control rate; call once before every physics tick."""
        if self._physics_step % self._decimation == 0:
            observation = TensorDict(self._context.observation_manager.compute(), batch_size=[1])
            action = self.actor(observation)
            self._actions_finite.logical_and_(torch.isfinite(action).all())
            if self._clip_actions is not None:
                action = action.clamp(-self._clip_actions, self._clip_actions)
            self._context.action_manager.process_action(action)
            self._context.common_step_counter += 1
        if self._physics_step % self._health_interval == 0 and not self._actions_finite.item():
            raise RuntimeError("The G1 policy produced a non-finite action.")
        self._physics_step += 1

    def apply_actions(self) -> None:
        """Hold processed actor targets for one physics tick."""
        self._context.action_manager.apply_action()

    def set_command(self, velocity: tuple[float, float, float]) -> None:
        """Set trained body-frame forward/lateral speeds and yaw rate."""
        if len(velocity) != 3 or not all(math.isfinite(value) for value in velocity):
            raise ValueError("The velocity command must contain three finite values.")
        if not 0.0 <= velocity[0] <= 1.0 or abs(velocity[1]) > 0.5 or abs(velocity[2]) > 1.0:
            raise ValueError("The G1 command exceeds its trained forward/lateral/yaw ranges.")
        self._commands.velocity[0] = torch.tensor(velocity, device=self.sim.device)

    def diagnostics(self) -> dict:
        """Return actor provenance and its measured policy interface for capture metadata."""
        robot = self.scene[self.robot_name]
        return {
            "task": TASK,
            "checkpoint": self.checkpoint_path,
            "actions_finite": self._actions_finite.item(),
            "policy_period_s": self.period,
            "action_joint_names": list(self._context.action_manager.get_term("joint_pos").IO_descriptor.joint_names),
            "observation_terms": self._context.observation_manager.active_terms,
            "joint_names": list(robot.joint_names),
            "backend_joint_names": list(robot.backend_joint_names),
            "command": self._commands.velocity[0].tolist(),
            "root_position": robot.data.root_pos_w.torch[0].tolist(),
            "root_velocity": robot.data.root_lin_vel_w.torch[0].tolist(),
            "projected_gravity": robot.data.projected_gravity_b.torch[0].tolist(),
        }
