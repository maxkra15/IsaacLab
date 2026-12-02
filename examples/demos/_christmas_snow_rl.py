# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""One-world RSL-RL adapter for physically coupled Microduck snow adaptation.

The existing task managers retain the deployed 61-value actor interface and
14-servo action order. Rewards and privileged observations use measured rigid
state, without a ContactSensor or a synthetic footprint objective. A full-world
reset restores particle constitutive history and clears native solver history;
partial or multi-world resets are deliberately unsupported here.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from _christmas_mpm_patches import SnowPatchRuntime
    from _christmas_policies import ChristmasPolicyController

    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext


def _state_arrays(owner: object, prefix: str = "") -> dict[str, wp.array]:
    """Resolve arrays and registered Newton attribute namespaces."""
    import newton

    arrays = {}
    for name, value in vars(owner).items():
        # SolverImplicitMPM publishes collider_ids as an alias of its current
        # contact-assembly scratch after a solve. It is not registered STATE
        # history: reset clears the matching impulse warmstart, and contact
        # assembly overwrites these IDs before the next impulse harvest.
        if name == "collider_ids":
            continue
        path = f"{prefix}{name}"
        if isinstance(value, wp.array):
            if value.size:
                arrays[path] = value
        elif isinstance(value, newton.Model.AttributeNamespace):
            arrays.update(_state_arrays(value, path + "."))
    return arrays


class _GpuSnapshot:
    """Keep exact initial array values on the GPU, preserving live addresses."""

    def __init__(self, owner: object):
        self.arrays = {name: wp.clone(value) for name, value in _state_arrays(owner).items()}

    def restore(self, owner: object) -> None:
        actual = _state_arrays(owner)
        for name, saved in self.arrays.items():
            if name not in actual or actual[name].shape != saved.shape or actual[name].dtype != saved.dtype:
                raise RuntimeError(f"Reset state layout changed at {name}.")
            actual[name].assign(saved)


class ChristmasSnowRLEnv:
    """Expose a real 50 Hz policy/physics loop through the RSL-RL VecEnv API.

    Args:
        sim: Initialized Newton simulation; this adapter does not own it.
        scene: Initialized single-world coupon scene.
        controller: Existing controller, used only for its task managers and actor provenance.
        patches: Native MPM activity runtime constructed during scene initialization.
        episode_seconds: Maximum episode duration [s].
        command_speed: Final forward command [m/s].
        startup_profile: The coupon's ``village`` or explicit ``settle`` command profile.
        seed: Base episode seed for IMU delays and BAM command-delay state.
        auto_reset: Reset the complete single world after an episode ends.
    """

    num_actions = 14
    num_obs = 61
    num_privileged_obs = 74
    num_envs = 1
    render_mode = None
    is_vector_env = True

    def __init__(
        self,
        sim: SimulationContext,
        scene: InteractiveScene,
        controller: ChristmasPolicyController,
        *,
        patches: SnowPatchRuntime,
        episode_seconds: float = 4.0,
        command_speed: float = 0.32,
        startup_profile: str = "village",
        seed: int = 42,
        auto_reset: bool = True,
    ):
        from _christmas_footprint_scene import COUPON_BOUNDS

        self.sim, self.scene, self.controller, self.patches = sim, scene, controller, patches
        self.backend = sim.backend_manager.backend
        if scene.num_envs != 1 or self.backend.model.world_count != 1:
            raise ValueError("Snow fine-tuning currently requires one isolated world; batched reset is not validated.")
        if set(name for name in scene.articulations if name.startswith("duck_")) != {"duck_0"}:
            raise ValueError("The training coupon requires exactly one Microduck.")
        if startup_profile not in ("village", "settle"):
            raise ValueError("startup_profile must be village or settle.")
        if not math.isfinite(command_speed) or not 0.0 < command_speed <= 0.4:
            raise ValueError("command_speed must lie in (0, .4] m/s.")
        if getattr(patches, "_requested_capacity", 0):
            raise ValueError("Training requires a fixed-capacity MPM working set across resets.")
        self.device = str(sim.device)
        self.context, self.teacher_actor, self.decimation, self.clip_actions = controller._robots["duck_0"]
        self.physics_dt = sim.get_physics_dt()
        self.step_dt = self.physics_dt * self.decimation
        if self.decimation != 4 or not math.isclose(self.physics_dt, 0.005) or not math.isclose(self.step_dt, 0.02):
            raise ValueError("Snow adaptation requires the deployed 50 Hz policy and 200 Hz physics contract.")
        if not math.isfinite(episode_seconds) or episode_seconds < 1.0:
            raise ValueError("Use an episode duration of at least one second.")
        self.max_episode_length = math.ceil(episode_seconds / self.step_dt)
        self.command_speed, self.startup_profile = command_speed, startup_profile
        self.seed, self.auto_reset = int(seed), auto_reset
        self.episode_length_buf = torch.zeros(1, dtype=torch.long, device=self.device)
        self.reset_buf = torch.zeros(1, dtype=torch.bool, device=self.device)
        self.robot = scene["duck_0"]
        self.action_manager = self.context.action_manager
        self.observation_manager = self.context.observation_manager
        self._joint_ids = self.action_manager.get_term("joint_pos")._joint_ids
        self._initial_root_pose = self.robot.data.default_root_pose.torch.clone()
        self._initial_root_velocity = self.robot.data.default_root_vel.torch.clone()
        self._initial_joint_pos = self.robot.data.default_joint_pos.torch.clone()
        self._initial_joint_vel = self.robot.data.default_joint_vel.torch.clone()
        self._initial_root_position = self.robot.data.root_pos_w.torch.clone()
        self._initial_global = _GpuSnapshot(self.backend.state_0)
        self._initial_entries = {
            name: _GpuSnapshot(entry.state_0) for name, entry in self.backend.solver._entries.items()
        }
        self._initial_control = _GpuSnapshot(self.backend.control)
        native_robots = self.backend.solver.solver("robots")
        # The BAM bridge reads the previous solve's derived load and friction
        # rows. Native reset0 does not clear them; preserve fresh-model values.
        self._bridge_initial = {}
        for name in ("qfrc_bias", "qfrc_constraint", "nefc", "efc.type", "efc.id", "efc.force"):
            value = native_robots.mjw_data
            for token in name.split("."):
                value = getattr(value, token)
            self._bridge_initial[name] = wp.clone(value)
        self._initial_native_friction = wp.clone(native_robots.mjw_model.dof_frictionloss)
        models = [self.backend.model, *(entry.solver.model for entry in self.backend.solver._entries.values())]
        self._initial_flags = [(model, wp.clone(model.particle_flags)) for model in models if model.particle_count]
        self._previous_actions = torch.zeros(1, self.num_actions, device=self.device)
        self._episode_return = torch.zeros(1, device=self.device)
        self._reward_sums: dict[str, torch.Tensor] = {}
        self._observations: TensorDict | None = None
        self._episode_index = -1
        self._physics_steps = 0
        self._closed = False
        self._last_episode: dict = {}
        self._last_components: dict = {}
        self._bounds = COUPON_BOUNDS
        self._cuda_device = torch.device(self.device).index if self.device.startswith("cuda") else None
        if self.device.startswith("cuda") and self._cuda_device is None:
            self._cuda_device = torch.cuda.current_device()
        self._cpu_rng = torch.get_rng_state()
        self._cuda_rng = torch.cuda.get_rng_state(self._cuda_device) if self._cuda_device is not None else None
        self.cfg = {
            "task": "Microduck coupled snow fine-tuning coupon",
            "num_envs": 1,
            "physics_dt": self.physics_dt,
            "policy_dt": self.step_dt,
            "episode_seconds": self.max_episode_length * self.step_dt,
            "actor_observations": 61,
            "critic_observations": 74,
            "command_speed": command_speed,
            "startup_profile": startup_profile,
            "robot_mass_scale": 1.0,
            "contact_sensor": False,
            "reward_uses_footprint_depth": False,
        }

    @property
    def unwrapped(self) -> ChristmasSnowRLEnv:
        """Return this adapter for wrappers expecting a Gym-style owner."""
        return self

    @contextmanager
    def _environment_rng(self, seed: int | None = None) -> Iterator[None]:
        """Keep environment sensor randomness independent of PPO sampling."""
        devices = [] if self._cuda_device is None else [self._cuda_device]
        with torch.random.fork_rng(devices=devices):
            if seed is None:
                torch.set_rng_state(self._cpu_rng)
                if self._cuda_rng is not None:
                    torch.cuda.set_rng_state(self._cuda_rng, self._cuda_device)
            else:
                torch.manual_seed(seed)
                if self._cuda_device is not None:
                    torch.cuda.manual_seed(seed)
            yield
            self._cpu_rng = torch.get_rng_state()
            if self._cuda_device is not None:
                self._cuda_rng = torch.cuda.get_rng_state(self._cuda_device)

    def _forward_command(self) -> float:
        time_s = int(self.episode_length_buf[0]) * self.step_dt
        if self.startup_profile == "village":
            phase = min(time_s / 2.0, 1.0)
            blend = phase * phase * (3.0 - 2.0 * phase)
            return 0.1 + blend * (self.command_speed - 0.1)
        return self.command_speed * min(max((time_s - 0.8) / 0.2, 0.0), 1.0)

    def _set_command(self) -> None:
        command = self.context.command_manager.values["base_velocity"]
        command.zero_()
        command[:, 0] = self._forward_command()

    def _seed_bam_reset(self, seed: int) -> None:
        adapter = self.backend.actuators
        if adapter is None:
            raise RuntimeError("The authored native BAM actuator adapter is unavailable.")
        for state in (*adapter._states_a, *adapter._states_b):
            drive = None if state is None else state.drive_state
            if drive is not None and hasattr(drive, "reset_count") and hasattr(drive, "delay_seed"):
                drive.reset_count = seed - drive.delay_seed - 1

    def _reset_physics(self, seed: int) -> None:
        from isaaclab_newton.physics.mpm_solver import reset_mpm_solver_state

        self._seed_bam_reset(seed)
        self.robot.write_root_pose_to_sim_index(root_pose=self._initial_root_pose)
        self.robot.write_root_velocity_to_sim_index(root_velocity=self._initial_root_velocity)
        self.robot.write_joint_position_to_sim_index(position=self._initial_joint_pos)
        self.robot.write_joint_velocity_to_sim_index(velocity=self._initial_joint_vel)
        self.scene.reset()
        self.sim.forward()
        for state in (self.backend.state_0, self.backend.state_1):
            self._initial_global.restore(state)
        for name, entry in self.backend.solver._entries.items():
            for state in (entry.state_0, entry.state_1):
                if state is not None:
                    self._initial_entries[name].restore(state)
        self._initial_control.restore(self.backend.control)
        for model, flags in self._initial_flags:
            model.particle_flags.assign(flags)
        # None/PARTICLE flags would overwrite STATE-only Jp=.90/.95 with MODEL Jp=1.
        reset_mpm_solver_state(self.backend, flags=0)
        # flags=0 deliberately preserves authored coordinates, so it does not
        # propagate every coordinate to entry output buffers. Native reset has
        # now imported the authoritative global state into each input; mirror
        # that reconciled state into the other buffer before any later swap.
        self.backend.state_1.assign(self.backend.state_0)
        for entry in self.backend.solver._entries.values():
            if entry.state_1 is not None and entry.state_1 is not entry.state_0:
                entry.state_1.assign(entry.state_0)
        native_robots = self.backend.solver.solver("robots")
        for name, saved in self._bridge_initial.items():
            value = native_robots.mjw_data
            for token in name.split("."):
                value = getattr(value, token)
            if value.shape != saved.shape:
                raise RuntimeError(f"Native BAM feedback layout changed at {name}.")
            value.assign(saved)
        native_robots.mjw_model.dof_frictionloss.assign(self._initial_native_friction)
        adapter = self.backend.actuators
        adapter._computed_effort.zero_()
        for actuator in adapter.actuators:
            drive = actuator.drive
            for name in ("motor_torque", "effective_vin", "friction_budget", "external_torque", "_delayed_target"):
                value = getattr(drive, name, None)
                if isinstance(value, wp.array):
                    value.zero_()
            for value in getattr(drive, "_next_state_arrays", {}).values():
                if isinstance(value, wp.array):
                    value.zero_()
        self.sim.backend_manager._mark_transforms_changed()
        self.sim.backend_manager._mark_particles_dirty()
        self.scene.update(0.0)

    @torch.inference_mode()
    def reset(self, seed: int | None = None) -> TensorDict:
        """Reset the complete world, native histories, managers and seeded delays."""
        if self._closed:
            raise RuntimeError("The snow RL adapter is closed.")
        self._episode_index += 1
        episode_seed = self.seed + self._episode_index if seed is None else int(seed)
        self._reset_physics(episode_seed)
        self.episode_length_buf.zero_()
        self.reset_buf.zero_()
        self._previous_actions.zero_()
        self._episode_return.zero_()
        self._reward_sums.clear()
        # The maintained env uses a global counter. Advancing it avoids treating
        # a reset reading as a repeated IMU read; the IMU's own history resets.
        self.context.common_step_counter += 1
        with self._environment_rng(episode_seed):
            self.action_manager.reset()
            # Raw-action reset alone retains processed/native joint targets.
            self.action_manager.process_action(torch.zeros(1, self.num_actions, device=self.device))
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.observation_manager.reset()
            self._set_command()
            self._observations = self._compute_observations()
        return self._observations

    def _compute_observations(self) -> TensorDict:
        policy = self.observation_manager.compute(update_history=True)["policy"]
        data = self.robot.data
        relative_xy = data.root_pos_w.torch[:, :2] - self._initial_root_position[:, :2]
        fraction = self.episode_length_buf.to(torch.float32).unsqueeze(-1) / self.max_episode_length
        critic = torch.cat(
            (
                policy,
                data.root_lin_vel_b.torch,
                data.root_ang_vel_b.torch,
                data.projected_gravity_b.torch,
                data.root_pos_w.torch[:, 2:3],
                relative_xy,
                fraction,
            ),
            dim=-1,
        )
        if policy.shape != (1, 61) or critic.shape != (1, 74):
            raise RuntimeError(f"Unexpected snow training observations: {policy.shape}, {critic.shape}.")
        if not torch.isfinite(critic).all():
            raise RuntimeError("Non-finite physical state or manager observation during snow training.")
        return TensorDict({"policy": policy, "critic": critic}, batch_size=[1], device=self.device)

    @torch.inference_mode()
    def get_observations(self) -> TensorDict:
        """Return the latest sample without advancing any sensor history."""
        return self.reset() if self._observations is None else self._observations

    def _reward(self, actions: torch.Tensor, command: torch.Tensor, previous_y: torch.Tensor):
        data = self.robot.data
        velocity = data.root_lin_vel_b.torch
        angular = data.root_ang_vel_b.torch
        gravity = data.projected_gravity_b.torch
        torque = data.applied_torque.torch[:, self._joint_ids]
        progress = (data.root_pos_w.torch[:, 1] - previous_y) / self.step_dt
        components = {
            "tracking_linear": 1.5 * torch.exp(-((velocity[:, :2] - command[:, :2]) ** 2).sum(-1) / 0.15**2),
            "tracking_yaw": 0.5 * torch.exp(-((angular[:, 2] - command[:, 2]) ** 2) / 0.5**2),
            "upright": 0.5 * (-gravity[:, 2]).clamp(0.0, 1.0),
            "forward_progress": 0.2 * progress.clamp(-0.5, 0.5),
            "vertical_velocity": -0.2 * velocity[:, 2].square(),
            "roll_pitch_velocity": -0.03 * angular[:, :2].square().sum(-1),
            "effort": -0.002 * torque.square().sum(-1),
            "action_rate": -0.02 * (actions - self._previous_actions).square().sum(-1),
        }
        reward = sum(components.values()) * self.step_dt
        if not torch.isfinite(reward).all():
            raise RuntimeError("Non-finite physical effort or reward during snow training.")
        for name, value in components.items():
            self._reward_sums.setdefault(name, torch.zeros(1, device=self.device)).add_(value * self.step_dt)
        self._last_components = {name: float(value[0]) for name, value in components.items()}
        return reward

    def _termination(self):
        data = self.robot.data
        position = data.root_pos_w.torch
        gravity = data.projected_gravity_b.torch
        (x0, y0), (x1, y1) = self._bounds
        fallen = (gravity[:, 2] > -0.5) | (position[:, 2] < 0.065) | (position[:, 2] > 0.28)
        lateral = (position[:, 0] < x0 + 0.075) | (position[:, 0] > x1 - 0.075)
        backward = position[:, 1] < y0 + 0.07
        failure = fallen | lateral | backward
        lane_end = position[:, 1] > y1 - 0.12
        timeout = ((self.episode_length_buf >= self.max_episode_length) | lane_end) & ~failure
        return failure | timeout, timeout, fallen, lane_end

    @torch.inference_mode()
    def step(self, actions: torch.Tensor):
        """Apply one policy action through four actual coupled physics ticks."""
        if self._closed:
            raise RuntimeError("The snow RL adapter is closed.")
        if self._observations is None:
            self.reset()
        if actions.shape != (1, 14) or not torch.isfinite(actions).all():
            raise ValueError("Snow policy actions must be finite and shaped(1,14).")
        actions = actions.to(self.device).detach()
        if self.clip_actions is not None:
            actions = actions.clamp(-self.clip_actions, self.clip_actions)
        command = self.context.command_manager.values["base_velocity"].clone()
        previous_y = self.robot.data.root_pos_w.torch[:, 1].clone()
        self.action_manager.process_action(actions)
        for _ in range(self.decimation):
            self.patches.update(self._physics_steps * self.physics_dt)
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            self._physics_steps += 1
        self.context.common_step_counter += 1
        self.episode_length_buf.add_(1)
        reward = self._reward(actions, command, previous_y)
        self._previous_actions.copy_(actions)
        self._episode_return.add_(reward)
        done, timeouts, fallen, lane_end = self._termination()
        self.reset_buf.copy_(done)
        self._set_command()
        with self._environment_rng():
            self._observations = self._compute_observations()
        extras = {"time_outs": timeouts.clone()}
        if bool(done[0]):
            duration = int(self.episode_length_buf[0]) * self.step_dt
            progress = float(self.robot.data.root_pos_w.torch[0, 1] - self._initial_root_position[0, 1])
            self._last_episode = {
                "progress_y_m": progress,
                "duration_s": duration,
                "mean_velocity_y_m_s": progress / duration,
                "upright": not bool(fallen[0]),
                "fall": bool(fallen[0]),
                "success": bool(lane_end[0]) and not bool(fallen[0]),
                "return": float(self._episode_return[0]),
                **{f"reward/{name}": float(value[0]) / duration for name, value in self._reward_sums.items()},
            }
            extras["episode"] = dict(self._last_episode)
            extras["terminal_observation"] = self._observations.clone()
            if self.auto_reset:
                self.reset()
        return self._observations, reward, done, extras

    def diagnostics(self) -> dict:
        """Report actual motion and the most recent pre-reset episode summary."""
        data = self.robot.data
        return {
            "episode_index": self._episode_index,
            "policy_steps": int(self.episode_length_buf[0]),
            "physics_steps_total": self._physics_steps,
            "root_position": data.root_pos_w.torch[0].tolist(),
            "progress_y_m": float(data.root_pos_w.torch[0, 1] - self._initial_root_position[0, 1]),
            "root_velocity_b": data.root_lin_vel_b.torch[0].tolist(),
            "projected_gravity": data.projected_gravity_b.torch[0].tolist(),
            "command": self.context.command_manager.values["base_velocity"][0].tolist(),
            "last_reward_components": self._last_components,
            "last_episode": self._last_episode,
            "observation_shapes": {"policy": [1, 61], "critic": [1, 74]},
            "actor_inference_bypassed": True,
            "full_world_reset_only": True,
        }

    def _reset_boundary_arrays(self) -> dict[str, np.ndarray]:
        """Read registered state, BAM queues, control targets and consumed loads."""
        arrays = {}

        def put(label, owner):
            for name, value in _state_arrays(owner).items():
                arrays[f"{label}/{name}"] = value.numpy().copy()

        put("global0", self.backend.state_0)
        put("global1", self.backend.state_1)
        put("control", self.backend.control)
        for name in self.backend.solver.entry_names():
            for phase in ("current", "input", "output"):
                put(f"entry/{name}/{phase}", self.backend.solver.entry_state(name, phase))
        adapter = self.backend.actuators
        for group, states in (("a", adapter._states_a), ("b", adapter._states_b)):
            for index, state in enumerate(states):
                for component in ("drive_state", "delay_state"):
                    owner = None if state is None else getattr(state, component)
                    if owner is None:
                        continue
                    for name, value in vars(owner).items():
                        label = f"bam/{group}/{index}/{component}/{name}"
                        if isinstance(value, wp.array):
                            arrays[label] = value.numpy().copy()
                        elif isinstance(value, (int, float, bool)):
                            arrays[label] = np.asarray(value)
        native = self.backend.solver.solver("robots")
        for name in (*self._bridge_initial, "qacc_warmstart", "qfrc_applied", "ctrl", "act", "xfrc_applied"):
            value = native.mjw_data
            for token in name.split("."):
                value = getattr(value, token)
            arrays[f"native/{name}"] = value.numpy().copy()
        arrays["native/dof_frictionloss"] = native.mjw_model.dof_frictionloss.numpy().copy()
        arrays["action/raw"] = self.action_manager.action.cpu().numpy().copy()
        arrays["action/processed"] = self.action_manager.get_term("joint_pos").processed_actions.cpu().numpy().copy()
        for name, value in self._observations.items():
            arrays[f"observation/{name}"] = value.cpu().numpy().copy()
        return arrays

    @torch.inference_mode()
    def validate_reset(self, actor: Callable, *, seed: int = 42, steps: int = 32) -> dict:
        """Compare trajectories using a deterministic actor consuming a TensorDict."""
        if not 1 <= steps < self.max_episode_length:
            raise ValueError("Validate at least one step and less than a complete episode.")
        original_auto_reset = self.auto_reset
        self.auto_reset = False
        traces, end_states, initial_histories, boundaries, first_actions, recorded_actions = [], [], [], [], [], []
        try:
            for take in range(3):
                observations = self.reset(seed=seed)
                initial_histories.append(self.reset_history_diagnostics())
                boundaries.append(self._reset_boundary_arrays())
                first_actions.append(actor(observations).cpu().numpy().copy())
                trace = []
                for policy_step in range(steps):
                    actions = recorded_actions[policy_step].clone() if take == 2 else actor(observations)
                    if take == 0:
                        recorded_actions.append(actions.clone())
                    observations, reward, done, _ = self.step(actions)
                    if bool(done[0]):
                        raise RuntimeError("Teacher terminated during reset validation; inspect the physical rollout.")
                    trace.append(
                        torch.cat(
                            (
                                observations["critic"],
                                self.robot.data.joint_pos.torch,
                                self.robot.data.root_link_pose_w.torch,
                                actions,
                                reward[:, None],
                            ),
                            -1,
                        ).clone()
                    )
                traces.append(torch.stack(trace).cpu().numpy())
                measured = {}
                owners = [("global", self.backend.state_0)]
                owners.extend(
                    (f"entry/{name}/{phase}", self.backend.solver.entry_state(name, phase))
                    for name in self.backend.solver.entry_names()
                    for phase in ("current", "input", "output")
                )
                for label, state in owners:
                    measured.update(
                        {
                            f"{label}/{name}": value.numpy().copy()
                            for name, value in _state_arrays(state).items()
                            if name
                            in ("particle_q", "particle_qd", "body_q", "body_qd", "body_f", "joint_q", "joint_qd")
                            or name.startswith("mpm.")
                        }
                    )
                end_states.append(measured)
            added_boundary = sorted(boundaries[1].keys() - boundaries[0].keys())
            removed_boundary = sorted(boundaries[0].keys() - boundaries[1].keys())
            common_boundary = boundaries[0].keys() & boundaries[1].keys()

            def array_summary(value):
                finite = np.isfinite(value)
                return {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "elements": int(value.size),
                    "nonzero_elements": int(np.count_nonzero(value)),
                    "finite_elements": int(finite.sum()),
                    "maximum_absolute_value": float(np.max(np.abs(value[finite].astype(float))))
                    if finite.any()
                    else None,
                    "first_values": [float(item) if np.isfinite(item) else None for item in value.reshape(-1)[:8]],
                }

            boundary_shape_changes = {
                name: {"first": array_summary(boundaries[0][name]), "second": array_summary(boundaries[1][name])}
                for name in common_boundary
                if boundaries[0][name].shape != boundaries[1][name].shape
            }
            boundary_errors = {
                name: float(np.max(np.abs(a.astype(float) - boundaries[1][name].astype(float)))) if a.size else 0.0
                for name, a in boundaries[0].items()
                if name in common_boundary and name not in boundary_shape_changes
                if not np.array_equal(a, boundaries[1][name])
            }
            initial_action_exact = bool(np.array_equal(first_actions[0], first_actions[1]))
            errors = {}
            field_reports = {}
            for name in end_states[0]:
                a, b = end_states[0][name], end_states[1][name]
                delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
                if not np.isfinite(delta).all():
                    raise RuntimeError(f"Non-finite native state during reset validation: {name}.")
                error = float(delta.max()) if a.size else 0.0
                errors[name] = error
                outside = delta > 2e-4 + 2e-4 * np.abs(b)
                field_reports[name] = {
                    "passed": not bool(outside.any()),
                    "maximum_absolute_error": error,
                    "p95_absolute_error": float(np.quantile(delta, 0.95)) if a.size else 0.0,
                    "rmse": float(np.sqrt(np.mean(delta**2))) if a.size else 0.0,
                    "outside_tolerance_elements": int(outside.sum()),
                    "compared_elements": int(a.size),
                }
            trace_delta = np.abs(traces[0].astype(np.float64) - traces[1].astype(np.float64))
            trace_error = float(trace_delta.max())
            trace_passed = bool(np.allclose(traces[0], traces[1], atol=2e-4, rtol=2e-4))
            per_step = trace_delta.max(axis=(1, 2))
            outside = trace_delta > 2e-4 + 2e-4 * np.abs(traces[1])
            divergent = np.flatnonzero(outside.any(axis=(1, 2)))
            first_difference = None
            if len(divergent):
                first = int(divergent[0])
                columns = np.argsort(trace_delta[first, 0])[-8:][::-1]
                first_difference = {
                    "policy_step": first + 1,
                    "time_s": (first + 1) * self.step_dt,
                    "largest_columns": [
                        {
                            "column": int(i),
                            "first": float(traces[0][first, 0, i]),
                            "second": float(traces[1][first, 0, i]),
                            "absolute_error": float(trace_delta[first, 0, i]),
                        }
                        for i in columns
                    ],
                }
            third_layout_equal = boundaries[0].keys() == boundaries[2].keys()
            third_boundary_differences = [
                name
                for name in boundaries[0].keys() & boundaries[2].keys()
                if not np.array_equal(boundaries[0][name], boundaries[2][name])
            ]
            third_action_exact = bool(np.array_equal(first_actions[0], first_actions[2]))

            def statistics(values):
                values = np.asarray(values, dtype=np.float64)
                return {
                    "max": float(values.max()),
                    "p95": float(np.quantile(values, 0.95)),
                    "rmse": float(np.sqrt(np.mean(values**2))),
                }

            root_column = 74 + self.robot.num_joints
            pose_first = traces[0][..., root_column : root_column + 7].astype(np.float64)
            pose_open = traces[2][..., root_column : root_column + 7].astype(np.float64)
            qa, qb = pose_first[..., 3:], pose_open[..., 3:]
            cosine = np.abs(np.sum(qa * qb, axis=-1)) / (np.linalg.norm(qa, axis=-1) * np.linalg.norm(qb, axis=-1))
            open_metrics = {
                "root_position_m": statistics(np.linalg.norm(pose_first[..., :3] - pose_open[..., :3], axis=-1)),
                "root_orientation_rad": statistics(2.0 * np.arccos(np.clip(cosine, 0.0, 1.0))),
                "hinge_joint_position_rad": statistics(
                    np.abs(traces[0][..., 74:root_column] - traces[2][..., 74:root_column])
                ),
            }
            for field, label in (
                ("particle_q", "particle_position_m"),
                ("particle_qd", "particle_velocity_m_s"),
                ("mpm.particle_Jp", "plastic_volume_Jp"),
            ):
                a = end_states[0][f"entry/snow/current/{field}"].astype(np.float64)
                b = end_states[2][f"entry/snow/current/{field}"].astype(np.float64)
                delta = np.abs(a - b)
                open_metrics[label] = statistics(
                    np.linalg.norm(delta, axis=-1) if field in ("particle_q", "particle_qd") else delta
                )
            limits = {
                "root_position_max_m": 0.001,
                "root_orientation_max_rad": 0.01,
                "hinge_joint_position_max_rad": 0.01,
                "particle_position_p95_m": 0.0001,
                "particle_position_max_m": 0.002,
                "particle_velocity_p95_m_s": 0.001,
                "plastic_volume_Jp_p95": 0.001,
                "plastic_volume_Jp_max": 0.01,
            }
            open_checks = {
                "root_position": open_metrics["root_position_m"]["max"] <= limits["root_position_max_m"],
                "root_orientation": open_metrics["root_orientation_rad"]["max"] <= limits["root_orientation_max_rad"],
                "hinge_joint_position": open_metrics["hinge_joint_position_rad"]["max"]
                <= limits["hinge_joint_position_max_rad"],
                "particle_position_p95": open_metrics["particle_position_m"]["p95"]
                <= limits["particle_position_p95_m"],
                "particle_position_max": open_metrics["particle_position_m"]["max"]
                <= limits["particle_position_max_m"],
                "particle_velocity_p95": open_metrics["particle_velocity_m_s"]["p95"]
                <= limits["particle_velocity_p95_m_s"],
                "plastic_volume_p95": open_metrics["plastic_volume_Jp"]["p95"] <= limits["plastic_volume_Jp_p95"],
                "plastic_volume_max": open_metrics["plastic_volume_Jp"]["max"] <= limits["plastic_volume_Jp_max"],
            }
            open_passed = all(open_checks.values())
            open_step_errors = np.abs(traces[0].astype(np.float64) - traces[2].astype(np.float64)).max(axis=(1, 2))
            return {
                "passed": not boundary_errors
                and not added_boundary
                and not removed_boundary
                and not boundary_shape_changes
                and initial_action_exact
                and third_layout_equal
                and not third_boundary_differences
                and third_action_exact
                and open_passed,
                "seed": seed,
                "policy_steps_per_take": steps,
                "simulated_seconds_per_take": steps * self.step_dt,
                "maximum_trace_error": trace_error,
                "closed_loop_trace_passed": trace_passed,
                "open_loop_physical_repeat": {
                    "passed": open_passed,
                    "metrics": open_metrics,
                    "predeclared_limits": limits,
                    "checks": open_checks,
                    "actions_replayed_from_first_take": True,
                    "reset_boundary_layout_equal": third_layout_equal,
                    "reset_boundary_different_arrays": third_boundary_differences,
                    "first_actor_action_exact": third_action_exact,
                    "per_step_trace_maximum_absolute_error": open_step_errors.tolist(),
                    "scope": "Approximate physical repeat under identical recorded actions; "
                    "not a bitwise future-trajectory guarantee.",
                },
                "trace_comparison": {
                    "passed": trace_passed,
                    "p95_absolute_error": float(np.quantile(trace_delta, 0.95)),
                    "rmse": float(np.sqrt(np.mean(trace_delta**2))),
                    "maximum_error_policy_step": int(np.unravel_index(np.argmax(trace_delta), trace_delta.shape)[0]),
                    "per_step_maximum_absolute_error": per_step.tolist(),
                    "first_outside_tolerance": first_difference,
                    "fields": "74 critic observations(first61 actor), joint positions, root pose7, action14, reward",
                    "column_ranges": {
                        "actor": [0, 61],
                        "privileged": [61, 74],
                        "joint_positions": [74, 74 + self.robot.num_joints],
                        "root_pose": [74 + self.robot.num_joints, 81 + self.robot.num_joints],
                        "actions": [81 + self.robot.num_joints, 95 + self.robot.num_joints],
                    },
                },
                "paired_reset_boundary": {
                    "exact": not boundary_errors
                    and not added_boundary
                    and not removed_boundary
                    and not boundary_shape_changes,
                    "compared_arrays": len(common_boundary),
                    "layout_changes": {
                        "added": {name: array_summary(boundaries[1][name]) for name in added_boundary},
                        "removed": {name: array_summary(boundaries[0][name]) for name in removed_boundary},
                        "changed_shapes": boundary_shape_changes,
                    },
                    "different_array_max_errors": boundary_errors,
                    "first_actor_action_exact": initial_action_exact,
                    "first_actor_action_max_error": float(np.max(np.abs(first_actions[0] - first_actions[1]))),
                    "excluded_derived_caches": {
                        "collider_ids": "Native contact-assembly scratch alias, not registered STATE history; "
                        "IDs are rebuilt before impulse harvest, whose warmstart resets separately. "
                        "The adapter does not mutate this scratch field."
                    },
                },
                "native_end_state_max_errors": errors,
                "native_end_state_comparisons": field_reports,
                "initial_histories": initial_histories,
                "exact_state_fields": initial_histories[0]["checked_arrays"],
                "absolute_tolerance": 2e-4,
                "relative_tolerance": 2e-4,
            }
        finally:
            self.auto_reset = original_auto_reset
            self.reset(seed=seed)

    def reset_history_diagnostics(self) -> dict:
        """Assert exact authored MPM histories in global and both entry buffers."""
        fields = (
            "particle_q",
            "particle_qd",
            "body_f",
            "mpm.particle_Jp",
            "mpm.particle_elastic_strain",
            "mpm.particle_transform",
            "mpm.particle_stress",
            "mpm.particle_qd_grad",
        )
        checked = []
        owners = [
            ("global0", self.backend.state_0, self._initial_global),
            ("global1", self.backend.state_1, self._initial_global),
        ]
        for name, entry in self.backend.solver._entries.items():
            owners.extend(
                (f"{name}/{phase}", self.backend.solver.entry_state(name, phase), self._initial_entries[name])
                for phase in ("current", "input", "output")
            )
        for label, owner, snapshot in owners:
            arrays = _state_arrays(owner)
            for field in fields:
                if field not in snapshot.arrays or field not in arrays:
                    continue
                actual, expected = arrays[field].numpy(), snapshot.arrays[field].numpy()
                if not np.array_equal(actual, expected):
                    error = float(np.max(np.abs(actual - expected)))
                    raise RuntimeError(f"Initial reset history mismatch {label}/{field}: {error}.")
                checked.append(f"{label}/{field}")
        return {"exact_authored_histories": True, "checked_arrays": checked}

    def close(self) -> None:
        """Release adapter snapshots; the caller retains ownership of simulation."""
        self._closed = True
        self._observations = None
        self._initial_entries.clear()
