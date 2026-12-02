# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the published locomotion actors together in the Christmas demo's shared world.

The original task managers own observation ordering, history, calibration and action
scaling. Each actor gets a view of its own articulation, while all articulations
remain in the same physics world. A fall never triggers an automatic reset.
"""

from __future__ import annotations

import copy
import math
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionManager, ObservationManager
from isaaclab.utils.math import quat_apply

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_task_config

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext


TASKS = {
    "microduck": "IsaacContrib-Velocity-Flat-MicroDuck",
}


MICRODUCK_POLICY_REVISION = "665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448"
MICRODUCK_POLICY_BASE = f"https://huggingface.co/pollen-robotics/microduck-policies/resolve/{MICRODUCK_POLICY_REVISION}"
WALK_SHA256 = "2fc7f8ee6acd7d0d3f66a99927b5d5a56589aeed02ec714de329b252d5ccf492"
SIT_SHA256 = "a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254"
WALK_URL = f"{MICRODUCK_POLICY_BASE}/velstand.onnx"
SIT_URL = f"{MICRODUCK_POLICY_BASE}/alpha_sitstand.onnx"


class _PollenActor(torch.nn.Module):
    """A pinned Pollen actor, including its exact exported observation divisor."""

    def __init__(self, initializers: dict):
        super().__init__()
        self.register_buffer("mean", torch.from_numpy(initializers["obs_normalizer._mean"].copy()))
        self.register_buffer("divisor", torch.from_numpy(initializers["onnx::Div_24"].copy()))
        layers = []
        for index in (0, 2, 4, 6):
            weight = torch.from_numpy(initializers[f"mlp.{index}.weight"].copy())
            bias = torch.from_numpy(initializers[f"mlp.{index}.bias"].copy())
            layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer.bias = torch.nn.Parameter(bias, requires_grad=False)
            layers.append(layer)
            if index != 6:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.mlp((observation - self.mean) / self.divisor)


def _load_pollen_actor(
    device: str, url: str, sha256: str, name: str, local_path: str | None = None
) -> tuple[_PollenActor, str]:
    """Cache a pinned upstream ONNX and verify Torch inference against its reference graph."""
    import hashlib
    import urllib.request
    from pathlib import Path

    import numpy as np
    import onnx
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    path = Path(local_path) if local_path else Path(".pretrained_checkpoints/microduck") / f"{name}-{sha256[:12]}.onnx"
    if local_path and not path.is_file():
        raise FileNotFoundError(f"Local Microduck actor does not exist: {path}")
    if path.exists():
        content = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"MicroDuck {name} policy does not match the pinned upstream SHA256.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    model = onnx.load_model_from_string(content)
    actor = _PollenActor({tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}).eval()
    reference = ReferenceEvaluator(model)
    rng = np.random.default_rng(42)
    with torch.inference_mode(), np.errstate(over="ignore"):
        for observation in (np.zeros((1, 61), dtype=np.float32), rng.normal(size=(1, 61)).astype(np.float32)):
            expected = reference.run(None, {"obs": observation})[0]
            actual = actor(torch.from_numpy(observation)).numpy()
            np.testing.assert_allclose(actual, expected, rtol=2.0e-5, atol=2.0e-5)
    return actor.to(device), str(path.resolve())


def load_policy_configs() -> dict[str, tuple]:
    """Resolve the maintained Newton task and agent configurations before scene creation."""
    configs = {}
    for kind, task in TASKS.items():
        overrides = ["env.scene.num_envs=1", "presets=backlash"]
        env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
        # Keep latency and encoder terms, but use a calibrated IMU for reproducible playback.
        env_cfg.observations.policy.imu.params["max_angle_deg"] = 0.0
        configs[kind] = (env_cfg, agent_cfg)
    return configs


def configure_microduck_mass(sim: SimulationContext, mass_scale: float) -> dict:
    """Scale imported link mass and inertia before constructing coupled solvers.

    Keep geometry, centers of mass, joint armature, actuators, and policies intact.
    The finalized rigid model and articulated MPM proxies derive their inertial
    properties from this builder, including their solver-specific caches.
    """
    from isaaclab.physics import PhysicsEvent

    if not math.isfinite(mass_scale) or mass_scale <= 0.0:
        raise ValueError("Microduck mass scale must be finite and positive.")
    manager = sim.backend_manager
    applied_builder = None
    report = {"scale": mass_scale, "robots": {}}

    def scale_link_inertia(event):
        nonlocal applied_builder
        builder = manager.builder
        # Newton retains its builder through hard resets.
        if builder is applied_builder:
            return
        groups = {}
        for body, label in enumerate(builder.body_label):
            match = re.match(r"(/World/envs/env_[^/]+/Microduck_[^/]+)(?:/|$)", label)
            if match:
                groups.setdefault(match.group(1), []).append(body)
        if not groups:
            raise ValueError("Microduck mass scaling found no imported robot bodies.")
        robots = {}
        for path, bodies in groups.items():
            original_mass = sum(builder.body_mass[body] for body in bodies)
            if original_mass <= 0.0:
                raise ValueError(f"Microduck {path} has no positive imported mass.")
            for body in bodies:
                builder.body_mass[body] *= mass_scale
                builder.body_inertia[body] *= mass_scale
                builder.body_inv_mass[body] /= mass_scale
                builder.body_inv_inertia[body] /= mass_scale
            robots[path] = {
                "body_indices": bodies,
                "original_builder_mass_kg": float(original_mass),
                "scaled_builder_mass_kg": float(sum(builder.body_mass[body] for body in bodies)),
            }
        report["robots"] = robots
        applied_builder = builder

    manager.register_callback(
        scale_link_inertia,
        PhysicsEvent.MODEL_INIT,
        name="christmas_microduck_mass",
        wrap_weak_ref=False,
    )
    return report


def configure_microduck_actuators(scene: InteractiveScene, sim: SimulationContext) -> dict:
    """Give each duck its own native BAM supply and delay stream before the first physics step.

    Native actuators normally share these across an environment. This demo has several
    identical robots in one world, so Newton merges their servo groups. Validate that
    each consecutive 14-servo block belongs to one physical duck before changing the
    reduction stride; the motor, backlash, friction and supply-sag equations stay intact.
    """
    from isaaclab_newton.actuators.bam import DriveBam

    from isaaclab_assets.robots.microduck import MICRODUCK_JOINT_NAMES

    backend = sim.backend_manager.backend
    if backend.graph is not None:
        raise RuntimeError("Configure independent Microduck supplies before CUDA graph capture.")
    if scene.num_envs != 1 or backend.model.world_count != 1:
        raise ValueError("This demo's independent Microduck supplies require one shared world.")
    names = [name for name in scene.articulations if name.startswith("duck_")]
    starts = backend.model.joint_qd_start.numpy()
    expected = {}
    for name in names:
        root = scene[name].cfg.prim_path
        dofs = []
        servo_names = []
        for index, label in enumerate(backend.model.joint_label):
            joint = label.rsplit("/", 1)[-1]
            if re.fullmatch(f"{root}/.*", label) and joint in MICRODUCK_JOINT_NAMES:
                if starts[index + 1] - starts[index] != 1:
                    raise ValueError(f"Microduck servo {label} must have exactly one DOF.")
                dofs.append(int(starts[index]))
                servo_names.append(joint)
        if len(dofs) != 14 or set(servo_names) != set(MICRODUCK_JOINT_NAMES):
            raise ValueError(f"Could not resolve all 14 physical servo DOFs for {name}.")
        expected[frozenset(dofs)] = name
    adapter = backend.actuators
    if adapter is None:
        raise RuntimeError("Microduck supplies require initialized native Newton actuators.")
    report = {}
    for index, actuator in enumerate(adapter.actuators):
        drive = actuator.drive
        if not isinstance(drive, DriveBam):
            continue
        indices = actuator.indices.numpy().tolist()
        chunks = [indices[start : start + 14] for start in range(0, len(indices), 14)]
        owners = [expected.get(frozenset(chunk)) for chunk in chunks]
        if any(owner is None for owner in owners) or len(set(owners)) != len(owners):
            raise ValueError("Merged BAM indices must contain contiguous blocks of one duck's 14 servos.")
        previous_stride = drive.env_dof_stride
        drive.env_dof_stride = 14
        # The native adapter owns both ping-pong states; their scalar delay grouping must agree.
        for states in (adapter._states_a, adapter._states_b):
            state = states[index].drive_state
            if not isinstance(state, DriveBam.State):
                raise ValueError("The Microduck native actuator has an unexpected drive-state type.")
            state.env_dof_stride = 14
            state.reset(None)
        for block, owner in enumerate(owners):
            if owner in report:
                raise ValueError(f"More than one native BAM group claims {owner}.")
            report[owner] = {
                "servo_dofs": chunks[block],
                "previous_supply_stride": previous_stride,
                "supply_stride": 14,
                "voltage": float(drive.vin.numpy()[block * 14]),
                "sag_gain": float(drive.sag_gain.numpy()[block * 14]),
            }
    if set(report) != set(names):
        raise ValueError("Every Microduck must have exactly one validated native BAM supply group.")
    return report


class _Commands:
    """User-directed commands with the same tensor interfaces as the trained tasks."""

    def __init__(self, device: str, speed: float):
        self.velocity = (speed, 0.0, 0.0)
        self.values = {
            "base_velocity": torch.tensor([self.velocity], device=device),
            "head_pose": torch.zeros((1, 4), device=device),
            "body_pose": torch.zeros((1, 6), device=device),
        }

    def get_command(self, name: str) -> torch.Tensor:
        return self.values[name]


class ChristmasPolicyController:
    """Own actor state and manager contexts for independently commanded robots.

    Args:
        scene: Initialized scene containing ``duck_*`` articulations.
        sim: Running simulation context, after ``reset()``.
        configs: Values returned by :func:`load_policy_configs`.
        checkpoint_overrides: Optional local copy of the pinned Microduck velstand ONNX.
            Otherwise the published actor is cached.
        duck_speed: Initial forward command for Microducks, before house navigation takes over.
        hold_joint_targets: Stage the position targets only when a new policy action arrives.
            Enable this for continuous rollouts that keep the same actuator buffers and
            leave the duck joint targets and encoder calibration under this controller's ownership.
    """

    def __init__(
        self,
        scene: InteractiveScene,
        sim: SimulationContext,
        configs: dict[str, tuple],
        checkpoint_overrides: dict[str, str] | None = None,
        *,
        duck_speed: float = 0.25,
        hold_joint_targets: bool = False,
    ):
        if not math.isfinite(duck_speed) or not -0.4 <= duck_speed <= 0.4:
            raise ValueError("Initial Microduck speed must be finite and within the trained [-0.4, 0.4] m/s range.")
        self.scene = scene
        self.sim = sim
        self.checkpoint_paths = {}
        self._robots = {}
        self._actor_groups = {}
        self._physics_step = 0
        self._health_interval = max(1, round(1.0 / sim.get_physics_dt()))
        self._actions_finite = torch.ones((), dtype=torch.bool, device=sim.device)
        checkpoint_overrides = checkpoint_overrides or {}
        walk_actor, path = _load_pollen_actor(
            sim.device, WALK_URL, WALK_SHA256, "velstand", checkpoint_overrides.get("microduck")
        )
        self.checkpoint_paths["microduck"] = path

        for name in scene.articulations:
            kind = "microduck" if name.startswith("duck_") else name
            if kind not in TASKS:
                continue
            cfg, agent_cfg = configs[kind]
            cfg = copy.deepcopy(cfg)
            period = cfg.sim.dt * cfg.decimation
            decimation = round(period / sim.get_physics_dt())
            if decimation < 1 or not math.isclose(decimation * sim.get_physics_dt(), period, abs_tol=1e-9):
                raise ValueError(f"{name} policy period {period} must be a multiple of the scene physics timestep.")
            commands = _Commands(sim.device, speed=duck_speed)
            context = SimpleNamespace(
                scene={"robot": scene[name]},
                sim=sim,
                cfg=cfg,
                device=sim.device,
                num_envs=1,
                step_dt=period,
                physics_dt=sim.get_physics_dt(),
                common_step_counter=0,
                command_manager=commands,
            )
            context.action_manager = ActionManager(cfg.actions, context)
            actor_groups = agent_cfg.obs_groups["actor"]
            observation_cfg = {group: getattr(cfg.observations, group) for group in actor_groups}
            context.observation_manager = ObservationManager(observation_cfg, context)
            observation = context.observation_manager.compute()["policy"]
            from isaaclab_assets.robots.microduck import MICRODUCK_JOINT_NAMES

            action_names = context.action_manager.get_term("joint_pos").IO_descriptor.joint_names
            if (
                observation.shape != (1, 61)
                or list(action_names) != MICRODUCK_JOINT_NAMES
                or not math.isclose(period, 0.02, abs_tol=1e-9)
            ):
                raise ValueError("Pinned Microduck policies require the 61-observation, 14-servo, 50 Hz contract.")
            context.observation_manager.reset()
            context.action_manager.reset()
            self._robots[name] = (context, walk_actor, decimation, agent_cfg.clip_actions)
            self._actor_groups.setdefault(kind, []).append(name)

        from isaaclab_tasks.contrib.microduck.mdp.actions import BiasedJointPositionAction

        self._hold_joint_targets = hold_joint_targets and all(
            context.action_manager.active_terms == ["joint_pos"]
            and type(context.action_manager.get_term("joint_pos")) is BiasedJointPositionAction
            for context, _, _, _ in self._robots.values()
        )
        self._target_refresh_needed = True

        # The current official gait is also the get-up actor; only its velocity command changes.
        self.checkpoint_paths["microduck_recovery"] = self.checkpoint_paths["microduck"]
        self._duck_names = self._actor_groups["microduck"]
        self._duck_indices = {name: index for index, name in enumerate(self._duck_names)}
        self._duck_data = [self.scene[name].data for name in self._duck_names]
        count = len(self._duck_names)
        self._policy_decimation = self._robots[self._duck_names[0]][2]
        self._walk_actor = walk_actor
        self._recovery_mode = torch.zeros(count, dtype=torch.long, device=sim.device)
        self._navigation_modes = None
        self._fall_ticks = torch.zeros_like(self._recovery_mode)
        self._settle_ticks = torch.zeros_like(self._recovery_mode)
        self._upright_ticks = torch.zeros_like(self._recovery_mode)
        self._recovery_ticks = torch.zeros_like(self._recovery_mode)
        self._recovery_attempts = torch.zeros_like(self._recovery_mode)
        self._recovery_completions = torch.zeros_like(self._recovery_mode)
        self._recovery_hold = torch.zeros(count, 14, device=sim.device)
        self._sit_actor = None
        self._sitting_ducks: set[str] = set()
        self._sit_requested = torch.zeros(count, dtype=torch.bool, device=sim.device)
        self._sit_ticks = torch.zeros_like(self._recovery_mode)
        self._seated_ticks = torch.zeros_like(self._recovery_mode)
        self._max_seated_ticks = torch.zeros_like(self._recovery_mode)
        self._posture_frames = {}
        self._initialize_posture_measurements()
        posture_body_indices = []
        body_offset = 0
        for name, data in zip(self._duck_names, self._duck_data):
            foot_ids, trunk_id, _, _ = self._posture_frames[name]
            posture_body_indices.append([body_offset + index for index in (*foot_ids, trunk_id)])
            body_offset += data.body_link_pose_w.torch.shape[1]
        self._posture_body_indices = torch.tensor(posture_body_indices, device=sim.device)
        self._foot_site_offsets = torch.stack([self._posture_frames[name][2] for name in self._duck_names])
        self._nominal_heights = torch.stack([self._posture_frames[name][3] for name in self._duck_names])

    @torch.inference_mode()
    def step(self) -> None:
        """Infer at each policy's trained rate; call exactly once before every physics step."""
        if self._physics_step % self._policy_decimation == 0:
            self._navigation_modes = None
            observations = [
                context.observation_manager.compute(update_history=True)["policy"]
                for context, _, _, _ in self._robots.values()
            ]
            # Identical MicroDuck actors share one GPU inference batch, preserving each manager's history.
            actions = self._microduck_actions(torch.cat(observations, dim=0))
            self._actions_finite.logical_and_(torch.isfinite(actions).all())
            for index, (context, _, _, clip_actions) in enumerate(self._robots.values()):
                action = actions[index : index + 1]
                if clip_actions is not None:
                    action = action.clamp(-clip_actions, clip_actions)
                context.action_manager.process_action(action)
                context.common_step_counter += 1
            self._target_refresh_needed = True
        # Keep an accumulated GPU health flag; synchronizing once per simulated second avoids a CPU/GPU
        # barrier for every robot at every policy tick. A failure is never silently repaired or reset.
        if self._physics_step % self._health_interval == 0 and not self._actions_finite.item():
            raise RuntimeError("A Christmas scene policy produced a non-finite action.")
        self._physics_step += 1

    def _microduck_actions(self, observation: torch.Tensor) -> torch.Tensor:
        """Debounce falls, briefly hold targets, and zero commands while velstand gets up.

        The demo requires standing height before resuming navigation. Raw previous-action
        history remains continuous, including across the sitstand handover, as in Pollen's
        current runtime. Unsuccessful recovery remains a physical policy attempt.
        """
        gravity_z = torch.cat([data.projected_gravity_b.torch for data in self._duck_data], dim=0)[:, 2]
        self._fall_ticks = torch.where(
            (self._recovery_mode == 0) & (gravity_z > -math.sqrt(0.5)), self._fall_ticks + 1, 0
        )
        enter_settle = self._fall_ticks >= 10
        self._recovery_mode = torch.where(enter_settle, 1, self._recovery_mode)
        self._recovery_attempts += enter_settle
        self._recovery_hold = torch.where(enter_settle[:, None], observation[:, 34:48], self._recovery_hold)
        self._settle_ticks = torch.where((self._recovery_mode == 1) & ~enter_settle, self._settle_ticks + 1, 0)
        enter_recovery = (self._recovery_mode == 1) & (self._settle_ticks >= 15)
        self._recovery_mode = torch.where(enter_recovery, 2, self._recovery_mode)
        self._recovery_ticks = torch.where(self._recovery_mode == 2, self._recovery_ticks + 1, 0)
        body_poses = torch.cat([data.body_link_pose_w.torch[0] for data in self._duck_data], dim=0)
        posture_poses = body_poses[self._posture_body_indices]
        feet = posture_poses[:, :2, :3] + quat_apply(posture_poses[:, :2, 3:], self._foot_site_offsets)
        height_ratios = (posture_poses[:, 2, 2] - feet[:, :, 2].mean(dim=1)) / self._nominal_heights
        self._upright_ticks = torch.where(
            (self._recovery_mode == 2) & (gravity_z < -0.85) & (height_ratios > 0.8), self._upright_ticks + 1, 0
        )
        recovered = self._upright_ticks >= 50
        self._recovery_mode = torch.where(recovered, 0, self._recovery_mode)
        self._recovery_completions += recovered
        observation[:, 48:61].masked_fill_((self._recovery_mode != 0)[:, None], 0.0)
        actions = self._walk_actor(observation)
        if self._sitting_ducks:
            sit_active = self._sit_requested & (self._recovery_mode == 0)
            self._sit_ticks = torch.where(sit_active, self._sit_ticks + 1, 0)
            velocity = torch.cat([data.root_vel_w.torch for data in self._duck_data], dim=0)
            linear_speed, angular_speed = velocity.reshape(-1, 2, 3).norm(dim=-1).unbind(dim=1)
            seated_and_settled = (
                sit_active
                & (self._sit_ticks > 100)
                & (height_ratios < 0.5)
                & (gravity_z < -math.sqrt(0.5))
                & (linear_speed < 0.05)
                & (angular_speed < 0.3)
            )
            self._seated_ticks = torch.where(seated_and_settled, self._seated_ticks + 1, 0)
            self._max_seated_ticks = torch.maximum(self._max_seated_ticks, self._seated_ticks)
            sit_observation = observation.clone()
            sit_observation[:, 48:61] = 0.0
            # Official sit_toggle sends flag 1 immediately; ramp_s is its settling window.
            sit_observation[:, 48] = 1.0
            sit_actions = self._sit_actor(sit_observation)
            actions = torch.where(sit_active[:, None], sit_actions, actions)
        else:
            self._sit_ticks.zero_()
            self._seated_ticks.zero_()
        return torch.where((self._recovery_mode == 1)[:, None], self._recovery_hold, actions)

    def _initialize_posture_measurements(self) -> None:
        """Resolve actual USD foot sites and calibrate height from the initialized nominal stance."""
        from pxr import Usd, UsdGeom, UsdPhysics

        from isaaclab.sim import find_matching_prims, get_current_stage

        stage = get_current_stage()
        cache = UsdGeom.XformCache()
        for name in self._actor_groups["microduck"]:
            robot = self.scene[name]
            foot_ids, _ = robot.find_bodies(["ankle_left", "ankle_right"], preserve_order=True)
            trunk_ids, _ = robot.find_bodies("trunk_base", preserve_order=True)
            if len(foot_ids) != 2 or len(trunk_ids) != 1:
                raise ValueError(f"{name} needs two ankle frames and one trunk frame for posture measurement.")
            roots = find_matching_prims(robot.cfg.prim_path, stage=stage)
            if len(roots) != 1:
                raise ValueError(f"Expected one spawned Microduck for {name}, found {len(roots)}.")
            sites = {}
            for prim in Usd.PrimRange(roots[0]):
                if prim.GetName() in ("left_foot", "right_foot"):
                    parent = prim.GetParent()
                    if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                        relative, _ = cache.ComputeRelativeTransform(prim, parent)
                        sites[prim.GetName()] = (parent.GetName(), tuple(relative.ExtractTranslation()))
            expected = (("left_foot", "ankle_left"), ("right_foot", "ankle_right"))
            if any(site not in sites or sites[site][0] != body for site, body in expected):
                raise ValueError(f"{name} foot sites do not belong to the expected ankle bodies: {sites}.")
            offsets = torch.tensor([sites[site][1] for site, _ in expected], device=self.sim.device)
            self._posture_frames[name] = (foot_ids, trunk_ids[0], offsets, None)
            nominal_height = self._posture_height(name).clone()
            if not 0.06 < nominal_height.item() < 0.18:
                raise ValueError(f"{name} nominal trunk-to-foot height is invalid: {nominal_height.item()} m.")
            self._posture_frames[name] = (foot_ids, trunk_ids[0], offsets, nominal_height)

    def _posture_height(self, name: str) -> torch.Tensor:
        """Trunk height above the mean foot sites, independent of floor elevation."""
        foot_ids, trunk_id, offsets, _ = self._posture_frames[name]
        data = self.scene[name].data
        feet = data.body_link_pos_w.torch[0, foot_ids] + quat_apply(data.body_link_quat_w.torch[0, foot_ids], offsets)
        return data.body_link_pos_w.torch[0, trunk_id, 2] - feet[:, 2].mean()

    def _posture_diagnostics(self, name: str) -> dict:
        """Classify measured geometry using Pollen's seated/standing/lying thresholds."""
        height = self._posture_height(name).item()
        nominal = self._posture_frames[name][3].item()
        foot_ids, _, offsets, _ = self._posture_frames[name]
        data = self.scene[name].data
        # Authored foot sites, not the lowest vertices of the sole colliders.
        feet = data.body_link_pos_w.torch[0, foot_ids] + quat_apply(data.body_link_quat_w.torch[0, foot_ids], offsets)
        foot_positions = feet.tolist()
        ratio = height / nominal
        tilt = math.degrees(
            math.acos(max(-1.0, min(1.0, -self.scene[name].data.projected_gravity_b.torch[0, 2].item())))
        )
        posture = "lying" if tilt > 45.0 else "seated" if ratio < 0.5 else "standing" if ratio > 0.8 else "unsure"
        return {
            "classification": posture,
            "trunk_height_above_feet": height,
            "nominal_height_above_feet": nominal,
            "height_ratio": ratio,
            "tilt_degrees": tilt,
            "foot_site_offsets": self._posture_frames[name][2].tolist(),
            "foot_site_positions_w": foot_positions,
            "minimum_foot_site_z_w": min(position[2] for position in foot_positions),
        }

    def enable_sitting(self) -> None:
        """Load the pinned learned posture actor for the optional house sequence."""
        if self._sit_actor is None:
            self._sit_actor, path = _load_pollen_actor(self.sim.device, SIT_URL, SIT_SHA256, "sitstand")
            self.checkpoint_paths["microduck_sitting"] = path

    def request_sit(self, name: str) -> None:
        """Request learned sitting, preserving action history and giving recovery priority."""
        if self._sit_actor is None:
            raise RuntimeError("Call enable_sitting() before requesting the house sitting behavior.")
        index = self._duck_indices[name]
        if name not in self._sitting_ducks:
            self._sitting_ducks.add(name)
            self._sit_requested[index] = True
        self.set_command(name, (0.0, 0.0, 0.0))

    def cancel_sit(self, name: str) -> None:
        """Return responsibility for the next approach to the walking actor."""
        index = self._duck_indices[name]
        if name in self._sitting_ducks:
            self._sitting_ducks.remove(name)
            self._sit_requested[index] = False

    def sit_stalled(self, name: str) -> bool:
        """Detect a sit that stays near standing height past the transition window."""
        index = self._duck_indices[name]
        return self._sit_ticks[index].item() >= 135 and self._posture_height(name).item() > (
            0.8 * self._posture_frames[name][3].item()
        )

    def ready_to_sit(self, name: str) -> bool:
        """Require an upright, quiet actual stance before changing the learned actor."""
        data = self.scene[name].data
        return bool(
            (data.projected_gravity_b.torch[0, 2] < -0.96)
            & (data.root_lin_vel_w.torch[0].norm() < 0.055)
            & (data.root_ang_vel_w.torch[0].norm() < 0.45)
        )

    def is_recovering(self, name: str) -> bool:
        """Return recovery status for low-frequency navigation updates."""
        index = self._duck_indices[name]
        if self._navigation_modes is None:
            self._navigation_modes = self._recovery_mode.tolist()
        return bool(self._navigation_modes[index])

    def apply_actions(self) -> None:
        """Stage the latest processed targets before publishing the scene's commands."""
        if self._hold_joint_targets and not self._target_refresh_needed:
            return
        for context, _, _, _ in self._robots.values():
            context.action_manager.apply_action()
        self._target_refresh_needed = False

    def set_command(self, name: str, velocity: tuple[float, float, float]) -> None:
        """Set body-frame forward/lateral speed [m/s] and yaw rate [rad/s]."""
        if len(velocity) != 3 or not all(math.isfinite(value) for value in velocity):
            raise ValueError("Velocity must contain three finite values.")
        context = self._robots[name][0]
        command = context.command_manager
        velocity = tuple(velocity)
        if velocity != command.velocity:
            command.values["base_velocity"][0] = torch.tensor(velocity, device=context.device)
            command.velocity = velocity

    def diagnostics(self) -> dict:
        """Return checkpoint provenance and measured robot poses for capture metadata."""
        return {
            "checkpoints": dict(self.checkpoint_paths),
            "actions_finite": self._actions_finite.item(),
            "microduck_manifest": f"{MICRODUCK_POLICY_BASE}/manifest.json",
            "walking_source": {"url": WALK_URL, "sha256": WALK_SHA256, "license": "Apache-2.0"},
            "recovery_source": {"url": WALK_URL, "sha256": WALK_SHA256, "license": "Apache-2.0"},
            "sitting_source": (
                {"url": SIT_URL, "sha256": SIT_SHA256, "license": "Apache-2.0"} if self._sit_actor is not None else None
            ),
            "microduck_recovery": {
                name: {
                    "mode": ("walk", "settling", "recovering")[self._recovery_mode[index].item()],
                    "attempts": self._recovery_attempts[index].item(),
                    "completions": self._recovery_completions[index].item(),
                    "attempt_seconds": self._recovery_ticks[index].item() * 0.02,
                    "measured_posture": self._posture_diagnostics(name),
                    "seated_dwell_seconds": self._seated_ticks[index].item() * 0.02,
                    "max_seated_dwell_seconds": self._max_seated_ticks[index].item() * 0.02,
                    "seated_confirmed": self._seated_ticks[index].item() >= 50,
                    "sitting_requested": self._sit_requested[index].item(),
                    "sitting_phase": (
                        "sit"
                        if self._sit_ticks[index].item() > 100
                        else "settling"
                        if self._sit_ticks[index].item() > 0
                        else "inactive"
                    ),
                }
                for index, name in enumerate(self._actor_groups["microduck"])
            },
            "robots": {
                name: {
                    "root_position": self.scene[name].data.root_pos_w.torch[0].tolist(),
                    "projected_gravity": self.scene[name].data.projected_gravity_b.torch[0].tolist(),
                    "heading": self.scene[name].data.heading_w.torch[0].item(),
                    "root_linear_velocity": self.scene[name].data.root_lin_vel_w.torch[0].tolist(),
                    "joint_positions": self.scene[name].data.joint_pos.torch[0].tolist(),
                    "joint_position_targets": context.action_manager.get_term("joint_pos")
                    .processed_actions[0]
                    .tolist(),
                    "command": context.command_manager.get_command("base_velocity")[0].tolist(),
                    "joint_names": list(self.scene[name].joint_names),
                    "policy_period": context.step_dt,
                    "observation_terms": context.observation_manager.active_terms,
                    "action_joint_names": context.action_manager.get_term("joint_pos").IO_descriptor.joint_names,
                }
                for name, (context, _, _, _) in self._robots.items()
            },
        }
