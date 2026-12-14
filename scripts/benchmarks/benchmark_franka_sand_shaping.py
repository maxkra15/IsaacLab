# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay one recorded Franka stroke from the same settled bed with full or streaming MPM."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import gymnasium as gym
import newton
import numpy as np
import torch
from isaaclab_newton.physics import reset_mpm_solver_state

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import configure_sand_resolution
from isaaclab_tasks.contrib.franka_sand_shaping.shape_reset_bank import MPM_SNAPSHOT_FIELDS, bed_layout
from isaaclab_tasks.contrib.franka_sand_shaping.streaming.env import BoundedFrankaWorkspace
from isaaclab_tasks.contrib.franka_sand_shaping.streaming.gpu_window import GpuWindow
from isaaclab_tasks.contrib.franka_sand_shaping.streaming.substrate import WindowSpec, install_window
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

_TAPE = Path(__file__).with_name("data") / "franka_sand_stroke.csv"
_WARMUP = 36


def restore_full_bed(env, flat_file: Path) -> None:
    """Restore both arm and material, including MPM history, before the first control."""
    ids = torch.zeros(1, dtype=torch.long, device=env.device)
    with np.load(flat_file, allow_pickle=False) as state:

        def tensor(name):
            return torch.as_tensor(state[name], device=env.device).unsqueeze(0)

        env.robot.write_joint_position_to_sim_index(position=tensor("joint_position_all").reshape(1, -1), env_ids=ids)
        env.robot.write_joint_velocity_to_sim_index(velocity=tensor("joint_velocity_all").reshape(1, -1), env_ids=ids)
        env._joint_target.copy_(tensor("joint_target").reshape_as(env._joint_target))
        env.robot.actuators.target_command.set_position_index(
            value=env._joint_target, joint_ids=env._joint_ids, env_ids=ids
        )
        particles = tensor("particles")
        particles[..., :3] += env.scene.env_origins[:, None]
        env.media.write_nodal_state_to_sim_index(particles, env_ids=ids)
        reset_mpm_solver_state(env._backend, flags=newton.StateFlags.BODY | newton.StateFlags.PARTICLE)
        history = {f"mpm_{name}": tensor(f"mpm_{name}") for name in MPM_SNAPSHOT_FIELDS}
        env._restore_shape_history(ids, history, ids)
        env._actions.copy_(tensor("action").reshape_as(env._actions))
        env._episode_flat_surface.copy_(tensor("flat_surface"))
        env._update_surface()


def main():
    """Measure synchronized control throughput after the fixed replay warmup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "stream"), required=True)
    parser.add_argument("--flat-state", type=Path, default=Path("datasets/franka_auer_crate/flat.npz"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--particle-capacity", type=int, help="Override the streaming particle pool size.")
    parser.add_argument("--footprint-capacity", type=int, help="Override the streaming patch particle budget.")
    parser.add_argument("--active-cell-capacity", type=int, help="Override the streaming sparse active-cell reserve.")
    parser.add_argument("--surface-output", type=Path, help="Save the initial and final tray height fields in meters.")
    args = parser.parse_args()
    overrides = (args.particle_capacity, args.footprint_capacity, args.active_cell_capacity)
    if any(value is not None for value in overrides) and (
        args.mode != "stream" or any(value is not None and value <= 0 for value in overrides)
    ):
        parser.error("Streaming capacity overrides require --mode stream and positive values.")

    full_task = "IsaacContrib-Franka-SandShape-Workspace"
    cfg_task = full_task if args.mode == "full" else "IsaacContrib-Franka-SandStroke-GpuWindow"
    cfg = parse_env_cfg(cfg_task, device=args.device, num_envs=1)
    with np.load(args.flat_state, allow_pickle=False) as state:
        layout = state["bed_layout"]
    if layout.shape != (8,) or not np.isfinite(layout).all() or (layout[-2:] <= 0).any():
        raise ValueError("The flat snapshot must specify a finite bed layout and positive MPM resolution.")
    voxel, samples_per_edge = map(float, layout[-2:])
    cfg.scene.media.spawn.particles_per_cell = samples_per_edge
    configure_sand_resolution(cfg, voxel)
    if not np.allclose(layout, bed_layout(cfg)):
        raise ValueError("The flat snapshot must use the configured crate geometry.")
    cfg.seed = 831
    cfg.episode_length_s = 45.0
    cfg.goal_curriculum_level = 0
    cfg.terminate_on_success = False
    cfg.training_mpm_mode = "full"
    cfg.settle_time = 0.0
    material = cfg.scene.media.spawn.material
    if material.hardening != 0:
        raise ValueError("The reference stroke requires non-hardening sand.")
    material.hardening_rate = material.softening_rate = 0.0
    tape = np.loadtxt(_TAPE, dtype=np.float32, delimiter=",")
    if args.mode == "stream":
        spec = WindowSpec(args.particle_capacity or cfg.window_particle_capacity, args.flat_state)
        footprint = args.footprint_capacity or cfg.footprint_capacity
        if args.active_cell_capacity is not None:
            cfg.sparse_reserve_per_world = (args.active_cell_capacity, *cfg.sparse_reserve_per_world[1:])
        install_window(cfg, spec)

    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), torch.inference_mode():
        game = gym.make(full_task, cfg=cfg) if args.mode == "full" else BoundedFrankaWorkspace(cfg)
        try:
            env = game.unwrapped
            game.reset(seed=cfg.seed)
            window = None
            if args.mode == "full":
                restore_full_bed(env, args.flat_state)
            else:
                window = GpuWindow(env, spec, footprint_capacity=footprint)
            initial_outside_bed_mass = env._outside_bed_mass.item()
            if args.surface_output:
                initial_surface = env.surface_in_tray_frame[0].clone()
            actions = torch.as_tensor(tape, device=env.device)
            invalid = torch.zeros(1, dtype=torch.bool, device=env.device)
            for index, action in enumerate(actions):
                if index == _WARMUP:
                    torch.cuda.synchronize(env.device)
                    start = time.perf_counter()
                if window is not None:
                    window.update()
                obs, reward, terminated, truncated, _ = game.step(action[None])
                invalid |= terminated | truncated | env._invalid
            torch.cuda.synchronize(env.device)
            elapsed = time.perf_counter() - start
            env._mpm.check_sparse_grid_rebuild_status()
            if invalid.any() or not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                raise RuntimeError("The replay reset prematurely or ended with a nonfinite observation or reward.")
            with args.flat_state.open("rb") as snapshot:
                flat_sha256 = hashlib.file_digest(snapshot, "sha256").hexdigest()
            summary = {
                "mode": args.mode,
                "gpu": torch.cuda.get_device_name(env.device),
                "newton_version": newton.__version__,
                "particle_slots": env.media.particles_per_object,
                "voxel_size_m": voxel,
                "samples_per_voxel_edge": samples_per_edge,
                "active_cell_capacity": env._mpm.max_active_cell_count,
                "physics_steps_per_control": cfg.decimation,
                "flat_state_sha256": flat_sha256,
                "actions_sha256": hashlib.sha256(tape.tobytes()).hexdigest(),
                "warmup_controls": _WARMUP,
                "timed_controls": len(tape) - _WARMUP,
                "control_steps_per_second": (len(tape) - _WARMUP) / elapsed,
                "initial_outside_bed_mass_g": 1000.0 * initial_outside_bed_mass,
                "outside_bed_mass_g": 1000.0 * env._outside_bed_mass.item(),
            }
            if window is not None:
                summary["window"] = window.stats()
            if args.surface_output:
                args.surface_output.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    args.surface_output,
                    initial=initial_surface.cpu().numpy(),
                    final=env.surface_in_tray_frame[0].cpu().numpy(),
                    cell_xy=env._cells.cpu().numpy(),
                )
            print(json.dumps(summary, indent=2, allow_nan=False))
        finally:
            game.close()


if __name__ == "__main__":
    main()
