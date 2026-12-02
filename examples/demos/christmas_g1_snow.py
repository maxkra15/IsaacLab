# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Walk the published G1 policy through the Christmas snow at its authored mass.

Use the experimental Newton/Warp runtime documented in ``christmas_scene.md``::

    uv run --no-sync python examples/demos/christmas_g1_snow.py --mpm_mode patches

The snow pack, particle resolution, and feedback strength match the Microduck
scene. G1 keeps its authored masses, inertias, actuators, and policy contract.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.app.logging_utils import configure_console_logging

logger = logging.getLogger("isaaclab.examples.christmas_g1_snow")


def parse_args() -> argparse.Namespace:
    """Read walking, snow, rendering, and capture settings."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max_steps", type=int, default=800, help="Physics ticks at 200 Hz.")
    parser.add_argument("--command_speed", type=float, default=0.3, help="Forward walking command [m/s].")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--capture_dir", type=Path, default=None)
    parser.add_argument("--capture_interval", type=int, default=200)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--voxel_size", type=float, default=0.02)
    parser.add_argument("--grains_per_particle", type=int, default=16)
    parser.add_argument("--grain_advection", choices=("particle_affine", "grid"), default="particle_affine")
    parser.add_argument("--render_quality", choices=("preview", "promo"), default="promo")
    parser.add_argument("--lighting", choices=("soft_day", "winter_sun", "baseline"), default="winter_sun")
    parser.add_argument("--no_snowfall", action="store_true")
    parser.add_argument("--mpm_mode", choices=("full", "sleeping", "patches"), default="patches")
    parser.add_argument("--mpm_solver", choices=("gauss-seidel", "gauss-seidel-soa"), default="gauss-seidel-soa")
    parser.add_argument("--mpm_iterations", type=int, default=100)
    parser.add_argument("--mpm_grid_cells", type=int, default=0)
    parser.add_argument("--mpm_grid_leaves", type=int, default=0)
    parser.add_argument("--disable_cuda_graph", action="store_true")
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["newton_rtx"])
    args = parser.parse_args()
    if not np.isfinite(args.command_speed) or not 0.0 < args.command_speed <= 0.6:
        parser.error("command_speed must be finite and in (0, 0.6] m/s")
    if args.max_steps < 0 or args.capture_interval <= 0:
        parser.error("max_steps must be nonnegative and capture_interval positive")
    if not np.isfinite(args.voxel_size) or not 0.015 <= args.voxel_size <= 0.08:
        parser.error("voxel_size must be finite and between 0.015 and 0.08 m")
    if not 0 <= args.grains_per_particle <= 32 or args.mpm_iterations <= 0:
        parser.error("grains_per_particle must be in [0, 32] and mpm_iterations positive")
    if args.mpm_grid_cells < 0 or args.mpm_grid_leaves < 0:
        parser.error("MPM grid capacities must be nonnegative")
    return args


def run(args: argparse.Namespace, *, recorder_factory=None) -> None:
    """Run policy playback, optionally attaching a read-only state recorder."""
    import torch
    from _christmas_environment import set_christmas_lighting_profile
    from _christmas_g1_policy import G1PolicyController, load_policy_configs
    from _christmas_g1_scene import create_config
    from _christmas_snow_visuals import set_snow_material_profile
    from christmas_scene import _require_mpm_runtime

    from isaaclab.utils.seed import configure_seed

    configure_console_logging(vars(args))
    _require_mpm_runtime(args.mpm_mode, args.mpm_solver)
    configure_seed(args.seed)
    set_christmas_lighting_profile(args.lighting)
    set_snow_material_profile("transport" if args.render_quality == "promo" else "baseline")
    configs = load_policy_configs()
    cfg = create_config(args, configs[0])
    with launch_simulation(cfg, args):
        from _christmas_decor import add_christmas_decorations
        from _christmas_environment import ChristmasEnvironmentAnimation, configure_christmas_environment
        from _christmas_house import HouseAnimation, configure_house_contacts
        from _christmas_mpm_patches import configure_fixed_scenery_proxies
        from _christmas_snow import (
            SnowfallEmitter,
            configure_hill_adhesion,
            configure_snow_patches,
            configure_walking_snow_compaction,
            initialize_snow_history,
            snow_material_diagnostics,
        )

        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(cfg.sim)
        configure_house_contacts(sim)
        add_christmas_decorations(sim_utils.get_current_stage())
        scene = InteractiveScene(cfg.scene)
        environment = configure_christmas_environment(
            sim_utils.get_current_stage(), enabled="newton_rtx" in args.visualizer
        )
        sim.register_interactive_scene(scene)
        sim.reset()
        for robot in scene.articulations.values():
            if not robot.is_fixed_base:
                robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
                robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
            robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
            robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        scene.reset()
        sim.forward()
        scene.update(0.0)
        fixed_proxies = configure_fixed_scenery_proxies(sim)
        hill = configure_hill_adhesion(sim.backend_manager.backend.solver.solver("snow"))
        initialize_snow_history(sim)
        pack = configure_walking_snow_compaction(sim, include_runout=True)
        snowfall = SnowfallEmitter(sim, scene, enabled=not args.no_snowfall)
        patches = configure_snow_patches(sim, None, snowfall, mode=args.mpm_mode, particle_capacity=0)
        controller = G1PolicyController(
            scene, sim, configs, checkpoint=args.checkpoint, robot_name="g1", command_speed=args.command_speed
        )
        house = HouseAnimation(scene, sim)
        sky = ChristmasEnvironmentAnimation(sim, environment)
        scene["shrub"].set_joint_position_target(scene["shrub"].data.default_joint_pos)
        grains = None
        if args.grains_per_particle and sim.visualizers:
            from _christmas_grains import SnowGrainRendering

            grains = SnowGrainRendering(sim)
        recorder = None if recorder_factory is None else recorder_factory(sim, scene, controller)
        if recorder is not None:
            recorder.install()
        if args.capture_dir:
            args.capture_dir.mkdir(parents=True, exist_ok=True)
        robot = scene["g1"]
        report = {
            "dt": cfg.sim.dt,
            "authored_mass_and_inertia": True,
            "command_speed": args.command_speed,
            "warmup_seconds": 0.5,
            "ramp_seconds": 0.5,
            "voxel_size": args.voxel_size,
            "walking_compaction": pack,
            "fixed_proxy_mobility": fixed_proxies,
            "hill_substrate": hill,
            "environment": environment,
            "policy": controller.diagnostics(),
            "samples": [],
        }
        step = 0
        start = time.perf_counter()
        try:
            while sim.is_running() and step <= args.max_steps:
                if step % args.capture_interval == 0 or step == args.max_steps:
                    sample = {
                        "step": step,
                        "time": step * cfg.sim.dt,
                        "root_position": robot.data.root_pos_w.torch.cpu().tolist(),
                        "projected_gravity": robot.data.projected_gravity_b.torch.cpu().tolist(),
                        "snow": snow_material_diagnostics(sim, scene),
                    }
                    report["samples"].append(sample)
                    logger.info("G1 t=%.2f: %s", sample["time"], sample["root_position"])
                    if not sample["snow"]["all_finite"]:
                        raise RuntimeError("Nonfinite snow state; inspect the partial rollout report.")
                    if args.capture_dir and sim.visualizers:
                        from PIL import Image

                        Image.fromarray(sim.visualizers[0].render_rgb_array()).save(
                            args.capture_dir / f"g1_{step:06d}.png"
                        )
                if step == args.max_steps:
                    break
                with torch.inference_mode():
                    now = step * cfg.sim.dt
                    patches.update(now)
                    snowfall.update(now)
                    house.update(now)
                    sky.update(now)
                    ramp = float(np.clip((now - 0.5) / 0.5, 0.0, 1.0))
                    controller.set_command((args.command_speed * ramp, 0.0, 0.0))
                    controller.step()
                    controller.apply_actions()
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    scene.update(cfg.sim.dt)
                step += 1
                if not args.headless and step % cfg.sim.render_interval == 0 and sim.is_rendering:
                    sim.render()
        finally:
            report.update(
                physics_steps=step,
                simulated_seconds=step * cfg.sim.dt,
                wall_seconds=time.perf_counter() - start,
                mpm_activity=patches.diagnostics(),
                policy=controller.diagnostics(),
            )
            if recorder is not None:
                recorder.finish()
            if args.capture_dir:
                (args.capture_dir / "rollout.json").write_text(json.dumps(report, indent=2) + "\n")
            house.close()
            sky.close()
            if grains is not None:
                grains.close()


if __name__ == "__main__":
    run(parse_args())
