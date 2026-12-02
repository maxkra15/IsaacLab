# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare snow resolution and contact margins under one nominal-mass Microduck.

Use the experimental runtime from ``christmas_scene.md``. This bounded lane
reuses the village's snow, robot, actuators, policy, and two-way MPM coupling::

    uv run --no-sync python examples/demos/christmas_snow_footprints.py \
        --voxel_size 0.01 --contact_margin 0.005

Compare against ``--voxel_size 0.02 --contact_margin 0.01``. Keep a separate
``0.01/0.01`` arm to distinguish grid refinement from contact-margin changes.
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

logger = logging.getLogger("isaaclab.examples.christmas_snow_footprints")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the bounded comparison's physical and rendering parameters."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voxel_size", type=float, choices=(0.01, 0.02), default=0.02)
    parser.add_argument("--snow_ppc", type=float, default=8.0, help="Nominal particles per MPM cell in the test bed.")
    parser.add_argument("--contact_margin", type=float, choices=(0.0, 0.001, 0.005, 0.01), default=0.01)
    parser.add_argument("--command_speed", type=float, default=0.32)
    parser.add_argument(
        "--startup_profile",
        choices=("village", "settle"),
        default="village",
        help="Use the village's moving start, or stand for 0.8 s before a short command ramp.",
    )
    parser.add_argument("--max_steps", type=int, default=800, help="Physics ticks at 200 Hz.")
    parser.add_argument("--capture_dir", type=Path, default=None)
    parser.add_argument("--capture_interval", type=int, default=200)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grains_per_particle", type=int, default=16)
    parser.add_argument(
        "--snow_clump_style",
        choices=("rounded", "powder"),
        help="Render walking snow as individual clump meshes in particle-affine RTX renders.",
    )
    parser.add_argument("--grain_advection", choices=("particle_affine", "grid"), default="particle_affine")
    parser.add_argument("--render_quality", choices=("preview", "promo"), default="promo")
    parser.add_argument("--lighting", choices=("soft_day", "winter_sun", "baseline"), default="winter_sun")
    parser.add_argument("--mpm_mode", choices=("full", "sleeping", "patches"), default="patches")
    parser.add_argument("--mpm_solver", choices=("gauss-seidel", "gauss-seidel-soa"), default="gauss-seidel-soa")
    parser.add_argument("--mpm_iterations", type=int, default=100)
    parser.add_argument(
        "--surface_hardening",
        type=float,
        default=None,
        help="Optional skin hardening experiment; match its initial yield cap to the reference material.",
    )
    parser.add_argument(
        "--surface_dilatancy", type=float, default=0.25, help="How much the walking skin expands as it shears."
    )
    parser.add_argument("--disable_cuda_graph", action="store_true")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Measure the policy/physics loop from 1 s onward, without capture reads.",
    )
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["newton_rtx"])
    args = parser.parse_args(argv)
    if args.max_steps < 0 or args.capture_interval <= 0 or args.mpm_iterations <= 0:
        parser.error("Use a nonnegative max_steps and positive capture_interval/mpm_iterations")
    if not np.isfinite(args.snow_ppc) or args.snow_ppc < 8.0:
        parser.error("--snow_ppc must be finite and at least 8")
    if not np.isfinite(args.command_speed) or not 0.0 < args.command_speed <= 0.4:
        parser.error("command_speed must be finite and in (0, 0.4] m/s")
    if not 0 <= args.grains_per_particle <= 32:
        parser.error("grains_per_particle must be between 0 and 32")
    if args.surface_hardening is not None and (
        not np.isfinite(args.surface_hardening) or not 1.0 < args.surface_hardening <= 14.0
    ):
        parser.error("surface_hardening must be finite and in (1, 14]")
    if not np.isfinite(args.surface_dilatancy) or args.surface_dilatancy < 0.0:
        parser.error("--surface_dilatancy must be finite and nonnegative")
    if args.benchmark and (args.max_steps <= 200 or args.visualizer != ["none"]):
        parser.error("benchmark requires max_steps > 200 and --visualizer none")
    return args


def _forward_command(args: argparse.Namespace, time_s: float) -> float:
    """Match the village's proven moving start or the explicit standing control."""
    if args.startup_profile == "village":
        phase = float(np.clip(time_s / 2.0, 0.0, 1.0))
        blend = phase * phase * (3.0 - 2.0 * phase)
        return 0.1 + blend * (args.command_speed - 0.1)
    return args.command_speed * float(np.clip((time_s - 0.8) / 0.2, 0.0, 1.0))


def run(args: argparse.Namespace, *, recorder_factory=None) -> dict:
    """Run an actual walking policy and optionally attach a read-only recorder."""
    import torch
    import warp as wp
    from _christmas_environment import set_christmas_lighting_profile
    from _christmas_footprint_scene import create_config, initialize_coupon_snow, verify_coupon_ground
    from _christmas_policies import ChristmasPolicyController, configure_microduck_actuators, load_policy_configs
    from _christmas_snow_visuals import set_snow_material_profile
    from christmas_scene import _require_mpm_runtime

    from isaaclab.utils.seed import configure_seed

    if args.benchmark and recorder_factory is not None:
        raise ValueError("A benchmark cannot attach a state recorder.")
    configure_console_logging(vars(args))
    _require_mpm_runtime(args.mpm_mode, args.mpm_solver)
    configure_seed(args.seed)
    set_christmas_lighting_profile(args.lighting)
    set_snow_material_profile("transport" if args.render_quality == "promo" else "baseline")
    policies = load_policy_configs()
    cfg = create_config(args, policies, sampling_scale=float(np.cbrt(8.0 / args.snow_ppc)))
    with launch_simulation(cfg, args):
        from _christmas_snow import configure_snow_patches, snow_material_diagnostics

        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(cfg.sim)
        scene = InteractiveScene(cfg.scene)
        sim.register_interactive_scene(scene)
        configure_seed(args.seed)
        sim.reset()
        supplies = configure_microduck_actuators(scene, sim)
        robot = scene["duck_0"]
        robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        scene.reset()
        sim.forward()
        scene.update(0.0)
        fixed = verify_coupon_ground(sim)
        pack = initialize_coupon_snow(
            sim, surface_hardening=args.surface_hardening, surface_dilatancy=args.surface_dilatancy
        )
        patches = configure_snow_patches(sim, None, None, mode=args.mpm_mode, particle_capacity=0)
        configure_seed(args.seed)
        controller = ChristmasPolicyController(scene, sim, policies, duck_speed=_forward_command(args, 0.0))
        grains = None
        if args.grains_per_particle and sim.visualizers:
            from _christmas_footprint_scene import COUPON_CLUMP_BOUNDS
            from _christmas_grains import SnowGrainRendering

            if args.snow_clump_style is None:
                grains = SnowGrainRendering(sim, static_snow=False)
            else:
                preview = args.render_quality == "preview"
                grains = SnowGrainRendering(
                    sim,
                    static_snow=False,
                    grain_radius_scale=2.0 if preview else 1.0,
                    max_grains=16_777_216 if preview else 134_217_728,
                    walking_clump_bounds=COUPON_CLUMP_BOUNDS,
                    clump_style=args.snow_clump_style,
                )
        if args.capture_dir:
            args.capture_dir.mkdir(parents=True, exist_ok=True)
        recorder = None if recorder_factory is None else recorder_factory(sim, scene, controller)
        if recorder is not None:
            recorder.install()
        report = {
            "dt": cfg.sim.dt,
            "voxel_size_m": args.voxel_size,
            "snow_ppc_nominal": args.snow_ppc,
            "contact_margin_m": args.contact_margin,
            "command_speed_m_s": args.command_speed,
            "startup_profile": args.startup_profile,
            "warmup_seconds": 0.0 if args.startup_profile == "village" else 0.8,
            "command_ramp_seconds": 2.0 if args.startup_profile == "village" else 0.2,
            "authored_duck_mass_and_inertia": True,
            "snow_pack": pack,
            "fixed_proxy_mobility": fixed,
            "motor_supplies": supplies,
            "policy": controller.diagnostics(),
            "physical_particles": sim.backend_manager.backend.model.particle_count,
            "benchmark": args.benchmark,
            "recording_enabled": recorder is not None,
            "samples": [],
        }
        step = 0
        start = time.perf_counter()
        benchmark_start = None
        try:
            while sim.is_running() and step <= args.max_steps:
                if args.benchmark and step == 200:
                    wp.synchronize_device(sim.device)
                    benchmark_start = time.perf_counter()
                capture = not args.benchmark and step % args.capture_interval == 0
                if capture or step == args.max_steps:
                    if args.benchmark:
                        wp.synchronize_device(sim.device)
                        report["benchmark_window_wall_seconds"] = time.perf_counter() - benchmark_start
                        report["benchmark_window_simulated_seconds"] = (step - 200) * cfg.sim.dt
                    sample = {
                        "step": step,
                        "time_s": step * cfg.sim.dt,
                        "command_speed_m_s": _forward_command(args, step * cfg.sim.dt),
                        "root_position": robot.data.root_pos_w.torch.cpu().tolist(),
                        "projected_gravity": robot.data.projected_gravity_b.torch.cpu().tolist(),
                        "snow": snow_material_diagnostics(sim, scene),
                        "policy": controller.diagnostics(),
                    }
                    report["samples"].append(sample)
                    if not sample["snow"]["all_finite"]:
                        raise RuntimeError("Nonfinite snow state in the footprint comparison.")
                    logger.info("Duck t=%.2f: %s", sample["time_s"], sample["root_position"])
                    if args.capture_dir and sim.visualizers:
                        from PIL import Image

                        Image.fromarray(sim.visualizers[0].render_rgb_array()).save(
                            args.capture_dir / f"duck_{step:06d}.png"
                        )
                if step == args.max_steps:
                    break
                with torch.inference_mode():
                    now = step * cfg.sim.dt
                    patches.update(now)
                    controller.set_command("duck_0", (_forward_command(args, now), 0.0, 0.0))
                    controller.step()
                    controller.apply_actions()
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    scene.update(cfg.sim.dt)
                step += 1
                if not args.headless and step % cfg.sim.render_interval == 0 and sim.is_rendering:
                    sim.render()
        finally:
            wp.synchronize_device(sim.device)
            report.update(
                physics_steps=step,
                simulated_seconds=step * cfg.sim.dt,
                observed_loop_wall_seconds=time.perf_counter() - start,
                mpm_activity=patches.diagnostics(),
                snow_rendering=None if grains is None else grains.diagnostics(),
                policy=controller.diagnostics(),
                physics_graph_captured=sim.backend_manager.backend.graph is not None,
            )
            if recorder is not None:
                report["recording"] = recorder.finish()
            if args.capture_dir:
                (args.capture_dir / "rollout.json").write_text(json.dumps(report, indent=2) + "\n")
            if grains is not None:
                grains.close()
        return report


if __name__ == "__main__":
    run(parse_args())
