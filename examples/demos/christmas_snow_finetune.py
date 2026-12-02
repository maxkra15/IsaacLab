# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adapt the pinned Microduck walking actor using a bounded native PPO run.

The initial implementation trains one real coupled snow world. Physical options
are forwarded to ``christmas_snow_footprints.py`` so grid, margins and material
can match a validated comparison exactly. For example::

    uv run --no-sync python examples/demos/christmas_snow_finetune.py \
        --output_dir outputs/christmas/snow_ppo_smoke --actor_iterations 8 \
        --voxel_size .01 --contact_margin .005 --visualizer none

Use the experimental Newton/Warp runtime documented in ``christmas_scene.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse training controls and delegate physical options to the coupon demo."""
    from christmas_snow_footprints import parse_args as parse_physics_args

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/christmas/snow_ppo_smoke"))
    parser.add_argument("--actor_iterations", type=int, default=8)
    parser.add_argument("--critic_iterations", type=int, default=2)
    parser.add_argument("--rollout_steps", type=int, default=24, help="50 Hz policy steps per PPO update.")
    parser.add_argument("--episode_seconds", type=float, default=4.0)
    parser.add_argument("--evaluation_seconds", type=float, default=3.98)
    parser.add_argument(
        "--evaluate_checkpoint", type=Path, default=None, help="Replay a native checkpoint without training."
    )
    parser.add_argument(
        "--evaluation_seed",
        type=int,
        default=None,
        help="Replay episode seed; physical construction still uses --seed.",
    )
    parser.add_argument("--learning_rate", type=float, default=2.0e-5)
    parser.add_argument("--critic_learning_rate", type=float, default=1.0e-4)
    parser.add_argument("--exploration_std", type=float, default=0.03, help="Initial action standard deviation [rad].")
    parser.add_argument("--source_policy", type=Path, default=None, help="Local copy of the pinned velstand ONNX.")
    parser.add_argument(
        "--num_envs", type=int, choices=(1,), default=1, help="The first physical adapter owns one world."
    )
    training, physical = parser.parse_known_args(argv)
    args = parse_physics_args(
        [
            "--voxel_size",
            ".01",
            "--contact_margin",
            ".005",
            "--visualizer",
            "none",
            "--grains_per_particle",
            "0",
            "--headless",
            *physical,
        ]
    )
    for name, value in vars(training).items():
        setattr(args, name, value)
    if args.benchmark:
        parser.error("Use the coupon's separate benchmark; PPO includes reset, evaluation and optimization work.")
    if args.actor_iterations < 1 or args.critic_iterations < 0 or args.rollout_steps < 2:
        parser.error("Use actor_iterations>=1, critic_iterations>=0 and rollout_steps>=2")
    if not 0.1 <= args.episode_seconds <= 10.0 or not 0 < args.evaluation_seconds < args.episode_seconds:
        parser.error("Use episode_seconds in [0.1, 10] and evaluation_seconds between zero and the episode horizon")
    return args


def run(args: argparse.Namespace, *, recorder_factory=None) -> dict:
    """Initialize validated coupon physics, then run the standard PPO adapter."""
    from _christmas_environment import set_christmas_lighting_profile
    from _christmas_footprint_scene import create_config, initialize_coupon_snow, verify_coupon_ground
    from _christmas_policies import ChristmasPolicyController, configure_microduck_actuators, load_policy_configs
    from _christmas_snow_ppo import evaluate_actor, finetune_policy, load_checkpoint_actor
    from _christmas_snow_visuals import set_snow_material_profile
    from christmas_scene import _require_mpm_runtime

    from isaaclab.app import launch_simulation
    from isaaclab.app.logging_utils import configure_console_logging
    from isaaclab.utils.seed import configure_seed

    configure_console_logging(vars(args))
    _require_mpm_runtime(args.mpm_mode, args.mpm_solver)
    configure_seed(args.seed)
    set_christmas_lighting_profile(args.lighting)
    set_snow_material_profile("transport" if args.render_quality == "promo" else "baseline")
    policies = load_policy_configs()
    cfg = create_config(args, policies)
    with launch_simulation(cfg, args):
        from _christmas_snow import configure_snow_patches
        from _christmas_snow_rl import ChristmasSnowRLEnv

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
        ground = verify_coupon_ground(sim)
        pack = initialize_coupon_snow(sim, surface_hardening=args.surface_hardening)
        patches = configure_snow_patches(sim, None, None, mode=args.mpm_mode, particle_capacity=0)
        configure_seed(args.seed)
        controller = ChristmasPolicyController(
            scene,
            sim,
            policies,
            checkpoint_overrides={"microduck": str(args.source_policy)} if args.source_policy else None,
            duck_speed=0.1,
        )
        env = ChristmasSnowRLEnv(
            sim,
            scene,
            controller,
            patches=patches,
            episode_seconds=args.episode_seconds,
            command_speed=args.command_speed,
            startup_profile=args.startup_profile,
            seed=args.seed,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        setup = {
            "physical_arguments": {
                name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()
            },
            "motor_supplies": supplies,
            "ground": ground,
            "snow_pack": pack,
            "policy": controller.diagnostics(),
            "physics_dt_s": cfg.sim.dt,
            "policy_period_s": cfg.sim.dt * cfg.decimation,
            "rl_environment": env.diagnostics(),
            "single_world_smoke": True,
        }
        (args.output_dir / "physics_setup.json").write_text(json.dumps(setup, indent=2) + "\n")
        recorder = None if recorder_factory is None else recorder_factory(sim, scene, controller)
        if recorder is not None:
            recorder.install()
        try:
            if args.evaluate_checkpoint is not None:
                actor, provenance = load_checkpoint_actor(env, policies["microduck"][1], args.evaluate_checkpoint)
                report = {
                    **provenance,
                    "evaluation": evaluate_actor(
                        env,
                        actor,
                        seed=args.seed if args.evaluation_seed is None else args.evaluation_seed,
                        policy_steps=max(1, round(args.evaluation_seconds / 0.02)),
                    ),
                }
                (args.output_dir / "checkpoint_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
                return report
            return finetune_policy(
                env,
                policies["microduck"][1],
                controller.checkpoint_paths["microduck"],
                args.output_dir,
                actor_iterations=args.actor_iterations,
                critic_iterations=args.critic_iterations,
                learning_rate=args.learning_rate,
                critic_learning_rate=args.critic_learning_rate,
                exploration_std=args.exploration_std,
                rollout_steps=args.rollout_steps,
                evaluation_steps=max(1, round(args.evaluation_seconds / 0.02)),
                seed=args.seed,
            )
        finally:
            if recorder is not None:
                recorder.finish()
            env.close()


if __name__ == "__main__":
    run(parse_args())
