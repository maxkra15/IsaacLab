# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab holiday village with policy-driven ducks and coupled solver exhibits.

Run from the checkout with the experimental runtime documented in christmas_scene.md::

    uv run --no-sync python examples/demos/christmas_scene.py --camera festival
    uv run --no-sync python examples/demos/christmas_scene.py --camera train
    uv run --no-sync python examples/demos/christmas_scene.py --no_festival --camera story
    uv run --no-sync python examples/demos/christmas_scene.py --mpm_mode full --visualizer newton_gl

Use --capture_dir to save actual simulation frames and a rollout report. No robot
is teleported upright on falling: the Microduck policy must recover by acting.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.app.logging_utils import configure_console_logging

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg

logger = logging.getLogger("isaaclab.examples.christmas")


@dataclass
class ChristmasDemoCfg:
    """Scene and simulator settings for one policy playback world."""

    scene: InteractiveSceneCfg
    sim: SimulationCfg
    decimation: int = 4


def _set_preview_defaults(args: argparse.Namespace) -> None:
    """Resolve optional settings before validating the requested profile."""
    if args.voxel_size is None:
        args.voxel_size = 0.025 if args.realtime else 0.02
    if args.grains_per_particle is None:
        args.grains_per_particle = int(args.snow_surface) if args.realtime else 16
    if args.coupling_substeps is None:
        args.coupling_substeps = (1 if args.snow_mode == "mpm" else 2) if args.realtime else 4
    args.no_snowfall |= args.realtime


def parse_args() -> argparse.Namespace:
    """Parse scene quality, capture, and ordinary runtime options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--max_steps", type=int, default=None, help="Physics ticks at 200 Hz; defaults to the selected sequence length."
    )
    parser.add_argument("--voxel_size", type=float, help="Physical snow grid spacing [m].")
    parser.add_argument("--snow_ppc", type=float, default=8.0, help="Nominal particles per MPM cell in railway drifts.")
    parser.add_argument(
        "--train_snow_dilatancy", type=float, default=0.0, help="How much railway powder expands as it shears."
    )
    parser.add_argument(
        "--contact_margin", type=float, default=None, help="Explicit robot snow margin [m]; default is half a voxel."
    )
    parser.add_argument(
        "--surface_hardening",
        type=float,
        default=None,
        help="Match the walking skin's initial cap with faster hardening.",
    )
    parser.add_argument(
        "--surface_dilatancy", type=float, default=0.25, help="How much the walking skin expands as it shears."
    )
    parser.add_argument("--num_ducks", type=int, choices=(2, 3, 8, 10, 12))
    parser.add_argument(
        "--duck_speed",
        type=float,
        default=None,
        help="Duck forward command [m/s]. Defaults to 0.1 for the walk and 0.32 for the sleigh.",
    )
    parser.add_argument(
        "--duck_mass_scale", type=float, default=1.0, help="Scale duck link mass and inertia; retain motor limits."
    )
    parser.add_argument("--capture_dir", type=Path, default=None)
    parser.add_argument(
        "--camera",
        choices=(
            "festival",
            "train",
            "plough",
            "story",
            "showcase",
            "action",
            "overview",
            "ducks",
            "house",
            "interior",
        ),
        default="festival",
    )
    parser.add_argument("--no_festival", action="store_true", help="Omit the train and NVIDIA holiday decorations.")
    parser.add_argument("--sequence", choices=("full", "winter", "house", "sleigh", "parade"), default="full")
    parser.add_argument("--cutaway", action="store_true", help="Hide the cabin roof to inspect the interior.")
    parser.add_argument(
        "--train_cutaway", choices=("inner", "outer"), help="Expose the selected steam cylinder bore in the parade."
    )
    parser.add_argument("--capture_interval", type=int, default=400, help="Physics ticks between PNG captures.")
    parser.add_argument("--headless", action="store_true", help="Capture without opening a window.")
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Use a 960×600 preview, localized parade snow, and one MPM exchange per tick by default.",
    )
    parser.add_argument(
        "--simplified_colliders",
        action="store_true",
        help="Try longer collision sections on the railway and alpine toboggan course.",
    )
    parser.add_argument("--grains_per_particle", type=int, help="Passive rendered grains per physical particle.")
    parser.add_argument(
        "--snow_surface",
        action="store_true",
        help="Reconstruct settled terrain snow in RTX. The railway keeps visible grains.",
    )
    parser.add_argument(
        "--snow_look",
        choices=("standard", "powder"),
        help="Use the shared fine powder texture and sparse crystalline highlights on reconstructed snow.",
    )
    parser.add_argument("--light_decorator_asset", type=Path, help="Play a baked G1 light-hanging animation in RTX.")
    parser.add_argument(
        "--continuous_story", action="store_true", help="Run the full passenger lap and cabin story live."
    )
    parser.add_argument(
        "--snow_clump_style",
        choices=("rounded", "powder"),
        default="rounded",
        help="Mesh shape of railway snow clumps in particle-affine RTX renders.",
    )
    parser.add_argument(
        "--grain_advection",
        choices=("particle_affine", "grid"),
        default="particle_affine",
        help="Visual grains follow each particle's deformation, or also sample the full grid velocity field.",
    )
    parser.add_argument(
        "--render_quality",
        choices=("preview", "promo"),
        default="preview",
        help="Fast RTX preview, or offline path tracing with longer grain-light paths.",
    )
    parser.add_argument(
        "--lighting",
        choices=("soft_day", "winter_sun", "winter_glow", "christmas_evening", "baseline"),
        default="soft_day",
        help="Choose overcast, directional daylight, warm winter light, or neutral lighting.",
    )
    parser.add_argument("--pose_only", action="store_true", help="Hold default joint poses for scene inspection.")
    parser.add_argument("--disable_cuda_graph", action="store_true")
    parser.add_argument(
        "--snow_mode",
        choices=("mpm", "rigid"),
        default="mpm",
        help="Simulate deforming snow with MPM, or use a rigid floor with the same snow material.",
    )
    parser.add_argument(
        "--mpm_mode",
        choices=("full", "sleeping", "patches"),
        default="patches",
        help="Native GPU activity patches, sleeping without compaction, or the full-MPM reference.",
    )
    parser.add_argument(
        "--mpm_solver",
        choices=("gauss-seidel", "gauss-seidel-soa"),
        default="gauss-seidel-soa",
        help="Contact-aware stress solver after the retained conjugate-gradient warm start.",
    )
    parser.add_argument(
        "--mpm_iterations",
        type=int,
        help="Iteration ceiling per stress solver; use 150 for the reference.",
    )
    parser.add_argument(
        "--coupling_substeps",
        type=int,
        choices=(1, 2, 4),
        help="Coupled MJWarp and MPM exchanges per physics tick.",
    )
    parser.add_argument(
        "--mpm_capacity",
        type=int,
        default=0,
        help="Evaluation slots after 1 s of classification; 0 keeps full capacity, positive values need 32-slot pages.",
    )
    parser.add_argument(
        "--mpm_grid_cells",
        type=int,
        default=0,
        help="Reserved sparse cells; 0 uses the measured 2 cm profile, or conservative bounds at other resolutions.",
    )
    parser.add_argument(
        "--mpm_grid_leaves",
        type=int,
        default=0,
        help="Reserved sparse leaf nodes; 0 follows the grid capacity profile.",
    )
    parser.add_argument("--no_snowfall", action="store_true", help="Disable the finite physical snowfall reservoir.")
    parser.add_argument("--no_snowballs", action="store_true", help="Alias for --snowball_model none.")
    parser.add_argument(
        "--snowball_model",
        choices=("none", "mpm", "adhesive_core"),
        default="none",
        help="Walk without a ball, or add an MPM seed or a rigid core with optional adhesion.",
    )
    parser.add_argument("--core_adhesion", type=float, default=0.0, help="Core-only MPM contact adhesion [Pa].")
    parser.add_argument(
        "--stop_when_seated", action="store_true", help="End after every duck sits steadily for three seconds."
    )
    parser.add_argument("--seed", type=int, default=42)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["newton_rtx"])
    args = parser.parse_args()
    _set_preview_defaults(args)
    if args.no_snowballs:
        args.snowball_model = "none"
    if args.snow_mode == "rigid" and args.snowball_model != "none":
        parser.error("--snowball_model requires --snow_mode mpm.")
    if args.max_steps is None:
        from _christmas_parade import PARADE_DURATION_SECONDS

        args.max_steps = {
            "full": 18000,
            "winter": 2400,
            "house": 18000,
            "sleigh": 1800,
            "parade": 40000 if args.continuous_story else int(200 * PARADE_DURATION_SECONDS),
        }[args.sequence]
    sleigh = args.sequence in ("sleigh", "parade")
    teams = {"sleigh": (8,), "parade": (10 if args.no_festival or args.continuous_story else 12,)}.get(
        args.sequence, (3, 2)
    )
    if args.continuous_story and (
        args.sequence != "parade" or args.no_festival or args.pose_only or args.train_cutaway is not None
    ):
        parser.error("--continuous_story needs the live parade policies, festival, and complete locomotive.")
    if args.num_ducks is None:
        args.num_ducks = teams[0]
    if args.num_ducks not in teams:
        parser.error(f"The {args.sequence} sequence supports duck counts {teams}.")
    if args.duck_speed is None:
        args.duck_speed = 0.32 if sleigh else 0.1
    if args.mpm_iterations is None:
        args.mpm_iterations = 35 if args.realtime else 150 if sleigh else 100
    if sleigh and args.contact_margin is None:
        args.contact_margin = 0.001 if args.voxel_size == 0.01 else 0.004
    if sleigh and args.surface_hardening is None:
        args.surface_hardening = 10.0
    if (sleigh and args.snowball_model != "none") or (args.sequence == "sleigh" and args.stop_when_seated):
        parser.error("The tow sequences use a clear snow lane. Fireplace cues are available in the parade.")
    if not np.isfinite(args.voxel_size) or not 0.01 <= args.voxel_size <= 0.08:
        parser.error("--voxel_size must be finite and between 0.01 and 0.08 m")
    if not np.isfinite(args.snow_ppc) or args.snow_ppc < 8.0:
        parser.error("--snow_ppc must be finite and at least 8")
    if not np.isfinite(args.train_snow_dilatancy) or args.train_snow_dilatancy < 0.0:
        parser.error("--train_snow_dilatancy must be finite and nonnegative")
    if args.contact_margin is not None and (
        not np.isfinite(args.contact_margin) or not 0.0 <= args.contact_margin <= 0.04
    ):
        parser.error("--contact_margin must be finite and in [0, 0.04] m")
    if args.surface_hardening is not None and (
        not np.isfinite(args.surface_hardening) or not 1.0 < args.surface_hardening <= 14.0
    ):
        parser.error("--surface_hardening must be finite and in (1, 14]")
    if not np.isfinite(args.surface_dilatancy) or args.surface_dilatancy < 0.0:
        parser.error("--surface_dilatancy must be finite and nonnegative")
    if not 0 <= args.grains_per_particle <= 32:
        parser.error("grains_per_particle must be between 0 and 32")
    if (
        args.snow_mode == "mpm"
        and args.snow_surface
        and (
            "newton_rtx" not in (args.visualizer or [])
            or not args.grains_per_particle
            or args.grain_advection != "particle_affine"
        )
    ):
        parser.error("--snow_surface requires Newton RTX, positive grains per particle, and particle-affine advection")
    if not np.isfinite(args.duck_speed) or abs(args.duck_speed) > 0.4:
        parser.error("duck_speed must be finite and within the trained range [-0.4, 0.4] m/s")
    if not np.isfinite(args.duck_mass_scale) or args.duck_mass_scale <= 0.0:
        parser.error("duck_mass_scale must be finite and positive")
    if args.capture_interval <= 0 or args.max_steps < -1:
        parser.error("capture_interval must be positive; max_steps must be -1 or nonnegative")
    if not np.isfinite(args.core_adhesion) or args.core_adhesion < 0:
        parser.error("core_adhesion must be finite and nonnegative")
    if args.mpm_capacity < 0 or args.mpm_capacity % 32 or (args.mpm_capacity and args.mpm_mode != "patches"):
        parser.error("mpm_capacity must be zero, or a positive multiple of 32 in patches mode")
    if args.mpm_grid_cells < 0 or args.mpm_grid_leaves < 0:
        parser.error("mpm_grid_cells and mpm_grid_leaves must be nonnegative")
    if args.mpm_iterations <= 0:
        parser.error("mpm_iterations must be positive")
    return args


def create_config(args: argparse.Namespace, policies: dict) -> ChristmasDemoCfg:
    """Compose scene assets with the same robot definitions used by each policy."""
    from _christmas_camera import (
        HEARTH_CAMERA_EYE,
        HEARTH_CAMERA_TARGET,
        WALKING_CAMERA_EYE,
        WALKING_CAMERA_TARGET,
        WOODLAND_CAMERA_EYE,
        WOODLAND_CAMERA_FOCAL_LENGTH,
        WOODLAND_CAMERA_TARGET,
    )
    from _christmas_choreography import walking_spawn_poses
    from _christmas_decor import HOUSE_CENTER, scenery_point
    from _christmas_house import house_door_cfg
    from _christmas_shrub import create_shrub_cfg
    from _christmas_snow import create_coupled_physics, create_snow_assets, create_snow_ground_cfg
    from _christmas_snow_visuals import SNOW_COLOR, snow_render_settings
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonRTXBackendCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.visualizers import VisualizerCfg, WindowCfg

    from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_BACKLASH_CFG

    ground_material = policies["microduck"][0].scene.terrain.physics_material.copy()
    snow_enabled = args.snow_mode == "mpm"
    local_snow = args.realtime and args.continuous_story
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene.decorations = AssetBaseCfg(prim_path="/World/Christmas", spawn=None)
    scene.house_door = house_door_cfg()
    scene.shrub = create_shrub_cfg()
    if args.snowball_model == "adhesive_core":
        from _christmas_snowball_assets import create_snowball_core_cfg, create_snowball_gate_cfg

        scene.snowball_core = create_snowball_core_cfg()
        scene.snowball_gate = create_snowball_gate_cfg()
    robot_contact_skin = args.voxel_size / 2.0 if args.contact_margin is None else args.contact_margin
    snow_south_edge = None
    if args.sequence in ("sleigh", "parade"):
        from _christmas_sleigh import (
            PARADE_SLEIGH_START,
            SLEIGH_SNOW_SOUTH_EDGE,
            SLEIGH_START,
            create_sleigh_cfg,
            sleigh_team_poses,
        )

        snow_south_edge = SLEIGH_SNOW_SOUTH_EDGE
        sled_position = PARADE_SLEIGH_START if args.sequence == "parade" and not args.no_festival else SLEIGH_START
        scene.sleigh = create_sleigh_cfg(
            position=sled_position, riders="g1" if args.sequence == "parade" else None, rigid_snow=not snow_enabled
        )
        poses = sleigh_team_poses(sled_position)
    else:
        poses = walking_spawn_poses(args.num_ducks, scenery_point(HOUSE_CENTER)[0])
    if args.sequence == "parade":
        from _christmas_parade import create_hill_toboggan_cfg, parade_duck_poses

        if args.continuous_story:
            from _christmas_toboggan_course import create_toboggan_course_cfg

            scene.toboggan_course = create_toboggan_course_cfg(simplify_colliders=args.simplified_colliders)
        else:
            poses = parade_duck_poses(scenery_point(HOUSE_CENTER)[0], poses)
        scene.toboggan = create_hill_toboggan_cfg(supporting_cast=args.continuous_story)
    scene.ground = create_snow_ground_cfg(
        ground_material.copy(), south_edge=snow_south_edge, rigid_snow=not snow_enabled
    )
    locations = list(enumerate((x, y, 0.0, yaw) for x, y, yaw in poses))
    if args.sequence == "parade" and not args.no_festival:
        from _christmas_train import train_passenger_poses

        if args.continuous_story:
            from _christmas_train_passengers import station_boarding_poses

            locations.extend(enumerate(station_boarding_poses(), start=10))
        else:
            locations.extend(enumerate(train_passenger_poses(), start=len(locations)))
    for index, (x, y, elevation, yaw) in locations:
        robot = policies["microduck"][0].scene.robot.copy()
        robot.prim_path = f"{{ENV_REGEX_NS}}/Microduck_{index}"
        robot.init_state.pos = (x, y, elevation + robot.init_state.pos[2] + max(0.03, 0.02 + robot_contact_skin))
        robot.init_state.rot = (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))
        robot.spawn.usd_path = MICRODUCK_ALLCOLLISIONS_BACKLASH_CFG.spawn.usd_path
        # Extra battery/head geometry must contact snow and other objects,
        # but its internal contacts obstruct the minimal-geometry walking actor.
        robot.spawn.articulation_props.self_collision_enabled = False
        robot.spawn.make_uninstanceable = True
        # Keep the validated 3 cm initial lift when using the finer margin.
        # The default half-voxel skin also supports the snow-to-entry handoff.
        robot.spawn.collision_props = [
            sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            NewtonCollisionCfg(contact_margin=robot_contact_skin, contact_gap=0.0),
        ]
        setattr(scene, f"duck_{index}", robot)
    if snow_enabled:
        for name, asset in create_snow_assets(
            args.voxel_size,
            args.seed,
            grains_per_particle=args.grains_per_particle,
            snowfall=not args.no_snowfall,
            include_seed=args.snowball_model == "mpm",
            south_edge=snow_south_edge,
            clearing_snow=args.sequence == "parade",
            mountain_railway=args.sequence == "parade" and not args.no_festival,
            toboggan_berm=args.sequence == "parade" and not args.continuous_story,
            toboggan_course_finish=args.continuous_story,
            local_snow=local_snow,
        ).items():
            setattr(scene, name, asset)
    if not args.no_festival:
        from _christmas_festival import add_festival_assets

        sampling_scale = float(np.cbrt(8.0 / args.snow_ppc))
        add_festival_assets(
            scene,
            voxel_size=args.voxel_size,
            grains_per_particle=args.grains_per_particle,
            sampling_scale=sampling_scale,
            vertical_sampling_scale=sampling_scale,
            powder_dilatancy=args.train_snow_dilatancy,
            drift_depth_scale=0.5 if args.sequence == "parade" else 1.0,
            parade_traction=args.sequence == "parade",
            passenger_service=args.sequence == "parade",
            cylinder_cutaway=args.train_cutaway,
            snow_enabled=snow_enabled,
        )
    if args.continuous_story and snow_enabled:
        from _christmas_village_boardwalk import clear_particles

        clear_particles(scene)
    scene.light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=600.0, color=(1.0, 1.0, 1.0)),
    )
    backends = {
        "newton_gl": NewtonGLBackendCfg(
            sky_upper_color=(0.035, 0.065, 0.12),
            sky_lower_color=(0.36, 0.45, 0.58),
            light_color=(1.0, 0.88, 0.72),
            particle_color=SNOW_COLOR,
        ),
        "newton_rtx": NewtonRTXBackendCfg(render_settings=snow_render_settings(args.render_quality)),
    }
    if args.grains_per_particle:
        from _christmas_grains import SnowGLVisualizer, SnowRTXVisualizer

        backends["newton_gl"].class_type = SnowGLVisualizer
        backends["newton_gl"].show_particles = False
        backends["newton_rtx"].class_type = SnowRTXVisualizer
    selected = args.visualizer or []
    if any(name not in backends and name != "none" for name in selected):
        raise ValueError("This demo supports newton_gl, newton_rtx, or none.")
    eye, lookat, focal_length = {
        "festival": ((3.8, -5.1, 3.35), (-0.24, 1.21, 0.61), 22.0),
        "train": ((3.05, -2.10, 3.25), (1.14, 0.55, 0.16), 24.0),
        "plough": ((0.07, 0.92, 0.77), (1.46, 1.74, 0.21), 31.0),
        "story": (
            WALKING_CAMERA_EYE if args.snowball_model == "none" else WOODLAND_CAMERA_EYE,
            WALKING_CAMERA_TARGET if args.snowball_model == "none" else WOODLAND_CAMERA_TARGET,
            WOODLAND_CAMERA_FOCAL_LENGTH,
        ),
        "action": ((-0.35, -1.35, 0.65), (-2.5, 0.65, 0.20), 24.0),
        "overview": ((1.6, -3.8, 3.6), (-2.0, 1.5, 0.75), 24.0),
        "showcase": ((1.6, -3.8, 3.6), (-2.0, 1.5, 0.75), 24.0),
        "ducks": ((-0.85, -0.5, 0.45), (-1.8, 0.55, 0.15), 28.0),
        "house": (scenery_point((0.0, -0.8, 2.4)), scenery_point((-2.5, 4.2, 0.75)), 30.0),
        "interior": (HEARTH_CAMERA_EYE, HEARTH_CAMERA_TARGET, 16.0),
    }[args.camera]
    if args.camera == "house" and args.cutaway:
        eye, lookat, focal_length = scenery_point((1.0, -1.0, 4.5)), scenery_point((-2.5, 4.3, 0.7)), 24.0
    if args.sequence == "sleigh" and args.camera in ("festival", "story", "showcase"):
        from _christmas_sleigh import SLEIGH_CAMERA_EYE, SLEIGH_CAMERA_TARGET, SLEIGH_FOCAL_LENGTH

        eye, lookat, focal_length = SLEIGH_CAMERA_EYE, SLEIGH_CAMERA_TARGET, SLEIGH_FOCAL_LENGTH
    if args.sequence == "parade" and args.camera in ("festival", "story", "showcase"):
        from _christmas_parade_camera import PARADE_CAMERA_EYE, PARADE_CAMERA_FOCAL_LENGTH, PARADE_CAMERA_TARGET

        eye, lookat, focal_length = PARADE_CAMERA_EYE, PARADE_CAMERA_TARGET, PARADE_CAMERA_FOCAL_LENGTH
    viewers = [
        VisualizerCfg(
            backend=backends[name],
            eye=eye,
            lookat=lookat,
            focal_length=focal_length,
            background_color=None,
            window=WindowCfg(size=(960, 600) if args.realtime and args.render_quality == "preview" else (1600, 1000)),
            headless=args.headless,
            enable_live_plots=False,
        )
        for name in selected
        if name != "none"
    ]
    physics = create_coupled_physics(
        args.voxel_size,
        args.disable_cuda_graph,
        grains_per_particle=args.grains_per_particle,
        grain_advection=args.grain_advection,
        snowfall=not args.no_snowfall,
        include_seed=args.snowball_model == "mpm",
        grid_cell_capacity=args.mpm_grid_cells,
        grid_leaf_capacity=args.mpm_grid_leaves,
        stress_solver=args.mpm_solver,
        max_iterations=args.mpm_iterations,
        south_edge=snow_south_edge,
        coupling_substeps=args.coupling_substeps,
        rigid_substeps=2 if args.realtime and snow_enabled and args.coupling_substeps == 1 else 1,
        snow_enabled=snow_enabled,
        local_snow=local_snow,
    )
    if args.sequence in ("sleigh", "parade"):
        from _christmas_sleigh import configure_sleigh_physics

        configure_sleigh_physics(physics)
    if args.continuous_story:
        from _christmas_toboggan_course import configure_toboggan_course_physics

        configure_toboggan_course_physics(physics)
    if not args.no_festival:
        from _christmas_festival import configure_festival_physics

        configure_festival_physics(physics)
    return ChristmasDemoCfg(
        scene=scene,
        sim=sim_utils.SimulationCfg(
            dt=0.005,
            device=args.device,
            render_interval=6 if args.realtime else 4,
            physics_material=ground_material,
            visualizer_cfgs=viewers,
            use_newton_actuators=True,
            physics=physics,
        ),
    )


def _view_state(scene, controller, choreography, *, read_policy: bool = True) -> dict:
    """Read the measured state used by both recorded and interactive camera views."""
    import torch

    actors = scene.articulations
    root_positions = torch.stack([robot.data.root_pos_w.torch for robot in actors.values()]).tolist()
    state = {
        "root_positions": dict(zip(actors, root_positions, strict=True)),
        "door_angle": scene["house_door"].data.joint_pos.torch.cpu().tolist(),
    }
    if read_policy and controller is not None:
        state["policy_state"] = controller.diagnostics()
    if choreography is not None:
        state["choreography"] = choreography.diagnostics()
    if "toboggan" in scene.rigid_objects:
        targets = {
            name: scene[name].data.root_link_pos_w.torch[0].tolist()
            for name in ("sleigh", "toboggan")
            if name in scene.rigid_objects
        }
        if "duck_3" in scene.articulations:
            duck = scene["duck_3"]
            feet, _ = duck.find_bodies(["ankle_left", "ankle_right"], preserve_order=True)
            targets["tow_feet"] = duck.data.body_link_pos_w.torch[0, feet].tolist()
        if "train" in scene.articulations:
            from _christmas_train import train_route_progress

            train = scene["train"]
            (engine,), _ = train.find_bodies("engine")
            targets["engine"] = train.data.body_com_pos_w.torch[0, engine].tolist()
            targets["train_azimuth"] = train_route_progress(train)[0]
            targets["station_passengers"] = [state["root_positions"][name][0] for name in ("duck_10", "duck_11")]
        state["parade_state"] = targets
    return state


def _update_camera(camera, state: dict, time: float) -> dict:
    """Move the view from existing measurements without changing the physical scene."""
    return camera.update(
        time,
        state["root_positions"],
        choreography=state.get("choreography"),
        policy_state=state.get("policy_state"),
        door_angle=state["door_angle"][0][0],
        **({"parade_state": state["parade_state"]} if "parade_state" in state else {}),
    )


def _capture_state(
    step, dt, scene, controller, choreography, launcher, snowfall, shrub_contacts, festival=None
) -> dict:
    """Collect measured robot, rolling-snow and plant response at capture cadence."""
    from _christmas_shrub import shrub_diagnostics

    state = _view_state(scene, controller, choreography)
    state.update(
        step=step,
        snowfall=snowfall.diagnostics(),
        rolling_ball=None if launcher is None else launcher.diagnostics(step * dt),
        shrub=shrub_diagnostics(scene),
        shrub_contacts=shrub_contacts.sample(),
        projected_gravity={
            name: robot.data.projected_gravity_b.torch.cpu().tolist() for name, robot in scene.articulations.items()
        },
    )
    if festival is not None:
        state["festival"] = festival.diagnostics()
    if step:
        coupled = scene.sim.backend_manager.backend.solver
        applied = coupled.entry_state("robots", phase="input").body_f.numpy()
        labels = coupled.view("robots").body_label
        prims = {
            name: robot.cfg.prim_path.rsplit("/", 1)[1]
            for name, robot in scene.articulations.items()
            if name.startswith("duck_") or name == "shrub"
        }
        if "snowball_core" in scene.rigid_objects:
            prims["snowball_core"] = scene["snowball_core"].cfg.prim_path.rsplit("/", 1)[1]
        key = "applied_rigid_input_force_norms" if "sleigh" in scene.rigid_objects else "applied_snow_force_norms"
        state[key] = {
            name: float(
                np.linalg.norm(
                    applied[[label.endswith(f"/{prim}") or f"/{prim}/" in label for label in labels], :3], axis=1
                ).sum()
            )
            for name, prim in prims.items()
        }
    return state


def _record_snow_materials(report: dict, sim, scene, time: float, *, record: bool = True) -> None:
    """Check particle state and collect material statistics when recording a rollout."""
    from _christmas_snow import snow_material_diagnostics, snow_state_is_finite

    if record:
        material_state = snow_material_diagnostics(sim, scene)
        report["snow_materials"].append({"time": time, **material_state})
        finite = material_state["all_finite"]
    else:
        finite = snow_state_is_finite(sim)
    if not finite:
        report["stop_reason"] = "nonfinite_snow_state"
        raise RuntimeError("Nonfinite snow state at the material check.")


def _write_live_state(capture_dir, sample: dict, dt: float) -> None:
    """Publish one complete diagnostic sample per simulated second during capture."""
    if capture_dir is None or sample["step"] % 200:
        return
    live_path = capture_dir / "live_state.json"
    temporary_path = live_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps({"time": sample["step"] * dt, "sample": sample}) + "\n")
    temporary_path.replace(live_path)


def _require_mpm_runtime(mode: str, stress_solver: str) -> None:
    """Fail before loading assets if the requested native activity API is absent."""
    if mode != "full" or stress_solver == "gauss-seidel-soa":
        from newton.solvers import SolverImplicitMPM

        if not hasattr(SolverImplicitMPM, "set_particle_sleeping") or (
            mode == "patches" and not hasattr(SolverImplicitMPM, "set_particle_working_set")
        ):
            raise RuntimeError(
                "These MPM settings require the experimental Newton/Warp runtime documented in christmas_scene.md. "
                "Use --mpm_mode full --mpm_solver gauss-seidel --mpm_iterations 150 for the stock-runtime reference."
            )


def _final_mpm_diagnostics(snow_patches) -> dict:
    """Preserve a partial rollout report when a native capacity check has failed."""
    if snow_patches is None:
        return {"mode": "rigid"}
    try:
        return snow_patches.diagnostics()
    except RuntimeError as error:
        # The step/capture check still propagates its original failure. Do not
        # lose all recorded samples by repeating it during report cleanup.
        logger.exception("Final MPM activity check failed.")
        return {"mode": snow_patches.mode, "status_checked": False, "error": str(error)}


def _save_rollout(capture_dir: Path | None, report: dict) -> None:
    """Save available evidence before propagating a final native activity fault."""
    if capture_dir:
        (capture_dir / "rollout.json").write_text(json.dumps(report, indent=2) + "\n")
    activity_error = report["mpm_activity"].get("error")
    if activity_error is not None:
        raise RuntimeError(f"Final MPM activity check failed: {activity_error}")


def _create_snowball_launcher(model: str, sim, scene, *, core_adhesion_pa: float):
    """Create the selected release mechanism after the physical assets exist."""
    if model == "none":
        return None
    if model == "mpm":
        from _christmas_snow import SnowballLauncher

        return SnowballLauncher(sim, scene)
    if model == "adhesive_core":
        from _christmas_snowball import NativeSnowballLauncher

        return NativeSnowballLauncher(sim, scene, adhesion_pa=core_adhesion_pa)
    raise ValueError(f"Unknown snowball model: {model!r}.")


def _prepare_snow(args, sim, scene):
    """Initialize history, finite emitters and rendering for the selected snow mode."""
    from _christmas_snow import SnowfallEmitter

    settings = dict.fromkeys(("hill_substrate", "walking_compaction", "fixed_proxy_mobility"))
    if args.snow_mode == "rigid":
        sim.backend_manager.backend._notify_model_changes()
        return None, SnowfallEmitter(sim, scene, enabled=False), None, None, settings

    from _christmas_mpm_patches import configure_fixed_scenery_proxies
    from _christmas_snow import (
        configure_hill_adhesion,
        configure_snow_patches,
        configure_walking_snow_compaction,
        initialize_snow_history,
    )

    settings["fixed_proxy_mobility"] = configure_fixed_scenery_proxies(sim)
    local_snow = args.realtime and args.continuous_story
    if not local_snow:
        settings["hill_substrate"] = configure_hill_adhesion(sim.backend_manager.backend.solver.solver("snow"))
    initialize_snow_history(sim, local_snow=local_snow)
    settings["walking_compaction"] = configure_walking_snow_compaction(
        sim,
        include_runout=args.snowball_model == "none",
        surface_hardening=args.surface_hardening,
        surface_dilatancy=args.surface_dilatancy,
    )
    launcher = _create_snowball_launcher(args.snowball_model, sim, scene, core_adhesion_pa=args.core_adhesion)
    snowfall = SnowfallEmitter(sim, scene, enabled=not args.no_snowfall)
    patches = configure_snow_patches(sim, launcher, snowfall, mode=args.mpm_mode, particle_capacity=args.mpm_capacity)
    grain_rendering = None
    if args.grains_per_particle and sim.visualizers:
        from _christmas_grains import SnowGrainRendering

        grain_rendering = SnowGrainRendering(
            sim,
            # Preview uses a smaller population of larger passive grains.
            grain_radius_scale=2.0 if args.render_quality == "preview" else 1.0,
            max_grains=16_777_216 if args.render_quality == "preview" else 134_217_728,
            clump_style=args.snow_clump_style,
            reconstruct_ground=args.snow_surface,
        )
    return launcher, snowfall, patches, grain_rendering, settings


def _create_camera(args, sim):
    """Create the selected measured-progress director, leaving fixed views alone."""
    if not sim.visualizers or args.sequence == "sleigh":
        return None
    if args.sequence == "parade" and args.camera in ("festival", "story", "showcase"):
        from _christmas_parade_camera import ParadeCamera

        return ParadeCamera(sim)
    if args.camera == "story":
        from _christmas_camera import WoodlandCameraDirector

        return WoodlandCameraDirector(sim, snowball_enabled=args.snowball_model != "none")
    if args.camera == "showcase":
        from _christmas_camera import ChristmasShowcaseCameraDirector

        return ChristmasShowcaseCameraDirector(sim)
    return None


def _write_robot_controls(scene, controller) -> None:
    """Apply robot policies or held poses while leaving the train and door motors independent."""
    if controller is not None:
        controller.step()
        controller.apply_actions()
        return
    for name, robot in scene.articulations.items():
        if name not in ("house_door", "train"):
            robot.set_joint_position_target(robot.data.default_joint_pos)


def _apply_scene_controls(scene, controller, festival, sleigh, hill_dispatch, step, dt) -> None:
    """Publish actuator targets and world wrenches for one physics tick."""
    if sleigh is not None:
        sleigh.update_commands(step * dt, step)
    if festival is not None:
        festival.before_step(step * dt, step)
    _write_robot_controls(scene, controller)
    if sleigh is not None:
        sleigh.apply_tethers()
    if hill_dispatch is not None:
        hill_dispatch.before_step(step * dt)
    scene.write_data_to_sim()


def _render_interactive_scene(step, headless, sim, scene, controller, choreography, festival, camera) -> None:
    """Publish festival visuals and measured camera state on interactive render ticks."""
    if headless or step % sim.cfg.render_interval or not sim.is_rendering:
        return
    if camera is not None:
        state = _view_state(scene, controller, choreography, read_policy="toboggan" not in scene.rigid_objects)
        _update_camera(camera, state, (step + 1) * sim.cfg.dt)
    if festival is not None:
        festival.update_visuals()
    sim.render()


def _initialize_actors(scene, sim) -> None:
    """Restore the authored joint and floating-base state before configuring controls."""
    for robot in scene.articulations.values():
        if not robot.is_fixed_base:
            robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
            robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
    for name in ("snowball_core", "sleigh", "toboggan"):
        if name in scene.rigid_objects:
            body = scene[name]
            body.write_root_pose_to_sim_index(root_pose=body.data.default_root_pose.torch.clone())
            body.write_root_velocity_to_sim_index(root_velocity=body.data.default_root_vel.torch.clone())
    scene.reset()
    sim.forward()
    scene.update(0.0)


def _author_village(args, stage):
    """Choose the course boundary and add the selected village scenery."""
    from _christmas_decor import add_christmas_decorations, set_house_roof_visible

    snow_south_edge = None
    if args.sequence in ("sleigh", "parade"):
        from _christmas_sleigh import SLEIGH_SNOW_SOUTH_EDGE

        snow_south_edge = SLEIGH_SNOW_SOUTH_EDGE
    add_christmas_decorations(
        stage,
        gift_row_offset_y=0.0 if args.no_festival else 0.47,
        decorated_tree_offset_y=0.0 if args.no_festival else 0.34,
        snow_south_edge=snow_south_edge,
        mountain_railway=args.sequence == "parade" and not args.no_festival,
        rigid_snow=args.snow_mode == "rigid",
    )
    set_house_roof_visible(stage, not args.cutaway)
    if args.no_festival:
        return None

    from _christmas_festival import add_festival_scenery

    branding = add_festival_scenery(
        stage,
        passenger_service=args.sequence == "parade",
        continuous_story=args.continuous_story,
        simplify_colliders=args.simplified_colliders,
    )
    if args.continuous_story:
        from _christmas_robot_decorators import author_village_light_show

        branding["village_lights"] = author_village_light_show(stage)
        if "newton_rtx" in args.visualizer:
            from _christmas_one_take import author_wheel_contact_markers
            from _christmas_wheel_section import author_wheel_section

            author_wheel_contact_markers(stage)
            author_wheel_section(stage)
    return branding


def _create_choreography(controller, sequence):
    """Route only the cabin walkers when the sled team shares their world."""
    if controller is None or sequence not in ("full", "house", "parade"):
        return None
    from _christmas_choreography import ChristmasChoreography
    from _christmas_decor import (
        FIREPLACE_SEATS,
        HOUSE_CENTER,
        HOUSE_ENTRY,
        PARADE_FIREPLACE_SEATS,
        WORLD_HOUSE_INNER_ENTRY,
        scenery_point,
    )

    names = None
    start_time = 0.0
    seats = FIREPLACE_SEATS
    seat_tolerance = 0.18
    if sequence == "parade":
        from _christmas_parade import CABIN_DUCKS, CABIN_START_SECONDS

        names = CABIN_DUCKS
        start_time = CABIN_START_SECONDS
        # The lead duck peels right as the follower continues into the rug.
        seats = PARADE_FIREPLACE_SEATS
        seat_tolerance = 0.11
        for name in names:
            controller.set_command(name, (0.0, 0.0, 0.0))
    return ChristmasChoreography(
        controller,
        scenery_point(HOUSE_ENTRY),
        tuple(scenery_point(seat) for seat in seats),
        WORLD_HOUSE_INNER_ENTRY,
        fireplace=scenery_point((HOUSE_CENTER[0], 5.75)),
        start_time=start_time,
        names=names,
        seat_tolerance=seat_tolerance,
    )


def _create_rides(args, sim, scene, controller, branding):
    """Prepare the train, towing team, and downhill release before the first tick."""
    festival = sleigh = hill_dispatch = None
    if branding is not None:
        from _christmas_festival import ChristmasFestival

        festival = ChristmasFestival(
            sim,
            scene,
            branding,
            station_stop=args.sequence == "parade",
            controller=controller,
            continuous_story=args.continuous_story,
        )
    if "sleigh" in scene.rigid_objects:
        from _christmas_sleigh import SleighTeam

        sleigh = SleighTeam(
            sim,
            scene,
            controller,
            speed=args.duck_speed,
            passenger_load=args.sequence == "parade",
            snow_enabled=args.snow_mode == "mpm",
        )
    if "toboggan" in scene.rigid_objects:
        from _christmas_parade import HillDispatch

        rigid_solver = sim.backend_manager.backend.solver.solver("robots") if args.continuous_story else None
        hill_dispatch = HillDispatch(scene, course=args.continuous_story, rigid_solver=rigid_solver)
    return festival, sleigh, hill_dispatch


def _create_visual_animations(sim, environment, light_decorator_asset):
    """Create the render callbacks that share the scene clock."""
    from _christmas_environment import ChristmasEnvironmentAnimation

    animations = [ChristmasEnvironmentAnimation(sim, environment)]
    if light_decorator_asset is not None:
        from _christmas_robot_decorators import RobotLightDecorator

        animations.append(RobotLightDecorator(sim, baked_path=light_decorator_asset))
    return animations


def _prepare_actor_costumes(args, cfg, scene, stage) -> None:
    """Dress each parade role and author towing lines before renderer import."""
    if args.sequence == "parade" and cfg.sim.visualizer_cfgs:
        from _christmas_riders import dress_story_ducks, dress_walking_ducks

        if args.continuous_story:
            dress_walking_ducks(stage, 8)
            dress_story_ducks(stage, (10, 11))
        else:
            dress_walking_ducks(stage, sum(name.startswith("duck_") for name in scene.articulations))
    if "sleigh" in scene.rigid_objects:
        from _christmas_sleigh import add_sleigh_team_visuals

        add_sleigh_team_visuals(
            stage, render_tethers="newton_rtx" in args.visualizer, sled_position=cfg.scene.sleigh.init_state.pos
        )


def _create_story_camera(args, sim, scene, festival, branding):
    """Attach the live porch and railway exhibit to the continuous story clock."""
    if not args.continuous_story:
        return _create_camera(args, sim)
    from _christmas_robot_decorators import RobotLightDecorator

    festival.light_show = RobotLightDecorator(
        sim,
        baked_path=args.light_decorator_asset,
        press_duck=scene["duck_11"],
        village_lights=branding["village_lights"],
    )
    if not sim.visualizers:
        return None
    from _christmas_one_take import ContinuousStoryCamera

    return ContinuousStoryCamera(sim, scene, festival)


def _is_final_seat_sample(camera, sample, *, continuous_story: bool) -> bool:
    """Keep playing until the cabin choreography and live policies finish."""
    cabin = sample["festival"]["passengers"]["cabin_choreography"] if continuous_story else sample.get("choreography")
    seat_names = {} if cabin is None else cabin["ducks"]
    if not seat_names:
        return False
    states = sample["policy_state"]["microduck_recovery"]
    dwell = camera is None or sample["camera"]["hearth_dwell_seconds"] >= 2.0
    return dwell and all(states[name]["seated_dwell_seconds"] >= 3.0 for name in seat_names)


def _close_story_camera(args, camera, festival):
    """Release the continuous story's visual callbacks."""
    if args.continuous_story:
        if camera is not None:
            camera.close()
        festival.light_show.close()


def main() -> None:
    """Run a single heterogeneous scene and record measurable rollout results."""
    args = parse_args()
    snow_enabled = args.snow_mode == "mpm"
    from _christmas_environment import set_christmas_lighting_profile
    from _christmas_snow_visuals import set_snow_material_profile

    set_christmas_lighting_profile(args.lighting)
    material = "transport" if args.render_quality == "promo" else "baseline"
    powder = args.snow_look == "powder" or (args.snow_look is None and args.sequence == "parade" and args.snow_surface)
    set_snow_material_profile("powder" if powder else material)
    configure_console_logging(vars(args))
    if snow_enabled:
        _require_mpm_runtime(args.mpm_mode, args.mpm_solver)
    from _christmas_policies import (
        ChristmasPolicyController,
        configure_microduck_actuators,
        configure_microduck_mass,
        load_policy_configs,
    )

    from isaaclab.utils.seed import configure_seed

    configure_seed(args.seed)
    policies = load_policy_configs()
    cfg = create_config(args, policies)
    with launch_simulation(cfg, args):
        import torch
        from _christmas_environment import configure_christmas_environment
        from _christmas_house import DOOR_OPEN_START, HouseAnimation, configure_house_contacts
        from _christmas_shrub import ShrubContactDiagnostics
        from PIL import Image

        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(cfg.sim)
        configure_house_contacts(sim, rigid_snow=not snow_enabled)
        microduck_mass = configure_microduck_mass(sim, args.duck_mass_scale)
        stage = sim_utils.get_current_stage()
        festival_branding = _author_village(args, stage)
        scene = InteractiveScene(cfg.scene)
        _prepare_actor_costumes(args, cfg, scene, stage)
        environment = configure_christmas_environment(stage, enabled="newton_rtx" in args.visualizer)
        sim.register_interactive_scene(scene)
        sim.reset()
        microduck_supplies = configure_microduck_actuators(scene, sim)
        _initialize_actors(scene, sim)
        if args.continuous_story:
            from _christmas_train_passengers import initialize_station_departure

            initialize_station_departure(scene, sim)
        controller = (
            None
            if args.pose_only
            else ChristmasPolicyController(
                scene, sim, policies, duck_speed=args.duck_speed, hold_joint_targets=args.realtime
            )
        )
        from _christmas_parade import PARADE_DOOR_START

        door_start = PARADE_DOOR_START if args.sequence == "parade" else DOOR_OPEN_START
        house = HouseAnimation(scene, sim, door_start=door_start)
        visual_animations = _create_visual_animations(
            sim, environment, None if args.continuous_story else args.light_decorator_asset
        )
        scene["shrub"].set_joint_position_target(scene["shrub"].data.default_joint_pos)
        shrub_contacts = ShrubContactDiagnostics(sim)
        choreography = None if args.continuous_story else _create_choreography(controller, args.sequence)
        from isaaclab_newton.assets import MPMObject

        launcher, snowfall, snow_patches, grain_rendering, snow_setup = _prepare_snow(args, sim, scene)
        festival, sleigh, hill_dispatch = _create_rides(args, sim, scene, controller, festival_branding)
        camera = _create_story_camera(args, sim, scene, festival, festival_branding)
        if args.capture_dir:
            args.capture_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "mode": "pose_only" if args.pose_only else "policies",
            "sequence": args.sequence,
            "continuous_story": args.continuous_story,
            "realtime": args.realtime,
            "simplified_colliders": args.simplified_colliders,
            "festival_enabled": festival is not None,
            "snow_mode": args.snow_mode,
            "snowball_model": args.snowball_model,
            "core_adhesion_pa": args.core_adhesion if args.snowball_model == "adhesive_core" else None,
            **snow_setup,
            "voxel_size": args.voxel_size,
            "railway_snow_ppc_nominal": args.snow_ppc if festival is not None and snow_enabled else None,
            "railway_snow_dilatancy": args.train_snow_dilatancy if festival is not None and snow_enabled else None,
            "grains_per_particle": args.grains_per_particle if snow_enabled else 0,
            "grain_advection": args.grain_advection if snow_enabled else None,
            "render_quality": args.render_quality,
            "lighting": args.lighting,
            "snow_rendering": None if grain_rendering is None else grain_rendering.diagnostics(),
            "environment": environment,
            "mpm_solver": ["conjugate-gradient", args.mpm_solver] if snow_enabled else None,
            "mpm_iterations": args.mpm_iterations if snow_enabled else None,
            "coupling_substeps": cfg.sim.physics.num_substeps,
            "robot_contact_skin_m": args.voxel_size / 2.0 if args.contact_margin is None else args.contact_margin,
            "microduck_supplies": microduck_supplies,
            "microduck_mass": microduck_mass,
            "initial_duck_speed": args.duck_speed,
            "physical_particles": sum(
                asset.particles_per_object
                for asset in scene.deformable_objects.values()
                if isinstance(asset, MPMObject)
            ),
            "ground_friction": cfg.sim.physics_material.dynamic_friction,
            "dt": cfg.sim.dt,
            "samples": [],
            "throws": [],
            "snow_materials": [],
        }
        if controller is not None:
            report["policy_contracts"] = controller.diagnostics()
        if sim.backend_manager.backend.model_changes:
            raise RuntimeError("Model properties changed after scene preparation.")
        sample_rollout = args.capture_dir is not None or args.stop_when_seated
        if camera is not None and not sample_rollout:
            _update_camera(camera, _view_state(scene, controller, choreography), 0.0)
        start = time.perf_counter()
        step = 0
        try:
            while sim.is_running() and (args.max_steps < 0 or step <= args.max_steps):
                if snow_enabled and step % 200 == 0:
                    _record_snow_materials(report, sim, scene, step * cfg.sim.dt, record=sample_rollout)
                if step % args.capture_interval == 0:
                    if sample_rollout:
                        sample = _capture_state(
                            step,
                            cfg.sim.dt,
                            scene,
                            controller,
                            choreography,
                            launcher,
                            snowfall,
                            shrub_contacts,
                            festival,
                        )
                        if sleigh is not None:
                            sample["sleigh"] = sleigh.diagnostics(step)
                        if hill_dispatch is not None:
                            sample["toboggan"] = hill_dispatch.diagnostics()
                        sample["mpm_activity"] = None if snow_patches is None else snow_patches.diagnostics()
                        if camera is not None:
                            sample["camera"] = _update_camera(camera, sample, step * cfg.sim.dt)
                        sample["camera_view"] = args.camera
                        if choreography is not None:
                            logger.info(
                                "Cabin progress: %s",
                                {name: state["phase"] for name, state in sample["choreography"]["ducks"].items()},
                            )
                        report["samples"].append(sample)
                        _write_live_state(args.capture_dir, sample, cfg.sim.dt)
                        if args.capture_dir and sim.visualizers:
                            if festival is not None:
                                festival.update_visuals()
                            pixels = sim.visualizers[0].render_rgb_array()
                            filename = args.capture_dir / f"christmas_{step:06d}.png"
                            # Favor capture throughput; PNG pixels remain lossless.
                            Image.fromarray(pixels).save(filename, compress_level=1)
                            logger.info("Saved scene capture: %s", filename)
                        logger.info("Simulation t=%.2f s, roots=%s", step * cfg.sim.dt, sample["root_positions"])
                        if args.stop_when_seated and _is_final_seat_sample(
                            camera, sample, continuous_story=args.continuous_story
                        ):
                            report["stop_reason"] = "all_ducks_seated"
                            break
                    else:
                        logger.info("Simulation t=%.2f s", step * cfg.sim.dt)
                if step == args.max_steps:
                    break
                with torch.inference_mode():
                    if snow_patches is not None:
                        snow_patches.update(step * cfg.sim.dt)
                    scene_time = step * cfg.sim.dt + (DOOR_OPEN_START if args.sequence == "house" else 0.0)
                    snowfall.update(step * cfg.sim.dt)
                    house.update(scene_time)
                    for animation in visual_animations:
                        animation.update(step * cfg.sim.dt)
                    if choreography is not None:
                        choreography.update(scene_time)
                    if launcher is not None and not args.pose_only and args.sequence != "house":
                        throw = launcher.update(step, cfg.sim.dt, cfg.decimation)
                        if throw is not None:
                            report["throws"].append(throw)
                            logger.info("Released snowball %d to roll toward %s", throw["index"], throw["target"])
                    _apply_scene_controls(scene, controller, festival, sleigh, hill_dispatch, step, cfg.sim.dt)
                    sim.step(render=False)
                    scene.update(cfg.sim.dt)
                _render_interactive_scene(step, args.headless, sim, scene, controller, choreography, festival, camera)
                step += 1
        finally:
            report["snowfall"] = snowfall.diagnostics()
            report["mpm_activity"] = _final_mpm_diagnostics(snow_patches)
            report["rolling_ball"] = None if launcher is None else launcher.diagnostics(step * cfg.sim.dt)
            report["snow_rendering"] = None if grain_rendering is None else grain_rendering.diagnostics()
            report["festival"] = None if festival is None else festival.diagnostics()
            report["physics_steps"] = step
            report["wall_seconds"] = time.perf_counter() - start
            report["simulated_seconds"] = step * cfg.sim.dt
            report["real_time_factor"] = report["simulated_seconds"] / report["wall_seconds"]
            backend = sim.backend_manager.backend
            report["physics_graph_captured"] = backend.graph is not None
            report["actuators_in_graph"] = backend.handles_decimation()
            if controller is not None:
                report["final_policy_state"] = controller.diagnostics()
            if choreography is not None:
                report["final_choreography"] = choreography.diagnostics()
            house.close()
            _close_story_camera(args, camera, festival)
            for animation in reversed(visual_animations):
                animation.close()
            if grain_rendering is not None:
                grain_rendering.close()
            if festival is not None:
                festival.close()
            if sleigh is not None:
                sleigh.close()
            _save_rollout(args.capture_dir, report)
            logger.info("Completed %d physics ticks in %.2f seconds.", step, report["wall_seconds"])


if __name__ == "__main__":
    main()
