# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compose the Christmas snow scene around an unscaled G1 walking robot."""

from __future__ import annotations

import argparse
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnvCfg, ManagerBasedRLEnvCfg


def create_config(args: argparse.Namespace, env_cfg: ManagerBasedRLEnvCfg) -> ManagerBasedEnvCfg:
    """Reuse the walking policy's mechanical model and the village's physical snow."""
    from _christmas_decor import SNOW_SURFACE_Z
    from _christmas_house import house_door_cfg
    from _christmas_shrub import create_shrub_cfg
    from _christmas_snow import create_coupled_physics, create_snow_assets, create_snow_ground_cfg
    from _christmas_snow_visuals import SNOW_COLOR, snow_render_settings
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonRTXBackendCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.envs import ManagerBasedEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.visualizers import VisualizerCfg, WindowCfg

    from isaaclab_assets import G1_CFG

    ground_material = env_cfg.scene.terrain.physics_material.copy()
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene.decorations = AssetBaseCfg(prim_path="/World/Christmas", spawn=None)
    scene.house_door = house_door_cfg()
    scene.shrub = create_shrub_cfg()
    scene.ground = create_snow_ground_cfg(ground_material.copy())

    robot = env_cfg.scene.robot.copy()
    robot.prim_path = "{ENV_REGEX_NS}/G1"
    margin = args.voxel_size / 2.0
    robot.init_state.pos = (-1.47, -0.05, robot.init_state.pos[2] + SNOW_SURFACE_Z + margin)
    robot.init_state.rot = (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))
    # The full asset retains the policy's joints and authored inertias while
    # allowing every limb to contact snow. Uninstance its collision meshes so
    # the same margin reaches the hands, arms, shins and feet.
    robot.spawn.usd_path = G1_CFG.spawn.usd_path
    robot.spawn.make_uninstanceable = True
    robot.spawn.collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=margin, contact_gap=0.0),
    ]
    scene.g1 = robot

    for name, asset in create_snow_assets(
        args.voxel_size,
        args.seed,
        grains_per_particle=args.grains_per_particle,
        snowfall=not args.no_snowfall,
        include_seed=False,
    ).items():
        setattr(scene, name, asset)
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
        raise ValueError("The G1 snow demo supports newton_gl, newton_rtx, or none.")
    viewers = [
        VisualizerCfg(
            backend=backends[name],
            eye=(-0.1, -2.15, 1.25),
            lookat=(-1.47, 0.3, 0.65),
            focal_length=22.0,
            background_color=None,
            window=WindowCfg(size=(1280, 900)),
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
        include_seed=False,
        grid_cell_capacity=args.mpm_grid_cells,
        grid_leaf_capacity=args.mpm_grid_leaves,
        stress_solver=args.mpm_solver,
        max_iterations=args.mpm_iterations,
    )
    # Extend this scene's ownership and feedback together. The shared village
    # configuration keeps its existing actors and force-feedback parameters.
    g1_pattern = r"/World/envs/env_.*/G1"
    rigid_entry = next(entry for entry in physics.solver_cfg.entries if entry.name == "robots")
    rigid_entry.bodies.append(g1_pattern)
    for mapping in physics.solver_cfg.proxies:
        if mapping.source == "robots" and mapping.destination == "snow":
            mapping.bodies.append(g1_pattern)

    return ManagerBasedEnvCfg(
        scene=scene,
        decimation=4,
        actions={},
        observations={},
        events=None,
        ui_window_class_type=None,
        sim=sim_utils.SimulationCfg(
            dt=0.005,
            device=args.device,
            render_interval=4,
            physics_material=ground_material,
            visualizer_cfgs=viewers,
            use_newton_actuators=True,
            physics=physics,
        ),
    )
