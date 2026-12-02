# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A bounded snow coupon for controlled Microduck footprint comparisons."""

from __future__ import annotations

import argparse
import math
from functools import partial

import numpy as np

COUPON_BOUNDS = ((-1.70, -0.25), (-1.25, 0.55))
COUPON_CLUMP_BOUNDS = ((-1.67, -0.22, 0.005), (-1.28, 0.46, 0.04))


def coupon_samples(
    voxel_size: float, seed: int, *, horizontal_spacing_scale: float = 1.0, vertical_spacing_scale: float = 1.0
) -> tuple[dict, float]:
    """Crop the village lattice, with optional refinement in each direction."""
    from _christmas_decor import (
        SNOW_BACKING_Z,
        SNOW_BED_BOUNDS,
        SNOW_SURFACE_Z,
        SNOW_TRANSITION_START,
        hill_support_heights,
        snow_bed_heights,
    )
    from _christmas_snow import SNOW_LAYER_INTERFACE_Z

    if any(not math.isfinite(scale) or scale <= 0.0 for scale in (horizontal_spacing_scale, vertical_spacing_scale)):
        raise ValueError("Snow spacing scales must be positive and finite.")
    spacing = voxel_size / 2.0
    sampling_spacing = spacing * np.array((horizontal_spacing_scale, horizontal_spacing_scale, vertical_spacing_scale))
    lower = np.array((*(value + 0.002 for value in SNOW_BED_BOUNDS[0]), SNOW_BACKING_Z + 0.004))
    upper = np.array((*(value - 0.002 for value in SNOW_BED_BOUNDS[1]), SNOW_SURFACE_Z))
    count = np.ceil((upper - lower) / sampling_spacing).astype(int)
    cell = (upper - lower) / count
    axes = [lower[i] + (np.arange(count[i]) + 0.5) * cell[i] for i in range(3)]
    xy = np.stack(np.meshgrid(*axes[:2], indexing="ij"), axis=-1).reshape(-1, 2)
    z = axes[2]
    volume = float(np.prod(cell))
    jitter_bounds = 0.15 * sampling_spacing
    margin = 0.5 * np.cbrt(volume) + jitter_bounds.max()
    backing, surface = np.asarray([snow_bed_heights(y) for y in xy[:, 1]]).T
    slope = (snow_bed_heights(SNOW_BED_BOUNDS[1][1])[0] - SNOW_BACKING_Z) / (
        SNOW_BED_BOUNDS[1][1] - SNOW_TRANSITION_START
    )
    backing_margin = margin * np.where(xy[:, 1] > SNOW_TRANSITION_START, math.sqrt(1.0 + slope**2), 1.0)
    # Use the fitted cell height so rounding the row count keeps the top row.
    valid = (z[None, :] - backing_margin[:, None] >= backing[:, None] + 0.001) & (
        z[None, :] <= surface[:, None] - 0.5 * cell[2] + 1.0e-8
    )
    inside_hill = np.zeros(len(xy), dtype=bool)
    for offset in ((0.0, 0.0), (-margin, -margin), (-margin, margin), (margin, -margin), (margin, margin)):
        inside_hill |= hill_support_heights(xy + offset) > 0.0
    original_inside = (
        (xy[:, 0] >= SNOW_BED_BOUNDS[0][0] + margin)
        & (xy[:, 0] <= SNOW_BED_BOUNDS[1][0] - margin)
        & (xy[:, 1] >= SNOW_BED_BOUNDS[0][1] + margin)
        & (xy[:, 1] <= SNOW_BED_BOUNDS[1][1] - margin)
        & ~inside_hill
    )
    valid &= original_inside[:, None]
    (x0, y0), (x1, y1) = COUPON_BOUNDS
    cropped = (
        (xy[:, 0] >= x0 + margin) & (xy[:, 0] <= x1 - margin) & (xy[:, 1] >= y0 + margin) & (xy[:, 1] <= y1 - margin)
    )
    result = {}
    previous_draws = 0
    for name, layer in (("snow_base", z < SNOW_LAYER_INTERFACE_Z), ("snow_carpet", z >= SNOW_LAYER_INTERFACE_Z)):
        mask = valid & layer[None, :]
        original_indices = np.flatnonzero(mask.ravel())
        selected = np.flatnonzero((mask & cropped[:, None]).ravel())
        ranks = np.searchsorted(original_indices, selected)
        column, height = np.divmod(selected, len(z))
        points = np.column_stack((xy[column], z[height])).astype(np.float32)
        rng = np.random.default_rng(seed)
        rng.bit_generator.advance(previous_draws)
        # PCG64 uniform draws each consume one word. Skip omitted parcels while
        # preserving the village's exact jitter for every retained identity.
        boundaries = np.r_[0, np.flatnonzero(np.diff(ranks) != 1) + 1, len(ranks)]
        cursor = 0
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            rng.bit_generator.advance(3 * (int(ranks[start]) - cursor))
            points[start:end] += rng.uniform(-jitter_bounds, jitter_bounds, (end - start, 3)).astype(np.float32)
            cursor = int(ranks[end - 1]) + 1
        previous_draws += 3 * len(original_indices)
        result[name] = points
    return result, volume


def _spawn_coupon_ground(prim_path, cfg, translation=None, orientation=None, *, physics_material, **kwargs):
    """Retain the finite snow pack above the same recessed backing height."""
    from _christmas_decor import SNOW_BACKING_Z, SNOW_SURFACE_Z
    from _christmas_snow_visuals import create_snow_material

    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim_utils

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(False)
    # Each scene asset is imported from its own USD subtree. Keep its world
    # joint inside that subtree so the importer sees the anchor, not a free body.
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/WorldFixed")
    anchor.CreateBody1Rel().SetTargets([root.GetPath()])
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(1.0)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
    material = UsdShade.Material.Define(stage, f"{prim_path}/PhysicsMaterial")
    properties = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    properties.CreateStaticFrictionAttr(physics_material.static_friction)
    properties.CreateDynamicFrictionAttr(physics_material.dynamic_friction)
    properties.CreateRestitutionAttr(physics_material.restitution)
    visual = create_snow_material(stage, f"{prim_path}/SnowVisualMaterial")
    (x0, y0), (x1, y1) = COUPON_BOUNDS
    wall = 0.04
    bottom = SNOW_BACKING_Z - 0.10
    height = SNOW_SURFACE_Z - bottom
    boxes = (
        ("Backing", ((x0 + x1) / 2, (y0 + y1) / 2, SNOW_BACKING_Z - 0.05), (x1 - x0, y1 - y0, 0.10)),
        ("West", (x0 - wall / 2, (y0 + y1) / 2, bottom + height / 2), (wall, y1 - y0, height)),
        ("East", (x1 + wall / 2, (y0 + y1) / 2, bottom + height / 2), (wall, y1 - y0, height)),
        ("South", ((x0 + x1) / 2, y0 - wall / 2, bottom + height / 2), (x1 - x0, wall, height)),
        ("North", ((x0 + x1) / 2, y1 + wall / 2, bottom + height / 2), (x1 - x0, wall, height)),
    )
    for name, center, size in boxes:
        box = UsdGeom.Cube.Define(stage, f"{prim_path}/{name}")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*center))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        binding = UsdShade.MaterialBindingAPI.Apply(box.GetPrim())
        binding.Bind(material, materialPurpose="physics")
        binding.Bind(visual)
        if name != "Backing":
            UsdGeom.Imageable(box).CreateVisibilityAttr("invisible")
    return root.GetPrim()


def create_config(args: argparse.Namespace, policies: dict, *, sampling_scale: float = 1.0):
    """Build one nominal duck and matching snow materials with bounded particle cost."""
    from _christmas_environment import christmas_lighting_settings
    from _christmas_snow_visuals import SNOW_COLOR, snow_render_settings, snow_visual_material_cfg
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg, MPMPointsCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonRTXBackendCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.envs import ManagerBasedEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
    from isaaclab.visualizers import VisualizerCfg, WindowCfg

    from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

    from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_BACKLASH_CFG

    samples, volume = coupon_samples(
        args.voxel_size, args.seed, horizontal_spacing_scale=sampling_scale, vertical_spacing_scale=sampling_scale
    )
    material = MPMParticleMaterialCfg(
        density=300.0,
        young_modulus=1.4e5,
        poisson_ratio=0.3,
        friction=0.5,
        damping=0.01,
        yield_pressure=1.0e4,
        tensile_yield_ratio=0.1,
        yield_stress=0.0,
        viscosity=0.0,
        hardening=1.0,
        dilatancy=1.0,
        hardening_rate=1.0,
        softening_rate=0.0,
    )
    packed = material.replace(
        density=400.0, young_modulus=1.4e6, yield_pressure=1.4e6, tensile_yield_ratio=0.2, hardening=5.0
    )
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    ground_material = policies["microduck"][0].scene.terrain.physics_material.copy()
    scene.ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/SnowGround",
        spawn=SpawnerCfg(func=partial(_spawn_coupon_ground, physics_material=ground_material.copy())),
    )
    robot = policies["microduck"][0].scene.robot.copy()
    robot.prim_path = "{ENV_REGEX_NS}/Microduck_0"
    robot.init_state.pos = (-1.47, -0.08, robot.init_state.pos[2] + 0.03)
    robot.init_state.rot = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    robot.spawn.usd_path = MICRODUCK_ALLCOLLISIONS_BACKLASH_CFG.spawn.usd_path
    robot.spawn.articulation_props.self_collision_enabled = False
    robot.spawn.make_uninstanceable = True
    robot.spawn.collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=args.contact_margin, contact_gap=0.0),
    ]
    scene.duck_0 = robot
    for name, prim_name, properties in (
        ("snow_base", "SnowBase", packed),
        ("snow_carpet", "SnowCarpet", material),
    ):
        setattr(
            scene,
            name,
            MPMObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
                spawn=MPMPointsCfg(
                    positions=samples[name].tolist(),
                    mass=volume * properties.density,
                    radius=0.5 * float(np.cbrt(volume)),
                    material=properties,
                    visual_color=SNOW_COLOR,
                    visual_material=snow_visual_material_cfg(),
                    visible=args.grains_per_particle == 0,
                ),
            ),
        )
    lighting = christmas_lighting_settings(args.lighting)
    scene.light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=lighting["fill_intensity"], color=lighting["fill_color"]),
    )
    scene.sky = AssetBaseCfg(
        prim_path="/World/Christmas/Lighting/Sky",
        spawn=sim_utils.DomeLightCfg(intensity=lighting["flat_sky_intensity"], color=lighting["flat_sky_color"]),
    )
    scene.key = AssetBaseCfg(
        prim_path="/World/Christmas/Lighting/Moon",
        spawn=sim_utils.DistantLightCfg(
            intensity=lighting["key_intensity"], color=lighting["key_color"], angle=lighting["key_angle_degrees"]
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            rot=(0.0, math.sin(math.radians(65.0) / 2), 0.0, math.cos(math.radians(65.0) / 2))
        ),
    )
    mpm_type = MPMSolverCfg
    if args.grains_per_particle:
        from _christmas_grains import SnowMPMSolverCfg

        mpm_type = SnowMPMSolverCfg
    particle_count = sum(len(points) for points in samples.values())
    capacity = max(8192, math.ceil(1.25 * particle_count / 1024) * 1024)
    leaves, lower_nodes, upper_nodes = max(1024, math.ceil(capacity / 8)), 1024, 256
    if args.voxel_size == 0.01:
        # Reserve for this fixed coupon's voxel envelope, rather than one cell
        # per parcel. Full awake samples occupy about 40k cells and 154 leaves.
        # Keep the entire particle pool: an episode reset wakes every parcel.
        # Native sparse-grid overflow checks remain active for escaped material.
        capacity, leaves, lower_nodes, upper_nodes = 65536, 512, 128, 64
    mpm = mpm_type(
        voxel_size=args.voxel_size,
        grid_type="sparse",
        grid_padding=0,
        max_active_cell_count=capacity,
        max_leaf_node_count=leaves,
        max_lower_node_count=lower_nodes,
        max_upper_node_count=upper_nodes,
        max_iterations=args.mpm_iterations,
        tolerance=1.0e-4,
        solver=("conjugate-gradient", args.mpm_solver),
        warmstart_mode="auto",
        transfer_scheme="apic",
        strain_basis="P0",
        velocity_basis="Q1",
        collider_basis="pic27",
        collider_velocity_mode="forward",
        air_drag=1.0,
        separate_worlds=True,
    )
    if args.grains_per_particle:
        mpm.grains_per_particle = args.grains_per_particle
        mpm.grain_advection = args.grain_advection
    bodies = [r"/World/envs/env_.*/Microduck_0", r"/World/envs/env_.*/SnowGround"]
    physics = NewtonCfg(
        solver_cfg=CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(
                    name="robots",
                    solver_cfg=MJWarpSolverCfg(
                        use_mujoco_contacts=True,
                        integrator="implicitfast",
                        cone="elliptic",
                        impratio=100.0,
                        njmax=4096,
                        nconmax=2048,
                    ),
                    bodies=bodies,
                    include_static_shapes=True,
                    substeps=1,
                ),
                CouplerEntryCfg(
                    name="snow",
                    solver_cfg=mpm,
                    all_particles=True,
                    include_child_joints=False,
                    in_place=True,
                    substeps=1,
                ),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source="robots",
                    destination="snow",
                    bodies=bodies.copy(),
                    mode="lagged",
                    proxy_relaxation=1.0,
                    mass_scale=1.0,
                    collision_pipeline=None,
                )
            ],
            iterations=1,
        ),
        num_substeps=4,
        use_cuda_graph=not args.disable_cuda_graph,
    )
    backends = {
        "newton_gl": NewtonGLBackendCfg(particle_color=SNOW_COLOR),
        "newton_rtx": NewtonRTXBackendCfg(render_settings=snow_render_settings(args.render_quality)),
    }
    if args.grains_per_particle:
        from _christmas_grains import SnowGLVisualizer, SnowRTXVisualizer

        backends["newton_gl"].class_type = SnowGLVisualizer
        backends["newton_gl"].show_particles = False
        backends["newton_rtx"].class_type = SnowRTXVisualizer
    selected = args.visualizer or []
    if any(name not in backends and name != "none" for name in selected):
        raise ValueError("The footprint comparison supports newton_gl, newton_rtx, or none.")
    viewers = [
        VisualizerCfg(
            backend=backends[name],
            eye=(-0.75, -0.60, 0.52),
            lookat=(-1.47, 0.12, 0.08),
            focal_length=35.0,
            window=WindowCfg(size=(1280, 900)),
            headless=args.headless,
            enable_live_plots=False,
        )
        for name in selected
        if name != "none"
    ]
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


def initialize_coupon_snow(sim, *, surface_hardening: float | None = None, surface_dilatancy: float = 0.25) -> dict:
    """Initialize the same material histories and native walking compaction as the village."""
    import warp as wp
    from _christmas_snow import (
        SNOW_BASE_INITIAL_JP,
        SNOW_SURFACE_INITIAL_JP,
        configure_walking_snow_compaction,
    )

    backend = sim.backend_manager.backend
    states = [backend.state_0, backend.state_1]
    states += [backend.solver.entry_state("snow", phase=phase) for phase in ("input", "output")]
    for prim_name, value in (("SnowBase", SNOW_BASE_INITIAL_JP), ("SnowCarpet", SNOW_SURFACE_INITIAL_JP)):
        ranges = [bounds for path, bounds in backend.particle_ranges.items() if f"/{prim_name}/" in path]
        if len(ranges) != 1:
            raise ValueError(f"Expected one coupon particle range for {prim_name}; found {ranges}.")
        start, count = ranges[0]
        for state in states:
            wp.to_torch(state.mpm.particle_Jp)[start : start + count] = value
    return configure_walking_snow_compaction(
        sim, include_runout=False, surface_hardening=surface_hardening, surface_dilatancy=surface_dilatancy
    )


def verify_coupon_ground(sim) -> dict:
    """Verify the native world weld and zero mobility of the complete floor proxy."""
    import newton
    from _christmas_mpm_patches import configure_fixed_scenery_proxies

    backend = sim.backend_manager.backend
    # This consumes queued actuator updates, proves zero native inverse weight
    # on a world weld, and updates only that fixed proxy's mobility/cache.
    fixed = configure_fixed_scenery_proxies(sim)
    if len(fixed["selected_bodies"]) != 1 or not fixed["selected_bodies"][0]["label"].endswith("/SnowGround"):
        raise RuntimeError("The coupon requires exactly one authoritatively world-fixed floor proxy.")
    coupled = backend.solver
    models = {"global": backend.model, "robots": coupled.view("robots"), "snow": coupled.view("snow")}
    report = {"fixed_proxy_mobility": fixed, "models": {}}
    expected_names = {"Backing", "West", "East", "South", "North"}
    body_ids = {}
    for name, model in models.items():
        labels = list(model.shape_label)
        indices = np.array([i for i, label in enumerate(labels) if "/SnowGround/" in label], dtype=int)
        body = model.shape_body.numpy()
        flags = model.shape_flags.numpy()
        ground_bodies = [i for i, label in enumerate(model.body_label) if label.endswith("/SnowGround")]
        if len(ground_bodies) != 1:
            raise RuntimeError(f"The {name} model must contain one complete floor body.")
        body_ids[name] = ground_bodies[0]
        if len(indices) != 5 or {labels[i].rsplit("/", 1)[-1] for i in indices} != expected_names:
            raise RuntimeError(f"The {name} model does not contain exactly the five coupon ground shapes.")
        if np.any(body[indices] != ground_bodies[0]):
            raise RuntimeError(f"The {name} model split the coupon floor shapes across unrelated bodies.")
        collision = int(newton.ShapeFlags.COLLIDE_PARTICLES if name == "snow" else newton.ShapeFlags.COLLIDE_SHAPES)
        if np.any((flags[indices] & collision) == 0):
            raise RuntimeError(f"The {name} model disabled required coupon ground collision shapes.")
        report["models"][name] = {"shape_labels": [labels[i] for i in indices], "shape_body": body[indices].tolist()}
    mpm = coupled.solver("snow")._mpm_model
    collider_bodies = mpm.collider.collider_body_index.numpy()
    floor = np.flatnonzero(collider_bodies == body_ids["snow"])
    if len(floor) != 1:
        raise RuntimeError(f"Expected one complete native coupon collider; found {floor.tolist()}.")
    index = int(floor[0])
    _, face_count = mpm.collider_face_ranges[index]
    if face_count != 60:
        raise RuntimeError(f"The native floor collider has {face_count} faces instead of the five boxes' 60 faces.")
    mass = float(mpm.collider_body_mass.numpy()[body_ids["snow"]])
    inverse_inertia = mpm.collider_body_inv_inertia.numpy()[body_ids["snow"]]
    if mass != 0.0 or np.any(inverse_inertia != 0.0):
        raise RuntimeError("The native MPM floor collider retains nonzero mobility.")
    report.update(
        native_collider_index=index,
        native_collider_body_index=body_ids["snow"],
        native_collider_triangle_count=face_count,
        native_collider_world=int(mpm.collider.collider_world.numpy()[index]),
        native_ground_effective_mass_kg=mass,
        native_ground_inverse_inertia=inverse_inertia.tolist(),
        mobility_source="Native MuJoCo world weld, no mocap, zero inverse weights; exact zero proxy and MPM cache",
        passed=True,
    )
    return report
