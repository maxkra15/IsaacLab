# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka tabletop workcell and coupled rigid–granular physics configuration."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSleepingCfg,
    MPMSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
)
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.sim.schemas import MujocoJointCfg, NewtonCollisionCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.envs.reset import ResetStateSamplerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg

from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG

from .crate_geometry import (
    BED_FLOOR_Z,
    BED_RIM_Z,
    BED_X,
    BED_Y,
    CRATE_BASE_THICKNESS,
    CRATE_COLOR,
    CRATE_WALL_THICKNESS,
    SAND_TOP_Z,
    crate_visual_boxes,
)

if TYPE_CHECKING:
    from pxr import Usd

ARM_JOINT_NAMES = tuple(f"panda_joint{index}" for index in range(1, 8))
# In the tray frame this places the pad at (0.505, -0.015, 0.078) m with a level head.
_HOME_JOINT_POS = (0.31141086, 0.34074499, -0.31340744, -2.37197579, 0.23646561, 2.68623584, -0.19817616)
FLANGE_LINK = "panda_link7"
FLANGE_PATH = "Geometry/" + "/".join(f"panda_link{index}" for index in range(8))

# The shaper mounts at the link-8 flange face, 107 mm along link 7's +Z axis.
SHAPER_LINK = "Shaper"
SHAPER_OFFSET = (0.0, 0.0, 0.107)
SHAPER_ROT = (1.0, 0.0, 0.0, 0.0)
SHAPER_PAD_RADIUS = 0.014
SHAPER_PAD_LENGTH = 0.028  # straight section along tool Y, excluding round caps
_SHAPER_PAD_Z = -0.096
# Collision cylinders in tool-link coordinates (center Z, radius, full height).
SHAPER_SHAFT = (-0.052, 0.009, 0.088)
SHAPER_PLATE = (-0.004, 0.032, 0.008)
SHAPER_TCP = (0.0, 0.0, _SHAPER_PAD_Z - SHAPER_PAD_RADIUS)
SHAPER_FLANGE_RADIUS = math.hypot(SHAPER_OFFSET[2] - _SHAPER_PAD_Z, SHAPER_PAD_LENGTH / 2) + SHAPER_PAD_RADIUS

MPM_ENTRY = "media"
MPM_VOXEL_SIZE = 0.009
MPM_CONTACT_MARGIN = 0.002
_MPM_CELLS_PER_WORLD = 49_152
_MPM_LEAVES_PER_WORLD = 768
_SAND_EDGE_INSET = 0.003


def _spawn_box(
    path: str,
    size: tuple[float, float, float],
    position: tuple[float, float, float],
    color: tuple[float, float, float] | None = None,
) -> None:
    """Author a box collider without giving it an independent body."""
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.53) if color is not None else None
    cfg = sim_utils.CuboidCfg(
        size=size,
        visible=color is not None,
        collision_props=[
            sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            NewtonCollisionCfg(contact_margin=MPM_CONTACT_MARGIN, contact_gap=0.001),
        ],
        physics_material=RigidBodyMaterialBaseCfg(static_friction=0.55, dynamic_friction=0.48),
        visual_material=material,
    )
    cfg.func(path, cfg, translation=position)


def _spawn_shaper(path: str) -> None:
    """Mount a solid transverse capsule on a straight shaft for pushing and drawing."""
    metal = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.37, 0.40, 0.44), metallic=0.65, roughness=0.45)
    teal = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.045, 0.40, 0.52), metallic=0.12, roughness=0.48)
    contact = {
        "collision_props": [
            sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            NewtonCollisionCfg(contact_margin=MPM_CONTACT_MARGIN, contact_gap=0.001),
        ],
        "physics_material": RigidBodyMaterialBaseCfg(static_friction=0.55, dynamic_friction=0.48),
    }
    plate_z, plate_radius, plate_height = SHAPER_PLATE
    shaft_z, shaft_radius, shaft_height = SHAPER_SHAFT
    plate = sim_utils.CylinderCfg(radius=plate_radius, height=plate_height, visual_material=metal, **contact)
    shaft = sim_utils.CylinderCfg(radius=shaft_radius, height=shaft_height, visual_material=metal, **contact)
    pad = sim_utils.CapsuleCfg(
        axis="Y", radius=SHAPER_PAD_RADIUS, height=SHAPER_PAD_LENGTH, visual_material=teal, **contact
    )
    plate.func(f"{path}/FlangePlate", plate, translation=(0.0, 0.0, plate_z))
    shaft.func(f"{path}/Shaft", shaft, translation=(0.0, 0.0, shaft_z))
    pad.func(f"{path}/Pad", pad, translation=(0.0, 0.0, _SHAPER_PAD_Z))


def _spawn_panda_with_shaper(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Replace the Panda Hand with a rigid tool connected at the wrist flange."""
    from pxr import Gf, UsdPhysics  # noqa: PLC0415

    robot = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    stage = robot.GetStage()
    offset, rot = SHAPER_OFFSET, SHAPER_ROT
    for root in sim_utils.find_matching_prims(prim_path, stage=stage):
        flange_path = root.GetPath().AppendPath(FLANGE_PATH)
        flange = stage.GetPrimAtPath(flange_path)
        if not flange.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Expected a rigid Panda wrist link at {flange_path}.")
        stage.GetPrimAtPath(flange_path.AppendChild("panda_hand")).SetActive(False)
        stage.GetPrimAtPath(root.GetPath().AppendPath("Physics/actuator8")).SetActive(False)

        tool_path = flange_path.AppendChild(SHAPER_LINK)
        tool = sim_utils.create_prim(str(tool_path), translation=offset, orientation=rot)
        UsdPhysics.RigidBodyAPI.Apply(tool)
        mass = UsdPhysics.MassAPI.Apply(tool)
        # Nominal aluminum plate/shaft and polymer head in SI units.
        mass.CreateMassAttr().Set(0.16)
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, -0.040))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.00027, 0.00026, 0.000045))
        _spawn_shaper(str(tool_path))

        joint = UsdPhysics.FixedJoint.Define(stage, tool_path.AppendChild("WristMount"))
        joint.CreateBody0Rel().SetTargets([flange_path])
        joint.CreateBody1Rel().SetTargets([tool_path])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*offset))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(rot[3], Gf.Vec3f(*rot[:3])))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))

    return robot


def _spawn_trays(
    prim_path: str,
    cfg: SandTrayCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the AUER crate with five static colliders and a visual-only shell."""

    # Resolve the clone wrapper after simulation startup so Kit can load its own USD bindings.
    @sim_utils.clone
    def spawn_one(
        prim_path: str,
        cfg: SandTrayCfg,
        translation: tuple[float, float, float] | None,
        orientation: tuple[float, float, float, float] | None,
        **kwargs,
    ) -> Usd.Prim:
        import trimesh  # noqa: PLC0415

        base = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
        thickness = CRATE_WALL_THICKNESS
        x, y = cfg.bed_x, cfg.bed_y
        floor, rim = cfg.bed_floor_z, cfg.bed_rim_z
        bottom = floor - CRATE_BASE_THICKNESS
        x_min, x_max = min(-0.165, x[0] - thickness), max(0.825, x[1] + thickness)
        y_min, y_max = min(-0.285, y[0] - thickness), max(0.285, y[1] + thickness)
        _spawn_box(
            f"{prim_path}/Bench",
            (x_max - x_min, y_max - y_min, 0.06),
            ((x_min + x_max) / 2, (y_min + y_max) / 2, bottom - 0.03),
            (0.15, 0.17, 0.20),
        )
        if bottom < 0.0:
            pedestal = sim_utils.CuboidCfg(
                size=(0.23, 0.24, -bottom),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.17, 0.20), roughness=0.7),
            )
            pedestal.func(f"{prim_path}/RobotPedestal", pedestal, translation=(0.0, 0.0, bottom / 2))

        width, depth = x[1] - x[0], y[1] - y[0]
        cx, cy = (x[0] + x[1]) / 2, (y[0] + y[1]) / 2
        wall_height = rim - bottom
        wall_z = (rim + bottom) / 2
        _spawn_box(
            f"{prim_path}/BedFloor",
            (width + 2 * thickness, depth + 2 * thickness, CRATE_BASE_THICKNESS),
            (cx, cy, floor - CRATE_BASE_THICKNESS / 2),
        )
        for side, edge, sign in (("Near", x[0], -1), ("Far", x[1], 1)):
            _spawn_box(
                f"{prim_path}/Bed{side}",
                (thickness, depth + 2 * thickness, wall_height),
                (edge + sign * thickness / 2, cy, wall_z),
            )
        for side, edge, sign in (("Right", y[0], -1), ("Left", y[1], 1)):
            _spawn_box(
                f"{prim_path}/Bed{side}",
                (width, thickness, wall_height),
                (cx, edge + sign * thickness / 2, wall_z),
            )

        boxes = crate_visual_boxes(x, y, floor, rim)
        mesh = trimesh.util.concatenate(
            [trimesh.creation.box(size).apply_translation(center) for center, size in boxes]
        )
        visual = sim_utils.MeshFileCfg(
            mesh=sim_utils.MeshFileCfg.TrimeshObjectCfg(mesh=mesh),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=CRATE_COLOR, roughness=0.53),
        )
        visual.func(f"{prim_path}/Crate", visual)
        return base

    return spawn_one(prim_path, cfg, translation, orientation, **kwargs)


@configclass
class SandTrayCfg(sim_utils.SpawnerCfg):
    """AUER EG 86/22 HG interior bounds and initial sand level in the workcell frame [m]."""

    func = _spawn_trays
    bed_x: tuple[float, float] = BED_X
    bed_y: tuple[float, float] = BED_Y
    bed_floor_z: float = BED_FLOOR_Z
    bed_rim_z: float = BED_RIM_Z
    sand_top_z: float = SAND_TOP_Z


@configclass
class FrankaSandShapeSceneCfg(InteractiveSceneCfg):
    """Fixed-base Panda with a flange-mounted tool and a single sand tray."""

    robot = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    robot.spawn.func = _spawn_panda_with_shaper
    robot.spawn.variants["Physics"] = "mujoco"
    robot.spawn.joint_drive_props = [MujocoJointCfg(actuatorgravcomp=True)]
    robot.actuators = {"panda_arm": robot.actuators["panda_arm"]}
    robot.init_state.joint_pos = dict(zip(ARM_JOINT_NAMES, _HOME_JOINT_POS, strict=True))

    trays = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Workcell", spawn=SandTrayCfg())
    spill_floor = AssetBaseCfg(
        prim_path="/World/SpillFloor",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.20)),
        spawn=sim_utils.GroundPlaneCfg(),
        collision_group=-1,
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2400.0))
    media = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Sand",
        spawn=MPMGridCfg(
            lower=(BED_X[0] + _SAND_EDGE_INSET, BED_Y[0] + _SAND_EDGE_INSET, BED_FLOOR_Z + MPM_CONTACT_MARGIN),
            upper=(BED_X[1] - _SAND_EDGE_INSET, BED_Y[1] - _SAND_EDGE_INSET, SAND_TOP_Z),
            voxel_size=MPM_VOXEL_SIZE,
            particles_per_cell=2.0,
            particle_placement="cell_center",
            jitter=0.001,
            material=MPMParticleMaterialCfg(density=1550.0, young_modulus=1.0e7, friction=0.58),
            visual_color=(0.77, 0.52, 0.27),
            visual_height_palette=(
                (0.20, 0.06, 0.48),
                (0.10, 0.23, 0.80),
                (0.04, 0.65, 0.91),
                (0.06, 0.72, 0.42),
                (0.86, 0.91, 0.13),
                (0.98, 0.52, 0.08),
                (0.88, 0.17, 0.12),
            ),
        ),
    )


@configclass
class FrankaSandShapeWorkspaceEnvCfg(DirectRLEnvCfg):
    """Shape a sand bed using seven joint position targets and a flange-mounted tool."""

    scene: FrankaSandShapeSceneCfg = FrankaSandShapeSceneCfg(num_envs=1, env_spacing=2.0)
    decimation = 4
    episode_length_s = 12.0
    action_space = 7
    heightmap_shape: tuple[int, int] = (28, 32)
    """Rows along tray Y and columns along tray X."""
    observation_space = 2 * heightmap_shape[0] * heightmap_shape[1] + 35
    state_space = 0
    joint_position_step: float = 0.08
    """Maximum reference step for radian actions. For normalized actions, zero selects joint-limit interpolation."""
    absolute_joint_positions: bool = False
    """Interpret actions as seven absolute joint angles in radians, with slew and soft-limit clamping."""
    integrate_joint_targets: bool = False
    """Accumulate joint increments from the previous position command; a zero action holds that command."""
    goal_depth: float = 0.012
    observe_episode_time: bool = True
    """Expose the remaining control budget in the full-surface observation."""
    goal_radii: tuple[float, float] | None = (0.22, 0.84)
    """Radial limits for reachable goal footprints in meters."""
    terminate_on_success: bool = True
    settle_time: float = 0.8
    settle_at_home: bool = True
    """Place the arm at its commanded home pose before capturing the settled sand bed."""
    sleeping: MPMSleepingCfg = MPMSleepingCfg(
        velocity_threshold=0.075,
        stress_threshold=0.15,
        stress_filter_time=0.08,
        sleep_time=0.10,
        collider_margin=0.030,
        collider_lookahead=0.075,
        planning_interval=6,
        min_moving_particles=3,
    )
    streaming_capacity: int = 0
    """Particle slots for a continuous replay. Training modes size their own pool for resets."""
    streaming_page_size: int = 32
    """Original particle slots per page. Zero selects individual-ID compaction."""

    training_mpm_mode: Literal["full", "sleeping", "compact", "paged"] = "full"
    """Native MPM particle evaluation mode for the full-bed reference environment."""
    tool_speed_limit: float = 0.35
    """Limit on predicted shaper point speeds from joint targets in m/s. Zero disables it."""
    goal_map_file: str | None = None
    """Optional NPY file with one signed displacement map in meters for every episode."""
    goal_approach_weight: float = 0.25
    """Reward scale for changes in the tool tip's proximity to remaining work."""
    goal_curriculum_level: int | None = None
    """Fix the goal stage to 0–3 for evaluation. None uses the adaptive curriculum."""
    goal_library_file: str | None = None
    """Optional library of achieved height-field changes from flat starts [m]."""
    pattern_stages: int = 1
    """Number of cumulative targets per pattern. Intermediate successes preserve arm and soil state."""
    reset_bank_file: str | None = None
    """Optional NPZ of physical starts paired with canonical goals in goal_library_file."""
    reset_bank_probability: float = 0.5
    """Fraction of starts assigned to the physical bank when supplied. Zero selects only flat starts."""
    reset_bank_sampler: ResetStateSamplerCfg = ResetStateSamplerCfg()
    """Per-bank-entry SGS. The default Beta score peaks at 50% recent success."""

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        visualizer_cfgs=VisualizerCfg(eye=(1.50, -1.82, 1.50), lookat=(0.36, 0.0, 0.24), focal_length=26.0),
        physics=NewtonCfg(
            collision_cfg=NewtonCollisionPipelineCfg(soft_contact_max=0),
            solver_cfg=CouplerProxyCfg(
                entries=[
                    CouplerEntryCfg(
                        name="robot",
                        solver_cfg=MJWarpSolverCfg(
                            use_mujoco_contacts=False,
                            integrator="implicitfast",
                            njmax=256,
                            nconmax=512,
                        ),
                        bodies=[r"{ENV_REGEX_NS}/Robot"],
                        # Empty explicit shape selection keeps all static workcell shapes visible in both solvers.
                        include_body_shapes=False,
                        substeps=3,
                    ),
                    CouplerEntryCfg(
                        name=MPM_ENTRY,
                        solver_cfg=MPMSolverCfg(
                            voxel_size=MPM_VOXEL_SIZE,
                            grid_type="sparse",
                            max_active_cell_count=_MPM_CELLS_PER_WORLD,
                            max_leaf_node_count=_MPM_LEAVES_PER_WORLD,
                            max_lower_node_count=64,
                            max_upper_node_count=16,
                            reuse_grid_topology=True,
                            separate_worlds=True,
                            transfer_scheme="pic",
                            integration_scheme="pic",
                            strain_basis="P0",
                            velocity_basis="Q1",
                            collider_basis="S2",
                            collider_velocity_mode="forward",
                            max_iterations=24,
                            tolerance=1.0e-4,
                        ),
                        all_particles=True,
                        include_body_shapes=False,
                        include_child_joints=False,
                        in_place=True,
                    ),
                ],
                proxies=[
                    CouplerProxyMappingCfg(
                        source="robot",
                        destination=MPM_ENTRY,
                        bodies=[rf"{{ENV_REGEX_NS}}/Robot/{FLANGE_PATH}/{SHAPER_LINK}"],
                        mode="lagged",
                    )
                ],
                iterations=1,
            ),
        ),
    )


def configure_mpm_capacities(cfg: FrankaSandShapeWorkspaceEnvCfg) -> None:
    """Resolve particle placement, voxel size, and sparse capacities before scene construction."""
    trays = cfg.scene.trays.spawn
    sand = cfg.scene.media.spawn
    for name, bounds in (("bed_x", trays.bed_x), ("bed_y", trays.bed_y)):
        if len(bounds) != 2 or not all(math.isfinite(value) for value in bounds) or bounds[1] <= bounds[0]:
            raise ValueError(f"Franka SandShape {name} requires two ordered finite bounds [m].")
    sand.lower = (
        trays.bed_x[0] + _SAND_EDGE_INSET,
        trays.bed_y[0] + _SAND_EDGE_INSET,
        trays.bed_floor_z + MPM_CONTACT_MARGIN,
    )
    sand.upper = (trays.bed_x[1] - _SAND_EDGE_INSET, trays.bed_y[1] - _SAND_EDGE_INSET, trays.sand_top_z)
    if not all(math.isfinite(value) for value in (*sand.lower, *sand.upper, trays.bed_rim_z)):
        raise ValueError("Franka SandShape bed and sand dimensions must be finite.")
    if any(hi <= lo for lo, hi in zip(sand.lower, sand.upper, strict=True)) or trays.sand_top_z > trays.bed_rim_z:
        raise ValueError("Franka SandShape needs a positive sand volume below the source tray rim.")
    if not math.isfinite(sand.voxel_size) or sand.voxel_size <= 0.0:
        raise ValueError("Franka SandShape MPM voxel size must be finite and positive.")

    # The cell-center emitter samples ±jitter/2. Keep every grain inside its own seeding cell.
    if not math.isfinite(sand.particles_per_cell) or sand.particles_per_cell <= 0.0:
        raise ValueError("SandShape particles_per_cell must be finite and positive.")
    spacing = sand.voxel_size / sand.particles_per_cell
    extents = [hi - lo for lo, hi in zip(sand.lower, sand.upper, strict=True)]
    sand.jitter = 0.8 * min(length / math.ceil(length / spacing) for length in extents)

    mpm = cfg.sim.physics.solver_cfg.entries[1].solver_cfg
    mpm.voxel_size = sand.voxel_size
    bed_extents = (
        trays.bed_x[1] - trays.bed_x[0],
        trays.bed_y[1] - trays.bed_y[0],
        trays.bed_rim_z - trays.bed_floor_z,
    )
    # Scale the measured 6 mm reserve by the bed volume in voxels, including its stencil.
    reference_voxel = 0.006
    scale = math.prod(
        (extent / sand.voxel_size + 2) / (reference_extent / reference_voxel + 2)
        for extent, reference_extent in zip(bed_extents, (0.56, 0.70, 0.085), strict=True)
    )
    # The deep fill can occupy the interior densely. Allow four cells on either side for the stencil.
    cells_per_world = math.prod(math.ceil(extent / sand.voxel_size) + 8 for extent in bed_extents)
    worlds = cfg.scene.num_envs
    mpm.max_active_cell_count = 16_384 * math.ceil(max(9 * scale, cells_per_world / 16_384)) * worlds
    mpm.max_leaf_node_count = 128 * max(3, math.ceil(5 * scale)) * worlds
    mpm.max_lower_node_count = 32 * math.ceil(scale) * worlds
    mpm.max_upper_node_count = 16 * math.ceil(scale) * worlds


def configure_sand_resolution(cfg: FrankaSandShapeWorkspaceEnvCfg, voxel_size: float) -> None:
    """Set one voxel size for particle placement and the MPM solver."""
    cfg.scene.media.spawn.voxel_size = voxel_size
    configure_mpm_capacities(cfg)
