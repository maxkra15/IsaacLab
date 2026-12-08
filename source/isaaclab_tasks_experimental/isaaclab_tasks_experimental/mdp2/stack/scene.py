# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka stacking scene and simulation configuration."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.sim.schemas import NewtonMaterialPropertiesCfg
from isaaclab_ov.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.utils import clone, replace

from isaaclab_tasks.contrib.stack.config.franka.stack_joint_pos_env_cfg import _FRANKA_STACK_IK_REL_INIT_JOINT_POS
from isaaclab_tasks.contrib.stack.stack_env_cfg import ObjectTableSceneCfg, apply_default_semantics

from isaaclab_assets.robots.franka import FRANKA_PANDA_MENAGERIE_CFG

CUBE_HEIGHT = 0.04
# This is the asset release recorded in the validated bank's physical replay report.
_ASSET_ROOT = "https://omniverse-content-staging.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac"


def make_scene(num_envs: int, device: str) -> tuple[sim_utils.SimulationCfg, ObjectTableSceneCfg, int]:
    """Build the validated Franka assets and contact configuration for MDP2."""
    scene = ObjectTableSceneCfg(num_envs=num_envs, env_spacing=2.5, replicate_physics=True)
    scene.ee_frame = None
    scene.robot = replace(
        FRANKA_PANDA_MENAGERIE_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=_FRANKA_STACK_IK_REL_INIT_JOINT_POS),
    )
    # The validated reset bank uses this versioned Menagerie assembly.
    scene.robot.spawn.usd_path = f"{_ASSET_ROOT}/IsaacLab/Robots/FrankaEmika/franka_panda.usda"
    scene.robot.spawn.rigid_props = PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0)
    scene.robot.actuators = {
        "panda_arm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-7]"],
            joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
            joint_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
            stiffness={"panda_joint[1-4]": 600.0, "panda_joint5": 250.0, "panda_joint6": 150.0, "panda_joint7": 50.0},
            damping={"panda_joint[1-4]": 50.0, "panda_joint5": 30.0, "panda_joint6": 25.0, "panda_joint7": 15.0},
            armature={"panda_joint[1-2]": 0.6057, "panda_joint[3-4]": 0.4625, "panda_joint[5-7]": 0.2055},
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint[1-2]"],
            joint_effort_limit=70.0,
            joint_velocity_limit=2.0,
            stiffness=350.0,
            damping=175.0,
            armature=0.1,
        ),
    }
    apply_default_semantics(scene)

    # The invisible cuboid gives the historical tabletop its collision height at world z=0.
    scene.table.spawn.usd_path = f"{_ASSET_ROOT}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
    scene.table.spawn.rigid_props = [UsdPhysicsRigidBodyCfg(kinematic_enabled=True)]
    scene.plane.spawn.usd_path = f"{_ASSET_ROOT}/Environments/Grid/default_environment.usd"
    collision = [UsdPhysicsCollisionCfg(collision_enabled=True), PhysxCollisionCfg(contact_offset=0.0, rest_offset=0.0)]
    material = NewtonMaterialPropertiesCfg(
        static_friction=1.0,
        dynamic_friction=0.8,
        restitution=0.0,
        torsional_friction=0.002,
        rolling_friction=0.0001,
        contact_stiffness=1.0e4,
        contact_damping=200.0,
    )
    scene.table_contact_surface = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TableContactSurface",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3439, 0.0, -0.02)),
        spawn=sim_utils.CuboidCfg(
            size=(1.28, 0.91, 0.04),
            visible=False,
            rigid_props=[UsdPhysicsRigidBodyCfg(kinematic_enabled=True)],
            collision_props=[clone(fragment) for fragment in collision],
            physics_material=clone(material),
        ),
    )
    cube_colors = ((0.05, 0.15, 0.80), (0.80, 0.05, 0.05), (0.05, 0.65, 0.10))
    for cube, color in zip((scene.cube_1, scene.cube_2, scene.cube_3), cube_colors, strict=True):
        cube.spawn = sim_utils.CuboidCfg(
            size=(CUBE_HEIGHT,) * 3,
            rigid_props=[PhysxRigidBodyCfg(disable_gravity=False)],
            collision_props=[clone(fragment) for fragment in collision],
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            physics_material=clone(material),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            semantic_tags=cube.spawn.semantic_tags,
        )

    decimation = 2
    sim = sim_utils.SimulationCfg(
        device=device,
        dt=0.01,
        gravity=(0.0, 0.0, -9.81),
        render_interval=decimation,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=256,
                nconmax=100,
                impratio=10.0,
                cone="elliptic",
                use_mujoco_contacts=False,
            ),
            num_substeps=2,
            collision_decimation=1,
            use_cuda_graph=True,
            collision_cfg=NewtonCollisionPipelineCfg(broad_phase="explicit", reduce_contacts=True),
            default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.0),
        ),
    )
    return sim, scene, decimation
