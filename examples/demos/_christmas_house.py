# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A motor-driven chalet door and deterministic warm-light animation."""

from __future__ import annotations

import math
from builtins import ExceptionGroup

import numpy as np

DOOR_OPEN_START = 2.0
DOOR_OPEN_DURATION = 2.0
DOOR_OPEN_ANGLE = math.radians(85.0)


def configure_house_contacts(sim, *, rigid_snow: bool = False):
    """Exclude overlapping immovable scenery and ground shapes before finalization.

    The chalet slab, entry ramp and woodland hill extend beneath the snow ground.
    Their mutual contacts cannot be resolved because these structures are fixed.
    Keep their robot and snow contacts, and filter pairs between fixed scenery
    bodies and ground after the global and environment builders are assembled.
    """
    import re

    from _christmas_decor import WOODLAND_BODY_PATTERN
    from newton import ShapeFlags

    from isaaclab.physics import PhysicsEvent

    manager = sim.backend_manager

    def filter_immovable_contacts(event):
        builder = manager.builder
        scenery_bodies = [
            index
            for index, label in enumerate(builder.body_label)
            if label == "/World/Christmas/Chalet" or re.fullmatch(WOODLAND_BODY_PATTERN, label)
        ]
        ground_bodies = [
            index
            for index, label in enumerate(builder.body_label)
            if re.fullmatch(r"/World/envs/env_[^/]+/SnowGround", label)
        ]

        def colliders(bodies):
            return [
                shape
                for body in bodies
                for shape in builder.body_shapes[body]
                if builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES
            ]

        scenery_shapes = colliders(scenery_bodies)
        if rigid_snow:
            ground_shapes = [
                shape
                for shape, label in enumerate(builder.shape_label)
                if re.match(r"/World/envs/env_[^/]+/SnowGround/", label)
                and builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES
            ]
        else:
            ground_shapes = colliders(ground_bodies)
        if not scenery_shapes or not ground_shapes:
            raise ValueError("The Christmas chalet and snow ground must both retain collision shapes.")
        fixed_shapes = scenery_shapes + ground_shapes
        for index, shape in enumerate(fixed_shapes):
            for other in fixed_shapes[index + 1 :]:
                if builder.shape_body[shape] != builder.shape_body[other]:
                    builder.add_shape_collision_filter_pair(shape, other)

    return manager.register_callback(
        filter_immovable_contacts,
        PhysicsEvent.MODEL_INIT,
        name="christmas_immovable_contacts",
        wrap_weak_ref=False,
    )


def spawn_house_door(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Author a fixed frame and massive door leaf connected by a vertical hinge."""
    from _christmas_decor import DOOR_SIZE, SCENERY_SCALE, scenery_point

    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    import isaaclab.sim as sim_utils

    stage = kwargs.get("stage") or sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    quat = orientation or (0.0, 0.0, 0.0, 1.0)
    root.AddOrientOp().Set(Gf.Quatf(quat[3], Gf.Vec3f(*quat[:3])))
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    root.GetPrim().AddAppliedSchema("NewtonArticulationRootAPI")
    root.GetPrim().CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)

    def material(name, color, metallic=0.0):
        result = UsdShade.Material.Define(stage, f"{prim_path}/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{result.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.48)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return result

    timber = material("Timber", (0.19, 0.055, 0.025))
    panel = material("Panels", (0.27, 0.09, 0.035))
    brass = material("Brass", (0.72, 0.40, 0.08), 0.7)

    frame = UsdGeom.Xform.Define(stage, f"{prim_path}/frame").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(frame)
    mass = UsdPhysics.MassAPI.Apply(frame)
    mass.CreateMassAttr(0.1 * SCENERY_SCALE**3)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0e-5 * SCENERY_SCALE**5))
    fixed = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/frame_fixed")
    fixed.CreateBody1Rel().SetTargets([frame.GetPath()])

    leaf = UsdGeom.Xform.Define(stage, f"{prim_path}/leaf").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(leaf)
    width, thickness, height = scenery_point(DOOR_SIZE)
    # Put the hinge on the inner face: an inward sweep then clears the jamb
    # without widening the closed side gap or entering the outdoor snow hill.
    leaf_offset_y = -thickness / 2.0
    leaf_mass = 6.0 * SCENERY_SCALE**3
    mass = UsdPhysics.MassAPI.Apply(leaf)
    mass.CreateMassAttr(leaf_mass)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(width / 2.0, leaf_offset_y, 0.0))
    mass.CreateDiagonalInertiaAttr(
        Gf.Vec3f(
            leaf_mass * (thickness**2 + height**2) / 12.0,
            leaf_mass * (width**2 + height**2) / 12.0,
            leaf_mass * (width**2 + thickness**2) / 12.0,
        )
    )

    def box(name, position, size, surface, collision=False):
        shape = UsdGeom.Cube.Define(stage, f"{leaf.GetPath()}/{name}")
        shape.CreateSizeAttr(1.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(position[0], position[1] + leaf_offset_y, position[2]))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        color = UsdShade.Shader(stage.GetPrimAtPath(f"{surface.GetPath()}/Surface")).GetInput("diffuseColor").Get()
        shape.CreateDisplayColorAttr([color])
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(surface)
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

    box("door_panel", (width / 2.0, 0.0, 0.0), (width, thickness, height), timber, collision=True)
    for index, z in enumerate((-0.43, 0.43)):
        box(
            f"inset_{index}",
            (width / 2.0, -0.039 * SCENERY_SCALE, z * SCENERY_SCALE),
            (width * 0.78, 0.018 * SCENERY_SCALE, height * 0.36),
            panel,
        )
    box(
        "handle",
        (width - 0.12 * SCENERY_SCALE, -0.082 * SCENERY_SCALE, 0.0),
        scenery_point((0.12, 0.07, 0.028)),
        brass,
    )
    hinge = UsdPhysics.RevoluteJoint.Define(stage, f"{prim_path}/door_hinge")
    hinge.CreateBody0Rel().SetTargets([frame.GetPath()])
    hinge.CreateBody1Rel().SetTargets([leaf.GetPath()])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLowerLimitAttr(-2.0)
    hinge.CreateUpperLimitAttr(90.0)
    hinge.CreateCollisionEnabledAttr(False)
    # Author the angular drive so the same hinge remains usable in exported USD.
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(35.0 * math.pi / 180.0)
    drive.CreateDampingAttr(9.0 * math.pi / 180.0)
    drive.CreateMaxForceAttr(12.0)
    drive.CreateTargetPositionAttr(0.0)
    return root.GetPrim()


def house_door_cfg():
    """Return a collidable door controlled by an ordinary implicit PD actuator."""
    from _christmas_decor import HOUSE_DOOR_HINGE, scenery_point

    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/HouseDoor",
        spawn=SpawnerCfg(func=spawn_house_door),
        init_state=ArticulationCfg.InitialStateCfg(pos=scenery_point(HOUSE_DOOR_HINGE), joint_pos={"door_hinge": 0.0}),
        actuators={
            "hinge": ImplicitActuatorCfg(
                joint_names_expr=["door_hinge"],
                stiffness=35.0,
                damping=9.0,
                joint_effort_limit=12.0,
                joint_velocity_limit=1.5,
            )
        },
    )


class HouseAnimation:
    """Drive a physical hinge and animate the fireplace at render cadence.

    Call ``update(time)`` before writing scene controls each physics tick. The
    RTX callback updates the lights, emissions, and tips of the authored
    flame meshes. The mesh bases stay planted at the hearth.
    """

    def __init__(self, scene, sim, *, door_start: float = DOOR_OPEN_START):
        from _christmas_decor import FIREPLACE_FLAMES_PATH
        from isaaclab_visualizers.newton import NewtonRTXVisualizer

        from pxr import UsdGeom

        import isaaclab.sim as sim_utils

        self.door = scene["house_door"]
        self._target = self.door.data.default_joint_pos.torch.clone()
        self._target_angle = None
        self._door_start = door_start
        self._time = 0.0
        self._queries = {}
        stage = sim_utils.get_current_stage()
        self._flames = {}
        hearth = stage.GetPrimAtPath(FIREPLACE_FLAMES_PATH)
        if hearth:
            for prim in hearth.GetChildren():
                mesh = UsdGeom.Mesh(prim)
                if not mesh:
                    continue
                authored_points = mesh.GetPointsAttr().Get()
                if not authored_points:
                    continue
                rest = np.asarray(authored_points, dtype=np.float32)
                rise = rest[:, 2] - rest[:, 2].min()
                height = float(rise.max())
                if height > 0.0:
                    self._flames[str(prim.GetPath())] = (rest, height * (rise / height) ** 2)
        self._lights = {}
        for path in (
            "/World/Christmas/Chalet/PorchLight",
            "/World/Christmas/Chalet/InteriorLight",
            "/World/Christmas/Chalet/Fireplace/FireLight",
            "/World/Christmas/Chalet/Furniture/ReadingLantern/Light",
        ):
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid() and prim.GetAttribute("inputs:intensity"):
                self._lights[path] = float(prim.GetAttribute("inputs:intensity").Get())
        self._emissions = {}
        for material in ("WarmLights", "Fire", "FireCore"):
            path = f"/World/Christmas/Materials/{material}/Surface"
            shader = stage.GetPrimAtPath(path)
            if shader.IsValid() and shader.GetAttribute("inputs:emissiveColor"):
                self._emissions[path] = np.asarray(shader.GetAttribute("inputs:emissiveColor").Get(), dtype=np.float32)
        self._renderers = list(
            dict.fromkeys(
                renderer
                for visualizer in sim.visualizers
                if isinstance(visualizer, NewtonRTXVisualizer)
                for renderer in visualizer._renderers
            )
        )
        for renderer in self._renderers:
            renderer.geometry_callbacks[self] = self._publish_appearance

    def update(self, time: float) -> None:
        """Open the door over its configured interval without overwriting state."""
        self._time = time
        fraction = min(1.0, max(0.0, (time - self._door_start) / DOOR_OPEN_DURATION))
        angle = DOOR_OPEN_ANGLE * fraction**2 * (3.0 - 2.0 * fraction)
        if angle != self._target_angle:
            self._target_angle = angle
            self._target.fill_(angle)
            self.door.set_joint_position_target(self._target)

    def _flame_points(self) -> dict[str, np.ndarray]:
        """Bend and stretch the tips in local space without translating the embers."""
        t = self._time
        points = {}
        for index, (path, (rest, tip_weight)) in enumerate(self._flames.items()):
            phase = 2.4 * index
            sway = 0.13 * math.sin(5.8 * t + phase) + 0.05 * math.sin(9.2 * t + 0.74 * phase)
            depth = 0.055 * math.sin(7.3 * t + 1.2 * phase)
            lift = 0.16 * math.sin(6.8 * t + phase) + 0.10 * math.sin(11.9 * t + 1.6 * phase)
            points[path] = rest + tip_weight[:, None] * np.array([sway, depth, lift], dtype=np.float32)
        return points

    def _publish_appearance(self, renderer) -> None:
        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("RTX renders failed before chalet appearance update", errors)
        t = self._time
        ambient = 0.985 + 0.010 * math.sin(0.7 * t) + 0.005 * math.sin(1.9 * t + 0.4)
        fire = 0.84 + 0.09 * math.sin(9.7 * t) + 0.045 * math.sin(17.3 * t + 0.7) + 0.025 * math.sin(27.1 * t)
        updates = [
            (path, "inputs:intensity", np.asarray([value * (fire if "/Fireplace/" in path else ambient)], np.float32))
            for path, value in self._lights.items()
        ]
        updates.extend(
            (path, "inputs:emissiveColor", (emission * (fire if "/Fire" in path else ambient))[None])
            for path, emission in self._emissions.items()
        )
        flame_points = self._flame_points()
        if renderer._use_ovstage:
            import ovstage
            from isaaclab_ov.stage import OVSTAGE_POINT_DTYPE

            queries = self._queries.setdefault(renderer, {})
            for path in (*self._lights, *self._emissions, *flame_points):
                if path not in queries:
                    queries[path] = renderer.geometry_resources.enter_context(renderer.scene.query([path]))
            for path, attribute, values in updates:
                renderer.scene.stage.write_attribute(
                    queries[path], attribute, ordinal=renderer.scene.ordinal, tensors=values, is_array=False
                ).wait()
            for path, points in flame_points.items():
                renderer.scene.stage.write_attribute(
                    queries[path],
                    "points",
                    ordinal=renderer.scene.ordinal,
                    tensors=[ovstage.make_dltensor(points, dtype=OVSTAGE_POINT_DTYPE, shape=[len(points)])],
                    is_array=True,
                    semantic=ovstage.AttributeSemantic.POINT,
                ).wait()
        else:
            from ovrtx import DataAccess, PrimMode

            for path, attribute, values in updates:
                renderer.backend.renderer.write_attribute([path], attribute, values)
            if flame_points:
                renderer.backend.renderer.write_array_attribute(
                    list(flame_points),
                    "points",
                    list(flame_points.values()),
                    prim_mode=PrimMode.MUST_EXIST,
                    data_access=DataAccess.SYNC,
                )

    def close(self) -> None:
        """Unregister borrowed renderer callbacks before simulation shutdown."""
        for renderer in self._renderers:
            renderer.geometry_callbacks.pop(self, None)
        self._queries.clear()
