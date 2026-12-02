# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native snow grains, snowfall air drag, and Christmas renderer integration.

Native grains update at every MPM substep for GL and the optional grid mode.
RTX's particle-affine path generates finer, compact samples at render cadence,
using current parent positions and frames. Selected parcels carry irregular
mesh clumps. The points and clumps are passive visual samples of the current
state and leave snow mass, material response and contacts to the solver.
The integration follows the maintained Rizon-Sharpa coffee demonstration.
RTX uses an opaque, matte material: USD Preview Surface does not provide
subsurface scattering or a soft particle-splat shader. Its shared snow emission
is an artistic ambient-fill approximation for dark cavities, not subsurface
light transport. Grain size follows the physical particle spacing rather than
compensating with oversized spheres.
"""

from __future__ import annotations

from builtins import ExceptionGroup
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import warp as wp
from _christmas_snow_visuals import SNOW_COLOR, create_resting_snow_material, create_snow_material
from isaaclab_newton.physics import MPMSolver, MPMSolverCfg
from isaaclab_newton.physics.mpm_solver import implicit_mpm_solvers, mpm_solver_config
from isaaclab_visualizers.newton import NewtonGLVisualizer, NewtonRTXVisualizer
from newton import ParticleFlags, StateFlags
from newton._src.solvers.implicit_mpm.render_grains import project_grains, transform_grains
from newton.solvers import SolverImplicitMPM
from warp.fem import TemporaryStore

from isaaclab.utils import configclass

_RTX_GRAIN_TILE_SIZE = 1_048_576
_RTX_SURFACE_GRAIN_TILE_SIZE = 16_384


@wp.kernel(enable_backward=False)
def _stage_native_grains(
    source_points: wp.array[wp.vec3],
    source_widths: wp.array[float],
    logical_count: int,
    points: wp.array[wp.vec3],
    widths: wp.array[float],
):
    index = wp.tid()
    if index < logical_count and source_widths[index] > 0.0:
        points[index] = source_points[index]
        widths[index] = source_widths[index]
    else:
        # Native USD Points can compact zero-width spheres at import and
        # fail to restore them when the exposed cloud later grows. Keep
        # every native slot positive and park unused spheres below scenery.
        points[index] = wp.vec3(0.0, 0.0, -1000.0)
        widths[index] = 0.001


@wp.kernel(enable_backward=False)
def _place_clump_vertices(
    centers: wp.array[wp.vec3],
    offsets: wp.array[wp.vec3],
    original_normals: wp.array[wp.vec3],
    spreads: wp.array[wp.float32],
    vertices_per_clump: int,
    vertices: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    index = wp.tid()
    clump = index // vertices_per_clump
    offset = offsets[index]
    if spreads.shape[0] != 0:
        spread = spreads[clump]
        thickness = 1.0 / (spread * spread)
        offset = wp.vec3(offset[0] * spread, offset[1] * spread, offset[2] * thickness)
        normal = original_normals[index]
        normals[index] = wp.normalize(wp.vec3(normal[0] / spread, normal[1] / spread, normal[2] / thickness))
    vertices[index] = centers[clump] + offset


def _grain_radii(particle_radii: np.ndarray, grains_per_particle: int) -> np.ndarray:
    """Vary visual grain sizes while preserving each parent's represented volume."""
    # Stable variation avoids equally sized beads without changing frame to frame.
    # Normalize each group in volume, so extra visual grains never inflate snow.
    scale = np.random.default_rng(37).uniform(0.84, 1.16, (particle_radii.size, grains_per_particle))
    scale = scale.astype(np.float32)
    scale /= np.cbrt(np.mean(scale**3, axis=1, keepdims=True))
    radius = particle_radii[:, None] * scale / np.cbrt(grains_per_particle)
    return radius.astype(np.float32).ravel()


class SnowSolver(SolverImplicitMPM):
    """Apply parcel air drag and keep optional visual grains synchronized."""

    def __init__(self, model, config, *, grains_per_particle, grain_advection="particle_affine"):
        if grain_advection not in ("particle_affine", "grid"):
            raise ValueError("grain_advection must be 'particle_affine' or 'grid'.")
        self.grain_advection = grain_advection
        self._grain_projection_has_flags = "particle_flags" in signature(project_grains.func).parameters
        super().__init__(model, config=config, temporary_store=TemporaryStore())
        self._snowfall_drag_indices = None
        self._snowfall_drag_coefficients = None
        self._snowfall_wind = wp.vec3(0.0)
        self.grains = None
        self._previous = None
        self._advect_native_grains = True
        if grains_per_particle:
            state = model.state()
            self.grains = self.sample_render_grains(state, grains_per_particle)
            self._previous = SimpleNamespace(
                particle_q=wp.clone(state.particle_q),
                mpm=SimpleNamespace(particle_transform=wp.clone(state.mpm.particle_transform)),
            )

    def configure_snowfall_drag(
        self,
        particle_indices: np.ndarray,
        *,
        wind: tuple[float, float, float] = (0.1, 0.0, 0.0),
        air_density: float = 1.225,
        drag_coefficient: float = 1.2,
    ) -> None:
        """Bind finite snowfall parcels before the first physics graph capture.

        The projected area is pi*r^2 and mass comes from the physical model.
        A separate exact quadratic-drag substep precedes native MPM, which
        continues to own gravity, stress, material history, and all contacts.
        Ground and snowball particles must not appear in ``particle_indices``.

        The force law is D = 0.5*rho*Cd*A*|v-wind|^2:
        https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/
        """
        indices = np.asarray(particle_indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not indices.size:
            raise ValueError("Snowfall drag requires a nonempty one-dimensional integer particle selection.")
        if (
            np.any(indices < 0)
            or np.any(indices >= self.model.particle_count)
            or np.unique(indices).size != indices.size
        ):
            raise ValueError("Snowfall drag particle indices must be unique and inside the physical model.")
        if not np.isfinite((air_density, drag_coefficient, *wind)).all() or air_density < 0.0 or drag_coefficient < 0.0:
            raise ValueError("Air density and drag coefficient must be finite and nonnegative; wind must be finite.")
        radii = self.model.particle_radius.numpy()[indices]
        masses = self.model.particle_mass.numpy()[indices]
        if (
            not np.isfinite(radii).all()
            or not np.isfinite(masses).all()
            or np.any(radii <= 0.0)
            or np.any(masses <= 0.0)
        ):
            raise ValueError("Snowfall drag requires positive finite particle radii and masses.")
        coefficients = 0.5 * air_density * drag_coefficient * np.pi * radii**2 / masses
        self._snowfall_drag_indices = wp.array(indices, dtype=wp.int32, device=self.model.device)
        self._snowfall_drag_coefficients = wp.array(coefficients, dtype=wp.float32, device=self.model.device)
        self._snowfall_wind = wp.vec3(*wind)

    def step(self, state_in, state_out, control, contacts, dt):
        activity = getattr(self, "_particle_activity", None)
        advection_flags = self.model.particle_flags if activity is None else activity.advect_flags
        if self._snowfall_drag_indices is not None:
            wp.launch(
                _apply_snowfall_drag,
                dim=self._snowfall_drag_indices.size,
                inputs=[
                    self._snowfall_drag_indices,
                    self._snowfall_drag_coefficients,
                    advection_flags,
                    self._snowfall_wind,
                    dt,
                    state_in.particle_qd,
                ],
                device=self.model.device,
            )
        if self.grains is not None:
            wp.copy(self._previous.particle_q, state_in.particle_q)
            wp.copy(self._previous.mpm.particle_transform, state_in.mpm.particle_transform)
        super().step(state_in, state_out, control, contacts, dt)
        if self.grains is not None:
            self.update_particle_frames(self._previous, state_out, dt)
            if not self._advect_native_grains:
                # RTX regenerates fine samples from these current frames only
                # when rendered. Keep frame evolution; skip unused native points.
                return
            if self.grain_advection == "grid":
                self.update_render_grains(self._previous, state_out, self.grains, dt)
            else:
                # Keep each visual sample in the material frame of its physical
                # parent. This omits the grid-based slip in the full grain path;
                # native MPM motion, history and proxy forces remain unchanged.
                wp.launch(
                    transform_grains,
                    dim=self.grains.shape,
                    inputs=[
                        self._previous.particle_q,
                        self._previous.mpm.particle_transform,
                        state_out.particle_q,
                        state_out.mpm.particle_transform,
                        self.grains,
                    ],
                    device=self.model.device,
                )
                projection_inputs = [
                    self._mpm_model.particle_radius,
                    state_out.particle_q,
                    state_out.mpm.particle_transform,
                    self.grains,
                ]
                if self._grain_projection_has_flags:
                    projection_inputs.append(None if activity is None else activity.advect_flags)
                wp.launch(
                    project_grains,
                    dim=self.grains.shape,
                    inputs=projection_inputs,
                    device=self.model.device,
                )

    def reset(self, state, world_mask=None, flags=None):
        super().reset(state, world_mask=world_mask, flags=flags)
        if self.grains is None:
            return
        if flags is not None and not flags & (StateFlags.PARTICLE_Q | StateFlags.PARTICLE_QD):
            return
        samples = self.sample_render_grains(state, self.grains.shape[1])
        if world_mask is None:
            wp.copy(self.grains, samples)
        else:
            wp.launch(
                _reset_grains,
                dim=self.grains.shape,
                inputs=[samples, self.grains, self.model.particle_world, world_mask],
                device=self.model.device,
            )


class SnowMPMSolver(MPMSolver):
    """Construct the native MPM implementation with passive rendering samples."""

    @classmethod
    def build(cls, cfg, model, mode, env_template=None):
        if type(cfg.grains_per_particle) is not int or cfg.grains_per_particle < 0:
            raise ValueError("grains_per_particle must be a nonnegative integer.")
        return SnowSolver(
            model,
            mpm_solver_config(cfg),
            grains_per_particle=cfg.grains_per_particle,
            grain_advection=cfg.grain_advection,
        )


@configclass
class SnowMPMSolverCfg(MPMSolverCfg):
    """Native snow and parcel drag with an independent visual grain budget."""

    class_type: type = SnowMPMSolver
    grains_per_particle: int = 4
    grain_advection: str = "particle_affine"
    """Visual motion: native particle-affine kernels or the full grid/particle path.

    Both modes update every MPM substep. Particle-affine motion preserves each
    grain's parent-local identity but omits additional grid-velocity slip; it is
    a rendering approximation, not a change to the physical MPM transfer scheme.
    """


class SnowGLVisualizer(NewtonGLVisualizer):
    """Publish grains while the native OpenGL frame is active."""

    rendering = None
    _static_rendering = None

    def _update_state(self):
        state = super()._update_state()
        if self.rendering is not None:
            self._viewer.log_points(
                "/snow_grains",
                self.rendering.points,
                radii=self.rendering.radii,
                colors=self.rendering.colors,
            )
            if self._static_rendering is not self.rendering:
                self._viewer.log_points(
                    "/static_snow_grains",
                    self.rendering.static_gl_points,
                    radii=self.rendering.static_gl_radii,
                    colors=self.rendering.static_gl_colors,
                )
                self._static_rendering = self.rendering
        return state


class SnowRTXVisualizer(NewtonRTXVisualizer):
    """Publish grain points to the camera's shared RTX renderer on the GPU."""

    rendering = None
    _promo_render_diagnostics = None

    def render_rgb_array(self):
        """Wait for promo path tracing after publishing camera and geometry once.

        Ordinary preview delegates directly to the maintained visualizer. Promo
        accumulation uses only the native renderer: no geometry callbacks,
        physics steps, or renderer-clock changes occur between samples.
        """
        settings = self.cfg.backend.render_settings
        if self.current_image_view is None or settings.get("omni:rtx:rendermode", (None, None))[1] != "PathTracing":
            return super().render_rgb_array()

        from ovrtx import Device, PrimMode, Semantic

        renderers = list(dict.fromkeys(self._renderers))
        if len(renderers) != 1 or renderers[0]._use_ovstage:
            raise RuntimeError("Promo snow capture requires one legacy OVRTX renderer.")
        renderer = renderers[0]
        step = self._sim.get_physics_step_count()
        material_writer = renderer._visual_material_writer_ref
        direct_publication = (
            self._runtime_headless
            and self._promo_render_diagnostics is not None
            and not self._sim.is_rendering
            and not renderer._needs_transform_initialization
            and (material_writer is None or material_writer() is None)
        )
        preparation_started = perf_counter()
        if direct_publication:
            self._sim.forward()
            if self.supports_markers():
                self._sim.vis_marker_registry.dispatch_callbacks()
            # The camera can be attached to a moving prim. Prepare its camera
            # pose without reading the sensor output, which would submit an
            # extra rendered frame that is discarded after the native reset.
            camera = self.current_image_view.camera
            camera._prepare_camera(camera._ALL_ENV_MASK)
            self._sim.render_context.update_scene_state(step)
        else:
            super().render_rgb_array()
        preparation_wall_seconds = perf_counter() - preparation_started
        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("Pending promo snow renders failed", errors)
        if len(renderer._camera_render_data) != 1:
            raise RuntimeError("Promo snow capture requires one camera render product.")
        product = renderer._camera_render_data[0].render_product_path
        native = renderer.backend.renderer
        native.write_attribute(
            [product],
            "omni:rtx:rendermode",
            ["PathTracing"],
            semantic=Semantic.TOKEN_STRING,
            prim_mode=PrimMode.MUST_EXIST,
        )
        # Start a fresh renderer accumulation at the current simulation time.
        # This does not reset the simulation, transforms or particle histories.
        native.reset(time=step * self._sim.cfg.dt)
        started = perf_counter()
        progression = []
        for _ in range(8):
            # The output owns native image handles and must outlive the mapped
            # frame. Keep it alive until pixels have been copied to NumPy.
            output = native.step(render_products={product}, delta_time=0.0)
            frames = output[product].frames
            if frames:
                frame = frames[-1]
                progression.append(int(frame.progression))
                if frame.converged:
                    colors = [
                        value
                        for path, value in frame.render_vars.items()
                        if getattr(value, "source_name", None) == "LdrColor" or path.endswith("/LdrColor")
                    ]
                    if len(colors) != 1:
                        raise RuntimeError("Promo snow capture requires one native LdrColor output.")
                    with colors[0].map(device=Device.CPU) as mapped:
                        pixels = np.from_dlpack(mapped).copy().squeeze()
                    if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4) or pixels.dtype != np.uint8:
                        raise RuntimeError(f"Unexpected promo color shape/dtype: {pixels.shape}, {pixels.dtype}.")
                    self._promo_render_diagnostics = {
                        "converged": True,
                        "progression": progression,
                        "preparation_wall_seconds": preparation_wall_seconds,
                        "native_accumulation_wall_seconds": perf_counter() - started,
                        "direct_scene_publication": direct_publication,
                        "additional_physics_steps": 0,
                    }
                    return pixels[..., :3].copy()
            if perf_counter() - started >= 60.0:
                break
        self._promo_render_diagnostics = {
            "converged": False,
            "progression": progression,
            "preparation_wall_seconds": preparation_wall_seconds,
            "native_accumulation_wall_seconds": perf_counter() - started,
            "direct_scene_publication": direct_publication,
            "additional_physics_steps": 0,
        }
        raise RuntimeError(f"Promo snow path tracing did not converge within its bounded capture: {progression}.")

    def initialize(self, sim, *, cameras):
        if self._is_initialized:
            return
        super().initialize(sim, cameras=cameras)
        self._grain_queries = {}
        self._grain_width_versions = {}
        self._native_grain_capacity = 0
        self._native_grain_revision = -1
        self._native_grain_points = None
        self._native_grain_widths = None
        self._clump_meshes = {}
        for renderer in self._renderers:
            renderer.geometry_callbacks[self] = self._update_grains

    def _prepare_native_grains(self, points, widths, logical_count: int) -> None:
        """Stage positive-width native slots once per shared grain revision.

        The caller has drained renderer reads before changing the shared
        revision. Grow by whole tiles and retain capacity on shrink;
        the original logical cloud, physical particles and widths stay intact.
        """
        if points.size != widths.size or not 0 <= logical_count <= points.size:
            raise ValueError("Logical snow grain count must fit matching published point and width buffers.")
        tile_size = self.rendering.rtx_grain_tile_size
        capacity = min(
            points.size,
            max(
                tile_size,
                (logical_count + tile_size - 1) // tile_size * tile_size,
            ),
        )
        if capacity > self._native_grain_capacity:
            self._native_grain_points = wp.empty(capacity, dtype=wp.vec3, device=points.device)
            self._native_grain_widths = wp.empty(capacity, dtype=float, device=points.device)
            self._native_grain_capacity = capacity
            self._native_grain_revision = -1
        if self._native_grain_capacity == 0 or self._native_grain_revision == self.rendering._width_revision:
            return
        wp.launch(
            _stage_native_grains,
            dim=self._native_grain_capacity,
            inputs=[points, widths, logical_count, self._native_grain_points, self._native_grain_widths],
            device=points.device,
        )
        self._native_grain_revision = self.rendering._width_revision

    def _grain_chunk_root(self, index: int | str | None) -> str:
        if isinstance(index, int):
            chunk = f"Chunk_{index:03d}"
        else:
            chunk = "Railway" if index is None else index
        return f"/ChristmasSnow_{id(self)}/{chunk}"

    def _prepare_clumps(self, role, centers: wp.array, diameters: wp.array, spreads: wp.array):
        """Place the fixed particle meshes, shaping packed railway powder."""
        mesh = self._clump_meshes.get(role)
        if mesh is None:
            from _christmas_railway_snow_geometry import railway_clump_layout

            offsets, normals, faces = railway_clump_layout(diameters.numpy(), profile=self.rendering.clump_style)
            device_offsets = wp.array(offsets.reshape(-1, 3), dtype=wp.vec3, device=centers.device)
            device_normals = wp.array(
                normals[: len(normals) if spreads.size else 0], dtype=wp.vec3, device=centers.device
            )
            mesh = SimpleNamespace(
                vertices=wp.empty_like(device_offsets),
                offsets=device_offsets,
                normals=normals,
                original_normals=device_normals,
                display_normals=wp.empty_like(device_normals),
                faces=faces,
                vertices_per_clump=offsets.shape[1],
                revision=-1,
            )
            self._clump_meshes[role] = mesh
        if mesh.revision != self.rendering._width_revision:
            wp.launch(
                _place_clump_vertices,
                dim=mesh.vertices.size,
                inputs=[
                    centers,
                    mesh.offsets,
                    mesh.original_normals,
                    spreads,
                    mesh.vertices_per_clump,
                    mesh.vertices,
                    mesh.display_normals,
                ],
                device=centers.device,
            )
            mesh.revision = self.rendering._width_revision
        return mesh

    def _add_grain_chunk(self, renderer, index, points, widths, *, include_surroundings: bool = False):
        """Import one persistent native snow prim."""
        import ovstage

        from pxr import Usd, UsdGeom, UsdShade

        root = self._grain_chunk_root(index)
        surface = self.rendering.ground_surface if index == "Surface" else None
        path = f"{root}/Mesh" if surface is not None else f"{root}/Grains"
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Snow").GetPrim())
        material = (
            create_resting_snow_material(stage, "/Snow/Material")
            if surface is not None and surface.uses_powder_texture
            else create_snow_material(stage, "/Snow/Material")
        )
        clumps = self._clump_meshes.get(index)
        if surface is not None:
            surface.author(stage, "/Snow/Mesh", material)
        elif clumps is not None:
            from _christmas_railway_snow_geometry import author_railway_snow

            normals = clumps.display_normals.numpy() if clumps.display_normals.size else clumps.normals
            author_railway_snow(stage, "/Snow/Grains", points.numpy(), normals, clumps.faces, material)
        else:
            grains = UsdGeom.Points.Define(stage, "/Snow/Grains")
            grains.CreatePointsAttr(points.numpy())
            grains.CreateWidthsAttr(widths.numpy())
            grains.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            grains.CreateVisibilityAttr(UsdGeom.Tokens.inherited)
            grains.CreateDisplayColorAttr([SNOW_COLOR])
            UsdShade.MaterialBindingAPI.Apply(grains.GetPrim()).Bind(material)
        if include_surroundings:
            surrounding = UsdGeom.Points.Define(stage, "/Snow/SurroundingGrains")
            surrounding.CreatePointsAttr(self.rendering.static_points)
            surrounding.CreateWidthsAttr(self.rendering.static_widths)
            surrounding.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            surrounding.CreateDisplayColorAttr([SNOW_COLOR])
            UsdShade.MaterialBindingAPI.Apply(surrounding.GetPrim()).Bind(material)
        # Binary USD bounds serialization cost. The reference is removed before
        # its temporary directory when renderer resources close, including errors.
        directory = renderer.geometry_resources.enter_context(TemporaryDirectory(prefix="isaaclab-snow-"))
        usd_path = str(Path(directory) / "snow.usdc")
        stage.GetRootLayer().Export(usd_path)
        if renderer._use_ovstage:
            reference = ovstage.population.add_usd_reference(renderer.scene.stage, usd_path, root)
            renderer.geometry_resources.callback(renderer._remove_usd_reference, reference)
            ovstage.population.apply_usd_changes(renderer.scene.stage, ordinal=renderer.scene.ordinal)
            query = (
                None if surface is not None else renderer.geometry_resources.enter_context(renderer.scene.query([path]))
            )
        else:
            reference = renderer.backend.renderer.add_usd_reference(usd_path, root)
            renderer.geometry_resources.callback(renderer.backend.renderer.remove_usd, reference)
            query = None
        self._grain_queries[renderer][index] = query
        self._grain_width_versions[renderer][index] = -1

    def _write_grain_vectors(self, renderer, index, values, attribute="points") -> None:
        """Update positions or vertex normals in an existing native snow prim."""
        import ovstage
        from isaaclab_ov.stage import OVSTAGE_POINT_DTYPE
        from ovrtx import DataAccess, PrimMode

        stream = wp.get_stream(values.device).cuda_stream or 1
        if renderer._use_ovstage:
            semantic = ovstage.AttributeSemantic.POINT if attribute == "points" else ovstage.AttributeSemantic.NORMAL
            renderer.scene.stage.write_attribute(
                self._grain_queries[renderer][index],
                attribute,
                ordinal=renderer.scene.ordinal,
                tensors=[ovstage.make_dltensor(values, dtype=OVSTAGE_POINT_DTYPE)],
                is_array=True,
                semantic=semantic,
                cuda_stream=stream,
            ).wait()
        else:
            renderer.backend.renderer.write_array_attribute(
                [f"{self._grain_chunk_root(index)}/Grains"],
                attribute,
                [values],
                prim_mode=PrimMode.MUST_EXIST,
                data_access=DataAccess.ASYNC,
                cuda_stream=stream,
            )

    def _update_grains(self, renderer):
        if self.rendering is None:
            return
        import ovstage
        from isaaclab_ov.stage import _handle_raw_id
        from ovrtx import DataAccess, PrimMode, Semantic

        errors = renderer.drain_pending_renders()
        if errors:
            raise ExceptionGroup("RTX renders failed before snow geometry update", errors)
        self.rendering.prepare_particles(self._sim.get_physics_step_count())
        self._prepare_native_grains(
            self.rendering.rtx_published_points,
            self.rendering.rtx_published_widths,
            self.rendering.rtx_points.size,
        )
        if renderer not in self._grain_queries:
            self._grain_queries[renderer] = {}
            self._grain_width_versions[renderer] = {}
            renderer.geometry_resources.callback(self._grain_queries.pop, renderer, None)
            renderer.geometry_resources.callback(self._grain_width_versions.pop, renderer, None)

        surface = self.rendering.ground_surface
        if surface is not None:
            if "Surface" not in self._grain_queries[renderer]:
                self._add_grain_chunk(renderer, "Surface", None, None)
            surface.publish(renderer, f"{self._grain_chunk_root('Surface')}/Mesh")

        fine = self.rendering._fine_grains
        if fine is not None:
            include_surroundings = self._native_grain_capacity == 0
            walking_spreads = fine.railway_spreads[:0] if fine.railway_spreads.size else fine.railway_spreads
            for role, centers, diameters, spreads in (
                (None, fine.railway_points, fine.railway_widths, fine.railway_spreads),
                ("Walking", fine.walking_clump_points, fine.walking_clump_widths, walking_spreads),
            ):
                if not centers.size:
                    continue
                mesh = self._prepare_clumps(role, centers, diameters, spreads)
                if role not in self._grain_queries[renderer]:
                    self._add_grain_chunk(
                        renderer, role, mesh.vertices, None, include_surroundings=include_surroundings
                    )
                else:
                    self._write_grain_vectors(renderer, role, mesh.vertices)
                    if mesh.display_normals.size:
                        self._write_grain_vectors(renderer, role, mesh.display_normals, "normals")
                include_surroundings = False
        if self._native_grain_capacity == 0:
            return
        points, widths = self._native_grain_points, self._native_grain_widths
        chunk_size = self.rendering.rtx_grain_tile_size
        # Every imported native slot has a positive width. Retained capacity
        # holds parked spheres rather than zero-width, permanently lost slots.
        count = (self._native_grain_capacity + chunk_size - 1) // chunk_size
        stream = wp.get_stream(points.device).cuda_stream or 1
        for index in range(count):
            start = index * chunk_size
            stop = min(start + chunk_size, points.size)
            chunk_points, chunk_widths = points[start:stop], widths[start:stop]
            if index not in self._grain_queries[renderer]:
                self._add_grain_chunk(renderer, index, chunk_points, chunk_widths, include_surroundings=index == 0)
            path = f"{self._grain_chunk_root(index)}/Grains"
            if self._grain_width_versions[renderer][index] != self.rendering._width_revision:
                if renderer._use_ovstage:
                    renderer.scene.stage.write_attribute(
                        self._grain_queries[renderer][index],
                        "widths",
                        ordinal=renderer.scene.ordinal,
                        tensors=[chunk_widths],
                        is_array=True,
                        semantic=ovstage.AttributeSemantic.NONE,
                        cuda_stream=stream,
                    ).wait()
                else:
                    renderer.backend.renderer.write_array_attribute(
                        [path],
                        "widths",
                        [chunk_widths],
                        prim_mode=PrimMode.MUST_EXIST,
                        data_access=DataAccess.ASYNC,
                        cuda_stream=stream,
                    )
                # Hide completely parked chunks while retaining their native
                # primitive slots for a later wake or growth of the cloud.
                token = "inherited" if start < self.rendering.rtx_points.size else "invisible"
                if renderer._use_ovstage:
                    renderer.scene.stage.write_attribute(
                        self._grain_queries[renderer][index],
                        "visibility",
                        ordinal=renderer.scene.ordinal,
                        tensors=np.array([_handle_raw_id(renderer.scene.paths.intern_token(token))], dtype=np.uint64),
                        is_array=False,
                        semantic=ovstage.AttributeSemantic.TOKEN_ID,
                    ).wait()
                else:
                    renderer.backend.renderer.write_attribute(
                        [path], "visibility", [token], semantic=Semantic.TOKEN_STRING, prim_mode=PrimMode.MUST_EXIST
                    )
                self._grain_width_versions[renderer][index] = self.rendering._width_revision
            self._write_grain_vectors(renderer, index, chunk_points)


class SnowGrainRendering:
    """Attach live grains and a once-authored exterior visual blanket.

    Optional walking clump bounds select original walking veneer parcels in
    world space. Their meshes continue to follow the parcels as the snow moves.
    Ground reconstruction replaces the RTX terrain grains with a density
    isosurface with loose grains from uncovered, dislodged parcels. The
    plough's snow parcels keep their individual clumps.
    """

    def __init__(
        self,
        sim,
        *,
        static_snow: bool = True,
        seed_target_radius: float | None = 0.0005,
        walking_blend_width: float = 0.35,
        hill_blend_width: float = 0.5,
        grain_radius_scale: float = 1.0,
        max_grains: int = 134_217_728,
        walking_clump_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        clump_style: str = "rounded",
        reconstruct_ground: bool = False,
    ):
        self.clump_style = clump_style
        solvers = [
            solver
            for solver in implicit_mpm_solvers(sim.backend_manager.backend.solver)
            if isinstance(solver, SnowSolver)
        ]
        if len(solvers) != 1:
            raise ValueError("Snow rendering requires exactly one SnowSolver.")
        self.solver = solvers[0]
        if self.solver.grains is None:
            raise ValueError("Snow grain rendering requires grains_per_particle greater than zero.")
        self.points = self.solver.grains.flatten()
        factor = self.solver.grains.shape[1]
        radius = _grain_radii(self.solver.model.particle_radius.numpy(), factor)
        self.radii = wp.array(radius, dtype=float, device=self.points.device)
        self.widths = wp.array(2.0 * radius, dtype=float, device=self.points.device)
        self.colors = wp.full(self.points.size, wp.vec3(SNOW_COLOR), dtype=wp.vec3, device=self.points.device)
        self.visualizers = [v for v in sim.visualizers if isinstance(v, (SnowGLVisualizer, SnowRTXVisualizer))]
        if not self.visualizers:
            raise ValueError("Select SnowGLVisualizer or SnowRTXVisualizer when enabling rendering grains.")
        from _christmas_festival import TRAIN_POWDER_PRIM
        from _christmas_static_grains import sample_static_snow_grains

        from isaaclab.sim.utils.stage import get_current_stage

        backend = sim.backend_manager.backend
        self._backend = backend
        particle_ranges = [(path.split("/"), bounds) for path, bounds in backend.particle_ranges.items()]
        terrain_ranges = []
        train_ranges = []
        for tokens, bounds in particle_ranges:
            if TRAIN_POWDER_PRIM in tokens:
                train_ranges.append(bounds)
            elif any(token == "SnowBase" or token.startswith(("SnowCarpet", "SnowHill")) for token in tokens):
                terrain_ranges.append(bounds)
        if not terrain_ranges and (static_snow or reconstruct_ground):
            raise ValueError("Static snow rendering requires the physical bed and hill particle ranges.")
        positions = backend.state_0.particle_q.numpy()
        if static_snow:
            radii = backend.model.particle_radius.numpy()
            physical_ranges = terrain_ranges + train_ranges
            physical_points = np.concatenate([positions[start : start + count] for start, count in physical_ranges])
            physical_radii = np.concatenate([radii[start : start + count] for start, count in physical_ranges])
        if static_snow and not reconstruct_ground:
            self.static_points, self.static_widths, self._static_diagnostics = sample_static_snow_grains(
                get_current_stage(),
                physical_points,
                physical_radii,
                voxel_size=self.solver.voxel_size,
                grains_per_particle=factor,
                radius_scale=0.35 if any(isinstance(v, SnowRTXVisualizer) for v in self.visualizers) else 1.0,
            )
        else:
            self.static_points = np.empty((0, 3), dtype=np.float32)
            self.static_widths = np.empty(0, dtype=np.float32)
            self._static_diagnostics = {
                "enabled": False,
                "reason": "Shared static snow meshes" if reconstruct_ground else "Physical snow only",
            }
        if any(isinstance(visualizer, SnowGLVisualizer) for visualizer in self.visualizers):
            if static_snow:
                gl_points, gl_widths, _ = sample_static_snow_grains(
                    get_current_stage(),
                    physical_points,
                    physical_radii,
                    voxel_size=self.solver.voxel_size,
                    grains_per_particle=factor,
                    radius_scale=1.0,
                )
            else:
                gl_points, gl_widths = self.static_points, self.static_widths
            self.static_gl_points = wp.array(gl_points, dtype=wp.vec3, device=self.points.device)
            self.static_gl_radii = wp.array(gl_widths / 2.0, dtype=float, device=self.points.device)
            self.static_gl_colors = wp.full(
                len(gl_points), wp.vec3(SNOW_COLOR), dtype=wp.vec3, device=self.points.device
            )
        renderers = tuple(
            dict.fromkeys(
                renderer
                for visualizer in self.visualizers
                if isinstance(visualizer, SnowRTXVisualizer)
                for renderer in visualizer._renderers
            )
        )
        self._renderers = renderers
        self._rtx_widths = wp.clone(self.widths)
        self.ground_surface = None
        self._fine_grains = None
        if renderers and self.solver.grain_advection == "particle_affine":
            from _christmas_sparse_grains import FineSnowGrains

            # Reserve headroom for later powder wakes and snowfall. Generate
            # only requested grains; publish fixed batches with unused slots hidden.
            hill_mask = np.zeros(self.solver.model.particle_count, dtype=np.int32)
            seed_mask = np.zeros_like(hill_mask)
            detail_mask = np.zeros_like(hill_mask)
            walking_mask = np.zeros_like(hill_mask)
            train_mask = np.zeros_like(hill_mask)
            snowfall_mask = np.zeros_like(hill_mask)
            if self.solver.model.particle_count != backend.model.particle_count:
                raise ValueError("Hill grain roles require the demo's complete original particle layout.")
            for tokens, (start, count) in particle_ranges:
                if TRAIN_POWDER_PRIM in tokens:
                    train_mask[start : start + count] = 1
                    continue
                if any(token.startswith("SnowHill") for token in tokens):
                    hill_mask[start : start + count] = 1
                if any(token.startswith("Snowball_") for token in tokens):
                    seed_mask[start : start + count] = 1
                if "Snowfall" in tokens:
                    snowfall_mask[start : start + count] = 1
                if any(token.startswith("SnowCarpet") for token in tokens):
                    detail_mask[start : start + count] = 1
                if any(token == "SnowBase" or token.startswith("SnowCarpet") for token in tokens):
                    walking_mask[start : start + count] = 1
            surface_mask = None
            if reconstruct_ground:
                from _christmas_ground_surface import SnowGroundSurface

                self.ground_surface = SnowGroundSurface(sim, self.solver, terrain_ranges, renderers, positions)
                surface_mask = np.zeros_like(walking_mask, dtype=bool)
                for start, count in terrain_ranges:
                    surface_mask[start : start + count] = True
            walking_clump_mask = None
            if walking_clump_bounds is not None:
                bounds = np.asarray(walking_clump_bounds, dtype=float)
                if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
                    raise ValueError("Walking clump bounds require finite, ordered world-space XYZ corners.")
                walking_clump_mask = (detail_mask != 0) & ((bounds[0] <= positions) & (positions <= bounds[1])).all(
                    axis=1
                )
            self._fine_grains = FineSnowGrains(
                self.solver,
                max_grains=max_grains,
                target_radius=0.00075 * grain_radius_scale,
                hill_mask=hill_mask,
                detail_mask=detail_mask,
                detail_target_radius=0.0005 * grain_radius_scale,
                seed_mask=seed_mask,
                seed_target_radius=(
                    seed_target_radius * grain_radius_scale
                    if seed_target_radius is not None and np.any(seed_mask)
                    else None
                ),
                shape_mode="compact_hill" if np.any(hill_mask) else "cube",
                walking_mask=walking_mask,
                walking_blend_width=walking_blend_width,
                hill_blend_width=hill_blend_width,
                train_mask=train_mask,
                walking_clump_mask=walking_clump_mask,
                surface_mask=surface_mask,
                snowfall_mask=snowfall_mask,
                spread_railway_clumps=clump_style == "powder",
            )
            if not any(isinstance(v, SnowGLVisualizer) for v in self.visualizers):
                self.solver._advect_native_grains = False
        self._width_state = None
        self._width_revision = 0
        # The surface retains most terrain geometry. Stage only a small
        # native tile for flakes and loose grains despite the larger pool.
        self.rtx_grain_tile_size = _RTX_SURFACE_GRAIN_TILE_SIZE if self.ground_surface else _RTX_GRAIN_TILE_SIZE
        for visualizer in self.visualizers:
            visualizer.rendering = self

    @property
    def rtx_points(self) -> wp.array:
        """Keep full native samples for GL and use fine sparse samples for RTX."""
        return self.points if self._fine_grains is None else self._fine_grains.points

    @property
    def rtx_widths(self) -> wp.array:
        """Keep GL grain sizes intact while RTX uses finer particle samples."""
        return self._rtx_widths if self._fine_grains is None else self._fine_grains.widths

    @property
    def rtx_published_points(self) -> wp.array:
        """Return initialized point capacity matching the published widths."""
        return self.points if self._fine_grains is None else self._fine_grains.published_points

    @property
    def rtx_published_widths(self) -> wp.array:
        """Keep native width capacity stable as the compact point count changes.

        Native Points processing may reorder attribute writes. A fixed width
        buffer always covers the point prefix, including during growth.
        """
        return self._rtx_widths if self._fine_grains is None else self._fine_grains.published_widths

    def prepare_particles(self, physics_step):
        """Generate passive RTX particles once per rendered physical state."""
        if physics_step != self._width_state:
            for renderer in self._renderers:
                errors = renderer.drain_pending_renders()
                if errors:
                    raise ExceptionGroup("RTX renders failed before shared snow particle update", errors)
            loose_grain_parents = None
            if self.ground_surface is not None:
                self.ground_surface.prepare(physics_step)
                loose_grain_parents = self.ground_surface.loose_grain_parents
            if self._fine_grains is not None:
                current = self._backend.solver.entry_state("snow", phase="current")
                self._fine_grains.prepare(current, physics_step, loose_grain_parents)
            self._width_state = physics_step
            self._width_revision += 1

    def set_shape_mode(self, mode: str) -> None:
        """Invalidate passive RTX grains for a same-state hill-shape comparison.

        Pending renderer reads are drained by ``prepare_particles`` before
        regenerated data overwrites the shared buffers. GL and native grain
        advection are unchanged.
        """
        if self._fine_grains is None:
            raise RuntimeError("Hill shape comparison requires particle-affine fine RTX grains.")
        self._fine_grains.set_shape_mode(mode)
        self._width_state = None

    def set_walking_blend(self, width: float) -> None:
        """Set paired world-XY grain jitter in parent-radius units for walking snow.

        The next ``prepare_particles`` drains pending readers before replacing
        the shared buffers. Physical snow and each rendered grain's Z remain
        unchanged; a value of zero restores the baseline samples.
        """
        if self._fine_grains is None:
            raise RuntimeError("Walking grain blending requires particle-affine fine RTX grains.")
        self._fine_grains.set_walking_blend(width)
        self._width_state = None

    def set_hill_blend(self, width: float) -> None:
        """Set hill-only paired XYZ jitter, draining readers before regeneration.

        This changes passive hill grain positions within a bounded radius;
        physical state, grain counts and widths are unchanged.
        """
        if self._fine_grains is None:
            raise RuntimeError("Hill grain blending requires particle-affine fine RTX grains.")
        self._fine_grains.set_hill_blend(width)
        self._width_state = None

    def diagnostics(self) -> dict:
        """Report visual counts; the optional dense-count diagnostic reads one GPU scalar."""
        surface = None if self.ground_surface is None else self.ground_surface.diagnostics()
        return {
            "representation": "MPM ground isosurface" if surface is not None else "Particle-only snow",
            "surface_extractions": 0 if surface is None else surface["extractions"],
            "ground_surface": surface,
            "live_grains": self.points.size,
            "clump_style": self.clump_style,
            "fine_sparse_grains": None if self._fine_grains is None else self._fine_grains.diagnostics(),
            "static_visual_snow": dict(self._static_diagnostics),
            "native_grains_advected_each_substep": self.solver._advect_native_grains,
        }

    def close(self):
        """Detach references before closing the simulation-owned renderers."""
        for visualizer in self.visualizers:
            visualizer.rendering = None
            if isinstance(visualizer, SnowGLVisualizer):
                visualizer._static_rendering = None
            if isinstance(visualizer, SnowRTXVisualizer):
                for renderer in visualizer._renderers:
                    renderer.geometry_callbacks.pop(visualizer, None)


@wp.kernel
def _apply_snowfall_drag(
    particle_indices: wp.array[wp.int32],
    coefficients: wp.array[wp.float32],
    particle_flags: wp.array[wp.int32],
    wind: wp.vec3,
    dt: float,
    velocities: wp.array[wp.vec3],
):
    selected = wp.tid()
    particle = particle_indices[selected]
    if particle_flags[particle] & ParticleFlags.ACTIVE:
        relative = velocities[particle] - wind
        velocities[particle] = wind + relative / (1.0 + coefficients[selected] * wp.length(relative) * dt)


@wp.kernel
def _reset_grains(
    samples: wp.array2d[wp.vec3],
    grains: wp.array2d[wp.vec3],
    particle_world: wp.array[int],
    world_mask: wp.array[wp.bool],
):
    i, j = wp.tid()
    world = particle_world[i]
    if world < 0 or world_mask[world]:
        grains[i, j] = samples[i, j]
