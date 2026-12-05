# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rasterize live shaping particles directly from Newton into the archived terrain observation."""

import torch
import warp as wp


@wp.kernel(enable_backward=False)
def raster_live(
    pos: wp.array(dtype=wp.vec3),
    offsets: wp.array(dtype=wp.int32),
    mapping: wp.array(dtype=wp.int32),
    flags: wp.array(dtype=wp.int32),
    origins: wp.array(dtype=wp.vec3),
    raster: wp.array4d(dtype=float),
    spills: wp.array(dtype=wp.int32),
    invalid: wp.array(dtype=wp.int32),
    lower: wp.vec2,
    size: wp.vec2,
    floor: float,
    ceiling: float,
    radius: float,
    escape: wp.vec2,
):
    world, slot = wp.tid()
    idx = offsets[world] + slot
    if flags[mapping[idx]] == 0:
        return
    p = pos[idx] - origins[world]
    x, y, z = p[0], p[1], p[2]
    if not wp.isfinite(p):
        wp.atomic_max(invalid, world, 1)
        return
    if wp.abs(x) > escape[0] or wp.abs(y) > escape[1] or z < -0.30 or z > 0.80:
        wp.atomic_max(invalid, world, 1)
    rows, cols = raster.shape[2], raster.shape[3]
    ix = int(wp.floor((x - lower[0]) * float(cols) / size[0]))
    iy = int(wp.floor((y - lower[1]) * float(rows) / size[1]))
    inside = ix >= 0 and ix < cols and iy >= 0 and iy < rows
    if not inside:
        wp.atomic_add(spills, world, 1)
    layer = int(not (inside and z < ceiling))
    height = wp.max(z + radius - floor, 0.0)
    wp.atomic_max(raster, world, layer, wp.clamp(iy, 0, rows - 1), wp.clamp(ix, 0, cols - 1), height)


def install_surface(env, far, far_spill, particle_flags=None):
    """Replace the hot/cold two-pass observation with a single live-raster pass.

    The bound arrays are stable through solver graph replay. Look up current parent state on each call
    because Newton can swap its two state buffers. Inactive parking coordinates have no physical mass.
    """
    if far.shape != env._depth_layers.shape or far_spill.shape != (env.num_envs,):
        raise ValueError("Expected shaping terrain and a cold clearance/surface raster and spill count for each world.")
    if particle_flags is None:
        particle_flags = env._mpm._mpm_model.particle_flags
    mapping = env._coupled._entries["media"].particle_global_to_local
    lower = wp.vec2(env._bed_x[0], env._bed_y[0])
    size = wp.vec2(env._bed_x[1] - env._bed_x[0], env._bed_y[1] - env._bed_y[0])
    escape = wp.vec2(env._escape_x, env._escape_y)
    radius = float(env._particle_radius)
    origins = wp.from_torch(env.scene.env_origins, dtype=wp.vec3)
    depth_layers = env._depth_layers
    raster = wp.from_torch(depth_layers)
    invalid = torch.empty(env.num_envs, dtype=torch.int32, device=env.device)
    spill_counts = torch.empty_like(invalid)
    particle_inputs = [env.media._particle_offsets, mapping, particle_flags, origins]
    surface_inputs = [
        wp.from_torch(spill_counts),
        wp.from_torch(invalid),
        lower,
        size,
        env._bed_floor_z,
        env._sand_top_z + 0.05,
        radius,
        escape,
    ]
    worlds, _, rows, cols = far.shape
    map_only = getattr(env, "_map_only", False)

    def update():
        nonlocal depth_layers, raster
        # Installing staged goals replaces the depth buffers after the initial flat-bed reset.
        if depth_layers is not env._depth_layers:
            depth_layers = env._depth_layers
            raster = wp.from_torch(depth_layers)
        depth_layers.copy_(far)
        invalid.zero_()
        spill_counts.zero_()
        wp.launch(
            raster_live,
            dim=(worlds, env.media.particles_per_object),
            inputs=[env._backend.state_0.particle_q, *particle_inputs, raster, *surface_inputs],
            device=env.device,
            stream=wp.stream_from_torch(torch.cuda.current_stream(env.device)),
        )
        heights = depth_layers[:, 0].reshape(worlds, rows // 2, 2, cols // 2, 2).mean(dim=(2, 4))
        motion = (heights - env.surface).abs()
        env.surface.copy_(heights)
        env._outside_bed_mass.copy_((spill_counts + far_spill) * env._grain_mass)
        env._invalid.copy_(invalid)
        if map_only:
            env._shape_surface_motion.copy_(motion.amax((1, 2)))
            return
        env._shape_surface_motion.copy_((motion[:, None] * env._region_weights[:, :2]).sum((2, 3)).amax(1))
        error = (heights - env.goal_surface).abs()
        if env._pattern_library is not None:
            prior = (error[:, None, None] * env._prior_weights).sum((-2, -1))
            env._retained_match.copy_((prior <= env._prior_tolerance).all((1, 2)))
        errors = error[:, None] * env._region_weights
        env._region_errors.copy_(errors.sum((2, 3)))
        env._pair_match.copy_((env._half_stroke_errors(errors) <= 0.5 * env._pair_initial_error).all((1, 2)))
        env.surface_error.copy_(env._region_errors @ env._region_coefficients)

    env._update_surface = update
