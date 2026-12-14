# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CUDA-resident height/count archives with bounded Newton particles and stable overlap slots."""

import math
from functools import wraps

import newton
import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import reset_mpm_solver_state
from isaaclab_newton.sim.spawners.mpm.mpm import _grid_parameters

from . import device_tiles as d
from .gpu_surface import install_surface
from .substrate import ORIGIN, STRIDE, TILE, Substrate, _summary, resting_positions


@wp.kernel(enable_backward=False)
def _anchor(
    lock: wp.array(dtype=wp.int32),
    anchor: wp.array(dtype=wp.vec3),
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    grad: wp.array(dtype=wp.mat33),
):
    i = wp.tid()
    if lock[i] != 0:
        q[i] = anchor[i]
        v[i] = wp.vec3(0.0)
        grad[i] = wp.mat33(0.0)


def _bind(state):
    result = d.State()
    result.q = state.particle_q
    result.v = state.particle_qd
    result.elastic = state.mpm.particle_elastic_strain
    result.transform = state.mpm.particle_transform
    result.grad = state.mpm.particle_qd_grad
    result.stress = state.mpm.particle_stress
    result.jp = state.mpm.particle_Jp
    return result


def _source(base, device, *, initial_xy, side, radius, floor, sand_top, capacity):
    """Index one canonical reference state shared across all trays using this reset row."""
    nt = int(d.NT)
    sizes = np.zeros(nt, dtype=np.int32)
    summary_sizes = np.zeros_like(sizes)
    spills = np.zeros_like(sizes)
    counts = np.zeros(4 * nt, dtype=np.int32)
    tops = np.full(4 * nt, -1e20, dtype=np.float32)
    records, pixels, heights = [], [], []
    island = np.zeros((int(d.NX), int(d.NY)), dtype=np.int32)
    exact = np.ones_like(island, dtype=bool)
    if initial_xy is not None:
        center = np.floor((np.asarray(initial_xy) - ORIGIN) / TILE).astype(int) - [int(d.X0), int(d.Y0)]
        x, y = np.ogrid[: int(d.NX), : int(d.NY)]
        low = center - side // 2
        exact = (x >= low[0]) & (x < low[0] + side) & (y >= low[1]) & (y < low[1] + side)
    # Keep elevated material and fast-moving grains live even when the snapshot contains
    # a detached island. Retain the whole neighboring tile ring needed for the next MPM solve.
    for key, rows in base.tiles.items():
        cells = np.floor((rows[:, :2] - ORIGIN) / 0.006).astype(np.int32)
        column = (cells[:, 0] & 1) + 2 * (cells[:, 1] & 1)
        order = np.lexsort((rows[:, 2], column))
        z = rows[order, 2]
        change = np.r_[True, np.diff(column[order]) != 0]
        below = np.where(change, floor + radius, np.r_[0, z[:-1]])
        # A slow grain at its trajectory apex still needs exact live state. A large gap
        # either above the floor or between neighbors disqualifies the whole tile from compression.
        detached = np.any(z - below > 0.012)
        if detached or np.any(np.sum(rows[:, 3:6] ** 2, axis=1) > 0.01**2) or np.any(z > sand_top + 2 * 0.006):
            i = key // STRIDE - 4096 - int(d.X0)
            j = key % STRIDE - 4096 - int(d.Y0)
            if not 0 < i < int(d.NX) - 1 or not 0 < j < int(d.NY) - 1:
                raise ValueError("A moving reset island touches the outer archive boundary.")
            region = island[i - 1 : i + 2, j - 1 : j + 2]
            np.maximum(region, 1, out=region)
            island[i, j] = 2
    exact |= island != 0
    for key, rows in sorted(base.tiles.items()):
        x = key // STRIDE - 4096 - int(d.X0)
        y = key % STRIDE - 4096 - int(d.Y0)
        if not 0 <= x < int(d.NX) or not 0 <= y < int(d.NY):
            raise ValueError("The reset state includes particles outside the cold atlas.")
        t = x * int(d.NY) + y
        if exact[x, y]:
            sizes[t] = len(rows)
            records.append(rows)
        pos = rows[:, :3]
        cell = np.floor((pos[:, :2] - ORIGIN) / 0.006).astype(np.int32)
        col = 4 * t + (cell[:, 0] & 1) + 2 * (cell[:, 1] & 1)
        counts[4 * t : 4 * t + 4] = np.bincount(col - 4 * t, minlength=4)
        np.maximum.at(tops, col, pos[:, 2])
        if exact[x, y]:
            ids, vals, spills[t] = base.summaries[key]
        else:
            ids, vals, spills[t] = _summary(
                resting_positions(key, counts[4 * t : 4 * t + 4], tops[4 * t : 4 * t + 4], floor, radius), radius
            )
        summary_sizes[t] = len(ids)
        pixels.append(ids.astype(np.int32))
        heights.append(vals)

    def offsets(sizes):
        return np.concatenate(([0], sizes.cumsum())).astype(np.int32)

    if initial_xy is not None and sizes.sum() > capacity:
        raise ValueError(f"Initial live template needs {sizes.sum()} exact particles but only {capacity} slots exist.")
    src = d.Source()
    for field, data in (
        ("rows", np.concatenate(records) if records else np.empty((0, 43), dtype=np.float32)),
        ("island", island.reshape(-1)),
        ("start", offsets(sizes)),
        ("counts", counts),
        ("tops", tops),
        ("summary_start", offsets(summary_sizes)),
        ("pixels", np.concatenate(pixels)),
        ("heights", np.concatenate(heights)),
        ("spills", spills),
    ):
        setattr(src, field, wp.array(data, dtype=wp.float32 if data.dtype == np.float32 else wp.int32, device=device))
    return src


class GpuWindow:
    """Keep exact live MPM histories and archive evicted quiet particles in 6 mm columns.

    New particles enter vacant physical solver slots. No crossing reorders the intersection. The finite
    archive covers a margin beyond the tray. Particles travelling outside this atlas remain live.
    Exceeding the particle reserve invalidates the collection window through a sticky device fault.
    Call check_status() before consuming each rollout.
    """

    def __init__(self, env, spec, footprint_capacity=None, *, compact_sources=False, sensor_aligned=False):
        self.compact_sources = compact_sources
        self.sensor_aligned = sensor_aligned
        self.footprint_capacity = spec.capacity if footprint_capacity is None else footprint_capacity
        if not 1 <= self.footprint_capacity <= spec.capacity:
            raise ValueError("The tool footprint must be positive and fit in the physical reserve.")
        self._graph_cache = {}
        self.env = env
        self.cap = spec.capacity
        self.peak_particle_demand = 0
        if env.media.particles_per_object != self.cap:
            raise ValueError(f"Expected a physical pool of {self.cap}, got {env.media.particles_per_object}")
        self.radius = float(env._particle_radius)
        self.mass = float(env._grain_mass)
        with np.load(spec.snapshot_path) as state:
            flat_source = Substrate(state, self.radius)
            self.reference_particle_count = flat_source.size
            _, dims, _, _, _, _ = _grid_parameters(env.cfg.scene.media.spawn)
            if self.reference_particle_count != int(np.prod(dims)):
                raise ValueError("The flat reset has a different population from the complete native emitter.")
            ids = torch.arange(env.num_envs, device=env.device)
            pos = env.robot.data.default_joint_pos.torch.clone()
            vel = env.robot.data.joint_vel.torch.clone().zero_()
            if "joint_position_all" in state:
                pos[:] = torch.as_tensor(state["joint_position_all"], device=env.device).reshape(1, -1)
                vel[:] = torch.as_tensor(state["joint_velocity_all"], device=env.device).reshape(1, -1)
            else:
                pos[:, env._joint_ids] = torch.as_tensor(state["joint_position"], device=env.device)
                vel[:, env._joint_ids] = torch.as_tensor(state["joint_velocity"], device=env.device)
            env.robot.write_joint_position_to_sim_index(position=pos, env_ids=ids)
            env.robot.write_joint_velocity_to_sim_index(velocity=vel, env_ids=ids)
            target = torch.as_tensor(state["joint_target"], device=env.device).expand(env.num_envs, -1).contiguous()
            env._joint_target.copy_(target)
            env.robot.actuators.target_command.set_position_index(value=target, joint_ids=env._joint_ids, env_ids=ids)
            env._actions[:] = torch.as_tensor(state["action"], device=env.device)
            _ = env.robot.data.body_link_pose_w
            reset_mpm_solver_state(env._backend, flags=newton.StateFlags.BODY | newton.StateFlags.PARTICLE)
        self.mpm = env._mpm
        self.m = self.mpm._mpm_model
        self.rho = float(wp.to_torch(self.m.particle_density)[0])
        self.volume = float(wp.to_torch(self.m.material_particle_volume)[0])
        self.parent_ids, self.entry_ids = env._shape_particle_rows(torch.arange(env.num_envs, device=env.device))
        nslots = self.mpm.model.particle_count
        self.lock = wp.zeros(nslots, dtype=wp.int32, device=self.mpm.model.device)
        self.anchors = wp.zeros(nslots, dtype=wp.vec3, device=self.mpm.model.device)
        self.far = torch.zeros_like(env._depth_layers)
        self.far_spill = torch.zeros(env.num_envs, device=env.device)
        self.update_controls = 0
        self._install_anchor_step()
        install_surface(env, self.far, self.far_spill)
        self._initialize(flat_source)
        self.reset_from_source(ids, 0)
        env._settled_surface.copy_(env.surface)
        env._episode_flat_surface.copy_(env.surface)

    def _install_anchor_step(self):
        solver = self.mpm
        original = solver.step

        @wraps(original)
        def step(state_in, state_out, *args, **kwargs):
            ret = original(state_in, state_out, *args, **kwargs)
            wp.launch(
                _anchor,
                dim=solver.model.particle_count,
                inputs=[
                    self.lock,
                    self.anchors,
                    state_out.particle_q,
                    state_out.particle_qd,
                    state_out.mpm.particle_qd_grad,
                ],
                device=solver.model.device,
            )
            return ret

        solver.step = step
        self.env._backend.invalidate_graph()

    def _buffers(self):
        return [
            (self.env._backend.state_0, self.parent_ids),
            (self.env._backend.state_1, self.parent_ids),
            (self.env._coupled.entry_state("media", phase="input"), self.entry_ids),
            (self.env._coupled.entry_state("media", phase="output"), self.entry_ids),
        ]

    def _initialize(self, flat_source):
        self._device = self.mpm.model.device
        self._capture_stream = wp.Stream(self._device)
        wp.load_module(module=d, device=self._device)
        dims = (self.env.num_envs, self.cap)
        worlds = dims[0]
        nt = int(d.NT)

        def zeros(shape, dtype=int):
            return wp.zeros(shape, dtype=dtype, device=self._device)

        ids = wp.from_torch(self.entry_ids.to(torch.int32).contiguous())
        self._parent = wp.from_torch(self.parent_ids.to(torch.int32).contiguous())
        p = self._pool = d.Pool()
        p.origins = wp.from_torch(self.env.scene.env_origins, dtype=wp.vec3)
        p.ids = ids
        p.cap = self.cap
        p.radius = self.radius
        p.floor = self.env._bed_floor_z
        p.ceiling = self.env._sand_top_z + 0.05
        bed_x, bed_y = self.env._bed_x, self.env._bed_y
        bed_area = (bed_x[1] - bed_x[0]) * (bed_y[1] - bed_y[0])
        occupancy = self.reference_particle_count * TILE * TILE / bed_area
        p.side = max(3, int(math.sqrt(0.86 * self.footprint_capacity / occupancy)))
        p.kind, p.key, p.change, p.free = (zeros(dims) for _ in range(4))
        p.linger = zeros(dims)
        p.staging = zeros(dims, d.Record)
        p.selected = zeros(worlds)
        a = self._atlas = d.Atlas()
        a.sensor_aligned = int(self.sensor_aligned)
        if self.sensor_aligned:
            shape = (worlds, 32 * nt)
            a.strata_count = zeros(shape)
            a.strata_low, a.strata_high = zeros(shape, float), zeros(shape, float)
        a.wanted, a.hot, a.dirty, a.incoming = (zeros((worlds, nt)) for _ in range(4))
        a.counts = zeros((worlds, 4 * nt))
        a.tops = zeros((worlds, 4 * nt), float)
        a.jobs = zeros((worlds, nt + math.ceil(self.cap / 32)), wp.vec3i)
        a.last = zeros(worlds, wp.vec2i)
        a.reset, a.running = zeros(worlds), zeros(worlds)
        a.vacant, a.follow = zeros(worlds), zeros(worlds)
        a.counters, a.stats = zeros((worlds, 3)), zeros((worlds, 5))
        self._pose = torch.zeros((worlds, 2), device=self.env.device)
        self._pose_view = wp.from_torch(self._pose)
        self._far = wp.from_torch(self.far.view(worlds, -1))
        self._far_spill = wp.from_torch(self.far_spill)
        self._threads = 1024
        self._source_lifetimes = []
        self._source_table = wp.empty(32, dtype=d.Source, device=self._device)
        center = self.env.tool_pose_e[0, :2].detach().cpu().numpy() if self.compact_sources else None
        self.register_source(flat_source, initial_xy=center)

    def register_source(self, base, *, initial_xy=None):
        """Upload an immutable reset snapshot at setup. Return its device table index."""
        if len(self._source_lifetimes) >= self._source_table.size:
            raise ValueError("The reset table supports up to 32 shared sources.")
        if not isinstance(base, Substrate):
            raise TypeError("Use an indexed Substrate for each canonical reset.")
        if self.compact_sources != (initial_xy is not None):
            raise ValueError("Each compact source needs its certified initial tool center.")
        source = _source(
            base,
            self._device,
            initial_xy=initial_xy,
            side=self._pool.side,
            radius=self.radius,
            floor=self._pool.floor,
            sand_top=self.env._sand_top_z,
            capacity=self.cap,
        )
        index = len(self._source_lifetimes)
        value = wp.array([source], dtype=d.Source, device=self._device)
        wp.copy(self._source_table, value, dest_offset=index)
        self._source_lifetimes.append((source, value))
        wp.stream_from_torch(torch.cuda.current_stream(self.env.device)).wait_stream(wp.get_stream(self._device))
        return index

    def reset_from_source(self, ids, source_ids):
        """Assign prepared GPU rows to selected trays. Leave pending capacity faults sticky."""
        wp.to_torch(self._pool.selected)[ids] = source_ids
        wp.to_torch(self._atlas.reset)[ids] = 1
        self.update(reset_only=True)
        self.env._update_surface()

    def _steps(self, live, buffers, stream, reset_only):
        p, a, src = self._pool, self._atlas, self._source_table
        worlds = self.env.num_envs
        tiles = (worlds, int(d.NT))
        slots = (worlds, self.cap)

        def run(kernel, shape, args):
            wp.launch(kernel, dim=shape, inputs=args, device=self._device, stream=stream)

        run(d.begin, worlds, [a, self._pose_view, int(reset_only)])
        if not reset_only:
            run(d.wake_front, slots, [p, a, live])

        run(d.begin_transfer, worlds, [p, a])
        run(d.request, tiles, [p, a, src])
        run(d.mark_motion, slots, [p, a, live])
        run(d.classify_free, slots, [p, a])
        run(d.plan_load, tiles, [p, a, src])
        run(d.validate, worlds, [p, a])
        run(d.reserve, tiles, [p, a])
        run(d.evict, slots, [p, a, live])
        run(d.materialize, (worlds, self._threads), [p, a, src, self._threads])
        for dst, mapping in buffers:
            run(d.write_states, slots, [p, a, dst, mapping])
        run(
            d.set_material,
            slots,
            [
                p,
                a,
                live,
                self.lock,
                self.anchors,
                self.m.particle_flags,
                self.m.material_particle_flags,
                self.m.particle_density,
                self.m.material_particle_volume,
                self.rho,
                self.volume,
            ],
        )
        run(d.clear_surface, (worlds, 2 * d.DEPTH_PIXELS), [a, self._far, self._far_spill])
        run(d.archive_surface, tiles, [p, a, src, self._far, self._far_spill])
        run(d.finish, worlds, [a])

    def update(self, *, reset_only=False):
        """Replay the fixed paging graph on the simulator's Torch stream."""
        self.update_controls += 1
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.env.device))
        self._pose.copy_(self.env.tool_pose_e[:, :2])
        live = self.env._coupled.entry_state("media", phase="input")
        # Native double buffering can swap both the parent and solver entries. Capture one graph per
        # binding. All page decisions and variable-length work are device-side within each graph.
        states = []
        for state, ids in self._buffers():
            if state is not None and all(state is not old[0] for old in states):
                states.append((state, self._parent if ids is self.parent_ids else self._pool.ids))
        key = (reset_only, live.particle_q.ptr, *((state.particle_q.ptr, m.ptr) for state, m in states))
        graph = self._graph_cache.get(key)
        if graph is None:
            with wp.ScopedCapture(device=self._device, stream=self._capture_stream, force_module_load=False) as capture:
                self._steps(_bind(live), [(_bind(state), m) for state, m in states], self._capture_stream, reset_only)
            graph = capture.graph
            self._graph_cache[key] = graph
        wp.capture_launch(graph, stream=stream)
        self.env.media._invalidate_caches(pos=True, vel=True)

    def check_status(self):
        """Validate once outside capture and discard the entire collection window on failure."""
        rigid_contacts = getattr(self.mpm, "rigid_contacts", None)
        if rigid_contacts is not None:
            rigid_contacts.check()
        status = wp.to_torch(self._atlas.stats).detach().cpu().numpy()
        self.peak_particle_demand = int(status[:, 2].max())
        for world, row in enumerate(status):
            code = int(row[0])
            if code:
                why = {
                    1: "particle reserve exhausted",
                    2: "nonfinite particle",
                    3: "reset center outside its exact source template",
                    4: "cold stratum census disagrees with tile inventory",
                }
                raise RuntimeError(
                    f"GPU tile pager world {world}: {why.get(code, code)}, peak demand "
                    f"{int(row[2])}, capacity {self.cap}"
                )
        return status

    def stats(self):
        stats = self.check_status()
        p, a = self._pool, self._atlas
        kind = wp.to_torch(p.kind)
        summary = (
            torch.stack(
                (
                    (kind != 0).sum(1),
                    (kind == 2).sum(1),
                    wp.to_torch(a.counts).sum(1),
                    (wp.to_torch(a.dirty) != 0).sum(1),
                ),
                dim=1,
            )
            .cpu()
            .tolist()
        )
        worlds = []
        for (live, support, cold, modified), row in zip(summary, stats, strict=True):
            if live + cold != self.reference_particle_count:
                raise RuntimeError(
                    f"GPU archive population changed: {live} live + {cold} cold != {self.reference_particle_count}"
                )
            worlds.append(
                dict(
                    total_particles=live + cold,
                    hot_particles=live,
                    cold_particles=cold,
                    initial_particles=self.reference_particle_count,
                    support_particles=support,
                    peak_hot_particles=int(row[2]),
                    modified_archived_tiles=modified,
                    particle_loads=int(row[3]),
                    particle_evictions=int(row[4]),
                )
            )
        return dict(
            mode="gpu_height_count",
            capacity=self.cap,
            footprint_capacity=self.footprint_capacity,
            atlas_shape=[int(d.NX), int(d.NY)],
            atlas_tile_m=TILE,
            sensor_aligned_archive=self.sensor_aligned,
            per_world_column_bytes=8 * int(d.NC) + int(self.sensor_aligned) * 32 * 12 * int(d.NT),
            compact_reset_templates=self.compact_sources,
            exact_records_per_source=[int(src.rows.shape[0]) for src, _ in self._source_lifetimes],
            shared_source_bytes=sum(
                getattr(src, f).capacity
                for src, _ in self._source_lifetimes
                for f in ("rows", "island", "start", "counts", "tops", "summary_start", "pixels", "heights", "spills")
            ),
            shared_pristine_bytes=sum(src.rows.capacity for src, _ in self._source_lifetimes),
            matched_cuda_graph_bindings=len(self._graph_cache),
            controls=self.update_controls,
            transfers=int(stats[:, 1].sum()),
            worlds=worlds,
        )
