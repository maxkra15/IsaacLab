# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stable-slot paging for the 6 mm Franka material model. All decision variables live on device."""

import warp as wp

from ..crate_geometry import BED_X, BED_Y

# Extend the finite tray atlas in all four directions for escaped material and supporting neighbors.
X0 = wp.constant(-32)
Y0 = wp.constant(-40)
NX = wp.constant(128)
NY = wp.constant(144)
NT = wp.constant(18432)
NC = wp.constant(73728)
WIDTH = wp.constant(32)
DEPTH_ROWS = wp.constant(56)
DEPTH_COLUMNS = wp.constant(64)
DEPTH_PIXELS = wp.constant(DEPTH_ROWS * DEPTH_COLUMNS)
_BED_X0 = wp.constant(BED_X[0])
_BED_Y0 = wp.constant(BED_Y[0])
_BED_WIDTH = wp.constant(BED_X[1] - BED_X[0])
_BED_LENGTH = wp.constant(BED_Y[1] - BED_Y[0])
_SAMPLE_WIDTH = wp.constant(_BED_WIDTH / DEPTH_COLUMNS)
_SAMPLE_LENGTH = wp.constant(_BED_LENGTH / DEPTH_ROWS)


@wp.struct
class Source:
    island: wp.array(dtype=int)
    rows: wp.array2d(dtype=wp.float32)
    start: wp.array(dtype=int)
    counts: wp.array(dtype=int)
    tops: wp.array(dtype=float)
    summary_start: wp.array(dtype=int)
    pixels: wp.array(dtype=int)
    heights: wp.array(dtype=float)
    spills: wp.array(dtype=int)


@wp.struct
class Record:
    q: wp.vec3
    v: wp.vec3
    elastic: wp.mat33
    transform: wp.mat33
    grad: wp.mat33
    stress: wp.mat33
    jp: float


@wp.struct
class State:
    q: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    elastic: wp.array(dtype=wp.mat33)
    transform: wp.array(dtype=wp.mat33)
    grad: wp.array(dtype=wp.mat33)
    stress: wp.array(dtype=wp.mat33)
    jp: wp.array(dtype=float)


@wp.struct
class Pool:
    kind: wp.array2d(dtype=int)  # vacant, dynamic, anchored
    linger: wp.array2d(dtype=int)
    key: wp.array2d(dtype=int)
    change: wp.array2d(dtype=int)  # 0 untouched, 1 park, 2 dynamic, 3 anchored
    staging: wp.array2d(dtype=Record)
    free: wp.array2d(dtype=int)
    selected: wp.array(dtype=int)
    origins: wp.array(dtype=wp.vec3)
    ids: wp.array2d(dtype=int)
    cap: int
    side: int
    floor: float
    radius: float
    ceiling: float


@wp.struct
class Atlas:
    sensor_aligned: int
    strata_count: wp.array2d(dtype=int)
    strata_low: wp.array2d(dtype=float)
    strata_high: wp.array2d(dtype=float)
    wanted: wp.array2d(dtype=int)  # 0 cold, 1 support, 2 dynamic
    hot: wp.array2d(dtype=int)
    dirty: wp.array2d(dtype=int)
    counts: wp.array2d(dtype=int)
    tops: wp.array2d(dtype=float)
    incoming: wp.array2d(dtype=int)
    jobs: wp.array2d(dtype=wp.vec3i)  # tile, tile-relative start, free-list start
    last: wp.array(dtype=wp.vec2i)
    reset: wp.array(dtype=int)
    running: wp.array(dtype=int)
    vacant: wp.array(dtype=int)
    follow: wp.array(dtype=int)
    counters: wp.array2d(dtype=int)  # vacant, load, jobs
    stats: wp.array2d(dtype=int)  # fault, crossings, peak required, loaded, archived


@wp.func
def coordinate(x: float, origin: wp.float64):
    return int(wp.floor((wp.float64(x) - origin) / wp.float64(0.006)))


@wp.func
def cell(q: wp.vec3):
    return wp.vec2i(coordinate(q[0], wp.float64(_BED_X0)), coordinate(q[1], wp.float64(_BED_Y0)))


@wp.func
def tile(c: wp.vec2i):
    # Offset first to give nonnegative integers throughout the supported atlas.
    x = c[0] - 2 * X0
    y = c[1] - 2 * Y0
    if x < 0 or x >= 2 * NX or y < 0 or y >= 2 * NY:
        return -1
    return (x / 2) * NY + y / 2


@wp.func
def col(c: wp.vec2i, t: int):
    return 4 * t + (c[0] & 1) + 2 * (c[1] & 1)


@wp.func
def load_rec(s: State, i: int, origin: wp.vec3):
    r = Record()
    r.q = s.q[i] - origin
    r.v = s.v[i]
    r.elastic = s.elastic[i]
    r.transform = s.transform[i]
    r.grad = s.grad[i]
    r.stress = s.stress[i]
    r.jp = s.jp[i]
    return r


@wp.func
def matrix(rows: wp.array2d(dtype=float), i: int, k: int):
    return wp.mat33(
        rows[i, k],
        rows[i, k + 1],
        rows[i, k + 2],
        rows[i, k + 3],
        rows[i, k + 4],
        rows[i, k + 5],
        rows[i, k + 6],
        rows[i, k + 7],
        rows[i, k + 8],
    )


@wp.func
def pristine(src: Source, i: int):
    r = Record()
    d = src.rows
    r.q = wp.vec3(d[i, 0], d[i, 1], d[i, 2])
    r.v = wp.vec3(d[i, 3], d[i, 4], d[i, 5])
    r.elastic = matrix(d, i, 6)
    r.transform = matrix(d, i, 15)
    r.grad = matrix(d, i, 24)
    r.stress = matrix(d, i, 33)
    r.jp = d[i, 42]
    return r


@wp.func
def restored_pos(c: int, n: int, rank: int, top: float, floor: float, radius: float):
    t = c / 4
    x = 2 * (t / NY + X0) + (c & 1)
    y = 2 * (t % NY + Y0) + ((c / 2) & 1)
    sub = (rank + x + y) & 3
    k = x * 89 + y * 137 + rank * 173
    # Match NumPy's positive remainder for off-bed columns with negative addresses.
    jx = ((k % 997) * 193 % 997 + 997) % 997
    jy = ((k % 991) * 389 % 991 + 991) % 991
    ox = 0.25 + 0.5 * float(sub & 1) + (float(jx) / 997.0 - 0.5) * 0.14
    oy = 0.25 + 0.5 * float((sub / 2) & 1) + (float(jy) / 991.0 - 0.5) * 0.14
    z = top
    if n > 1:
        z = wp.lerp(wp.min(top, floor + radius), top, float(rank) / float(n - 1))
    return wp.vec3(_BED_X0 + (float(x) + ox) * 0.006, _BED_Y0 + (float(y) + oy) * 0.006, z)


@wp.func
def column_xy(c: int):
    # Invert the four-column tile address to find the two-dimensional 6 mm cell.
    t = c / 4
    return wp.vec2i(2 * (t / NY + X0) + (c & 1), 2 * (t % NY + Y0) + (c / 2 & 1))


@wp.func
def first_sample(c: wp.vec2i):
    # A 6 mm column intersects at most two samples per axis on the sensor grid.
    return wp.vec2i(
        int(wp.floor(float(c[0]) * 0.006 / _SAMPLE_WIDTH)),
        int(wp.floor(float(c[1]) * 0.006 / _SAMPLE_LENGTH)),
    )


@wp.func
def sensor_sample(q: wp.vec3):
    return wp.vec2i(
        int(wp.floor((q[0] - _BED_X0) * float(DEPTH_COLUMNS) / _BED_WIDTH)),
        int(wp.floor((q[1] - _BED_Y0) * float(DEPTH_ROWS) / _BED_LENGTH)),
    )


@wp.func
def stratum_id(c: int, q: wp.vec3, ceiling: float):
    offset = sensor_sample(q) - first_sample(column_xy(c))
    return 8 * c + wp.clamp(offset[0], 0, 1) + 2 * wp.clamp(offset[1], 0, 1) + 4 * int(q[2] >= ceiling)


@wp.func
def restored_stratum(index: int, rank: int, n: int, low: float, high: float):
    # Keep restored positions inside the intersection while preserving its observed height range.
    c = column_xy(index / 8)
    pixel = first_sample(c) + wp.vec2i(index & 1, (index / 2) & 1)
    x0 = wp.max(float(c[0]) * 0.006, float(pixel[0]) * _SAMPLE_WIDTH)
    y0 = wp.max(float(c[1]) * 0.006, float(pixel[1]) * _SAMPLE_LENGTH)
    x1 = wp.min(float(c[0] + 1) * 0.006, float(pixel[0] + 1) * _SAMPLE_WIDTH)
    y1 = wp.min(float(c[1] + 1) * 0.006, float(pixel[1] + 1) * _SAMPLE_LENGTH)
    h = wp.uint32(index) * wp.uint32(-2048144777) + wp.uint32(rank) * wp.uint32(-1028477379)
    ox = 0.10 + 0.80 * (float(h % wp.uint32(997)) / 997.0)
    oy = 0.10 + 0.80 * (float(h % wp.uint32(991)) / 991.0)
    z = high
    if n > 1:
        z = wp.lerp(low, high, float(rank) / float(n - 1))
    return wp.vec3(_BED_X0 + wp.lerp(x0, x1, ox), _BED_Y0 + wp.lerp(y0, y1, oy), z)


@wp.kernel(enable_backward=False)
def begin(a: Atlas, pose: wp.array2d(dtype=float), reset_only: int):
    w = wp.tid()
    c = cell(wp.vec3(pose[w, 0], pose[w, 1], 0.0))
    center = wp.vec2i((c[0] - 2 * X0) / 2, (c[1] - 2 * Y0) / 2)
    a.running[w] = 0
    if reset_only and a.reset[w] == 0:
        return
    if a.stats[w, 0] == 0 and (
        a.reset[w] != 0 or a.follow[w] != 0 or center[0] != a.last[w][0] or center[1] != a.last[w][1]
    ):
        a.running[w] = 1
        a.last[w] = center


@wp.kernel(enable_backward=False)
def wake_front(p: Pool, a: Atlas, s: State):
    # A particle can enter a sleeping tile while the arm is stationary.
    w, i = wp.tid()
    if a.running[w] or a.stats[w, 0] or p.kind[w, i] != 1:
        return
    pos = s.q[p.ids[w, i]] - p.origins[w]
    if not wp.isfinite(pos):
        wp.atomic_max(a.stats, w, 0, 2)
        return
    t = tile(cell(pos))
    if (t < 0 and p.key[w, i] >= 0) or (t >= 0 and a.hot[w, t] != 2):
        wp.atomic_max(a.running, w, 1)


@wp.kernel(enable_backward=False)
def begin_transfer(p: Pool, a: Atlas):
    w = wp.tid()
    if a.running[w]:
        a.counters[w, 0] = a.vacant[w]
        if a.reset[w]:
            a.counters[w, 0] = p.cap
        a.counters[w, 1] = 0
        a.counters[w, 2] = 0
        a.follow[w] = 0
        a.stats[w, 1] += 1


@wp.kernel(enable_backward=False)
def request(p: Pool, a: Atlas, sources: wp.array(dtype=Source)):
    w, t = wp.tid()
    if a.running[w] == 0:
        return
    c = a.last[w]
    x = t / NY - c[0] + p.side / 2
    y = t % NY - c[1] + p.side / 2
    mode = int(0)
    if x >= 0 and y >= 0 and x < p.side and y < p.side:
        mode = 1
        if x > 0 and y > 0 and x < p.side - 1 and y < p.side - 1:
            mode = 2
    a.wanted[w, t] = mode
    if a.reset[w]:
        s = sources[p.selected[w]]
        a.wanted[w, t] = wp.max(mode, s.island[t])
        if mode != 2 and s.island[t] == 2:
            wp.atomic_max(a.follow, w, 1)
        a.hot[w, t] = 0
        a.dirty[w, t] = 0
        for j in range(4):
            a.counts[w, 4 * t + j] = s.counts[4 * t + j]
            a.tops[w, 4 * t + j] = s.tops[4 * t + j]


@wp.kernel(enable_backward=False)
def mark_motion(p: Pool, a: Atlas, s: State):
    w, i = wp.tid()
    if a.running[w] == 0 or a.reset[w] or p.kind[w, i] == 0:
        return
    idx = p.ids[w, i]
    pos = s.q[idx] - p.origins[w]
    vel = s.v[idx]
    if p.kind[w, i] == 2:
        pos = p.staging[w, i].q
    if not wp.isfinite(pos) or not wp.isfinite(vel):
        wp.atomic_max(a.stats, w, 0, 2)
        return
    c = cell(pos)
    t = tile(c)
    p.key[w, i] = t
    # Outside the archived domain there is no cold terrain. A travelling particle stays
    # allocated and keeps its native dynamics. Its ring can intersect the atlas at the edge.
    if p.kind[w, i] != 1:
        return
    x = int(wp.floor(float(c[0] - 2 * X0) * 0.5))
    y = int(wp.floor(float(c[1] - 2 * Y0) * 0.5))
    local_x = x - a.last[w][0] + p.side / 2
    local_y = y - a.last[w][1] + p.side / 2
    if local_x > 0 and local_x < p.side - 1 and local_y > 0 and local_y < p.side - 1:
        return
    moving = wp.length_sq(vel) > 0.075 * 0.075 or (a.sensor_aligned != 0 and t >= 0 and a.hot[w, t] == 0)
    airborne = pos[2] > p.ceiling - 0.05 + 0.012
    if t >= 0 and a.hot[w, t] == 0:
        # A cold column below this particle gives a tighter clearance than the global bed top.
        top = wp.max(p.floor + p.radius, a.tops[w, col(c, t)])
        airborne = airborne or pos[2] > top + 0.012
    previous = p.linger[w, i]
    if moving or airborne:
        p.linger[w, i] = 2
    else:
        p.linger[w, i] = wp.max(0, previous - 1)
    if not moving and not airborne and previous == 0:
        return
    if x >= -1 and x <= NX and y >= -1 and y <= NY:
        wp.atomic_max(a.follow, w, 1)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            if x + dx >= 0 and x + dx < NX and y + dy >= 0 and y + dy < NY:
                mode = int(1)
                if dx == 0 and dy == 0:
                    mode = 2
                wp.atomic_max(a.wanted, w, (x + dx) * NY + y + dy, mode)


@wp.kernel(enable_backward=False)
def classify_free(p: Pool, a: Atlas):
    w, i = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0:
        return
    if a.reset[w]:
        p.free[w, i] = p.cap - 1 - i
        return
    if p.kind[w, i] == 0:
        return
    t = p.key[w, i]
    if t >= 0 and a.wanted[w, t] == 0:
        loc = wp.atomic_add(a.counters, w, 0, 1)
        p.free[w, loc] = i


@wp.kernel(enable_backward=False)
def plan_load(p: Pool, a: Atlas, sources: wp.array(dtype=Source)):
    w, t = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0:
        return
    count = int(0)
    if a.wanted[w, t] != 0 and a.hot[w, t] == 0:
        s = sources[p.selected[w]]
        exact = s.start[t + 1] - s.start[t]
        if a.dirty[w, t] == 0 and exact != 0:
            count = exact
        else:
            for j in range(4):
                count += a.counts[w, 4 * t + j]
            # A pretrained reset must reproduce its entire live template exactly.
            if count and a.reset[w]:
                wp.atomic_max(a.stats, w, 0, 3)
    a.incoming[w, t] = count
    if count:
        wp.atomic_add(a.counters, w, 1, count)


@wp.kernel(enable_backward=False)
def validate(p: Pool, a: Atlas):
    w = wp.tid()
    if a.running[w] and a.stats[w, 0] == 0:
        demand = p.cap - a.counters[w, 0] + a.counters[w, 1]
        a.stats[w, 2] = wp.max(a.stats[w, 2], demand)
        if demand > p.cap:
            a.stats[w, 0] = 1
        # Reuse this counter as the next reservation into the vacant slot list.
        a.counters[w, 1] = 0


@wp.kernel(enable_backward=False)
def reserve(p: Pool, a: Atlas):
    w, t = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0:
        return
    count = a.incoming[w, t]
    if count == 0:
        return
    slot = wp.atomic_add(a.counters, w, 1, count)
    n = (count + WIDTH - 1) / WIDTH
    first = wp.atomic_add(a.counters, w, 2, n)
    for j in range(n):
        a.jobs[w, first + j] = wp.vec3i(t, j * WIDTH, slot + j * WIDTH)


@wp.kernel(enable_backward=False)
def evict(p: Pool, a: Atlas, s: State):
    w, i = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0:
        return
    p.change[w, i] = 0
    kind = p.kind[w, i]
    if a.reset[w]:
        p.kind[w, i] = 0
        p.change[w, i] = 1
        return
    if kind == 0:
        return
    t = p.key[w, i]
    mode = int(2)
    if t >= 0:
        mode = a.wanted[w, t]
    new_kind = int(1)
    if mode == 1:
        new_kind = 2
    if mode == 0:
        pos = s.q[p.ids[w, i]] - p.origins[w]
        if kind == 2:
            pos = p.staging[w, i].q
        c = col(cell(pos), t)
        if a.sensor_aligned:
            sub = stratum_id(c, pos, p.ceiling)
            wp.atomic_add(a.strata_count, w, sub, 1)
            wp.atomic_min(a.strata_low, w, sub, pos[2])
            wp.atomic_max(a.strata_high, w, sub, pos[2])
        wp.atomic_add(a.counts, w, c, 1)
        wp.atomic_max(a.tops, w, c, pos[2])
        wp.atomic_max(a.dirty, w, t, 1)
        wp.atomic_add(a.stats, w, 4, 1)
        p.kind[w, i] = 0
        p.change[w, i] = 1
    elif kind != new_kind:
        if kind == 1:
            p.staging[w, i] = load_rec(s, p.ids[w, i], p.origins[w])
        p.kind[w, i] = new_kind
        p.change[w, i] = new_kind + 1


@wp.kernel(enable_backward=False)
def materialize(p: Pool, a: Atlas, sources: wp.array(dtype=Source), threads: int):
    w, i = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0:
        return
    s = sources[p.selected[w]]
    job = int(i / WIDTH)
    lane = i % WIDTH
    while job < a.counters[w, 2]:
        desc = a.jobs[w, job]
        t = desc[0]
        rank = desc[1] + lane
        if rank < a.incoming[w, t]:
            r = Record()
            if a.dirty[w, t] == 0 and s.start[t + 1] != s.start[t]:
                r = pristine(s, s.start[t] + rank)
            elif a.sensor_aligned and a.dirty[w, t] != 0:
                sub = 32 * t
                local_rank = int(rank)
                while sub < 32 * t + 31 and local_rank >= a.strata_count[w, sub]:
                    local_rank -= a.strata_count[w, sub]
                    sub += 1
                n = a.strata_count[w, sub]
                if n <= 0 or local_rank >= n:
                    wp.atomic_max(a.stats, w, 0, 4)
                r.q = restored_stratum(sub, local_rank, n, a.strata_low[w, sub], a.strata_high[w, sub])
                r.elastic = wp.identity(n=3, dtype=float)
                r.transform = wp.identity(n=3, dtype=float)
                r.jp = 1.0
            else:
                j = int(0)
                index = int(rank)
                while j < 3 and index >= a.counts[w, 4 * t + j]:
                    index -= a.counts[w, 4 * t + j]
                    j += 1
                c = 4 * t + j
                r.q = restored_pos(c, a.counts[w, c], index, a.tops[w, c], p.floor, p.radius)
                r.elastic = wp.identity(n=3, dtype=float)
                r.transform = wp.identity(n=3, dtype=float)
                r.jp = 1.0
            sl = p.free[w, a.counters[w, 0] - 1 - desc[2] - lane]
            p.key[w, sl] = t
            p.linger[w, sl] = 2 * int(a.reset[w] != 0 and s.island[t] == 2)
            p.staging[w, sl] = r
            kind = int(1)
            if a.wanted[w, t] == 1:
                kind = 2
            p.kind[w, sl] = kind
            p.change[w, sl] = kind + 1
        job += threads / WIDTH


@wp.kernel(enable_backward=False)
def write_states(p: Pool, a: Atlas, dst: State, mapping: wp.array2d(dtype=int)):
    w, i = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0:
        return
    action = p.change[w, i]
    if action == 0:
        return
    idx = mapping[w, i]
    r = Record()
    if action == 1:
        r.q = wp.vec3(0.51, 0.0, p.floor - 0.010)
        r.elastic = wp.identity(n=3, dtype=float)
        r.transform = wp.identity(n=3, dtype=float)
        r.jp = 1.0
    else:
        r = p.staging[w, i]
    if action == 3:
        r.v = wp.vec3(0.0)
        r.grad = wp.mat33(0.0)
    dst.q[idx] = r.q + p.origins[w]
    dst.v[idx] = r.v
    dst.elastic[idx] = r.elastic
    dst.transform[idx] = r.transform
    dst.grad[idx] = r.grad
    dst.stress[idx] = r.stress
    dst.jp[idx] = r.jp


@wp.kernel(enable_backward=False)
def set_material(
    p: Pool,
    a: Atlas,
    s: State,
    lock: wp.array(dtype=int),
    anchors: wp.array(dtype=wp.vec3),
    flags: wp.array(dtype=int),
    mflags: wp.array(dtype=int),
    density: wp.array(dtype=float),
    volume: wp.array(dtype=float),
    rho: float,
    vol: float,
):
    w, i = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0 or p.change[w, i] == 0:
        return
    idx = p.ids[w, i]
    kind = p.kind[w, i]
    flags[idx] = int(kind != 0)
    mflags[idx] = int(kind != 0)
    volume[idx] = float(kind != 0) * vol
    density[idx] = float(kind == 1) * rho
    lock[idx] = int(kind != 1)
    anchors[idx] = s.q[idx]


@wp.kernel(enable_backward=False)
def archive_surface(
    p: Pool, a: Atlas, sources: wp.array(dtype=Source), far: wp.array2d(dtype=float), spill: wp.array(dtype=float)
):
    w, t = wp.tid()
    if a.running[w] == 0 or a.stats[w, 0] != 0:
        return
    old = a.hot[w, t]
    if old != 0 and a.wanted[w, t] == 0:
        a.dirty[w, t] = 1
    a.hot[w, t] = a.wanted[w, t]
    if a.wanted[w, t] != 0:
        if old == 0:
            if a.sensor_aligned:
                for k in range(32):
                    b = 32 * t + k
                    a.strata_count[w, b] = 0
                    a.strata_high[w, b] = -1.0e20
                    a.strata_low[w, b] = 1.0e20
            for j in range(4):
                a.counts[w, 4 * t + j] = 0
                a.tops[w, 4 * t + j] = -1.0e20
        return
    if a.dirty[w, t] == 0:
        s = sources[p.selected[w]]
        for idx in range(s.summary_start[t], s.summary_start[t + 1]):
            wp.atomic_max(far, w, s.pixels[idx], s.heights[idx])
        if s.spills[t]:
            wp.atomic_add(spill, w, float(s.spills[t]))
    elif a.sensor_aligned:
        for k in range(32):
            b = 32 * t + k
            count = a.strata_count[w, b]
            if count:
                coord = first_sample(column_xy(b / 8)) + wp.vec2i(b & 1, (b / 2) & 1)
                ix = coord[0]
                iy = coord[1]
                inside = ix >= 0 and ix < DEPTH_COLUMNS and iy >= 0 and iy < DEPTH_ROWS
                if not inside:
                    wp.atomic_add(spill, w, float(count))
                pixel = wp.clamp(iy, 0, DEPTH_ROWS - 1) * DEPTH_COLUMNS + wp.clamp(ix, 0, DEPTH_COLUMNS - 1)
                if not inside or (k & 4) != 0:
                    pixel += DEPTH_PIXELS
                wp.atomic_max(far, w, pixel, wp.max(0.0, a.strata_high[w, b] + p.radius - p.floor))
    else:
        for j in range(4):
            c = 4 * t + j
            n = a.counts[w, c]
            top = a.tops[w, c]
            for rank in range(n):
                pos = restored_pos(c, n, rank, top, p.floor, p.radius)
                coord = sensor_sample(pos)
                ix = coord[0]
                iy = coord[1]
                inside = ix >= 0 and ix < DEPTH_COLUMNS and iy >= 0 and iy < DEPTH_ROWS
                pixel = wp.clamp(iy, 0, DEPTH_ROWS - 1) * DEPTH_COLUMNS + wp.clamp(ix, 0, DEPTH_COLUMNS - 1)
                if not inside:
                    wp.atomic_add(spill, w, 1.0)
                if not inside or pos[2] >= p.ceiling:
                    pixel += DEPTH_PIXELS
                wp.atomic_max(far, w, pixel, wp.max(0.0, pos[2] + p.radius - p.floor))


@wp.kernel(enable_backward=False)
def clear_surface(a: Atlas, far: wp.array2d(dtype=float), spill: wp.array(dtype=float)):
    w, i = wp.tid()
    if a.running[w] and a.stats[w, 0] == 0:
        far[w, i] = 0.0
        if i == 0:
            spill[w] = 0.0


@wp.kernel(enable_backward=False)
def finish(a: Atlas):
    w = wp.tid()
    if a.running[w] and a.stats[w, 0] == 0:
        a.stats[w, 3] += a.counters[w, 1]
        a.vacant[w] = a.counters[w, 0] - a.counters[w, 1]
        a.reset[w] = 0
