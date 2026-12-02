# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared USD meshes for particle-based railway and walking snow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pxr import Usd, UsdGeom, UsdShade


_REFERENCE_DIAMETER_M = 0.00625
_CLUMP_EXTENTS = ((1.08, 0.94, 0.76), (1.11, 0.93, 0.70), (1.03, 1.01, 0.83), (1.10, 0.97, 0.73))
_RING_SIZE = 7
_RING_LATITUDES = (-0.62, 0.03, 0.69)
_POWDER_WIDTH_SCALE = 0.92


def _ring_mesh(
    rings: list[np.ndarray], bottom: tuple[float, float, float], top: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Join offset polygon rings and cap vertices with outward triangles."""
    points = np.concatenate(([bottom], *rings, [top]))
    ring_size = len(rings[0])
    faces = []
    for edge in range(ring_size):
        following = (edge + 1) % ring_size
        faces.append((0, 1 + following, 1 + edge))
        for ring in range(len(rings) - 1):
            low = 1 + ring * ring_size
            high = low + ring_size
            faces.extend(((low + edge, low + following, high + following), (low + edge, high + following, high + edge)))
        last = 1 + (len(rings) - 1) * ring_size
        faces.append((last + edge, last + following, len(points) - 1))
    return points, np.asarray(faces, dtype=np.int32)


def _vertex_normals(points: np.ndarray, faces: np.ndarray, *, powder: bool = False) -> np.ndarray:
    """Accumulate smooth normals, with a slight upward bias on powder grains."""
    triangles = points[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(points)
    for corner in faces.T:
        np.add.at(normals, corner, face_normals)
    if powder:
        upward = normals[:, 2] > 0.0
        normals[upward, 2] += 0.15 * np.linalg.norm(normals, axis=1)[upward]
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def _clump_mesh(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a closed triangulated crumb with softly rounded, uneven lobes."""
    rng = np.random.default_rng(3409 + index)
    azimuth = 2.0 * np.pi * np.arange(_RING_SIZE) / _RING_SIZE
    phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
    lobes = 1.0 + 0.16 * np.cos(3 * azimuth + phases[0]) + 0.09 * np.sin(2 * azimuth + phases[1])
    height = 0.10 * np.cos(azimuth + phases[2]) + 0.07 * np.sin(3 * azimuth + phases[1])
    rings = []
    for latitude in _RING_LATITUDES:
        sweep = azimuth + 0.16 * latitude
        reach = lobes * np.cos(latitude) * rng.uniform(0.94, 1.06, size=_RING_SIZE)
        z = np.sin(latitude) + height
        rings.append(np.column_stack((reach * np.cos(sweep) + 0.19 * z, reach * np.sin(sweep), z)))
    points, faces = _ring_mesh(rings, (0.08, -0.15, -0.89), (-0.11, 0.13, 0.93))
    points -= 0.5 * (points.min(axis=0) + points.max(axis=0))
    points *= _REFERENCE_DIAMETER_M * np.asarray(_CLUMP_EXTENTS[index]) / np.ptp(points, axis=0)
    normals = _vertex_normals(points, faces)
    return points.astype(np.float32), faces, normals.astype(np.float32)


def _powder_mesh(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a broad basal shard with three irregular nested grains."""
    rng = np.random.default_rng(6034 + index)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    theta = phase + 2.0 * np.pi * np.arange(5) / 5 + rng.uniform(-0.15, 0.15, 5)
    radial = rng.uniform(0.86, 1.16, 5)
    base_width = rng.uniform((1.33, 1.19), (1.47, 1.35))
    rings = []
    for scale, height, sweep in ((1.0, -0.10, 0.0), (0.82, 0.10, 0.18)):
        reach = 0.5 * radial * scale
        xy = np.column_stack((reach * np.cos(theta + sweep), reach * np.sin(theta + sweep)))
        z = height + rng.uniform(-0.045, 0.045, 5)
        rings.append(np.column_stack((xy * base_width, z)))
    points, faces = _ring_mesh(rings, (0.02, -0.05, -0.18), (-0.07, 0.03, 0.145))
    points[:, :2] *= _POWDER_WIDTH_SCALE
    point_pieces = [points]
    face_pieces = [faces]
    normal_pieces = [_vertex_normals(points, faces, powder=True)]
    vertex_count = len(points)

    widths = rng.uniform((0.43, 0.35, 0.27), (0.55, 0.46, 0.37))
    for i, width in enumerate(widths):
        azimuth = phase + 2.0 * np.pi * i / 3.0 + rng.uniform(-0.31, 0.31)
        offset = rng.uniform(0.18, 0.32) * np.array([np.cos(azimuth), np.sin(azimuth)])
        radial_angle = rng.uniform(0.0, 2.0 * np.pi)
        theta = radial_angle + np.pi * 0.5 * np.arange(4) + rng.uniform(-0.25, 0.25, 4)
        reach = width * 0.5 * rng.uniform(0.77, 1.15, 4)
        xy = np.column_stack((reach * np.cos(theta), reach * np.sin(theta)))
        ring_z = rng.uniform(0.095, 0.17) + rng.uniform(-0.045, 0.045, 4)
        ring = np.column_stack((xy, ring_z))
        crown = (*rng.uniform(-0.075, 0.075, 2), rng.uniform(0.22, 0.34))
        part, part_faces = _ring_mesh([ring], (0.0, 0.0, -0.03), crown)
        part[:, :2] = _POWDER_WIDTH_SCALE * (part[:, :2] + offset)
        point_pieces.append(part)
        face_pieces.append(part_faces + vertex_count)
        normal_pieces.append(_vertex_normals(part, part_faces, powder=True))
        vertex_count += len(part)

    points = np.concatenate(point_pieces).astype(np.float32)
    points -= 0.5 * (points.min(axis=0) + points.max(axis=0))
    return points, np.concatenate(face_pieces), np.concatenate(normal_pieces).astype(np.float32)


def railway_clump_layout(
    diameters: np.ndarray, *, profile: str = "rounded"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local vertex offsets, flattened normals, and global triangle indices.

    Each slot keeps the same shape, scale, and orientation throughout
    the shot. The renderer translates its offsets to the current parcel center.
    """
    diameters = np.asarray(diameters, dtype=np.float32)
    if diameters.ndim != 1 or not np.isfinite(diameters).all() or not (diameters > 0).all():
        raise ValueError("Railway snow requires a positive finite diameter for each parcel.")
    if profile not in ("rounded", "powder"):
        raise ValueError(f"Unknown clump geometry profile: {profile!r}.")

    powder = profile == "powder"
    prototypes = [_powder_mesh(i) for i in range(8)] if powder else [_clump_mesh(i) for i in range(len(_CLUMP_EXTENTS))]
    points, faces, normals = (np.stack(values) for values in zip(*prototypes, strict=True))
    slots = len(diameters)
    samples = np.random.default_rng(1912).random((slots, 4), dtype=np.float32)
    indices = (len(points) * samples[:, 0]).astype(np.int32)
    if powder:
        scales = diameters * (0.83 + 0.34 * samples[:, 1])
    else:
        scales = (diameters / _REFERENCE_DIAMETER_M) * (0.92 + 0.16 * samples[:, 1])
    yaw = 2.0 * np.pi * samples[:, 2]
    tilt = (0.38 if powder else 0.48) * (samples[:, 3] - 0.5)
    cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    rotations = np.stack((cy, -sy * ct, sy * st, sy, cy * ct, -cy * st, np.zeros_like(ct), st, ct), axis=1)
    rotations = rotations.reshape(slots, 3, 3).transpose(0, 2, 1)
    offsets = (points[indices] @ rotations) * scales[:, None, None]
    slot_normals = (normals[indices] @ rotations).reshape(-1, 3)
    base_vertex = np.arange(slots, dtype=np.int32) * points.shape[1]
    slot_faces = (faces[indices] + base_vertex[:, None, None]).reshape(-1)
    return offsets, slot_normals, slot_faces


def author_railway_snow(
    stage: Usd.Stage,
    path: str,
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    material: UsdShade.Material,
) -> UsdGeom.Mesh:
    """Author a batched clump mesh whose topology and shading normals stay fixed."""
    from pxr import UsdGeom, UsdShade, Vt

    points = np.ascontiguousarray(vertices.reshape(-1, 3), dtype=np.float32)
    if normals.shape != points.shape or faces.ndim != 1 or faces.size % 3:
        raise ValueError("Railway snow requires one normal per vertex and flattened triangle indices.")
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(faces.size // 3, 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh
