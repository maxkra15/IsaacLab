# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Persistent GPU publication shared by the demo's native snow surfaces."""

from __future__ import annotations

import warp as wp


@wp.kernel(enable_backward=False)
def _project_mesh_uvs(points: wp.array[wp.vec3], period: float, uvs: wp.array[wp.vec2]):
    vertex = wp.tid()
    point = points[vertex]
    uvs[vertex] = wp.vec2(point[0], point[1]) / period


def publish_mesh_attributes(renderer, path, query, device, attributes) -> None:
    """Upload live mesh buffers with the renderer's attribute semantics."""
    import ovstage
    from isaaclab_ov.stage import points_tensor_from_warp
    from ovrtx import DataAccess

    stream = wp.get_stream(device).cuda_stream or 1
    for name, values in attributes.items():
        if renderer._use_ovstage:
            semantic = {
                "points": ovstage.AttributeSemantic.POINT,
                "normals": ovstage.AttributeSemantic.NORMAL,
                "primvars:st": ovstage.AttributeSemantic.TEXTURE_COORDINATE,
            }.get(name, ovstage.AttributeSemantic.NONE)
            if name in ("points", "normals"):
                values = points_tensor_from_warp(values)
            elif name == "primvars:st":
                values = ovstage.make_dltensor(
                    values, dtype=ovstage.DLDataType(code=ovstage.DLDataTypeCode.kDLFloat, bits=32, lanes=2)
                )
            renderer.scene.stage.write_attribute(
                query,
                name,
                ordinal=renderer.scene.ordinal,
                tensors=[values],
                is_array=True,
                semantic=semantic,
                cuda_stream=stream,
            ).wait()
        else:
            renderer.backend.renderer.write_array_attribute(
                [path], name, [values], data_access=DataAccess.ASYNC, cuda_stream=stream
            )


class SnowSurfaceMesh:
    """Publish mesh arrays; the grain renderer alone owns grain visibility."""

    def _initialize_publisher(self, uv_tile_m: float | None = None):
        self._queries = {}
        self._uploaded_step = {}
        self._face_counts = wp.empty(0, dtype=wp.int32, device=self._solver.model.device)
        self._uv_tile_m = uv_tile_m
        self._uvs = None if uv_tile_m is None else wp.empty(0, dtype=wp.vec2, device=self._solver.model.device)

    def _current_uvs(self):
        count = self._vertices.size
        if count > self._uvs.size:
            self._uvs = wp.empty(1 << (count - 1).bit_length(), dtype=wp.vec2, device=self._vertices.device)
        if count:
            wp.launch(
                _project_mesh_uvs,
                dim=count,
                inputs=[self._vertices, self._uv_tile_m, self._uvs],
                device=self._vertices.device,
            )
        return self._uvs[:count]

    def author(self, stage, path, material):
        """Author one persistent prim bound to the exact shared snow material."""
        from pxr import Sdf, UsdGeom, UsdShade, Vt

        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(self._vertices.numpy())
        mesh.CreateNormalsAttr(self._normals.numpy())
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateFaceVertexIndicesAttr(self._indices.numpy())
        mesh.CreateFaceVertexCountsAttr([3] * (len(self._indices) // 3))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        if self._uv_tile_m is not None:
            uv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
            uv.Set(Vt.Vec2fArray.FromNumpy(self._current_uvs().numpy()))

    def publish(self, renderer, mesh_path, grain_path=None):
        """Update existing GPU geometry; grain_path keeps the seed API compatible."""
        if renderer not in self._queries:
            self._queries[renderer] = (
                renderer.geometry_resources.enter_context(renderer.scene.query([mesh_path]))
                if renderer._use_ovstage
                else None
            )
            for mapping in (self._queries, self._uploaded_step):
                renderer.geometry_resources.callback(mapping.pop, renderer, None)
        if self._uploaded_step.get(renderer) == self._step:
            return
        count = len(self._indices) // 3
        if count > len(self._face_counts):
            self._face_counts = wp.full(
                1 << (count - 1).bit_length(), 3, dtype=wp.int32, device=self._solver.model.device
            )
        attributes = {
            "points": self._vertices,
            "normals": self._normals,
            "faceVertexIndices": self._indices,
            "faceVertexCounts": self._face_counts[:count],
        }
        if self._uv_tile_m is not None:
            attributes["primvars:st"] = self._current_uvs()
        publish_mesh_attributes(renderer, mesh_path, self._queries[renderer], self._solver.model.device, attributes)
        self._uploaded_step[renderer] = self._step
