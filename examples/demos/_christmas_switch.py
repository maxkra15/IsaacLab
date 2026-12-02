# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the Microduck jaw pressing the chalet's rigid switch face."""

from __future__ import annotations

import numpy as np
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

SWITCH_PATH = "/World/Christmas/Chalet/LightSwitch"
SWITCH_BUTTON_PATH = f"{SWITCH_PATH}/ButtonCap"
SWITCH_CENTER = (-1.31, 1.801, 0.235)
SWITCH_PAD_RADIUS = 0.032
SWITCH_PAD_FACE_Y = -0.038
SWITCH_PAD_CENTER = (SWITCH_CENTER[0], SWITCH_CENTER[1] + SWITCH_PAD_FACE_Y, SWITCH_CENTER[2])
SWITCH_ARM_FORCE = 0.10


@wp.kernel(enable_backward=False)
def _measure_press(
    button_geom: int,
    jaw_geoms: wp.array[bool],
    opt_cone: int,
    nacon: wp.array[int],
    geom: wp.array[wp.vec2i],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    condim: wp.array[int],
    efc_address: wp.array2d[int],
    worldid: wp.array[int],
    adhesion: wp.array[float],
    efc_force: wp.array2d[float],
    max_constraints: int,
    inward_force: wp.array[float],
):
    row = wp.tid()
    if row >= nacon[0]:
        return
    pair = geom[row]
    sign = 1.0
    jaw = pair[0]
    if pair[0] == button_geom:
        sign = -1.0
        jaw = pair[1]
    elif pair[1] != button_geom:
        return
    if jaw < 0 or not jaw_geoms[jaw] or efc_address[row, 0] < 0:
        return

    # The contact normal points from geom[0] to geom[1]. The button face
    # pushes toward negative world Y. Side contacts must not trigger it.
    inward_normal = sign * frame[row][0, 1]
    if inward_normal < 0.5:
        return
    force = contact_force_fn(
        opt_cone,
        frame,
        friction,
        condim,
        efc_address,
        adhesion,
        efc_force,
        max_constraints,
        nacon,
        worldid[row],
        row,
        False,
    )
    wp.atomic_add(inward_force, 0, wp.max(0.0, force[0]) * inward_normal)


class PorchSwitchContact:
    """Read one native force value per armed sample without copying contact buffers."""

    def __init__(self, sim, press_duck):
        self._solver = sim.backend_manager.backend.solver.solver("robots")
        model = self._solver.mj_model
        duck_name = press_duck.cfg.prim_path.rsplit("/", 1)[-1]
        geom_names = [model.geom(index).name.replace("/", "_") for index in range(model.ngeom)]
        button_name = SWITCH_BUTTON_PATH.replace("/", "_")
        button_ids = [
            index for index, name in enumerate(geom_names) if name == button_name or name.startswith(button_name + "_")
        ]
        jaw_geoms = np.array([f"_{duck_name}_" in name and "_jaw_soft_" in name for name in geom_names])
        if len(button_ids) != 1 or not jaw_geoms.any():
            raise ValueError(
                "The porch switch requires one native button collider and colliders on the press duck's jaw."
            )
        self._button_id = button_ids[0]
        self._jaw_geoms = wp.array(jaw_geoms, dtype=bool, device=self._solver.model.device)
        self._force = wp.zeros(1, dtype=float, device=self._solver.model.device)

    def inward_force(self) -> float:
        """Return the inward normal load carried by native jaw-to-face contacts."""
        data = self._solver.mjw_data
        contact = data.contact
        self._force.zero_()
        wp.launch(
            _measure_press,
            dim=contact.geom.shape[0],
            inputs=[
                self._button_id,
                self._jaw_geoms,
                int(self._solver.mjw_model.opt.cone),
                data.nacon,
                contact.geom,
                contact.frame,
                contact.friction,
                contact.dim,
                contact.efc_address,
                contact.worldid,
                contact.adhesion,
                data.efc.force,
                data.njmax,
                self._force,
            ],
            device=self._solver.model.device,
        )
        return float(self._force.numpy()[0])
