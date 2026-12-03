# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Full-control tabletop with solver storage reserved per environment."""

from ..sand_shaping_env import FrankaSandShapeEnv
from ..sand_shaping_env_cfg import MPM_ENTRY


class BoundedFrankaWorkspace(FrankaSandShapeEnv):
    """Use a fixed MPM pool for either prescribed control replay or reinforcement learning."""

    def _configure_mpm(self) -> None:
        super()._configure_mpm()
        media = next(entry for entry in self.cfg.sim.physics.solver_cfg.entries if entry.name == MPM_ENTRY)
        names = ("max_active_cell_count", "max_leaf_node_count", "max_lower_node_count", "max_upper_node_count")
        for name, value in zip(names, self.cfg.sparse_reserve_per_world, strict=True):
            if value <= 0:
                raise ValueError(f"{name} per tabletop must be positive.")
            setattr(media.solver_cfg, name, value * self.cfg.scene.num_envs)

    def _capture_reset_material(self):
        # Each reset restores its source through the bounded tile archive.
        return None, None
