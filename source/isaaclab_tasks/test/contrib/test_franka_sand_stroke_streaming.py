# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Material conservation and isolation across staggered resets of the streamed tabletop."""

from isaaclab.test.utils import DeviceScope, launch_test_simulation, test_devices

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import (
    MPM_ENTRY,
    FrankaSandShapeWorkspaceEnvCfg,
    configure_sand_resolution,
)

launch_test_simulation(FrankaSandShapeWorkspaceEnvCfg())

import gymnasium as gym
import numpy as np
import pytest
import torch
from newton.solvers import SolverImplicitMPM

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

pytestmark = [
    pytest.mark.kitless,
    pytest.mark.skipif(not hasattr(SolverImplicitMPM, "set_particle_sleeping"), reason="Requires native MPM activity"),
]


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_streamed_reset_restores_only_the_expired_world(device, tmp_path):
    full_task = "IsaacContrib-Franka-SandShape-Workspace"
    full = parse_env_cfg(full_task, device=device, num_envs=1)
    full.seed = 831
    # The deeper bed needs two samples per voxel edge to leave quiet columns eligible for archiving.
    full.scene.media.spawn.particles_per_cell = 2
    configure_sand_resolution(full, 0.009)
    with gym.make(full_task, cfg=full) as reference:
        reference.reset(seed=831)
        flat = reference.unwrapped.get_shape_reset_snapshot()
    # Give the surviving world a measurable change without relying on drift in settled sand.
    tray = full.scene.trays.spawn
    x, y, z = flat["particles"][:, :3].T
    moving = (
        (np.abs(x - sum(tray.bed_x) / 2) < 0.02)
        & (np.abs(y - sum(tray.bed_y) / 2) < 0.02)
        & (z > tray.sand_top_z - 0.01)
    )
    assert moving.any()
    flat["particles"][moving, 5] = 0.4
    source = tmp_path / "flat.npz"
    np.savez(source, **flat)

    task = "IsaacContrib-Franka-SandStroke-GpuWindow"
    cfg = parse_env_cfg(task, device=device, num_envs=2)
    cfg.seed = 831
    cfg.flat_state_file = str(source)
    cfg.footprint_capacity = 12_000
    # Allow all particles to be live so paging capacity does not interfere with the reset isolation check.
    cfg.window_particle_capacity = len(flat["particles"])
    reference_mpm = next(entry.solver_cfg for entry in full.sim.physics.solver_cfg.entries if entry.name == MPM_ENTRY)
    cfg.sparse_reserve_per_world = (
        reference_mpm.max_active_cell_count,
        reference_mpm.max_leaf_node_count,
        reference_mpm.max_lower_node_count,
        reference_mpm.max_upper_node_count,
    )
    cfg.initial_site_limit = 512
    with gym.make(task, cfg=cfg) as game:
        env = game.unwrapped
        game.reset(seed=831)
        initial = env.surface.clone()
        assert all(world["cold_particles"] > 0 for world in env.training_window.stats()["worlds"])
        hold = torch.zeros(game.action_space.shape, device=device)
        game.step(hold)
        env.episode_length_buf[0] = env.max_episode_length - 2
        _, _, terminated, truncated, _ = game.step(hold)
        assert not terminated.any() and truncated.tolist() == [True, False]
        torch.testing.assert_close(env.surface[0], initial[0], rtol=0, atol=1e-6)
        assert (env.surface[1] - initial[1]).abs().max() > 1e-5

        worlds = env.training_window.stats()["worlds"]
        assert all(world["total_particles"] == len(flat["particles"]) for world in worlds)
