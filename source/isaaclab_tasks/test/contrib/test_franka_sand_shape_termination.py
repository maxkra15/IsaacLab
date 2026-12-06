# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sand-shaping controls, success and resets through the training environment."""

from isaaclab.test.utils import DeviceScope, launch_test_simulation, test_devices

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import FrankaSandShapeWorkspaceEnvCfg

ENV_CFG = FrankaSandShapeWorkspaceEnvCfg()
launch_test_simulation(ENV_CFG)

import pytest
import torch
import warp as wp
from newton.solvers import SolverImplicitMPM

from isaaclab.utils import clone
from isaaclab.utils.math import quat_apply

from isaaclab_tasks.contrib.franka_sand_shaping.height_field_env import FrankaHeightFieldEnv, FrankaHeightFieldEnvCfg
from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env import FrankaSandShapeEnv
from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import MPM_ENTRY

pytestmark = [pytest.mark.kitless, pytest.mark.integration]


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_first_matching_frame_can_finish_beside_a_taller_berm(device):
    cfg = clone(ENV_CFG)
    cfg.sim.device = device
    env = FrankaSandShapeEnv(cfg)
    try:
        env.reset(seed=831)
        ids = torch.arange(env.num_envs, device=device)
        grains = env.media.data.particle_pos_w.torch.clone() - env.scene.env_origins[:, None]
        x, y, z = grains.unbind(-1)
        # Transfer a top layer between two patches at the far end of the tray.
        patch = (x > 0.62) & (y > -0.12) & (y < -0.06) & (z > 0.042)
        grains[patch] += grains.new_tensor((0.0, 0.18, 0.026))
        env.media.write_particle_pos_to_sim_index(grains + env.scene.env_origins[:, None], env_ids=ids)
        env._update_surface()
        delta = env.surface - env._settled_surface
        assert delta.amin() < -0.01 and delta.amax() > 0.01
        assert env.surface.amax() + env._bed_floor_z > env.tool_pose_e[0, 2]
        env._sample_shape_goals(ids, delta)

        terminated, timed_out = env._get_dones()
        assert terminated.item() and not timed_out.item()
        assert env._shape_success.item()

        # A single airborne grain beside the flange is omitted by the policy heightmap,
        # but the complete tool still has to clear it.
        tip, orientation = env.tool_pose_e[0].split((3, 4))
        grains[0, 0] = tip + quat_apply(orientation, grains.new_tensor((0.0, 0.0, 0.106)))
        env.media.write_particle_pos_to_sim_index(grains + env.scene.env_origins[:, None], env_ids=ids)
        terminated, _ = env._get_dones()
        assert env._shape_matches_goal().item()
        assert env._shape_surface_motion.item() < 0.0005 and not env._invalid.item()
        assert not terminated.item()
    finally:
        env.close()


@pytest.mark.skipif(not hasattr(SolverImplicitMPM, "set_particle_working_set"), reason="Requires native MPM paging")
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_paged_training_resets_all_worlds_and_individual_worlds(device):
    cfg = clone(ENV_CFG)
    cfg.sim.device = device
    cfg.scene.num_envs = 2
    cfg.training_mpm_mode = "paged"
    cfg.streaming_page_size = 64
    # Grains near the rim of an enlarged bed must survive ordinary and partial resets.
    cfg.scene.trays.spawn.bed_x = (0.37, 0.99)
    env = FrankaSandShapeEnv(cfg)
    try:
        env.reset(seed=831)
        action = torch.zeros((env.num_envs, cfg.action_space), device=device)
        obs, _, terminated, truncated, _ = env.step(action)
        assert torch.isfinite(obs["policy"]).all() and not (terminated | truncated).any()
        solver = env.sim.backend_manager.backend.solver.solver(MPM_ENTRY)
        # A simultaneous reset requests all pages, including the partial final page.
        assert wp.to_torch(solver.particle_working_set_required_count).item() >= solver.model.particle_count

        # Expire just one world and keep the neighboring world's episode age.
        other_age = env.episode_length_buf[1].item()
        env.episode_length_buf[0] = env.max_episode_length - 2
        _, _, _, truncated, _ = env.step(action)
        assert truncated.tolist() == [True, False]
        assert solver.particle_working_set_capacity >= solver.model.particle_count
        obs, reward, _, _, _ = env.step(action)
        assert env.episode_length_buf.tolist() == [1, other_age + 2]
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
    finally:
        env.close()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_absolute_joint_angle_reaches_and_holds_the_requested_reference(device):
    cfg = FrankaHeightFieldEnvCfg()
    cfg.sim.device = device
    cfg.scene.num_envs = 1
    cfg.absolute_joint_positions = True
    cfg.integrate_joint_targets = False
    cfg.joint_position_step = 0.025
    cfg.tool_speed_limit = 0.0
    cfg.overhead_camera_position = (0.51, 0.0, 0.85)
    env = FrankaHeightFieldEnv(cfg)
    try:
        obs, _ = env.reset(seed=831)
        start = obs["policy"][:, :7].clone()
        assert start[0, 5] > 1.0  # This radian target must survive the normalized action boundary.
        target = start.clone()
        target[:, 5] += 0.05
        for offset in (0.025, 0.05, 0.05):
            obs, _, terminated, truncated, _ = env.step(target)
            assert not (terminated | truncated).any()
            q, tracking = obs["policy"][:, :7], obs["policy"][:, 14:21]
            command = q + tracking * cfg.joint_position_step
            expected = start.clone()
            expected[:, 5] += offset
            torch.testing.assert_close(command, expected, atol=2e-5, rtol=0)
    finally:
        env.close()
