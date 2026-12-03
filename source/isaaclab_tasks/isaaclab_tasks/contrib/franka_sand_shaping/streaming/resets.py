# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare shared material snapshots and their success-guided reset sampler."""

import numpy as np
import torch

from isaaclab.envs.reset import ResetStateSampler

from ..shape_reset_bank import load_shape_reset_bank
from .substrate import Substrate


def load_reset_sources(env, window, goals, bank_path, flat_path):
    """Store the canonical flat arm and optionally register the recorded physical bank on the GPU."""
    if goals is not None:
        library = np.load(goals, mmap_mode="r", allow_pickle=False)
        if library.ndim != 4:
            raise ValueError("The physical reset bank requires a staged heightfield library.")
        env.cfg.goal_library_file = goals
        env.cfg.pattern_stages = library.shape[1]
        env._init_shape_goals()
    with np.load(flat_path, allow_pickle=False) as flat:
        layout = flat["bed_layout"]
        height = flat["surface"] if "surface" in flat else flat["flat_surface"]
        env._flat_arm_reset = {
            key: torch.as_tensor(flat[key], device=env.device)
            for key in ("joint_position", "joint_velocity", "joint_target", "action")
        }
    env._settled_surface.copy_(torch.as_tensor(height, device=env.device))
    env._episode_flat_surface.copy_(env._settled_surface)
    if bank_path is None:
        return
    # Validate the complete archive on the host. Only small arm and goal-index arrays belong on the GPU.
    host = load_shape_reset_bank(
        bank_path, env._goal_library.cpu(), layout, window.reference_particle_count, len(env._joint_ids)
    )
    bank = {
        name: host.pop(name).to(env.device)
        for name in ("joint_position", "joint_velocity", "joint_target", "action", "flat_surface", "goal_index")
    }
    rows = len(bank["goal_index"])
    centers = [None] * rows
    if window.compact_sources:
        # The certified snapshots store joints. Use the registered robot FK and tool transform to
        # resolve the actual starting patch once per source, then restore the scene before stepping it.
        current = env.robot.data.joint_pos.torch.clone()
        all_ids = torch.arange(env.num_envs, device=env.device)
        try:
            for first in range(0, rows, env.num_envs):
                n = min(rows - first, env.num_envs)
                q = current[:n].clone()
                q[:, env._joint_ids] = bank["joint_position"][first : first + n]
                env.robot.write_joint_position_to_sim_index(position=q, env_ids=all_ids[:n])
                centers[first : first + n] = env.tool_pose_e[:n, :2].detach().cpu().numpy().copy()
        finally:
            env.robot.write_joint_position_to_sim_index(position=current, env_ids=all_ids)
            _ = env.robot.data.body_link_pose_w
    labels = []
    for row in range(rows):
        source = Substrate({name: arr[row] for name, arr in host.items()}, window.radius)
        labels.append(window.register_source(source, initial_xy=centers[row]))
    env._source_ids = torch.tensor(labels, dtype=torch.int32, device=env.device)
    env._shape_reset_bank = bank
    sampler_cfg = env.cfg.reset_bank_sampler.replace(seed=env._goal_rng.initial_seed())
    env._shape_bank_sampler = ResetStateSampler(sampler_cfg, env.num_envs, rows, env.device)
