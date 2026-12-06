# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generate disjoint, physically achieved soil goals from two connected or separated strokes."""

import torch
from warm_start import assign, demonstration_action


def design_cases(case_ids, device):
    """Generate train, validation, test and novel parallel strokes in disjoint 100,000-ID blocks."""
    ids = torch.as_tensor(case_ids, dtype=torch.long, device="cpu")
    if ids.ndim != 1 or len(ids) == 0 or ids.min() < 0 or ids.max() >= 800_000:
        raise ValueError("Expected one or more case IDs between 0 and 799999.")
    wide = bool((ids >= 400_000).all())
    if not wide and (ids >= 400_000).any():
        raise ValueError("Collect the original and broad designs in separate batches.")
    dims = 14 if wide else 10
    design = torch.empty((len(ids), dims))
    for block, seed in enumerate((20261206, 601119, 803519, 392417, 819701, 871619, 741523, 618719)):
        selected = ids // 100_000 == block
        if selected.any():
            indices = ids[selected] % 100_000
            draw = torch.quasirandom.SobolEngine(dims, scramble=True, seed=seed).draw(int(indices.max()) + 1)
            design[selected] = draw[indices]
            # The four codes identify a left elbow, a right elbow, a fork, and two separate grooves.
            if block < 3:
                design[selected, 0] = (indices % 3).float()
            else:
                design[selected, 0] = 3.0 if block == 3 else (5.0 if block == 7 else 4.0)
    return design.to(device)


def composed_path(env, design, *, home=None):
    """Return the measured-reset poses for two passes with independent contact and lift phases."""
    home = env.tool_pose_e.clone() if home is None else home
    start = home[:, :3].clone()
    wide = design.shape[1] == 14
    start[:, :2] += (design[:, 1:3] - 0.5) * (0.044 if wide else 0.025)
    start[:, 2] = env.surface.flatten(1).median(1).values - (0.010 + 0.006 * design[:, 3])
    heading = (design[:, 4] - 0.5) * (0.95 if wide else 0.65)
    forward = torch.stack((heading.cos(), heading.sin()), 1)
    normal = torch.stack((-heading.sin(), heading.cos()), 1)

    def offset(point, direction, distance):
        return point + torch.nn.functional.pad(direction * distance[:, None], (0, 1))

    def above(point):
        return torch.cat((point[:, :2], home[:, 2:3] + 0.016), dim=1)

    junction = offset(start, forward, 0.034 + 0.014 * design[:, 5])
    angle = 0.85 + 0.43 * design[:, 6]
    left = forward * angle.cos()[:, None] + normal * angle.sin()[:, None]
    right = forward * angle.cos()[:, None] - normal * angle.sin()[:, None]
    end_a = offset(junction, left, 0.034 + 0.016 * design[:, 7])
    fork = design[:, :1] == 2
    parallel = design[:, :1] == 3
    end_a = torch.where(fork, end_a, junction)
    # For an elbow the first pass is one continuous segment with the same timing as the fork.
    mid_a = torch.where(fork, junction, torch.lerp(start, junction, 0.5))
    second_start = torch.where(parallel, offset(start, normal, 0.044 + 0.014 * design[:, 9]), junction)
    second_direction = torch.where(design[:, :1] == 0, left, right)
    second_direction = torch.where(parallel, forward, second_direction)
    end_b = offset(second_start, second_direction, 0.041 + 0.015 * design[:, 8])
    if wide:
        # The training design covers both sides of the first pass and relative angles from 18 to 76 degrees.
        # Its independent parallel panel sets the relative angle to zero.
        end_a = offset(start, forward, 0.032 + 0.026 * design[:, 5])
        mid_a = torch.lerp(start, end_a, 0.5)
        second_start = offset(start, forward, (design[:, 10] - 0.35) * 0.041)
        side = torch.where(design[:, 11] < 0.5, -1.0, 1.0)
        second_start = offset(second_start, normal, side * (0.025 + 0.044 * design[:, 9]))
        angle = (0.3142 + 1.012 * design[:, 6]) * torch.where(design[:, 12] < 0.5, -1.0, 1.0)
        angle = torch.where(design[:, 0] == 5, 0.0, angle)
        direction = forward * angle.cos()[:, None] + normal * angle.sin()[:, None]
        end_b = offset(second_start, direction, 0.034 + 0.024 * design[:, 8])
    return home[:, 3:], [
        (0, home[:, :3]),
        (17, above(start)),
        (38, start),
        (62, mid_a),
        (89, end_a),
        (104, above(end_a)),
        (120, above(second_start)),
        (140, second_start),
        (173, end_b),
        (192, above(end_b)),
        (216, above(end_b)),
    ]


@torch.no_grad()
def collect_composed(game, design):
    """Store training-time joint labels and both physical surface changes before clearing the tray."""
    env = game.unwrapped
    game.reset()
    initial = env.surface.clone()
    assign(env, initial + 0.10)
    rotation, path = composed_path(env, design)
    pixels = initial[0].numel()
    prefix, actions, positions = [], [], []
    for step in range(1, path[-1][0] + 1):
        x = env._get_observations()["policy"]
        prefix.append(x[:, : -2 * pixels].clone())
        action = demonstration_action(env, rotation, path, None, step)
        actions.append(action)
        game.step(action)
        positions.append(env.tool_pose_e[:, :3].clone())
        if step == 117:
            first = env.surface.clone()
        if step == path[-1][0] - 1:
            previous = env.surface.clone()
    surface = env.surface.clone()
    clearance = env._shaper_clearance(tops=None if hasattr(env, "training_window") else env.soil.height)
    valid = (
        (env.episode_length_buf == path[-1][0])
        & torch.isfinite(surface).all((1, 2))
        & ((surface - previous).abs().amax((1, 2)) <= 0.0015)
        & (clearance > 0.004)
        & ((first - initial).abs().mean((1, 2)) > 0.000015)
        & ((surface - first).abs().mean((1, 2)) > 0.000015)
    )
    return dict(
        prefix=torch.stack(prefix, 1),
        labels=torch.stack(actions, 1),
        initial_surface=initial,
        target=surface,
        first_pass_surface=first,
        valid=valid,
        clearance_m=clearance,
        tool_xyz=torch.stack(positions, 1),
    )
