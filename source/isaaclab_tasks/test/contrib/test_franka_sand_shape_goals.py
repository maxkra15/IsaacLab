# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contracts for externally specified sand-shaping goals."""

import math

import numpy as np
import pytest
import torch

from isaaclab_tasks.contrib.franka_sand_shaping.goals import (
    heightmap_cell_centers,
    sample_achieved_displacements,
    sample_achieved_patterns,
    surface_displacement_from_strokes,
)
from isaaclab_tasks.contrib.franka_sand_shaping.overhead_observation import (
    pack_surface_observation,
    register_soil_depth,
    visible_surface,
)
from isaaclab_tasks.contrib.franka_sand_shaping.shape_task import SoilShapeTask

pytestmark = pytest.mark.kitless


def test_closed_berm_preserves_open_center_and_balances_cut():
    """An asymmetric pair must retain both features without creating material."""
    cells = heightmap_cell_centers((0.37, 0.72), (-0.17, 0.17), (16, 20), device="cpu")
    cut = [(0.435, -0.056), (0.610, -0.056), (0.525, -0.056), (0.525, -0.135)]
    fill_center = torch.tensor((0.548, 0.083))
    angles = torch.linspace(0.0, math.tau, 33)
    fill = fill_center + torch.stack((0.051 * angles.cos(), 0.047 * angles.sin()), dim=-1)

    target = surface_displacement_from_strokes(cells, cut, fill, 0.012, cut_radius=0.034, fill_radius=0.029)

    assert target.shape == (16, 20)
    assert target.min() < -0.004 and target.max() > 0.004
    radius = (cells - fill_center).norm(dim=-1)
    assert torch.count_nonzero(target[radius < 0.014]) == 0
    assert torch.count_nonzero(target[(radius > 0.038) & (radius < 0.060)] > 0.002) >= 8
    assert target.sum().abs() < 1.0e-7


def test_achieved_strokes_preserve_metric_separation_and_fit_both_work_areas():
    """A rectangular pixel grid must not stretch rotated pushes or overlap composite strokes."""
    cells = heightmap_cell_centers((0.37, 0.72), (-0.2, 0.2), (24, 40), device="cpu")
    dx, dy = (cells - torch.tensor([0.54, 0.0])).unbind(dim=-1)
    cut = (1 - ((dx + 0.030) / 0.023).square() - (dy / 0.033).square()).clamp_min(0)
    fill = (1 - ((dx - 0.030) / 0.023).square() - (dy / 0.033).square()).clamp_min(0)
    stroke = 0.012 * (fill - cut)
    levels = torch.tensor([0] + [3] * 64)
    goals, paired = sample_achieved_displacements(
        cells, stroke[None], levels, generator=torch.Generator().manual_seed(12)
    )
    assert torch.equal(goals[0], stroke)
    assert 0 < paired.sum() < len(goals) - 1
    # Every completed two-stroke target must exhibit both signed lobes in each region.
    halves = list(goals[paired].split(len(cells) // 2, dim=1))
    halves += [goals[~paired]]
    for values, grid in zip(halves, (*cells.chunk(2), cells), strict=True):
        signed = torch.stack(((-values).clamp_min(0), values.clamp_min(0)), dim=1)
        assert (signed.amax(dim=(2, 3)) > 0.006).all()
        means = (signed[..., None] * grid).sum((2, 3)) / signed.sum((2, 3))[..., None]
        separation = (means[:, 1] - means[:, 0]).norm(dim=-1)
        assert (separation - 0.060).abs().max() < 0.004
    assert not goals[:, [0, -1]].any()
    assert not goals[:, :, [0, -1]].any()


def test_staged_goals_preserve_previous_work_and_remain_reachable():
    """A new stage must add both signs of work without erasing a separated earlier stroke."""
    cells = heightmap_cell_centers((0.24, 0.80), (-0.35, 0.35), (28, 32), device="cpu")
    first = torch.zeros(28, 32)
    first[6:9, 6:9] = -0.014
    first[6:9, 9:12] = 0.012
    second = first.roll(11, dims=0)
    library = torch.stack((first, first + second))[None]
    reachable = cells.norm(dim=-1) <= 0.78
    goals = sample_achieved_patterns(cells, library, 64, reachable, generator=torch.Generator().manual_seed(37))
    assert len(torch.unique(goals.flatten(1), dim=0)) > 32
    assert not (goals[..., ~reachable] != 0).any()
    increment = goals[:, 1] - goals[:, 0]
    assert (increment.amin(dim=(1, 2)) < -0.002).all() and (increment.amax(dim=(1, 2)) > 0.002).all()
    assert increment[goals[:, 0].abs() > 0.003].abs().max() < 0.002


def test_map_goals_are_volume_balanced_and_heldout_cases_repeat_across_seeds():
    cells = heightmap_cell_centers((0.23, 0.79), (-0.35, 0.35), (28, 32), device="cpu")
    ids = torch.arange(128)
    bed = torch.full((len(ids), 28, 32), 0.095)
    tips = torch.tensor((0.49, 0.0)).expand(len(ids), 2)
    targets = []
    for split, seed, shift in (("train", 29, 0.0), ("heldout", 19, 0.0), ("heldout", 41, 0.02)):
        task = SoilShapeTask(cells, len(ids), seed=seed, split=split, discount=0.99)
        task.reset(ids, bed, tips + shift, case_ids=ids)
        delta = task.target - bed
        assert (delta.amax((1, 2)) > 0.002).all() and (delta.amin((1, 2)) < -0.002).all()
        assert delta.sum((1, 2)).abs().max() < 1.0e-6
        assert len(delta.flatten(1).unique(dim=0)) == len(ids)
        assert not delta[:, [0, -1]].any() and not delta[:, :, [0, -1]].any()
        targets.append(delta)
    assert torch.equal(targets[1], targets[2]) and not torch.equal(targets[0], targets[1])


def test_dense_map_return_rejects_cycles_and_only_pays_persistent_final_shape():
    cells = heightmap_cell_centers((0.23, 0.79), (-0.35, 0.35), (28, 32), device="cpu")
    gamma = 0.99
    task = SoilShapeTask(cells, 4, seed=31, split="train", discount=gamma)
    ids = torch.arange(4)
    bed = torch.full((4, 28, 32), 0.095)
    tips = torch.tensor((0.49, 0.0)).expand(4, 2)
    task.reset(ids, bed, tips)
    desired = task.target - bed
    true = torch.ones(4, dtype=torch.bool)
    false = ~true
    total = torch.zeros(4)
    # Make partial progress, spoil the starting bed, recover it, then repeat the original progress.
    for i, fraction in enumerate((0.42, -8.0, -3.0, 0.0, 0.42)):
        reward, success = task.advance(bed + fraction * desired, true, true, false, false)
        total += gamma**i * reward
        assert not success.any()
        if i == 2:
            assert (reward > 0.05).all()  # Recovery is learnable even after severe damage.
        if i == 3:
            torch.testing.assert_close(total, torch.zeros(4), atol=2e-6, rtol=0)
    # A settled partial goal, invalid exit, trapped tool, and actual completed shape.
    fraction = torch.tensor((0.42, 0.42, 0.42, 0.80))
    reward, success = task.advance(bed + fraction[:, None, None] * desired, ids != 2, true, ids == 1, ids != 3)
    total += gamma**5 * reward
    torch.testing.assert_close(total, gamma**6 * torch.tensor((0.42, -1.0, -1.0, 0.80)), atol=2e-6, rtol=0)
    assert torch.equal(success, ids == 3)
    metrics = task.metrics(success, ids == 1)
    task.reset(ids[:2], bed, tips)
    assert metrics["shape_error_m"][0] < metrics["shape_initial_error_m"][0]
    reward, _ = task.advance(bed, true, true, false, false)
    torch.testing.assert_close(reward[:2], torch.zeros(2), atol=2e-6, rtol=0)


def test_measured_training_targets_leave_heldout_geometry_untouched(tmp_path):
    cells = heightmap_cell_centers((0.23, 0.79), (-0.35, 0.35), (28, 32), device="cpu")
    ids = torch.arange(96)
    bed = torch.zeros(len(ids), 28, 32)
    tips = torch.tensor((0.49, 0.0)).expand(len(ids), 2)
    changes = torch.zeros(2, 28, 32)
    changes[:, 7, 12] = torch.tensor((0.008, 0.014))
    changes[:, 7, 21] = -changes[:, 7, 12]
    bank = tmp_path / "training.npz"
    np.savez(bank, displacements_m=changes.numpy())
    for split in ("train", "heldout"):
        baseline = SoilShapeTask(cells, len(ids), seed=42, split=split, discount=0.99)
        mixed = SoilShapeTask(cells, len(ids), seed=42, split=split, discount=0.99, training_goals_file=str(bank))
        for task in (baseline, mixed):
            task.reset(ids, bed, tips, case_ids=ids)
        measured = mixed.family == 5
        torch.testing.assert_close(mixed.target[~measured], baseline.target[~measured])
        if split == "train":
            torch.testing.assert_close(mixed.target[measured].unique(dim=0), changes)
            assert (~measured).any()
        else:
            assert not measured.any()


def test_composite_completion_requires_both_regions_and_clears_on_partial_reset(tmp_path):
    """Lifting after the larger pass must not complete a physically composed goal."""
    cells = heightmap_cell_centers((0.23, 0.79), (-0.35, 0.35), (28, 32), device="cpu")
    first = torch.zeros(1, 28, 32)
    first[:, 8, 8:10] = -0.012
    first[:, 9, 8:10] = 0.012
    target = first.clone()
    target[:, 15, 18:20] = -0.006
    target[:, 16, 18:20] = 0.006
    bank = tmp_path / "composed.npz"
    np.savez(bank, displacements_m=target.numpy(), first_pass_displacements_m=first.numpy())
    task = SoilShapeTask(cells, 32, seed=42, split="train", discount=0.99, training_goals_file=str(bank))
    ids = torch.arange(32)
    bed = torch.zeros_like(task.target)
    tips = torch.tensor((0.49, 0.0)).expand(32, 2)
    task.reset(ids, bed, tips, case_ids=ids)
    measured = ids[task.family == 5]
    procedural = ids[task.family != 5]
    assert len(measured) >= 2 and len(procedural) >= 1
    after_first = task.target.clone()
    after_first[measured] = first
    clear = torch.ones(32, dtype=torch.bool)
    false = ~clear
    _, success = task.advance(after_first, clear, clear, false, false)
    assert (task.progress[measured] > 0.55).all()
    assert not success[measured].any() and success[procedural].all()
    # Replace a single tray's target with a procedural case; neighbors keep the two-region rule.
    changed = measured[:1]
    task.reset(changed, bed, tips, case_ids=procedural[:1])
    after_first[changed] = task.target[changed]
    _, success = task.advance(after_first, clear, clear, false, false)
    assert success[changed].item() and not success[measured[1:]].any()
    _, success = task.advance(task.target, clear, clear, false, false)
    assert success.all()


def test_overhead_measurement_uses_finite_viewing_ray():
    """An arm crossing the line of sight hides soil. An arm behind the bed cannot hide it."""
    surface = torch.full((2, 1, 3), 0.1)
    cells = torch.tensor([[[0.0, 0.0], [0.3, 0.0], [0.8, 0.0]]])
    links = torch.zeros((2, 8, 3))
    links[0, :, 2] = 0.6
    links[1, :, 2] = -0.5
    links[:, 0, 1] = -0.15
    links[:, 1:, 1] = 0.15
    tip = torch.tensor([[-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).expand(2, -1)

    height, valid = visible_surface(surface, cells, links, tip, camera_position=(0, 0, 1), fov_deg=(64, 64))

    assert valid.tolist() == [[[False, True, False]], [[True, True, False]]]
    torch.testing.assert_close(height, torch.tensor([[[0.0, 0.1, 0.0]], [[0.1, 0.1, 0.0]]]))


def test_camera_goal_remains_visible_when_soil_depth_is_missing():
    """An external depth sensor may deliver NaN even when its supplied mask claims a return."""
    q = torch.zeros((1, 7))
    height = torch.tensor([[[0.08, 0.04, float("nan")]]])
    target = torch.tensor([[[0.06, 0.08, 0.04]]])
    valid = torch.tensor([[[True, False, True]]])

    observation = pack_surface_observation(q, q, q, q, height, target, valid, datum=0.06)

    torch.testing.assert_close(observation[0, 28:], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, 0.0]))


def test_register_metric_soil_depth_into_tray():
    """Known optical-axis depths and a downward-facing translated camera determine tray cell and height."""
    depth = torch.tensor([[0.8, 0.7, 0.9, 0.9], [0.8, float("nan"), 0.8, 0.9]])
    soil = torch.tensor([[True, False, True, True], [True, True, False, True]])
    intrinsics = torch.diag(torch.tensor([10.0, 10.0, 1.0]))
    camera_to_tray = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
    camera_to_tray[:3, 3] = torch.tensor([0.25, 0.125, 1.0])

    height, valid = register_soil_depth(
        depth, intrinsics, camera_to_tray, soil, bed_x=(0.2, 0.5), bed_y=(-0.025, 0.175), shape=(2, 3)
    )

    assert valid.tolist() == [[True, False, False], [True, False, True]]
    torch.testing.assert_close(height, torch.tensor([[0.2, 0.0, 0.0], [0.2, 0.0, 0.1]]))
