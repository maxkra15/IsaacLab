# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit a native seven-joint actor to physically achieved, hindsight-relabeled soil surfaces."""

import argparse
import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.utils.utils import CudaGraphCallable
from tensordict import TensorDict

from isaaclab.app import launch_simulation
from isaaclab.utils.math import quat_box_minus, skew_symmetric_matrix

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


def stroke_design(n, seed, device, curves):
    """Generate independent training strokes and, for curves, withheld opposite-bend pairs."""
    if curves:
        if n % 2:
            raise ValueError("An even number of trays is required for mirrored curve pairs.")
        pair_count = max(1, n // 10)
        train_n = n - 2 * pair_count
        heldout_seed = 710_213
        train_seed = seed % 2**32
        if train_seed == heldout_seed:
            train_seed += 1
        dtrain = torch.quasirandom.SobolEngine(7, scramble=True, seed=train_seed).draw(train_n)
        # Equal numbers of each bend in an independent Sobol dimension, plus 25% straight retention examples.
        ds = dtrain[:, 5]
        dtrain[:, 5] = torch.where(ds < 0.375, -1.0, torch.where(ds < 0.75, 1.0, 0.0))
        dtest = (
            torch.quasirandom.SobolEngine(7, scramble=True, seed=heldout_seed).draw(pair_count).repeat_interleave(2, 0)
        )
        dtest[:, 5] = torch.tensor([-1.0, 1.0]).repeat(pair_count)
        design = torch.cat((dtrain, dtest), 0).to(device)
    else:
        design = torch.quasirandom.SobolEngine(5, scramble=True, seed=seed).draw(n).to(device)
        train_n = 3 * n // 4
    # Vary length and depth. Keep starts near the TCP and headings within 21.6 degrees of forward.
    design[:, :2] = 0.5 + (design[:, :2] - 0.5) * 0.12
    design[:, 3] = 0.5 + (design[:, 3] - 0.5) * 0.12
    return design, train_n


def demonstrated_path(env, design):
    """Request a short contact motion from the generator. The student sees only its realized height map."""
    home = env.tool_pose_e.clone()
    start = home[:, :3].clone()
    start[:, :2] += (design[:, :2] - 0.5) * 0.055
    start[:, 2] = env.surface_in_tray_frame.flatten(1).median(1).values - (0.006 + 0.010 * design[:, 2])
    end = start.clone()
    angle = (design[:, 3] - 0.5) * 2.0 * math.pi
    direction = torch.stack((angle.cos(), angle.sin()), -1)
    end[:, :2] += (0.032 + 0.041 * design[:, 4:5]) * direction
    approach, retreat = start.clone(), end.clone()
    approach[:, 2] = retreat[:, 2] = home[:, 2] + 0.016
    # Time is in 30 Hz control steps. The last hold lets the column flux settle.
    bend = None
    if design.shape[1] == 7:
        sag = (0.016 + 0.008 * design[:, 6:7]) * design[:, 5:6].sign()
        normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
        bend = torch.nn.functional.pad(normal * sag, (0, 1))
    knots = [(0, home[:, :3]), (28, approach), (54, start), (104, end), (132, retreat), (216, retreat)]
    return home[:, 3:], knots, bend


def demonstration_action(env, rotation, path, bend, step):
    """Translate demonstrated tool waypoints into normalized Panda joint-position increments."""
    i = next(i for i in range(1, len(path)) if step <= path[i][0])
    t0, p0 = path[i - 1]
    t1, p1 = path[i]
    fraction = (step - t0) / (t1 - t0)
    u = fraction * fraction * (3 - 2 * fraction)
    desired = torch.lerp(p0, p1, u)
    if bend is not None and t0 == 54 and t1 == 104:
        desired = desired + 4 * u * (1 - u) * bend
    pose = env.tool_pose_e
    jac = env.robot.data.body_link_jacobian_w.torch[:, env._flange_id - 1, :, env._joint_ids]
    flange = env.robot.data.body_link_pose_w.torch[:, env._flange_id, :3] - env.scene.env_origins
    j = torch.cat((jac[:, :3] - skew_symmetric_matrix(pose[:, :3] - flange) @ jac[:, 3:], jac[:, 3:]), 1)
    error = 0.55 * torch.cat((desired - pose[:, :3], quat_box_minus(rotation, pose[:, 3:])), -1)
    damping = torch.eye(6, device=env.device) * 0.003
    dq = (j.mT @ torch.linalg.solve_ex(j @ j.mT + damping, error[:, :, None]).result).squeeze(-1)
    joint = env.robot.data.joint_pos.torch[:, env._joint_ids]
    return ((joint + dq - env._joint_target) / env.cfg.joint_position_step).clamp(-1, 1)


def assign(env, target):
    task = env.shape_task
    task.target.copy_(target)
    task.initial_error_mm.copy_((target - env.surface_in_tray_frame).abs().mean((1, 2)) * 1000)
    task.error_mm.copy_(task.initial_error_mm)
    task._potential.zero_()
    task.progress.zero_()
    task.invalid.zero_()


def act(actor, observation):
    return actor(TensorDict({"policy": observation}, batch_size=[len(observation)]))


@torch.no_grad()
def collect(game, design):
    """Collect joint labels before physics, then substitute the future settled surface into each observation."""
    env = game.unwrapped
    game.reset()
    reference = env.surface_in_tray_frame.clone()
    pixels = reference[0].numel()
    rotation, path, bend = demonstrated_path(env, design)
    # Suppress success resets during data collection. This arbitrary sentinel never enters a student's dataset.
    assign(env, reference + 0.10)
    obs, labels = [], []
    trace = {}
    for step in range(1, path[-1][0] + 1):
        x = env._get_observations()["policy"]
        y = demonstration_action(env, rotation, path, bend, step)
        obs.append(x)
        labels.append(y)
        game.step(y)
        if step in (54, 79, 104):
            trace[step] = env.tool_pose_e[:, :2].clone()
    chord = trace[104] - trace[54]
    cross = (trace[79][:, 1] - trace[54][:, 1]) * chord[:, 0] - (trace[79][:, 0] - trace[54][:, 0]) * chord[:, 1]
    actual_sag = cross / chord.norm(dim=1).clamp_min(1e-6)
    target = env.surface_in_tray_frame.clone()
    valid = (
        (env.episode_length_buf == path[-1][0])
        & torch.isfinite(target).all((1, 2))
        & ((target - (0.05 * obs[-1][:, -2 * pixels : -pixels]).reshape_as(target)).abs().amax((1, 2)) <= 0.0015)
        & (env._shaper_clearance(tops=None if hasattr(env, "training_window") else env.soil.height) > 0.004)
        & ((target - reference).abs().mean((1, 2)) > 0.000015)
    )
    x = torch.stack(obs, dim=1)
    x[:, :, -pixels:] = (target.flatten(1)[:, None] - 0.05 * x[:, :, -2 * pixels : -pixels]) / 0.02
    return x, torch.stack(labels, dim=1), target, valid, actual_sag


def height_basis(env, *, wide=False):
    """Project the requested absolute height surface into overlapping spatial averages and retain phase."""
    cells = env._cells.flatten(0, 1)
    x, y = torch.meshgrid(
        torch.linspace(0.40, 0.64, 13 if wide else 8, device=env.device),
        torch.linspace(-0.17 if wide else -0.12, 0.15 if wide else 0.10, 17 if wide else 8, device=env.device),
        indexing="ij",
    )
    centers = torch.stack((x, y), -1).flatten(0, 1)
    sigma = 0.012 if wide else 0.018
    weights = torch.exp(-torch.cdist(centers, cells).square() / (2 * sigma**2))
    weights /= weights.sum(1, keepdim=True)
    n, pixels = weights.shape
    base = env.shape_task.observation_size(env.cfg.heightmap_shape) - 2 * pixels
    matrix = cells.new_zeros((1 + n, base + 2 * pixels))
    matrix[0, base - 1] = 1.0  # remaining episode fraction
    # Observations contain surface/0.05 and (target-surface)/0.02.
    matrix[1:, base : base + pixels] = 2.5 * weights
    matrix[1:, -pixels:] = weights
    return matrix


def fit_phase_policy(
    actor, x, y, env, updates, *, home_joint=None, anneal=False, targets=None, wide=False, observe_surface=False
):
    """Predict absolute joint references from phase and the requested map, then apply observed joint feedback."""
    basis = height_basis(env, wide=wide)
    if observe_surface:
        if targets is not None:
            raise ValueError("Surface feedback requires full trajectory observations.")
        # A separate projection retains the current bed when measured height and target residual are combined.
        measured_surface = basis[1:].clone()
        pixels = env.surface[0].numel()
        measured_surface[:, -pixels:] = 0
        basis = torch.cat((basis, measured_surface))
    if targets is None:
        measured = x.flatten(0, 1) @ basis.T
    else:
        # The sum of the observed height and signed residual equals the same absolute target at each step.
        # Project it once per trajectory when only the proprioceptive prefix was collected.
        pixels = targets[0].numel()
        flat = targets.flatten(1) / 0.02
        spatial = flat @ basis[1:, -pixels:].T
        measured = torch.cat((x[:, :, -1:], spatial[:, None].expand(-1, x.shape[1], -1)), dim=2).flatten(0, 1)
    x, y = x.flatten(0, 1), y.flatten(0, 1)
    c = env.cfg.joint_position_step
    home = (env._initial_arm["joint_position"] if home_joint is None else home_joint).flatten()
    commanded = (x[:, :7] - home) / c + x[:, 14:21]
    absolute_joint = commanded + y
    center, spread = measured.mean(0), measured.std(0).clamp_min(0.01)
    features = (measured - center) / spread
    joint_center, joint_scale = absolute_joint.mean(0), absolute_joint.std(0).clamp_min(0.01)
    labels = (absolute_joint - joint_center) / joint_scale
    # Reserve seven channels at both hidden layers for exact joint tracking feedback.
    first, second, output = actor.mlp[0], actor.mlp[2], actor.mlp[4]
    a, b = first.out_features - 7, second.out_features - 7
    network = torch.nn.Sequential(
        torch.nn.Linear(len(basis), a),
        torch.nn.ELU(),
        torch.nn.Linear(a, b),
        torch.nn.ELU(),
        torch.nn.Linear(b, 7),
    ).to(env.device)
    rate = torch.tensor(5e-4, device=env.device) if anneal else 5e-4
    optimizer = torch.optim.Adam(network.parameters(), lr=rate, capturable=True)

    def update():
        idx = torch.randint(len(x), (512,), device=x.device)
        loss = (network(features[idx]) - labels[idx]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"loss": loss.detach()}

    captured = CudaGraphCallable(update, env.device)
    for step in range(updates):
        if anneal and step in (updates // 2, 3 * updates // 4):
            rate.mul_(0.25)
        loss = captured()["loss"]
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        first.weight[:a] = network[0].weight @ (basis / spread[:, None])
        first.bias[:a] = network[0].bias - network[0].weight @ (center / spread)
        identity = torch.eye(7, device=env.device)
        # Positive ELU arguments pass (q_ref - q_home)/step through both layers exactly.
        first.weight[a:, :7] = identity / c
        first.weight[a:, 14:21] = identity
        first.bias[a:] = 100.0 - home / c
        second.weight.zero_()
        second.bias.zero_()
        second.weight[:b, :a] = network[2].weight
        second.bias[:b] = network[2].bias
        second.weight[b:, a:] = identity
        output.weight[:7].zero_()
        output.weight[:7, :b] = joint_scale[:, None] * network[4].weight
        output.weight[:7, b:] = -identity
        output.bias[:7] = 100.0 + joint_center + joint_scale * network[4].bias

    def prediction(sample):
        features = (sample @ basis.T - center) / spread
        q = (sample[:, :7] - home) / c + sample[:, 14:21]
        return torch.tanh(joint_center + joint_scale * network(features) - q)

    return float(loss), prediction


@torch.no_grad()
def score(
    game,
    actor,
    target,
    chosen,
    case_ids,
    condition,
    design,
    output,
    *,
    path_builder=demonstrated_path,
    snapshot_at=None,
    pass_reference=None,
):
    env = game.unwrapped
    game.reset()
    assign(env, target)
    if pass_reference is not None:
        env.shape_task.set_pass_reference(env.surface_in_tray_frame, pass_reference, target)
    before = env.shape_task.initial_error_mm.clone()
    start = env.surface_in_tray_frame.clone()
    achieved = start.clone()
    controls = torch.zeros_like(before, dtype=torch.long)
    done = torch.zeros_like(chosen)
    final = torch.zeros_like(before)
    success = torch.zeros_like(done)
    invalid = torch.zeros_like(done)
    rotation, path, bend = path_builder(env, design) if condition == "teacher" else (None, None, None)
    permuted = target.clone()
    if condition == "shuffled":
        permuted[chosen] = target[chosen].roll(1, 0)
    elif condition == "opposite_bend":
        # Reserved locations, heading, curvature magnitude and depth are identical within each sign-swapped pair.
        pair = target[chosen].reshape(-1, 2, *target.shape[1:]).flip(1).reshape(-1, *target.shape[1:])
        permuted[chosen] = pair
    for step in range(1, env.max_episode_length + 1):
        x = env._get_observations()["policy"]
        if condition in ("shuffled", "opposite_bend"):
            x[:, -target[0].numel() :] = ((permuted - env.surface_in_tray_frame) / 0.02).flatten(1)
        if condition == "teacher":
            a = demonstration_action(env, rotation, path, bend, min(step, path[-1][0]))
        else:
            a = torch.zeros_like(env._actions) if condition == "zero" else act(actor, x)
        _, _, terminated, timed_out, info = game.step(a)
        ended = (terminated | timed_out) & ~done
        final.copy_(torch.where(ended, info["shape_error_m"] * 1000, final))
        pixels = start[0].numel()
        terminal = 0.05 * info["final_obs"]["policy"][:, -2 * pixels : -pixels].reshape_as(start)
        achieved.copy_(torch.where(ended[:, None, None], terminal, achieved))
        controls.masked_fill_(ended, step)
        success |= ended & info["shape_success"]
        invalid |= ended & info["shape_invalid"]
        done |= ended
        if step == snapshot_at:
            snapshot = torch.where(done[:, None, None], achieved, env.surface_in_tray_frame).clone()
    if not done.all():
        raise RuntimeError("The rollout did not return one endpoint per case.")
    torch.testing.assert_close(
        (achieved - target).abs().mean((1, 2))[chosen] * 1000, final[chosen], rtol=1e-4, atol=2e-5
    )
    arrays = dict(
        initial_surface=start,
        final_surface=achieved,
        target=target,
        initial_mae_mm=before,
        final_mae_mm=final,
        success=success,
        invalid=invalid,
        controls=controls,
    )
    if snapshot_at is not None:
        arrays["first_pass_surface"] = snapshot
    np.savez_compressed(
        output / f"{condition}.npz",
        case_id=case_ids[chosen].cpu().numpy(),
        **{name: array[chosen].cpu().numpy() for name, array in arrays.items()},
    )
    return dict(
        cases=int(chosen.sum()),
        successes=int(success[chosen].sum()),
        invalid=int(invalid[chosen].sum()),
        initial_mae_mm=float(before[chosen].mean()),
        final_mae_mm=float(final[chosen].mean()),
        mean_relative_improvement=float((1.0 - final[chosen] / before[chosen]).mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curves",
        action="store_true",
        help="Mix straight and curved training strokes and reserve mirrored pairs for evaluation.",
    )
    parser.add_argument("--model", choices=("HeightField", "MPM"), default="HeightField")
    parser.add_argument("--case-ids", type=int, nargs="+", help="Frozen archive case IDs to score in this batch.")
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--num-envs", type=int, default=256, help="Total demonstration trays, including the withheld quarter."
    )
    parser.add_argument("--updates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, help="Score this frozen native actor against --targets.")
    parser.add_argument("--targets", type=Path, help="heldout_surfaces.npz saved by a previous training invocation.")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.targets) or args.num_envs < 8 or args.updates < 4:
        parser.error("Provide --checkpoint with --targets, at least eight demonstrations and four updates.")
    if not args.checkpoint and (args.model != "HeightField" or args.case_ids):
        parser.error("Cross-model evaluation and selecting case IDs require a frozen checkpoint/target pair.")
    with args.flat_state.open("rb") as stream:
        bed_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    n = args.num_envs
    if args.targets:
        with np.load(args.targets, allow_pickle=False) as archive:
            target_data, design_data, id_data = (archive[k].copy() for k in ("target", "design", "case_id"))
            if "flat_state_sha256" in archive and str(archive["flat_state_sha256"]) != bed_hash:
                raise ValueError("Frozen targets require their original measured flat bed.")
        if args.case_ids:
            if len(set(args.case_ids)) != len(args.case_ids) or not np.isin(args.case_ids, id_data).all():
                raise ValueError("Each requested case ID must be distinct and present in the frozen archive.")
            order = [np.flatnonzero(id_data == case)[0] for case in args.case_ids]
            target_data, design_data, id_data = target_data[order], design_data[order], id_data[order]
        n = len(id_data)
        if n < 2 or target_data.shape != (n, 28, 32) or design_data.shape not in ((n, 5), (n, 7)):
            raise ValueError("Expected one 28x32 map and a five- or seven-value demonstration design per case.")
    task = f"IsaacContrib-Franka-SandShape-{args.model}"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
    cfg.seed, cfg.flat_state_file = args.seed, str(args.flat_state.resolve())
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent.device = cfg.sim.device
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model, "seed": args.seed, "flat_state_sha256": bed_hash}
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        env = game.unwrapped
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, agent), agent, inference=True)
        actor = runner.get_inference_policy(device=env.device)
        if args.checkpoint:
            runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=env.device)
            targets, design, case_ids = (
                torch.as_tensor(a, device=env.device) for a in (target_data, design_data, id_data)
            )
            reserve = torch.ones(n, device=env.device, dtype=torch.bool)
            checkpoint = args.checkpoint
        else:
            design, train_n = stroke_design(n, args.seed, env.device, args.curves)
            case_ids = torch.arange(n, device=env.device)
            train = case_ids < train_n
            x, y, targets, valid, actual_sag = collect(game, design)
            keep, reserve = valid & train, valid & ~train
            if not keep.any() or not reserve.any() or (args.curves and not valid[~train].all()):
                raise RuntimeError("The requested design produced insufficient clear and settled shape targets.")
            loss, prediction = fit_phase_policy(actor, x[keep], y[keep], env, args.updates)
            with torch.no_grad():
                probe = x[reserve, ::12].reshape(-1, x.shape[-1])
                fold_error_rad = (
                    float((act(actor, probe) - prediction(probe)).abs().max()) * env.cfg.joint_position_step
                )
                if not 0.0 <= fold_error_rad <= 1.0e-4:
                    raise RuntimeError(f"Joint increment folding error {fold_error_rad} rad")
                result["max_folding_error_rad"] = fold_error_rad
            result.update(fit_cases=int(keep.sum()), updates=args.updates, loss=loss)
            np.savez_compressed(
                args.output / "training_goals.npz",
                case_id=case_ids[keep].cpu().numpy(),
                seed=args.seed,
                displacements_m=(targets[keep] - env._initial_surface).cpu().numpy(),
                flat_state_sha256=bed_hash,
            )
            curvature = {}
            if args.curves:
                curvature["actual_midpoint_offset_m"] = actual_sag[reserve].cpu().numpy()
                curvature["commanded_midpoint_offset_m"] = (
                    ((0.016 + 0.008 * design[reserve, 6]) * design[reserve, 5]).cpu().numpy()
                )
            np.savez_compressed(
                args.output / "heldout_surfaces.npz",
                target=targets[reserve].cpu().numpy(),
                design=design[reserve].cpu().numpy(),
                **curvature,
                case_id=case_ids[reserve].cpu().numpy(),
                flat_state_sha256=bed_hash,
            )
            # The learned mean is deterministic. Start stochastic SAC within a local joint increment.
            actor.distribution.init_std = 0.08
            actor.distribution.init_mlp_weights(actor.mlp)
            checkpoint = args.output / "model_0.pt"
            torch.save({**runner.alg.save(), "iter": 0, "infos": result.copy()}, checkpoint)
        with checkpoint.open("rb") as stream:
            result["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        controls = ["zero", "teacher", "policy", "shuffled"]
        selected = design[reserve]
        if selected.shape[1] == 7 and len(selected) % 2 == 0:
            # The opposite-bend control requires complete pairs, including after --case-ids selection.
            a, b = selected[::2], selected[1::2]
            shared = [0, 1, 2, 3, 4, 6]
            if torch.equal(a[:, shared], b[:, shared]) and torch.equal(a[:, 5], -b[:, 5]):
                controls.append("opposite_bend")
        for name in controls:
            guard = getattr(env, "validate_rollouts", None)
            with guard(32) if guard else nullcontext():
                result[name] = score(game, actor, targets, reserve, case_ids, name, design, args.output)
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
