# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit and evaluate one direct joint policy on measured random soil goals."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.utils import resolve_class
from rsl_rl.utils.utils import CudaGraphCallable
from tensordict import TensorDict

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.surface_goals import surface_cut_mask, surface_receiver_mask
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

TASK = "IsaacContrib-Franka-SandShape-HeightField"
AGENT = "rsl_rl_joint_ppo_cfg_entry_point"
HIDDEN_DIMS = (384, 256, 128)
CONTROL_HZ = 15
ROBOT_FEATURES = 29
JOINT_POSITION_STEP = 0.08


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_models(input_size, hidden_dims, device, initial_std=0.04):
    cfg = load_cfg_from_registry(TASK, AGENT).to_dict()
    cfg["actor"]["hidden_dims"] = hidden_dims
    cfg["actor"]["distribution_cfg"]["init_std"] = initial_std
    example = TensorDict({"policy": torch.zeros((1, input_size), device=device)}, batch_size=[1])
    models = []
    for role, width in (("actor", 7), ("critic", 1)):
        cls, kwargs = resolve_class(cfg[role])
        models.append(cls(example, cfg["obs_groups"], role, width, **kwargs).to(device))
    return models


def read_demonstrations(paths, split, flat_sha, seen, device):
    """Load distinct qualified trajectories, retaining a compact surface tensor on the training device."""
    rows = {name: [] for name in ("robot", "surface", "target", "commands", "lengths")}
    horizon = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if (
                str(data["split"]) != split
                or str(data["flat_state_sha256"]) != flat_sha
                or int(data["control_hz"]) != CONTROL_HZ
            ):
                raise ValueError(f"Incompatible split, bed or control rate in {path}.")
            valid = np.flatnonzero(data["valid"])
            keys = {(int(data["draw_seed"]), int(case)) for case in data["case_id"][valid]}
            if not keys or len(keys) != len(valid) or not keys.isdisjoint(seen):
                raise ValueError(f"Missing or duplicate cases in {path}.")
            seen.update(keys)
            ticks = data["observation_ticks"]
            commands = data["joints"]
            if horizon is not None and commands.shape[1] != horizon:
                raise ValueError("Fit archives must use the same control horizon.")
            horizon = commands.shape[1]
            if ticks[0] != 0 or ticks[-1] >= horizon or not np.all(np.diff(ticks) > 0):
                raise ValueError(f"Expected ordered pre-action observation ticks in {path}.")
            lengths = np.searchsorted(ticks, data["active_ticks"][valid], side="left")
            robot = data["robot_before_action"][valid]
            surface = data["surface_before_action"][valid]
            goal = data["goal"][valid]
            if (
                robot.shape != (len(valid), len(ticks), ROBOT_FEATURES)
                or not np.all(robot[..., -1] == 1.0)
                or surface.shape[:2] != robot.shape[:2]
                or surface.shape[2:] != goal.shape[1:]
                or commands.shape[-1] != 7
                or (lengths < 1).any()
                or not all(np.isfinite(value).all() for value in (robot, surface, goal, commands))
            ):
                raise ValueError(f"Invalid measured observations or actions in {path}.")
            for name, value in zip(rows, (robot, surface, goal, commands[valid[:, None], ticks], lengths), strict=True):
                rows[name].append(value)
    return {name: torch.as_tensor(np.concatenate(parts), device=device) for name, parts in rows.items()}, horizon


def observations(robot, surface, target):
    """Pack the recorded robot prefix and live surfaces in SoilShapeTask observation order."""
    return TensorDict(
        {"policy": torch.cat((robot, surface.flatten(1) / 0.05, (target - surface).flatten(1) / 0.02), dim=-1)},
        batch_size=[len(robot)],
    )


def demonstration_batch(data, cases, fractions):
    samples = (fractions * data["lengths"][cases]).long()
    robot = data["robot"][cases, samples]
    surface = data["surface"][cases, samples].float()
    action = data["commands"][cases, samples]
    held = robot[:, :7] + JOINT_POSITION_STEP * robot[:, 14:21]
    # Increase the contribution of motion through contact, when a previous
    # setpoint can look close in joint space while barely moving the tool.
    movement = (held - action).abs().amax(1)
    weights = 1.0 + (movement / 0.02).clamp(max=4.0)
    return observations(robot, surface, data["target"][cases]), action, weights, held


def fit(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    flat_sha = digest(args.flat_state)
    seen = set()
    train, horizon = read_demonstrations(args.train, "train", flat_sha, seen, device)
    validation, validation_horizon = read_demonstrations(args.validation, "validation", flat_sha, seen, device)
    if validation_horizon != horizon or validation["target"].shape[1:] != train["target"].shape[1:]:
        raise ValueError("Validation must use the training grid and episode length.")
    input_size = ROBOT_FEATURES + 2 * train["target"][0].numel()
    actor, critic = make_models(input_size, args.hidden_dims, device, args.initial_std)
    center = scale = None
    if args.standardize:
        # Cover each trajectory equally while keeping different phases in the statistic.
        cases = torch.arange(len(train["target"]), device=device).repeat_interleave(4)
        fractions = (torch.arange(4, device=device) + 0.5).tile(len(train["target"])) / 4
        sampled = [
            demonstration_batch(train, case_ids, phase)[0]["policy"]
            for case_ids, phase in zip(cases.split(2048), fractions.split(2048), strict=True)
        ]
        std, center = torch.std_mean(torch.cat(sampled), dim=0, correction=0)
        del sampled
        scale = std.clamp_min(0.03)

    def standardize(obs):
        if scale is not None:
            obs["policy"].sub_(center).div_(scale)
        return obs

    with torch.no_grad():
        actor.mlp[-1].bias.copy_(train["commands"][:, 0].mean(0))
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate, capturable=device.type == "cuda")

    def update():
        cases = torch.randint(len(train["target"]), (args.batch_size,), device=device)
        obs, desired, weights, _ = demonstration_batch(train, cases, torch.rand(len(cases), device=device))
        difference = (actor(standardize(obs)) - desired) / JOINT_POSITION_STEP
        loss = (weights * difference.square().mean(1)).sum() / weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"loss": loss.detach()}

    update_fn = CudaGraphCallable(update, device) if device.type == "cuda" else update
    fractions = (torch.arange(16, device=device) + 0.5) / 16
    check_cases = torch.arange(len(validation["target"]), device=device).repeat_interleave(len(fractions))
    check_fractions = fractions.tile(len(validation["target"]))
    info = {
        "hidden_dims": list(args.hidden_dims),
        "flat_state_sha256": flat_sha,
        "history": {},
        "training_cases": len(train["target"]),
        "validation_cases": len(validation["target"]),
        "training_archive_sha256": [digest(path) for path in args.train],
        "validation_archive_sha256": [digest(path) for path in args.validation],
        "control_hz": CONTROL_HZ,
        "observation_size": input_size,
        "route_ticks": horizon,
        "observe_episode_time": False,
        "initial_std_rad": args.initial_std,
        "standardized_during_fit": args.standardize,
        "seed": args.seed,
    }
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, args.updates + 1):
        update_fn()
        if i == 1 or i % args.validation_interval == 0 or i == args.updates:
            with torch.no_grad():
                totals = torch.zeros(3, device=device)
                for cases, phase in zip(check_cases.split(2048), check_fractions.split(2048), strict=True):
                    obs, desired, weights, held = demonstration_batch(validation, cases, phase)
                    error = weights * (actor(standardize(obs)) - desired).square().mean(1)
                    hold = weights * (held - desired).square().mean(1)
                    totals += torch.stack((error.sum(), hold.sum(), weights.sum()))
            mse, hold_mse = (totals[:2] / totals[2]).tolist()
            if not np.isfinite(mse):
                raise RuntimeError(f"Nonfinite validation joint error at update {i}.")
            info["history"][i] = {"policy": mse, "hold": hold_mse}
            print(f"Update {i}: weighted joint MSE {mse:.6g} rad², hold {hold_mse:.6g} rad²", flush=True)
            if mse < best:
                best = mse
                info["selected_update"] = i
                actor_state = actor.state_dict()
                if scale is not None:
                    # Fold input whitening into the stock first linear layer.
                    weight = actor_state["mlp.0.weight"] / scale
                    actor_state["mlp.0.weight"] = weight
                    actor_state["mlp.0.bias"] = actor_state["mlp.0.bias"] - weight @ center
                torch.save(
                    {
                        "actor_state_dict": actor_state,
                        "critic_state_dict": critic.state_dict(),
                        "iter": 0,
                        "infos": info,
                    },
                    args.output,
                )
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def rollout(game, goal, *, actor=None, command_path=None, wrong_goal=None):
    """Record the first terminal surface before the environment autoresets."""
    env = game.unwrapped
    game.reset()
    ordered = torch.arange(env.num_envs, device=env.device)
    flat = env.surface.clone()
    held = env._joint_target.clone() if env.cfg.absolute_joint_positions else torch.zeros_like(env._joint_target)
    env.shape_task.reset_target(ordered, flat, goal)
    offset = None if wrong_goal is None else (wrong_goal - goal).flatten(1) / 0.02
    wrong_mask = None
    if wrong_goal is not None:
        if env.shape_task.cut_mask is not None:
            wrong_mask = surface_cut_mask(flat, wrong_goal).flatten(1)
        elif env.shape_task.receiver_mask is not None:
            wrong_mask = surface_receiver_mask(flat, wrong_goal).flatten(1)
    obs = env._get_observations()
    finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    success = torch.zeros_like(finished)
    invalid = torch.zeros_like(finished)
    terminal = flat.clone()
    first_contact = torch.full_like(ordered, -1)
    first_contact_xy = flat.new_full((env.num_envs, 2), torch.nan)
    end_tick = torch.zeros_like(ordered)
    get_dones = env._get_dones

    def record_before_reset():
        terminated, truncated = get_dones()
        end = ~finished & (terminated | truncated)
        first = ~finished & (first_contact < 0) & (env.soil.reaction[:, 2] > 0.002)
        first_contact.masked_fill_(first, tick + 1)
        first_contact_xy.copy_(torch.where(first[:, None], env._map_tip[:, :2], first_contact_xy))
        end_tick.masked_fill_(end, tick + 1)
        terminal.copy_(torch.where(end[:, None, None], env.surface, terminal))
        success.logical_or_(end & env.extras["shape_success"])
        invalid.logical_or_(end & env.extras["shape_invalid"])
        finished.logical_or_(end)
        return terminated, truncated

    env._get_dones = record_before_reset
    try:
        for tick in range(env.max_episode_length):
            if actor is not None:
                if offset is not None:
                    obs = {"policy": obs["policy"].clone()}
                    if wrong_mask is None:
                        obs["policy"][:, -offset.shape[1] :] += offset
                    else:
                        cells = offset.shape[1]
                        residual = obs["policy"][:, -2 * cells : -cells]
                        if env.shape_task.cut_mask is not None:
                            live_surface = obs["policy"][:, -3 * cells : -2 * cells] * 0.05
                            residual.copy_((wrong_goal.flatten(1) - live_surface) / 0.02 * wrong_mask)
                        else:
                            residual.add_(offset)
                        obs["policy"][:, -cells:] = wrong_mask
                command = actor(TensorDict(obs, batch_size=[env.num_envs]))
            elif command_path is not None:
                command = command_path[:, min(tick, command_path.shape[1] - 1)]
            else:
                command = held
            obs, _, _, _, _ = game.step(command)
    finally:
        env._get_dones = get_dones
    if not finished.all():
        raise RuntimeError("Expected one terminal or timeout state per tray.")
    return {
        key: value.cpu().numpy()
        for key, value in {
            "flat": flat,
            "final": terminal,
            "success": success,
            "invalid": invalid,
            "first_contact_tick": first_contact,
            "first_contact_xy_m": first_contact_xy,
            "terminal_tick": end_tick,
        }.items()
    }


def report_result(result, goal, cells, difficulty):
    initial = 1000 * np.abs(goal - result["flat"]).mean(axis=(1, 2))
    error = 1000 * np.abs(goal - result["final"]).mean(axis=(1, 2))
    cut = goal < result["flat"] - 0.001
    depth = (1000 * (result["flat"] - result["final"]) * cut).sum(axis=(1, 2)) / cut.sum(axis=(1, 2)).clip(min=1)
    distance = np.linalg.norm(result["first_contact_xy_m"][:, None, None] - cells, axis=-1)
    cut_distance_cm = 100 * np.where(cut, distance, np.inf).min(axis=(1, 2))

    def mean_finite(values):
        finite = np.isfinite(values)
        return float(values[finite].mean()) if finite.any() else None

    def finite_list(values):
        return [float(value) if np.isfinite(value) else None for value in values]

    def aggregate(mask):
        return {
            "cases": int(mask.sum()),
            "successes": int(result["success"][mask].sum()),
            "invalid": int(result["invalid"][mask].sum()),
            "first_contact": int((result["first_contact_tick"][mask] >= 0).sum()),
            "mean_initial_mae_mm": float(initial[mask].mean()),
            "mean_final_mae_mm": mean_finite(error[mask]),
            "mean_error_reduction": mean_finite(1.0 - error[mask] / initial[mask].clip(min=1e-6)),
            "mean_target_cut_depth_mm": mean_finite(depth[mask]),
            "mean_first_contact_distance_to_cut_cm": mean_finite(cut_distance_cm[mask]),
        }

    return {
        **aggregate(np.ones(len(difficulty), dtype=bool)),
        "by_reference_pass_count": {str(count): aggregate(difficulty == count) for count in np.unique(difficulty)},
        "per_goal": {
            "success": result["success"].tolist(),
            "invalid": result["invalid"].tolist(),
            "final_mae_mm": finite_list(error),
            "target_cut_depth_mm": finite_list(depth),
            "first_contact_distance_to_cut_cm": finite_list(cut_distance_cm),
            "first_contact_xy_m": [finite_list(xy) for xy in result["first_contact_xy_m"]],
            "first_contact_tick": result["first_contact_tick"].tolist(),
            "terminal_tick": result["terminal_tick"].tolist(),
        },
    }


def evaluate(args):
    flat_sha = digest(args.flat_state)
    archive_sha = digest(args.archive)
    with np.load(args.archive, allow_pickle=False) as data:
        if str(data["split"]) not in ("validation", "eval") or str(data["flat_state_sha256"]) != flat_sha:
            raise ValueError("Choose an independent evaluation archive on the same bed.")
        valid = np.flatnonzero(data["valid"])
        if int(data["control_hz"]) != CONTROL_HZ or not len(valid):
            raise ValueError("Expected qualified evaluation routes at 15 Hz.")
        goals, actual_flat, routes, ids, difficulty = (
            data[key][valid] for key in ("goal", "flat", "joints", "case_id", "family")
        )
        seed = int(data["draw_seed"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    info = checkpoint.get("infos") or {}
    hidden_dims = args.hidden_dims or info.get("hidden_dims", HIDDEN_DIMS)
    if info.get("flat_state_sha256", flat_sha) != flat_sha:
        raise ValueError("Checkpoint and evaluation use different beds.")
    if archive_sha in info.get("training_archive_sha256", ()):
        raise ValueError("An archive used to fit this actor cannot be used as a held-out evaluation.")

    cfg = parse_env_cfg(TASK, device=args.device, num_envs=min(args.batch, len(ids)))
    cfg.seed = args.seed
    cfg.flat_state_file = str(args.flat_state)
    cfg.absolute_joint_positions = True
    cfg.observe_episode_time = False
    cfg.decimation = round(1 / (CONTROL_HZ * cfg.sim.dt))
    cfg.episode_length_s = (routes.shape[1] + 2) / CONTROL_HZ
    actor, _ = make_models(ROBOT_FEATURES + 2 * goals[0].size, hidden_dims, args.device)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()

    # Keep the same initial state and true scorer. Give the actor another
    # archived target for the negative control and report the corresponding IDs.
    order = np.random.default_rng(args.seed).permutation(len(ids))
    wrong = np.empty_like(order)
    wrong[order] = np.roll(order, 1)
    records = {"reference": [], "hold": [], "policy": []}
    if len(ids) > 1:
        records["wrong_goal"] = []
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
        cells = game.unwrapped._cells.cpu().numpy()
        for start in range(0, len(ids), cfg.scene.num_envs):
            count = min(len(ids) - start, cfg.scene.num_envs)
            batch = start + np.arange(cfg.scene.num_envs).clip(max=count - 1)
            target = torch.as_tensor(goals[batch], device=args.device)
            commands = torch.as_tensor(routes[batch], device=args.device)
            records["reference"].append(rollout(game, target, command_path=commands))
            records["hold"].append(rollout(game, target))
            records["policy"].append(rollout(game, target, actor=actor))
            if "wrong_goal" in records:
                incorrect = torch.as_tensor(goals[wrong[batch]], device=args.device)
                records["wrong_goal"].append(rollout(game, target, actor=actor, wrong_goal=incorrect))
    panels = {
        name: {key: np.concatenate([part[key] for part in parts])[: len(ids)] for key in parts[0]}
        for name, parts in records.items()
    }
    for result in panels.values():
        np.testing.assert_allclose(result["flat"], actual_flat, atol=1e-6, rtol=0)
    report = {
        "archive_sha256": archive_sha,
        "checkpoint_sha256": digest(args.checkpoint),
        "flat_state_sha256": flat_sha,
        "used_for_fit_validation": archive_sha in info.get("validation_archive_sha256", ()),
        "draw_seed": seed,
        "case_id": ids.tolist(),
        "pass_count": difficulty.tolist(),
        "wrong_goal_case_id": ids[wrong].tolist() if "wrong_goal" in records else [],
        "rollouts": {name: report_result(result, goals, cells, difficulty) for name, result in panels.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.surfaces:
        args.surfaces.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.surfaces, flat=actual_flat, goal=goals, **{name: result["final"] for name, result in panels.items()}
        )
    for name, scores in report["rollouts"].items():
        mae = scores["mean_final_mae_mm"]
        error_text = "no finite final surface" if mae is None else f"{mae:.3f} mm final MAE"
        print(
            f"{name}: {scores['successes']}/{len(ids)} successes, {scores['first_contact']} contacts, {error_text}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    fit_parser = subcommands.add_parser("fit", help="Warm start the stock direct joint actor from physical replay.")
    fit_parser.add_argument("--train", type=Path, nargs="+", required=True)
    fit_parser.add_argument("--validation", type=Path, nargs="+", required=True)
    fit_parser.add_argument("--hidden-dims", type=int, nargs="+", default=HIDDEN_DIMS)
    fit_parser.add_argument("--updates", type=int, default=12_000)
    fit_parser.add_argument("--validation-interval", type=int, default=250)
    fit_parser.add_argument("--learning-rate", type=float, default=3e-4)
    fit_parser.add_argument("--initial-std", type=float, default=0.04, help="PPO exploration scale in radians.")
    fit_parser.add_argument("--batch-size", type=int, default=1024)
    fit_parser.add_argument("--standardize", action="store_true", help="Scale inputs during fit and fold into weights.")
    eval_parser = subcommands.add_parser("eval", help="Score learned, replayed, held and wrong-goal rollouts.")
    eval_parser.add_argument("--archive", type=Path, required=True)
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--hidden-dims", type=int, nargs="+")
    eval_parser.add_argument("--batch", type=int, default=128)
    eval_parser.add_argument("--surfaces", type=Path)
    for child in (fit_parser, eval_parser):
        child.add_argument("--flat-state", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--device", default="cuda:0")
        child.add_argument("--seed", type=int, default=24113)
    args = parser.parse_args()
    if args.command == "fit":
        if min(args.updates, args.validation_interval, args.batch_size, *args.hidden_dims) < 1:
            fit_parser.error("Training counts and hidden widths must be positive.")
        if not np.isfinite(args.initial_std) or args.initial_std <= 0:
            fit_parser.error("PPO exploration scale must be finite and positive.")
        fit(args)
    else:
        if args.batch < 1:
            eval_parser.error("Batch size must be positive.")
        evaluate(args)


if __name__ == "__main__":
    main()
