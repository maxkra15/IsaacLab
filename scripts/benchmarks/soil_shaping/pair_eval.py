# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Verify goal-conditioned motion by switching target maps from identical flat starts."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tensordict import TensorDict
from timed_joint_policy import encode_goal, load

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import SAND_TOP_Z
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

TASK = "IsaacContrib-Franka-SandShape-HeightField"
CONTROL_HZ = 15


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def take_cases(paths, flat_digest):
    cases = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if str(data["flat_state_sha256"]) != flat_digest:
                raise ValueError(f"{path} uses a different initial bed.")
            rate = int(data["control_hz"]) if "control_hz" in data else 30
            if rate not in (CONTROL_HZ, 2 * CONTROL_HZ):
                raise ValueError(f"Unsupported route frequency {rate} Hz in {path}.")
            valid = np.flatnonzero(data["valid"])
            stride = rate // CONTROL_HZ
            cases.append(
                {
                    "flat": data["flat"][valid],
                    "target": data["goal"][valid],
                    "joints": data["joints"][valid, stride - 1 :: stride],
                    "ids": data["case_id"][valid],
                    "seed": np.broadcast_to(data["draw_seed"], data["case_id"].shape)[valid],
                    "family": data["family"][valid] if "family" in data else np.full(len(valid), -1),
                }
            )
    longest = max(part["joints"].shape[1] for part in cases)
    for part in cases:
        joints = part["joints"]
        part["joints"] = np.pad(joints, ((0, 0), (0, longest - joints.shape[1]), (0, 0)), mode="edge")
    result = {key: np.concatenate([part[key] for part in cases]) for key in cases[0]}
    identifiers = np.column_stack((result["seed"], result["ids"]))
    if not len(identifiers) or len(np.unique(identifiers, axis=0)) != len(identifiers):
        raise ValueError("Supply distinct, physically validated reference cases.")
    return result


def make_cfg(flat_state, count, steps, seed, device):
    cfg = parse_env_cfg(TASK, device=device, num_envs=count)
    cfg.episode_length_s = (steps + 2) / CONTROL_HZ
    cfg.flat_state_file = str(flat_state)
    cfg.absolute_joint_positions = True
    cfg.overhead_camera_position = (0.51, 0.0, 0.85)
    cfg.decimation = round(1 / (CONTROL_HZ * cfg.sim.dt))
    cfg.seed = seed
    return cfg


def tensor(array, device):
    return torch.as_tensor(array, device=device, dtype=torch.float32)


class TimedJoint:
    """Evaluate a single learned setpoint at each control index."""

    def __init__(self, path, device, flat_sha):
        self.model, checkpoint = load(path, device)
        if checkpoint["bed_sha"] != flat_sha:
            raise ValueError("Policy and environment must use the same measured bed.")
        self.last_control = checkpoint["controls"] - 1
        self.reset_aware = checkpoint.get("reset_aware", False)
        self.two_sided = checkpoint.get("two_sided", False)

    def reset(self, target, flat):
        self.target = target
        self.flat = flat
        self.features = None if self.reset_aware else encode_goal(target, flat, two_sided=self.two_sided)

    def __call__(self, obs, tick):
        if self.features is None:
            cells = self.flat[0].numel()
            current = obs[:, 28 : 28 + cells].reshape_as(self.flat) * 0.02 + SAND_TOP_Z
            visible = obs[:, 28 + 2 * cells :].reshape_as(self.flat).bool()
            initial = torch.where(visible, current, self.flat)
            robot = torch.cat((obs[:, :7], obs[:, 21:28]), dim=1)
            self.features = encode_goal(self.target, self.flat, initial, robot)
        index = torch.full((len(obs),), min(tick, self.last_control), device=obs.device, dtype=torch.long)
        return self.model(self.features, index)

    def on_done(self, done):
        pass


class RslJoint:
    """Evaluate an existing absolute-joint PPO actor from the same observations."""

    def __init__(self, game, path, arch):
        device = game.unwrapped.device
        cfg = load_cfg_from_registry(TASK, f"rsl_rl_joint_{arch}_cfg_entry_point")
        cfg.device = device
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, cfg), cfg, inference=True)
        runner.load(str(path), load_cfg={"actor": True}, map_location=device)
        self.actor = runner.get_inference_policy(device=device).eval()

    def reset(self, target, flat):
        self.actor.reset()

    def __call__(self, obs, tick):
        return self.actor(TensorDict({"policy": obs}, batch_size=[len(obs)]))

    def on_done(self, done):
        self.actor.reset(done)


def load_actor(arch, checkpoint, game, flat_sha):
    if arch == "timed":
        return TimedJoint(checkpoint, game.unwrapped.device, flat_sha)
    if arch == "mixture":
        from fit_goal_gate import MixtureJoint

        return MixtureJoint(checkpoint, game.unwrapped.device, flat_sha)
    return RslJoint(game, checkpoint, arch)


@torch.no_grad()
def collect(game, goal, steps, *, route=None, actor=None, swapped_goal=None):
    """Capture the endpoint once both the reference and the policy have used the same control budget."""
    env = game.unwrapped
    game.reset()
    flat = env.surface.clone()
    hold = env._joint_target.clone()
    q0 = env.robot.data.joint_pos.torch[:, env._joint_ids].clone()
    lanes = torch.arange(len(flat), device=env.device)
    env.shape_task.reset_target(lanes, flat, goal)
    cells = flat[0].numel()
    if actor is not None:
        actor.reset(goal if swapped_goal is None else swapped_goal, flat)
    swapped_obs = None if swapped_goal is None else ((swapped_goal - SAND_TOP_Z) / 0.02).flatten(1)
    first_xy = flat.new_full((len(flat), 2), torch.nan)
    first_control = torch.full_like(lanes, -1)
    peak_displacement = flat.new_zeros(len(flat))
    invalid = torch.zeros_like(lanes, dtype=torch.bool)
    clear = invalid.clone()
    settled = invalid.clone()
    previous = flat.clone()
    endpoint = flat.clone()
    get_dones = env._get_dones

    def record_before_reset():
        _, timeout = get_dones()
        endpoint.copy_(env.surface)
        peak = (endpoint - flat).abs().amax((1, 2))
        peak_displacement.copy_(torch.maximum(peak, peak_displacement))
        clearance = env._shaper_clearance(tops=env.soil.height)
        contact = ((env.soil.reaction[:, 2] > 0.002) & (clearance < 0.001)) | (peak > 0.001)
        first = (first_control < 0) & contact
        first_control.masked_fill_(first, tick + 1)
        first_xy.copy_(torch.where(first[:, None], env._map_tip[:, :2], first_xy))
        invalid.logical_or_(env.extras["shape_invalid"])
        clear.copy_(clearance > 0.004)
        settled.copy_((endpoint - previous).abs().amax((1, 2)) <= 0.0015)
        previous.copy_(endpoint)
        # Stop invalid trajectories eagerly and keep valid runs through the scored endpoint.
        return env.extras["shape_invalid"].clone(), timeout

    env._get_dones = record_before_reset
    try:
        for tick in range(steps):
            if route is not None:
                command = route[:, min(tick, route.shape[1] - 1)]
            elif actor is None:
                command = hold
            else:
                obs = env._get_observations()["policy"]
                if swapped_obs is not None:
                    obs[:, 28 + cells : 28 + 2 * cells].copy_(swapped_obs)
                command = actor(obs, tick)
            _, _, terminated, timeout, _ = game.step(command)
            if actor is not None:
                actor.on_done(terminated | timeout)
    finally:
        env._get_dones = get_dones
    error = (endpoint - goal).abs().mean((1, 2))
    initial_error = (flat - goal).abs().mean((1, 2))
    success = (error <= 0.45 * initial_error) & clear & settled & ~invalid
    result = dict(
        end=endpoint,
        flat=flat,
        q0=q0,
        first_xy=first_xy,
        first_control=first_control,
        max_deformation_mm=peak_displacement * 1000,
        invalid=invalid,
        success=success,
    )
    return {key: value.cpu().numpy() for key, value in result.items()}


def make_pairs(cases, keep, cells, count, rng):
    """Find reference-qualified requests with disjoint cuts on opposite sides of the tray."""
    delta = (cases["target"] - cases["flat"]) * 1000
    cuts = delta < -1.0
    deposits = delta > 1.0
    weights = np.maximum(-delta - 1.0, 0)
    centers = (weights[..., None] * cells).sum((1, 2)) / np.maximum(weights.sum((1, 2))[:, None], 1e-12)
    split = (cells[0, 0, 1] + cells[-1, -1, 1]) / 2
    valid = keep & cuts.any((1, 2)) & deposits.any((1, 2))
    left = rng.permutation(np.flatnonzero(valid & (centers[:, 1] > split + 0.025)))
    right = rng.permutation(np.flatnonzero(valid & (centers[:, 1] < split - 0.025)))
    pairs = []
    for a in left:
        for j, b in enumerate(right):
            if b >= 0 and np.linalg.norm(centers[a] - centers[b]) >= 0.10 and not np.any(cuts[a] & cuts[b]):
                pairs.append((a, b))
                right[j] = -1
                break
        if len(pairs) == count:
            break
    if len(pairs) != count:
        raise ValueError(f"Only {len(pairs)}/{count} disjoint left/right references were available.")
    selected = np.asarray(pairs)
    return selected, centers[selected], (cuts | deposits)[selected]


def aggregate(rollout, goals, flat, centers, support):
    end = rollout["end"].reshape(goals.shape)
    errors = 1000 * np.abs(end[:, :, None] - goals[:, None, :]).mean((-2, -1))
    own_error = errors[:, (0, 1), (0, 1)]
    other_rollout_error = errors[:, (1, 0), (0, 1)]
    margins = other_rollout_error - own_error
    distance = np.linalg.norm(rollout["first_xy"].reshape(-1, 2, 1, 2) - centers[:, None, :, :], axis=-1)
    own_distance = distance[:, (0, 1), (0, 1)]
    other_distance = distance[:, (0, 1), (1, 0)]
    on_target = (own_distance < other_distance) & (own_distance < 0.08)
    successes = rollout["success"].reshape(-1, 2)
    support_error = (1000 * np.abs(end - goals) * support).sum((-2, -1)) / support.sum((-2, -1))
    initial_error = (1000 * np.abs(flat - goals)).mean((-2, -1))
    return {
        "success_count": int(successes.sum()),
        "both_success_pairs": int(successes.all(1).sum()),
        "first_contact_own_count": int(on_target.sum()),
        "first_contact_both_pairs": int(on_target.all(1).sum()),
        "meaningful_deformation_count": int((rollout["max_deformation_mm"] > 1.0).sum()),
        "mean_whole_bed_mae_mm": float(own_error.mean()),
        "mean_target_support_mae_mm": float(support_error.mean()),
        "mean_fractional_error_reduction": float((1 - own_error / initial_error).mean()),
        "mean_outside_height_change_mm": float((1000 * np.abs(end - flat) * ~support).mean()),
        "margin_threshold_mm": 0.05,
        "both_directed_margins_above_threshold": int((margins > 0.05).all(1).sum()),
        "mean_same_goal_margin_mm": float(margins.mean()),
        "paired_errors_mm": errors.tolist(),
        "per_case_success": successes.tolist(),
        "first_contact_xy_m": [
            [float(value) if np.isfinite(value) else None for value in xy] for xy in rollout["first_xy"]
        ],
        "first_contact_control": rollout["first_control"].tolist(),
        "invalid_count": int(rollout["invalid"].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arch", choices=("timed", "ppo", "gru", "mixture"), default="timed")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=9081)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surfaces", type=Path, help="Save requested and achieved maps for plotting.")
    args = parser.parse_args()
    flat_digest = digest(args.flat_state)
    cases = take_cases(args.archives, flat_digest)
    if not 0 < 2 * args.pairs <= len(cases["ids"]):
        parser.error("The number of distinct left/right pairs must fit in the supplied archives.")
    steps = cases["joints"].shape[1] + 12
    cfg = make_cfg(args.flat_state, len(cases["ids"]), steps, args.seed, args.device)
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
        env = game.unwrapped
        raw = collect(game, tensor(cases["target"], env.device), steps, route=tensor(cases["joints"], env.device))
        np.testing.assert_allclose(raw["flat"], cases["flat"], rtol=0, atol=1e-5)
        cells = env._cells.cpu().numpy()
    pairs, centers, support = make_pairs(cases, raw["success"], cells, args.pairs, np.random.default_rng(args.seed))
    ids = pairs.reshape(-1)
    goals = cases["target"][pairs]
    flat = cases["flat"][pairs]
    scores = {"reference": {key: value[ids] for key, value in raw.items()}}
    cfg.scene.num_envs = len(ids)
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
        env = game.unwrapped
        request = tensor(cases["target"][ids], env.device)
        swap = torch.arange(len(request), device=env.device) ^ 1
        actor = load_actor(args.arch, args.checkpoint, game, flat_digest)
        scores["hold"] = collect(game, request, steps)
        scores["policy"] = collect(game, request, steps, actor=actor)
        scores["wrong_goal"] = collect(game, request, steps, actor=actor, swapped_goal=request[swap])
        for label in ("policy", "wrong_goal"):
            np.testing.assert_allclose(scores[label]["flat"], scores["hold"]["flat"], rtol=0, atol=1e-7)
            np.testing.assert_allclose(scores[label]["q0"], scores["hold"]["q0"], rtol=0, atol=1e-6)
    report = {
        "seed": args.seed,
        "steps": steps,
        "archives": {str(path): digest(path) for path in args.archives},
        "checkpoint_sha256": digest(args.checkpoint),
        "flat_sha256": flat_digest,
        "qualified_reference_count": int(raw["success"].sum()),
        "total_reference_count": len(raw["success"]),
        "pairs": args.pairs,
        "case_ids": cases["ids"][pairs].tolist(),
        "draw_seeds": cases["seed"][pairs].tolist(),
        "families": cases["family"][pairs].tolist(),
        "cut_centroids_m": centers.tolist(),
        "controllers": {key: aggregate(value, goals, flat, centers, support) for key, value in scores.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if args.surfaces:
        ends = {label: rollout["end"].reshape(goals.shape) for label, rollout in scores.items()}
        np.savez_compressed(args.surfaces, goals=goals, starts=flat, **ends)
    for label, score in report["controllers"].items():
        print(label, {key: value for key, value in score.items() if not isinstance(value, list)})


if __name__ == "__main__":
    main()
