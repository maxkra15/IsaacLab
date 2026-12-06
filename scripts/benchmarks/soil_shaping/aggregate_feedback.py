# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Aggregate corrective joint labels during physical rollouts and select a student by validation surface error."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from feedback_student import load_student, observe_env
from rollout_feedback import evaluate
from rsl_rl.utils.utils import CudaGraphCallable
from warm_start import assign

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def load_routes(paths, count, bed, device, seen):
    """Load measured goal changes and their absolute joint references from disjoint case archives."""
    goals, joints = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if str(data["flat_state_sha256"]) != bed:
                raise ValueError(f"Different reference bed in {path}.")
            ids = np.flatnonzero(data["valid"][:count])
            keys = {(int(data["draw_seed"]), int(i)) for i in data["case_id"][ids]}
            if len(keys) != len(ids) or not seen.isdisjoint(keys):
                raise ValueError(f"Repeated or overlapping case IDs in {path}.")
            seen.update(keys)
            goals.append(data["goal"][ids] - data["flat"][ids])
            # The archives store a 30 Hz servo command. Two source controls elapse at each 15 Hz tick.
            joints.append(data["joints"][ids, 1::2])
    goal, q = (torch.as_tensor(np.concatenate(parts), device=device) for parts in (goals, joints))
    if not len(q) or q.ndim != 3 or q.shape[-1] != 7 or not torch.isfinite(q).all() or not torch.isfinite(goal).all():
        raise ValueError("Expected qualified, finite soil maps and seven-joint references.")
    return goal, q


def batches(n, env):
    """Pad the last simulator batch and expose its real row count for scoring."""
    for start in range(0, n, env.num_envs):
        size = min(n - start, env.num_envs)
        yield size, start + torch.arange(env.num_envs, device=env.device).clamp_max(size - 1)


@torch.no_grad()
def collect(game, model, goals, routes, teacher_probability):
    """Query the route tracker in the pre-action state visited by the physical teacher/student mixture."""
    env = game.unwrapped
    examples, labels = [], []
    lanes = torch.arange(env.num_envs, device=env.device)
    for size, ids in batches(len(goals), env):
        game.reset()
        target = env.surface + goals[ids]
        assign(env, env.surface + 0.10)  # Record complete routes without success autoresets.
        route = routes[ids]
        cursor = torch.zeros_like(lanes)
        lengths = torch.full_like(lanes, route.shape[1])
        visited, corrected = [], []
        for step in range(route.shape[1]):
            x = observe_env(env, target)
            next_q = route[lanes, cursor]
            held = env._joint_target
            teacher = held + (next_q - held).clamp(-env.cfg.joint_position_step, env.cfg.joint_position_step)
            visited.append(x[:size])
            corrected.append(teacher[:size])
            if teacher_probability == 1.0:
                command = teacher
            else:
                # Correlated decisions expose the learner to several consecutive autonomous controls.
                if step % 4 == 0:
                    intervene = torch.rand((env.num_envs, 1), device=env.device) < teacher_probability
                command = torch.where(intervene, teacher, model(x[:, None])[0][:, 0])
            _, _, terminated, timeout, _ = game.step(command)
            # Retain every visited pre-action state up to and including the terminal transition.
            ended = (terminated | timeout) & (lengths == route.shape[1])
            lengths = torch.where(ended, step + 1, lengths)
            reached = (env._joint_target - next_q).abs().amax(-1) < 0.05
            cursor = (cursor + reached).clamp_max(route.shape[1] - 1)
        usable = torch.arange(route.shape[1], device=env.device) < lengths[:size, None]
        examples.append(torch.stack(visited, 1)[usable])
        labels.append(torch.stack(corrected, 1)[usable])
    train_x, train_q = torch.cat(examples), torch.cat(labels)
    if not len(train_x):
        raise RuntimeError("No pre-action training examples were collected.")
    return train_x, train_q


def refit(model, demos, aggregate, updates):
    """Retain equal sampling weight for original demonstrations and visited corrective states."""
    device = demos[0].device
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00010, weight_decay=0.0001, capturable=device.type == "cuda")
    data = [demos, tuple(torch.cat(parts) for parts in zip(*aggregate, strict=True))]

    def update():
        examples, labels = [], []
        for x, q in data:
            select = torch.randint(len(x), (512,), device=device)
            examples.append(x[select])
            labels.append(q[select])
        pred, _ = model(torch.cat(examples)[:, None])
        loss = ((pred[:, 0] - torch.cat(labels)) / 0.08).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"loss": loss.detach()}

    train = CudaGraphCallable(update, device) if device.type == "cuda" else update
    for _ in range(updates):
        train()


@torch.no_grad()
def validation(game, model, goals):
    """Return sample-weighted whole-bed MAE on independent physical policy rollouts."""
    env = game.unwrapped
    scores = []
    for size, ids in batches(len(goals), env):
        game.reset()
        goal = env.surface + goals[ids]
        assign(env, goal)
        values = evaluate(game, model, goal)
        scores.append(torch.stack(tuple(values[key][:size] for key in ("final_mae_mm", "success", "invalid"))))
    result = torch.cat(scores, dim=1)
    return {
        "final_mae_mm": float(result[0].mean()),
        "successes": int(result[1].sum()),
        "invalids": int(result[2].sum()),
        "cases": result.shape[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True, help="15 Hz feedforward behavior-cloning checkpoint.")
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-position", type=float, nargs=3, default=(0.51, 0.0, 0.85))
    parser.add_argument("--train-count", type=int, help="Maximum rows per training archive.")
    parser.add_argument("--validation-count", type=int, help="Maximum rows per validation archive.")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--updates", type=int, default=3000, help="Gradient updates per aggregation round.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=61819)
    args = parser.parse_args()
    if min(args.num_envs, args.updates) < 1 or any(
        n is not None and n < 1 for n in (args.train_count, args.validation_count)
    ):
        parser.error("Counts and update budgets must be positive.")
    torch.manual_seed(args.seed)
    model, checkpoint = load_student(args.initial, args.device)
    bed = checkpoint["flat_sha256"]
    if checkpoint.get("control_hz", 15) != 15 or tuple(
        checkpoint.get("camera_position", args.camera_position)
    ) != tuple(args.camera_position):
        parser.error("Use the same 15 Hz control rate and camera pose as the initial student.")
    with args.flat_state.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != bed or model.gru is not None:
            parser.error("A feedforward checkpoint and the same flat-bed snapshot are required.")
    seen = set()
    goals, routes = load_routes(args.train, args.train_count, bed, args.device, seen)
    reserved, _ = load_routes(args.validation, args.validation_count, bed, args.device, seen)
    args.output.mkdir(parents=True, exist_ok=True)
    task = "IsaacContrib-Franka-SandShape-HeightField"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.flat_state_file = str(args.flat_state)
    cfg.absolute_joint_positions = True
    cfg.overhead_camera_position = tuple(args.camera_position)
    cfg.decimation = round(1 / (15 * cfg.sim.dt))
    cfg.episode_length_s = 8.0
    if routes.shape[1] >= cfg.episode_length_s * 15:
        parser.error("References must end before the 8 s physical episode timeout.")
    best, history, aggregate = (float("inf"), float("inf")), [], []
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        demos = collect(game, model, goals, routes, 1.0)
        for round_id, probability in enumerate((1.0, 0.7, 0.35, 0.1, 0.0)):
            if round_id:
                examples = collect(game, model, goals, routes, probability)
                aggregate.append(examples)
                refit(model, demos, aggregate, args.updates)
            result = validation(game, model, reserved)
            frames = len(aggregate[-1][0]) if round_id else len(demos[0])
            history.append(dict(round=round_id, teacher_probability=probability, visited_frames=frames, **result))
            score = (result["invalids"], result["final_mae_mm"])
            if score < best:
                best, selected = score, round_id
                torch.save(
                    {
                        **checkpoint,
                        "weights": model.state_dict(),
                        "aggregation_round": selected,
                        "control_hz": 15,
                        "camera_position": tuple(args.camera_position),
                    },
                    args.output / "feedback.pt",
                )
            receipt = dict(
                seed=args.seed,
                train_cases=len(goals),
                updates_per_round=args.updates,
                selected=selected,
                validation=history,
            )
            (args.output / "aggregation.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(history[-1], flush=True)


if __name__ == "__main__":
    main()
