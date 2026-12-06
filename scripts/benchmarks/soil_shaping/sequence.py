# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay two requested surface goals on one bed with one learned seven-joint policy."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from composed import composed_path, design_cases
from warm_start import act, assign, demonstration_action, fit_phase_policy

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


@torch.no_grad()
def rollout(
    game,
    designs,
    actor=None,
    references=None,
    condition="teacher",
    *,
    collect=False,
    goal_frame="flat-relative",
    surface_input="live",
):
    env = game.unwrapped
    game.reset()
    flat = env.surface.clone()
    home = env.tool_pose_e.clone()
    pixels = flat[0].numel()
    # Count physical invalid exits. Disable the ordinary single-goal success reset so the physical bed persists.
    assign(env, flat + 0.10)
    invalid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    stages = []
    for stage, design in enumerate(designs):
        inputs, labels = [], []
        at_start = env.surface.clone()
        if condition == "teacher":
            rotation, path = composed_path(env, design, home=home)
            path[0] = (0, env.tool_pose_e[:, :3].clone())
        else:
            next_goal = references[stage]["target"]
            if condition == "wrong-second" and stage == 1:
                next_goal = next_goal.roll(1, 0)
            # Recenter the observed absolute target once per stage so the primitive receives the remaining change
            # relative to its flat-bed training reference. The measured soil and joint state persist across stages.
            command = flat + (next_goal - at_start) if goal_frame == "flat-relative" else next_goal
        for step in range(1, 217):
            if condition == "teacher":
                action = demonstration_action(env, rotation, path, None, step)
                if collect:
                    x = env._get_observations()["policy"]
                    x[:, -2 * pixels - 1] = 1.0 - (step - 1) / 240
                    inputs.append(x)
                    labels.append(action)
            elif condition == "hold-second" and stage == 1:
                action = torch.zeros_like(env._actions)
            else:
                x = env._get_observations()["policy"]
                x[:, -2 * pixels - 1] = 1.0 - (step - 1) / 240
                observed_surface = at_start if surface_input == "start" else env.surface
                x[:, -2 * pixels : -pixels] = (observed_surface / 0.05).flatten(1)
                x[:, -pixels:] = ((command - observed_surface) / 0.02).flatten(1)
                action = act(actor, x)
            previous = env.surface.clone() if step == 216 else None
            _, _, terminated, timeout, _ = game.step(action)
            invalid |= terminated | timeout
            if step == 117:
                first = env.surface.clone()
        clearance = env._shaper_clearance(tops=env.soil.height)
        settled = (env.surface - previous).abs().amax((1, 2)) <= 0.0015
        stages.append(
            dict(
                initial_surface=at_start,
                first_pass_surface=first,
                target=env.surface.clone(),
                clear=clearance > 0.004,
                settled=settled,
                invalid=invalid.clone(),
            )
        )
        if collect:
            x = torch.stack(inputs, 1)
            if surface_input == "start":
                x[:, :, -2 * pixels : -pixels] = at_start.flatten(1)[:, None] / 0.05
            x[:, :, -pixels:] = (env.surface.flatten(1)[:, None] - 0.05 * x[:, :, -2 * pixels : -pixels]) / 0.02
            stages[-1].update(x=x, y=torch.stack(labels, 1))
    return stages


def score(ref, actual):
    whole = (ref["initial_surface"] - ref["target"]).abs()
    err = (actual["target"] - ref["target"]).abs()
    base, end = whole.mean((1, 2)), err.mean((1, 2))
    progress = 1.0 - end / base.clamp_min(1e-8)
    first = (ref["first_pass_surface"] - ref["initial_surface"]).abs()
    second = (ref["target"] - ref["first_pass_surface"]).abs()
    significant = whole >= 0.001
    good = torch.ones_like(actual["clear"])
    for region in (significant & (first >= second), significant & (first < second)):
        good &= (region.sum((1, 2)) >= 2) & ((region * err).sum((1, 2)) <= 0.45 * (region * whole).sum((1, 2)))
    return good & (progress >= 0.55) & actual["clear"] & actual["settled"] & ~actual["invalid"], progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--train", action="store_true", help="Fit on measured flat and disturbed stages.")
    parser.add_argument("--updates", type=int, default=96000)
    parser.add_argument("--goal-frame", choices=("flat-relative", "absolute"), default="flat-relative")
    parser.add_argument("--surface-input", choices=("live", "start"), default="live")
    parser.add_argument("--validation", action="store_true", help="Use distinct in-family calibration trajectories.")
    parser.add_argument("--fresh", action="store_true", help="Use a distinct pair of test case blocks.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=12)
    args = parser.parse_args()
    if not 2 <= args.cases <= 1000:
        parser.error("The shuffled-goal comparison requires between two and 1000 cases.")
    args.output.mkdir(parents=True, exist_ok=True)
    task = "IsaacContrib-Franka-SandShape-HeightField"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.cases)
    cfg.flat_state_file = str(args.flat_state.resolve())
    cfg.seed, cfg.episode_length_s = 42, 18.0
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = cfg.sim.device
    ids = torch.arange(args.cases)
    if not args.train and args.checkpoint is None:
        parser.error("Evaluation requires a checkpoint.")
    if args.train:
        stage_ids = (35000 + ids, 55000 + (ids * 251).remainder(40001))
    elif args.validation:
        stage_ids = (145000 + ids, 184001 + (ids * 41).remainder(9000))
    elif args.fresh:
        stage_ids = (267000 + ids, 289001 + (ids * 37).remainder(9000))
    else:
        stage_ids = (208000 + ids, 238001 + ids)
    result = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        "stage_case_ids": [i.tolist() for i in stage_ids],
        "controls_per_stage": 216,
        "goal_frame": args.goal_frame,
        "surface_input": args.surface_input,
    }
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, agent_cfg), agent_cfg, inference=True)
        if args.checkpoint:
            runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=cfg.sim.device)
        actor = runner.get_inference_policy(device=cfg.sim.device)
        designs = [design_cases(i, cfg.sim.device) for i in stage_ids]
        refs = rollout(game, designs, collect=args.train, surface_input=args.surface_input)
        if args.train:
            good = ~refs[-1]["invalid"]
            for ref in refs:
                good &= ref["clear"] & ref["settled"]
                good &= (ref["target"] - ref["initial_surface"]).abs().mean((1, 2)) >= 0.000015
            inputs = torch.cat([r.pop("x")[good] for r in refs])
            labels = torch.cat([r.pop("y")[good] for r in refs])
            loss, _ = fit_phase_policy(
                actor, inputs, labels, game.unwrapped, args.updates, anneal=True, observe_surface=True
            )
            result.update(
                valid_pairs=int(good.sum()),
                loss=loss,
                updates=args.updates,
                surface_feedback=True,
                goal_frame="absolute",
            )
            path = args.output / "model_0.pt"
            torch.save({**runner.alg.save(), "iter": 0, "infos": result}, path)
            result["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            (args.output / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
            print("Trained disturbed-bed actor", int(good.sum()), loss, flush=True)
            return
        for condition in ("teacher", "policy", "wrong-second", "hold-second"):
            achieved = (
                refs
                if condition == "teacher"
                else rollout(
                    game, designs, actor, refs, condition, goal_frame=args.goal_frame, surface_input=args.surface_input
                )
            )
            arrays = {"case_id": ids.numpy()}
            finished = []
            summary = []
            for i, (ref, actual) in enumerate(zip(refs, achieved, strict=True)):
                ok, progress = score(ref, actual)
                finished.append(ok)
                summary.append(
                    dict(
                        successes=int(ok.sum()),
                        invalid=int(actual["invalid"].sum()),
                        mean_error_reduction=float(progress.mean()),
                    )
                )
                for k, v in actual.items():
                    arrays[f"stage_{i + 1}_{k}"] = v.cpu().numpy()
            result[condition] = {"stages": summary, "both_stages": int((finished[0] & finished[1]).sum())}
            np.savez_compressed(args.output / f"{condition}.npz", **arrays)
            print(condition, result[condition], flush=True)
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
