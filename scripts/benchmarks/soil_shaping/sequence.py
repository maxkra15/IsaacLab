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


def interpolate_joint_references(library, requested, region):
    """Interpolate reference joint trajectories using the requested change in one half of the bed."""
    surfaces, references = library
    goal = requested.flatten(1)
    # Compute pairwise distances without constructing a [tray, demonstration, pixel] tensor.
    distance = torch.cdist(goal, surfaces, compute_mode="donot_use_mm_for_euclid_dist")
    nearest = distance.topk(min(16, len(surfaces)), largest=False).indices
    difference = (surfaces[nearest] - goal[:, None]) * region.flatten(1)[:, None]
    gram = difference @ difference.mT
    diagonal = gram.diagonal(dim1=1, dim2=2)
    diagonal.add_(0.01 * diagonal.mean(1, keepdim=True).clamp_min(1e-10))
    weights = torch.linalg.solve(gram, torch.ones_like(gram[:, :, 0])).clamp_min(0)
    weights /= weights.sum(1, keepdim=True).clamp_min(1e-12)
    return (weights[:, :, None, None] * references[nearest]).sum(1)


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
    separated=False,
    library=None,
    joint_planner=None,
    record_joint_targets=False,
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
    horizon = 238 if separated else 216
    for stage, design in enumerate(designs):
        inputs, labels, recorded_targets = [], [], []
        at_start = env.surface.clone()
        if condition == "teacher":
            anchor = home.clone()
            if separated:
                side = ((torch.arange(env.num_envs, device=env.device) % 2) * 2 - 1) if collect else 2 * stage - 1
                anchor[:, 1] += side * (0.082 + 0.016 * design[:, 9])
            rotation, path = composed_path(env, design, home=anchor)
            if separated:
                # Demonstrate a return to the neutral tool pose. This return is learned along with the two contacts.
                neutral = home[:, :3].clone()
                neutral[:, 2] += 0.028
                path[-1] = (216, neutral)
                path.append((horizon, neutral))

            path[0] = (0, env.tool_pose_e[:, :3].clone())
        else:
            next_goal = references[-1 if separated else stage]["target"]
            if condition == "wrong-second" and stage == 1:
                next_goal = next_goal.roll(1, 0)
            if joint_planner is not None:
                joint_targets = joint_planner(next_goal - flat, stage)
            else:
                # Recenter the observed absolute target once per stage so the primitive receives the remaining change
                # relative to its flat-bed training reference. The measured soil and joint state persist across stages.
                command = flat + (next_goal - at_start) if goal_frame == "flat-relative" else next_goal
                if separated:
                    # Process the negative and positive tray halves of the one user-specified final map in order.
                    positive = env._cells[None, :, :, 1] >= home[:, 1, None, None]
                    region = positive if stage == 1 else ~positive
                    command = flat + (next_goal - flat) * region
                if library is not None:
                    joint_targets = interpolate_joint_references(library, command - flat, region)
        for step in range(1, horizon + 1):
            if condition == "teacher":
                action = demonstration_action(env, rotation, path, None, step)
                if collect:
                    x = env._get_observations()["policy"]
                    x[:, -2 * pixels - 1] = 1.0 - (step - 1) / 240
                    inputs.append(x)
                    labels.append(action)
            elif condition == "hold-second" and stage == 1:
                action = torch.zeros_like(env._actions)
            elif joint_planner is not None or library is not None:
                action = ((joint_targets[:, step - 1] - env._joint_target) / env.cfg.joint_position_step).clamp(-1, 1)
            else:
                x = env._get_observations()["policy"]
                x[:, -2 * pixels - 1] = 1.0 - (step - 1) / 240
                observed_surface = at_start if surface_input == "start" else env.surface
                x[:, -2 * pixels : -pixels] = (observed_surface / 0.05).flatten(1)
                x[:, -pixels:] = ((command - observed_surface) / 0.02).flatten(1)
                action = act(actor, x)
            previous = env.surface.clone() if step == horizon else None
            _, _, terminated, timeout, _ = game.step(action)
            if record_joint_targets:
                recorded_targets.append(env._joint_target.clone())
            invalid |= terminated | timeout
            if step == 117:
                first = env.surface.clone()
        clearance = env._shaper_clearance(tops=None if hasattr(env, "training_window") else env.soil.height)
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
        if record_joint_targets:
            stages[-1]["joint_targets"] = torch.stack(recorded_targets, 1)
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
    parser.add_argument(
        "--library",
        type=Path,
        help="Condition a local linear interpolation of learned trajectories on the requested map.",
    )
    parser.add_argument(
        "--save-library",
        action="store_true",
        help="Store achieved maps and demonstration joint references for the interpolation control.",
    )
    parser.add_argument(
        "--separated",
        action="store_true",
        help="Train single two-pass requests on either side; split one final map for four-pass evaluation.",
    )
    parser.add_argument("--train", action="store_true", help="Fit on measured flat and disturbed stages.")
    parser.add_argument("--updates", type=int, default=96000)
    parser.add_argument("--goal-frame", choices=("flat-relative", "absolute"), default="flat-relative")
    parser.add_argument("--surface-input", choices=("live", "start"), default="live")
    parser.add_argument("--validation", action="store_true", help="Use distinct in-family calibration trajectories.")
    parser.add_argument("--fresh", action="store_true", help="Use a distinct pair of test case blocks.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--case-offset", type=int, default=0, help="Advance within the chosen design partition.")
    args = parser.parse_args()
    if not 2 <= args.cases <= 4096:
        parser.error("The shuffled-goal comparison requires between two and 4096 cases.")
    if (args.library or args.save_library) and not args.separated:
        parser.error("The interpolation control uses the separated target protocol.")
    args.output.mkdir(parents=True, exist_ok=True)
    task = "IsaacContrib-Franka-SandShape-HeightField"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.cases)
    cfg.flat_state_file = str(args.flat_state.resolve())
    cfg.seed, cfg.episode_length_s = 42, 18.0
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = cfg.sim.device
    if not 0 <= args.case_offset <= 10000 - args.cases:
        parser.error("Choose a case range within the prespecified partition.")
    ids = torch.arange(args.cases) + args.case_offset
    if not args.train and args.checkpoint is None and args.library is None:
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
        "controls_per_stage": 238 if args.separated else 216,
        "goal_frame": args.goal_frame,
        "surface_input": args.surface_input,
        "separated": args.separated,
        "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest() if args.library else None,
    }
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, agent_cfg), agent_cfg, inference=True)
        if args.checkpoint:
            runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=cfg.sim.device)
        actor = runner.get_inference_policy(device=cfg.sim.device)
        library = None
        if args.library:
            with np.load(args.library, allow_pickle=False) as data:
                if str(data["flat_state_sha256"]) != hashlib.sha256(args.flat_state.read_bytes()).hexdigest():
                    raise ValueError("The joint trajectory library uses a different settled bed.")
                library = tuple(torch.as_tensor(data[key], device=cfg.sim.device) for key in ("delta", "references_q"))
        designs = [design_cases(i, cfg.sim.device) for i in stage_ids]
        if args.train and args.separated:
            designs = designs[:1]
            result["stage_case_ids"] = result["stage_case_ids"][:1]
        refs = rollout(game, designs, collect=args.train, surface_input=args.surface_input, separated=args.separated)
        if args.train:
            good = ~refs[-1]["invalid"]
            for ref in refs:
                good &= ref["clear"] & ref["settled"]
                good &= (ref["target"] - ref["initial_surface"]).abs().mean((1, 2)) >= 0.000015
            inputs = torch.cat([r.pop("x")[good] for r in refs])
            labels = torch.cat([r.pop("y")[good] for r in refs])
            if args.save_library:
                delta = (refs[0]["target"] - refs[0]["initial_surface"])[good].flatten(1)
                q = inputs[:, :, :7] + game.unwrapped.cfg.joint_position_step * (inputs[:, :, 14:21] + labels)
                np.savez_compressed(
                    args.output / "trajectories.npz",
                    delta=delta.cpu().numpy(),
                    references_q=q.cpu().numpy(),
                    flat_state_sha256=hashlib.sha256(args.flat_state.read_bytes()).hexdigest(),
                    case_id=stage_ids[0].to(good.device)[good].cpu().numpy(),
                )
                if args.updates == 0:
                    return
            loss, _ = fit_phase_policy(
                actor,
                inputs,
                labels,
                game.unwrapped,
                args.updates,
                anneal=True,
                observe_surface=not args.separated,
                wide=args.separated,
            )
            result.update(
                valid_pairs=int(good.sum()),
                loss=loss,
                updates=args.updates,
                surface_feedback=not args.separated,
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
                    game,
                    designs,
                    actor,
                    refs,
                    condition,
                    goal_frame=args.goal_frame,
                    surface_input=args.surface_input,
                    separated=args.separated,
                    library=library,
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
