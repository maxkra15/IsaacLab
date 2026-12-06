# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score one-action 15 Hz PPO after a localized sand disturbance and a temporary depth outage."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict
from warm_start import assign

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

TASK = "IsaacContrib-Franka-SandShape-HeightField"
CONDITIONS = ("sham_live", "sham_frozen", "brush_live", "brush_frozen")


def disturb(env, initial, target, brush):
    """Advance the conservative soil for a brief external brush with the robot held between controls.

    Both conditions receive identical elapsed soil dynamics. The sham tool stays above the surface.
    The auxiliary rounded pad acts only on the soil; robot contact feedback and servo state are preserved.
    """
    soil = env.soil
    original_pose, original_force = soil.previous_pose.clone(), soil.reaction.clone()
    heights = soil.height
    volume_before = heights.double().sum((1, 2))
    site = (target - initial).flatten(1).argmax(1)
    xy = env._cells.reshape(-1, 2)[site].clone()
    xy[:, 0].clamp_(env._bed_x[0] + 0.05, env._bed_x[1] - 0.05)
    xy[:, 1].clamp_(env._bed_y[0] + 0.05, env._bed_y[1] - 0.05)
    z = env.surface.flatten(1).gather(1, site[:, None]).squeeze(1) - env._bed_floor_z
    pose = torch.zeros_like(original_pose)
    pose[:, 6] = 1.0
    pose[:, :2] = xy
    pose[:, 0] -= 0.02
    pose[:, 2] = heights.amax((1, 2)) + 0.025
    raised = pose[:, 2].clone()
    down = torch.where(brush, (z - 0.012).clamp_min(0.0), raised)
    soil.previous_pose.copy_(pose)
    native_pose = wp.from_torch(pose)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device))):
        for tick in range(1, 49):
            pose[:, 0] = xy[:, 0] - 0.02 + 0.04 * min(max((tick - 12) / 24, 0.0), 1.0)
            fraction = min(tick / 12, 1.0, (48 - tick) / 12)
            pose[:, 2] = raised + fraction * (down - raised)
            soil.step(native_pose)
    soil.previous_pose.copy_(original_pose)
    soil.reaction.copy_(original_force)
    rows, cols = env.cfg.heightmap_shape
    env.surface.copy_(heights.view(env.num_envs, rows, 2, cols, 2).mean((2, 4)) + env._bed_floor_z)
    torch.testing.assert_close(heights.double().sum((1, 2)), volume_before, rtol=2e-6, atol=0.0)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_goals(args, env):
    if args.goals is None:
        return env.shape_task.target[: args.cases].clone(), env.shape_task.case_ids[: args.cases].tolist()
    with np.load(args.goals, allow_pickle=False) as data:
        if str(data["flat_state_sha256"]) != fingerprint(args.flat_state):
            raise ValueError("The target archive and environment must use the same flat bed.")
        selected = slice(args.offset, args.offset + args.cases)
        delta = torch.as_tensor(data["goal"][selected] - data["flat"][selected], device=env.device)
        if len(delta) != args.cases:
            raise ValueError("Requested cases exceed the supplied target archive.")
        return env.surface[: args.cases] + delta, data["case_id"][selected].tolist()


@torch.no_grad()
def evaluate(args, cfg):
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(TASK, cfg=cfg) as game:
        env = game.unwrapped
        actor = None
        if args.checkpoint:
            agent = load_cfg_from_registry(TASK, f"rsl_rl_joint_{args.arch}_cfg_entry_point")
            agent.device = env.device
            runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, agent), agent, inference=True)
            runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=env.device)
            actor = runner.get_inference_policy(device=env.device).eval()
            actor.reset()
        game.reset(seed=args.seed)
        goal, ids = load_goals(args, env)
        goal = goal.repeat(4, 1, 1)
        assign(env, goal)
        hold = env._joint_target.clone()
        initial = env.surface.clone()
        n = args.cases
        condition = torch.arange(4, device=env.device).repeat_interleave(n)
        rows, cols = cfg.heightmap_shape
        cells = rows * cols
        last = torch.zeros_like(initial).flatten(1)
        seen = torch.zeros_like(last, dtype=torch.bool)
        finished = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        success, invalid = finished.clone(), finished.clone()
        start_error = (initial - goal).abs().mean((1, 2)) * 1000
        final = start_error.clone()
        reveal_tick = args.brush_tick + args.blind_ticks
        for tick in range(env.max_episode_length):
            if tick == args.brush_tick:
                eligible = ~finished
                before = env.surface.clone()
                paired = before.view(4, n, rows, cols)
                pre_difference = (paired - paired[0]).abs().amax((0, 2, 3)) * 1000
                disturbed_start = (before - goal).abs().mean((1, 2)) * 1000
                # The chosen target is fixed and no intervention moves the actor's joints.
                disturb(env, initial, goal, condition >= 2)
                jump = env.surface - before
                differential = (jump[2 * n : 3 * n] - jump[:n]).abs()
                disturbed_peak = 1000 * differential.amax((1, 2))
                area = (env._bed_x[1] - env._bed_x[0]) * (env._bed_y[1] - env._bed_y[0])
                moved_cm3 = 0.5e6 * area * differential.mean((1, 2))
                affected = (differential > 0.001).repeat(4, 1, 1).flatten(1)
                post_brush = (env.surface - goal).abs().mean((1, 2)) * 1000
            x = env._get_observations()["policy"]
            height = x[:, 28 : 28 + cells]
            visibility = x[:, 28 + 2 * cells :].bool()
            if tick < args.brush_tick:
                last = torch.where(visibility, height, last)
                seen |= visibility
            elif tick < reveal_tick:
                height.zero_()
                x[:, 28 + 2 * cells :].zero_()
            else:
                if tick == reveal_tick:
                    reveal_eligible = ~finished
                    reveal_error = (env.surface - goal).abs().mean((1, 2)) * 1000
                    visible_fraction = (visibility & affected).sum(1) / affected.sum(1).clamp_min(1)
                # A stale depth frame can reveal only soil actually seen before the outage.
                stale = (condition % 2 == 1)[:, None]
                shown = visibility & (~stale | seen)
                height.copy_(torch.where(stale, torch.where(shown, last, 0), height))
                x[:, 28 + 2 * cells :].copy_(shown)
            command = hold if actor is None else actor(TensorDict({"policy": x}, batch_size=[env.num_envs]))
            _, _, terminal, timeout, info = game.step(command)
            reset = terminal | timeout
            ended = reset & ~finished
            final = torch.where(ended, info["shape_error_m"] * 1000, final)
            success |= ended & info["shape_success"]
            invalid |= ended & info["shape_invalid"]
            finished |= ended
            if actor is not None:
                actor.reset(reset)
        if not finished.all():
            raise RuntimeError("A scored episode did not return its terminal metric.")
        eligible_pairs = eligible.view(4, n).all(0) & reveal_eligible.view(4, n).all(0)
        # Positive difference in differences means current depth reduced the cost of the brush.
        sham_live, sham_frozen, brush_live, brush_frozen = final.view(4, n)
        benefit = (brush_frozen - sham_frozen) - (brush_live - sham_live)
        metrics = dict(
            initial_mae_mm=start_error,
            pre_brush_mae_mm=disturbed_start,
            post_brush_mae_mm=post_brush,
            reveal_mae_mm=reveal_error,
            final_mae_mm=final,
            recovered_after_reveal_mm=reveal_error - final,
            final_progress=1 - final / start_error.clamp_min(1e-6),
            visible_changed_fraction_at_reveal=visible_fraction,
            successes=success,
            invalids=invalid,
        )
        return dict(
            case_id=ids,
            seed=args.seed,
            conditions=CONDITIONS,
            hz=15,
            brush_tick=args.brush_tick,
            blind_ticks=args.blind_ticks,
            flat_sha256=fingerprint(args.flat_state),
            goals_sha256=fingerprint(args.goals) if args.goals else "procedural held-out",
            checkpoint_sha256=fingerprint(args.checkpoint) if args.checkpoint else "absolute hold",
            eligible_for_paired_recovery=eligible_pairs.tolist(),
            peak_brush_effect_mm=disturbed_peak.tolist(),
            redistributed_cm3=moved_cm3.tolist(),
            pre_brush_pair_max_cell_difference_mm=pre_difference.tolist(),
            paired_feedback_benefit_mm=[
                b if use else None for b, use in zip(benefit.tolist(), eligible_pairs.tolist(), strict=True)
            ],
            by_condition={k: v.reshape(4, n).tolist() for k, v in metrics.items()},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", required=True, type=Path)
    parser.add_argument(
        "--goals", type=Path, help="Disjoint workspace archive. Defaults to procedural held-out targets."
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="RSL joint actor. Without a checkpoint hold the initial joints."
    )
    parser.add_argument("--arch", choices=("ppo", "gru"), default="ppo")
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=18107)
    parser.add_argument("--brush-tick", type=int, default=32)
    parser.add_argument("--blind-ticks", type=int, default=3, help="Number of 15 Hz ticks without a camera frame.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cases < 1 or args.offset < 0 or (args.offset and args.goals is None):
        parser.error("Use a positive case count and a nonnegative archive offset.")
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=4 * args.cases)
    cfg.flat_state_file = str(args.flat_state)
    cfg.absolute_joint_positions = True
    cfg.overhead_camera_position = (0.51, 0.0, 0.85)
    cfg.decimation = round(1 / (15 * cfg.sim.dt))
    cfg.seed = args.seed
    cfg.goal_split = "heldout"
    if args.brush_tick < 1 or args.blind_ticks < 1 or args.brush_tick + args.blind_ticks >= cfg.episode_length_s * 15:
        parser.error("The brush and camera reveal must occur inside the episode.")
    result = evaluate(args, cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
