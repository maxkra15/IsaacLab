# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train one goal-conditioned SAC actor from true and hindsight soil transitions."""

import argparse
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.distributed as dist
from collect_hindsight import APPROACH, HORIZON, LOWER
from rsl_rl.algorithms import SAC
from rsl_rl.storage import ReplayBuffer
from rsl_rl.utils import resolve_class
from tensordict import TensorDict

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.shape_agent import FrankaSoilShapeSACCfg
from isaaclab_tasks.contrib.franka_sand_shaping.surface_goals import (
    cut_goal_statistics,
    settled_surface_success,
    surface_cut_mask,
    surface_receiver_mask,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = "IsaacContrib-Franka-SandShape-HeightField"
ROBOT_FEATURES = 29
CONTROL_HZ = 15
ARCHIVE_PERIOD = 4
ARCHIVE_PREFILL_BATCHES = 2


def pack(observation):
    return TensorDict({"policy": observation}, batch_size=[len(observation)])


def surface(observation, cells):
    """Recover the pre-reset surface in metres from the native observation."""
    return observation[:, ROBOT_FEATURES : ROBOT_FEATURES + cells] * 0.05


def add_transition(storage, observation, action, reward, successor, done):
    """Write an ordinary one-step SAC transition with no bootstrap at episode ends."""
    transition = ReplayBuffer.Transition()
    transition.observations = pack(observation)
    transition.actions = action
    transition.rewards = reward
    transition.next_observations = pack(successor)
    transition.dones = done
    transition.terminated = done
    storage.add_transition(transition)


@torch.no_grad()
def collect(game, learner, args, random_policy):
    """Record real transitions and settled achieved shapes from a synchronized bout."""
    env = game.unwrapped
    observation = game.reset()[0]["policy"]
    n = len(observation)
    grid = env.surface.shape[1:]
    cells = math.prod(grid)
    start = surface(observation, cells)
    achieved = start.clone()
    achieved_tick = torch.full((n,), -1, dtype=torch.long, device=observation.device)
    active = torch.ones(n, dtype=torch.bool, device=observation.device)
    actions = observation.new_zeros(n, 7)
    goal_reached = torch.zeros_like(active)
    invalid_episode = torch.zeros_like(active)
    records = []
    for tick in range(env.max_episode_length):
        if random_policy:
            if tick % args.noise_hold == 0:
                actions = torch.empty_like(actions).uniform_(-args.exploration, args.exploration)
        else:
            actions = learner.act(pack(observation))
        next_dict, reward, terminated, timeout, metrics = game.step(actions)
        done = terminated | timeout
        final = metrics["final_obs"]["policy"]
        next_observation = next_dict["policy"]
        successor = torch.where(done[:, None], final, next_observation)
        invalid = metrics["shape_invalid"]
        # Keep invalid terminals in replay without injecting non-finite states.
        successor = torch.where(invalid[:, None], observation, successor)
        settled = metrics["shape_clear_settled"] & ~invalid
        changed = surface(successor, cells) - start
        significant = (changed.abs().mean(1) >= args.minimum_change_mm * 1e-3) & (changed.amin(1) <= -0.002)
        if not args.cut_only:
            significant &= changed.amax(1) >= 0.002
        candidate = active & settled & significant
        achieved.copy_(torch.where(candidate[:, None], surface(successor, cells), achieved))
        achieved_tick.masked_fill_(candidate, tick)
        goal_reached.logical_or_(active & metrics["shape_success"])
        invalid_episode.logical_or_(active & invalid)
        active.logical_and_(~done)
        records.append((observation, actions, reward.clone(), successor, done.clone(), settled.clone()))
        observation = next_observation
        learner.num_env_steps += 1
    # The actor keeps references to its latest input and action until they are consumed.
    learner.transition.clear()
    return records, start, achieved, achieved_tick, goal_reached, invalid_episode, grid


@torch.no_grad()
def store(learner, collection, hindsight_probability, flexible_receivers=False, cut_only=False):
    """Relabel residual maps and terminal semantics when an attainable goal is available."""
    records, start, achieved, goal_tick, goal_reached, invalid, grid = collection
    n, cells = start.shape
    residual = slice(ROBOT_FEATURES + cells, ROBOT_FEATURES + 2 * cells)
    mask_features = slice(residual.stop, None)
    initial_grid = start.reshape(n, *grid)
    goal_grid = achieved.reshape_as(initial_grid)
    goal_mask, score = goal_contract(initial_grid, goal_grid, flexible_receivers, cut_only)
    mask_input = goal_mask.flatten(1) if goal_mask is not None else None
    offered = (goal_tick >= 0) & (torch.rand(n, device=start.device) < hindsight_probability)
    hindsight_active = offered.clone()
    relabeled = torch.zeros((), dtype=torch.long, device=start.device)
    hits = torch.zeros_like(relabeled)
    for tick, (obs, act, reward, next_obs, done, settled) in enumerate(records):
        add_transition(learner.storage, obs, act, reward, next_obs, done)
        if hindsight_probability == 0:
            continue
        # Keep one fixed-width batch per replay write. Where hindsight is not
        # admissible, the underlying true transition is still valid data.
        other = obs.clone()
        other_next = next_obs.clone()
        past_height = surface(obs, cells)
        current_height = surface(next_obs, cells)
        use_hindsight = hindsight_active[:, None]
        before_error = (achieved - past_height) / 0.02
        after_error = (achieved - current_height) / 0.02
        if cut_only:
            before_error *= mask_input
            after_error *= mask_input
        other[:, residual] = torch.where(use_hindsight, before_error, obs[:, residual])
        other_next[:, residual] = torch.where(use_hindsight, after_error, next_obs[:, residual])
        if mask_input is not None:
            other[:, mask_features] = torch.where(use_hindsight, mask_input, obs[:, mask_features])
            other_next[:, mask_features] = torch.where(use_hindsight, mask_input, next_obs[:, mask_features])
        reached = score(initial_grid, goal_grid, current_height.reshape_as(initial_grid), goal_mask)
        success = hindsight_active & settled & reached
        synthetic_done = success | (tick >= goal_tick) | done
        add_transition(
            learner.storage,
            other,
            act,
            torch.where(hindsight_active, success.to(reward.dtype), reward),
            other_next,
            torch.where(hindsight_active, synthetic_done, done),
        )
        relabeled += hindsight_active.sum()
        hits += success.sum()
        hindsight_active.logical_and_(~synthetic_done)
    return torch.stack((goal_reached.sum(), invalid.sum(), (goal_tick >= 0).sum(), relabeled, hits))


def cut_success(initial, target, surface, mask):
    return cut_goal_statistics(initial, target, surface, mask)[1]


def goal_contract(initial, target, flexible_receivers, cut_only):
    """Use the same objective and observed mask as the online task."""
    if cut_only:
        return surface_cut_mask(initial, target), cut_success
    return (surface_receiver_mask(initial, target) if flexible_receivers else None), settled_surface_success


class ExperienceArchive:
    """Keep measured successful short bouts compact and sample them into native SAC replay."""

    def __init__(self, path, flat_state, grid, device, flexible_receivers=False, cut_only=False):
        with flat_state.open("rb") as stream:
            flat_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        self.first_tick = APPROACH + LOWER
        self.cut_only = cut_only
        with np.load(path, allow_pickle=False) as data:
            if (
                str(data["split"]) != "train"
                or str(data["flat_state_sha256"]) != flat_sha
                or int(data["control_hz"]) != CONTROL_HZ
                or not np.isclose(data["control_dt"], 1 / CONTROL_HZ)
                or not np.array_equal(data["observation_ticks"], np.arange(HORIZON))
            ):
                raise ValueError("Experience needs a training split on the same bed with every 15 Hz frame.")
            actions = data["joint_action"]
            robot = data["robot_before_action"]
            height = data["surface_before_action"]
            goal = data["goal"]
            count = len(goal)
            if (
                actions.shape != (count, HORIZON, 7)
                or robot.shape != (count, HORIZON, ROBOT_FEATURES)
                or height.shape != (count, HORIZON, *grid)
                or goal.shape != (count, *grid)
                or any(array.dtype != np.float32 for array in (actions, robot, goal))
                or not np.all(data["active_ticks"] == HORIZON)
                or not np.all(robot[..., -1] == 1.0)
                or not all(np.isfinite(array).all() for array in (actions, robot, height, goal))
                or (np.abs(actions) > 1.0 + 1.0e-5).any()
            ):
                raise ValueError("Invalid native proprioception, height map or normalized joint increments.")
            first = self.first_tick
            initial = torch.from_numpy(height[:, first].astype(np.float32))
            target = torch.from_numpy(goal)
            goal_mask, score = goal_contract(initial, target, flexible_receivers, cut_only)
            valid = data["valid"] & score(initial, target, target, goal_mask).numpy()
            self.goal_mask = goal_mask[valid].to(device).flatten(1) if goal_mask is not None else None
            if not valid.any():
                raise ValueError("No physical archive episode meets the selected goal from the near start.")
            self.actions = torch.as_tensor(actions[valid, first:], device=device).clamp_(-1.0, 1.0)
            self.robot = torch.as_tensor(robot[valid, first:], device=device)
            self.height = torch.as_tensor(height[valid, first:], device=device)
            self.goal = torch.as_tensor(goal[valid], device=device).flatten(1)
            with path.open("rb") as stream:
                archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
            self.metadata = {
                "archive_sha256": archive_sha,
                "flat_state_sha256": flat_sha,
                "draw_seed": int(data["draw_seed"]),
                "qualified_episodes": len(self.goal),
                "first_control": first,
                "terminal_control": HORIZON,
                "prefill_batches": ARCHIVE_PREFILL_BATCHES,
            }

    @torch.no_grad()
    def insert(self, storage):
        """Insert one fixed-width batch of independently sampled archived episodes."""
        n = storage.num_envs
        rows = torch.randint(len(self.goal), (n,), device=self.goal.device)
        goal = self.goal[rows]
        robot = self.robot[rows]
        height = self.height[rows].float().flatten(2)
        actions = self.actions[rows]
        error = (goal[:, None] - height) / 0.02
        mask = self.goal_mask[rows] if self.goal_mask is not None else None
        if self.cut_only:
            error *= mask[:, None]
        observations = (robot, height / 0.05, error)
        # The settled map is measured after the last action. Keep the last
        # proprioception for this terminal row; its value is never bootstrapped.
        endpoint = (robot[:, -1], goal / 0.05, torch.zeros_like(goal))
        if mask is not None:
            observations = (*observations, mask[:, None].expand(-1, robot.shape[1], -1))
            endpoint = (*endpoint, mask)
        observations = torch.cat(observations, dim=2)
        endpoint = torch.cat(endpoint, dim=1)
        continues = torch.zeros(n, dtype=torch.bool, device=goal.device)
        for tick in range(observations.shape[1] - 1):
            add_transition(
                storage,
                observations[:, tick],
                actions[:, tick],
                continues.float(),
                observations[:, tick + 1],
                continues,
            )
        done = ~continues
        add_transition(storage, observations[:, -1], actions[:, -1], done.float(), endpoint, done)
        return n


def agent_config(args, multi_gpu):
    cfg = FrankaSoilShapeSACCfg()
    cfg.algorithm.class_name = "SAC"
    cfg.algorithm.critic_loss_type = "mse"
    cfg.algorithm.num_return_steps = 1
    cfg.algorithm.replay_buffer_capacity = args.replay_size
    cfg.algorithm.max_replay_memory_fraction = args.replay_memory_fraction
    cfg.algorithm.batch_size = args.batch_size
    cfg.algorithm.num_warmup_transitions = args.batch_size
    cfg.algorithm.num_updates = args.updates
    cfg.algorithm.use_cuda_graph = not args.eager
    cfg.actor.distribution_cfg.init_std = 0.30
    native = cfg.to_dict()
    native["multi_gpu"] = multi_gpu
    return native


def load_policy(path, observation, device):
    """Load the physical-action actor trained by this benchmark, without simulator-side planning."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = checkpoint["infos"]["actor"]
    actor, kwargs = resolve_class(cfg)
    model = actor(pack(observation), {"actor": ["policy"]}, "actor", 7, **kwargs).to(device)
    model.load_state_dict(checkpoint["actor_state_dict"])
    return model.eval()


def train(args, multi_gpu):
    rank = multi_gpu["global_rank"] if multi_gpu else 0
    world_size = multi_gpu["world_size"] if multi_gpu else 1
    total_envs = world_size * args.num_envs
    torch.manual_seed(args.seed + rank)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed + rank
    cfg.flat_state_file = str(args.flat_state)
    cfg.contact_reset_file = str(args.reset_bank)
    cfg.contact_reset_sgs = True
    cfg.reset_bank_probability = args.contact_probability
    cfg.binary_shape_reward = True
    cfg.flexible_shape_receivers = args.flexible_receivers
    cfg.cut_only_shape = args.cut_only
    cfg.absolute_joint_positions = False
    cfg.integrate_joint_targets = True
    cfg.observe_episode_time = False
    cfg.decimation = round(1 / (CONTROL_HZ * cfg.sim.dt))
    cfg.episode_length_s = args.steps * (cfg.sim.dt * cfg.decimation)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    archive = None
    if args.experience_archive:
        archive = ExperienceArchive(
            args.experience_archive,
            args.flat_state,
            cfg.heightmap_shape,
            args.device,
            args.flexible_receivers,
            args.cut_only,
        )
    native = agent_config(args, multi_gpu)
    info = {
        "actor": native["actor"],
        "action": "seven normalized increments of the integrated joint targets",
        "joint_position_step_rad": cfg.joint_position_step,
        "control_hz": CONTROL_HZ,
        "observe_episode_time": cfg.observe_episode_time,
        "flexible_receivers": args.flexible_receivers,
        "cut_only": args.cut_only,
        "world_size": world_size,
        "total_envs": total_envs,
        "experience_archive": (
            {**archive.metadata, "archive_period_bouts": args.archive_every} if archive is not None else None
        ),
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    if rank == 0:
        (args.output / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    with (
        launch_simulation(cfg, {"headless": True, "visualizer": "none"}),
        gym.make(TASK, cfg=cfg) as game,
        ExitStack() as cleanup,
    ):
        log = cleanup.enter_context((args.output / "metrics.jsonl").open("w")) if rank == 0 else None
        run = None
        if rank == 0 and args.wandb_project:
            import wandb

            run = wandb.init(project=args.wandb_project, name=args.wandb_run_name, dir=str(args.output), config=info)
            cleanup.callback(run.finish)
        env = game.unwrapped
        observation = game.reset()[0]["policy"]
        dimensions = SimpleNamespace(num_envs=env.num_envs, num_actions=7)
        learner = SAC.construct_algorithm(pack(observation), dimensions, native, args.device)
        cleanup.callback(learner.release_cuda_graphs)
        if args.checkpoint and rank == 0:
            checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
            learner.load(checkpoint, load_cfg={"actor": True, "critic": True}, strict=True)
        learner.train_mode()
        if multi_gpu is not None:
            print(f"Rank {rank}/{world_size} synchronizing native SAC on {args.device}", flush=True)
            learner.broadcast_parameters()
        initial_archived_episodes = 0
        if archive is not None:
            for _ in range(ARCHIVE_PREFILL_BATCHES):
                initial_archived_episodes += archive.insert(learner.storage)
        for iteration in range(1, args.iterations + 1):
            if args.profile_phases:
                torch.cuda.synchronize(args.device)
            began = perf_counter()
            previous_steps = learner.num_env_steps
            collection = collect(game, learner, args, random_policy=iteration <= args.random_bouts)
            if args.profile_phases:
                torch.cuda.synchronize(args.device)
                collected_at = perf_counter()
            counts = store(learner, collection, args.hindsight, args.flexible_receivers, args.cut_only)
            archived_episodes = initial_archived_episodes if iteration == 1 else 0
            if archive is not None and iteration % args.archive_every == 0:
                archived_episodes += archive.insert(learner.storage)
            if args.profile_phases:
                torch.cuda.synchronize(args.device)
                stored_at = perf_counter()
            losses, stats = learner.update()
            capacity = learner.storage.num_slots * learner.storage.num_envs
            counts = torch.cat((counts, counts.new_tensor((archived_episodes, learner.storage.size, capacity))))
            if args.profile_phases:
                torch.cuda.synchronize(args.device)
                updated_at = perf_counter()
                phase_times = torch.tensor(
                    (collected_at - began, stored_at - collected_at, updated_at - stored_at),
                    dtype=torch.float64,
                    device=args.device,
                )
                if multi_gpu is not None:
                    dist.all_reduce(phase_times, op=dist.ReduceOp.MAX)
            if multi_gpu is not None:
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            if rank != 0:
                continue
            success, invalid, achieved, relabeled, hindsight_hits, archived_episodes, replay_size, replay_capacity = (
                counts.tolist()
            )
            if iteration == 1:
                allocation = sum(
                    value.numel() * value.element_size() for value in learner.storage.transitions.values(True, True)
                )
                replay_config = {
                    "replay_capacity": replay_capacity,
                    "replay_capacity_rank0": capacity,
                    "replay_allocation_bytes_rank0": allocation,
                }
                info.update(replay_config)
                (args.output / "config.json").write_text(json.dumps(info, indent=2) + "\n")
                if run is not None:
                    run.config.update(replay_config)
            steps_this_bout = (learner.num_env_steps - previous_steps) * total_envs
            step_rate = steps_this_bout / (perf_counter() - began)
            profile = {}
            if args.profile_phases:
                collect_s, replay_s, learner_s = phase_times.tolist()
                profile = {
                    "collection_seconds": collect_s,
                    "replay_seconds": replay_s,
                    "learner_seconds": learner_s,
                    "collection_control_steps_per_second": steps_this_bout / collect_s,
                }
            row = dict(
                iteration=iteration,
                control_steps=learner.num_env_steps * total_envs,
                control_steps_per_second=step_rate,
                replay_transitions=replay_size,
                replay_capacity=replay_capacity,
                episodes=total_envs,
                success=success,
                invalid=invalid,
                physically_achieved=achieved,
                hindsight_transitions=relabeled,
                hindsight_success=hindsight_hits,
                archived_episodes=archived_episodes,
                losses=losses,
                stats=stats,
                **profile,
            )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if run is not None:
                run.log(
                    {
                        "Soil/success_rate": success / total_envs,
                        "Soil/achieved_rate": achieved / total_envs,
                        "Soil/invalid_rate": invalid / total_envs,
                        "Soil/hindsight_transitions": relabeled,
                        "Soil/hindsight_success": hindsight_hits,
                        "Soil/archived_episodes": archived_episodes,
                        "Train/control_steps": row["control_steps"],
                        "Train/control_steps_per_second": step_rate,
                        "Train/replay_transitions": replay_size,
                        **{f"Profile/{key}": value for key, value in profile.items()},
                        **{f"Rank0Loss/{key}": value for key, value in losses.items()},
                        **{f"Rank0/{key}": value for key, value in stats.items()},
                    },
                    step=iteration,
                )
            if iteration == 1 or iteration % args.log_every == 0 or iteration == args.iterations:
                print(
                    f"Bout {iteration}: {success}/{total_envs} real, "
                    f"{achieved} physical goals, {relabeled} hindsight transitions, "
                    f"{hindsight_hits} hindsight successes, {archived_episodes} archived, {invalid} invalid, "
                    f"{step_rate:,.0f} control steps/s",
                    flush=True,
                )
            if iteration % args.save_every == 0 or iteration == args.iterations:
                checkpoint_path = args.output / f"model_{iteration}.pt"
                write_path = checkpoint_path.with_suffix(".tmp")
                torch.save({**learner.save(), "iter": iteration, "infos": info}, write_path)
                write_path.replace(checkpoint_path)
                if run is not None:
                    run.save(str(checkpoint_path), base_path=str(args.output), policy="now")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--reset-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Warm start native actor and critics with fresh replay.")
    parser.add_argument("--experience-archive", type=Path, help="Prefill and refresh replay with measured goals.")
    parser.add_argument("--archive-every", type=int, default=ARCHIVE_PERIOD, help="Bouts between archive batches.")
    parser.add_argument("--seed", type=int, default=31047)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=128, help="Physical trays per GPU.")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--random-bouts", type=int, default=8)
    parser.add_argument("--noise-hold", type=int, default=8)
    parser.add_argument("--exploration", type=float, default=0.45)
    parser.add_argument("--contact-probability", type=float, default=1.0)
    parser.add_argument("--minimum-change-mm", type=float, default=0.015)
    parser.add_argument("--hindsight", type=float, default=0.8)
    parser.add_argument("--replay-size", type=int, default=131_072)
    parser.add_argument("--replay-memory-fraction", type=float, default=0.15)
    parser.add_argument("--profile-phases", action="store_true", help="Synchronize optional phase timings.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--eager", action="store_true")
    goal_mode = parser.add_mutually_exclusive_group()
    goal_mode.add_argument("--flexible-receivers", action="store_true", help="Allow material within receiving regions.")
    goal_mode.add_argument("--cut-only", action="store_true", help="Score the cut and limit unintended excavation.")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-run-name")
    args = parser.parse_args()
    if (
        min(
            args.num_envs,
            args.steps,
            args.iterations,
            args.noise_hold,
            args.archive_every,
            args.replay_size,
            args.batch_size,
            args.updates,
            args.save_every,
            args.log_every,
        )
        < 1
        or args.random_bouts < 0
    ):
        parser.error("Use positive counts and a nonnegative number of random bouts.")
    if not 0 < args.replay_memory_fraction <= 1:
        parser.error("Replay memory fraction must be in (0, 1].")
    if args.replay_size < max(args.num_envs, args.batch_size):
        parser.error("Replay capacity must fit a full environment write and learner batch.")
    if not 0 <= args.hindsight <= 1 or not 0 <= args.contact_probability <= 1:
        parser.error("Hindsight and contact-reset probabilities must lie in [0, 1].")
    if not 0 < args.exploration <= 1 or not math.isfinite(args.minimum_change_mm) or args.minimum_change_mm <= 0:
        parser.error("Use a relative exploration amplitude in (0, 1] and a positive deformation cutoff.")
    if not args.device.startswith("cuda"):
        parser.error("Use a CUDA device for the GPU height-field environment.")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        train(args, None)
        return
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    args.device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    try:
        train(args, {"global_rank": rank, "local_rank": local_rank, "world_size": world_size})
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
