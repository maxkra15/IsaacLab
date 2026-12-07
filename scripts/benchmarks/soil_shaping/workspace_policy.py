# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit or replay a map-conditioned, seven-joint trajectory on the Franka tabletop."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from four_contact import digest
from rsl_rl.utils.utils import CudaGraphCallable
from warm_start import score

from isaaclab.app import launch_simulation

from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import BED_X, BED_Y
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

_MAP_SHAPE = (28, 32)
_CONTROLS = 216
_JOINTS = 7


def map_features(delta):
    """Encode the position, direction, and local shape of a signed height change in metres."""
    if delta.ndim != 3 or tuple(delta.shape[1:]) != _MAP_SHAPE or delta.dtype != torch.float32:
        raise ValueError("Expected float32 surface changes in metres with shape (batch, 28, 32).")
    rows, cols = _MAP_SHAPE
    size = (BED_X[1] - BED_X[0], BED_Y[1] - BED_Y[0])
    midpoint = delta.new_tensor((sum(BED_X) / 2, sum(BED_Y) / 2))
    xs = BED_X[0] + (torch.arange(cols, device=delta.device) + 0.5) * (size[0] / cols)
    ys = BED_Y[0] + (torch.arange(rows, device=delta.device) + 0.5) * (size[1] / rows)
    cells = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1)
    fill, cut = delta.clamp_min(0), (-delta).clamp_min(0)

    def centroid(weight):
        return (cells * weight[..., None]).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-8)[:, None]

    center = centroid(fill + cut)
    shift = centroid(fill) - centroid(cut)
    forward = F.normalize(shift, dim=1)
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), 1)
    axis = torch.linspace(-0.14, 0.14, 15, device=delta.device)
    x, y = torch.meshgrid(axis, axis, indexing="xy")

    def crop(offset):
        grid = (center[:, None, None, :] + offset - midpoint) / delta.new_tensor((size[0] / 2, size[1] / 2))
        return F.grid_sample(delta[:, None], grid, align_corners=False).flatten(1) * 100

    # Keep the location and orientation of the requested redistribution alongside two centered shape patches.
    fixed = crop(torch.stack((x, y), -1)[None])
    aligned = crop(x[None, :, :, None] * forward[:, None, None, :] + y[None, :, :, None] * lateral[:, None, None, :])
    coarse = F.avg_pool2d(delta[:, None], 4).flatten(1) * 100
    return torch.cat(
        (
            (center - midpoint) * 10,
            shift * 30,
            forward,
            fill.amax((1, 2))[:, None] * 100,
            cut.amax((1, 2))[:, None] * 100,
            fixed,
            aligned,
            coarse,
        ),
        1,
    )


def _network(inputs, outputs):
    return torch.nn.Sequential(
        torch.nn.Linear(inputs, 384),
        torch.nn.ELU(),
        torch.nn.Linear(384, 384),
        torch.nn.ELU(),
        torch.nn.Linear(384, outputs),
    )


def load_workspace_planner(checkpoint: Path, device: str | torch.device, flat_sha256: str):
    """Load a planner taking signed height changes in metres and returning (batch, 216, 7) joint targets in radians."""
    state = torch.load(checkpoint, weights_only=True, map_location=device)
    if state["bed_sha"] != flat_sha256:
        raise ValueError("The checkpoint was trained on a different measured bed.")
    net = _network(len(state["xm"]), len(state["ys"])).to(device)
    net.load_state_dict(state["network"])
    net.eval()

    @torch.inference_mode()
    def plan(delta):
        features = (map_features(delta) - state["xm"]) / state["xs"]
        coefficients = net(features) * state["ys"]
        joints = coefficients @ state["basis"].T + state["ym"]
        return joints.reshape(len(delta), _CONTROLS, _JOINTS)

    return plan


def _partition(paths, bed, seen, device):
    maps, joints = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if str(data["flat_state_sha256"]) != bed:
                raise ValueError(f"Different measured bed in {path}.")
            ids = data["case_id"]
            seed = int(data["draw_seed"])
            keys = {(seed, int(i)) for i in ids}
            if len(keys) != len(ids) or not seen.isdisjoint(keys):
                raise ValueError(f"Repeated (draw_seed, case_id) within or across partitions in {path}.")
            seen.update(keys)
            valid = data["valid"]
            goal, flat, q = data["goal"], data["flat"], data["joints"]
            if valid.dtype != np.bool_ or valid.shape != ids.shape or flat.shape != (len(ids), *_MAP_SHAPE):
                raise ValueError(f"Invalid mask or initial surface in {path}.")
            if goal.shape != flat.shape or q.shape != (len(ids), _CONTROLS, _JOINTS):
                raise ValueError(f"Incompatible goal or joint trajectory in {path}.")
            maps.append(goal[valid] - flat[valid])
            joints.append(q[valid])
    x = torch.as_tensor(np.concatenate(maps), device=device, dtype=torch.float32)
    y = torch.as_tensor(np.concatenate(joints), device=device, dtype=torch.float32)
    if not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("The partition needs finite, qualifying demonstrations.")
    return map_features(x), y.flatten(1)


def _fit(args, bed):
    device = torch.device(args.device)
    seen = set()
    x, joints = _partition(args.train, bed, seen, device)
    vx, vjoints = _partition(args.validation, bed, seen, device)
    if len(x) < 64 or args.updates < 1:
        raise ValueError("The 64-mode trajectory fit needs at least 64 training examples and one update.")
    torch.manual_seed(817213)
    xm, xs = x.mean(0), x.std(0).clamp_min(0.05)
    x, vx = (x - xm) / xs, (vx - xm) / xs
    ym = joints.mean(0)
    centered = joints - ym
    basis = torch.pca_lowrank(centered, q=64, center=False, niter=3)[2]
    y = centered @ basis
    ys = y.std(0).clamp_min(0.002).sqrt()
    y /= ys
    net = _network(x.shape[1], 64).to(device)
    rate = torch.tensor(0.0008, device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.0001, capturable=device.type == "cuda")

    def update():
        indices = torch.randint(len(x), (256,), device=device)
        loss = (net(x[indices]) - y[indices]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"loss": loss.detach()}

    step = CudaGraphCallable(update, device) if device.type == "cuda" else update
    history = {}
    best = float("inf")
    for i in range(1, args.updates + 1):
        if i in (args.updates // 2, args.updates * 13 // 16):
            rate.mul_(0.25)
        step()
        if i in (1000, 4000, 8000, 16000, 24000, args.updates):
            with torch.no_grad():
                predicted = (net(vx) * ys) @ basis.T + ym
                history[i] = (predicted - vjoints).square().mean().item()
            if history[i] < best:
                best = history[i]
                selected = dict(
                    network=deepcopy(net.state_dict()), xm=xm, xs=xs, ym=ym, ys=ys, basis=basis, update=i, bed_sha=bed
                )
    if not np.isfinite(best):
        raise RuntimeError("No checkpoint had a finite validation error.")
    path = args.output / "workspace-model.pt"
    torch.save(selected, path)
    receipt = {
        "training_cases": len(x),
        "validation_cases": len(vx),
        "selected_update": selected["update"],
        "validation_joint_mse_rad2": history,
        "flat_state_sha256": bed,
        "checkpoint_sha256": digest(path),
        "train": [digest(p) for p in args.train],
        "validation": [digest(p) for p in args.validation],
    }
    (args.output / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")


def _play(args, bed):
    with np.load(args.targets, allow_pickle=False) as data:
        if "flat_state_sha256" in data and str(data["flat_state_sha256"]) != bed:
            raise ValueError("The target archive identifies a different measured bed.")
        baseline = data[args.initial_key] if args.initial_key else 0.0
        delta = torch.as_tensor(data[args.goal_key] - baseline, dtype=torch.float32, device=args.device)
        first = None
        if args.first_key:
            first = torch.as_tensor(data[args.first_key] - baseline, dtype=torch.float32, device=args.device)
        ids = torch.as_tensor(data["case_id"] if "case_id" in data else np.arange(len(delta)), device=args.device)
    if not torch.isfinite(delta).all() or (first is not None and not torch.isfinite(first).all()):
        raise ValueError("Target surfaces must contain finite heights.")
    planner = load_workspace_planner(args.checkpoint, args.device, bed)
    q = planner(delta)
    if len(q) < 1 or ids.shape != (len(q),) or (first is not None and first.shape != delta.shape):
        raise ValueError("Expected at least one target and matching case IDs and optional first-pass maps.")
    task = "IsaacContrib-Franka-SandShape-HeightField"
    cfg = parse_env_cfg(task, device=args.device, num_envs=len(q))
    cfg.seed, cfg.flat_state_file = 42, str(args.flat_state.resolve())
    cfg.episode_length_s = _CONTROLS * cfg.sim.dt * cfg.decimation
    cfg.require_pass_progress = first is not None
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        game.reset()
        env = game.unwrapped
        start = env.surface.clone()
        lanes = torch.arange(len(q), device=env.device)

        def actions(_):
            references = q[lanes, env.episode_length_buf.clamp(max=_CONTROLS - 1)]
            return ((references - env._joint_target) / cfg.joint_position_step).clamp(-1, 1)

        summary = score(
            game,
            actions,
            start + delta,
            torch.ones_like(ids, dtype=torch.bool),
            ids,
            "policy",
            None,
            args.output,
            pass_reference=start + first if first is not None else None,
        )
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("fit", help="Fit physically demonstrated joint trajectories.")
    fit.add_argument("--train", type=Path, nargs="+", required=True)
    fit.add_argument("--validation", type=Path, nargs="+", required=True)
    fit.add_argument("--updates", type=int, default=32000)
    play = modes.add_parser("play", help="Replay a requested height change and save the physical endpoint.")
    play.add_argument("--checkpoint", type=Path, required=True)
    play.add_argument("--targets", type=Path, required=True)
    play.add_argument("--goal-key", default="delta")
    play.add_argument("--initial-key", help="Subtract this initial surface from absolute goal and first-pass maps.")
    play.add_argument("--first-key", help="Use this measured intermediate map for the two-pass success criterion.")
    for command in (fit, play):
        command.add_argument("--flat-state", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    bed = digest(args.flat_state)
    if args.mode == "fit":
        _fit(args, bed)
    else:
        _play(args, bed)


if __name__ == "__main__":
    main()
