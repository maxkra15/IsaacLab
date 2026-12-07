# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit an absolute joint policy with a learned action head indexed by elapsed control time."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from rsl_rl.utils.utils import CudaGraphCallable
from torch import nn
from workspace_policy import map_features


class TimedJointPolicy(nn.Module):
    """Map a signed height image and a control index to one joint setpoint in radians."""

    def __init__(self, input_size, basis, scale, joint_mean, feature_mean, feature_scale):
        super().__init__()
        self.register_buffer("joint_mean", joint_mean.reshape(-1, 7))
        self.register_buffer("joint_weights", (basis * scale).T.reshape(-1, len(self.joint_mean), 7).permute(1, 2, 0))
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_scale", feature_scale)
        self.spatial = nn.Sequential(
            nn.Linear(input_size, 384), nn.ELU(), nn.Linear(384, 384), nn.ELU(), nn.Linear(384, len(scale))
        )

    def forward(self, map_features, control):
        latent = self.spatial((map_features - self.feature_mean) / self.feature_scale)
        return (self.joint_weights[control] @ latent[..., None]).squeeze(-1) + self.joint_mean[control]


def load(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    controller = TimedJointPolicy(**checkpoint["parameters"]).to(device).eval()
    controller.load_state_dict(checkpoint["weights"])
    return controller, checkpoint


def encode_goal(goal, flat, initial=None, robot=None, *, two_sided=False):
    """Register the intended cut/fill, optionally conditioned on the observed reset state."""
    delta = goal - flat
    if two_sided:
        north = torch.arange(delta.shape[-2], device=delta.device) >= delta.shape[-2] // 2
        return torch.cat([map_features(delta * half[None, :, None]) for half in (~north, north)], dim=1)
    if initial is None:
        return map_features(delta)
    sensed_change = initial - flat
    coarse = torch.nn.functional.avg_pool2d(sensed_change[:, None], 4).flatten(1) * 100
    return torch.cat((map_features(goal - flat), map_features(goal - initial), coarse, robot), dim=1)


def partition(paths, bed_sha, seen, device, length, reset_aware, two_sided):
    features, labels = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            if str(shard["flat_state_sha256"]) != bed_sha:
                raise ValueError(f"Different measured flat state in {path}.")
            valid = shard["valid"]
            seed = int(shard["draw_seed"])
            ids = shard["case_id"]
            variant = "visibility_before_action" in shard
            keys = {(seed, int(i), variant) for i in ids}
            if len(keys) != len(valid) or not keys.isdisjoint(seen):
                raise ValueError(f"Duplicate trajectory identifiers in {path}.")
            seen.update(keys)
            control_hz = int(shard["control_hz"]) if "control_hz" in shard else 30
            if control_hz not in (15, 30):
                raise ValueError("Only 15 Hz and 30 Hz references are compatible.")
            stride = control_hz // 15
            q = shard["joints"][valid, stride - 1 :: stride]
            q = np.pad(q, ((0, 0), (0, max(length - q.shape[1], 0)), (0, 0)), mode="edge")

            def read(name):
                return torch.from_numpy(shard[name][valid]).to(device=device, dtype=torch.float32)

            goal, flat = read("goal"), read("flat")
            initial = robot = None
            if reset_aware:
                robot = torch.cat((read("initial_joint_target"), read("initial_tool_pose")), dim=1)
                initial = flat
                if variant:
                    datum = float(shard["sensor_datum_m"])
                    visible = torch.from_numpy(shard["visibility_before_action"][valid, 0]).to(device)
                    sensed = torch.from_numpy(shard["visible_height_before_action"][valid, 0]).to(device).float()
                    sensed = sensed * 0.02 + datum
                    initial = torch.where(visible, sensed, flat)
            for first in range(0, len(goal), 512):
                batch = slice(first, first + 512)
                features.append(
                    encode_goal(
                        goal[batch],
                        flat[batch],
                        None if initial is None else initial[batch],
                        None if robot is None else robot[batch],
                        two_sided=two_sided,
                    )
                )
            labels.append(q[:, :length])
    x = torch.cat(features)
    y = torch.from_numpy(np.concatenate(labels)).to(device=device, dtype=torch.float32)
    if not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("The partition needs finite, physically qualified data.")
    return x, y


def fit(args):
    if min(args.updates, args.batch, args.rank, args.controls) < 1 or args.learning_rate <= 0:
        raise ValueError("Choose positive controls, rank, updates, batch size, and learning rate.")
    if args.reset_aware and args.two_sided:
        raise ValueError("Use one goal encoding per checkpoint.")
    torch.manual_seed(args.seed)
    bed = hashlib.sha256(args.flat.read_bytes()).hexdigest()
    device = torch.device(args.device)
    seen = set()
    x, y = partition(args.train, bed, seen, device, args.controls, args.reset_aware, args.two_sided)
    vx, vy = partition(args.validation, bed, seen, device, args.controls, args.reset_aware, args.two_sided)
    if args.initialize:
        controller, parent = load(args.initialize, device)
        if (
            parent["bed_sha"],
            parent["controls"],
            parent.get("reset_aware", False),
            parent.get("two_sided", False),
        ) != (
            bed,
            args.controls,
            args.reset_aware,
            args.two_sided,
        ):
            raise ValueError("Use the pretrained model's measured bed, control frame count, and observation format.")
        parameters = parent["parameters"]
        controller.train()
    else:
        flat = y.flatten(1)
        mean = flat.mean(0)
        centered = flat - mean
        if args.rank > min(centered.shape):
            raise ValueError("The trajectory basis rank exceeds the available training data or action dimension.")
        basis = torch.pca_lowrank(centered, q=args.rank, center=False, niter=4)[2]
        scale = (centered @ basis).std(0).clamp_min(0.002).sqrt()
        parameters = dict(
            input_size=x.shape[1],
            basis=basis,
            scale=scale,
            joint_mean=mean,
            feature_mean=x.mean(0),
            feature_scale=x.std(0).clamp_min(0.05),
        )
        controller = TimedJointPolicy(**parameters).to(device)
    lr = torch.tensor(args.learning_rate, device=device)
    optim = torch.optim.AdamW(controller.parameters(), lr=lr, weight_decay=1e-4, capturable=device.type == "cuda")

    def update():
        ids = torch.randint(len(x), (args.batch,), device=device)
        tick = torch.randint(y.shape[1], (args.batch,), device=device)
        pred = controller(x[ids], tick)
        loss = (pred - y[ids, tick]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        return {"mse": loss.detach()}

    action_all = torch.arange(args.controls, device=device)
    update_step = CudaGraphCallable(update, device) if device.type == "cuda" else update
    history = {}
    best = float("inf")
    for index in range(1, args.updates + 1):
        if index in (args.updates // 2, args.updates * 4 // 5):
            lr.mul_(0.35)
        update_step()
        if index % 2000 != 0 and index != args.updates:
            continue
        with torch.no_grad():
            # The same action function is used by evaluation. This vectorized path only measures validation error.
            action = controller(vx[:, None], action_all)
            error = float((action - vy).square().mean().sqrt())
        if not np.isfinite(error):
            raise RuntimeError("Non-finite validation error.")
        history[index] = error
        print(f"{index}: {error:.5f} rad validation RMSE", flush=True)
        if error < best:
            best = error
            torch.save(
                dict(
                    weights=deepcopy(controller.state_dict()),
                    parameters=parameters,
                    controls=args.controls,
                    bed_sha=bed,
                    update=index,
                    validation_rmse_rad=error,
                    reset_aware=args.reset_aware,
                    two_sided=args.two_sided,
                ),
                args.output,
            )
    args.output.with_suffix(".json").write_text(
        json.dumps(dict(train=len(x), validation=len(vx), history=history), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--validation", nargs="+", type=Path, required=True)
    parser.add_argument("--flat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=16000)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--controls", type=int, default=108)
    parser.add_argument("--batch", type=int, default=768)
    parser.add_argument("--initialize", type=Path, help="Initialize from a checkpoint on the same bed and time grid.")
    parser.add_argument("--learning-rate", type=float, default=0.0008)
    parser.add_argument("--reset-aware", action="store_true")
    parser.add_argument("--two-sided", action="store_true", help="Encode the two sides of a composed tray goal.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=87409)
    fit(parser.parse_args())
