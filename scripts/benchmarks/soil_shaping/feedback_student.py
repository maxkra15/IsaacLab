# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a one-step joint-position policy from causal, masked depth and measured demonstration actions."""

import argparse
import json
from pathlib import Path

import torch
from rsl_rl.utils.utils import CudaGraphCallable
from torch import nn
from torch.nn import functional as F

from isaaclab_tasks.contrib.franka_sand_shaping.overhead_observation import pack_surface_observation
from isaaclab_tasks.contrib.franka_sand_shaping.sand_shaping_env_cfg import SAND_TOP_Z


def observation(robot, height, valid, target):
    """Encode measured q, scaled dq, held q, tool pose and registered tray rasters in SI units."""
    q, scaled_dq, held, tool_pose = robot.split(7, dim=-1)
    measured = pack_surface_observation(q, 10 * scaled_dq, held, tool_pose, height, target, valid, datum=SAND_TOP_Z)
    maps = measured[:, 28:].reshape(len(robot), 3, *height.shape[1:])
    return torch.cat((robot, F.avg_pool2d(maps, 2).flatten(1)), dim=1)


def observe_env(env, target):
    """Read the current joints, held reference, tool pose and visible soil for one control tick."""
    tip = env.tool_pose_e
    height, valid = env.observe_surface(tip)
    q = env.robot.data.joint_pos.torch[:, env._joint_ids]
    dq = env.robot.data.joint_vel.torch[:, env._joint_ids]
    return observation(torch.cat((q, 0.1 * dq, env._joint_target, tip), dim=1), height, valid, target)


class FeedbackStudent(nn.Module):
    """Compute one absolute seven-joint setpoint per observation, optionally maintaining recurrent state."""

    def __init__(self, inputs, hidden, recurrent):
        super().__init__()
        self.register_buffer("center", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.encoder = nn.Sequential(nn.Linear(inputs, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True) if recurrent else None
        self.readout = nn.Linear(hidden + 7, 7)
        # Start at the held position. The full readout, including these seven columns, is trainable.
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.weight[:, -7:].copy_(torch.eye(7))
            self.readout.bias.zero_()

    def forward(self, observations, state=None):
        """Accept (batch, time, inputs) and return (batch, time, 7) setpoints and the next state."""
        hidden = self.encoder((observations - self.center) / self.scale)
        if self.gru is not None:
            hidden, state = self.gru(hidden, state)
        references = self.readout(torch.cat((hidden, observations[..., 14:21]), dim=-1))
        return references, state


def load_student(path, device):
    """Restore a fitted one-step policy and its recorded training and sensor metadata."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    student = FeedbackStudent(checkpoint["inputs"], checkpoint["hidden"], checkpoint["recurrent"]).to(device)
    student.load_state_dict(checkpoint["weights"])
    return student.eval(), checkpoint


def _partition(paths, seen, device):
    examples, joints = [], []
    metadata = None
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        keys = {(int(data["seed"]), int(i)) for i in data["ids"]}
        if len(keys) != len(data["ids"]) or not seen.isdisjoint(keys):
            raise ValueError(f"Duplicate demonstration across train/validation at {path}.")
        seen.update(keys)
        spec = {key: data[key] for key in ("bed_sha", "control_hz", "camera_position") if key in data}
        if metadata is not None and metadata != spec:
            raise ValueError(f"Mismatched bed, control rate or camera calibration in {path}.")
        metadata = spec
        examples.append(data["observations"])
        joints.append(data["joints"])
    x = torch.cat(examples).to(device)
    q = torch.cat(joints).to(device)
    if x.shape[:2] != q.shape[:2] or q.shape[-1] != 7 or not torch.isfinite(x).all() or not torch.isfinite(q).all():
        raise ValueError("Expected finite, per-step observations and seven joint commands.")
    return x, q, metadata


def fit(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    seen = set()
    x, q, metadata = _partition(args.train, seen, device)
    check_x, check_q, validation_metadata = _partition(args.validation, seen, device)
    if metadata != validation_metadata or check_x.shape[1:] != x.shape[1:]:
        raise ValueError("Training and validation must share an observation format and starting bed.")
    student = FeedbackStudent(x.shape[-1], args.hidden, args.recurrent).to(device)
    std, mean = torch.std_mean(x.float(), dim=(0, 1))
    student.center.copy_(mean)
    student.scale.copy_(std.clamp_min(0.05))
    lr = torch.tensor(0.00035, device=device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0001, capturable=device.type == "cuda")

    def update():
        ids = torch.randint(len(x), (args.batch_size,), device=device)
        pred, _ = student(x[ids].float())
        loss = ((pred - q[ids]) / 0.08).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"loss": loss.detach()}

    update_fn = CudaGraphCallable(update, device) if device.type == "cuda" else update
    history = {}
    best = float("inf")
    selected = 0
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(1, args.updates + 1):
        if i in (args.updates // 2, args.updates * 4 // 5):
            lr.mul_(0.35)
        update_fn()
        if i % 500 == 0 or i == args.updates:
            with torch.no_grad():
                pred, _ = student(check_x.float())
                error = float((pred - check_q).square().mean())
            if not torch.isfinite(torch.tensor(error)):
                raise ValueError(f"Nonfinite validation error at update {i}.")
            history[i] = error
            if error < best:
                best, selected = error, i
                torch.save(
                    dict(
                        weights=student.state_dict(),
                        inputs=x.shape[-1],
                        hidden=args.hidden,
                        recurrent=args.recurrent,
                        flat_sha256=metadata["bed_sha"],
                        **{k: v for k, v in metadata.items() if k != "bed_sha"},
                        update=i,
                    ),
                    args.output / "feedback.pt",
                )
            print(f"Update {i}, validation joint MSE {error:.8f}", flush=True)
    receipt = dict(
        train_cases=len(x),
        validation_cases=len(check_x),
        updates=args.updates,
        selected=selected,
        validation_joint_mse=history,
        input_size=x.shape[-1],
        recurrent=args.recurrent,
        seed=args.seed,
    )
    (args.output / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=61819)
    parser.add_argument("--recurrent", action="store_true")
    args = parser.parse_args()
    if min(args.hidden, args.updates, args.batch_size) < 1:
        parser.error("Hidden size, updates and batch size must be positive.")
    fit(args)


if __name__ == "__main__":
    main()
