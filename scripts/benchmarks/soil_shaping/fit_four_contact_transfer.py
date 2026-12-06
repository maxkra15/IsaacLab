# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adapt a four-contact height-field policy using paired MPM demonstrations and a disjoint calibration partition."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from four_contact import digest, make_network
from rsl_rl.utils.utils import CudaGraphCallable


def read_partition(paths, bed, device):
    records = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if str(data["flat_state_sha256"]) != bed:
                raise ValueError(f"Different measured bed in {path}.")
            records.append(tuple(data[key] for key in ("case_id", "delta", "joints")))
    if not records:
        raise ValueError("Expected native demonstration shards.")
    ids, goals, joints = (np.concatenate(col) for col in zip(*records, strict=True))
    if len(np.unique(ids, axis=0)) != len(ids):
        raise ValueError("Duplicate trajectories within partition.")
    return ids, torch.tensor(goals, device=device).flatten(1), torch.tensor(joints, device=device).flatten(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height-checkpoint", type=Path, required=True)
    parser.add_argument("--height-trajectories", type=Path, required=True)
    parser.add_argument("--native-shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=24000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.updates < 0:
        parser.error("The optimizer update count must be nonnegative.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(81207)
    torch.set_float32_matmul_precision("highest")
    dev = torch.device(args.device)
    if dev.type == "cpu":
        torch.set_num_threads(4)
    model = torch.load(args.height_checkpoint, map_location=dev, weights_only=True)
    bed = model["flat_state_sha256"]
    if digest(args.height_trajectories) != model["dataset_sha256"]:
        raise ValueError("The selected actor and paired height-field trajectories differ.")
    train, goal, joints = read_partition(sorted(args.native_shards.glob("shard-*/four-contact-train.npz")), bed, dev)
    valid, vg, vq = read_partition(sorted(args.native_shards.glob("shard-*/four-contact-validation.npz")), bed, dev)
    if (
        not ((train[:, 0] >= 5000) & (train[:, 0] < 35000)).all()
        or not ((valid[:, 0] >= 145000) & (valid[:, 0] < 155000)).all()
    ):
        raise ValueError("Unexpected train or validation design IDs.")
    hid, source_goal, source_q = read_partition([args.height_trajectories], bed, dev)
    lookup = {tuple(case): i for i, case in enumerate(hid.tolist())}
    paired = torch.as_tensor([lookup[tuple(case)] for case in train.tolist()], device=dev)
    xm, xb, xs = (model["input_" + k] for k in ("mean", "basis", "scale"))
    ym, yb, ys = (model["output_" + k] for k in ("mean", "basis", "scale"))

    def encode(x):
        return ((x - xm) @ xb) / xs

    z, zv, zs = (encode(x) for x in (goal, vg, source_goal))
    y, ysrc = (((q - ym) @ yb) / ys for q in (joints, source_q))
    net = make_network(len(xs), len(ys)).to(dev)
    net.load_state_dict(model["network"])

    @torch.no_grad()
    def mse():
        return float(((net(zv) * ys) @ yb.T + ym - vq).square().mean())

    base = {k: v.detach().clone() for k, v in net.state_dict().items()}
    best, selected_strength = mse(), None
    history = {"source": best}
    keep = base
    # Native and height-field demonstrations with identical commands give paired input features.
    # Fit the change in feature coordinates, then fold the affine map into the first layer.
    with torch.no_grad():
        difference = zs[paired] - z
        center, dc = z.mean(0), difference.mean(0)
        centered = (z - center).double()
        gram, rhs = centered.T @ centered, centered.T @ (difference - dc).double()
        ident = torch.eye(len(xs), device=dev, dtype=torch.float64)
        for strength in (1.0, 16.0, 64.0, 256.0):
            delta = torch.linalg.solve(gram + strength * ident, rhs).float()
            net.load_state_dict(base)
            net[0].weight.copy_(base["0.weight"] + base["0.weight"] @ delta.T)
            net[0].bias.copy_(base["0.bias"] + base["0.weight"] @ (dc - center @ delta))
            error = mse()
            history[f"ridge-{strength:g}"] = error
            if error < best:
                best, selected_strength = error, strength
                keep = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(keep)
    rate = torch.tensor(0.00013, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=rate, capturable=dev.type == "cuda", weight_decay=0.0001)

    def update():
        idx = torch.randint(len(z), (192,), device=dev)
        shared = torch.randint(len(zs), (64,), device=dev)
        loss = (net(z[idx]) - y[idx]).square().mean() + 0.06 * (net(zs[shared]) - ysrc[shared]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return {"loss": loss.detach()}

    update_step = CudaGraphCallable(update, dev) if dev.type == "cuda" else update
    selected_update = 0
    for i in range(1, args.updates + 1):
        if i in (args.updates // 2, 4 * args.updates // 5):
            rate.mul_(0.25)
        update_step()
        if i % 500 == 0 or i == args.updates:
            error = mse()
            history[str(i)] = error
            if error < best:
                best, selected_update = error, i
                keep = {k: v.detach().clone() for k, v in net.state_dict().items()}
    model["network"] = keep
    meta = dict(
        height_checkpoint_sha256=digest(args.height_checkpoint),
        training_ids=train.tolist(),
        calibration_ids=valid.tolist(),
        selected_ridge=selected_strength,
        selected_update=selected_update,
        updates=args.updates,
        validation_joint_mse_rad2=history,
        input_hashes={
            str(p.relative_to(args.native_shards)): digest(p) for p in sorted(args.native_shards.glob("shard-*/*.npz"))
        },
    )
    model["native_adaptation"] = meta
    checkpoint = args.output / "native-four.pt"
    torch.save(model, checkpoint)
    meta["checkpoint_sha256"] = digest(checkpoint)
    (args.output / "fit.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Native four-contact training", len(train), len(valid), selected_update, history["source"], best, flush=True)


if __name__ == "__main__":
    main()
