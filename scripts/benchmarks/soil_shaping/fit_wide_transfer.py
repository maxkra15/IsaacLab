# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Calibrate a learned soil actor's seven joint means on native MPM without changing its tracking feedback."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    # Accepted by the common worker launcher. This finetune uses a direct regularized least-squares solve.
    parser.add_argument("--updates", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    old = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    info = old.get("infos") or {}
    dims = info["actor_hidden_dims"]
    bed = info["flat_state_sha256"]
    keys = ("case_id", "prefix", "labels", "initial_surface", "target", "first_pass_surface")
    collected = {k: [] for k in keys}
    for path in args.shards:
        with np.load(path) as shard:
            if "flat_state_sha256" not in shard or str(shard["flat_state_sha256"]) != bed:
                raise ValueError("Source policy and native measurements use different reset beds.")
            # Test trajectories never enter feature normalization, fitting or model selection.
            mask = np.isin(shard["case_id"] // 100_000, (0, 1, 4, 5)) & shard["valid"]
            if mask.any():
                for k in keys:
                    collected[k].append(shard[k][mask])
    d = {k: torch.as_tensor(np.concatenate(v), device=args.device) for k, v in collected.items()}
    ids = d["case_id"]
    partition = ids // 100_000
    tr, va = (partition == 0) | (partition == 4), (partition == 1) | (partition == 5)
    if not tr.any() or not va.any() or len(ids.unique()) != len(ids):
        raise ValueError("Expected unique cases from independent physical training and validation partitions.")
    trained = old["actor_state_dict"]
    layers = range(0, 2 * (len(dims) + 1), 2)
    w = [trained[f"mlp.{i}.weight"].to(args.device) for i in layers]
    b = [trained[f"mlp.{i}.bias"].to(args.device) for i in layers]
    prefix, labels = d["prefix"], d["labels"]
    init, goal = d["initial_surface"].flatten(1), d["target"].flatten(1)
    base, pixels = prefix.shape[-1], goal.shape[-1]
    torch.testing.assert_close(w[0][:, base : base + pixels], 2.5 * w[0][:, -pixels:], atol=2e-4, rtol=2e-5)
    obs_map = torch.cat((init / 0.05, (goal - init) / 0.02), 1)
    h = F.elu(F.linear(prefix, w[0][:, :base], b[0]) + F.linear(obs_map, w[0][:, base:])[:, None])
    for layer, bias in zip(w[1:-1], b[1:-1], strict=True):
        h = F.elu(F.linear(h, layer, bias))
    head, bias = w[-1][:7], b[-1][:7]
    torch.testing.assert_close(head[:, -7:], -torch.eye(7, device=h.device))
    mean = F.linear(h, head, bias)
    # Keep all seven identity feedback channels and all action-variance parameters fixed.
    features = h[:, :, :-7].double()
    train = features[tr].flatten(0, 1)
    center, scale = train.mean(0), train.std(0).clamp_min(1e-5)
    x = F.pad((features - center) / scale, (0, 1), value=1.0)
    xt = x[tr].flatten(0, 1)
    # Regress the action residual around the pretrained outputs. Clipping protects saturated teacher labels.
    y = labels.clamp(-0.95, 0.95).atanh().double() - mean.double()
    count = len(xt)
    cov = xt.T @ xt / count
    cov_rhs = xt.T @ y[tr].flatten(0, 1) / count
    eye = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)

    def error(delta):
        action = (mean[va].double() + x[va] @ delta).tanh()
        return float((action - labels[va]).square().mean())

    best = torch.zeros_like(cov_rhs)
    best_loss = error(best)
    selected = "unchanged"
    losses = {selected: best_loss}
    for strength in (10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003):
        correction = torch.linalg.solve(cov + strength * eye, cov_rhs)
        loss = error(correction)
        losses[str(strength)] = loss
        if loss < best_loss:
            best_loss, selected, best = loss, strength, correction
    weight_delta = best[:-1].T / scale
    bias_delta = best[-1] - weight_delta @ center
    head_key = f"mlp.{layers[-1]}"
    new_head = trained[f"{head_key}.weight"].clone()
    new_bias = trained[f"{head_key}.bias"].clone()
    new_head[:7, :-7] += weight_delta.to(new_head)
    new_bias[:7] += bias_delta.to(new_bias)
    probe = h[va][:, ::12]
    deployed = F.linear(probe, new_head[:7].to(probe), new_bias[:7].to(probe)).tanh()
    expected = (mean[va][:, ::12].double() + x[va][:, ::12] @ best).tanh()
    fold = float((deployed - expected).abs().max())
    if fold > 0.001:
        raise RuntimeError(f"Mean-head folding changed the normalized action by {fold}.")
    trained[f"{head_key}.weight"], trained[f"{head_key}.bias"] = new_head, new_bias
    summary = dict(
        initialization_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        training_ids=ids[tr].tolist(),
        validation_ids=ids[va].tolist(),
        validation_action_mse=losses,
        selected_ridge=selected,
        final_fold_max_action_error=fold,
        actor_hidden_dims=dims,
        flat_state_sha256=bed,
    )
    old["infos"] = summary.copy()
    target = args.output / "native.pt"
    torch.save(old, target)
    np.savez_compressed(
        args.output / "training_goals.npz",
        case_id=ids[tr].cpu().numpy(),
        displacements_m=(d["target"] - d["initial_surface"])[tr].cpu().numpy(),
        first_pass_displacements_m=(d["first_pass_surface"] - d["initial_surface"])[tr].cpu().numpy(),
        flat_state_sha256=bed,
    )
    summary["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    (args.output / "fit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Wide native adaptation", len(ids[tr]), len(ids[va]), losses["unchanged"], best_loss, selected, flush=True)


if __name__ == "__main__":
    main()
