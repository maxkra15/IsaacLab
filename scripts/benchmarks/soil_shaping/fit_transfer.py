# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fine-tune a height-field joint policy on physically achieved native MPM demonstrations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from rsl_rl.utils.utils import CudaGraphCallable
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(601902)
    # Large cancelling joint-reference biases require IEEE float32 matrix multiplication.
    torch.set_float32_matmul_precision("highest")
    keys = ("case_id", "prefix", "labels", "initial_surface", "target", "first_pass_surface")
    old = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    bed_hash = old["infos"]["flat_state_sha256"]
    if not isinstance(bed_hash, str) or len(bed_hash) != 64:
        raise ValueError("The height-field initialization must identify its measured reset.")
    subsets = {k: [] for k in keys}
    for path in args.shards:
        with np.load(path) as shard:
            if str(shard["flat_state_sha256"]) != bed_hash:
                raise ValueError(f"Native training shard {path} used a different measured reset.")
            ids = shard["case_id"]
            # Only training and validation trajectories enter model selection.
            partition = ids // 100_000
            mask = np.isin(partition, (0, 1, 4, 5)) & shard["valid"]
            for key in keys:
                subsets[key].append(shard[key][mask])
    d = {key: torch.as_tensor(np.concatenate(parts), device=device) for key, parts in subsets.items()}
    ids = d["case_id"]
    assert len(ids.unique()) == len(ids)
    partition = ids // 100_000
    train = (partition == 0) | (partition == 4)
    valid = (partition == 1) | (partition == 5)
    if not train.any() or not valid.any():
        raise ValueError("Both disjoint training and validation data are required.")
    weights = old["actor_state_dict"]
    first, second, head = [weights[f"mlp.{i}.weight"].to(device) for i in (0, 2, 4)]
    bias1, bias2, bias3 = [weights[f"mlp.{i}.bias"].to(device) for i in (0, 2, 4)]
    a, b = first.shape[0] - 7, second.shape[0] - 7
    # The two reserved identity blocks close the seven joint position loops.
    assert not second[:b, a:].count_nonzero() and not second[b:, :a].count_nonzero()
    prefix, labels = d["prefix"], d["labels"]
    targets, initial = d["target"].flatten(1), d["initial_surface"].flatten(1)
    n, steps, base = prefix.shape
    pixels = targets.shape[-1]
    assert first.shape[1] == base + 2 * pixels
    torch.testing.assert_close(first[:, base : base + pixels], 2.5 * first[:, -pixels:], atol=2e-4, rtol=2e-5)
    # Every demonstration uses a fixed goal. The actor reconstructs the same requested absolute
    # height from surface/0.05 and (target-surface)/0.02 for each physical control step.
    with torch.no_grad():
        map_input = torch.cat((initial / 0.05, (targets - initial) / 0.02), 1)
        pre = torch.cat(
            [
                F.linear(
                    torch.cat(
                        (prefix[start : start + 4], map_input[start : start + 4, None].expand(-1, steps, -1)), -1
                    ),
                    first,
                    bias1,
                )
                for start in range(0, n, 4)
            ]
        )
        skip = F.elu(F.linear(F.elu(pre[:, :, a:]), second[b:, a:], bias2[b:]))
        feedback = F.linear(skip, head[:7, b:], bias3[:7])
        goal_center = targets[train].mean(0)
        _, _, right = torch.linalg.svd(targets[train] - goal_center, full_matrices=False)
        basis = right[:32]
        features = (targets - goal_center) @ basis.T
        scale = features[train].std(0).clamp_min(0.0003)
        features = features / scale
    # Learn a linear correction in native surface coordinates and adapt the two pretrained
    # nonlinear layers. All three corrections start at zero, preserving the exact initial policy.
    adapter = torch.nn.Parameter(torch.zeros(a, len(basis), device=device))
    mid = torch.nn.Parameter(second[:b, :a].clone())
    mid_bias = torch.nn.Parameter(bias2[:b].clone())
    out = torch.nn.Parameter(head[:7, :b].clone())
    out_bias = torch.nn.Parameter(torch.zeros(7, device=device))
    params = (adapter, mid, mid_bias, out, out_bias)
    optimizer = torch.optim.Adam(params, lr=0.00012, capturable=device.type == "cuda")
    pre = pre[:, :, :a]
    train_ids = torch.nonzero(train).flatten()

    def predict(case, frame):
        x = F.elu(pre[case, frame] + F.linear(features[case], adapter))
        h = F.elu(F.linear(x, mid, mid_bias))
        return F.linear(h, out, out_bias) + feedback[case, frame]

    def validate():
        with torch.no_grad():
            case, frame = torch.where(valid[:, None].expand(n, steps))
            return float((predict(case, frame) - labels[case, frame]).square().mean())

    with torch.no_grad():
        probe = torch.arange(min(8, n), device=device)
        frames = torch.arange(len(probe), device=device) * 13
        obs = torch.cat((prefix[probe, frames], map_input[probe]), 1)
        reference = F.linear(F.elu(F.linear(F.elu(F.linear(obs, first, bias1)), second, bias2)), head, bias3)
        initial_error = float((predict(probe, frames).tanh() - reference[:, :7].tanh()).abs().max())
        if initial_error > 0.001:
            raise RuntimeError(f"Checkpoint initialization changed by {initial_error}.")
    history = {0: validate()}
    best_loss, best_step = history[0], 0
    best = [p.detach().clone() for p in params]

    def update():
        case = train_ids[torch.randint(len(train_ids), (512,), device=device)]
        frame = torch.randint(steps, (512,), device=device)
        loss = (predict(case, frame) - labels[case, frame]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"loss": loss.detach()}

    step_fn = CudaGraphCallable(update, device) if device.type == "cuda" else update
    for step in range(1, args.updates + 1):
        step_fn()
        if step % 250 == 0 or step == args.updates:
            history[step] = validate()
            if history[step] < best_loss:
                best_loss, best_step = history[step], step
                best = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, value in zip(params, best, strict=True):
            p.copy_(value)
        correction = adapter @ (basis / scale[:, None])
        updated_first, updated_bias1 = first.clone(), bias1.clone()
        updated_first[:a, base : base + pixels] += 0.05 * correction
        updated_first[:a, -pixels:] += 0.02 * correction
        updated_bias1[:a] -= correction @ goal_center
        fitted = {name: weights[name].clone() for name in weights}
        fitted["mlp.0.weight"], fitted["mlp.0.bias"] = updated_first.cpu(), updated_bias1.cpu()
        fitted["mlp.2.weight"][:b, :a], fitted["mlp.2.bias"][:b] = mid.cpu(), mid_bias.cpu()
        fitted["mlp.4.weight"][:7, :b] = out.cpu()
        fitted["mlp.4.bias"][:7] += out_bias.cpu()
        w1, w2, w3 = [fitted[f"mlp.{i}.weight"].to(device) for i in (0, 2, 4)]
        b1, b2, b3 = [fitted[f"mlp.{i}.bias"].to(device) for i in (0, 2, 4)]
        deployed = F.linear(F.elu(F.linear(F.elu(F.linear(obs, w1, b1)), w2, b2)), w3, b3)
        fold_error = float((deployed[:, :7].tanh() - predict(probe, frames).tanh()).abs().max())
        if fold_error > 0.001:
            raise RuntimeError(f"Folding the adapted native policy changed action by {fold_error}.")
    summary = dict(
        initialization_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        flat_state_sha256=bed_hash,
        training_ids=ids[train].tolist(),
        validation_ids=ids[valid].tolist(),
        validation_mse=history,
        selected_update=best_step,
        exact_initial_max_action_error=initial_error,
        final_fold_max_action_error=fold_error,
    )
    old["actor_state_dict"] = fitted
    old["infos"] = summary
    torch.save(old, args.output / "native.pt")

    # Bank rows are restricted to physical training trajectories.
    def to_array(tensor):
        return tensor[train].cpu().numpy()

    np.savez_compressed(
        args.output / "training_goals.npz",
        case_id=to_array(ids),
        displacements_m=to_array(d["target"] - d["initial_surface"]),
        first_pass_displacements_m=to_array(d["first_pass_surface"] - d["initial_surface"]),
        flat_state_sha256=bed_hash,
    )
    summary["sha256"] = hashlib.sha256((args.output / "native.pt").read_bytes()).hexdigest()
    (args.output / "fit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("TRANSFER", len(ids[train]), len(ids[valid]), history[0], best_loss, best_step, flush=True)


if __name__ == "__main__":
    main()
