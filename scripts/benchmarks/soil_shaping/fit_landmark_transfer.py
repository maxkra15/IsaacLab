# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adapt a pretrained two-pass goal encoder and joint decoder to native MPM demonstration landmarks."""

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
    parser.add_argument("--updates", type=int, default=12000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.updates < 0:
        parser.error("--updates must be nonnegative.")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(619023)
    if device.type == "cpu":
        torch.set_num_threads(4)
    model = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    bed = model["infos"]["flat_state_sha256"]
    if tuple(model["infos"]["actor_hidden_dims"]) != (256, 256, 128):
        raise ValueError("Expected the height-field actor trained with geometric landmarks.")
    keys = ("case_id", "prefix", "labels", "initial_surface", "first_pass_surface", "target")
    per_shard = []
    for path in args.shards:
        with np.load(path) as shard:
            if str(shard["flat_state_sha256"]) != bed:
                raise ValueError(f"Measured reset mismatch in {path}.")
            mask = np.isin(shard["case_id"] // 100000, (0, 1, 4, 5)) & shard["valid"]
            per_shard.append({key: shard[key][mask] for key in keys})
    data = {k: torch.as_tensor(np.concatenate([s[k] for s in per_shard]), device=device) for k in keys}
    ids = data["case_id"]
    if len(ids) != len(ids.unique()):
        raise ValueError("Repeated native demonstration IDs.")
    tr = (ids // 100000 == 0) | (ids // 100000 == 4)
    va = ~tr
    if tr.sum() < 2 or not va.any():
        raise ValueError("At least two training cases and an independent validation set are required.")
    prefix, labels = data["prefix"], data["labels"]
    n, steps, base = prefix.shape
    initial, target = data["initial_surface"].flatten(1), data["target"].flatten(1)
    pixels = target.shape[1]
    saved = model["actor_state_dict"]
    w = [saved[f"mlp.{i}.weight"].to(device) for i in (0, 2, 4, 6)]
    b = [saved[f"mlp.{i}.bias"].to(device) for i in (0, 2, 4, 6)]
    torch.testing.assert_close(w[0][:, base : base + pixels], 2.5 * w[0][:, -pixels:], atol=2e-4, rtol=2e-5)
    if w[0][:248, :base].count_nonzero():
        raise ValueError("The first 248 features must encode only the requested surface.")
    for layer in w[1:3]:
        if layer[:-7, -7:].count_nonzero() or layer[-7:, :-7].count_nonzero():
            raise ValueError("The joint feedback channels must be reserved.")
    # Each path landmark is a native physical joint reference reconstructed before acting.
    # A constant reference pose cancels under the train-set normalization.
    q = prefix[:, :, :7] / 0.08 + prefix[:, :, 14:21] + labels
    landmarks = q[:, [37, 61, 88, 103, 119, 139, 172, 191]].flatten(1)
    landmarks = (landmarks - landmarks[tr].mean(0)) / landmarks[tr].std(0).clamp_min(0.05)
    surface_obs = torch.cat((initial / 0.05, (target - initial) / 0.02), 1)

    def obs_at(ci, t):
        return torch.cat((prefix[ci, t], surface_obs[ci]), 1)

    with torch.no_grad():
        # Original matrix multiplication and phase feature preserve the starting controller.
        first = torch.cat(
            [
                F.linear(
                    torch.cat((prefix[i : i + 4], surface_obs[i : i + 4, None].expand(-1, steps, -1)), -1), w[0], b[0]
                )
                for i in range(0, n, 4)
            ]
        )
        goal_pre = first[:, 0, :248].clone()
        phase = F.elu(first[:, :, 248:249]).clone()
        skip = F.elu(first[:, :, -7:])
        for weight, bias in zip(w[1:3], b[1:3], strict=True):
            skip = F.elu(F.linear(skip, weight[-7:, -7:], bias[-7:]))
        feedback = F.linear(skip, w[-1][:7, -7:], b[-1][:7])
        del first
        center = target[tr].mean(0)
        _, _, basis = torch.linalg.svd(target[tr] - center, full_matrices=False)
        basis = basis[:48]
        coord = (target - center) @ basis.T
        scale = coord[tr].std(0).clamp_min(0.0003)
        coord = coord / scale
        latent = F.elu(goal_pre[tr]).double()
        lm = landmarks[tr].double()
        base_latent = latent.mean(0)
        xc = latent - base_latent
        readout = torch.linalg.solve(xc.T @ xc + 0.05 * torch.eye(248, device=device, dtype=torch.double), xc.T @ lm).T
        offset = (lm.mean(0) - readout @ base_latent).float()
    adapter = torch.nn.Parameter(torch.zeros(248, len(basis), device=device))
    hidden = [torch.nn.Parameter(weight[:-7, :-7].clone()) for weight in w[1:3]]
    bias = [torch.nn.Parameter(value[:-7].clone()) for value in b[1:3]]
    head = torch.nn.Parameter(w[-1][:7, :-7].clone())
    head_delta = torch.nn.Parameter(torch.zeros(7, device=device))
    aux = torch.nn.Parameter(readout.float())
    aux_bias = torch.nn.Parameter(offset)
    params = [adapter, *hidden, *bias, head, head_delta, aux, aux_bias]
    lr = torch.tensor(0.00018, device=device)
    optimizer = torch.optim.Adam(params, lr=lr, capturable=device.type == "cuda")

    def predict(case, frame):
        z = F.elu(goal_pre[case] + F.linear(coord[case], adapter))
        h = torch.cat((z, phase[case, frame]), 1)
        for weight, value in zip(hidden, bias, strict=True):
            h = F.elu(F.linear(h, weight, value))
        return F.linear(h, head, head_delta) + feedback[case, frame], F.linear(z, aux, aux_bias)

    with torch.no_grad():
        idx = torch.arange(min(n, 24), device=device)
        ts = (idx * 17) % steps
        x = obs_at(idx, ts)
        for weight, value in zip(w[:-1], b[:-1], strict=True):
            x = F.elu(F.linear(x, weight, value))
        expected = F.linear(x, w[-1], b[-1])[:, :7].tanh()
        echo = float((predict(idx, ts)[0].tanh() - expected).abs().max())
        if echo > 0.001:
            raise RuntimeError(f"Starting deterministic action changed by {echo}.")
    tr_idx = torch.where(tr)[0]
    vc, vt = torch.where(va[:, None].expand(n, steps))

    @torch.no_grad()
    def validation():
        return float((predict(vc, vt)[0] - labels[vc, vt]).square().mean())

    def update():
        c = tr_idx[torch.randint(len(tr_idx), (512,), device=device)]
        t = torch.randint(steps, (512,), device=device)
        pred, lm = predict(c, t)
        loss = (pred - labels[c, t]).square().mean() + 0.015 * (lm - landmarks[c]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"loss": loss.detach()}

    update_step = CudaGraphCallable(update, device) if device.type == "cuda" else update
    history = {0: validation()}
    best = history[0]
    best_at = 0
    keep = [p.detach().clone() for p in params]
    for step in range(1, args.updates + 1):
        if step == int(0.65 * args.updates):
            lr.fill_(0.00006)
        if step == int(0.9 * args.updates):
            lr.fill_(0.00002)
        update_step()
        if step % 500 == 0 or step == args.updates:
            history[step] = validation()
            if history[step] < best:
                best = history[step]
                best_at = step
                keep = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, y in zip(params, keep, strict=True):
            p.copy_(y)
        folded = {k: v.clone() for k, v in saved.items()}
        delta = adapter @ (basis / scale[:, None])
        folded["mlp.0.weight"][:248, base : base + pixels] += (0.05 * delta).cpu()
        folded["mlp.0.weight"][:248, -pixels:] += (0.02 * delta).cpu()
        folded["mlp.0.bias"][:248] -= (delta @ center).cpu()
        for i, weight, value in zip((2, 4), hidden, bias, strict=True):
            folded[f"mlp.{i}.weight"][:-7, :-7] = weight.cpu()
            folded[f"mlp.{i}.bias"][:-7] = value.cpu()
        folded["mlp.6.weight"][:7, :-7] = head.cpu()
        folded["mlp.6.bias"][:7] += head_delta.cpu()
        deployed = obs_at(idx, ts)
        for i in (0, 2, 4):
            deployed = F.elu(
                F.linear(deployed, folded[f"mlp.{i}.weight"].to(device), folded[f"mlp.{i}.bias"].to(device))
            )
        deployed = F.linear(deployed, folded["mlp.6.weight"].to(device), folded["mlp.6.bias"].to(device))[:, :7]
        ferr = float((deployed.tanh() - predict(idx, ts)[0].tanh()).abs().max())
        if ferr > 0.001:
            raise RuntimeError(f"Adapted deterministic action changed by {ferr} on export.")
    info = dict(
        initialization_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        flat_state_sha256=bed,
        actor_hidden_dims=[256, 256, 128],
        training_ids=ids[tr].tolist(),
        validation_ids=ids[va].tolist(),
        validation_mse=history,
        selected_update=best_at,
        exact_initial_max_action_error=echo,
        final_fold_max_action_error=ferr,
    )
    model["actor_state_dict"] = folded
    model["infos"] = info
    torch.save(model, args.output / "native.pt")
    np.savez_compressed(
        args.output / "training_goals.npz",
        case_id=ids[tr].cpu().numpy(),
        displacements_m=(data["target"][tr] - data["initial_surface"][tr]).cpu().numpy(),
        first_pass_displacements_m=(data["first_pass_surface"][tr] - data["initial_surface"][tr]).cpu().numpy(),
        flat_state_sha256=bed,
    )
    info["sha256"] = hashlib.sha256((args.output / "native.pt").read_bytes()).hexdigest()
    (args.output / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        "LANDMARK TRANSFER",
        int(tr.sum()),
        int(va.sum()),
        history[0],
        best,
        best_at,
        echo,
        ferr,
        info["sha256"],
        flush=True,
    )


if __name__ == "__main__":
    main()
