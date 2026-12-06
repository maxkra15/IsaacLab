# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pretrain a native SAC actor with an auxiliary prediction of joint references at both soil passes."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.utils.utils import CudaGraphCallable
from warm_start import act, height_basis

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-state", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=140_000)
    args = parser.parse_args()
    if args.updates < 4:
        parser.error("At least four optimizer updates are required.")
    args.output.mkdir(parents=True, exist_ok=True)
    bed_hash = hashlib.sha256(args.flat_state.read_bytes()).hexdigest()
    with np.load(args.dataset) as d:
        if str(d["flat_state_sha256"]) != bed_hash or not np.isin(d["case_id"] // 100000, [0, 4]).all():
            raise ValueError("Expected training trajectories and the measured bed that generated them.")
        keep = d["valid"]
        prefix, action, goal, init = (
            torch.as_tensor(d[k][keep], device="cuda:0") for k in ("prefix", "labels", "target", "initial_surface")
        )
    task = "IsaacContrib-Franka-SandShape-HeightField"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=2)
    cfg.seed, cfg.flat_state_file = 42, str(args.flat_state.resolve())
    acfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    acfg.actor.hidden_dims = [256, 256, 128]
    acfg.device = cfg.sim.device
    torch.manual_seed(42)
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        env = game.unwrapped
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(game, acfg), acfg, inference=True)
        actor = runner.get_inference_policy(device=env.device)
        spatial = height_basis(env, wide=True)[1:]
        pixels = goal[0].numel()
        g = goal.flatten(1) @ spatial[:, -pixels:].T / 0.02
        gmean, gstd = g.mean(0), g.std(0).clamp_min(0.01)
        g = (g - gmean) / gstd
        phase = prefix[:, :, -1:]
        tmean, tstd = phase.mean(), phase.std()
        phase = (phase - tmean) / tstd
        home = env._initial_arm["joint_position"].flatten()
        step = env.cfg.joint_position_step
        q = (prefix[:, :, :7] - home) / step + prefix[:, :, 14:21] + action
        qm, qs = q.mean((0, 1)), q.reshape(-1, 7).std(0).clamp_min(0.01)
        q = (q - qm) / qs
        # Before contact, at maximum path curvature, at each release and on the return approach.
        landmarks = q[:, [37, 61, 88, 103, 119, 139, 172, 191]].flatten(1)
        lm, ls = landmarks.mean(0), landmarks.std(0).clamp_min(0.02)
        landmarks = (landmarks - lm) / ls
        enc = torch.nn.Sequential(torch.nn.Linear(g.shape[1], 248), torch.nn.ELU()).cuda()
        dec = torch.nn.Sequential(
            torch.nn.Linear(249, 249),
            torch.nn.ELU(),
            torch.nn.Linear(249, 121),
            torch.nn.ELU(),
            torch.nn.Linear(121, 7),
        ).cuda()
        aux = torch.nn.Linear(248, landmarks.shape[1]).cuda()
        lr = torch.tensor(0.0005, device="cuda:0")
        opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), *aux.parameters()], lr=lr, capturable=True)

        def update():
            rows = torch.randint(len(g), (512,), device=g.device)
            ts = torch.randint(q.shape[1], (512,), device=g.device)
            hidden = enc(g[rows])
            qhat = dec(torch.cat((hidden, phase[rows, ts]), dim=1))
            qerr = (qhat - q[rows, ts]).square().mean()
            auxerr = (aux(hidden) - landmarks[rows]).square().mean()
            loss = qerr + 0.12 * auxerr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            return {"joint_loss": qerr.detach(), "waypoint_loss": auxerr.detach()}

        capture = CudaGraphCallable(update, env.device)
        for i in range(args.updates):
            if i in (args.updates // 2, 3 * args.updates // 4):
                lr.mul_(0.25)
            losses = capture()
        with torch.no_grad():
            first, second, third, out = actor.mlp[0], actor.mlp[2], actor.mlp[4], actor.mlp[6]
            for layer in (first, second, third):
                layer.weight.zero_()
                layer.bias.zero_()
            eye = torch.eye(7, device=g.device)
            first.weight[:248] = enc[0].weight @ (spatial / gstd[:, None])
            first.bias[:248] = enc[0].bias - enc[0].weight @ (gmean / gstd)
            first.weight[248, prefix.shape[-1] - 1] = 1.0
            first.weight[-7:, :7] = eye / step
            first.weight[-7:, 14:21] = eye
            first.bias[-7:] = 100.0 - home / step
            second.weight[:249, :248] = dec[0].weight[:, :248]
            second.weight[:249, 248] = dec[0].weight[:, 248] / tstd
            second.bias[:249] = dec[0].bias - dec[0].weight[:, 248] * (tmean / tstd)
            second.weight[-7:, -7:] = eye
            third.weight[:121, :249] = dec[2].weight
            third.bias[:121] = dec[2].bias
            third.weight[-7:, -7:] = eye
            out.weight[:7].zero_()
            out.weight[:7, :121] = qs[:, None] * dec[4].weight
            out.weight[:7, -7:] = -eye
            out.bias[:7] = 100 + qm + qs * dec[4].bias
            # Compare the exact full visual observation entering SAC against the compact training representation.
            ids = torch.arange(min(128, len(g)), device=g.device)
            t = ids % q.shape[1]
            p = prefix[ids, t]
            obs = torch.cat((p, init[ids].flatten(1) / 0.05, (goal[ids] - init[ids]).flatten(1) / 0.02), dim=1)
            z = dec(torch.cat((enc(g[ids]), phase[ids, t]), dim=1))
            expected = torch.tanh(qm + qs * z - (p[:, :7] - home) / step - p[:, 14:21])
            error = float((act(actor, obs) - expected).abs().max()) * step
            if error > 1.0e-4:
                raise ValueError(f"The native SAC mean differs by {error} radians.")
            actor.distribution.init_std = 0.01
            actor.distribution.init_mlp_weights(actor.mlp)
        info = dict(
            training_cases=len(g),
            updates=args.updates,
            actor_hidden_dims=[256, 256, 128],
            max_folding_error_rad=error,
            seed=42,
            flat_state_sha256=bed_hash,
            **{k: float(v) for k, v in losses.items()},
        )
        checkpoint = args.output / "model_0.pt"
        torch.save({**runner.alg.save(), "iter": 0, "infos": info}, checkpoint)
        info["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        (args.output / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
        print(info, flush=True)


if __name__ == "__main__":
    main()
