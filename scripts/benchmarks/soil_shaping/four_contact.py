# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learn all four contacts from one measured final sand surface using continuous demonstrations."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from composed import design_cases
from rsl_rl.utils.utils import CudaGraphCallable
from sequence import rollout, score

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def design_pair(rows, split, device):
    if split == "train":
        ids = (5000 + rows, 55000 + (rows * 251).remainder(40001))
    elif split == "validation":
        ids = (145000 + rows, 184001 + (rows * 41).remainder(9000))
    else:
        ids = (267000 + rows, 289001 + (rows * 37).remainder(9000))
    return ids, [design_cases(part, device) for part in ids]


def make_network(inputs, outputs):
    return torch.nn.Sequential(
        torch.nn.Linear(inputs, 192),
        torch.nn.ELU(),
        torch.nn.Linear(192, 192),
        torch.nn.ELU(),
        torch.nn.Linear(192, outputs),
    )


def load_planner(path, device, flat_hash):
    model = torch.load(path, weights_only=True, map_location=device)
    if model["flat_state_sha256"] != flat_hash:
        raise ValueError("The checkpoint expects another starting surface.")
    network = make_network(len(model["input_scale"]), len(model["output_scale"])).to(device)
    network.load_state_dict(model["network"])
    network.eval()

    def plan(delta, stage):
        x = (delta.flatten(1) - model["input_mean"]) @ model["input_basis"]
        coefficients = network(x / model["input_scale"]) * model["output_scale"]
        # Decode both commanded paths from the same complete goal. Only elapsed stage indexes the output.
        joints = coefficients @ model["output_basis"].T + model["output_mean"]
        return joints.reshape(len(x), 2, 238, 7)[:, stage]

    return plan


def collect(args, game, flat_hash):
    parts = []
    for start in range(0, args.cases, args.batch_size):
        count = min(args.batch_size, args.cases - start)
        rows = torch.arange(start, start + count) + args.offset
        if count < args.batch_size:
            rows = torch.cat((rows, rows[-1:].expand(args.batch_size - len(rows))))
        ids, designs = design_pair(rows, args.split, game.unwrapped.device)
        stages = rollout(game, designs, separated=True, record_joint_targets=True)
        good = torch.ones_like(stages[0]["clear"])
        for stage in stages:
            ok, _ = score(stage, stage)
            good &= ok
            good &= (stage["target"] - stage["initial_surface"]).abs().mean((1, 2)) >= 0.000015
        good[count:] = False
        parts.append(
            {
                "case_id": torch.stack(ids, 1)[good.cpu()].numpy(),
                "delta": (stages[1]["target"] - stages[0]["initial_surface"])[good].cpu().numpy(),
                "joints": torch.stack([s["joint_targets"] for s in stages], 1)[good].cpu().numpy(),
            }
        )
        print(
            f"Collected {start + count}/{args.cases}, {int(good.sum())} valid",
            flush=True,
        )
    data = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    np.savez_compressed(args.output / f"four-contact-{args.split}.npz", **data, flat_state_sha256=flat_hash)


def fit(args):
    torch.manual_seed(81206)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    archive = digest(args.dataset)
    with np.load(args.dataset, allow_pickle=False) as data:
        ids = data["case_id"]
        if not ((ids[:, 0] >= 5000) & (ids[:, 0] < 35000) & (ids[:, 1] >= 55000) & (ids[:, 1] <= 95000)).all():
            raise ValueError("Only the independent four-contact training partition can enter the optimizer.")
        if len(np.unique(ids[:, 0])) != len(ids):
            raise ValueError("Duplicate demonstration IDs.")
        flat_hash = str(data["flat_state_sha256"])
        x, y = (torch.as_tensor(data[k], device=device).flatten(1) for k in ("delta", "joints"))
    if min(x.shape) < 112 or min(y.shape) < 96:
        raise ValueError("At least 112 valid trajectories are required for this basis.")
    xm, ym = x.mean(0), y.mean(0)
    x, y = x - xm, y - ym
    xb = torch.pca_lowrank(x, q=112, center=False, niter=3)[2]
    yb = torch.pca_lowrank(y, q=96, center=False, niter=3)[2]
    x, y = x @ xb, y @ yb
    xs, ys = x.std(0).clamp_min(0.00015), y.std(0).clamp_min(0.006).sqrt()
    x, y = x / xs, y / ys
    network = make_network(x.shape[1], y.shape[1]).to(device)
    learning_rate = torch.tensor(0.00065, device=device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=learning_rate, weight_decay=0.0001, capturable=device.type == "cuda"
    )

    def update():
        indices = torch.randint(len(x), (256,), device=device)
        loss = (network(x[indices]) - y[indices]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {"joint_loss": loss.detach()}

    update_step = CudaGraphCallable(update, device) if device.type == "cuda" else update
    milestones = {s for s in (1000, 8000, 32000, args.updates) if s <= args.updates}
    for i in range(1, args.updates + 1):
        if i in (args.updates // 2, args.updates * 4 // 5):
            learning_rate.mul_(0.25)
        loss = update_step()["joint_loss"]
        if i in milestones:
            checkpoint = dict(
                network=network.state_dict(),
                input_mean=xm,
                input_basis=xb,
                input_scale=xs,
                output_mean=ym,
                output_basis=yb,
                output_scale=ys,
                flat_state_sha256=flat_hash,
                dataset_sha256=archive,
                training_pairs=len(x),
                updates=i,
            )
            torch.save(checkpoint, args.output / f"four-{i}.pt")
            print(f"Saved update {i}, training pairs {len(x)}, minibatch loss {loss.item():.7f}", flush=True)


def evaluate(args, game, flat_hash):
    rows = args.offset + torch.arange(args.cases)
    ids, designs = design_pair(rows, args.split, game.unwrapped.device)
    refs = rollout(game, designs, separated=True)
    qualified = [score(stage, stage)[0] for stage in refs]
    result = {
        "ids": [i.tolist() for i in ids],
        "flat_state_sha256": flat_hash,
        "qualified_references": int((qualified[0] & qualified[1]).sum()),
        "conditions": {},
    }
    arrays = {"case_id": rows.numpy()}
    for j, stage in enumerate(refs):
        arrays.update({f"stage_{j + 1}_{k}": v.cpu().numpy() for k, v in stage.items()})
    np.savez_compressed(args.output / "teacher.npz", **arrays)
    for path in args.checkpoint:
        library = planner = None
        if path.suffix == ".npz":
            with np.load(path) as data:
                if str(data["flat_state_sha256"]) != flat_hash:
                    raise ValueError("The reference library uses a different starting bed.")
                library = tuple(
                    torch.as_tensor(data[k], device=game.unwrapped.device) for k in ("delta", "references_q")
                )
        else:
            planner = load_planner(path, game.unwrapped.device, flat_hash)
        records = {}
        for cond in args.conditions:
            actual = rollout(
                game, designs, references=refs, condition=cond, separated=True, joint_planner=planner, library=library
            )
            passed = [score(ref, trial)[0] & valid for ref, trial, valid in zip(refs, actual, qualified, strict=True)]
            records[cond] = dict(
                first=int(passed[0].sum()),
                second=int(passed[1].sum()),
                both=int((passed[0] & passed[1]).sum()),
                invalid=int(actual[-1]["invalid"].sum()),
                cases=args.cases,
            )
            np.savez_compressed(
                args.output / f"{path.stem}-{cond}.npz",
                case_id=rows.numpy(),
                success=torch.stack(passed, 1).cpu().numpy(),
                **{f"stage_{j + 1}_{k}": v.cpu().numpy() for j, stage in enumerate(actual) for k, v in stage.items()},
            )
        result["conditions"][path.name] = {"sha256": digest(path), **records}
        print(path.name, records, flush=True)
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "fit", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flat-state", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path, nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--updates", type=int, default=80000)
    parser.add_argument("--cases", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--split", choices=("train", "validation", "heldout"))
    parser.add_argument("--model", choices=("HeightField", "MPM"), default="HeightField")
    parser.add_argument(
        "--conditions", nargs="+", choices=("policy", "wrong-second", "hold-second"), default=["policy"]
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "fit":
        if args.dataset is None or args.updates < 1 or args.threads < 1:
            parser.error("Provide measured training data and positive update and thread counts.")
        fit(args)
        return
    if args.flat_state is None or args.cases < 2 or args.batch_size < 1 or args.offset < 0:
        parser.error("Provide the measured bed, at least two cases and a positive batch size.")
    if args.split is None:
        args.split = "train" if args.mode == "collect" else "validation"
    if args.mode == "evaluate" and not args.checkpoint:
        parser.error("Evaluation requires a checkpoint or reference library.")
    limit = 30000 if args.split == "train" else 10000
    if args.cases + args.offset > limit:
        parser.error(f"Selected case IDs exceed the {args.split} partition.")
    n = args.batch_size if args.mode == "collect" else args.cases
    task = f"IsaacContrib-Franka-SandShape-{args.model}"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
    cfg.seed, cfg.flat_state_file, cfg.episode_length_s = 42, str(args.flat_state.resolve()), 18.0
    if args.model == "MPM":
        cfg.window_particle_capacity = 160000
        cfg.footprint_capacity = 66000
        cfg.sparse_reserve_per_world = (32768, 2048, 64, 32)
        cfg.rigid_contact_nodes_per_tray = 32768
    with launch_simulation(cfg, {"headless": True, "visualizer": "none"}), gym.make(task, cfg=cfg) as game:
        guard = getattr(game.unwrapped, "validate_rollouts", None)
        with guard(32) if guard else nullcontext():
            if args.mode == "collect":
                collect(args, game, digest(args.flat_state))
            else:
                evaluate(args, game, digest(args.flat_state))
        if args.model == "MPM":
            stats = game.unwrapped.training_window.stats()["worlds"]
            print("Native MPM particles per tray", [w["total_particles"] for w in stats], flush=True)


if __name__ == "__main__":
    main()
