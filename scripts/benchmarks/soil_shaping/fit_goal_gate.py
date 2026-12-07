# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a map-conditioned gate between two learned absolute joint policies."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from timed_joint_policy import TimedJointPolicy, encode_goal
from torch import nn
from torch.nn import functional as F


def gate_model():
    return nn.Sequential(nn.Linear(112, 96), nn.ELU(), nn.Linear(96, 48), nn.ELU(), nn.Linear(48, 2))


def features(delta):
    signed = torch.stack((delta.clamp_min(0), (-delta).clamp_min(0)), dim=1)
    return (F.avg_pool2d(signed, 4) * 100.0).flatten(1)


def read(path, device):
    with np.load(path, allow_pickle=False) as archive:
        keep = archive["valid"]
        return features(torch.from_numpy(archive["goal"][keep] - archive["flat"][keep]).to(device))


class MixtureJoint:
    """Feed the same goal to both learned heads and emit the selected seven setpoints."""

    def __init__(self, path, device, flat_sha):
        contents = torch.load(path, map_location=device, weights_only=True)
        if any(state["bed_sha"] != flat_sha for state in contents["policies"]):
            raise ValueError("Use the same bed snapshot as the trained joint heads.")
        self.gate = gate_model().to(device).eval()
        self.gate.load_state_dict(contents["gate"])
        self.policy = []
        self.horizons = []
        for state in contents["policies"]:
            model = TimedJointPolicy(**state["parameters"]).to(device).eval()
            model.load_state_dict(state["weights"])
            self.policy.append(model)
            self.horizons.append(state["controls"])

    def reset(self, target, flat):
        self.selection = self.gate(features(target - flat)).argmax(1)
        self.goals = (encode_goal(target, flat), encode_goal(target, flat, two_sided=True))

    def __call__(self, obs, tick):
        action = []
        for model, goal, horizon in zip(self.policy, self.goals, self.horizons, strict=True):
            index = torch.full((len(goal),), min(tick, horizon - 1), device=goal.device, dtype=torch.long)
            action.append(model(goal, index))
        return torch.where(self.selection[:, None].bool(), action[1], action[0])

    def on_done(self, done):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", type=Path, nargs="+", required=True)
    parser.add_argument("--two", type=Path, nargs="+", required=True)
    parser.add_argument("--validate-one", type=Path, required=True)
    parser.add_argument("--validate-two", type=Path, required=True)
    parser.add_argument("--policies", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=2500)
    args = parser.parse_args()
    device = "cuda:0"
    torch.manual_seed(19518)
    one = torch.cat([read(path, device) for path in args.one])
    two = torch.cat([read(path, device) for path in args.two])
    validate = (read(args.validate_one, device), read(args.validate_two, device))
    model = gate_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    labels = torch.cat((torch.zeros(192, device=device), torch.ones(192, device=device))).long()
    for index in range(args.updates):
        query = torch.cat(
            (one[torch.randint(len(one), (192,), device=device)], two[torch.randint(len(two), (192,), device=device)])
        )
        loss = F.cross_entropy(model(query), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        selection = [(int((model(x).argmax(1) == i).sum()), len(x)) for i, x in enumerate(validate)]
    models = [torch.load(p, weights_only=True, map_location="cpu") for p in args.policies]
    if models[0]["bed_sha"] != models[1]["bed_sha"] or not models[1].get("two_sided", False):
        raise ValueError("Use verified single- and two-region models on the same physical bed.")
    torch.save(dict(gate=model.state_dict(), policies=models), args.output)
    args.output.with_suffix(".json").write_text(json.dumps({"validation": selection}, indent=2) + "\n")
    print("Validation router correct/total", selection)
