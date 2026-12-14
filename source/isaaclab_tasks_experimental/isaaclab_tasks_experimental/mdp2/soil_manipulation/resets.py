# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Success-guided reset sampling for the soil teacher."""

from dataclasses import dataclass

import numpy as np
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.mdp2.eager import TermContext

from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg

from isaaclab_tasks.contrib.franka_sand_shaping.crate_geometry import BED_FLOOR_Z, BED_X, BED_Y, SAND_TOP_Z
from isaaclab_tasks.contrib.franka_sand_shaping.surface_goals import settled_surface_success

_ARM = mdp2.Entity("robot")
_SOIL = mdp2.Entity("soil")
_FIELDS = {
    "joint_pos": _ARM.joint_pos,
    "joint_vel": _ARM.joint_vel,
    "joint_pos_target": _ARM.joint_pos_target,
    "height": _SOIL.height,
    "target": _SOIL.target,
}


@dataclass(frozen=True)
class FromSoilRollouts:
    """Seed resets with measured pose and surface pairs from completed offline trajectories."""

    path: str
    native_flat_file: str | None = None

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Validate the saved geometry and balance replay across the available physical stages."""
        with np.load(self.path, allow_pickle=False) as source:
            bed = (*BED_X, *BED_Y, BED_FLOOR_Z, SAND_TOP_Z)
            if source["bed_layout"].shape != (6,) or not np.allclose(source["bed_layout"], bed):
                raise ValueError("Soil resets must use the canonical AUER crate geometry.")
            stages = source["stage"]
            paired = "family" in source and np.all(source["family"] == 1)
            if paired:
                cases = source["case"]
                if not len(cases) or len(cases) % 2 or not np.array_equal(cases[::2] ^ 1, cases[1::2]):
                    raise ValueError("Short flat targets must be adjacent opposite-heading pairs.")
            values = {name: source[name] for name in _FIELDS}
        if stages.ndim != 1 or not np.isin(stages, (0, 1, 2)).all():
            raise ValueError("The rollout bank must tag each physical state with a reset stage from 0 to 2.")
        if self.native_flat_file and not paired:
            raise ValueError("MPM can only reuse flat goal pairs. Disturbed soil needs native particle history.")
        for name, value in values.items():
            if name == "height":
                shape = (len(stages), *(2 * size for size in ctx.outputs["target"].shape[1:]))
            else:
                shape = (len(stages), *ctx.outputs[name].shape[1:])
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Soil reset {name!r} must be finite float32 with shape {shape}.")
        height, target = values["height"], values["target"]
        coarse = height.reshape(len(height), target.shape[1], 2, target.shape[2], 2).mean((2, 4))
        start, goal = torch.from_numpy(coarse), torch.from_numpy(target)
        if (height < 0).any() or (target < 0).any() or not settled_surface_success(start, goal, goal).all():
            raise ValueError("Soil reset surfaces must be above the tray floor and need measurable cut and fill.")
        if paired:
            if np.any(stages != 0) or any(
                not np.array_equal(value[::2], value[1::2]) for name, value in values.items() if name != "target"
            ):
                raise ValueError("Opposed targets must have the same flat starting state.")
        if self.native_flat_file:
            # Import only the requested displacement and arm pose. The pager restores
            # the original particle snapshot, including state below the visible surface.
            with np.load(self.native_flat_file, allow_pickle=False) as snapshot:
                flat = snapshot["flat_surface"]
            if not np.allclose(coarse, flat, atol=0.0005, rtol=0) or np.any(values["joint_vel"]):
                raise ValueError("Native transfer requires a stationary arm over the same undisturbed flat bed.")
            values.pop("height")
            values["target"] = flat + (target - coarse)
        rows = [np.flatnonzero(stages == stage) for stage in range(1 if paired else 3)]
        if any(len(stage_rows) == 0 for stage_rows in rows):
            raise ValueError("The rollout bank needs approach, disturbed and near-completion starts.")
        rng = np.random.default_rng(int(ctx.rng[0]) & 0xFFFF_FFFF)
        if paired and groups is None:
            selected = np.arange(len(stages))
        elif groups is None:
            stage_count = min(map(len, rows))
            selected = np.concatenate([rng.choice(stage_rows, stage_count, replace=False) for stage_rows in rows])
        else:
            # RecordVisited stores new observations per world. Seed with a single example per stage
            # to bound GPU memory even at several thousand environments per GPU.
            selected = np.stack([rng.choice(stage_rows, len(groups)) for stage_rows in rows], axis=1)
        return {name: torch.as_tensor(value[selected], device=ctx.rng.device) for name, value in values.items()}


def reset_event(path: str, *, record_visited: bool = True, native_flat_file: str | None = None) -> mdp2.Event:
    """Apply measured bank starts while retaining a quarter fresh flat resets."""
    inputs = {"succeeded": _SOIL.success, "terminated": mdp2.terminated, "time_out": mdp2.time_out}
    if record_visited:
        inputs["record_if"] = _SOIL.recordable
    return mdp2.Event(
        mdp.reset_to_states,
        inputs=inputs,
        outputs={name: field for name, field in _FIELDS.items() if not native_flat_file or name != "height"},
        params={
            "source": FromSoilRollouts(path, native_flat_file),
            "shared": not record_visited,
            "sampler": ResetStateSamplerCfg(
                history_length=50,
                scores=[BetaSamplingScoreCfg(target=0.3, kappa=2.0, weight=1.0)],
                uniform_weight=0.15,
            ),
            "default_reset_probability": 0.25,
            "record": mdp.RecordVisited(num_states=2, probability=0.01) if record_visited else None,
        },
    )
