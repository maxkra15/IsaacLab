# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect candidate reset states from Isaac Lab HDF5 demonstrations."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from isaaclab.utils.datasets.hdf5_dataset_file_handler import DATASET_FORMAT_VERSION, convert_pose_quat_wxyz_to_xyzw


def collect_demo_reset_states(
    dataset_file: Path, fields: Mapping[str, str], frames_per_demo: int = 4, skip_last: int = 1
) -> dict[str, Any]:
    """Extract synchronized finite rows and retain their source frame indices.

    Args:
        dataset_file: An Isaac Lab HDF5 demonstration file.
        fields: Reset output names mapped to dataset paths relative to each episode.
            For example, map ``joint_pos`` to ``states/articulation/robot/joint_position``.
        frames_per_demo: Maximum number of evenly spaced frames to select per episode.
        skip_last: Number of trailing frames to exclude from each episode.

    Returns:
        A shared MDP2 reset bank with the source episode and zero-based frame index for each row.

    Raises:
        ValueError: If the selection or recorded fields are invalid, or no finite states remain.
    """
    if not fields or frames_per_demo < 1 or skip_last < 0:
        raise ValueError("Supply output fields, a positive frame count, and a non-negative tail length.")

    chunks: dict[str, list[torch.Tensor]] = {name: [] for name in fields}
    frames: list[dict[str, str | int]] = []
    rejected = 0
    with h5py.File(dataset_file, "r") as dataset:
        episodes = dataset.get("data")
        if not isinstance(episodes, h5py.Group):
            raise ValueError(f"{dataset_file} has no demonstration data group.")
        environment = json.loads(episodes.attrs.get("env_args", "{}")).get("env_name")
        legacy_poses = int(dataset.attrs.get("format_version", 0)) < DATASET_FORMAT_VERSION
        for episode_name in sorted(episodes):
            episode = episodes[episode_name]
            if not isinstance(episode, h5py.Group):
                raise ValueError(f"Expected a demonstration group at {episode.name!r}.")
            columns: dict[str, h5py.Dataset] = {}
            for name, path in fields.items():
                value = episode.get(path)
                if not isinstance(value, h5py.Dataset) or value.ndim == 0:
                    raise ValueError(f"Episode {episode_name!r} is missing a recorded array at {path!r}.")
                columns[name] = value

            lengths = {len(value) for value in columns.values()}
            if len(lengths) != 1:
                raise ValueError(f"Episode {episode_name!r} has mismatched array lengths for the mapped fields.")
            available = lengths.pop() - skip_last
            if available <= 0:
                continue
            count = min(frames_per_demo, available)
            indices = np.arange(count) * available // count
            selected: dict[str, torch.Tensor] = {}
            valid = torch.ones(count, dtype=torch.bool)
            for name, column in columns.items():
                values = column[indices]
                if legacy_poses and column.name.endswith("/root_pose") and values.ndim > 1 and values.shape[-1] == 7:
                    values = convert_pose_quat_wxyz_to_xyzw(values)
                value = torch.from_numpy(values)
                if chunks[name] and (
                    value.shape[1:] != chunks[name][0].shape[1:] or value.dtype != chunks[name][0].dtype
                ):
                    raise ValueError(f"Episode {episode_name!r} has a different shape or dtype for {fields[name]!r}.")
                valid &= value.isfinite().reshape(count, -1).all(dim=1)
                selected[name] = value

            rejected += count - int(valid.sum())
            if valid.any():
                for name, values in selected.items():
                    chunks[name].append(values[valid])
                frames.extend({"episode": episode_name, "step": int(index)} for index in indices[valid.numpy()])

    if not frames:
        raise ValueError("No finite demonstration states remained after selection.")
    return {
        "states": {name: torch.cat(values) for name, values in chunks.items()},
        "groups": None,
        "source": {
            "environment": environment,
            "dataset": dataset_file.name,
            "frames": frames,
            "rejected_nonfinite": rejected,
        },
    }


def save_demo_reset_bank(bank: dict[str, Any], path: Path) -> None:
    """Write a bank atomically so a failed export preserves any existing file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        temporary = Path(output.name)
        try:
            torch.save(bank, output)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    """Export candidate rows in the format consumed by MDP2's ``FromFile``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-file", type=Path, required=True, help="Isaac Lab HDF5 recording.")
    parser.add_argument("--field", action="append", required=True, metavar="OUTPUT=EPISODE/PATH", help="Map an output.")
    parser.add_argument("--frames-per-demo", type=int, default=4, help="Maximum number of frames from each episode.")
    parser.add_argument("--skip-last", type=int, default=1, help="Number of trailing frames to discard per episode.")
    parser.add_argument("--out", type=Path, required=True, help="Output reset bank (.pt).")
    args = parser.parse_args()

    fields = {}
    for field in args.field:
        name, _, path = field.partition("=")
        if not name or not path or name in fields:
            parser.error(f"Expected a unique OUTPUT=EPISODE/PATH mapping, got {field!r}.")
        fields[name] = path
    if args.dataset_file.resolve() == args.out.resolve():
        parser.error("--out must differ from --dataset-file.")
    try:
        bank = collect_demo_reset_states(args.dataset_file, fields, args.frames_per_demo, args.skip_last)
        save_demo_reset_bank(bank, args.out)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    source = bank["source"]
    print(f"Saved {len(source['frames'])} candidate states to {args.out}.")
    if source["rejected_nonfinite"]:
        print(f"Skipped {source['rejected_nonfinite']} frames with non-finite state.")


if __name__ == "__main__":
    main()
