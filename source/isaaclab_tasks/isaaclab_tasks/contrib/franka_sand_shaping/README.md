# Franka tabletop sand shaping

A Franka Panda uses a rounded flange-mounted tool to shape a 0.56 × 0.70 m sand bed. The directed-stroke task gives the policy two endpoints 4–10 cm apart. At 30 Hz, the policy commands offsets to all seven joint positions. Its 74 observations include the arm and tool state, the endpoints relative to the tool and local height changes around the cut and deposit. Success requires a mean cut of at least 3 mm and a mean deposit of at least 2 mm in their target regions, sufficient travel through the soil and tool clearance after the surface settles.

## Prepare and train

Use a CUDA-enabled Isaac Lab installation with [Newton at f128c497](https://github.com/newton-physics/newton/commit/f128c497c66fe191ecc4a98272bc1a1a493bbdc8) and [Warp at ebc394da](https://github.com/NVIDIA/warp/commit/ebc394da436cd0bbadedd5c7cabc40d4bac7e901). Build Warp's native library from the same checkout. From the Isaac Lab repository root, select the two source trees and generate the flat start once:

```bash
export PYTHONPATH="/path/to/newton:/path/to/warp${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync python scripts/environments/state_machine/prepare_franka_sand_stroke.py
uv run --no-sync isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-SandStroke-GpuWindow \
  --num_envs 1 --device cuda:0 --viz none
```

Preparation settles all 901,320 material points on a 6 mm grid with two samples per voxel edge. It saves the arm, particles, constitutive history and measured surface to `datasets/franka_sand_stroke/flat.npz`. For another resolution, pass `--voxel-size`, `--particles-per-cell` and a separate `--output` to preparation, then supply `env.flat_state_file=/path/to/flat.npz` to training. The archive uses 6 mm columns. Coarser particle spacing can leave more tiles active, so check particle and sparse-grid capacity after changing resolution. The flat-start policy samples a fresh local stroke each episode. To also start from previously captured physical states, supply matching `env.host_bank_file` and `env.goal_library_file` and set `env.reset_bank_probability` to the desired fraction.

## Replay the same joint commands

```bash
uv run --no-sync python scripts/benchmarks/benchmark_franka_sand_shaping.py \
  --mode full --flat-state datasets/franka_sand_stroke/flat.npz
uv run --no-sync python scripts/benchmarks/benchmark_franka_sand_shaping.py \
  --mode stream --flat-state datasets/franka_sand_stroke/flat.npz
```

Both modes replay a prescribed trajectory on the same initial bed. Full MPM updates every material point. Streaming allocates a fixed particle pool per tray for the tool footprint and moving soil. Environments share an immutable reset template on the GPU. Total memory also includes this template, the terrain archives, the sparse grid and the rigid-body solver. When a tile leaves the active region and becomes quiet, the archive stores column heights and grain counts. Revisiting that tile reconstructs particles at rest, so velocity and stress history in evicted material are approximate. Pass `--surface-output full.npz` or `--surface-output stream.npz` to save the initial and final heights on the same tray grid for a deformation comparison.
