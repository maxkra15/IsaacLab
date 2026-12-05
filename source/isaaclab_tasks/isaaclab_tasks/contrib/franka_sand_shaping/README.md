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

## Train toward a target surface

`IsaacContrib-Franka-SandShape-MPM` and `IsaacContrib-Franka-SandShape-HeightField` share the arm, rounded tool, seven incremental joint-position actions, target sampler and SAC learner. At each control step the actor observes the measured height and signed target residual on a 28 × 32 grid, together with arm state, tool pose and remaining time. The target is a volume-balanced change to the reset surface. Training mixes near-tool cuts, curved cuts and paired cuts. Forks and corners are reserved for evaluation.

The training bed uses two samples per 6 mm voxel edge, 901,320 material points, a 100,000-slot live pool per tray and a nominal 66,000-particle tool footprint. In a common 180-command replay, full and streamed MPM produced peak ridges of 8.45 and 8.98 mm. The height field resolves 56 × 64 columns and projects them onto the same observation grid. Download the same measured reset for both models.

```bash
bed=datasets/franka_soil_shape/flat_6mm_2ppc.npz
curl --create-dirs -fL -o "$bed" \
  https://github.com/maxkra15/IsaacLab/releases/download/franka-soil-shaping-bed-2ppc-v1/flat.npz
printf '%s  %s\n' 5b119ae96dc17fd712dfe4232061616d8df45707f7209e3514fa8f5cf0d09a42 "$bed" | sha256sum --check
uv run --no-sync isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-SandShape-MPM \
  --num_envs 4 --device cuda:0 --viz none env.flat_state_file="$PWD/$bed"
uv run --no-sync isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-SandShape-HeightField \
  --num_envs 64 --device cuda:0 --viz none env.flat_state_file="$PWD/$bed"
```

For the throughput ablation, pass the [one-sample reset](https://github.com/maxkra15/IsaacLab/releases/tag/franka-soil-shaping-bed-v1). This profile uses 71,000 slots and an 11,850-particle footprint. It failed to reproduce a raised ridge in the matched diagonal replay. Changing the material distribution can activate additional tiles and requires a capacity check.

Success requires at least a 55% reduction in whole-bed mean absolute height error, tool clearance, and a settled surface. The dense reward is the discounted change in normalized progress. Moving sand away and back cannot increase discounted return over the same interval. An invalid exit or an unsettled or uncleared timeout receives the minimum terminal potential. SAC uses the same discount as the environment. End-of-episode metrics include invalid trials.

Use the evaluation script with the same snapshot, split and case count for each policy and baseline. A zero action holds the commanded joint reference. The actor observes joint tracking error. Use `--controller measured-relative` only for checkpoints collected with `env.integrate_joint_targets=False`. Replace `--control zero` with `--checkpoint path/to/model.pt` for deterministic policy actions. Evaluate both training-family and held-out cases.

```bash
uv run --no-sync python scripts/benchmarks/evaluate_franka_soil_shape.py \
  --model MPM --flat-state "$bed" --split heldout --cases 16 --num-envs 4 \
  --control zero --output heldout_zero.json
```

The native rigid and soil updates and the SAC actor, replay insertion and learning updates support CUDA graph replay. The streaming solver checks capacity before consuming a rollout and before resetting individual trays. Timing should include collection, partial resets and optimization, with graph construction reported separately.
