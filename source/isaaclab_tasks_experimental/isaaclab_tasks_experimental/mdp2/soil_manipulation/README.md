# Franka soil manipulation

A Panda with a flange-mounted tool redistributes sand in one AUER crate. The policy observes seven arm joint positions, velocities and last servo targets, the tool pose, and measured and requested surface depths on the same 28 × 32 grid. Its seven actions apply bounded joint-position offsets relative to the measured angles. The task uses one control per four physics steps, at 30 Hz.

The episode succeeds when the surface meets the cut-and-fill tolerance relative to its reset state, the tool is clear, and the surface has settled. The terminal reward is one. The progress term is a bounded surface-error potential. PPO and the potential both discount by 0.99, and the potential is zero at both episode boundaries. The terminal score is the benchmark metric.

## State teacher

Prepare an AUER flat snapshot with `scripts/environments/state_machine/prepare_franka_sand_stroke.py` using the project’s CUDA Newton and Warp environment. Then collect still start states from measured analytical trajectories and train the state teacher.

```sh
bed=datasets/franka_auer_crate/flat.npz
bank=datasets/franka_auer_crate/teacher_resets.npz
uv run --no-sync python scripts/benchmarks/soil_shaping/collect_mdp2_resets.py \
  --flat-state "$bed" --output "$bank"
uv run --no-sync isaaclab train --rl_library rsl_rl \
  --task Isaac-Franka-Soil-Manipulation-HeightField-MDP2 --num_envs 4096 \
  env.flat_state_file="$bed" env.reset_bank="$bank"
```

The bank contains real analytical solver states from a pair of successive redistributions. Every saved state still needs work to reach its paired target. Resets reserve 25% of starts for fresh flat beds and use Beta success-guided sampling for bank states. A small GPU-resident buffer per world records new tool-clear, settled and incomplete states that changed during the rollout. The analytical physics, observations, rewards and masked resets replay as a CUDA graph.

The MPM task `Isaac-Franka-Soil-Manipulation-MPM-MDP2` uses the same observation and action layout. Initialize its actor from an analytical checkpoint. Use the native, settled 6 mm crate snapshot and the medium archive configuration. MPM restores native particle state at flat starts and checks solver capacity at the reset and rollout boundaries. It captures the MDP2 and Newton work in separate graphs. The analytical reset bank records heights and arm state. For MPM, accurate disturbed-bed resets require their own native particle and material history.

## Evaluation

Evaluate one first episode per tray. Fresh held-out cases use fork or corner targets independent of the measured training trajectories. The analytical task also accepts a separate bank of measured disturbed states for evaluation. Omit `--checkpoint` to run the matched zero-action control.

```sh
uv run --no-sync python scripts/benchmarks/soil_shaping/evaluate_mdp2.py \
  --model HeightField --flat-state "$bed" --checkpoint /path/to/model.pt \
  --start flat --split heldout --num-envs 256 --output heldout.json
```
