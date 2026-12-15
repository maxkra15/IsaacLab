# Franka soil manipulation

A Panda redistributes sand in one AUER crate. One state policy receives seven measured joint angles, joint velocities, previous servo targets, the tool pose, and the current and requested soil depths on a shared 28 × 32 grid. It outputs seven bounded joint offsets relative to the measured angles at 30 Hz, with four physics steps per action. Only the critic also observes episode time, initial error and progress.

Completion requires at least 55% error reduction over the tray and in both the cut and fill regions, a clear tool and a settled surface. Completion pays one. At timeout, a valid, released and settled partial result with at least 2 mm of local change earns `env.partial_reward` times the positive fraction of whole-tray error removed. Set this weight to zero for the sparse baseline. A discounted potential with zero boundary values redistributes credit within the episode. Reversing and repeating a cut earns no extra terminal credit.

## State teacher

Prepare a settled AUER snapshot with `scripts/environments/state_machine/prepare_franka_sand_stroke.py` in the CUDA Newton and Warp environment. Collect pairs of opposing requests on a flat bed. The two requests in a pair start from the same stationary robot pose. Use `--vary-start` to sample the home pose, a hover just above the sand and the reach between them. The collector replays each trajectory in the analytical environment and keeps pairs only when the requested motion succeeds and holding still or replaying the opposite motion fails. Keep the evaluation bank separate.

```sh
bed=datasets/franka_auer_crate/flat.npz
tools=scripts/benchmarks/soil_shaping
uv run --no-sync python "$tools/collect_mdp2_resets.py" --flat-state "$bed" \
  --short-flat --vary-start --seed 100173 --worlds 512 --batches 3 --output train.npz --behavior-output actions.npz
uv run --no-sync python "$tools/collect_mdp2_resets.py" --flat-state "$bed" \
  --short-flat --seed 734933 --worlds 256 --batches 1 --output eval.npz
uv run --no-sync python "$tools/pretrain_mdp2.py" --behavior actions.npz --output warm.pt
uv run --no-sync isaaclab train --rl_library rsl_rl \
  --task Isaac-Franka-Soil-Manipulation-HeightField-MDP2 --num_envs 512 --seed 917103 \
  --checkpoint "$PWD/warm.pt" --no-resume_optimizer_state --max_iterations 3000 \
  env.flat_state_file="$bed" env.reset_bank="$PWD/train.npz" env.record_visited=false \
  env.uniform_reset_step=115200 \
  agent.algorithm.demonstrations="$PWD/actions.npz" agent.algorithm.demonstration_weight=3000.0 \
  agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.0000003 \
  'agent.actor.distribution_cfg.std_range=[0.001,0.35]'
```

To train one actor across a wider range of requests, add `--expand-goals` to both collection commands and use at least three batches per bank. Every three batches include centered strokes, translated strokes and two cuts. The two-cut pairs share their first cut and request different second cuts. The collector rejects goals that either measured change can satisfy alone. Only the final target is visible to the policy.

Use `--recovery-rollouts 3` on the training collection to add examples of corrections. After labeling each action, the collector perturbs the servo command and recomputes the offset to the demonstrated joint target from the resulting state. Qualification and evaluation use undisturbed commands.

Behavior cloning initializes the actor. With a positive `demonstration_weight`, each PPO minibatch also samples 1,024 demonstration controls per worker. The actor minimizes the mean squared error of its deterministic joint offsets alongside the policy loss. Only on-policy transitions contribute to returns and advantages. The example weight of 3,000 applies to normalized offsets with small exploration noise. Monitor `Demonstration/action_rmse` and held-out task success together. Use a weight of zero for ordinary PPO.

The checkpoint stores distribution parameters relative to the specified standard deviation range. Keep the range override when resuming training. Inference requires only the actor and the live state and target observations.

Resets reserve 25% of starts for fresh flat beds from the home pose. The remaining starts draw from the shared reset bank. With 48 controls per update, the example keeps Beta success-guided sampling for 1,200 updates, then linearly blends its scores toward a constant through update 2,400. Each bank entry has equal probability for the final 600 updates. With 2,250 entries, each has probability 1/3,000 per reset, including the fresh-start fraction. The schedule counts control steps from environment creation. Set `env.uniform_reset_step=0` to retain the original sampler throughout.

For a broader analytical curriculum, omit `--short-flat` during collection to gather approach, disturbed and near-complete starts. Set `env.record_visited=true` to retain slow, released, settled states with net progress and work remaining. Analytical physics, observations, rewards and masked resets replay as a CUDA graph.

For `Isaac-Franka-Soil-Manipulation-MPM-MDP2`, start with one tray per GPU and the native 6 mm snapshot. The medium archive restores particle state and checks solver capacity. The environment applies the requested displacement to the measured particle surface after reset. MDP2 and Newton capture their work separately. Only flat pairs with stationary arm states can transfer from the analytical bank. Disturbed MPM starts require native particle and material history. Keep `env.record_visited=false`. For short-request training, `env.task.terminations.time_out.episode_length_s=1.0` gives 30 controls. Evaluate with the default eight-second budget to check whether the policy preserves its work.

## Evaluation

Score the first episode of each tray with a deterministic actor. Choose an even number of trays no larger than the evaluation bank. For the analytical model, repeat `--start short-flat` with `--start short-home` to move the arm to home while preserving the same fine bed and targets. Repeat with `--shuffle-target` to give the actor the opposite request while scoring the original target. Omit `--checkpoint` for zero joint offsets. These offsets allow the arm to drift under gravity.

```sh
uv run --no-sync python "$tools/evaluate_mdp2.py" --model HeightField \
  --flat-state "$bed" --checkpoint /path/to/model.pt --start short-flat \
  --reset-bank eval.npz --split heldout --num-envs 32 --output paired.json
uv run --no-sync python "$tools/evaluate_mdp2.py" --model HeightField \
  --flat-state "$bed" --checkpoint /path/to/model.pt --start flat \
  --split heldout --num-envs 128 --output home.json
```

For expanded banks, `paired.pattern` identifies centered (0), translated (1) and two-cut (2) requests. Report each separately. The `paired.two_pass` diagnostic measures final height error reduction in cells changed by just one demonstrated cut. It does not impose a contact order.

Report the short requests separately from home-pose starts on held-out fork and corner targets. Compare success and relative error reduction. A small whole-tray mean error can conceal a missed local request.
