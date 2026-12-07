# Goal-conditioned soil shaping

## Binary cut-and-fill goals with measured starts

The height-field experiment uses one SAC actor with live surface height, signed target error, and robot
state. The actor commands increments of all seven joint targets at 15 Hz. Goal-independent exploration
creates the reset bank and reference outcomes. Each bank row contains a measured robot and soil state
paired with a settled outcome that was reached from that state. The collector saves observations and
actions for reproducibility and optional off-policy replay.

Training uses a binary episode reward. Completion requires 55% reduction in whole-tray height error and
in both the requested cut and fill regions, with the tool clear and soil settled. Hindsight replay assigns
a nontrivial settled surface to transitions that actually produced it. AlphaNIST-style Beta sampling
adjusts the selection probability of each measured start and goal using its recent true episode outcomes.
The sampler retains a positive probability for every entry. The requested goal is fixed for the episode.

```bash
bench=scripts/benchmarks/soil_shaping
work=logs/soil-hindsight
bed=/path/to/flat.npz
mkdir -p "$work"
uv run --no-sync python "$bench/collect_hindsight.py" --flat-state "$bed" \
    --split train --count 4096 --output "$work/train.npz" --contact-output "$work/train-bank.npz"
uv run --no-sync python "$bench/collect_hindsight.py" --flat-state "$bed" \
    --split eval --count 128 --output "$work/eval.npz" --contact-output "$work/eval-bank.npz"
uv run --no-sync python "$bench/train_hindsight.py" --flat-state "$bed" \
    --reset-bank "$work/train-bank.npz" --experience-archive "$work/train.npz" --output "$work/policy"
uv run --no-sync python "$bench/evaluate_hindsight.py" --flat-state "$bed" \
    --archive "$work/eval.npz" --reset-bank "$work/eval-bank.npz" \
    --checkpoint "$work/policy/model_200.pt" --output "$work/paired-eval.json"
```

The frozen paired evaluator starts from the same measured near-bed state for both requests. It compares
measured reference replay, holding, and the policy receiving the correct or alternative map. This
tests whether changing the requested soil surface changes the actor's behavior.

Pass `--flexible-receivers` to both training and evaluation to allow variation in the receiving pile.
The observation adds a receiver mask. The reward compares net deposited volume inside that mask and
cellwise height error elsewhere, including at the cut and wherever material spills. The training collector
retains earlier starts and additional measured in-contact starts with 10–30% of the starting error left.
Launch the benchmark with torchrun for synchronized SAC across workers. The environment and replay counts
are per GPU, and the lead rank logs global metrics and saves the shared actor and critics.

Use `--cut-only` with both commands for targets that specify a trench and leave deposition unassigned.
The policy sees the requested cut mask and height error inside it. The binary reward checks the
settled cut depth and limits extra excavation outside the mask. Piles outside the cut are allowed.
The receiver and cut-only options use different goal semantics.

The density benchmark uses `--profile-phases` to measure collection, replay writes, and SAC updates
separately. Scale the replay slots and updates per bout with the number of trays per GPU to preserve
experience retention and optimizer samples per new transition.

For a specified height profile, `balanced_surface_target` limits cuts at the tray floor and allocates
the removed volume proportionally across explicit receiver cells on the equal-area grid. The balance
sets a material budget. Tool reach, flow, and slope stability still determine whether a profile is attainable.
The training bank uses settled surfaces measured from physical replay.

## Train one policy on randomized height maps

One actor reads the current 28 × 32 surface, the difference from the desired surface, and the Franka state
at every control step. It outputs seven absolute joint positions at 15 Hz. Randomized references generate
physically achieved goals and matched intermediate starts. Their paths, ordering, and phase are absent from
the policy input. The same actor first imitates measured joint commands and then trains with PPO using only
the existing discounted surface-error reward.

Collect one to four cuts with continuously sampled offsets, headings, depth, curvature and tool yaw.
Retain flat-bed targets independently of the contact reset pool so destinations with more saved starts do
not occur more frequently on flat beds. Collect validation and evaluation under separate seeds.

```bash
bench=scripts/benchmarks/soil_shaping
work=logs/soil-goal-policy
bed=/path/to/flat.npz
mkdir -p "$work"
uv run --no-sync python "$bench/collect_random_goals.py" --flat-state "$bed" \
    --split train --count 4096 --batch 256 --output "$work/train.npz" \
    --contact-output "$work/contact-starts.npz"
for split in validation eval; do
    uv run --no-sync python "$bench/collect_random_goals.py" --flat-state "$bed" \
        --split "$split" --count 128 --output "$work/$split.npz"
done
uv run --no-sync python "$bench/joint_goal_policy.py" fit --flat-state "$bed" \
    --train "$work/train.npz" --validation "$work/validation.npz" --standardize --output "$work/policy.pt"
uv run --no-sync python "$bench/joint_goal_policy.py" eval --flat-state "$bed" \
    --archive "$work/eval.npz" --checkpoint "$work/policy.pt" --output "$work/eval.json"
```

For distributed PPO, use the benchmark's `train.yaml.jinja` with a staged `joint_goal_workflow`.
The stage provides `contact-starts.npz`, the RSL-RL checkpoint `policy.pt`, a source patch against the pinned
repository revision, and a `SHA256SUMS` manifest for those files. The launcher verifies these inputs on
each node. With `contact_reset_probability=0.5`, approximately half the episodes still start from a flat bed.
The warm start folds training-set input scaling into the first layer, and PPO starts with a fixed
learning rate of 1e-5 to limit early drift in the joint commands.
Evaluate on the frozen goals with the tool starting from home, including reference replay, holding, and the
wrong-map control. Report per-pass-count performance and the final surface error.

## Earlier timed-policy experiments

A Franka Panda shapes a 56 × 70 cm sand bed with a rounded tool. A request is an absolute 28 × 32 height map. To construct physically feasible training requests, replay the data-collection motions in the analytical height field and record the settled surface and absolute joint references. The learned policy receives a map with the intended cut and deposit and elapsed control time. It emits one seven-joint position target at 15 Hz.

The scorer uses the first physical episode on each tray. A success requires at least 55% reduction in whole-bed mean absolute height error, clearance of the tool, and settled soil. For paired requests, it also cross-scores the two settlements against both targets and measures first contact relative to the two respective cut regions. Reference replay qualifies targets, and holding the arm and swapping the goal provide controls.

## Reproduce the flat-bed result

Use a source-matched Isaac Lab CUDA environment and the measured flat-bed snapshot for the streaming tabletop. The snapshot stores the exact arm and tray reset. All commands run from the repository root.

```bash
bench=scripts/benchmarks/soil_shaping
work=logs/soil-goal-policy
bed=/path/to/flat.npz
mkdir -p "$work"

for split in train validation test; do
    count=192
    if [[ $split == train ]]; then count=1536; fi
    uv run --no-sync python "$bench/collect_single_pass.py" --flat-state "$bed" \
        --split "$split" --count "$count" --output "$work/$split.npz"
done
uv run --no-sync python "$bench/collect_varied_curves.py" --flat-state "$bed" \
    --split train --count 6144 --batch 192 --output "$work/curves.npz"
uv run --no-sync python "$bench/collect_extended_shapes.py" train --flat-state "$bed" \
    --split train --count 6144 --batch 192 --output "$work/extended-train.npz"
uv run --no-sync python "$bench/timed_joint_policy.py" \
    --train "$work/train.npz" "$work/curves.npz" "$work/extended-train.npz" \
    --validation "$work/validation.npz" --flat "$bed" --controls 114 --updates 30000 \
    --rank 64 --output "$work/model.pt"
uv run --no-sync python "$bench/all_eval.py" --flat-state "$bed" --archive "$work/test.npz" \
    --arch timed --checkpoint "$work/model.pt" --output "$work/test-scores.json"
uv run --no-sync python "$bench/pair_eval.py" --flat-state "$bed" --archives "$work/test.npz" \
    --pairs 40 --arch timed --checkpoint "$work/model.pt" --output "$work/pairs.json"
```

The training splits include straight strokes, arcs, corners, S-bends, loops and varied open curves. Use `collect_single_pass.py --split ood --seed-offset 98317 --count 192` for the independent S-bend and loop panel and `collect_extended_shapes.py novel --split ood --count 192` for spirals and crossings outside that training set. The native comparison in `native_transfer.py` runs streaming MPM, replays the references to obtain feasible native target maps, and scores the policy against both the native and analytical requests.

## Flat-bed benchmark

| Frozen panel | Completed requests |
| --- | --- |
| Straight strokes, arcs and corners | 191/192 |
| Independent S-bends and loops | 182/192 |
| Spirals and crossings outside the training set | 4/192 |

The 48 matched pairs on the independent S-bend and loop panel held the reset fixed. The policy contacted the requested side in 96/96 rollouts and met the settled-surface threshold in 91/96. With the two target maps swapped, 0/96 rollouts met that threshold against the original targets. The flat-bed controller takes its surface request at reset and uses an elapsed control index to select each learned joint command. These scores establish target selection and shape execution from a standard reset. Live correction and recovery require separate physical tests.

To broaden winding and crossing coverage, add 6,144 training cases from `collect_continuous_geometry.py --split train --count 6144 --batch 192` and train with `--updates 32000 --rank 72` on the resulting combined archive. On the same frozen panels, this model achieved 191/192 straight, arc and corner requests, 166/192 S-bends and loops, and 83/192 spirals and crossings. The additional training curves have related winding and crossing geometry. The test cases and their parameterization are held out.

## Adapt the request to a partly shaped bed

`residual_recovery.py` registers the two simulated overhead views to the same grid and uses the requested height minus measured height where either camera can see the sand. For hidden cells, it estimates the remaining fraction from observed neighboring cells. The learned joint policy receives this estimated residual at reset. Both views model geometric arm occlusion in simulation and use metric heights where visible.

```bash
uv run --no-sync python "$bench/evaluate_missing_stroke.py" --flat-state "$bed" \
    --archive "$work/test.npz" --checkpoint "$work/model.pt" \
    --output "$work/recovery.json"
```

The benchmark independently replays two disjoint strokes. It restores either stroke alone and returns the arm to the identical home pose. Both resets request the same final surface. The policy completed 54/64 with two registered views and 42/64 with one view. Presenting frozen flat-bed depth yielded 0/64 completions. The two-view controller first contacted the unfinished side in 63/64 trials. This tests the use of an initial depth observation. Replanning from depth during a stroke remains a separate experiment.

## Learn a two-region request

`collect_compound.py` replays two independently drawn references on opposite sides of the same tray and records their final surface as one request. Use distinct source route archives for each split. Train the two-region model with `timed_joint_policy.py --two-sided --controls 246 --updates 24000 --rank 96`. The goal representation includes the geometry on each side. The policy receives the map and the elapsed control index and learns all joint commands within one rollout.

`fit_goal_gate.py` learns to choose between the single-region and two-region joint heads using only the requested surface. It stores both heads and the gate in one checkpoint. Use `all_eval.py --arch mixture --both-halves` on composed goals. The combined checkpoint completed 191/192 familiar single-region requests and both requested regions in 83/128 independent composed cases. Successful replay reached both regions in 128/128. The per-region score requires at least 55% error reduction on each side.

To run a custom request, save the 28 × 32 absolute tray-frame heights in metres as a NumPy `.npy` array. Playback writes the initial and achieved physical maps and their error against the target.

```bash
uv run --no-sync python "$bench/play_goal.py" target.npy --flat-state "$bed" \
    --arch mixture --checkpoint "$work/goal-gate.pt" --output "$work/achieved.npz"
```

## Adapt the policy to streaming MPM

The native solver replays the height-field reference motions and records the actual settled particle surfaces. Use separate route archives for training, validation, and test. The default tabletop configuration uses a 160,000-slot particle window per tray. Split route collections using `--offset` and `--count` for independent GPU workers.

```bash
uv run --no-sync python "$bench/timed_joint_policy.py" --train "$work/train.npz" \
    --validation "$work/validation.npz" --flat "$bed" --controls 114 --updates 18000 \
    --output "$work/hf-base.pt"
uv run --no-sync python "$bench/native_transfer.py" --archive "$work/train.npz" --flat "$bed" \
    --count 128 --batch 4 --output "$work/native-train.npz"
uv run --no-sync python "$bench/native_transfer.py" --archive "$work/validation.npz" --flat "$bed" \
    --count 64 --batch 4 --output "$work/native-validation.npz"
uv run --no-sync python "$bench/native_transfer.py" --archive "$work/test.npz" --flat "$bed" \
    --count 64 --batch 4 --checkpoint "$work/hf-base.pt" --output "$work/native-test.npz"
uv run --no-sync python "$bench/timed_joint_policy.py" --train "$work/native-train.npz" \
    --validation "$work/native-validation.npz" --initialize "$work/hf-base.pt" \
    --flat "$bed" --controls 114 --batch 512 --updates 5000 --learning-rate 0.00008 \
    --output "$work/native-adapted.pt"
uv run --no-sync python "$bench/native_transfer.py" --premeasured --archive "$work/native-test.npz" \
    --flat "$bed" --count 64 --batch 4 --checkpoint "$work/native-adapted.pt" \
    --output "$work/native-adapted-results.npz"
```

On the same 64 native measured targets, the height-field initialization completed 26/64 and the policy adapted on 128 streaming MPM demonstrations completed 53/64. Mean final whole-bed height error fell from 0.0746 to 0.0501 mm. Both checks used the same Newton and Warp source revisions. The initial policy ran on L40S workers and the adapted policy ran on an RTX PRO 6000 Blackwell. Both evaluations finished without reported faults.
