# Goal-conditioned soil shaping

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
