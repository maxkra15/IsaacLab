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

For short strokes, the following training overrides keep the same 66,000-particle footprint and reduce the per-tray particle and sparse-grid reserves. The grid capacities specify active cells, leaf nodes, lower nodes and upper nodes, in that order.

```bash
uv run --no-sync isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-SandShape-MPM \
  --num_envs 4 --device cuda:0 --viz none env.flat_state_file="$bed" \
  env.window_particle_capacity=75000 env.footprint_capacity=66000 'env.sparse_reserve_per_world=[16384,1024,32,16]'
```

For OSMO training, select these same settings with `--set-string mpm_profile=compact` on the soil training template. A four-tray SAC run completed physical resets and optimizer updates with these settings. The 180-command reference stroke and a separate 312-command diagonal both retained all 901,320 points through 60 further settling controls. On the diagonal, final height RMS error against full MPM was 1.23 mm with the smaller reserves and 1.20 mm with the default reserves over cells disturbed by more than 2 mm in either simulation. In a longer stochastic run one tray requested 102,214 particles, exceeding even the 100,000-slot default. The 75,000-slot measurement applies to these short strokes. OSMO `mpm_profile=headroom` keeps the small sparse reserve and raises the particle pool to 140,000 slots for broader training distributions. The learner logs peak demand across all trays and ranks every 25 windows. Keep native capacity checking enabled.

Success requires at least a 55% reduction in whole-bed mean absolute height error, tool clearance, and a settled surface. The dense reward is the discounted change in normalized progress. Moving sand away and back cannot increase discounted return over the same interval. An invalid exit or an unsettled or uncleared timeout receives the minimum terminal potential. SAC uses the same discount as the environment. End-of-episode metrics include invalid trials.

Use the evaluation script with the same snapshot, split and case count for each policy and baseline. A zero action holds the commanded joint reference. The actor observes joint tracking error. Use `--controller measured-relative` only for checkpoints collected with `env.integrate_joint_targets=False`. Replace `--control zero` with `--checkpoint path/to/model.pt` for deterministic policy actions. Evaluate both training-family and held-out cases.

```bash
uv run --no-sync python scripts/benchmarks/evaluate_franka_soil_shape.py \
  --model MPM --flat-state "$bed" --split heldout --cases 16 --num-envs 4 \
  --control zero --output heldout_zero.json
```

The native rigid and soil updates and the SAC actor, replay insertion and learning updates support CUDA graph replay. The streaming solver checks capacity before consuming a rollout and before resetting individual trays. Timing should include collection, partial resets and optimization, with graph construction reported separately.

### Closed-loop joint control from an overhead surface observation

At 15 Hz the actor consumes a fresh tray-aligned measurement and emits one absolute target in radians for
each of the seven arm joints. The controller applies joint limits and limits reference motion per control.
The observation contains joint positions, velocities, joint tracking error, tool pose and three 28 × 32 maps:
visible bed height, the complete desired surface and a visibility mask. Heights use the same tray datum.
For a request given as a height change, measure the initial bed once and add the requested change to obtain
the fixed target. The actor chooses every motion from the observed state and this target. The simulator uses
the complete physical bed to score discounted progress toward the final surface, including disturbance outside
the requested shape. Completion also requires tool clearance and settled sand.

The two runners use a feedforward actor or a single 64-unit GRU. Both share the same environment,
critic, reward and action units. The GRU carries state between control frames and clears it on each tray reset.
The overhead observation approximates the view of a downward-facing pinhole camera using the arm and tool
geometry. Cells hidden by the arm or outside the field of view have a zero reading and a false validity bit.

```bash
task=IsaacContrib-Franka-SandShape-HeightField
agent=rsl_rl_joint_ppo_cfg_entry_point  # rsl_rl_joint_gru_cfg_entry_point for recurrent PPO
uv run --no-sync isaaclab train --rl_library rsl_rl --task "$task" --agent "$agent" \
  --num_envs 128 --device cuda:0 --viz none env.flat_state_file="$bed" \
  env.absolute_joint_positions=true env.decimation=8 'env.overhead_camera_position=[0.51,0.0,0.85]'
```

To use streaming MPM, select `IsaacContrib-Franka-SandShape-MPM`, the same snapshot, camera and control
period, and a particle pool sized for the tested motions. For a measured-goal curriculum, pass
`env.training_goals_file=/path/to/goals.npz` containing signed changes in metres under `displacements_m`.
The sampler assigns half the training cases to this bank and half to procedural targets.
Keep evaluation cases and camera calibration data separate from the training bank.

For deployment, calibrate a fixed stereo camera to the tray and park the arm for the initial scan.
Pass rectified optical-axis depth in metres, camera intrinsics, the camera-to-tray transform and a synchronized
valid-soil mask to `overhead_observation.register_soil_depth`. The mask excludes robot and low-confidence pixels.
Use `pack_surface_observation` to combine the returned height and validity rasters with the goal and arm state. Check height accuracy against known shallow steps across the tray before scoring millimetre-scale
deformations. A wrist view can use the same grid with time-aligned arm kinematics and a calibrated hand–eye
transform. Synchronized joint state and the reference actually sent to the servo supply the proprioception.

For a demonstration initialization, collect each pre-action observation by replaying a measured
training trajectory in the simulator. Each label is the next absolute joint reference. This student
pools the three map channels to 14 × 16 and includes the actual previous servo reference. Add
`--recurrent` to the fitter for a GRU. Freeze a checkpoint before scoring held-out goals.

```bash
recipes=scripts/benchmarks/soil_shaping
camera=(--hz 15 --camera-position 0.51 0.0 0.85)
uv run --no-sync python "$recipes/rollout_feedback.py" "$train" --flat-state "$bed" "${camera[@]}" \
  --record --output "$study/train.pt"
uv run --no-sync python "$recipes/rollout_feedback.py" "$validation" --flat-state "$bed" "${camera[@]}" \
  --record --output "$study/validation.pt"
uv run --no-sync python "$recipes/feedback_student.py" --train "$study/train.pt" \
  --validation "$study/validation.pt" --output "$study/student"
uv run --no-sync python "$recipes/rollout_feedback.py" "$heldout" --flat-state "$bed" "${camera[@]}" \
  --checkpoint "$study/student/feedback.pt" --duration 8 --output "$study/scores.npz"
```

Here `train`, `validation` and `heldout` identify independent measured workspace archives as described
below. A known initial scan is sufficient to express a signed request as an absolute target. The actor
has access to the same goal throughout the trial. Score `--hold` on the same targets as a control.

To train a feedforward student on its own visited states, run the 15 Hz aggregation experiment on those
training and validation archives. The training teacher follows the goal-specific demonstration and caps
each correction against the current joint reference. The student has the same sensor inputs at training
and play. Each round mixes the original demonstrations with the accumulated corrective examples.
The recipe ranks validation checkpoints by invalid episodes and then by final surface error.

```bash
uv run --no-sync python "$recipes/aggregate_feedback.py" --initial "$study/student/feedback.pt" \
  --train "$train" --validation "$validation" --flat-state "$bed" --output "$study/aggregate"
```

### Starting from a partially shaped bed

`contact_starts.py` replays measured routes in the height-field simulator at 15 Hz and saves frames with
positive soil reaction, a deformed bed, and work remaining. It selects up to three frames per route at
different fractions of remaining height error. Each entry holds the fine soil grid, last tool pose and
soil reaction, joint positions and velocities, servo reference, and achieved final surface. Split the source
routes before building training and held-out banks.

Supply `env.contact_reset_file=/path/to/contact-starts.npz` and `env.reset_bank_probability=0.75` to the
15 Hz height-field PPO recipe above. Use the same bank and `env.reset_bank_probability=0.0` for the
flat-start control. Both sample the same goal catalog. Episode progress starts at zero relative to the
remaining surface error at the sampled state. During rollouts the actor sees the ordinary overhead maps
and robot state. The feedforward actor starts by tracking the held position at each reset. Its weights
are trainable throughout. The PPO logger records endpoint error, success and invalid exits separately
for flat and contact starts every ten updates.

For staged success-guided sampling, use `IsaacContrib-Franka-Soil-Manipulation` with
`env.contact_reset_sgs=true` and `env.reset_bank_probability=1.0`. Set `reset_stage` per row
to 0 (approach), 1 (early contact), 2 (mid-cut), or 3 (finish), with the same number of rows
in each stage. The sampler assigns an equal share of environments to each stage, to within one
environment, and adapts selection independently within each stage using recent binary outcomes.
A uniform sampling weight keeps every valid row eligible. Report the success rate from approach
starts separately from completion rates for partially shaped beds.

Use `goal_initial_surface` to store the absolute goal reference surface alongside each target.
This keeps the requested cut and extra-excavation limits fixed as the reset surface changes.
The recorded initial error always reflects the actual reset surface. Banks without these optional
arrays continue to use a single sampling pool and build the reward reference from the reset surface.

### Cover entry into the soil

Start from measured rollout frames just above the surface, at first contact, and during the
first part of the cut. The collector varies the approach position, tool orientation, descent,
and correlated joint motion. Each row retains the synchronized joint and soil state,
the source route, and the control index. The sparse reward and the four SGS stages use the
same task configuration.

```bash
uv run --no-sync python scripts/benchmarks/soil_shaping/collect_hindsight.py \
  --flat-state "$bed" --split train --count 16384 --batch 1024 \
  --stage-checkpoints 2 --entry-coverage --observation-stride 21 \
  --output routes.npz --contact-output candidates.npz
uv run --no-sync python scripts/benchmarks/soil_shaping/qualify_hindsight.py \
  candidates.npz routes.npz train-bank.npz --flat-state "$bed" --recheck --max-column-height 0.25
```

The qualifier replays the remaining source controls, a hold, and a vertical lift over the
training horizon. It retains rows that succeed with the source controls and fail under both
alternatives. Rechecking in shuffled trays accounts for small replica-dependent differences.
The column-height limit removes isolated height-field spikes from the shallow bed.
Rows are balanced across stages and drawn across clearance and cut-progress bins within each
stage. For checkpoint comparison, reuse a fixed held-out approach panel and pass
`--observe-episode-time` to `evaluate_hindsight.py` for actors trained with the countdown.

### Learn a short forward stroke from achieved surfaces

On the same settled 6 mm, two-particles-per-voxel-edge snapshot, the warm-start experiment generates 256 physical strokes in the height-field model. Strokes start within 5 mm of the tool, turn up to 21.6° from forward, and travel 3.2–7.3 cm at depths of 6–16 mm. The demonstrator uses resolved-rate IK. The student receives the resulting surface as its goal. It learns seven joint references from the goal and episode phase, with joint tracking feedback in the native SAC actor. This tests a flat-bed motion primitive. The separate fork/corner evaluation tests transfer beyond the demonstrated family.

```bash
bed=datasets/franka_soil_shape/flat_6mm_2ppc.npz
warm=logs/franka_soil_forward
uv run --no-sync python scripts/benchmarks/soil_shaping/warm_start.py \
  --flat-state "$bed" --num-envs 256 --updates 10000 --seed 42 --output "$warm"
uv run --no-sync python scripts/benchmarks/soil_shaping/warm_start.py \
  --flat-state "$bed" --checkpoint "$warm/model_0.pt" --targets "$warm/heldout_surfaces.npz" \
  --output "$warm/frozen"
uv run --no-sync isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-SandShape-HeightField \
  --num_envs 256 --seed 42 --viz none --checkpoint "$warm/model_0.pt" --no-resume_optimizer_state \
  "env.flat_state_file=$bed" "env.training_goals_file=$warm/training_goals.npz" agent.algorithm.actor_learning_rate=1e-7
```

The first 192 design points supply the training-only displacement bank. The remaining 64 supply the frozen target maps. Each validation saves the initial, requested and terminal heights and physical metrics for each policy, shuffled-goal, zero-action and repeat-demonstrator rollout. The training and evaluation splits use disjoint case IDs. Freshly generated checkpoints include a fresh critic and initialize stochastic joint-action standard deviation to 0.08. In the release, `model_0.pt` is the frozen evaluation actor and `model_sac_init.pt` is the SAC initializer. Their deterministic outputs are identical. Use the latter as `--checkpoint` when continuing from the published weights. [Forward-stroke policy and evaluation assets](https://github.com/maxkra15/IsaacLab/releases/tag/franka-soil-forward-primitive-v1)

The frozen actor reached the physical success criterion on 63/64 withheld forward strokes, compared with 6/64 under shuffled goals and 0/64 with zero actions. Repeating the supervised fit from scratch yielded 59/64. On the original held-out fork/corner target maps the frozen actor scored 0/64. After 64 SAC iterations on the 50:50 mixture, the lower actor learning rate in the command above retained 64/64 forward strokes. A matched continuation at `1e-6` retained 0/64.


### Compare left and right bends at identical endpoints

Pass `--curves --num-envs 640 --updates 18000` to the same warm-start command to generate 512 training strokes and 64 withheld pairs. Training includes 192 curves of each sign and 128 straight strokes. The two members of each withheld pair share their start, end, depth, heading and curvature magnitude. The measured midpoint lies on opposite sides of the chord joining the measured stroke endpoints. The frozen-target evaluator scores both the requested surface and the opposite bend when complete adjacent pairs are supplied.

The curve-trained actor completed 128/128 held-out bends in the height-field model. The forward-only actor completed 2/128 on the identical targets, and giving the curve-trained actor the opposite bend completed 0/128. It retained 64/64 original straight strokes and scored 0/64 on procedural forks and corners. The curved checkpoint includes stochastic SAC initialization with standard deviation 0.08. [Signed-curve checkpoint, training bank and held-out pairs](https://github.com/maxkra15/IsaacLab/releases/tag/franka-soil-curved-primitive-v1)

### Train from achieved native MPM surfaces

The native MPM benchmark uses eight independent four-tray collectors and the same dense settled bed. The learner fits seven joint references from 128 physically recorded native training strokes. Sixteen withheld native surfaces form eight matched pairs with opposite bends. The evaluation replays both the native-trained and height-field-trained actors in streaming MPM against the same target maps. The release includes the raw demonstration shards, measured targets, joint labels and standalone commands for collection, fitting and paired evaluation. [Native MPM training recipe and checkpoints](https://github.com/maxkra15/IsaacLab/releases/tag/franka-soil-native-mpm-curves-v1)

### Learn two-pass goals and transfer to streaming MPM

The rounded tool makes two contacts with one continuous bed. Training labels come from
joint traces and measured final surfaces. The policy receives the target through
the usual height-map observation and commands all seven joints. A measured intermediate
surface is used only to define the two scoring regions. On these targets success
requires a 55% error reduction across the bed and in each region, with a clear tool
and settled soil. The additional fields are optional for existing training banks.

From the repository root, set `bed` to the dense settled snapshot and `study` to an output directory.

```bash
recipes=scripts/benchmarks/soil_shaping
uv run --no-sync python "$recipes/train_composed.py" --flat-state "$bed" --output "$study/height"
uv run --no-sync python "$recipes/train_composed.py" --flat-state "$bed" \
  --dataset "$study/height/training_surfaces.npz" --anneal --updates 96000 --output "$study/selected"
uv run --no-sync python "$recipes/score_composed.py" --flat-state "$bed" \
  --targets "$study/height/heldout_surfaces.npz" --checkpoint "$study/selected/model_0.pt" --output "$study/evaluation"
```

Use the independent validation partition to choose a checkpoint before scoring test goals.
The first design covers two elbows and a fork. The wider design varies both contact
locations and excludes nearly parallel strokes. For that experiment, run `collect_wide.py`
with the initial training partition and fit either the joint-reference model or the
auxiliary-landmark model in `fit_waypoints.py`. Landmark labels are used during training.
At playback the actor reconstructs the requested absolute surface from the measured
height and signed residual, then uses it with episode phase to predict joint references.

For the wider native adaptation, place the 7,680-example height-field checkpoint
(`height-wide-7680.pt`) and the two native demonstration archives in `$study`.
The fitter reads the elbow/fork and wider collections together. It uses case-ID
blocks 0 and 4 for training and blocks 1 and 5 for validation (block size 100,000).
The reported fit used the CPU with 12,000 updates, selecting the lowest validation
loss. CUDA graph capture is available with `--device cuda:0`.

```bash
mkdir -p "$study/composed" "$study/wide"
tar -xf "$study/native-composed-demonstrations.tar" -C "$study/composed"
tar -xf "$study/native-wide-demonstrations.tar" -C "$study/wide"
uv run --no-sync python "$recipes/fit_landmark_transfer.py" --device cpu \
  --checkpoint "$study/height-wide-7680.pt" \
  --shards "$study"/composed/shard-*/*.npz "$study"/wide/shard-*/*.npz --output "$study/native-wide"
```

To replay the same four held-out oblique goals with the original and adapted actors,
set `targets` to the wide **native MPM** `heldout_surfaces.npz` and use the same dense
snapshot (`$bed`) in both commands. The native scorer uses 160,000 particle slots, a
66,000-particle tool footprint, sparse-grid reserves of 32,768/2,048/64/32 and 32,768
rigid contact nodes per tray. An episode uses seven incremental joint-position actions.
The shuffled control permutes goals within each batch of four.

```bash
targets="$study/targets/wide/heldout_surfaces.npz"
ids=(600000 600001 600002 600003)
uv run --no-sync python "$recipes/score_composed.py" --model MPM --flat-state "$bed" \
  --targets "$targets" --case-ids "${ids[@]}" --checkpoint "$study/height-wide-7680.pt" \
  --conditions policy --output "$study/zero-shot"
uv run --no-sync python "$recipes/score_composed.py" --model MPM --flat-state "$bed" \
  --targets "$targets" --case-ids "${ids[@]}" --checkpoint "$study/native-wide/native.pt" \
  --conditions policy shuffled zero teacher --output "$study/adapted"
```

For the parallel panel, use the native wide `parallel_surfaces.npz` and IDs beginning
at 700000. For the original elbows/forks, run `fit_transfer.py` with `height-composed.pt`
and only the composed shards, then evaluate against the composed `heldout_surfaces.npz`
with IDs beginning at 200000. The scorer reads both pretrained and online SAC actor
dimensions directly from checkpoint weights.

The separate four-contact benchmark gives an interpolation controller one final
height map spanning two sides of the tray. It processes the sides in order and
interpolates measured two-contact joint trajectories from a train-only library.
The arm and soil remain in their physical state across the goal switch. The
`wrong-second` and `hold-second` conditions use the same final targets.

```bash
uv run --no-sync python "$recipes/sequence.py" --flat-state "$bed" --separated --fresh \
  --cases 48 --case-offset 300 --library "$study/four-contact-library.npz" --output "$study/four-contact"
```

The neural four-contact policy predicts both seven-joint trajectories from the initial
and desired final surfaces. It uses one continuous bed for 476 control steps.
The demonstrations make two contacts on each side in a fixed order. At inference
the policy uses the full goal map and joint-position control.

```bash
uv run --no-sync python "$recipes/four_contact.py" collect --split train --flat-state "$bed" \
  --cases 8192 --batch-size 256 --output "$study/four-train"
uv run --no-sync python "$recipes/four_contact.py" fit --dataset "$study/four-train/four-contact-train.npz" \
  --updates 80000 --output "$study/four-fit"
uv run --no-sync python "$recipes/four_contact.py" evaluate --split validation --flat-state "$bed" \
  --cases 64 --offset 91 --checkpoint "$study/four-fit"/four-*.pt --output "$study/four-validation"
```

Rank checkpoints by full completions, then second-half and first-half completions.
Choose the earliest checkpoint on an exact tie. For
the held-out replay, set `--split heldout --cases 64 --offset 900` and pass only
the selected checkpoint. For MPM transfer, use `collect --model MPM --batch-size 4`
with disjoint `--split train` and `--split validation` offsets across workers. Use
the same indices for the paired height-field training trajectories. Point
`fit_four_contact_transfer.py --native-shards` to the directory containing the
worker folders named `shard-*`, and pass `--height-checkpoint`, `--height-trajectories`
and `--output`. Compare both policies in `evaluate --model MPM` on identical
held-out cases, using four trays per invocation.

The [policy release](https://github.com/maxkra15/IsaacLab/releases/tag/franka-soil-composition-v1)
provides the library and neural checkpoints. The [experiment report](https://maxkra15.github.io/reports/2026-12-06-franka-composed-soil/)
includes matched successes, failures, physical endpoint maps, and rollout videos.

### Shape off-center targets on the tabletop

The workspace planner takes a signed 28 × 32 height-change map in metres, measured relative to the initial bed, and
predicts 216 seven-joint position references at 30 Hz. It encodes both the location and the local shape of the
requested cut and deposit. The height-field environment applies the references using its usual joint-position
increments and stops on the registered surface, clearance and settling criteria.

From the repository root, set `bed` to the measured flat snapshot and `data` to the directory containing the
workspace demonstration shards. Each shard stores batched `flat`, `goal`, `joints` and `valid` arrays, the
original `case_id`, its Sobol `draw_seed` and `flat_state_sha256`. The fitter selects its checkpoint by validation
joint-reference error. Train and validation shards must use distinct (seed, case ID) pairs.

```bash
recipe=scripts/benchmarks/soil_shaping/workspace_policy.py
fit=logs/franka_workspace_fit
uv run --no-sync python "$recipe" fit --flat-state "$bed" --train "$data"/train-*.npz "$data"/mapped_train-*.npz \
  --validation "$data"/validation-*.npz "$data"/mapped_validation-*.npz --output "$fit"
uv run --no-sync python "$recipe" play --flat-state "$bed" --checkpoint "$fit/workspace-model.pt" \
  --targets "$data/mapped_test-00000.npz" --goal-key goal --initial-key flat --first-key first --output "$fit/replay"
```

For a custom request, save signed height changes as a float32 NPZ array named `delta`, shaped `(batch, 28, 32)`,
and omit the three map-key options. A measured first-pass map enables the two-pass criterion. Playback writes the
initial, requested and final surfaces, success and control count for each target to `policy.npz`.
