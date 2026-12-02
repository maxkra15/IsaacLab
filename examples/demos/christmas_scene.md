# Christmas village

The village is a single-world Isaac Lab demo. Policy-driven Microducks tow a
sleigh, ride a powered train, and walk to the fireplace. Use the village to see
how to compose assets, control rigid bodies, and couple a deformable material.
Use an independently resettable task to train the walking policy.

## Play the village

Start with the rigid snow floor and the lower-cost preview. The preview uses a
960 × 600 RTX viewport. The `--realtime` flag selects a workload preset, and
actual playback speed depends on the scene and hardware.

From the repository root, install the RTX extra with `uv sync --extra ovrtx`.
The first launch downloads robot assets and the pinned MicroDuck policies.
See [asset and policy provenance](christmas_scene_assets.md).

```bash
uv run --no-sync python examples/demos/christmas_scene.py \
  --sequence parade --continuous_story --realtime \
  --snow_mode rigid --snow_look powder --lighting christmas_evening \
  --visualizer newton_rtx
```

Use `--headless --visualizer none --max_steps 400` in place of
`--visualizer newton_rtx` for a bounded physics-only run. Add
`--capture_dir PATH` to save a rollout and PNG frames
from an active visualizer. `--capture_interval 8` samples every 40 ms of
simulation time. `--stop_when_seated` stops the continuous story after both
riders have settled on the hearth rug.

### Enable physical snow

For the same scene with deformable snow, select `--snow_mode mpm`. The
preview preset localizes snow particles to the tow lane, plough drifts, and
toboggan finish. The powder-colored backdrop provides the rest of the
landscape. `--snow_surface` enables an RTX reconstruction of the ground
surface. The railway keeps visible particle clumps.

On the pinned dependencies, add `--mpm_mode full --mpm_solver gauss-seidel`
to the MPM command to select the full-particle reference. This small headless
example exercises the same setup and was smoke-tested on the pinned stack.

```bash
uv run --no-sync python examples/demos/christmas_scene.py \
  --sequence winter --no_festival --snow_mode mpm \
  --mpm_mode full --mpm_solver gauss-seidel --mpm_iterations 35 \
  --no_snowfall --grains_per_particle 0 --headless --visualizer none --max_steps 12
```

The optimized combination of patch sleeping, working sets, and the
Gauss–Seidel SoA stress solve requires matching experimental Newton and Warp
builds. The following example selects a local source runtime after you set
`CHRISTMAS_RUNTIME` to its directory.

```bash
export PYTHONPATH="$CHRISTMAS_RUNTIME/solver:$CHRISTMAS_RUNTIME/warp:$CHRISTMAS_RUNTIME/deps${PYTHONPATH:+:$PYTHONPATH}"
```

`solver` contains the experimental Newton source, `warp` contains matching
Warp source and its compiled CUDA library, and `deps` contains the matching
MuJoCo packages. Use `uv run --no-sync` with these source paths so the pinned
environment remains available. The demo checks for the native activity API
before launch.

See the native
[rigid–MPM coupling example](../mpm/newton_mpm_twoway_coupling.py) for a
small scene that teaches the same solver composition.

The offline take used a 2 cm grid, 100 MPM iterations, two coupling exchanges
per physics tick, and 64 particles per cell in the railway drifts. The powder
surface used one passive render grain per physical particle. These settings
retain the full snow inventory and simulate disturbed regions through the
activity patches.

This command writes lossless PNGs with the default 64-sample promo quality.
The streamed video used an 8-sample override and a separate encoder.

```bash
uv run --no-sync python examples/demos/christmas_scene.py \
  --sequence parade --continuous_story --stop_when_seated \
  --headless --visualizer newton_rtx --camera festival \
  --snow_mode mpm --mpm_mode patches --voxel_size 0.02 --contact_margin 0.004 \
  --render_quality promo --snow_surface --snow_look powder \
  --snow_clump_style powder --grains_per_particle 1 --lighting christmas_evening \
  --snow_ppc 64 --train_snow_dilatancy 0.2 --coupling_substeps 2 \
  --mpm_iterations 100 --mpm_grid_cells 131072 --mpm_grid_leaves 8192 \
  --no_snowfall --no_snowballs --capture_interval 8 --capture_dir PATH
```

## How the pieces fit

```mermaid
flowchart LR
    A["Scene config and USD assets"] --> B["InteractiveScene"]
    B --> C["MJWarp rigid bodies"]
    B --> D["Newton implicit MPM snow"]
    C <-->|"Collider state and reaction forces"| D
    E["Walking policies and choreography"] --> C
    C --> F["Camera and RTX preview"]
    D --> F
```

- [`christmas_scene.py`](christmas_scene.py) declares the scene and simulation
  configuration, launches the runtime, and owns the playback loop. Asset
  configuration describes robot and rigid-body initial state. Procedural USD
  functions author the station, cabin, scenery, and lights.
- [`_christmas_snow.py`](_christmas_snow.py) builds the solver configuration.
  The named `robots` entry owns articulated mechanics and contact. The
  optional `snow` entry owns MPM particles. Lagged collision proxies publish
  solid motion to MPM and return snow reaction forces to the rigid solver.
  Snow activity patches maintain local wake and support regions.
- [`_christmas_policies.py`](_christmas_policies.py) uses the existing MicroDuck
  task managers for observation order, joint commands, and action history.
  It validates and loads the pinned Pollen ONNX actors. Inference runs at
  50 Hz, and joint targets hold between updates of the 200 Hz physics loop.
  The native backlash actuator models run inside physics.
- [`_christmas_festival.py`](_christmas_festival.py) composes the train and
  passenger sequence. The train moves through native wheel and rail contacts.
  The riders board and disembark with learned gait and measured deck support.
  The sleigh control resolves cable loads, and the toboggan follows gravity
  to the uphill runout.
- [`_christmas_one_take.py`](_christmas_one_take.py) directs the camera from
  measured scene progress. [`_christmas_grains.py`](_christmas_grains.py)
  reconstructs and shades snow from particle state. The working train and the
  physics advance on the simulation clock. Camera, steam visuals, and snow
  reconstruction publish on the render clock. Detailed rollout snapshots
  are collected for capture or the seating stop condition.

To add a feature, first configure its physical asset in `create_config`.
Give the appropriate solver entry ownership of its rigid bodies or particles.
Specify which moving bodies need MPM proxies. Add a measured controller at
the scene boundary before `scene.write_data_to_sim()`, and exercise contact
and stability in a headless run. Add render-only scenery to the USD stage or
the view callbacks once the physical behavior is established.

## Train and reuse a policy

The maintained MicroDuck task provides a normal Isaac Lab training starting
point. A useful first check is a small batch on rigid ground.

```bash
uv run isaaclab train --task IsaacContrib-Velocity-Flat-MicroDuck \
  --rl_library rsl_rl --num_envs 16 --viz none
```

For a smoke run, use `--num_envs 4 --max_iterations 1`. This completed one
PPO iteration and wrote a checkpoint on the installed stack.

The separate [snow fine-tuning experiment](christmas_snow_finetune.py)
exercises one walking duck on a small MPM lane with PPO. It uses the same
61-input, 14-action walking actor contract and a privileged critic. Its
historical smoke run exercised updates and evaluation, with mixed results
across seeds. The adapter's reset and history handling currently support a
single world.

For a trainable snow task, make one robot and a small snow lane the scene
unit. Use the maintained
[MicroDuck velocity task](../../source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/flat_env_cfg.py)
for commands and policy terms, and the
[UR10 Particle Push task](../../source/isaaclab_tasks/isaaclab_tasks/contrib/ur10_particle_push/ur10_particle_push_env.py)
for coupled MPM configuration and masked reset patterns. Validate per-world
particle activity, plastic history, solver warmstarts, BAM delay state, and
policy history before scaling to batches. Check reward and termination
signals against the coupled contact data. The village then becomes a
playback and visualization consumer of a compatible trained actor.

## Measure performance

Compare the same simulated interval with and without a renderer, synchronize
at the timing boundaries, and record the device, timestep, particle inventory,
and render cadence. Track time per simulated tick and per displayed frame.
The useful throughput target is simulated seconds per wall second for one
playback world. A batched training throughput figure measures a different
workload. Keep RTX preview, RGB readback and encoding, and offline path
tracing identifiable in any comparison.

On an RTX PRO 6000 Blackwell, the full village preview at 960 × 600 used
188,169 MPM particles and a rigid model with 411 degrees of freedom and
3,396 MJWarp geoms. The measured towing windows covered seconds 2.2–3.2
of the same seeded rollout. The RTX view was produced offscreen without RGB
readback or encoding. Warm throughput was measured with one synchronization
at each boundary of the 2.6–3.2 s window.

| Workload | Wall time per 5 ms tick | Real-time factor |
| --- | ---: | ---: |
| Preview before cleanup | 115.1 ms | 0.0435× |
| Preview after cleanup | 114.4 ms | 0.0437× |
| Same cleaned scene with drawing disabled | 104.4 ms | 0.0479× |

In the separately timed 2.2–2.6 s window, the cleaned coupled physics call
took 104.1 ms per tick. Controls took 3.1 ms per tick. RTX took 61.1 ms per
draw, of which 11.8 ms was snow surface preparation. There is one draw every
six ticks. The preview drew about 1.46 frames per wall second. Solver
initialization took about 104 seconds outside these windows. The separate
offline take used 508,783 particles and path tracing, and took 8,386 wall
seconds to advance 178 simulated seconds including image capture.

The towing run ended with 149,440 particle evaluation lanes required out of
188,192 reserved. That is about 79% of the pool. The activity settings kept
46,701 physical particles asleep at that sample. Check the active inventory
and contact forces in each story phase before tightening the working set.

The first cleanup makes the launcher use a scene and simulation config,
limits detailed state readbacks to requested rollout sampling, and reuses
device-side joint indices for rail guidance. Playback keeps the periodic
finite-state check and native solver fault checks. The timings show that
these changes have little effect on the cost of the full solver.

A separate scratch run used guarded factorization in MJWarp's Newton solve
with the same preview. It factored smaller blocks while the Hessian was
block diagonal and retained the native full solve for cross-group terms.
The measured physics call fell to 18.2 ms per tick, and the warm preview reached 5.19
frames per wall second. This short window exercised the block path. Boarding
and later cross-actor contact still need validation before adopting the
prototype in a maintained solver.

The highest-impact simplification for teaching and training is to build a
small feature scene around one interaction. For full-village playback, start
with the collision representations of the railway and toboggan course. They
contributed about 72% of the native geoms in an earlier export. Check wheel
contact, deck support, and uphill runout before adopting a coarser collider.
Profile rigid solve and MPM costs separately when changing the collider set
or active snow capacity. Drop bodies from the native model only in presets
where they have no physical role. An actor outside the camera can still
carry a load, support a rider, or push snow. Batch training on independently
resettable lanes.

### Simplify the railway and toboggan colliders

Add `--simplified_colliders` to the continuous parade to try a smaller
collision model. The mountain railway keeps its banked box contacts, merges
nearly straight spans within tread height and lateral tolerances, and keeps
physical sleepers around the station, crossings, and powder drifts. Ballast
supports the exposed railbed elsewhere. The toboggan course merges adjacent
convex hulls along each strip and keeps the cross-section with the runner
grooves. The 110 finish hulls that support the MPM drift keep their original
geometry and braking friction. Both routes use the same visible meshes in
either mode.

The railway authors 391 fewer contact shapes and the course drops from 1,276
to 886 hulls. In isolated native MuJoCo CPU runs, the train completed the
27.16 m lap and berthed, with positive wheel-to-rail normal force in every
moving 100 ms sample. The sled came to rest 3.6 cm earlier on the same
uphill runout. These trials isolate rigid mechanical behavior. The optional
variant still needs the coupled boarding, ploughing, and sled finish gates
for use as the default playback preset.

A matched full-village RTX PRO 6000 Blackwell run used the preview MPM workload
with drawing disabled. Native MJWarp geometry dropped from 3,396 to 2,615,
while the model still had 411 rigid degrees of freedom and 188,169 particles.

| Playback window | Reference | Simplified |
| --- | ---: | ---: |
| Idle, 0.6–1.0 s | 103.9 ms/tick | 105.7 ms/tick |
| Early tow, 2.2–2.6 s | 106.4 ms/tick | 106.1 ms/tick |
| Steady tow, 2.6–3.2 s | 107.5 ms/tick | 103.5 ms/tick |

Both runs used the same native broadphase and stayed within contact capacity.
The steady window went from 0.0465× to 0.0483× real time. The timings cover
the start of the story with the train parked and the sled held. Static shape
reduction makes the contact model smaller, but the steady speed gain was
modest. Profile in-solver time before investing in more aggressive geometry
simplification. The rigid solve can benefit from smaller coupled blocks.
On the snow side, Newton queries one collider mesh per proxy body. Grouping
spatially disjoint fixed ballast sectors can reduce those queries while
keeping the sectors used for wheel contact. Check near-seam contact normals
and plough reaction forces before adopting proxy grouping.
