# Christmas village assets

The demo authors the chalet, railway, sleighs, trees, decorations, and winter
sky procedurally. The visible ground and the reconstructed MPM snow share a
powder material. The normal maps in `assets/christmas_snow` give the resting
surface fine relief. The boardwalk uses the timber textures in
`assets/christmas_village`. Physical contacts use separate collision geometry.

The [branding textures](assets/christmas_branding/README.md) supply the
village signs. The signs and decorative lights live on the USD stage. The
railway and deforming snow belong to the physics scene.

The robot geometry comes from the maintained Isaac Lab asset configurations.
The MicroDuck controller downloads the Apache-2.0 walking and sitting actors
from the pinned [Pollen policy revision](https://huggingface.co/pollen-robotics/microduck-policies/tree/665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448).
The [policy loader](_christmas_policies.py) checks their SHA-256 hashes and
inference against the original ONNX graph. The optional
[G1 snow example](christmas_g1_snow.py) uses the maintained Newton G1 task and
its published walking policy. The optional `--light_decorator_asset` input
accepts a locally supplied G1 animation for the porch.

See the [village guide](christmas_scene.md) for playback, recording, and
physics configuration.
