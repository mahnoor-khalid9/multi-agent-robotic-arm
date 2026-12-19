# assets/

| Folder | Content | In git |
|---|---|---|
| `vt6l/` | Epson VT6L arm: URDF (kinematics, limits; sources in its header) and USD for Isaac Sim | yes |
| `robotiq_2f85/` | Robotiq 2F-85 gripper USD (CC BY 4.0, `LICENSE`) | yes |
| `instruments/` | 3D-COSI surgical instrument scans as USD plus measured sizes and colliders (CC BY 4.0), for `scrub_nurse` | yes |
| `snack_kitchen/` | wrapper USDs and manifests for the kitchen props; the geometry they reference is fetched into `data/assets/` | yes |
| `rlbench/` | `manifest.json` (every RLBench model's size and world origin) and `SHA256SUMS` | yes |
| `rlbench/<task>/` | RLBench's visual meshes (USD, npy, png) for the rlb_* scenes | **no** (licence) |

## The RLBench meshes

RLBench's licence does not allow us to redistribute its meshes. Two ways to get them:

1. **Export them yourself** from an RLBench installation (RLBench, PyRep and CoppeliaSim, under RLBench's licence):
   ```bash
   python scripts/export_rlbench_meshes.py dump        # in the RLBench environment; RLBENCH_TTM=<task_ttms dir> to override
   .venv/bin/python scripts/export_rlbench_meshes.py usd
   cd assets/rlbench && sha256sum -c SHA256SUMS        # compare with the meshes the results were made with
   ```
   The export was not repeated for this release, so whether it reproduces the checksums exactly is not checked.
2. **From the authors**, for collaborators covered by RLBench's licence: unpack the archive in the repository root and
   run the `sha256sum -c` line above.

Without them the rlb_* scenes cannot load their visual meshes; the other scenes (`snack_kitchen`, `scrub_nurse`,
`workcell`, `laboratory`) do not need them.
