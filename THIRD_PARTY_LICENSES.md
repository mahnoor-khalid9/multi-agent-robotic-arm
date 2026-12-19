# Third-party components and their licences

Audit of 2026-12-19. "Committed" means the files are in this repository; "fetched" means a script in `scripts/`
downloads them from the owner's server; "installed" means the user installs them. Checked = the licence text or the
owner's declaration was read; not checked = taken from general knowledge, confirm before publishing.

| Component | Where | Licence | Status | Checked |
|---|---|---|---|---|
| Robotiq 2F-85 gripper USD | `assets/robotiq_2f85/` (committed) | CC BY 4.0 (`assets/robotiq_2f85/LICENSE`, `materials/LICENSE`) | redistributable with attribution | yes |
| Epson VT6L model | `assets/vt6l/` (committed) | our own URDF/USD, simplified shapes sized from Epson's public manual (source in `vt6l.urdf`) | ours | yes (no Epson CAD used) |
| Surgical instruments | `assets/instruments/` (committed) | 3D-COSI (Luijten et al., Sci. Data 2023, doi:10.5281/zenodo.10091715), CC BY 4.0 | redistributable with attribution | declared in `src/scenarios/assets.py`; dataset page not re-read |
| Snack-kitchen wrappers | `assets/snack_kitchen/*.json`, `models/*.usd` (committed) | ours: transforms and references only; the referenced NVIDIA geometry is fetched | ours | yes |
| NVIDIA Residential pack (subset) | `data/assets/nvidia_residential/` (fetched) | NVIDIA Omniverse licence (`assets/snack_kitchen/NVIDIA-LICENSE.txt`, `PACKAGE-LICENSES/` in the download) | not committed | yes (pointer text) |
| Isaac Sim 6.1 props (YCB, Shapes, Mugs) | `data/assets/isaac_6.1/` (fetched) | NVIDIA Isaac Sim asset terms; the YCB scans are commonly cited as CC BY 4.0 | not committed | not checked (no licence file on the server) |
| NVIDIA Isaac for Healthcare OR scene | streamed by URL in `scrub_nurse` | NVIDIA terms | not committed | not checked |
| RLBench meshes | `assets/rlbench/<task>/` (not committed) | RLBench licence, Imperial College: non-commercial research; copying, transfer and sub-licensing need written permission | **not redistributable**; `manifest.json` (sizes) and `SHA256SUMS` are committed | yes (vendored `LICENSE` read) |
| Gemma 4 E4B-it | `models/` (fetched) | `apache-2.0` with Google's Gemma 4 licence link (model card) | not committed | model card header only |
| Grounding DINO base | HF cache (fetched) | Apache-2.0 | not committed | not checked (no licence line in the card header) |
| SAM 2.1 hiera-tiny | HF cache (fetched) | Apache-2.0 (model card) | not committed | yes |
| YOLO11s-seg fine-tune (`weights/yolo11s_seg_r1.pt`) | not committed | Ultralytics YOLO is AGPL-3.0; weights trained from it are commonly treated as AGPL-3.0 unless an Ultralytics Enterprise licence applies | **decide before release** | package metadata read |
| Ultralytics (package) | `.venv-seg` (installed) | AGPL-3.0 | installed by the user | yes |
| Isaac Sim 6.1.0.0 | `.venv` (installed from pypi.nvidia.com) | NVIDIA Isaac Sim licence (EULA) | installed by the user; `launch.sh` sets `OMNI_KIT_ACCEPT_EULA=YES` | not re-read |
| PyTorch, transformers, other Python packages | both environments | their own licences (mostly BSD, MIT, Apache-2.0) | installed by the user | not checked one by one |
| ROS 2 Jazzy | `/opt/ros/jazzy` | Apache-2.0 and others | installed by the user | not checked |

## Open decisions before publishing

1. **Repository licence.** None is chosen. The code imports Ultralytics (AGPL-3.0). Choosing AGPL-3.0 for this repository
   is the simplest compatible choice; a permissive licence needs advice on the Ultralytics dependency.
2. **YOLO weights.** Publishing `yolo11s_seg_r1.pt` (for example as a GitHub release asset) likely puts it under AGPL-3.0.
   The training renders came from our own scenes; the training data and procedure are not in this repository.
3. **RLBench meshes.** Six rlb_* scenes look like RLBench only with these meshes. Either ask Imperial College for
   permission to redistribute them, or ship only the exporter (`scripts/export_rlbench_meshes.py`) and the checksums.
4. **Isaac Sim EULA.** `launch.sh` accepts NVIDIA's EULA non-interactively. The README tells users that running it means
   they accept it.
