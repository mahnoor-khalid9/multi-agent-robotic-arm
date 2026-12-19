# scripts/

| Script | Use |
|---|---|
| `setup.sh` | install both environments, fetch assets and models, verify (`--check`: verify only) |
| `fetch_models.py` | Gemma, Grounding DINO, SAM 2.1 at pinned revisions; YOLO weights with SHA-256 check |
| `fetch_isaac_assets.py` | NVIDIA Isaac Sim 6.1 props (YCB, Shapes, mug), checked against committed sizes and hashes |
| `fetch_snack_assets.py` | the kitchen subset of NVIDIA's Residential pack, by HTTP byte ranges, SHA-256 checked |
| `export_rlbench_meshes.py` | RLBench meshes -> USD (needs an RLBench installation; see `assets/README.md`) |
| `stages_offline.py`, `replay_pickup.py` | offline replays of saved observations (no simulator) |
| `audit_collision_assets.py` | compares collision shapes with the visual meshes |
