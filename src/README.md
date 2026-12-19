# src/: the library

Put on `PYTHONPATH` as `src` (launch.sh does). The robot layer (`robot/`) wraps it; `robot/library_hooks.py` lists
every behaviour it changes.

| Package | Content |
|---|---|
| `perception/` | detectors (`detector.py` YOLO, `fusion.py` YOLO + Gemma + Grounding DINO + SAM 2.1), depth geometry (`geometry.py`), world model, viewpoints |
| `control/` | kinematics (from `assets/vt6l/vt6l.urdf`), collision checks, the measured-depth collision world (`scene_obstacles.py`), motion and skills |
| `safety/` | joint-limit and speed checks |
| `execution/` | the ROS 2 executor that sends planned trajectories |
| `sim/` | the simulator process (`run_scenario.py`, run in `.venv`), scene building, ROS 2 bridge |
| `scenarios/` | the scene library: `generate(name, difficulty, seed)`, RLBench-adapted scenes, success rules, self-checks |
| `agent/` | session settings, Gemma wrapper, event log, dashboard, tool layer used by the robot |
| `vlm/` | Gemma loading and generation settings (values from `settings.py`) |
| `config/` | perception, model and layout constants |
| `evaluation/` | evaluation-only fixtures (initial object poses for test sets) |
