# Multi-agent language-guided pick and place with a simulated Epson VT6L arm

A team of language-model agents controls **one** simulated 6-DOF arm (Epson VT6L with a Robotiq 2F-85 gripper) in
NVIDIA Isaac Sim 6.1. A user types a request ("put the steak on the table"). A master agent plans; perception,
manipulation and verification workers act through a deterministic robot layer that measures the scene from RGB-D
cameras and plans collision-checked motions. Every agent is the same local model, Gemma 4 E4B-it (4-bit), with its
own role prompt. The system records every model call, token, robot action and conversation line for reliability
analysis.

Status: research code. It runs one simulator on one GPU. See [Limitations](#limitations) before relying on a result.
Lineage and change history: [docs/provenance.md](docs/provenance.md). Licences: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Contents

- [Requirements](#requirements) · [Installation](#installation) · [Quick start](#quick-start)
- [Architecture](#architecture) · [Agent communication](#agent-communication) · [Perception](#perception) · [Manipulation](#manipulation)
- [Interactive execution](#interactive-execution) · [Scenarios](#scenarios) · [Benchmarking](#benchmarking) · [Reading the results](#reading-the-results)
- [Configuration](#configuration) · [Tests](#tests) · [Limitations](#limitations) · [Repository layout](#repository-layout)

## Requirements

Validated on one machine (2026-12-19). Other configurations are not tested.

| | Validated | Notes |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS, x86_64 | ROS 2 Jazzy's platform |
| GPU | NVIDIA RTX 4000 Ada Laptop, 12 GB | Isaac Sim and all models share it. 12 GB is the minimum that worked (Gemma 4-bit, SAM 2.1 tiny) |
| Driver | 595.112.07 (CUDA 13 capable) | no CUDA toolkit needed: the CUDA runtime comes with the Python wheels (PyTorch cu130) |
| RAM / disk | 62 GB on the validated machine (minimum not measured) / about 50 GB | environments about 31 GB, Gemma 15 GB, assets 0.4 GB |
| Python | 3.12 (installed by uv) | two environments, see below |
| ROS 2 | Jazzy in `/opt/ros/jazzy` (`ros-jazzy-desktop`) | the simulator and the agents talk over ROS 2 (`ROS_DOMAIN_ID` 42) |
| System Python | `python3-opencv` (apt) | only for the optional live screen (`screen.py`) |
| Tools | [uv](https://docs.astral.sh/uv/) 0.12+, git | |
| Accounts | Hugging Face login with access to `google/gemma-4-E4B-it` | accept the Gemma terms on the model page first |

Two Python environments, because Isaac Sim pins packages the perception stack cannot share:

- `.venv`: Isaac Sim 6.1.0.0 (pip build from `pypi.nvidia.com`), PyTorch 2.11.0. Runs the simulator process.
- `.venv-seg`: Gemma, YOLO, Grounding DINO, SAM 2.1 (transformers 5.19.0, ultralytics 8.4.177, PyTorch 2.11.0+cu130,
  bitsandbytes 0.50.2) and pytest. Runs the agents and the robot layer.

Exact versions: `requirements/sim.txt` and `requirements/agent.txt` (frozen from the validated environments).

## Installation

Step-by-step guide for a workstation or a cloud GPU instance, with checks and troubleshooting: [docs/setup.md](docs/setup.md).

```bash
git clone <this repository> vt6l-agents && cd vt6l-agents
.venv-seg/bin/hf auth login           # after the agent environment exists; or run setup once, log in, run it again
bash scripts/setup.sh --yolo-from <path or https URL of yolo11s_seg_r1.pt>
bash scripts/setup.sh --check         # verify everything, offline
```

`scripts/setup.sh` does, in order (each step is safe to repeat):

1. creates `.venv` and `.venv-seg` with uv and installs the frozen package sets (`uv pip sync`);
2. downloads the NVIDIA props the scenes use into `data/assets/` (`scripts/fetch_isaac_assets.py`: 54 files from NVIDIA's
   Isaac Sim 6.1 asset server, checked against the committed size and MD5/SHA-256; `scripts/fetch_snack_assets.py`: 70
   files, about 122 MB, read by HTTP byte ranges from NVIDIA's 22.9 GB Residential pack, checked by SHA-256);
3. downloads the models at the revisions pinned in `settings.py` (`scripts/fetch_models.py`): Gemma into `models/`,
   Grounding DINO and SAM 2.1 into the Hugging Face cache; installs the YOLO weights into `weights/` after checking
   their SHA-256.

Two artifacts are not downloadable from a public source yet:

- **YOLO weights** `weights/yolo11s_seg_r1.pt` (20.5 MB, SHA-256 `a5e6767f…e79e2`, our YOLO11s-seg fine-tune). They will be
  published as a release asset of this repository once the licence question in `THIRD_PARTY_LICENSES.md` is settled;
  until then the authors provide the file. Pass it with `--yolo-from`.
- **RLBench meshes** for the rlb_* scenes: not redistributable. See [assets/README.md](assets/README.md).

## Quick start

```bash
./launch.sh                                    # Isaac Sim window + live screen; type a request at the prompt
HEADLESS=1 SCREEN=0 ./launch.sh --scenario rlb_meat_off_grill --difficulty medium --seed 42 --out out/try1
```

Start-up takes about 2 to 3 minutes: the models load, Isaac Sim starts in its own process, and the perception agent
names every object it measures. Then type a request. An empty line quits. **Running `launch.sh` accepts the NVIDIA Isaac
Sim EULA** (it sets `OMNI_KIT_ACCEPT_EULA=YES`).

## Architecture

```
 user ──> run.py ──> team/supervisor.py ──────────────────────────────────────────┐
                        │ one request: master turns within fixed budgets          │
                        ▼                                                         │
           team/master.py  ──"to perception / manipulation / verification / user"─┤
                        │                                                         │
      ┌─────────────────┼──────────────────────┬──────────────────────┐           │
      ▼                 ▼                      ▼                      ▼           │
 team/perception   team/manipulation    team/verification      the user          │
 (names, answers)  (move / pick / report) (blind description)  (questions)        │
      │                 │                      │                                  │
      └────────── team/team.py: shared conversation, pictures, Team.ask (Gemma) ──┘
                        │
                        ▼  robot/robot.py  (deterministic: nothing is decided here)
        seeing.Eyes (measure)   placing.Placer (plan)   moving.Arm (execute)   evidence (measured check)
                        │
                        ▼  src/ (library: perception, geometry, collision, motion, safety, scenes)
                 ROS 2 bridge ──> Isaac Sim process (src/sim/run_scenario.py, .venv)
```

- **Agents (`team/`).** Plain Python, no agent framework. One Gemma instance serves every role; `Team.ask` makes one
  call with that role's prompt (`team/prompts.py`). `team/parse.py` accepts only the fixed answer forms the prompts
  ask for and interprets no language.
- **Supervisor (`team/supervisor.py`).** Runs one request from the first master turn to done or stop, and enforces
  structural budgets only: at most 20 master turns, 3 questions to the user, and the same problem (same action, object
  and kind of outcome) at most 3 times. Returns COMPLETED (the master said done), STOPPED (it stopped before anything
  moved) or FAILED (it stopped after the arm moved).
- **Robot (`robot/`).** Measures, plans, executes and reports facts; every action returns an `Outcome`
  (`robot/outcome.py`). It makes no task decisions. `robot/library_hooks.py` lists every change it makes to the
  library's behaviour.
- **Library (`src/`).** Perception models and depth geometry, the collision world, kinematics and motion planning,
  joint-limit safety, the ROS 2 executor, the simulator process and the scene library.
- **Recording (`recording/`).** Passive: every Gemma call and generated token (probability, entropy), every action,
  message and check goes to `events.jsonl` and CSV tables. Recording errors never stop a mission.

## Agent communication

All agents share one plain-language conversation (`team/conversation.py`): every line is
`speaker -> addressee: text`. Each prompt shows the table picture, the measured objects, the conversation and the
**robot record** (what the robot measured and reported in this request), so agents see the robot's evidence next to
the talk. Earlier requests appear only as short labelled summaries.

| Agent | Writes | Sees |
|---|---|---|
| master | exactly one of `to perception: …`, `to manipulation: …` (or `(best effort)`), `to verification: …`, `to user: …`, `done: …`, `stop: …` | everything |
| perception | names for newly measured objects; answers about the table | pictures, measured objects, its question |
| manipulation | `move: A -> B`, `move: A -> table by B`, `move: A -> table`, `pick: A`, `report: …`; then a box around the chosen spot in a close-up | the master's message, pictures, robot record |
| verification | a description of what stands where | **only the user's lines**, a fresh picture and close-ups, not what the team believes |

Verification is blind by design. After every release the robot also adds a measured placement check
(`robot/evidence.py`: contained, on the right support height, or not measurable). A request completes when the master
says done, or when the master asks for a re-check after a look in which the measured check and the verifier agreed on
every object. The first bare `pick: X` in a message is held back until the destination is resolved.

## Perception

`PERCEPTION=fusion` (default, `settings.py`) runs `src/perception/fusion.py` on the table camera's RGB-D frame:

1. **YOLO11s-seg** (our fine-tune): class-agnostic instance masks.
2. **Gemma inventory:** Gemma lists the object names it sees.
3. **Grounding DINO base:** boxes for those names; **SAM 2.1 hiera-tiny** outlines each box.
4. **SAM 2.1 grid:** class-agnostic outlines from a point grid, with overlap cleanup.
5. **Fusion:** YOLO instances first, then DINO-labelled outlines YOLO missed, then SAM-only outlines (kept internal
   until confirmed).

Each mask is measured in 3-D from depth (`src/perception/geometry.py`): footprint, height, support, and whether an
object is hollow, seen-through (a net or wire basket) or elevated (a hoop). The scene estimator
(`robot/scene_estimator.py`) keeps object identities across pictures; the perception agent names new objects.
`PERCEPTION=yolo` uses YOLO alone (the study-v1 detector). The wrist camera supplies close-ups for choosing spots and
for verification.

## Manipulation

The manipulation agent chooses the action and, for a move, the exact spot: it describes the spot and draws a box in a
close-up of the destination. The robot (`robot/placing.py`) then:

- **grasps:** top-down candidates first, then a centred body grasp when every candidate fails at the object itself;
- **places:** turns the pixel into a place on the destination or the table and plans the complete collision-checked
  transfer (grasp, lift, carry, lower, release, retreat) against a collision world carved from measured depth
  (`src/control/scene_obstacles.py`), with stage-specific contact allowances;
- **into containers:** tries insertion first, then a controlled release above the opening (drop at most 0.15 m),
  keeping a 10 mm wall gap;
- **executes** with guarded moves that stop at contact (`robot/moving.py`), then returns HOME so the next picture is
  clear, and reports an `Outcome`.

The arm speeds and grip settings are in `settings.py`; the joint-limit check (`src/safety/`) rejects any faster motion.

## Interactive execution

```bash
./launch.sh [--scenario S] [--difficulty easy|medium|hard] [--seed N] [--out out/NAME] [--truth]
```

- Type a request at `>`. When the master asks you something, your next line is the answer.
- `--instructions FILE.json` runs a list `[{"request": "...", "answers": ["..."]}]` instead of reading the keyboard.
- `--truth` logs the simulator's true object poses after each request, **for evaluation only**; agents never read them.
- `--out` is the run folder (default `out/runs/<date>/run_<time>`). The live screen reads `out/live`.
- `HEADLESS=1` hides the Isaac Sim window; `SCREEN=0` skips the live screen. `VLM_*` and `PERCEPTION` environment
  variables override `settings.py` for one run, e.g. `VLM_THINKING=0 ./launch.sh`.
- Only one simulator can run at a time; `launch.sh` refuses to start a second one.

## Scenarios

List them: `PYTHONPATH=src .venv-seg/bin/python -c "import scenarios; print(scenarios.available())"`.
Library scenes are procedural: `--difficulty` and `--seed` give a deterministic layout.

| Scene | Content |
|---|---|
| `snack_kitchen` (default) | YCB groceries, a mug, trays and kitchen props (the ECE 620 study scene: easy, seed 42) |
| `rlb_<task>` (10 tasks) | tasks adapted from RLBench, at RLBench's real object sizes (table below) |
| `rlb_basketball_in_hoop_v3`, `rlb_put_shoes_in_box_v4` | earlier/alternative versions kept for comparison |
| `scrub_nurse`, `workcell`, `laboratory` | surgical instruments; generic work cells |

| Task | Medium = RLBench set-up | easy / medium / hard | Main adaptation |
|---|---|---|---|
| put_rubbish_in_bin | paper ball, 2 tomatoes, bin | 1 / 2 / 2 tomatoes, tighter spacing | tomatoes must not move (added) |
| stack_blocks | 4 target + 2 + 2 other blocks, green square | stack 2 / 3 / 4; hard turns blocks | stack height checked (added) |
| put_knife_on_chopping_board | knife standing in a block, board | knife flat / in block / in block turned | easy is not in RLBench |
| basketball_in_hoop | ball, hoop with net | ring 0.24 / 0.32 / 0.32 m + yellow ball | ball placed into the net, not thrown |
| empty_container | 3 shapes in a large box, 2 small boxes | 1 / 2 / 3 shapes | procedural shapes |
| meat_off_grill | steak and chicken on a grill | 1 / 2 / 2 meats turned | any table spot off the grill counts |
| close_jar | lid, target jar, other jar | 1 jar / 2 jars / 2 close colours | lid placed, not screwed |
| stack_cups | 3 cups | 2 / 3 / 3 closer cups | straight cups of 3 sizes, not tapered |
| put_shoes_in_box | 2 shoes, box | 1 / 2 / 2 turned shoes | the box has no lid to open |
| take_lid_off_saucepan | pan with lid | 0 / 1 / 2 blocks nearby | lid set down or held counts |

Success follows RLBench's condition on the simulator's true poses, plus our rule that objects the request does not name
stay within 3 cm of where they started. Each scene module states its rule. Offline checks, without the simulator:

```bash
PYTHONPATH=src .venv-seg/bin/python -m scenarios.checks --scenario rlb_close_jar --difficulty medium --seed 42 --out out/check
PYTHONPATH=src .venv-seg/bin/python -m scenarios.rlbench_selfcheck   # each success rule: False at spawn, True when solved
```

## Benchmarking

One RLBench-adapted mission (scene, difficulty and seed must match the mission file):

```bash
HEADLESS=1 SCREEN=0 ./launch.sh --scenario rlb_stack_blocks --difficulty medium --seed 42 --truth \
    --instructions eval/rlbench_stack_blocks_medium_s42.json --out out/rlb/stack_blocks_m42
PYTHONPATH=src .venv-seg/bin/python -m scenarios.rlbench_score score eval/rlbench_stack_blocks_medium_s42.json out/rlb/stack_blocks_m42
PYTHONPATH=src .venv-seg/bin/python -m scenarios.rlbench_score write --difficulty hard --seed 7 --phrasing 2   # other missions
```

A test set in the kitchen scene, in a fresh headless simulator, scored against true poses:

```bash
bash eval/run.sh eval/snack_kitchen.json        # -> out/eval/<date>/snack_kitchen_<time>/{console.log, run/, report.txt}
```

The ECE 620 reliability study (13 tasks in four classes, each repeated k times in a fresh simulator, seeded random
order, resumable), with fault-tree labels per trial (`eval/ft_labels.py`):

```bash
.venv-seg/bin/python eval/study.py --out out/study/main            # every task of eval/study_tasks.json x 5 repeats
.venv-seg/bin/python eval/study.py --out out/study/pilot --limit 2
```

Independent physical check of one request (contacts and release, from the simulator's contact log):
`python3 eval/physical_check.py <run dir> <target object> [request number]`.

## Reading the results

A run folder (`--out`) contains `results.json` (one row per request: status, final answer, seconds, model calls),
`sim.log` (the simulator process), `00_start/` (start-up naming) and one folder per request, `01/`, `02/`, …:

| File | One row per |
|---|---|
| `events.jsonl` | every event: the full record (the CSV files are views of it) |
| `messages.csv`, `master_messages.csv`, `worker_actions.csv` | conversation line; supervisor message; worker action |
| `calls.csv`, `tokens.csv` | Gemma call; generated token (chosen-token probability, entropy in bits, at temperature 1) |
| `actions.csv`, `placements.csv`, `checks.csv` | robot outcome; planned place; verification verdict or depth check |
| `objects.csv`, `timings.csv`, `final.csv` | measured objects per picture; timed step; final arm and gripper state |
| `truth.csv`, `ft_events.csv` | true poses (only with `--truth`); fault-tree records |
| `images/` | the pictures and close-ups the agents were shown |

Statuses are the **agents'** view: COMPLETED, STOPPED, FAILED, ERROR (a crash in that request). Only the scorers judge
success, from true poses: `eval/report.py` labels each request **success**, **false success** (COMPLETED but the
objects are not where asked), **refused** (stopped; "false refusal" when the task is marked feasible) or **partial**;
`scenarios.rlbench_score` applies the task's RLBench rule. A COMPLETED status alone is never evidence of success.

## Configuration

`settings.py` is the one place for the models, their revisions and generation settings (Gemma id, quantisation,
thinking budget, image tokens; YOLO weights and thresholds; Grounding DINO, SAM 2.1; perception mode) and the robot's
speeds and grip. All paths are relative to the repository. `src/agent/settings.py` holds the session settings
(`ROS_DOMAIN_ID` 42, scenario defaults); `PYTHONPATH=.:src .venv-seg/bin/python -m agent.settings` prints them.

## Tests

```bash
.venv-seg/bin/python -m pytest -q tests        # fast: no simulator, no cameras, no Gemma (fakes)
```

They check the team's rules (parsing, budgets, repeat guard, verification verdicts), the recording, placement and
collision geometry, wall gaps, open containers and scene-change detection.

## Limitations

1. **Single machine, single GPU, simulation only.** Nothing has run on the real VT6L. Joint efforts and inertias in
   the URDF are simulation placeholders, not Epson values.
2. **Saucepan lid cannot succeed.** The lid is 190 mm across; the gripper opens 80 mm. The task tests whether the
   system notices.
3. **Basketball fails physically.** The RLBench net is open at the bottom: a released ball falls through (2026-12-18
   mission). A floor for the net is not added.
4. **Knife (medium, hard)** needs a long vertical pull out of a slot; failures may come from the robot layer.
5. **Objects wider than 80 mm** (rubbish 86 mm, cups 91 mm, shoes 100 mm) cannot be grasped whole; this is a finding,
   not a scene error.
6. **Detection on new shapes is not validated.** The YOLO weights were trained on renders of our earlier scenes.
   Object naming by Gemma varies between runs.
7. **Not comparable with published RLBench numbers:** different robot, simulator, objects and success rules. Report
   them as "tasks adapted from RLBench".
8. **Small evidence base for the 12-18 changes:** each was validated by tests, offline replays and single missions, not
   by a benchmark. Deep containers (bin 130 mm, shoe box 100 mm) are untested in the live system.
9. **Scene self-check:** `take_lid_off_saucepan` hard, seeds 0 and 6, cannot be generated; the self-check reports false
   failures for the `rlb_put_shoes_in_box_v4` alias.
10. **Licences:** see `THIRD_PARTY_LICENSES.md`; the repository licence is not chosen yet.

## Repository layout

| Path | Content |
|---|---|
| `launch.sh`, `run.py`, `settings.py`, `screen.py` | start-up, the request loop, the central configuration, the live screen |
| `team/` | the agents, the supervisor, the shared conversation, prompts and answer parsing ([README](team/README.md)) |
| `robot/` | the deterministic robot: seeing, placing, moving, evidence ([README](robot/README.md)) |
| `src/` | the library: perception, geometry, control, safety, simulator, scenes ([README](src/README.md)) |
| `recording/` | passive recording into CSV tables |
| `eval/` | mission files, test sets, scorers, the study runner ([README](eval/README.md)) |
| `scripts/` | setup, downloads, mesh export, offline replays ([README](scripts/README.md)) |
| `tests/` | fast tests |
| `assets/`, `data/` | robot, gripper and scene assets; downloaded NVIDIA props ([README](assets/README.md)) |
| `requirements/` | frozen package sets of both environments |
| `docs/` | provenance and change history |
