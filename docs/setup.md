# Setup

How to install and check the system on a workstation or a cloud GPU instance. The steps were validated on one
Ubuntu 24.04 laptop (RTX 4000 Ada, 12 GB) and in a clean clone with the original folders hidden (2026-12-19).
Steps marked *(untested)* were not tried.

## 1. Machine

| | Needed | Notes |
|---|---|---|
| GPU | NVIDIA **RTX-class** with 12 GB or more (24 GB gives headroom) | Isaac Sim renders with RTX. Cloud: L4, L40S, A10G, RTX 6000 Ada, A6000 *(untested)*. Not A100/H100: no RT cores. |
| Driver | 580 or newer (CUDA 13) with the Vulkan/graphics libraries | validated: 595.112.07. On a server install the full driver, not a `-headless` or compute-only package. No CUDA toolkit is needed. |
| OS | Ubuntu 24.04 x86_64 | |
| RAM | 62 GB on the validated machine; the minimum was not measured | |
| Disk | 100 GB free | environments 31 GB, Gemma 15 GB, assets 0.4 GB, uv cache, run logs |
| Network | for installation only | at run time the models load from disk; the `scrub_nurse` scene streams NVIDIA's operating-room assets |

## 2. System packages (once)

```bash
# NVIDIA driver (skip if nvidia-smi already shows driver >= 580)
sudo apt update && sudo apt install -y nvidia-driver-580 libvulkan1 && sudo reboot      # (untested package choice)

# ROS 2 Jazzy, and OpenCV for the system Python (the live screen)
sudo apt install -y software-properties-common curl git && sudo add-apt-repository -y universe
V=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F tag_name | awk -F\" '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/$V/ros2-apt-source_$V.noble_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb && sudo apt update
sudo apt install -y ros-jazzy-desktop python3-opencv      # validated with desktop; ros-jazzy-ros-base may suffice (untested)

# uv (installs Python 3.12 and both environments)
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
```

## 3. Get the code

Clone it with git. **Do not copy the folder with a file manager**: that skips hidden files (`.gitignore`), so a
later `git add .` would commit model weights, downloaded NVIDIA assets and licence-restricted RLBench meshes, and it
copies local links (`models`, `.venv`, `.venv-seg`) that point to nothing in the new place.

```bash
git clone <repository URL> multi-agent-robotic-arm && cd multi-agent-robotic-arm
```

## 4. Install

```bash
uv venv --python 3.12 .venv-seg && uv pip install --python .venv-seg/bin/python huggingface_hub
.venv-seg/bin/hf auth login        # a token whose account accepted the Gemma terms on huggingface.co/google/gemma-4-E4B-it
bash scripts/setup.sh --yolo-from <path or https URL of yolo11s_seg_r1.pt>
```

`scripts/setup.sh` creates `.venv` (Isaac Sim 6.1) and `.venv-seg` (agents and perception) from `requirements/`,
downloads the NVIDIA props into `data/assets/` and the models at the revisions pinned in `settings.py`, and checks
every file's size and hash. It took 12 minutes in the validation (most of it Gemma's 15 GB). It is safe to run again.

Two files come from the authors, not from a public server (see `THIRD_PARTY_LICENSES.md`):

- `yolo11s_seg_r1.pt` (our YOLO fine-tune, SHA-256 in `settings.py`): pass it with `--yolo-from`.
- The RLBench meshes, only for the `rlb_*` scenes. From the repository root:
  ```bash
  tar -xzf rlbench_meshes.tar.gz && (cd assets/rlbench && sha256sum -c --quiet SHA256SUMS && echo meshes OK)
  ```
  or export them yourself from RLBench (`assets/README.md`).

## 5. Check

```bash
bash scripts/setup.sh --check                      # offline; expected below
.venv-seg/bin/python -m pytest -q tests            # 94 passed
```

Expected from `--check`: every asset and model line says `verified` or `present`; `.venv-seg` reports
"All installed packages are compatible"; `.venv` reports one known note: `isaacsim-kernel requires
charset-normalizer==3.3.2, but 3.5.1 is installed`. That is the validated environment and is harmless.

## 6. First run

```bash
./launch.sh                                        # workstation: Isaac Sim window + live screen; type a request
HEADLESS=1 SCREEN=0 ./launch.sh --scenario rlb_meat_off_grill --difficulty medium --seed 42 --out out/first_run
```

On a cloud machine there is no display: always use `HEADLESS=1 SCREEN=0`, and run inside `tmux` so the session
survives a lost SSH connection. Start-up took 3 minutes 10 seconds in the validation. Then type a request at `>`; an
empty line quits. Copy results back with `scp -r <host>:<repo>/out/first_run .`. Running `launch.sh` accepts the
NVIDIA Isaac Sim EULA.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `models`, `.venv` or `.venv-seg` shown as broken links | the folder was copied, not cloned. Delete the links and run `scripts/setup.sh` (or clone again) |
| `a simulator is already running` | one Isaac Sim at a time: stop the other one (its `python -m sim.run_scenario` process) |
| Gemma download fails with 401/403 | not logged in, or the account has not accepted the Gemma terms |
| `YOLO weights ... MISSING or wrong checksum` | pass the authors' file with `--yolo-from`; a different file is refused |
| CUDA out of memory at start-up | another process holds GPU memory (`nvidia-smi`); 12 GB is the tested minimum |
| `rlb_*` scene loads without its look | the RLBench meshes are not installed (step 4) |
