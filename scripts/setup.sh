#!/usr/bin/env bash
# Install everything this repository needs below its own folder: the two Python environments, the NVIDIA assets and
# the pretrained models. Safe to run again: finished steps are verified and skipped.
#   bash scripts/setup.sh                       # the YOLO weights come with the repository
#   bash scripts/setup.sh --yolo-from <file|URL> # only to replace them with another copy (SHA-256 checked)
#   bash scripts/setup.sh --check      # only verify (no network)
# System prerequisites (not installed here; see README.md): Ubuntu 24.04, an NVIDIA RTX GPU with a CUDA 13 driver,
# ROS 2 Jazzy in /opt/ros/jazzy (with python3-opencv for the live screen), uv, Python 3.12, a Hugging Face login with
# access to google/gemma-4-E4B-it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CHECK=0; YOLO=()
while [ $# -gt 0 ]; do
    case "$1" in
        --check) CHECK=1 ;;
        --yolo-from) YOLO=(--yolo-from "$2"); shift ;;
        *) echo "unknown argument: $1"; exit 2 ;;
    esac
    shift
done

need() { command -v "$1" >/dev/null || { echo "[setup] missing prerequisite: $1 ($2)"; exit 1; }; }
need uv "https://docs.astral.sh/uv/"
need nvidia-smi "the NVIDIA driver"
[ -f /opt/ros/jazzy/setup.bash ] || { echo "[setup] missing prerequisite: ROS 2 Jazzy in /opt/ros/jazzy"; exit 1; }

if [ "$CHECK" = 0 ]; then
    # Simulator environment: Isaac Sim 6.1 (pip build) from NVIDIA's index
    [ -x .venv/bin/python ] || uv venv --python 3.12 .venv
    # sync installs exactly the frozen set: the validated environment has charset-normalizer 3.5.1, newer than the
    # 3.3.2 isaacsim-kernel declares, which a resolver (uv pip install) would refuse
    uv pip sync --python .venv/bin/python requirements/sim.txt \
        --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
    # Agent environment: Gemma, the perception models and the tests (PyTorch built for CUDA 13.0)
    [ -x .venv-seg/bin/python ] || uv venv --python 3.12 .venv-seg
    uv pip sync --python .venv-seg/bin/python requirements/agent.txt \
        --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
    .venv-seg/bin/python scripts/fetch_isaac_assets.py
    .venv-seg/bin/python scripts/fetch_snack_assets.py
    .venv-seg/bin/python scripts/fetch_models.py "${YOLO[@]}"
fi

# Verify (no network)
for v in .venv .venv-seg; do  # expected: .venv reports only the charset-normalizer note above
    echo "[setup] $v: $(uv pip check --python $v/bin/python 2>&1 | grep -v '^Using\|^Checked' | tr '\n' ' ')"
done
.venv-seg/bin/python scripts/fetch_isaac_assets.py --check
.venv-seg/bin/python scripts/fetch_snack_assets.py --check
HF_HUB_OFFLINE=1 .venv-seg/bin/python scripts/fetch_models.py --check
if [ ! -f assets/rlbench/basketball_in_hoop/ball.usd ]; then
    echo "[setup] note: the RLBench meshes (assets/rlbench/<task>/) are not installed; the rlb_* scenes need them."
    echo "        They are not redistributed (RLBench licence): see assets/README.md."
fi
echo "[setup] done"
