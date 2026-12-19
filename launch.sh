#!/usr/bin/env bash
# Start the system (Isaac Sim + Gemma + the perception models): the supervisor and its workers in team/, the
# deterministic robot in robot/, its library in src/. Install first: scripts/setup.sh (see README.md).
#   ./launch.sh [--instructions eval/snack_kitchen.json]
#   HEADLESS=1 ./launch.sh ...   without the Isaac Sim window (it opens by default)
#   SCREEN=0 ./launch.sh ...     without the live screen
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIVE="$HERE/out/live"  # the files the live screen reads; run.py writes them
if ps -eo args= | grep -Eq '^[^ ]*python[0-9.]* (-u )?-m sim\.run_(live|scenario)( |$)'; then
    echo "[launch] a simulator is already running (one Isaac Sim at a time on this GPU); stop it first"; exit 1
fi
eval "$(cd "$HERE" && env -u AMENT_PREFIX_PATH PYTHONPATH="$HERE:$HERE/src" "$HERE/.venv-seg/bin/python" -m agent.settings --shell)" || exit 1
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID OMNI_KIT_ACCEPT_EULA=YES
mkdir -p "$LIVE"

# The live screen (screen.py: the library's dashboard plus a second camera panel) is a separate read-only window: the table
# camera with the outlined, numbered objects (target green, destination blue), the wrist camera beside it, and every
# log line as it is written. It opens once the camera streams.
if [ "${SCREEN:-1}" = 1 ] && [ -n "$DISPLAY" ]; then
    # The camera window does not need the desktop session manager. An inherited
    # stale SESSION_MANAGER connection can terminate OpenCV with an ICE I/O error.
    setsid bash -c 'until ros2 topic list 2>/dev/null | grep -q "^/table_camera/color/image_raw$"; do sleep 3; done
        exec env -u SESSION_MANAGER /usr/bin/python3 "$0/screen.py" --live-dir "$1" $2 > "$1/screen.log" 2>&1' \
        "$HERE" "$LIVE" "$SCREEN_OPTIONS" < /dev/null &
    WINDOW=$!
fi
cleanup() {
    trap - EXIT INT TERM
    [ -n "$WINDOW" ] && kill -- -"$WINDOW" 2>/dev/null
}
trap cleanup EXIT INT TERM

export V2_REASONING_TOKENS="${V2_REASONING_TOKENS:-1200}"  # the master's thinking plus answer, in tokens (a name read by src/agent/performance.py)
export PYTHONPATH="$HERE:$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
GUI=(--gui)
[ "${HEADLESS:-0}" = 1 ] && GUI=()
"$HERE/.venv-seg/bin/python" -u "$HERE/run.py" "${GUI[@]}" "$@"
