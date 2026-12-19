#!/usr/bin/env bash
# Run one test set in a fresh, headless simulator and keep everything in one folder:
#   out/eval/<date>/<set>_<time>/console.log   everything printed
#                                   run/          the agent's logs (events.jsonl and images per request, results.json)
#                                   report.txt    the scored outcome against the simulator's true poses
#   bash eval/run.sh eval/snack_kitchen.json
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SET="$(realpath "$1")"
OUT="$HERE/../out/eval/$(date +%F)/$(basename "$SET" .json)_$(date +%H%M%S)"
mkdir -p "$OUT"
cp "$SET" "$OUT/test_set.json"
git -C "$HERE" log -1 --format="commit %h %s" > "$OUT/version.txt"
git -C "$HERE/.." status --short >> "$OUT/version.txt"
HEADLESS=1 SCREEN=0 timeout 5400 bash "$HERE/../launch.sh" --instructions "$SET" --truth --out "$OUT/run" > "$OUT/console.log" 2>&1
echo "exit $?" >> "$OUT/console.log"
python3 "$HERE/report.py" "$OUT/run" "$SET" > "$OUT/report.txt" 2>&1
echo "$OUT"
cat "$OUT/report.txt"
