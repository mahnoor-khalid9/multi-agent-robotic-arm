"""Independent physical check of one request (evaluation only; uses the simulator's contact log and true poses,
never the agent's own reports).

    python3 eval/physical_check.py <run dir> <target object> [request number, default 1]

Reports:
  contacts    every contact a robot or gripper body made, with the execution step running at that time.
              Expected: a gripper body with the target from the start of closing to the end of the retreat.
              Everything else is listed as unintended (fixtures, the table, other objects, the target outside that window).
  release     does any gripper body still touch the target when the run ends?
  rest        did the target move more than 2 mm / 2 deg in the 1 s after the run? is it upright?
  disturbed   other objects that moved more than 5 mm or turned more than 3 deg from where they started.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import GRIPPER_PATH, REST_DEG, REST_M, UPRIGHT_DEG, tilt_deg  # noqa: E402

DISTURB_M, DISTURB_DEG = 0.005, 3.0
MOUNT = "/base_link"  # the arm's base stands on the table: that contact is its mount
MERGE_S = 0.1


def yaw_deg(q):
    w, x, y, z = q
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def main(run, target, n=1):
    run = Path(run)
    events = [json.loads(line) for line in open(run / f"{n:02d}" / "events.jsonl")]
    steps = [s for e in events if e.get("kind") == "tool" and e.get("tool") == "execute" for s in e.get("steps", [])
             if s.get("sim_start_s") is not None]
    step_at = lambda t: next((s["label"] for s in steps if s["sim_start_s"] - 0.05 <= t <= s["sim_end_s"] + 0.05), "between steps")
    closes = [s["sim_start_s"] for s in steps if s["label"].startswith("close gripper")]
    retreats = [s["sim_end_s"] for s in steps if s["label"] in ("retreat", "return home")]
    window = (min(closes), max(retreats)) if closes and retreats else (min(closes), np.inf) if closes else (np.inf, -np.inf)
    lines = [l.split() for l in (run / "sim.log").read_text(errors="replace").splitlines() if l.startswith("[contact] ")]
    if not any(l[1] == "reporting" for l in lines):
        print("contacts and release: unknown, no contact log in this run (simulator without the contact report)")
        return 2
    # contact intervals per (robot body, other); a body's on/off flicker within MERGE_S is one contact
    spans = {}
    for l in lines:
        if l[1] not in ("found", "lost") or l[3].endswith(MOUNT):
            continue
        t, key = float(l[2]), (l[3], l[5])
        runs = spans.setdefault(key, [])
        if l[1] == "found":
            if runs and runs[-1][1] is not None and t - runs[-1][1] <= MERGE_S:
                runs[-1][1] = None
            else:
                runs.append([t, None])
        elif runs and runs[-1][1] is None:
            runs[-1][1] = t
    found = sorted((a, mine, other, b) for (mine, other), runs in spans.items() for a, b in runs)
    unintended = []
    for t, mine, other, until in found:
        name = other.split("/")[3] if other.startswith("/World/Objects/") else None
        expected = name == target and GRIPPER_PATH in mine and window[0] - 0.05 <= t <= window[1]
        if not expected:
            unintended.append((t, until, mine.split("/")[-1], other, step_at(t)))
    print(f"contacts (robot base on its mount excluded): {len(found)}; expected (gripper with {target} from closing "
          f"to the retreat, window {window[0]:.2f}-{window[1]:.2f} s): {len(found) - len(unintended)}; unintended: {len(unintended)}")
    for t, until, mine, other, label in unintended:
        end = "still at the end" if until is None else f"{until:.3f}"
        print(f"   t {t:8.3f}-{end}  {mine}  with  {other}   during: {label}")
    active = set()
    for l in lines:
        if l[1] in ("found", "lost") and GRIPPER_PATH in l[3]:
            (active.add if l[1] == "found" else active.discard)((l[3], l[5]))
    still = sorted({o for _, o in active if o.startswith(f"/World/Objects/{target}")})
    print(f"release: {'NOT released, still touching ' + ', '.join(still) if still else 'released (no gripper body touches it at the end)'}")
    get = lambda kind, last=True: next((e["objects"] for e in (reversed(events) if last else events) if e["kind"] == kind), None)
    start, end, settled = get("truth_start", last=False), get("truth"), get("truth_settled")
    if end and settled:
        d = np.linalg.norm(np.subtract(settled[target]["position"], end[target]["position"]))
        dt = abs(tilt_deg(settled[target]["quat_wxyz"]) - tilt_deg(end[target]["quat_wxyz"]))
        up = tilt_deg(end[target]["quat_wxyz"])
        print(f"rest: moved {d * 1000:.1f} mm, tilt changed {dt:.1f} deg in the 1 s after the run; tilt {up:.1f} deg -> "
              + ("at rest and upright" if d <= REST_M and dt <= REST_DEG and up <= UPRIGHT_DEG else "NOT at rest/upright"))
        print(f"       final position {np.round(np.asarray(end[target]['position']) * 1000).astype(int).tolist()} mm")
    else:
        print("rest: no settled truth sample in this run")
    if start and end:
        moved = []
        for k in start:
            if k == target or k not in end:
                continue
            d = np.linalg.norm(np.subtract(end[k]["position"], start[k]["position"]))
            turn = abs((yaw_deg(end[k]["quat_wxyz"]) - yaw_deg(start[k]["quat_wxyz"]) + 180) % 360 - 180)
            turn = max(turn, abs(tilt_deg(end[k]["quat_wxyz"]) - tilt_deg(start[k]["quat_wxyz"])))
            if d > DISTURB_M or turn > DISTURB_DEG:
                moved.append(f"{k} ({d * 1000:.0f} mm, {turn:.0f} deg)")
        print("disturbed: " + (", ".join(moved) if moved else "none"))
    return 0 if not unintended and not still else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1))
