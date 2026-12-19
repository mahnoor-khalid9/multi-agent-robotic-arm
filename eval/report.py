"""Score a run of a test set against the simulator's true object poses (evaluation only).

    python3 eval/report.py <run dir> eval/snack_kitchen.json

The run must have been started with --truth and --instructions <the same test set>. For every request it shows the
agent's status, where each expected object really ended up, and one label:
    success        the objects are where the request asked
    false success  the agent said COMPLETED, but they are not
    refused        the agent stopped and they are not there; "false" when the test set marks the request feasible
    partial        something else (moved, but not all where asked)
A request with "keep_still" objects also needs each of them within KEEP_STILL_M of where it started (truth_start).
score() is also used by eval/study.py for one trial at a time.
"""
import json
import sys
from pathlib import Path

import numpy as np

SCENE = Path(__file__).resolve().parent / "snack_kitchen_easy_s42.json"  # the scene record the simulator writes (out/scenarios/live/)
UPRIGHT_DEG = 20.0  # an object tilted more than this has fallen over
KEEP_STILL_M = 0.03  # an object that must stay where it is may move at most this much
REST_M, REST_DEG = 0.002, 2.0  # an object at rest moves less than this in the 1 s after the run
GRIPPER_PATH = "Robotiq_2F_85"  # gripper bodies in the simulator's contact log


def tilt_deg(quat_wxyz):
    w, x, y, z = quat_wxyz
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))  # body z axis vs world z


def inside(xy, centre, size, yaw_deg):
    a = np.radians(yaw_deg)
    local = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ (np.asarray(xy) - centre[:2])
    return bool(np.all(np.abs(local) <= np.asarray(size) / 2))


def where(name, truth, scene):
    """Where an object truly is: a region id, "on:<object>", or "table"."""
    p = np.asarray(truth[name]["position"])
    for other, pose in truth.items():
        item, q = scene["items"].get(other), np.asarray(pose["position"])
        if other != name and item and p[2] > q[2] + item["height"] / 2 and np.hypot(*(p[:2] - q[:2])) < max(item["footprint"]) / 2:
            return f"on:{other}"  # above its middle and within its half-length: standing on it
    for region in scene["regions"]:
        if inside(p[:2], np.array(region["centre"]), region["size"], region["yaw_deg"]):
            return region["id"]
    return "table"


def load_scene(path=SCENE):
    meta = json.loads(Path(path).read_text())
    return {"regions": meta["regions"],
            "items": {o["id"]: {"footprint": o["dimensions"]["footprint"], "height": o["dimensions"]["height"]}
                      for o in meta["objects"]}}


def gripper_holds(sim_log) -> set | None:
    """Objects a gripper body still touches when the run ends, from the simulator's contact log (evaluation only);
    None when the run logged no contacts."""
    if not Path(sim_log).exists():
        return None
    lines = [l.split() for l in Path(sim_log).read_text(errors="replace").splitlines() if l.startswith("[contact] ")]
    if not any(l[1] == "reporting" for l in lines):
        return None
    active = set()
    for l in lines:
        if l[1] in ("found", "lost") and GRIPPER_PATH in l[3] and l[5].startswith("/World/Objects/"):
            pair = (l[3], l[5].split("/")[3])
            (active.add if l[1] == "found" else active.discard)(pair)
    return {name for _, name in active}


def score(events, test, status, scene, holds=None):
    """One request against the true poses. Returns label, met (all expected objects in place and upright),
    found, fallen, kept_moved (keep_still objects moved more than KEEP_STILL_M), home_ok (arm at HOME, gripper
    empty), best_effort; label is "no truth" when the run logged no true poses. An object counts as placed only
    when the gripper let go of it (holds: objects a gripper body still touches, from the simulator's contact log;
    without it, the robot's own final state) and it is at rest 1 s later (when that sample was logged)."""
    truth = next((e["objects"] for e in reversed(events) if e["kind"] == "truth"), None)
    start = next((e["objects"] for e in events if e["kind"] == "truth_start"), None)
    final = next((e for e in reversed(events) if e["kind"] == "final_state"), None)
    best = any(e.get("kind") == "placement_attempt" and e.get("best_effort") for e in events)
    if truth is None:
        return {"label": "no truth", "met": False, "found": {}, "fallen": [], "kept_moved": [], "home_ok": None,
                "best_effort": best}
    found = {name: where(name, truth, scene) for name in test["expect"]}
    fallen = [name for name in test["expect"] if tilt_deg(truth[name]["quat_wxyz"]) > UPRIGHT_DEG]
    kept_moved = [name for name in test.get("keep_still", []) if start is not None and
                  np.hypot(*(np.asarray(truth[name]["position"][:2]) - start[name]["position"][:2])) > KEEP_STILL_M]
    settled = next((e["objects"] for e in reversed(events) if e["kind"] == "truth_settled"), None)
    if holds is None:
        holds = {n for n in test["expect"] if final is None or final.get("held_id") is not None}
    held = [name for name in test["expect"] if name in holds]
    moving = [name for name in test["expect"] if settled is not None and (
        np.linalg.norm(np.subtract(settled[name]["position"], truth[name]["position"])) > REST_M
        or abs(tilt_deg(settled[name]["quat_wxyz"]) - tilt_deg(truth[name]["quat_wxyz"])) > REST_DEG)]
    met = all(found[name] == want for name, want in test["expect"].items()) and not fallen and not held and not moving
    moved = any(e.get("kind") == "placement_attempt" for e in events)
    if met and not kept_moved:
        label = "success"
    elif status == "COMPLETED":
        label = "false success"
    elif not moved:
        label = "false refusal" if test.get("feasible") is True else "refused"
    else:
        label = "partial"
    home_ok = None if final is None else bool(final.get("at_home")) and final.get("held_id") is None
    return {"label": label + (" (best effort)" if best else ""), "met": met, "found": found, "fallen": fallen, "held": held, "moving": moving,
            "kept_moved": kept_moved, "home_ok": home_ok, "best_effort": best}


def main(run, tests):
    run, tests = Path(run), json.loads(Path(tests).read_text())
    scene = load_scene()
    results = json.loads((run / "results.json").read_text())
    counts = {}
    print(f"{'#':>2}  {'status':<9} {'label':<14} {'s':>4} {'calls':>5}  request / where the objects really are")
    for n, (test, result) in enumerate(zip(tests, results), 1):
        events = [json.loads(line) for line in open(run / f"{n:02d}" / "events.jsonl")]
        r = score(events, test, result["status"], scene, gripper_holds(run / "sim.log"))
        if r["label"] == "no truth":
            print(f"{n:>2}  no truth recorded (run without --truth?)")
            continue
        counts[r["label"]] = counts.get(r["label"], 0) + 1
        print(f"{n:>2}  {result['status']:<9} {r['label']:<14} {result['seconds']:>4} {result['model_calls']:>5}  {test['request']}")
        for name, want in test["expect"].items():
            mark = "ok" if r["found"][name] == want and name not in r["fallen"] else "NO"
            print(f"{'':>40}{mark:>3} {name}: {r['found'][name]}" + (" (fallen over)" if name in r["fallen"] else "")
                  + f"  [asked: {want}]")
        for name in r["held"]:
            print(f"{'':>40} NO {name} is still in the gripper")
        for name in r["moving"]:
            print(f"{'':>40} NO {name} was still moving 1 s after the run")
        for name in r["kept_moved"]:
            print(f"{'':>40} NO {name} moved, but had to stay where it was")
    print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main(*sys.argv[1:3])
