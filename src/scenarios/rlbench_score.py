"""Mission files and scoring for the rlb_* tasks (evaluation only; the agents never read this).

  write:  PYTHONPATH=src python -m scenarios.rlbench_score write [--difficulty medium] [--seed 42] [--phrasing 0]
          -> eval/rlbench_<task>_<difficulty>_s<seed>.json, one request each, for run.py --instructions
  score:  PYTHONPATH=src python -m scenarios.rlbench_score score eval/rlbench_<...>.json <run.py --out folder>
          -> the task's success rule on the simulator's true poses of each request (needs run.py --truth)
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from report import REST_M, gripper_holds  # noqa: E402  (one contact-log reader for both scorers)


def write(a) -> None:
    from scenarios import available, generate  # here: the registry imports this module
    for name in [n for n in available() if n.startswith("rlb_")]:
        sc = generate(name, a.difficulty, a.seed)
        reqs = import_module(f"scenarios.{name}").requests(sc)
        path = ROOT / "eval" / f"rlbench_{name[4:]}_{a.difficulty}_s{a.seed}.json"
        path.write_text(json.dumps([{"request": reqs[a.phrasing % len(reqs)], "answers": [], "scenario": name,
                                     "difficulty": a.difficulty, "seed": a.seed}], indent=1) + "\n")
        print(path.relative_to(ROOT))


def score(a) -> int:
    from scenarios import generate
    rows = json.loads(Path(a.instructions).read_text())
    meta = rows[0]
    sc, mod = generate(meta["scenario"], meta["difficulty"], meta["seed"]), import_module(f"scenarios.{meta['scenario']}")
    out = []
    for n, row in enumerate(rows, start=1):
        f = Path(a.run) / f"{n:02d}" / "events.jsonl"
        ev = [json.loads(line) for line in f.open()] if f.exists() else []
        start = next((e["objects"] for e in ev if e["kind"] == "truth_start"), None)
        truth = next((e["objects"] for e in reversed(ev) if e["kind"] == "truth"), None)
        final = next((e for e in reversed(ev) if e["kind"] == "final_state"), None)
        settled = next((e["objects"] for e in reversed(ev) if e["kind"] == "truth_settled"), None)
        touches = gripper_holds(Path(a.run) / "sim.log")
        if final is not None and touches is not None:
            final = {**final, "gripper_touches": sorted(touches)}
        ok, why = mod.success(sc, truth, start, final) if truth else (False, {"error": f"no truth event in {f}"})
        # everything at rest 1 s after the run (nothing falling, sliding or still in the hand)
        moving = [] if not (truth and settled) else [k for k in truth if k in settled and np.linalg.norm(
            np.subtract(settled[k]["position"], truth[k]["position"])) > REST_M]
        out.append({"request": row["request"], "success": bool(ok) and not moving, **why, "moving": moving,
                    "gripper_touches": None if touches is None else sorted(touches)})
        print(json.dumps(out[-1], default=lambda v: v.item()))  # numpy scalars
    return 0 if all(r["success"] for r in out) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--difficulty", default="medium")
    w.add_argument("--seed", type=int, default=42)
    w.add_argument("--phrasing", type=int, default=0, help="which of RLBench's phrasings (0 = the first)")
    s = sub.add_parser("score")
    s.add_argument("instructions")
    s.add_argument("run")
    a = ap.parse_args()
    return write(a) or 0 if a.cmd == "write" else score(a)


if __name__ == "__main__":
    raise SystemExit(main())
