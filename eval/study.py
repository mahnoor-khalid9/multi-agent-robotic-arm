"""Run the ECE 620 study: every task in eval/study_tasks.json k times, each trial in a fresh simulator (the scene
can't be reset), in a seeded random order. One row per trial in <out>/trials.csv. Resumable: run the same command
again and it continues with the trials not yet in trials.csv.

    python3 eval/study.py --out out/study/main               # 20 tasks x 5 repeats
    python3 eval/study.py --out out/study/pilot --limit 2    # the first 2 trials of the order

Per trial, in <out>/trials/<trial>/: instructions.json, console.log, and run/ (the agent's logs: events.jsonl and the
CSV tables of recording/ in run/01/ for the request and run/00_start/ for start-up naming).

A mission has 30 minutes (--deadline) plus 3 minutes to start (--startup). A timeout or a crash is recorded (label
"timeout" or "crash": event I of the fault tree) and not rerun.
"""
import argparse
import csv
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIALOGUE = HERE.parent
sys.path.insert(0, str(HERE))
import ft_labels  # noqa: E402
import report  # noqa: E402

COLUMNS = (["trial", "order", "task", "class", "repeat", "request", "status", "label", "mission", "met", "kept_ok",
            "home_ok", "seconds", "model_calls", "exit_code", "timed_out", "started", "wall_seconds", "folder"]
           + ft_labels.EVENTS + ft_labels.EXTRA + ["tree_fails", "observed_fails", "tree_agrees"])
SIMULATOR = re.compile(r"^\S*python[0-9.]* (-u )?-m sim\.run_(live|scenario)( |$)")


def schedule(tasks, repeats, seed):
    trials = [f"{t['id']}_r{r}" for t in tasks for r in range(1, repeats + 1)]
    random.Random(seed).shuffle(trials)
    return trials


def manifest(out, args, tasks):
    """Written once; a resumed study keeps its first order and settings."""
    path = out / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    sys.path.insert(0, str(DIALOGUE))
    import settings

    def git(*cmd):
        return subprocess.run(["git", "-C", str(DIALOGUE), *cmd], capture_output=True, text=True).stdout.strip()
    data = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git("rev-parse", "HEAD"),
            "uncommitted_files": len(git("status", "--short", "--", ".").splitlines()),
            "tasks": str(args.tasks), "repeats": args.repeats, "seed": args.seed,
            "deadline_s": args.deadline, "startup_s": args.startup, "scene": "snack_kitchen easy seed 42",
            "settings": {k: getattr(settings, k) for k in dir(settings) if k.isupper()},
            "answers_policy": sorted({a for t in tasks for a in t["answers"]}),
            "order": schedule(tasks, args.repeats, args.seed)}
    path.write_text(json.dumps(data, indent=1, default=str))
    return data


def finished(out):
    path = out / "trials.csv"
    if not path.exists():
        return set()
    with open(path, newline="") as handle:
        return {row["trial"] for row in csv.DictReader(handle)}


def append(out, row):
    path = out / "trials.csv"
    new = not path.exists()
    if not new and open(path).readline().strip().split(",") != COLUMNS:
        raise SystemExit(f"{path} has other columns (an older version of the study): use a new --out folder")
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def simulator_running():
    ps = subprocess.run(["ps", "-eo", "args="], capture_output=True, text=True).stdout.splitlines()
    return any(SIMULATOR.match(line) for line in ps)


def wait_until_no_simulator(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not simulator_running():
            return True
        time.sleep(3)
    return not simulator_running()


def kill_simulator(process_file):
    """The trial's own simulator, from robot/start.py's sim.process.json (checked against its start time)."""
    if not process_file.exists():
        return
    info = json.loads(process_file.read_text())
    stat = Path(f"/proc/{info['pid']}/stat")
    if not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[19] != info["start_ticks"]:
        return
    for sig, wait in ((signal.SIGINT, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(info["pid"], sig)
        except ProcessLookupError:
            return
        end = time.monotonic() + wait
        while time.monotonic() < end and stat.exists():
            time.sleep(1)


def run_trial(folder, task, launcher, timeout):
    """Returns (exit code, timed out)."""
    folder.mkdir(parents=True, exist_ok=True)
    instructions = folder / "instructions.json"
    instructions.write_text(json.dumps([{"request": task["request"], "answers": task["answers"]}], indent=1))
    env = {**os.environ, "HEADLESS": "1", "SCREEN": "0"}
    with open(folder / "console.log", "w") as console:
        process = subprocess.Popen(launcher + ["--instructions", str(instructions), "--truth", "--out", str(folder / "run")],
                                   stdout=console, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            return process.wait(timeout), False
        except subprocess.TimeoutExpired:
            for sig, wait in ((signal.SIGINT, 90), (signal.SIGKILL, 15)):  # run.py stops its simulator on SIGINT
                try:
                    os.killpg(process.pid, sig)
                    return process.wait(wait), True
                except (subprocess.TimeoutExpired, ProcessLookupError):
                    continue
            return process.poll(), True
        finally:
            kill_simulator(folder / "run" / "sim.process.json")


def score_trial(folder, task, code, timed_out, scene):
    run = folder / "run"
    results = json.loads((run / "results.json").read_text()) if (run / "results.json").exists() else []
    result = results[0] if results else {"status": "CRASH", "seconds": None, "model_calls": None}
    events_path = run / "01" / "events.jsonl"
    events = [json.loads(line) for line in open(events_path)] if events_path.exists() else []
    scored = report.score(events, task, result["status"], scene, report.gripper_holds(run / "sim.log"))
    label = "timeout" if timed_out else "crash" if (code != 0 or not results) else scored["label"]
    mission = label == "success" and scored["home_ok"] is True
    events_ft, detail, evidence = ft_labels.label(events, task, scene, result["status"], timed_out,
                                                  crashed=label == "crash")
    write_fault_tree(folder, events_ft, detail, evidence)
    predicted = ft_labels.tree(events_ft)
    return {"status": result["status"], "label": label, "mission": int(mission), "met": int(scored["met"]),
            "kept_ok": int(not scored["kept_moved"]), "home_ok": scored["home_ok"], "seconds": result["seconds"],
            "model_calls": result["model_calls"], **events_ft, "tree_fails": predicted,
            "observed_fails": int(not mission), "tree_agrees": int(predicted == int(not mission))}


def write_fault_tree(folder, events_ft, detail, evidence):
    """The trial's fault-tree events with their counts and opportunities, and the evidence behind each 1."""
    with open(folder / "fault_tree_events.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["event", "value", "count", "opportunities"])
        for name in ft_labels.EVENTS + ft_labels.EXTRA:
            d = detail.get(name, {})
            writer.writerow([name, events_ft.get(name), d.get("count"), d.get("opportunities")])
    (folder / "fault_tree_evidence.txt").write_text("\n".join(evidence) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, default=HERE / "study_tasks.json")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=620)
    ap.add_argument("--limit", type=int, help="run at most this many trials now (a pilot)")
    ap.add_argument("--deadline", type=int, default=1800, help="seconds per mission")
    ap.add_argument("--startup", type=int, default=180, help="seconds to start the simulator and the models")
    ap.add_argument("--launcher", nargs="+", default=["bash", str(DIALOGUE / "launch.sh")])
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    tasks = {t["id"]: t for t in json.loads(args.tasks.read_text())}
    order = manifest(args.out, args, list(tasks.values()))["order"]
    done, scene = finished(args.out), report.load_scene()
    todo = [trial for trial in order if trial not in done][:args.limit]
    print(f"[study] {len(done)} of {len(order)} trials done; running {len(todo)} now -> {args.out}", flush=True)
    for k, trial in enumerate(todo, 1):
        if not wait_until_no_simulator(120):
            print("[study] a simulator is still running; stopping the study (resume later with the same command)", flush=True)
            return 1
        task_id, repeat = trial.rsplit("_r", 1)
        task, folder = tasks[task_id], args.out / "trials" / trial
        started, clock = time.strftime("%Y-%m-%d %H:%M:%S"), time.monotonic()
        print(f"[study] {k}/{len(todo)} {trial} ({task['class']}): {task['request']}", flush=True)
        code, timed_out = run_trial(folder, task, args.launcher, args.deadline + args.startup)
        row = {"trial": trial, "order": order.index(trial) + 1, "task": task_id, "class": task["class"],
               "repeat": int(repeat), "request": task["request"], "exit_code": code, "timed_out": int(timed_out),
               "started": started, "wall_seconds": round(time.monotonic() - clock), "folder": str(folder.relative_to(args.out)),
               **score_trial(folder, task, code, timed_out, scene)}
        append(args.out, row)
        print(f"[study]   -> {row['label']} (mission {row['mission']}), {row['wall_seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
