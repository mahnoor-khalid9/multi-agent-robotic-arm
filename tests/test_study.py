"""The study's tasks and its runner (a fake launcher plays the simulator and the agent)."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "eval"))
import report  # noqa: E402
import study  # noqa: E402
import study_tasks  # noqa: E402

FAKE = '''
import json, sys, time, pathlib
mode, args = sys.argv[1], sys.argv[2:]
out = pathlib.Path(args[args.index("--out") + 1])
if mode == "sleep":
    time.sleep(60)
(out / "01").mkdir(parents=True)
centre = %s
events = [{"kind": "truth_start", "objects": {"milk": {"position": [0.1, 0.9, 0.07], "quat_wxyz": [1, 0, 0, 0]}}},
          {"kind": "truth", "objects": {"milk": {"position": centre + [0.1], "quat_wxyz": [1, 0, 0, 0]}}},
          {"kind": "final_state", "held_id": None, "at_home": True}]
(out / "01" / "events.jsonl").write_text("\\n".join(json.dumps(e) for e in events))
(out / "results.json").write_text(json.dumps([{"status": "COMPLETED", "seconds": 5, "model_calls": 8}]))
'''


def test_the_tasks_in_the_four_classes_all_grounded_in_the_scene():
    tasks, scene = study_tasks.tasks(), report.load_scene()
    assert len(tasks) == 13 and len({t["id"] for t in tasks}) == 13
    assert [sum(t["class"] == c for t in tasks) for c in ("C1", "C2", "C3", "C4")] == [3, 2, 2, 6]
    regions = {r["id"] for r in scene["regions"]}
    for t in tasks:
        for name, want in t["expect"].items():
            assert name in scene["items"] and (want in regions or want.split(":", 1)[1] in scene["items"])
        assert all(name in scene["items"] and name not in t["expect"] for name in t["keep_still"])
        assert len(set(t["answers"])) == 1  # one fixed answer policy
    assert len({t["request"] for t in tasks}) == 13


def setup(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(study, "simulator_running", lambda: False)
    blue = next(r for r in report.load_scene()["regions"] if r["id"] == "serving_tray")
    fake = tmp_path / "fake_launch.py"
    fake.write_text(FAKE % json.dumps(list(blue["centre"][:2])))
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([dict(t, id="T01", expect={"milk": "serving_tray"}) for t in study_tasks.tasks()[:1]]))
    return ["--out", str(tmp_path / "out"), "--tasks", str(tasks), "--repeats", "2", "--launcher", sys.executable,
            str(fake), mode]


def rows(out):
    with open(out / "trials.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_trial_is_run_scored_and_the_study_resumes(tmp_path, monkeypatch):
    argv = setup(tmp_path, monkeypatch, "ok")
    assert study.main(argv + ["--limit", "1"]) == 0
    first = rows(tmp_path / "out")
    assert len(first) == 1 and (first[0]["label"], first[0]["mission"], first[0]["home_ok"]) == ("success", "1", "True")
    assert study.main(argv) == 0  # resumes: only the second repeat runs
    assert sorted(r["trial"] for r in rows(tmp_path / "out")) == ["T01_r1", "T01_r2"]
    assert study.main(argv) == 0 and len(rows(tmp_path / "out")) == 2
    order = json.loads((tmp_path / "out" / "manifest.json").read_text())["order"]
    assert sorted(order) == ["T01_r1", "T01_r2"]
    instructions = json.loads((tmp_path / "out" / "trials" / "T01_r1" / "instructions.json").read_text())
    assert instructions[0]["request"] == "put the mug in the blue tray"


def test_a_timeout_is_recorded_not_rerun(tmp_path, monkeypatch):
    argv = setup(tmp_path, monkeypatch, "sleep") + ["--deadline", "1", "--startup", "1", "--limit", "1"]
    assert study.main(argv) == 0
    row = rows(tmp_path / "out")[0]
    assert (row["label"], row["timed_out"], row["mission"]) == ("timeout", "1", "0")
