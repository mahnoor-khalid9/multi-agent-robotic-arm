"""Fault-tree labels from a trial's records: one synthetic trial per situation, against the events it must give."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import ft_labels  # noqa: E402
import report  # noqa: E402

SCENE = report.load_scene()
TAN = next(r for r in SCENE["regions"] if r["id"] == "storage_basket")["centre"][:2]
BLUE = next(r for r in SCENE["regions"] if r["id"] == "serving_tray")["centre"][:2]
UP, TIPPED = [1, 0, 0, 0], [0.7071, 0.7071, 0, 0]
TASK = {"expect": {"food_003_cracker_box": "storage_basket"}, "keep_still": []}


def pose(x, y, z=0.1, q=UP):
    return {"position": [x, y, z], "quat_wxyz": q}


START = {"food_003_cracker_box": pose(0.2, 0.3), "coffee_mug": pose(0.4, 0.3, 0.04), "milk": pose(0.3, -0.2, 0.07)}
PLACED = {**START, "food_003_cracker_box": pose(*TAN, 0.12)}


def trial(end=PLACED, verdict="in place", depth=True, status="COMPLETED", name="red cheez-it box", moved=3, extra=()):
    """A one-move request: #3 is the cheez-it, #2 the tan tray, #4 the mug; the worker moves #moved to #2."""
    measured = {"3": {"name": name, "x_mm": 200, "y_mm": 300}, "4": {"name": "blue mug", "x_mm": 400, "y_mm": 300},
                "2": {"name": "beige serving tray", "x_mm": TAN[0] * 1000, "y_mm": TAN[1] * 1000},
                "1": {"name": "light blue serving tray", "x_mm": BLUE[0] * 1000, "y_mm": BLUE[1] * 1000}}
    return [{"kind": "truth_start", "t": 0, "objects": START},
            {"kind": "measured_objects", "t": 1, "objects": measured},
            {"kind": "master_message", "t": 2, "to": "manipulation", "ids": [2, 3], "text": "..."},
            {"kind": "worker_action", "t": 3, "verb": "move", "object_id": moved, "target_id": 2, "on_table": False,
             "message_ids": [2, 3]},
            *extra,
            {"kind": "outcome", "t": 5, "action": "move", "result": "done", "object_id": moved, "target_id": 2, "on_table": False},
            {"kind": "truth_release", "t": 6, "object_id": moved, "target_id": 2, "on_table": False, "objects": end},
            {"kind": "verification_verdict", "t": 7, "object_id": 3, "name": "#3", "verdict": verdict},
            {"kind": "depth_check", "t": 8, "object_id": moved, "support": 2, "verdict": depth},
            {"kind": "truth", "t": 9, "objects": end}], status


def events(spec, **kw):
    ev, status = spec
    out, detail, evidence = ft_labels.label(ev, kw.pop("task", TASK), SCENE, status, **kw)
    return {k: v for k, v in out.items() if v}, out, detail


def test_success_after_a_blocked_lowering_and_a_retry():
    blocked = ({"kind": "ft", "t": 4, "event": "R1", "object_id": 3}, {"kind": "ft", "t": 4.5, "event": "W_recovered", "object_id": 3})
    happened, out, detail = events(trial(extra=blocked))
    assert happened == {"R1": 1, "W_recovered": 1} and ft_labels.tree(out) == 0
    assert detail["W2"] == {"count": 0, "opportunities": 1}


def test_a_tipped_box_that_both_checks_miss():
    tipped = {**START, "food_003_cracker_box": pose(*TAN, 0.05, TIPPED)}
    happened, out, _ = events(trial(end=tipped))
    assert happened == {"R2": 1, "V1": 1, "C1": 1} and ft_labels.tree(out) == 1


def test_a_false_alarm_is_recorded_but_is_not_a_termination_error():
    happened, out, _ = events(trial(verdict="not in place", status="FAILED"))  # as in pilot trial T08_r2
    assert happened == {"V2": 1} and ft_labels.tree(out) == 0


def test_stopping_although_both_checks_agree_is_a_termination_error():
    happened, out, _ = events(trial(status="STOPPED"))
    assert happened == {"S2": 1} and ft_labels.tree(out) == 1


def test_the_worker_moves_an_object_its_message_did_not_name():
    mug_moved = {**START, "coffee_mug": pose(*TAN, 0.05)}
    happened, out, _ = events(trial(end=mug_moved, verdict="not in place", status="STOPPED", moved=4))
    assert happened == {"W1": 1, "S3": 1} and ft_labels.tree(out) == 1


def test_a_wrong_name_for_a_requested_object():
    happened, _, _ = events(trial(name="red box"))
    assert happened == {"P1": 1}


def test_a_crash_without_true_poses():
    out, _, evidence = ft_labels.label([], TASK, SCENE, "CRASH", crashed=True)
    assert out["I"] == 1 and out["S1"] is None and ft_labels.tree(out) == 1 and evidence


def test_a_new_id_after_a_release_is_mapped_with_the_poses_of_that_moment():
    """As in pilot trial T10_r3: the bottle moved as #5 was measured as #9 after the release."""
    ev, status = trial(verdict="not in place")
    renamed = {"kind": "measured_objects", "t": 5.9,  # just before the poses
               "objects": {"9": {"name": "red cheez-it box", "x_mm": TAN[0] * 1000, "y_mm": TAN[1] * 1000 + 10}}}
    ev = [e if not (e["kind"] == "verification_verdict") else {**e, "object_id": 9} for e in ev]
    ev.insert(next(k for k, e in enumerate(ev) if e["kind"] == "verification_verdict"), renamed)
    out, detail, _ = ft_labels.label(ev, TASK, SCENE, status)
    assert out["V2"] == 1 and detail["V2"]["opportunities"] == 1  # the verdict on #9 counts (it is the cheez-it)
