"""The real planner (robot/placing.py) with a stub library: one grasp search for pick and move.

The blue mug's top-down grasps all collide with its handle ("descend to grasp: collision, pads with obj_4"); only the
centred body grasp works. Before 2026-11-22 that fallback existed only for a move, so "pick: mug" was refused.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from control.motion import PlanningError
from robot import placing
from robot.outcome import Outcome, RobotState

MUG = 4
BLOCKED = [{"yaw_deg": 0, "ok": False, "reason": "descend to grasp: collision, pads with obj_4 (2.6 mm)"},
           {"yaw_deg": 180, "ok": False, "reason": "descend to grasp: collision, pads with obj_4 (2.6 mm)"}]


class Library:
    """The tools object: its top-down planners fail at the object itself, as for the mug."""

    def __init__(self, reason=BLOCKED):
        self.held_object, self.best_effort, self.logged, self.reason = None, False, [], reason
        self.bridge = SimpleNamespace(q=lambda: np.zeros(6))
        geometry = {"extents": [0.058, 0.086], "yaw_deg": 10.0, "centre": [0.0, 0.5, 0.04], "top_z": 0.082}
        self.world = SimpleNamespace(objects={MUG: SimpleNamespace(status="on_surface", geometry=geometry),
                                              1: SimpleNamespace(status="on_surface", geometry=dict(geometry))})

    def log(self, kind, **fields):
        self.logged.append((kind, fields))

    def obstacles(self):
        return []

    def _fail(self, object_id):
        self.log("grasp_candidates", object_id=object_id, candidates=self.reason)
        raise PlanningError("no complete collision-checked grasp/transfer among 2 top-down candidates")

    def plan_pick(self, object_id, q):
        self._fail(object_id)

    def plan_pick_place(self, object_id, relation, support, frame, q):
        self._fail(object_id)


def make_placer(tools):
    eyes = SimpleNamespace(problem=lambda: None, names={MUG: "blue mug", 1: "blue serving tray"}, revision=lambda: 3,
                           objects={1: {"hollow": 0}, MUG: {"hollow": 0}}, floor_of=lambda oid: 0.03,
                           ray_at_height=lambda u, v, h: np.array([0.0, 0.5]))
    arm = SimpleNamespace(ready=lambda *a: {"ok": True},
                          outcome=lambda action, ok, kind, reason, object_id=None, target_id=None, on_table=False:
                          Outcome(action, ok, kind, reason, RobotState(tools.held_object, True), object_id, target_id, on_table))
    return placing.Placer(tools, eyes, arm, say=lambda *a, **k: None)


@pytest.fixture
def body_grasps(monkeypatch):
    calls = []

    def plan_body_grasp(tools, object_id, relation, support, q):
        calls.append((object_id, relation, support))
        return SimpleNamespace(object_id=object_id)
    monkeypatch.setattr(placing, "plan_body_grasp", plan_body_grasp)
    return calls


def test_pick_falls_back_to_the_body_grasp(body_grasps):
    plan, refusal = make_placer(Library()).plan_pick(MUG)
    assert refusal is None and plan.action == "pick"
    assert body_grasps == [(MUG, None, None)]  # relation None: grasp and hold


def test_move_falls_back_to_the_same_body_grasp(body_grasps):
    plan, refusal = make_placer(Library()).plan_move(MUG, 1, False, 10, 10)
    assert refusal is None and plan.action == "move" and plan.target_id == 1
    assert body_grasps == [(MUG, "on", 1)]


def test_a_failure_at_the_destination_is_not_a_pickup_failure(body_grasps):
    at_destination = [{"yaw_deg": 0, "ok": False, "reason": "lower: collision, held with obj_1"}]
    plan, refusal = make_placer(Library(at_destination)).plan_move(MUG, 1, False, 10, 10)
    assert plan is None and refusal.kind == "refused_destination" and body_grasps == []


def test_a_failed_pick_is_remembered_for_the_same_scene(monkeypatch):
    def no_body_grasp(*args):
        raise PlanningError("no complete centred body grasp")
    monkeypatch.setattr(placing, "plan_body_grasp", no_body_grasp)
    placer = make_placer(Library())
    first = placer.plan_pick(MUG)[1]
    second = placer.plan_pick(MUG)[1]
    assert first.kind == second.kind == "refused_pickup"
    assert second.reason.startswith("the same measured scene and start joints already failed pickup")


def test_the_gripper_state_is_checked_first(body_grasps):
    tools = Library()
    tools.held_object = 1
    placer = make_placer(tools)
    assert placer.plan_pick(MUG)[1].kind == "refused_state"           # a pick needs an empty gripper
    assert placer.plan_move(MUG, 1, False, 0, 0)[1].kind == "refused_state"  # holding another object
    assert placer.state_refusal("move", 1, MUG, False) is None         # moving the held object is allowed
    assert body_grasps == []


# ---------------------------------------------------------------- "-> table": the table itself as the destination
def table_view():
    """A camera 1 m straight above (0, 0.5) looking down (fx 500, 640 x 480): table top everywhere, except the floor
    beyond the table's edge (world x > 0.16 m) and an object 50 mm tall at the far side (world y > 0.78 m)."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([(1, 0, 0), (0, -1, 0), (0, 0, -1)]), (0.0, 0.5, 1.0)
    depth = np.full((480, 640), 1.0)
    depth[:, 400:] = 1.9   # floor beyond the edge
    depth[:100, :] = 0.95  # an object on the table
    return SimpleNamespace(T=T, K=(500.0, 500.0, 320.0, 240.0), view=SimpleNamespace(frame=SimpleNamespace(depth=depth)))


STEAK = SimpleNamespace(body_size=(0.09, 0.045), width=0.045, length=0.09, yaw_deg=0.0, height=0.017)


def test_whole_footprint_on_measured_table():
    placer = placing.Placer(Library(), table_view(), arm=None, say=None)
    assert placer.on_table((0.0, 0.5), STEAK)
    assert not placer.on_table((0.14, 0.5), STEAK)   # centre on the table, one side over the edge
    assert not placer.on_table((0.0, 0.79), STEAK)   # on another object, not the table


def test_table_anywhere_plans_first_spot_fully_on_table():
    tools = Library()
    tools.MAX_REGION_SPOTS = 20
    tools.region_spots = lambda region, held, g: [np.array([0.14, 0.5]), np.array([0.0, 0.79]), np.array([0.0, 0.5])]
    planned = []

    def place(q, held, point):
        planned.append(point[:2].tolist())
        return ["carry", "lower", "open", "retreat"], None
    placer = placing.Placer(tools, table_view(), arm=None, say=None)
    placer.anywhere = True  # "-> table": nothing marked, nothing under it
    _, centre, _ = placer.place_on_table(SimpleNamespace(place=place), np.zeros(6), STEAK, {}, "next_to", None, "robot")
    assert planned == [[0.0, 0.5]] and centre[:2] == [0.0, 0.5]  # the two spots off the table top were never planned
