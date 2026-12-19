"""Fast tests of the system without the simulator, the cameras or Gemma.

    .venv-seg/bin/python -m pytest tests -q

A FakeRobot stands in for robot.robot.Robot (same methods, scripted results) and a FakeGemma answers each prompt
from a script, so the team's rules can be checked exactly: which robot action a worker's answer leads to, what the
conversation and the robot record show, and when the master's "done" is refused.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "src")]

from robot.outcome import Outcome, RobotState  # noqa: E402
from team.team import Team  # noqa: E402

NAMES = {3: "red cheez-it box", 4: "tan storage basket", 7: "jell-o mix box", 8: "milk carton", 9: "milk carton"}
OBJECTS = {oid: {"width": 60, "length": 150, "height": 200, "x": -600, "y": 10 * oid, "hollow": 40 if oid == 4 else 0,
                 "crop": np.zeros((8, 8, 3), np.uint8)} for oid in NAMES}


class FakeGemma:
    """Answers from a list, in order; records every prompt it was asked."""

    def __init__(self, answers=()):
        self.answers, self.prompts = list(answers), []

    def ask(self, text, images=(), **options):
        self.prompts.append(text)
        return self.answers.pop(0) if self.answers else "report: (no scripted answer)"


class FakeRobot:
    """The robot's API with scripted outcomes. held: the id in the gripper (or None)."""

    def __init__(self, held=None):
        self.names, self.held, self.calls = dict(NAMES), held, []
        self.boxes = {oid: (10 * oid, 10, 40, 40) for oid in NAMES}
        self.moved = False
        self.carry_ok = True

    def state(self):
        return RobotState(self.held, self.held is None, None if self.held is None else 4, 40.0)

    def _outcome(self, action, ok, kind, reason="", **objects):
        return Outcome(action, ok, kind, reason, self.state(), **objects)

    def holding(self):
        return self.held

    def look(self):
        return np.zeros((8, 8, 3), np.uint8), None, dict(OBJECTS)

    def pictures(self):
        return np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8)

    def scene_is_current(self):
        return True

    def publish_names(self, names):
        pass

    def reuse_scene(self):
        pass

    def zoom(self, box, around=0):
        return np.zeros((8, 8, 3), np.uint8), (0, 0, 8, 8, 1)

    def prepare(self):
        return self._outcome("prepare", True, "done")

    def check_scene(self):
        return None

    def check_move(self, object_id, target_id, on_table):
        self.calls.append(("check_move", object_id, target_id, on_table))
        if self.held is not None and object_id != self.held:
            return self._outcome("move", False, "refused_state", "the gripper already holds another object",
                                 object_id=object_id, target_id=target_id)
        return None

    def pick(self, object_id):
        self.calls.append(("pick", object_id))
        if self.held is not None:
            return self._outcome("pick", False, "refused_state", "the gripper already holds another object", object_id=object_id)
        self.held = object_id
        return self._outcome("pick", True, "done", "the object is held above the table", object_id=object_id)

    def plan_move(self, object_id, target_id, on_table, u, v, best_effort=False):
        self.calls.append(("plan_move", object_id, target_id, on_table, best_effort))
        plan = type("Plan", (), dict(action="move", object_id=object_id, target_id=target_id, on_table=on_table))()
        return plan, None

    def preview(self, plan, picture, view):
        return picture, 5, "why"

    def carry_out(self, plan):
        self.calls.append(("carry_out", plan.action, plan.object_id, plan.target_id))
        if self.carry_ok:
            self.held = None
            return self._outcome(plan.action, True, "done", "let go of at x -600, y +40 mm",
                                 object_id=plan.object_id, target_id=plan.target_id)
        return self._outcome(plan.action, False, "blocked", "lower: contact", object_id=plan.object_id, target_id=plan.target_id)

    def placement_check(self, object_id, support):
        return True, "contained"

    def log(self, kind, **fields):
        pass


@pytest.fixture
def make_team():
    def make(answers=(), held=None):
        robot, gemma, lines = FakeRobot(held), FakeGemma(answers), []
        team = Team(gemma, robot, ask_user=lambda question: "", say=lambda who, text, started=None: lines.append((who, text)))
        team.objects, team.rgb = dict(OBJECTS), np.zeros((8, 8, 3), np.uint8)
        team.names.update(NAMES)
        team.said = lines
        team.conversation.begin("put the jello box on top of the cheezit box")
        team.note("user", "master", "put the jello box on top of the cheezit box")
        return team
    return make
