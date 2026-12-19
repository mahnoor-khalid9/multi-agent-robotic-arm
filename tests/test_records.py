"""The robot's one report record, and the conversation's robot record."""
import pytest

from robot.outcome import Outcome, RobotState, preview_text
from team.conversation import Conversation

NAMES = {3: "red cheez-it box", 4: "tan storage basket", 7: "jell-o mix box"}


def test_outcome_wording():
    held = RobotState(7, False, 4, 146.0)
    o = Outcome("move", False, "blocked", "lower: contact", held, 7, 3)
    assert o.text(NAMES) == ("move jell-o mix box (#7) -> red cheez-it box (#3): not done (lower: contact). "
                             "Gripper: holds the jell-o mix box (#7), its bottom 146 mm above the tan storage basket (#4).")
    empty = RobotState(None, True)
    o = Outcome("move", True, "done", "let go of at x -600, y +40 mm", empty, 7, 4, on_table=True)
    assert o.text(NAMES) == ("move jell-o mix box (#7) -> the table by tan storage basket (#4): done "
                             "(let go of at x -600, y +40 mm). Gripper: empty; arm at HOME.")
    assert RobotState(7, False, None, 20.0).text(NAMES).endswith("above the bare table.")
    with pytest.raises(AssertionError):
        Outcome("move", False, "maybe", "", empty)


def test_outcome_logs_without_clashing_with_the_event_kind():
    record = Outcome("lift", True, "done", "", RobotState(None, True)).record()
    assert "kind" not in record and record["result"] == "done"

    def log(kind, **fields):
        return kind, fields
    assert log("outcome", **record)[0] == "outcome"


def test_preview_note():
    assert preview_text("apple", 10, "why", False).endswith("10 mm from the spot you pointed at.")
    assert "nearest place" in preview_text("apple", 40, "the gap", False)
    assert "Best effort" in preview_text("apple", 10, "why", True)


def test_record_is_per_request():
    talk = Conversation(say=lambda *a, **k: None)
    talk.begin("put cheezit in tan tray")
    talk.record(Outcome("move", True, "done", "let go", RobotState(None, True), 3, 4), NAMES)
    talk.begin("put jello on top of the cheezit")
    assert talk.outcomes == [] and talk.lines == []
    text = talk.render()
    assert "What the robot did so far in this request (measured, not claims):\n- nothing yet" in text
    assert 'Earlier requests (context only; they do not authorize motion now):\n- "put cheezit in tan tray": move red cheez-it box' in text


def test_placed_and_last_outcome():
    talk = Conversation(say=lambda *a, **k: None)
    talk.begin("r")
    empty = RobotState(None, True)
    talk.record(Outcome("pick", True, "done", "", RobotState(7, False, None, 100.0), 7), NAMES)
    talk.record(Outcome("move", True, "done", "", empty, 7, 3), NAMES)
    talk.record(Outcome("move", True, "done", "", empty, 4, 3, on_table=True), NAMES)
    talk.record(Outcome("move", False, "failed", "", empty, 3, 4), NAMES)
    assert talk.placed() == [(7, 3), (4, None)]
    assert talk.last_outcome_for(7).action == "move"
