"""The team's rules with a fake robot: what a worker's answer leads to, and when "done" is refused."""
import re

from team import manipulation, master, parse
from team.prompts import (MANIPULATION_ACTION, MANIPULATION_CHECK_SPOT, MANIPULATION_DESCRIBE_SPOT, MASTER_FIRST_TURN,
                          MASTER_NEXT_TURN, PERCEPTION_ANSWER, VERIFICATION_ANSWER)

FILL = {"message": "m", "state": "s", "pictures": "p", "object": "apple", "size": "1 mm", "where": "w"}


def test_every_prompt_fills(make_team):
    """No placeholder is left unfilled, and the robot record sits inside its block."""
    team = make_team()
    for body in (MASTER_FIRST_TURN, MASTER_NEXT_TURN, MANIPULATION_ACTION, MANIPULATION_DESCRIBE_SPOT,
                 MANIPULATION_CHECK_SPOT, PERCEPTION_ANSWER, VERIFICATION_ANSWER):
        team.ask(body, [], fill=FILL, blind=body in (PERCEPTION_ANSWER, VERIFICATION_ANSWER))
        text = team.gemma.prompts[-1]
        assert not re.findall(r"\{[a-z_]+\}", text), body[:40]
        if "<ROBOT RECORD>" in body:
            assert "<ROBOT RECORD> what the robot did and measured\nThis request:" in text


def test_blind_workers_read_only_the_user(make_team):
    team = make_team()
    team.note("master", "manipulation", "CLAIM-42: it is placed")
    team.ask(VERIFICATION_ANSWER, [], fill=FILL, blind=True)
    assert "CLAIM-42" not in team.gemma.prompts[-1]
    assert "user -> master: put the jello box" in team.gemma.prompts[-1]


def test_the_examples_in_the_prompts_parse():
    for line in re.findall(r"^(?:move|pick|report)\b.*$", MANIPULATION_ACTION, re.M):
        assert parse.action(line) is not None


def test_moving_the_held_object_puts_it_down(make_team):
    """The jello failure of 2026-11-22: holding the jello box, the worker wrote "move: jello -> cheez-it" three times
    and the robot refused each time. Now a move of the held object puts it down."""
    team = make_team(answers=["move: jell-o mix box (#7) -> red cheez-it box (#3)\nwhy: asked",
                              "on the middle of the box top", "box: 100, 100, 300, 300 | top", "fine: right place",
                              "verification says: on the cheez-it"], held=7)
    status, outcome = manipulation.handle(team, "Put it on the red cheez-it box.")
    assert status == "done" and outcome.action == "move" and outcome.ok
    assert ("plan_move", 7, 3, False, False) in team.robot.calls


def test_a_move_line_without_arrow_is_a_form_error(make_team):
    """The water-bottle run of 2026-11-22: "move: table by blue serving tray (#1)" got "'' is not exactly one listed
    object" seven times. Now the reply names the missing "->"."""
    team = make_team(answers=["move: table by blue serving tray (#1)", "report: stuck"], held=8)
    manipulation.handle(team, "Put the milk carton in the tray.")
    assert "robot -> manipulation: Nothing was moved: the move line has no '->'. The form is: move: <object> -> <destination>." \
        in team.conversation.lines
    assert not [c for c in team.robot.calls if c[0] in ("plan_move", "carry_out")]


def test_moving_another_object_while_holding_is_refused_to_the_worker(make_team):
    team = make_team(answers=["move: red cheez-it box -> tan storage basket", "report: holding the jello box"], held=7)
    status, outcome = manipulation.handle(team, "Put the cheez-it in the basket.")
    assert status == "master"
    assert any("not done (the gripper already holds another object)" in line for line in team.conversation.lines)
    assert not [c for c in team.robot.calls if c[0] == "plan_move"]


def test_removed_actions_reach_the_master_as_words(make_team):
    team = make_team(answers=["place: red cheez-it box"])
    status, outcome = manipulation.handle(team, "Put it on the red cheez-it box.")
    assert status == "master" and outcome is None
    assert team.conversation.lines[-1] == "manipulation -> master: place: red cheez-it box"


def test_unlisted_names_are_not_guessed(make_team):
    team = make_team(answers=["pick: cheezit", "report: cannot name it"])
    manipulation.handle(team, "Pick up the cheez-it and hold it.")
    assert ("pick", 3) not in team.robot.calls
    assert any("'cheezit' is not exactly one listed object" in line for line in team.conversation.lines)


def test_pick_holds_and_the_worker_reports(make_team):
    team = make_team(answers=["pick: jell-o mix box", "pick: jell-o mix box", "report: the jell-o mix box is held, as asked"])
    status, outcome = manipulation.handle(team, "Pick up the jell-o box and hold it.")
    assert status == "master" and team.robot.held == 7
    assert team.robot.calls.count(("pick", 7)) == 1  # the first pick line was held back, the repeat executed
    assert any(line.startswith("robot -> manipulation: pick jell-o mix box (#7): done") for line in team.conversation.lines)


def test_a_blocked_put_down_keeps_the_worker_acting(make_team):
    team = make_team(answers=["move: jell-o mix box -> red cheez-it box", "middle", "box: 1, 1, 2, 2 | x", "fine: ok",
                              "report: blocked at the rim"], held=7)
    team.robot.carry_ok = False
    status, outcome = manipulation.handle(team, "Put it on the red cheez-it box.")
    assert status == "master" and outcome.kind == "blocked"
    assert any(line.startswith("robot -> manipulation: move jell-o mix box (#7) -> red cheez-it box (#3): not done (lower: contact)")
               for line in team.conversation.lines)


def test_done_is_refused_while_an_object_is_on_its_way(make_team):
    team = make_team(held=7)
    team.conversation.record(team.robot._outcome("move", False, "blocked", "lower: contact", object_id=7, target_id=3), team.names)
    assert master.check(team, parse.Message("done", "placed")).startswith("Not done: the gripper still holds the jell-o mix box (#7).")
    assert master.check(team, parse.Message("stop", "cannot")) is None


def test_done_is_accepted_when_holding_was_asked(make_team):
    team = make_team(held=7)
    team.conversation.record(team.robot._outcome("pick", True, "done", "held", object_id=7), team.names)
    assert master.check(team, parse.Message("done", "the jello box is held")) is None
    assert master.check(make_team(held=None), parse.Message("done", "placed")) is None


def test_master_turn_retries_a_refused_done(make_team):
    team = make_team(answers=["done: it is on the cheez-it", "to manipulation: Put the jell-o mix box on the red cheez-it box."], held=7)
    message, _ = master.next_message(team, think=False)
    assert message.to == "manipulation"
    assert "Not done: the gripper still holds" in team.gemma.prompts[-1]


def test_every_call_uses_the_temperature_setting(make_team, monkeypatch):
    import settings
    team, options = make_team(), []
    team.gemma.ask = lambda text, images=(), **o: options.append(o) or "report: x"
    monkeypatch.setattr(settings, "TEMPERATURE", 0.3)
    team.ask(MASTER_NEXT_TURN, [])
    team.ask(MASTER_NEXT_TURN, [], temperature=0.0)  # a caller can still ask for greedy decoding
    assert [o["temperature"] for o in options] == [0.3, 0.0]


def test_a_bare_pick_waits_until_the_destination_is_resolved(make_team):
    """A pick in a message that asks for a transfer does not lift the object: the worker writes the move instead."""
    team = make_team(answers=["pick: jell-o mix box", "report: it has to go in the bin first"])
    status, _ = manipulation.handle(team, "Put the jell-o box in the bin.")
    assert status == "master" and team.robot.held is None and ("pick", 7) not in team.robot.calls
    assert any("pick only lifts the jell-o mix box" in line for line in team.conversation.lines)
