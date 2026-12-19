"""A refused action line is not tried again under unchanged conditions; the refusal says what to write instead.

The run of 2026-12-18 18:06: holding the steak, the worker wrote "move: red steak (#4) -> table by clear counter
space" twelve times; each was refused ("not exactly one listed object"), and the refusal did not say what would work.
A replay of that call changed the answer to "-> table" in 4 of 5 samples once the refusal gave the exact line."""
from team import manipulation
from team.prompts import VERIFICATION_ANSWER

BAD = "move: jell-o mix box (#7) -> table by clear counter space\nwhy: a clear spot"


def test_refusal_gives_the_exact_table_line(make_team):
    team = make_team(answers=[BAD], held=7)
    team.refused = {}
    manipulation.act(team, "put it on the clear counter space", False)
    assert team.conversation.lines[-1].endswith("write exactly: move: jell-o mix box (#7) -> table")
    team = make_team(answers=["move: jell-o mix box (#7) -> chopping board\nwhy: asked"], held=7)
    team.refused = {}
    manipulation.act(team, "put it on the chopping board", False)
    assert "-> table" not in team.conversation.lines[-1]  # an object destination is never redirected to the table


def test_the_same_refused_line_goes_to_the_master_not_the_robot(make_team):
    team = make_team(answers=[BAD, BAD, BAD, BAD], held=7)
    status, outcome = manipulation.handle(team, "put it on the clear counter space")
    asked = [p for p in team.gemma.prompts if "You choose the robot's ONE next action" in p]
    assert (status, outcome, len(asked)) == ("master", None, 2)  # refused once, then escalated: not 4 tries
    assert team.conversation.lines[-1].startswith("robot -> master: The manipulation worker wrote an action again")
    assert team.robot.calls == []  # the robot never planned or moved for it
    team.ask(VERIFICATION_ANSWER, [], fill={"message": "look"}, blind=True)
    assert "wrote an action again" not in team.gemma.prompts[-1]  # the verification worker stays blind to it


def test_a_relevant_change_allows_the_line_again(make_team):
    team = make_team(held=7)
    before = manipulation.conditions(team)
    team.note("user", "master", "the clear part near the front edge")  # a clarification
    assert manipulation.conditions(team) != before
    before = manipulation.conditions(team)
    team.robot.held = None  # the robot's state
    assert manipulation.conditions(team) != before
    before = manipulation.conditions(team)
    team.objects[3] = dict(team.objects[3], x=-500)  # the measured scene
    assert manipulation.conditions(team) != before
    before = manipulation.conditions(team)
    team.names[3] = "cracker box"  # a renamed object
    assert manipulation.conditions(team) != before


def test_master_is_told_the_table_is_a_destination():
    from team.prompts import MASTER_ROLE
    assert "a free part of the table itself" in MASTER_ROLE
