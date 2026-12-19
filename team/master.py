"""The master: one turn. It reads the picture, the measured facts, the conversation and the robot record, and
writes ONE message: to a worker, to the user, done or stop.

The only checks here are structural (rules of the form, and the robot's measured state); what the user means and
what to do next is the master's decision.
"""
import time

from team import parse
from team.prompts import MASTER_FIRST_TURN, MASTER_NEXT_TURN, MASTER_REPAIR, MASTER_ROLE


def next_message(team, think):
    """(Message, when it started). think: reason step by step first (at the start, after a problem and after a user
    answer). An answer without a message line, or one that fails a check, is asked once more."""
    body = MASTER_FIRST_TURN if len(team.conversation.lines) == 1 else MASTER_NEXT_TURN
    more = ""
    for thinking in (True, False) if think else (False, False):
        started = time.monotonic()
        name = "master.first_turn" if body is MASTER_FIRST_TURN else "master.next_turn"
        answer = team.ask(body, [team.rgb], more=more, system=MASTER_ROLE, thinking=thinking, max_new_tokens=400, name=name)
        message = parse.message(answer)
        if message is not None:
            if message.plan:
                team.note("master", "all", message.plan, started)
            problem = check(team, message)
            if problem is None:
                return message, started
            team.say("supervisor check", problem)
            more = "\n\n" + problem
        elif body is MASTER_FIRST_TURN and parse.plan_only(answer):  # a plan without a message: keep it, ask for the message
            team.note("master", "all", parse.plan_only(answer), started)
            body = MASTER_NEXT_TURN
        else:
            team.say("master", f"(no message line) {answer}", started)
            more = MASTER_REPAIR
    return parse.Message("stop", more.strip() or "the master did not give a usable answer"), time.monotonic()


def check(team, message):
    """Why this message cannot be accepted, from measured state only, or None.

    "done" while the gripper still holds an object is accepted only when the last thing done with that object was
    picking it up (a request to hold it). Otherwise the object is still on its way, and "done" would be false."""
    held = team.robot.holding()
    if message.to == "done" and held is not None:
        last = team.conversation.last_outcome_for(held)
        if last is None or not (last.action == "pick" and last.ok):
            return (f"Not done: the gripper still holds the {team.names.get(held, 'object')} (#{held}). "
                    f"{team.robot.state().text(team.names)}")
    return None
