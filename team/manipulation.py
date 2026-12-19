"""The manipulation worker: for one master message it acts, from whatever state the robot is in, until the job of
the message is done or it reports back. Holding an object is a state to act from, not a reason to stop.

One action at a time (at most MAX_ACTIONS per message): move (an object from the table, or the one in the gripper,
to a destination), pick (only to hold an object), report. For a move the worker then chooses the exact spot in a
close-up of the destination: it describes the spot, draws a box around it, the robot plans the nearest safe place
and outlines it, and the worker accepts it or says where instead (at most MAX_CORRECTIONS corrections). Code checks
only the answer's form, exact names and the robot's measured state.

handle() returns (status, last Outcome or None):
    "done"    the message's job is done (an object was put down and checked)
    "master"  the master decides what happens next (a report, a failure, the action budget used up)
    "end"     the request cannot go on: the arm cannot get ready, or the measured scene cannot be used
"""
import time

from robot.outcome import preview_text
from team import parse, verification
from team.prompts import (MANIPULATION_ACTION, MANIPULATION_CHECK_SPOT, MANIPULATION_DESCRIBE_SPOT,
                          MANIPULATION_DRAW_SPOT)

MAX_ACTIONS = 4      # robot actions for one master message
MAX_CORRECTIONS = 2  # times the worker may move an outlined spot

ENDS_REQUEST = ("refused_scene", "refused_preparation")


def handle(team, message, best_effort=False):
    """One master message: the worker's actions (at most MAX_ACTIONS). Returns (status, the last Outcome)."""
    first = len(team.conversation.outcomes)
    try:
        return _handle(team, message, best_effort)
    finally:
        record_retries(team, team.conversation.outcomes[first:])


def record_retries(team, outcomes):
    """For the study (fault tree W2): after each robot-reported fault in this message, did the worker's own further
    actions put that object where it was going? Recorded, never acted on."""
    for k, fault in enumerate(outcomes):
        if fault.ok or any(not o.ok and o.object_id == fault.object_id for o in outcomes[k + 1:]):
            continue  # only the last fault for each object
        tries = sum(1 for o in outcomes if o.object_id == fault.object_id and o.action in ("move", "pick"))
        recovered = any(o.ok and o.action == fault.action for o in outcomes[k + 1:] if o.object_id == fault.object_id)
        team.robot.log("ft", event="W_recovered" if recovered else "W2", action=fault.action, object_id=fault.object_id,
                       target_id=fault.target_id, detail=f"{tries} attempts on this object in this message")


def _handle(team, message, best_effort=False):
    robot = team.robot
    team.refused = {}  # this message's refused action lines: (line, conditions) -> the robot's reason
    team.pick_asked = set()
    if robot.holding() is None:
        outcome = robot.prepare()
        if not outcome.ok:
            team.report(outcome, "master")
            return "end", outcome
        team.ensure_scene()
        outcome = robot.check_scene()
        if outcome is not None:
            team.report(outcome, "master")
            return "end", outcome
    last = None
    for _ in range(MAX_ACTIONS):
        status, outcome = act(team, message, best_effort)
        last = outcome or last
        if status != "continue":
            return status, last
    team.note("robot", "master", f"The manipulation worker used its {MAX_ACTIONS} actions for this message. "
                                 + robot.state().text(team.names))
    return "master", last


def act(team, message, best_effort):
    """One action. Returns (status, Outcome or None); status "continue": the worker goes on from the new state."""
    robot, names = team.robot, team.names
    pictures = "The first picture shows the table through the overhead camera." + (
        " The second picture is from the wrist camera, looking down between the fingers." if team.wrist is not None else "")
    started = time.monotonic()
    answer = team.ask(MANIPULATION_ACTION, [team.rgb] + ([team.wrist] if team.wrist is not None else []), max_new_tokens=120,
                      name="manipulation.action",
                      fill={"message": message, "state": robot.state().text(names), "pictures": pictures})
    action = parse.action(answer)
    if action is None or action.verb == "report":  # not an action: the worker is telling the master something
        team.note("manipulation", "master", action.text if action else answer, started)
        return "master", None
    team.note("manipulation", "robot", answer, started)
    key = (action.verb, parse.plain(action.source), parse.plain(action.target), action.on_table, action.complete,
           conditions(team))
    if key in team.refused:  # the same line, with nothing relevant changed since the robot refused it
        team.note("robot", "master", f"The manipulation worker wrote an action again that the robot had refused, with "
                                     f"nothing changed since ({team.refused[key]}). It was not tried again.")
        return "master", None
    if not action.complete:
        team.refused[key] = "the move line has no '->'"
        team.note("robot", "manipulation", "Nothing was moved: the move line has no '->'. "
                                           "The form is: move: <object> -> <destination>.")
        return "continue", None
    picked = parse.resolve(action.source, names, team.objects)
    if picked is None:
        team.refused[key] = f"'{action.source}' is not exactly one listed object"
        return unresolved(team, action.source)

    if action.verb == "pick":
        if picked not in team.pick_asked:  # a hold must not start a transfer whose destination was never resolved
            team.pick_asked.add(picked)
            team.note("robot", "manipulation", f"Nothing was moved yet: pick only lifts the {names[picked]} and keeps "
                      "holding it. If the message asks to put it somewhere, write the move with its destination instead "
                      "(the robot resolves the destination and plans the whole transfer before the arm moves). To only "
                      "hold it, write the same pick again.")
            return "continue", None
        team.robot.log("worker_action", verb="pick", object_id=picked, target_id=None, on_table=False,
                       message_ids=parse.mentioned(message, names))
        outcome = robot.pick(picked)
        to_worker = outcome.ok or outcome.kind == "refused_state"
        team.report(outcome, "manipulation" if to_worker else "master")
        team.look()
        return ("continue" if to_worker else "master"), outcome

    anywhere = action.on_table and not action.target  # "-> table": the table itself, no object beside the spot
    near = None if anywhere else parse.resolve(action.target, names, team.objects)
    if near is None and not anywhere:
        team.refused[key] = f"'{action.target}' is not exactly one listed object"
        return unresolved(team, action.target, action)
    team.robot.log("worker_action", verb="move", object_id=picked, target_id=near, on_table=action.on_table,
                   message_ids=parse.mentioned(message, names))
    if near == picked:
        team.refused[key] = "an object cannot be put down on or by itself"
        team.note("robot", "manipulation", f"Nothing was moved: the {names[picked]} cannot be put down on or by itself.")
        return "continue", None
    refusal = robot.check_move(picked, near, action.on_table)
    if refusal is not None:
        team.refused[key] = refusal.reason
        team.report(refusal, "manipulation")
        return "continue", refusal
    return put(team, picked, near, action.on_table, best_effort)


def unresolved(team, text, action=None):
    """A name that is not exactly one listed object. When the worker chose the table and only the thing beside the spot
    is not listed, the robot gives the exact line for the table itself (action: the move whose neighbour failed)."""
    listed = "; ".join(f"{team.names[oid]} (#{oid})" for oid in sorted(team.objects))
    hint = (f" To put it on a free part of the table, write exactly: move: {action.source} -> table"
            if action is not None and action.on_table else "")
    team.note("robot", "manipulation", f"Nothing was moved: '{text}' is not exactly one listed object. Listed: {listed}.{hint}")
    return "continue", None


def conditions(team):
    """What a refused action line depends on: the robot's state (gripper, held object, HOME), the measured scene (ids,
    names, positions) and the user's words so far (a clarification). When any of them changes, the line may be tried
    again."""
    scene = tuple(sorted((oid, team.names.get(oid), o.get("x"), o.get("y")) for oid, o in team.objects.items()))
    users = sum(line.startswith("user -> ") for line in team.conversation.lines)
    return team.robot.state().text(team.names), scene, users


def put(team, picked, near, on_table, best_effort):
    """Choose the exact spot with the worker in a close-up, then carry the object there (picking it up first unless
    it is already held). Returns (status, Outcome)."""
    robot, names = team.robot, team.names
    fill = {"object": names[picked], "size": team.size(picked)}
    if near is None:  # the table itself: the whole table picture
        where = "a free part of the table"
        h, w = robot.eyes.view.rgb.shape[:2]
        picture, view = robot.zoom((0, 0, w, h))
    else:
        x, y, bw, bh = robot.boxes[near]
        if on_table:
            where = f"the free table by the {names[near]}"
        else:
            where = f"the {names[near]}, " + ("inside it" if team.objects[near].get("hollow", 0) > 10 else "on top of it")
        picture, view = robot.zoom((x, y, x + bw, y + bh), 110 if on_table else 0)
    fill["where"] = where
    team.note("robot", "manipulation", f"The {names[picked]} ({team.size(picked)}) goes to {where}. "
                                       "Your next picture is a close-up of that place.")
    plan, shown = None, picture
    if near is None:  # the robot proposes a free spot (no pointing); the worker checks it below and may point elsewhere
        plan, refusal = robot.plan_move(picked, None, True, None, None, best_effort)
        if refusal is not None:
            team.report(refusal, "master")
            team.look()
            return ("end" if refusal.kind in ENDS_REQUEST else "master"), refusal
        shown, off, why = robot.preview(plan, picture, view)
        team.note("robot", "manipulation", preview_text(names[picked], off, why, best_effort))
    for turn in range(MAX_CORRECTIONS + 1):
        started = time.monotonic()
        answer = " ".join(team.ask(MANIPULATION_CHECK_SPOT if plan else MANIPULATION_DESCRIBE_SPOT, [shown],
                                   name="manipulation.check_spot" if plan else "manipulation.describe_spot",
                                   fill=fill, max_new_tokens=80).split())
        team.note("manipulation", "robot", answer, started)
        words = parse.line(answer, "move it") if plan else answer
        if words is None:
            break  # the worker accepts the outlined place
        place, said = point(team, MANIPULATION_DRAW_SPOT.format(words=words, **fill), picture)
        new, refusal = (None, None) if place is None else robot.plan_move(
            picked, near, on_table, view[0] + (place[0] + place[2]) / 2 * view[2],
            view[1] + (place[1] + place[3]) / 2 * view[3], best_effort)
        if refusal is not None and refusal.kind in ENDS_REQUEST:
            team.report(refusal, "master")
            return "end", refusal
        if refusal is not None and refusal.kind == "refused_pickup":  # another place cannot fix a blocked grasp
            team.report(refusal, "master")
            return "master", refusal
        if new is None:
            if refusal is None:
                team.note("robot", "manipulation", f"No box could be read in '{said}'.")
            if plan is not None:  # a correction that cannot be done: the outlined place stays
                if refusal is not None:
                    team.report(refusal, "manipulation")
                break
            if turn == 0:  # the worker hears why and chooses once more
                if refusal is not None:
                    team.report(refusal, "manipulation")
                continue
            if refusal is not None:
                team.report(refusal, "master")
            team.look()
            return "master", refusal
        plan = new
        shown, off, why = robot.preview(plan, picture, view)
        team.note("robot", "manipulation", preview_text(names[picked], off, why, best_effort))
    outcome = robot.carry_out(plan)
    if outcome.ok:
        team.report(outcome, "master")
        return after_release(team, outcome, None if on_table else near, near), outcome
    held = robot.holding() == picked
    team.report(outcome, "manipulation" if held else "master")
    team.look()  # the table has changed, also when the move failed partway
    return ("continue" if held else "master"), outcome  # still in the fingers: the worker sees it and chooses


def point(team, prompt, picture):
    """Gemma draws a box in a picture. Returns (the box as fractions of the picture or None, its answer)."""
    started = time.monotonic()
    answer = team.ask(prompt, [picture], max_new_tokens=60, name="manipulation.draw_spot")
    team.say("manipulation points", answer, started)
    return parse.box(answer, "box"), answer


def after_release(team, outcome, support, near=None):
    """Act, look, report: a new table picture, an independent look at the place, and the measured check."""
    team.look()
    if team.probe is not None:  # evaluation only: the true poses now (the agents never read them)
        team.probe(object_id=outcome.object_id, target_id=outcome.target_id, on_table=outcome.on_table)
    place = near if near is not None else support
    if place is not None:
        team.places += [place] if place not in team.places else []
        verification.describe(team, f"Where is the {team.names[outcome.object_id]} now, and what stands in or on "
                                    f"the {team.names[place]}?")
    else:  # the table itself: the whole table is the place to look at
        verification.describe(team, f"Where is the {team.names[outcome.object_id]} now?")
    verification.placement_check(team, outcome.object_id, support)
    return "done"
