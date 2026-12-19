"""The verification worker: describes what really stands where, without being told what the team believes.

After every release, and whenever the master asks, it gets a new table picture (the arm out of the way) and a
close-up of the destinations used in this request. Next to its description the robot adds its measured placement
check for every object it put down.
"""
import time

from team import parse
from team.prompts import VERIFICATION_ANSWER


def describe(team, message, started=None):
    """The whole table and a close-up of the destinations, from the same picture; only the user's words go with it."""
    started = started or time.monotonic()
    boxes = [team.robot.boxes[oid] for oid in team.places if oid in team.robot.boxes]
    picture = team.rgb
    if boxes:
        picture = team.robot.zoom((min(b[0] for b in boxes), min(b[1] for b in boxes),
                                   max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)), 60)[0]
    images = [team.rgb] if picture is team.rgb else [team.rgb, picture]
    answer = team.ask(VERIFICATION_ANSWER, images, fill={"message": message}, name="verification.answer", blind=True,
                      max_new_tokens=200)
    team.note("verification", "master", answer, started)
    team.verdicts = {}  # this look's verdicts: [measured, visual] per object (placement_check adds the measured one)
    for written, verdict in parse.verdicts(answer):  # recorded for the study (V1, V2); the master reads the answer
        object_id = parse.resolve(written, team.names, team.objects)
        team.robot.log("verification_verdict", object_id=object_id, name=written, verdict=verdict)
        if object_id is not None:
            team.verdicts.setdefault(object_id, [None, None])[1] = verdict


def placement_check(team, object_id, support):
    """The robot's measured check for one object it put down, into the record and the conversation."""
    placed, detail = team.robot.placement_check(object_id, support)
    team.verdicts.setdefault(object_id, [None, None])[0] = placed
    team.robot.log("depth_check", object_id=object_id, support=support, verdict=placed, detail=detail)  # C1
    text = f"Measured placement check for {team.names.get(object_id, 'object')} (#{object_id}): {detail}"
    team.conversation.record_check(text)
    team.note("robot", "master", text)
    return placed


def check(team, message):
    """The master asks for a look: a new picture, a description, and the measured check of everything put down."""
    started = time.monotonic()
    team.look()
    describe(team, message, started)
    for object_id, support in dict(team.conversation.placed()).items():
        placement_check(team, object_id, support)


def agreed(team):
    """Every object put down in this request is in place by both checks of the latest look: the fresh measurement
    (placement_check True) and the verification worker's own verdict ("in place")."""
    placed = [object_id for object_id, _ in team.conversation.placed()]
    return bool(placed) and all(team.verdicts.get(object_id) == [True, "in place"] for object_id in placed)
