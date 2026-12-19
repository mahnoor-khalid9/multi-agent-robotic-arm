"""The perception worker: names each newly measured object, and answers the master's questions about the table."""
import time

from team import parse
from team.prompts import PERCEPTION_ANSWER, PERCEPTION_NAME_OBJECT

NAMING_ATTEMPTS = 2  # an object that could not be named is tried once more in a later picture


def name_new_objects(team):
    """One short Gemma call per object not named yet, on its close-up."""
    attempts = team.naming_attempts
    for oid, o in team.objects.items():
        unnamed = team.names.get(oid, "").startswith("unidentified object ")
        if oid in team.names and not (unnamed and attempts.get(oid, 0) < NAMING_ATTEMPTS):
            continue
        started = time.monotonic()
        reply = team.ask(PERCEPTION_NAME_OBJECT.format(size=team.size(oid)), images=[o["crop"]], max_new_tokens=24,
                          name="perception.name_object")
        attempts[oid] = attempts.get(oid, 0) + 1
        team.names[oid] = parse.object_name(reply) or f"unidentified object {oid}"
        team.say("naming", f"a {team.names[oid]}, {team.size(oid)}", started)
    # An object the blind naming could not name stays measured (obstacle geometry) but is not listed: an unresolved
    # identity never becomes a manipulation target (meat-off-grill run 2026-12-15: the grill lid was taken for the meat).
    team.objects = {oid: o for oid, o in team.objects.items()
                    if not team.names.get(oid, "").startswith("unidentified object ")}


def answer(team, message):
    """The master asks about the table; the worker answers from the picture and the measured facts."""
    started = time.monotonic()
    team.note("perception", "master", team.ask(PERCEPTION_ANSWER, [team.rgb], fill={"message": message}, name="perception.answer",
                                               blind=True, max_new_tokens=150), started)
