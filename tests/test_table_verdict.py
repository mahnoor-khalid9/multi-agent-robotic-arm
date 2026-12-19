"""The measured verdict for the table itself as a destination (robot/evidence.py), and the end of the request when
the measured check and the verification worker agree again (team/supervisor.py).

The loop of 2026-12-18: the steak stood on the table, the verification worker said "in place" every time, but the
measured check had no verdict for a table destination, so the master asked for the same check five times."""
from types import SimpleNamespace

import numpy as np

from agent.tools.verification import VerificationTools
from robot.evidence import placement_evidence
from robot.outcome import Outcome, RobotState
from team import parse, supervisor, verification
from team.supervisor import Supervisor

STEAK, CHICKEN = 5, 2


def measured(centre, support_z=0.0, footprint=(0.05, 0.10)):
    return {"centre": [*centre, support_z + 0.008], "extents": list(footprint), "footprint": list(footprint),
            "support_z": support_z, "top_z": support_z + 0.017, "yaw_deg": 0.0, "support_confident": True}


def eyes_with(steak, chicken=None, held=None, finger_deg=0.0):
    library = SimpleNamespace(rel=SimpleNamespace(relation_check_max_gap_m=0.15))
    library.relation_holds = lambda target, anchor, relation: VerificationTools.relation_holds(library, target, anchor, relation)
    library.held_object, library.OPEN_FINGER_DEG = held, 2.0
    library.bridge = SimpleNamespace(finger=lambda: np.radians(finger_deg))
    views = {1: steak} | ({2: chicken} if chicken else {})
    ids = {1: STEAK} | ({2: CHICKEN} if chicken else {})
    return SimpleNamespace(t=library, objects={oid: {} for oid in ids.values()}, names={STEAK: "red steak", CHICKEN: "chicken leg"},
                           view=SimpleNamespace(object_ids=ids, measured=views))


def test_table_verdict_from_fresh_measurement():
    ok, why = placement_evidence(eyes_with(measured((0.0, 0.388))), STEAK, None)
    assert ok is True and "table top" in why
    assert placement_evidence(eyes_with(measured((0.0, 0.388)), held=STEAK), STEAK, None)[0] is False  # not released
    assert placement_evidence(eyes_with(measured((0.0, 0.388)), finger_deg=30.0), STEAK, None)[0] is False  # fingers shut
    assert placement_evidence(eyes_with(measured((-0.31, 0.46), support_z=0.35)), STEAK, None)[0] is False  # still on the grill


def test_table_verdict_checks_the_spatial_constraint():
    steak = measured((0.0, 0.388))
    assert placement_evidence(eyes_with(steak), STEAK, None, mark=np.array([0.05, 0.40]))[0] is True
    assert placement_evidence(eyes_with(steak), STEAK, None, mark=np.array([0.30, 0.40]))[0] is False  # 300 mm from the mark
    near, far = measured((0.12, 0.388), footprint=(0.07, 0.07)), measured((0.45, 0.388), footprint=(0.07, 0.07))
    assert placement_evidence(eyes_with(steak, near), STEAK, None, beside=CHICKEN)[0] is True
    assert placement_evidence(eyes_with(steak, far), STEAK, None, beside=CHICKEN)[0] is False  # not by the chicken
    assert placement_evidence(eyes_with(steak), STEAK, None, beside=CHICKEN)[0] is None  # the chicken is not seen now


def run_with_checks(make_team, monkeypatch, looks, before=None):
    """The master asks the verification worker for the same check every turn; each look gives the next verdict pair.
    before: the verdicts of the look right after the release. Returns (status, text, looks used)."""
    team = make_team()
    boss = Supervisor(team.gemma, team.robot, team.ask_user, team.say)
    boss.team = team
    team.conversation.record(Outcome("move", True, "done", "", RobotState(None, True), STEAK, None, True), team.names)
    team.verdicts = {STEAK: before} if before else {}
    monkeypatch.setattr(supervisor.master, "next_message",
                        lambda team, think: (parse.Message("verification", "check the placement of the red steak (#5)"), 0.0))
    used = []

    def check(team, message):
        used.append(message)
        team.verdicts = {STEAK: looks[min(len(used), len(looks)) - 1]}
    monkeypatch.setitem(supervisor.WORKERS, "verification", check)
    status, text = boss._run()
    return status, text, len(used)


def test_agreeing_checks_end_the_loop(make_team, monkeypatch):
    status, text, used = run_with_checks(make_team, monkeypatch, [[True, "in place"]], before=[True, "in place"])
    assert (status, used) == ("COMPLETED", 1) and "agree" in text


def test_one_agreeing_look_alone_does_not_end_a_request(make_team, monkeypatch):
    # nothing agreed before the master's first check: that check may be part of a longer request, so it goes on
    status, _, used = run_with_checks(make_team, monkeypatch, [[True, "in place"]])
    assert (status, used) == ("COMPLETED", 2)


def test_disagreement_never_ends_the_request(make_team, monkeypatch):
    for pair in ([None, "in place"], [True, "cannot tell"], [False, "in place"]):
        status, _, used = run_with_checks(make_team, monkeypatch, [pair], before=pair)
        assert status != "COMPLETED" and used == supervisor.MAX_TURNS


def test_agreed_needs_every_object_put_down(make_team):
    team = make_team()
    for oid in (STEAK, CHICKEN):
        team.conversation.record(Outcome("move", True, "done", "", RobotState(None, True), oid, None, True), team.names)
    team.verdicts = {STEAK: [True, "in place"]}
    assert not verification.agreed(team)
    team.verdicts[CHICKEN] = [True, "in place"]
    assert verification.agreed(team)
