"""One user request, from the first master turn to done / stop: the master's messages go to the workers or the user,
within fixed budgets. Returns a status: COMPLETED (the master said done), STOPPED (it stopped, nothing moved),
FAILED (it stopped after the arm moved).

Budgets: MAX_TURNS master turns, MAX_QUESTIONS questions to the user, and the same problem (same action, object
and kind of outcome) at most MAX_SAME + 1 times.
A request also COMPLETES when the master asks the verification worker to check again after a look in which the
measured check and the worker's verdict both had every object put down in place, and both agree again.
"""
import time

from team import manipulation, master, parse, perception, verification
from team.team import Team

MAX_TURNS, MAX_QUESTIONS, MAX_SAME = 20, 3, 2

WORKERS = {"perception": perception.answer, "verification": verification.check}  # answer and return to the master


class Supervisor:
    def __init__(self, gemma, robot, ask_user, say):
        self.team = Team(gemma, robot, ask_user, say)

    @property
    def scene_ready(self):
        return self.team.scene_ready

    @scene_ready.setter
    def scene_ready(self, value):
        self.team.scene_ready = value

    def ensure_scene(self):
        return self.team.ensure_scene()

    def run(self, request):
        team = self.team
        team.robot.moved, team.places, team.verdicts = False, [], {}
        team.conversation.begin(request)
        team.note("user", "master", request)
        team.ensure_scene(republish=True)
        team.record_objects()  # the scene this request starts from (it may have been measured while idle)
        try:
            return self._run()
        finally:
            team.robot.log("request_record", request=request,
                           outcomes=[outcome.record() for outcome in team.conversation.outcomes],
                           facts=list(team.conversation.facts))

    def _run(self):
        team = self.team
        think, questions, failures = True, 0, {}
        for _ in range(MAX_TURNS):
            message, started = master.next_message(team, think)
            team.robot.log("master_message", to=message.to, text=message.text, ids=parse.mentioned(message.text, team.names))
            if message.to in ("done", "stop"):
                team.note("master", "user", message.text, started)
                return ("COMPLETED" if message.to == "done" else self._stopped()), message.text
            team.note("master", message.to, message.text, started)
            if message.to == "user":
                questions += 1
                if questions > MAX_QUESTIONS:
                    return "STOPPED", f"still unclear after {MAX_QUESTIONS} questions: {message.text}"
                started = time.monotonic()
                reply = team.ask_user(message.text)
                team.note("user", "master", reply, started)
                think = True
                continue
            if message.to in WORKERS:
                confirmed = message.to == "verification" and verification.agreed(team)
                WORKERS[message.to](team, message.text)
                if confirmed and verification.agreed(team):
                    # the master asked again for a check both checks had already passed, and they pass again: done
                    # (one agreeing look alone does not end it: other parts of the request may still be ahead)
                    text = "the measured check and the verification worker agree again: every object put down is in place"
                    team.robot.log("completed_on_agreement", detail=text)
                    team.note("robot", "user", text)
                    return "COMPLETED", text
                think = False
                continue
            status, outcome = manipulation.handle(team, message.text, message.best_effort)
            if status == "end":
                return self._stopped(), outcome.text(team.names)
            if status == "done":
                failures.clear()  # a completed physical action is progress
                think = False
                continue
            think = True
            if outcome is not None and not outcome.ok:  # fault tree: a problem the supervisor now has to repair (S3)
                team.robot.log("ft", event="escalated", action=outcome.action, object_id=outcome.object_id,
                               target_id=outcome.target_id, detail=outcome.kind)
            key = ((outcome.action, outcome.object_id, outcome.kind) if outcome is not None
                   else ("report", team.conversation.lines[-1]))
            failures[key] = failures.get(key, 0) + 1
            if failures[key] > MAX_SAME:
                return self._stopped(), f"the same problem came back {MAX_SAME + 1} times: {team.conversation.lines[-1]}"
        return self._stopped(), f"the limit of {MAX_TURNS} master turns is used up"

    def _stopped(self):
        return "FAILED" if self.team.robot.moved else "STOPPED"
