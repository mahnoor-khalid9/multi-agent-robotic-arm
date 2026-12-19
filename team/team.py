"""What the master and its workers share: the robot, the conversation, the current pictures and measured objects,
and the one way to ask Gemma.
"""
import time

import settings
from team import perception
from team.conversation import Conversation


class Team:
    def __init__(self, gemma, robot, ask_user, say):
        self.gemma, self.robot, self.ask_user, self.say = gemma, robot, ask_user, say
        self.conversation = Conversation(say)
        self.names = robot.names       # {id: name}, shared with the robot, which publishes them with the scene
        self.objects = {}              # the last measured scene: {id: sizes, position, hollow, crop}
        self.rgb = self.wrist = None   # the table picture; the wrist picture while the gripper holds an object
        self.scene_ready = False
        self.places = []               # destinations put on this request (the verification close-up shows them)
        self.verdicts = {}             # the latest look: object id -> [measured check, visual verdict]
        self.refused = {}              # this master message's refused action lines (manipulation.act)
        self.pick_asked = set()        # this master message's objects whose bare pick was held back once (manipulation.act)
        self.naming_attempts = {}      # {id: naming calls so far}, for objects that could not be named
        self.probe = None              # evaluation only (run.py --truth): logs the true poses after a release

    # ------------------------------------------------------------------ the scene
    def look(self):
        """A new table picture. With the gripper empty the scene is measured and new objects are named. While the
        gripper holds an object it is not: the arm is in view and the held object touches what it stands over, and a
        new measurement would merge them into one unknown object. The last measured scene and its names stay; the
        workers get a plain table picture and a wrist picture instead."""
        started = time.monotonic()
        if self.robot.holding() is not None:
            self.rgb, self.wrist = self.robot.pictures()
            self.say("robot", "new table and wrist pictures; the scene is not re-measured while the gripper holds an object", started)
            return
        self.wrist = None
        self.scene_ready = False
        self.rgb, _, self.objects = self.robot.look()
        self.say("robot", f"new table picture: {len(self.objects)} objects outlined and measured", started)
        perception.name_new_objects(self)
        self.robot.publish_names(self.names)
        self.record_objects()
        self.scene_ready = True

    def record_objects(self):
        """For the study's records: the measured objects' ids, names and positions (fault-tree labels map them)."""
        self.robot.log("measured_objects", objects={str(oid): {"name": self.names.get(oid, ""), "x_mm": o.get("x"),
                                                              "y_mm": o.get("y")} for oid, o in self.objects.items()})

    def ensure_scene(self, republish=False):
        """Look again when the scene is missing or out of date. Returns True when a new picture was measured."""
        if self.robot.holding() is not None and self.scene_ready:
            return False  # keep the measured scene while an object is held (see look())
        if not self.scene_ready or not self.robot.scene_is_current():
            self.look()
            return True
        if republish:
            self.robot.reuse_scene()
        return False

    def size(self, oid):
        o = self.objects[oid]
        return f"{o['width']} x {o['length']} mm, {o['height']} mm tall"

    def facts(self, positions=True):
        """The measured objects, one per line, each with its name and id; workers refer to objects by exactly these.
        The manipulation worker gets them without positions: it has to look at the picture."""
        lines = [f"- {self.names[oid]} (#{oid}): {self.size(oid)}" + (f", middle at x {o['x']:+d}, y {o['y']:+d} mm" if positions else "")
                 + (f", open on top, {o['hollow']} mm deep inside" if o.get("hollow", 0) > 10 else "")
                 for oid, o in sorted(self.objects.items())]
        held = self.robot.holding()
        return "\n".join(lines + [f"In the gripper: {self.names.get(held, 'an object') if held is not None else 'nothing'}"])

    # ------------------------------------------------------------------ talking
    def note(self, speaker, to, text, started=None):
        self.conversation.note(speaker, to, text, started)

    def report(self, outcome, to):
        """The robot's Outcome, into the record and the conversation (a fault is also a fault-tree record, R1)."""
        self.conversation.record(outcome, self.names)
        if not outcome.ok:
            self.robot.log("ft", event="R1", action=outcome.action, object_id=outcome.object_id,
                           target_id=outcome.target_id, detail=f"{outcome.kind}: {outcome.reason}")
        self.note("robot", to, outcome.text(self.names))

    def ask(self, body, images, fill=None, blind=False, more="", name="", **options):
        """One Gemma call. A prompt with {talk} is filled with the measured facts, the conversation (only the user's
        lines for a blind, checking worker) and the robot record; the full text is saved in the event log."""
        text = body
        if "{talk}" in body:
            text = body.format(facts=self.facts(), things=self.facts(False), talk=self.conversation.talk(users_only=blind),
                               memory=self.conversation.render(), **(fill or {}))
        text += more
        log = getattr(self.gemma, "log", None)
        if log is not None:
            log("prompt", name=name, text=text, system=options.get("system") or "", thinking=options.get("thinking", False))
        options.setdefault("temperature", settings.TEMPERATURE)
        return self.gemma.ask(text, images=images, **options).strip()
