"""The robot: cameras, measurements and motion. Everything physical is here and nothing is decided here.

The team (team/) uses only this class. It wraps the library's tested code (segmentation, depth geometry, motion planner,
collision checks, executor) in three parts:
    seeing.Eyes      the measured scene, pictures and close-ups
    moving.Arm       executing: grip, carry out a move, hold a pick, HOME
    placing.Placer   planning: one grasp search for move and pick, the place for a move, showing that place
Every action returns an Outcome (outcome.py) and logs it as the event "outcome".
"""
from robot import library_hooks
from robot.evidence import placement_evidence
from robot.moving import Arm
from robot.placing import Placer
from robot.seeing import Eyes


class Robot:
    def __init__(self, tools):
        self.t = tools
        self.say = lambda who, text, started=None: None  # run.py puts its log function here
        say = lambda *args, **kwargs: self.say(*args, **kwargs)
        self.eyes = Eyes(tools, say)
        self.arm = Arm(tools, self.eyes, say)
        self.placer = Placer(tools, self.eyes, self.arm, say)
        self.places = {}  # object id -> (marked table place xy or None, table neighbour id or None), from its last move
        library_hooks.install(tools, self.eyes, self.placer)

    # ------------------------------------------------------------------ the measured scene
    @property
    def names(self):
        """{id: name}: written by the team's naming, published with every committed scene."""
        return self.eyes.names

    @property
    def objects(self):
        return self.eyes.objects

    @property
    def boxes(self):
        return self.eyes.boxes

    def look(self):
        """Measure the table: (plain picture, numbered picture, {id: measurements + close-up})."""
        return self.eyes.look()

    def scene_is_current(self):
        return self.eyes.is_current()

    def scene_problem(self):
        return self.eyes.problem()

    def publish_names(self, names):
        self.eyes.publish_names(names)

    def reuse_scene(self):
        self.eyes.reuse()

    def pictures(self):
        """(table picture, wrist picture or None) as they are now, without measuring."""
        return self.eyes.pictures()

    def zoom(self, box, around=0):
        return self.eyes.zoom(box, around)

    # ------------------------------------------------------------------ the robot's state
    def holding(self):
        """The id of the object in the gripper, or None (from the finger sensors)."""
        return self.t.held_object

    def state(self):
        return self.arm.state()

    @property
    def moved(self):
        return self.arm.moved

    @moved.setter
    def moved(self, value):
        self.arm.moved = value

    # ------------------------------------------------------------------ actions (each returns a logged Outcome)
    def prepare(self):
        """Open the gripper and go to HOME before a new pickup."""
        ready = self.arm.ready()
        if ready["ok"]:
            return self._report(self.arm.outcome("prepare", True, "done", ""))
        kind = "refused_scene" if self.eyes.problem() else "refused_preparation"
        return self._report(self.arm.outcome("prepare", False, kind, ready.get("reason") or "not ready"))

    def check_scene(self):
        """An Outcome when the measured scene cannot be used for motion (unresolved identities, releases not yet
        seen again), else None."""
        problem = self.eyes.problem()
        return self._report(self.arm.outcome("look", False, "refused_scene", problem)) if problem else None

    def check_move(self, object_id, target_id, on_table):
        """An Outcome when the gripper's state does not allow this move (it holds another object), else None.
        Checked before the spot is chosen, so no close-up is asked for in vain."""
        refusal = self.placer.state_refusal("move", object_id, target_id, on_table)
        return self._report(refusal) if refusal is not None else None

    def pick(self, object_id):
        """Grasp the object and lift it, to hold it: the same grasp search as a move."""
        plan, refusal = self.placer.plan_pick(object_id)
        if refusal is not None:
            return self._report(refusal)
        return self._report(self.arm.hold(plan))

    def plan_move(self, object_id, target_id, on_table, u, v, best_effort=False):
        """Plan, without moving, to put object_id (from the table, or the one in the gripper) at pixel (u, v) of the
        table picture: on or in target_id, or on the table next to it; u, v None: any free spot on the table (the
        robot chooses). Returns (plan, None) or (None, Outcome)."""
        plan, refusal = self.placer.plan_move(object_id, target_id, on_table, u, v, best_effort)
        return plan, (self._report(refusal) if refusal is not None else None)

    def preview(self, plan, picture, view):
        """(the close-up with the planned place outlined, mm from the marked spot, why it moved)."""
        shown, off_mm = self.placer.preview(plan, picture, view)
        return shown, off_mm, self.placer.why_moved()

    def carry_out(self, plan):
        outcome = self.arm.carry_out(plan)
        if outcome.ok:  # what the measured check holds the put-down object to: its marked place, its table neighbour
            self.places[plan.object_id] = (self.placer.target, plan.target_id if plan.on_table else None)
        self.placer.target, self.placer.anywhere = None, False
        self.t.log("placement_attempt", object_id=plan.object_id, destination_id=plan.target_id,
                   best_effort=plan.best_effort, ok=outcome.ok)
        return self._report(outcome)

    def placement_check(self, object_id, support):
        """(True / False / None, why): does the fresh measurement show the object on its destination?"""
        mark, beside = self.places.get(object_id, (None, None))
        return placement_evidence(self.eyes, object_id, support, mark, beside)

    def log(self, kind, **fields):
        self.t.log(kind, **fields)

    def _report(self, outcome):
        self.t.log("outcome", **outcome.record())
        return outcome
