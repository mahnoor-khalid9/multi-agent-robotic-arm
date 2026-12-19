"""Moving: executing the plans of robot/placing.py, and the gripper.

carry_out() does a move (grasp or, for the held object, a clearance lift; carry, lower, release, retreat, HOME);
hold() does a pick (grasp and lift). Every action returns an Outcome (robot/outcome.py). A guarded move (descend to
grasp, lower) stops at contact instead of pushing on; while an object is held the arm then holds still where it
is. Otherwise every action ends at HOME, so the next table picture is not blocked by the arm.
"""
import time

import numpy as np

import settings
from control.collision import CollisionChecker
from control.motion import PlanningError, linear_move
from control.robot import ARM_HOME, GRIPPER_OPEN, finger_angle_for_gap, gripper_gap
from control.skills import GripperStep, MoveStep, SkillPlanner
from robot.outcome import Outcome, RobotState
from robot.scene_change import scene_changed
from robot.library_hooks import Speeds


class Blocked(RuntimeError):
    """A guarded move stopped at contact: the arm holds still where it is, nothing was pushed further."""


class Arm:
    def __init__(self, tools, eyes, say):
        self.t, self.eyes, self.say = tools, eyes, say
        self.moved = False  # has the arm moved during this instruction

    # ------------------------------------------------------------------ the robot's state
    def hanging(self):
        """(TCP position, the held object's bottom z or the fingertips' z when empty, what is under it)."""
        t = self.t
        tcp = t.kin.fk(t.bridge.q())[:3, 3]
        bottom = tcp[2] + (t.held.grip_depth - t.held.height if t.held is not None else 0.0)
        return tcp, float(bottom), self.eyes.surface_under(tcp[:2], skip=t.held_object)

    def state(self):
        t = self.t
        if t.held_object is None:
            at_home = float(np.degrees(np.abs(t.bridge.q() - np.asarray(ARM_HOME, float))).max()) < 1.5
            return RobotState(None, at_home)
        _, bottom, (under, _, surface) = self.hanging()
        return RobotState(int(t.held_object), False, None if under is None else int(under),
                          float(max(bottom - surface, 0.0) * 1000))

    def outcome(self, action, ok, kind, reason, object_id=None, target_id=None, on_table=False):
        return Outcome(action, ok, kind, reason, self.state(), object_id, target_id, on_table)

    # ------------------------------------------------------------------ executing
    def do(self, steps, label):
        self.moved, started = True, time.monotonic()
        self.t.log("state", state=label.upper())  # the live screen shows what the arm is doing now
        result = self.t.execute(steps, label)
        self.say("robot", label if result.ok else f"{label} STOPPED: {result.reason}", started)
        if getattr(result, "blocked", False):
            raise Blocked(f"{label}: {result.reason}")
        if not result.ok:
            raise RuntimeError(f"{label} failed: {result.failed_step}: {result.reason}")

    @staticmethod
    def guarded(steps):
        """The same steps, stopped at contact: the joints may lag the plan by at most GUARD_DEG."""
        for step in steps:
            if isinstance(step, MoveStep):
                step.guard_deg = settings.GUARD_DEG
        return steps

    def ready(self, object_id=None, reference_id=None):
        """Before a pick: empty open gripper, arm at HOME. Marks the chosen objects on the live screen.
        Returns the library's {"ok", "reason"}."""
        problem = self.eyes.problem()
        if problem:
            return {"ok": False, "reason": problem}
        started = time.monotonic()
        self.t.log("localized", object_mark=object_id, object_id=object_id, reference_mark=reference_id, reference_id=reference_id)
        ready = self.t.prepare_pick()
        self.say("robot", "ready: gripper open and empty, arm at HOME" if ready["ok"] else "NOT ready to start", started)
        return ready

    def home(self):
        """Back to HOME when the gripper is empty (an empty gripper first rises clear of what is under it: a move
        stopped at contact can leave the fingers right beside an object). Returns (at HOME or holding, problem)."""
        t = self.t
        if t.held_object is not None:
            return True, ""  # with an object held, the arm stays where it is
        try:
            steps, _ = self.clearance_lift()
            if steps:
                self.do(steps, "lift clear")
        except (PlanningError, RuntimeError):
            pass  # the collision-checked HOME move below decides
        self.moved, started = True, time.monotonic()
        t.log("state", state="RETURNING_HOME")
        result = t.return_home()
        if not result["ok"]:  # the path started from an old joint reading: plan once more from where the arm is now
            result = t.return_home()
        at_home = result["ok"] and t.verify_home()["pass"]
        self.say("robot", "back at HOME, confirmed by the joint sensors" if at_home else "did NOT reach HOME", started)
        return at_home, "" if at_home else f"HOME not reached: {result.get('reason') or 'joint check failed'}"

    def end(self, action, ok, kind, reason, **objects):
        """Finish an action at HOME (unless an object is held) and report it."""
        at_home, problem = self.home()
        if not at_home:
            ok, kind, reason = False, "failed" if ok else kind, "; ".join(r for r in (reason, problem) if r)
        return self.outcome(action, ok, kind, reason, **objects)

    # ------------------------------------------------------------------ gripping
    def settle(self):
        """Waits until the fingers stand still, so that a finger still on its way is not taken for contact."""
        last = self.t.bridge.finger()
        for _ in range(12):
            time.sleep(0.35)
            now = self.t.bridge.finger()
            if abs(now - last) < np.radians(0.1):
                return
            last = now

    def grasp(self, plan):
        """Hover, descend, close by touch, lift. True when the fingers hold the object after the lift.

        The finger drive is soft, so the grip force is set by how far past the object's real surface the fingers
        are commanded: a width estimated too small (a round object seen from the side) grips far too hard and
        squeezes the object out. Here the fingers close in one continuous motion towards (estimated width -
        squeeze) and stall on the object by themselves; the gap where they stopped is the width they felt. One more
        command then closes a fixed distance past that gap: the same force for every object, whatever the camera
        estimated. When the estimate was too wide and the fingers reach their target without touching, they close
        on in chunks of the same size, so they never press further than that past the surface."""
        t = self.t
        planner = SkillPlanner(t.kin, params=Speeds(), collision=CollisionChecker(t.obstacles()))
        g = t.world.objects[plan.object_id].geometry
        support = t._support_name(g)
        surface = planner.support_layer(support, g["top_z"] - plan.held.height, ("pads",))  # as planned
        self.do(plan.hover + self.guarded(plan.approach[:1]), "approach")
        target, felt = max(plan.held.width - settings.GRIP_SQUEEZE_M, 0.0), None
        while felt is None:
            close = GripperStep(finger_angle_for_gap(target), "close gripper", 0.5)
            planner.check_close(t.bridge.q(), gripper_gap(t.bridge.finger()), gripper_gap(close.position), plan.held.name,
                                surface)
            self.do([close], "close")
            self.settle()
            check = t.verify_contact(close.position)
            if check.get("pass"):
                felt = check  # stalled on the object short of the target
            elif target <= 0.0:
                break  # closed all the way: nothing between the fingers
            else:
                target = max(check["gap_mm"] / 1000 - settings.GRIP_SQUEEZE_M, 0.0)
        if felt is None:
            self.say("robot", "finger check after closing: NO contact, the fingers closed on nothing")
            self.do([GripperStep(GRIPPER_OPEN, "open gripper", 0.8)], "open")
            return False
        close = GripperStep(finger_angle_for_gap(max(felt["gap_mm"] / 1000 - settings.GRIP_SQUEEZE_M, 0.0)), "close gripper", 0.6)
        t.set_held(plan, close.position)
        planner.check_close(t.bridge.q(), gripper_gap(t.bridge.finger()), gripper_gap(close.position), plan.held.name,
                                surface)
        self.do([close], "close")
        self.settle()
        held = t.verify_contact(close.position)
        contact = "contact confirmed" if held.get("pass") else "contact NOT confirmed"
        self.say("robot", f"finger check after closing: {contact}; angle-derived gap {held['gap_mm']:.0f} mm")
        for step in plan.lift:
            planner.check_lift(step, gripper_gap(t.bridge.finger()), plan.held, support)
        self.do(plan.lift, "lift")
        held = t.confirm_held(close.position, plan.object_id, "retention")["pass"]
        self.say("robot", "finger check after the lift: " + ("the object is held" if held else "NOTHING is held"))
        if held:
            return True
        t.clear_held()
        self.do([GripperStep(GRIPPER_OPEN, "open gripper", 0.8)], "open")  # a closed gripper cannot go HOME
        return False

    # ------------------------------------------------------------------ actions
    def hold(self, plan):
        """Do a plan from Placer.plan_pick(): grasp and lift, and keep holding."""
        try:
            if self.grasp(plan):
                return self.outcome("pick", True, "done", "the object is held above the table", plan.object_id)
            return self.end("pick", False, "failed", "the gripper closed but did not hold the object after lifting",
                            object_id=plan.object_id)
        except Blocked as error:
            return self.end("pick", False, "blocked", str(error), object_id=plan.object_id)
        except (PlanningError, RuntimeError) as error:
            return self.end("pick", False, "failed", str(error), object_id=plan.object_id)

    def clearance_lift(self, minimum=0.0):
        """A straight move up (orientation kept) until the held object, or the empty fingers, hang LIFT_CLEAR_M above
        the top of what is under them. Returns ([step] or [], joints after it)."""
        t = self.t
        q = t.bridge.q()
        tcp, bottom, (under, top, _) = self.hanging()
        rise = max(minimum, top + settings.LIFT_CLEAR_M - bottom)
        if rise < 0.005:
            return [], q
        traj = linear_move(t.kin, q, tcp + [0.0, 0.0, rise], speed=settings.LINE_SPEED)
        step = MoveStep(traj, "lift clear")
        planner = SkillPlanner(t.kin, params=Speeds(), collision=CollisionChecker(t.obstacles()))
        gap = gripper_gap(t.bridge.finger())
        if t.held is not None:
            planner.check_lift(step, gap, t.held, f"obj_{under}" if under is not None else None)
        else:
            planner._check(step, gap)
        return [step], traj.positions[-1]

    def carry_out(self, plan):
        """Do a plan from Placer.plan(): grip (or, for the object already held, lift clear), carry, put down, back to
        HOME. A move stopped at contact while holding leaves the arm where it is, still holding."""
        objects = dict(object_id=plan.object_id, target_id=plan.target_id, on_table=plan.on_table)
        if self.eyes.problem() or getattr(plan, "scene_revision", None) != self.eyes.revision():
            return self.outcome(plan.action, False, "refused_scene", "the measured scene changed after planning or is unresolved", **objects)
        if scene_changed(getattr(plan, "check_frame", None) or self.eyes.view.frame, self.t.bridge.snapshot("table")):
            self.eyes.valid = False
            return self.outcome(plan.action, False, "refused_scene", "the table changed after planning", **objects)
        t = self.t
        try:
            if plan.approach:
                if not self.grasp(plan):
                    return self.end(plan.action, False, "failed", "the gripper closed but did not hold the object after "
                                    "lifting; the object may have shifted or fallen", **objects)
            elif plan.lift:
                self.do(plan.lift, "lift clear")
            boxes = t.placement_obstacles(plan.relation, plan.reference_id)
            planner = SkillPlanner(t.kin, params=Speeds(), collision=CollisionChecker(boxes))
            gap = gripper_gap(t.bridge.finger())
            for step in plan.place[:2]:
                planner._check(step, gap, plan.held, planner._moving_object(plan.held.name))
            self.do(plan.place[:1], "carry")
            self.do(self.guarded(plan.place[1:2]), "lower")
            planner.check_release(plan.place[-1], t.bridge.q(), plan.held, plan.target_centre[2] - plan.held.height / 2,
                                  gripper_gap(t.bridge.finger()))
            self.do(plan.place[2:-1], "release")
            self.eyes.outlines.released = True
            t.assume_placed(plan)
            self.do(plan.place[-1:], "retreat")
            t.clear_held()
            x, y = plan.target_centre[:2]
            return self.end(plan.action, True, "done", f"let go of at x {x * 1000:+.0f}, y {y * 1000:+.0f} mm; "
                            "where it stands now is not yet checked", **objects)
        except Blocked as error:
            if t.held_object is not None:
                return self.outcome(plan.action, False, "blocked", f"{error}; the arm stopped there and holds still", **objects)
            return self.end(plan.action, False, "blocked", str(error), **objects)
        except (PlanningError, RuntimeError) as error:
            return self.end(plan.action, False, "failed", str(error), **objects)
