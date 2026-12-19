"""Planning, without moving: how an object is grasped, and how it gets to a marked place. Shows that place back.

One grasp search serves both actions (grasp()): top-down candidates first; when every candidate fails at the
object itself, before contact, the centred body grasp (robot/pickup.py); a pickup that failed in this exact scene
and start pose is not planned again.
  move   plan_move(): the worker marks a spot in a close-up; the pixel becomes a place on the destination (or the
         table) and the library plans the complete, collision-checked transfer: grasp, lift, carry, lower, release,
         retreat, HOME. For the object already in the gripper the plan starts from where the arm is now.
  pick   plan_pick(): grasp and lift only, for a request to hold an object.
The library lists the free spots on a destination (footprints plus the placement gap); order_spots() puts the one
nearest the marked place first, or, for a best-effort attempt, keeps the library's order (most room first).
Every safety check stays the same.
"""
import time

import cv2
import numpy as np

from agent.tools.manipulation import REACH_MAX_M, REACH_MIN_M
from config.layout import Region
from control.motion import PlanningError
from control.skills import SUPPORT_LAYER, grip_rotation
from robot.evidence import MARK_RADIUS_M
from robot.pickup import PickupFailures, body_grasp_available, capture_candidates, pickup_failure, plan_body_grasp


class Placer:
    def __init__(self, tools, eyes, arm, say):
        self.t, self.eyes, self.arm, self.say = tools, eyes, arm, say
        self.pickup_failures = PickupFailures()
        self.target = self.support = None  # the marked place (world x, y) and what it is on (None: the table)
        self.anywhere = False  # "-> table" with no marked place: any free spot on the table
        self.library_place = None  # the library's own placement planner; library_hooks puts place_on_table() in its place

    # ------------------------------------------------------------------ planning
    def plan_move(self, object_id, target_id, on_table, u, v, best_effort=False):
        """Plan to move object_id (from the table, or from the gripper) to pixel (u, v) of the table picture: on or
        in target_id, or on the table next to it (on_table). Returns (plan, None) or (None, Outcome).
        best_effort: the user insists; the planner accepts the smaller (soft) gap to neighbours and prefers the spot
        with the most room."""
        objects = dict(object_id=object_id, target_id=target_id, on_table=on_table)
        refusal = self.state_refusal("move", object_id, target_id, on_table)
        if refusal is not None:
            return None, refusal
        t = self.t
        t.best_effort = best_effort
        try:
            plan, kind, reason = self._plan_move(object_id, None if on_table else target_id, u, v)
        finally:
            t.best_effort = False
        if plan is None:
            return None, self.arm.outcome("move", False, kind, reason, **objects)
        plan.action, plan.target_id, plan.on_table, plan.best_effort = "move", target_id, on_table, best_effort
        plan.scene_revision = self.eyes.revision()
        return plan, None

    def plan_pick(self, object_id):
        """Plan to grasp object_id and lift it, to hold it. Returns (plan, None) or (None, Outcome)."""
        refusal = self.state_refusal("pick", object_id, None, False)
        if refusal is not None:
            return None, refusal
        problem = self.eyes.problem()
        if problem:
            return None, self.arm.outcome("pick", False, "refused_scene", problem, object_id)
        plan, kind, reason = self.grasp(object_id, None, None)
        if plan is None:
            return None, self.arm.outcome("pick", False, kind, reason, object_id)
        plan.action, plan.target_id, plan.on_table, plan.best_effort = "pick", None, False, False
        plan.scene_revision = self.eyes.revision()
        return plan, None

    def state_refusal(self, action, object_id, target_id, on_table):
        """An Outcome when the gripper's state does not allow the action, else None: a pick needs an empty gripper;
        a move while holding is a move of the held object."""
        held = self.t.held_object
        if held is None or (action == "move" and object_id == held):
            return None
        return self.arm.outcome(action, False, "refused_state", f"the gripper already holds the "
                                f"{self.eyes.names.get(held, 'object')} (#{held})",
                                object_id=object_id, target_id=target_id, on_table=on_table)

    def _plan_move(self, object_id, support, u, v):
        """(plan, None, "") or (None, kind, reason)."""
        problem = self.eyes.problem()
        if problem:
            return None, "refused_scene", problem
        if support is None:
            height, relation = 0.0, "next_to"  # the library needs a word here; place_on_table() does the work
        else:
            inside = self.eyes.objects[support]["hollow"] > 10
            height, relation = self.eyes.floor_of(support), ("in" if inside else "on")
        self.support, self.anywhere = support, u is None
        self.target = None if u is None else self.eyes.ray_at_height(u, v, height)
        if object_id == self.t.held_object:
            return self._plan_held(relation, support)
        return self.grasp(object_id, relation, support)

    def grasp(self, object_id, relation, support):
        """The one grasp search. relation None: grasp and hold; otherwise the complete transfer to support (None:
        the table). Returns (plan, None, "") or (None, kind, reason)."""
        t = self.t
        remembered = self.pickup_failures.recall(object_id, t)
        if remembered is not None:
            t.log("planning_refusal_reused", object_id=object_id, stage="pickup", reason=remembered)
            return None, "refused_pickup", f"the same measured scene and start joints already failed pickup: {remembered}"
        candidates = []
        try:
            ready = self.arm.ready(object_id, support)
            if not ready["ok"]:
                return None, "refused_preparation", f"the arm could not start from HOME with an empty gripper: {ready.get('reason')}"
            with capture_candidates(t) as candidates:
                started = time.monotonic()
                plan = (t.plan_pick(object_id, t.bridge.q()) if relation is None else
                        t.plan_pick_place(object_id, relation, support, "robot", t.bridge.q()))
                self.say("robot", "motion planned and collision-checked", started)
            return plan, None, ""
        except PlanningError as error:
            target = [record for record in candidates if record.get("object_id") == object_id]
            if (target and all(pickup_failure(record.get("candidates", [])) for record in target)
                    and body_grasp_available(t.world.objects[object_id].geometry)):
                with capture_candidates(t) as body_candidates:
                    try:
                        plan = plan_body_grasp(t, object_id, relation, support, t.bridge.q())
                        self.say("robot", "centred measured-body grasp collision-checked" if relation is None else
                                 "centred measured-body grasp and complete transfer collision-checked")
                        return plan, None, ""
                    except PlanningError as body_error:
                        error = body_error
                target += [record for record in body_candidates if record.get("object_id") == object_id]
            if (target and all(pickup_failure(record.get("candidates", [])) for record in target)) or relation is None:
                self.pickup_failures.remember(object_id, t, str(error))
                t.log("planning_failure", object_id=object_id, stage="pickup", reason=str(error))
                return None, "refused_pickup", f"pickup is blocked before contact: {error}"
            return None, "refused_destination", f"no safe way was found to pick it up and put it down there: {error}"

    def _plan_held(self, relation, support):
        """Put down the object already in the gripper, from where the arm is now: straight up until it hangs clear
        of what is under it, then the library's carry, lower, release and retreat."""
        t = self.t
        started = time.monotonic()
        try:
            lift, q = self.arm.clearance_lift()
            plan = t.plan_place_held(relation, support, "robot", q)
        except PlanningError as error:
            return None, "refused_destination", f"no safe way was found to put it down there from where the arm is now: {error}"
        self.say("robot", "motion from the current arm pose planned and collision-checked", started)
        plan.lift = lift
        plan.check_frame = t.bridge.snapshot("table")  # the table as it is now, with the arm where it stands
        return plan, None, ""

    # ------------------------------------------------------------------ used by the library's planner (see library_hooks)
    def order_spots(self, spots, inside, rid):
        """The library's free spots on a tray or in a box, nearest the marked place first; a best-effort search keeps its
        order, the spot with the most room first."""
        if not spots or self.target is None or self.t.best_effort:
            return spots, inside
        near = np.argsort(np.linalg.norm(np.asarray(spots).reshape(-1, 2) - self.target, axis=1), kind="stable")
        return [spots[i] for i in near], inside

    def place_on_table(self, planner, q, held, g, relation, reference_id, frame, region=None):
        """On a tray, in a box or on an object the library plans the placement. On the table: the marked place itself, then
        places around it up to 120 mm away, the first that is free, in reach and passes the collision checks."""
        if (self.target is None and not self.anywhere) or self.support is not None:
            return self.library_place(planner, q, held, g, relation, reference_id, frame, region)
        if self.target is None:  # anywhere: the library's free-spot grid over the arm's reliable reach
            reach = Region("reach", "reliable reach", "", (0.0, 0.0, 0.0), (2 * REACH_MAX_M, 2 * REACH_MAX_M))
            spots, limit, where = self.t.region_spots(reach, held, g), self.t.MAX_REGION_SPOTS, "on the table"
        else:
            spots = [self.target + distance * np.array([np.cos(angle), np.sin(angle)])
                     for distance in np.arange(0.0, MARK_RADIUS_M + .01, 0.02)
                     for angle in np.radians(np.arange(0, 360, 30 if distance else 360))]
            spots = [xy for xy in spots if REACH_MIN_M <= np.hypot(*xy) <= REACH_MAX_M and not self.t._too_close(xy, g, exclude=None)]
            limit, where = len(spots), "on the table within 120 mm of the marked place"
        last, tried = "none is free and in reach", 0
        for xy in spots:
            if tried == limit:
                break
            if not self.on_table(xy, held):
                last = "the object's footprint is not all on the measured table top"
                continue
            tried += 1
            try:
                place, _ = planner.place(q, held, np.array([xy[0], xy[1], 0.0]))
                return place, [xy[0], xy[1], held.height / 2], held.height
            except PlanningError as error:
                last = error
        raise PlanningError(f"no free, reachable, collision-free spot {where} ({last})")

    POINTS = np.array([(sx, sy) for sx in (-1, 0, 1) for sy in (-1, 0, 1)]) / 2  # footprint corners, edge middles, centre

    def on_table(self, xy, held):
        """Does the held object's whole footprint at xy stand on the measured table top? At its corners, edge middles
        and centre the depth camera must see the table plane (z = 0, within SUPPORT_LAYER): not an object or a fixture
        on it, nor the floor beyond its edge. Occluded points count as not seen (a spot is never assumed free)."""
        dims = np.asarray(held.body_size or (held.width or 0., held.length or held.width or 0.), float)[:2]
        points = np.asarray(xy, float) + self.POINTS * dims @ grip_rotation(held.yaw_deg)[:2, :2].T
        seen = (np.column_stack([points, np.zeros(len(points))]) - self.eyes.T[:3, 3]) @ self.eyes.T[:3, :3]
        fx, fy, cx, cy = self.eyes.K
        u, v = np.round(fx * seen[:, 0] / seen[:, 2] + cx).astype(int), np.round(fy * seen[:, 1] / seen[:, 2] + cy).astype(int)
        depth = self.eyes.view.frame.depth
        if seen[:, 2].min() <= 0 or u.min() < 0 or v.min() < 0 or u.max() >= depth.shape[1] or v.max() >= depth.shape[0]:
            return False
        measured = depth[v, u]
        # a surface SUPPORT_LAYER higher or lower meets each ray at a depth this much nearer or farther
        tolerance = SUPPORT_LAYER * seen[:, 2] / self.eyes.T[2, 3]
        return bool(np.all(np.isfinite(measured) & (np.abs(measured - seen[:, 2]) <= tolerance)))

    # ------------------------------------------------------------------ showing the planned place
    def why_moved(self):
        """Why the object cannot stand exactly at the marked place, as a sentence ("" when nothing was marked)."""
        if self.target is None:
            return ""
        reach = float(np.hypot(*self.target))
        if not REACH_MIN_M <= reach <= REACH_MAX_M:
            return (f"the spot you pointed at is {reach * 1000:.0f} mm from the robot's base, and the arm puts objects down "
                    f"safely only between {REACH_MIN_M * 1000:.0f} and {REACH_MAX_M * 1000:.0f} mm from it")
        return ("at the spot you pointed at it would be closer than the placement gap to a neighbour or not fully inside, "
                "or the arm cannot put it down without touching something")

    def preview(self, plan, picture, view):
        """The close-up with a white outline where the object would stand: its base, and thinner its top.
        Returns (picture, mm from the marked place)."""
        left, top, _, _, scale = view
        o, (x, y) = self.eyes.objects[plan.object_id], plan.target_centre[:2]
        radius = max(o["width"], o["length"]) / 2000
        floor = plan.target_top - plan.held.height
        shown = picture.copy()
        for height, width in ((plan.target_top, 1), (floor, 3)):
            ring = np.array([self.eyes.pixel((x + radius * np.cos(a), y + radius * np.sin(a), height))
                             for a in np.linspace(0, 2 * np.pi, 36, endpoint=False)])
            ring = ((ring - (left, top)) * scale).astype(np.int32)
            cv2.polylines(shown, [ring], True, (0, 0, 0), width + 4)
            cv2.polylines(shown, [ring], True, (255, 255, 255), width)
        cv2.imwrite(str(self.t.run_dir / "images" / f"{self.eyes.view.frame_id}_place_{plan.object_id}.jpg"),
                    cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
        if self.target is None:  # the robot chose the spot: nothing was pointed at
            return shown, None
        return shown, round(float(np.hypot(x - self.target[0], y - self.target[1])) * 1000)
