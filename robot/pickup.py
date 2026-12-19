"""Pickups that cannot work: recognise them, remember them for an unchanged scene, and try a centred body grasp.

Only an all-candidate pickup failure is independent of placement. Mixed pickup
and transfer failures must retain the full transfer search on the next attempt.
"""
from contextlib import contextmanager
from copy import deepcopy

import numpy as np

from agent.tools.manipulation import PickPlan
from control.motion import PlanningError


def pickup_failure(candidates):
    return bool(candidates) and all(
        not candidate.get("ok") and str(candidate.get("reason", "")).startswith(
            ("move above object:", "descend to grasp:", "lift:", "pick:"))
        for candidate in candidates)


@contextmanager
def capture_candidates(tools):
    """Observe the existing synchronous planner log, preserving every event."""
    records, original = [], tools.log

    def log(kind, **fields):
        if kind == "grasp_candidates":
            records.append(deepcopy(fields))
        original(kind, **fields)

    tools.log = log
    try:
        yield records
    finally:
        tools.log = original


def scene_signature(tools):
    keys = ("centre", "extents", "footprint", "height", "top_z", "support_z", "grasp_centre",
            "grasp_width", "yaw_deg", "grasp_yaw_deg", "symmetry_deg", "support_confident", "tilt_deg", "top_planar")
    signature = {oid: {"status": obj.status, **{key: deepcopy(obj.geometry.get(key)) for key in keys}}
                 for oid, obj in tools.world.objects.items()}
    obstacles = getattr(tools, "obstacles", lambda: [])()
    signature.update({f"obstacle_{index}_{box.name}": {"centre": box.centre.copy(), "R": box.R.copy(), "half": box.half.copy()}
                      for index, box in enumerate(obstacles)})
    return signature


def same_scene(before, after):
    if before.keys() != after.keys():
        return False
    for oid in before:
        for key, old in before[oid].items():
            new = after[oid][key]
            if old is None or new is None or isinstance(old, (str, bool)):
                if old != new:
                    return False
            elif not np.allclose(old, new, rtol=0, atol=2.0 if key.endswith("_deg") else .002):
                return False
    return True


class PickupFailures:
    def __init__(self):
        self.records = {}

    def recall(self, oid, tools):
        previous = self.records.get(oid)
        if previous is None:
            return None
        signature, joints, reason = previous
        if same_scene(signature, scene_signature(tools)) and np.allclose(joints, tools.bridge.q(), rtol=0, atol=np.radians(1)):
            return reason
        self.records.pop(oid)
        return None

    def remember(self, oid, tools, reason):
        if len(self.records) >= 32:
            self.records.pop(next(iter(self.records)))
        self.records[oid] = scene_signature(tools), np.asarray(tools.bridge.q()).copy(), reason


def body_grasp_available(geometry):
    """A whole-envelope grasp needs a measured heading and a usable opening."""
    size = np.asarray(geometry.get("extents", []), float)
    yaw = geometry.get("yaw_deg")
    return bool(size.shape == (2,) and np.isfinite(size).all() and np.all(size > 0)
                and min(size) <= .080 and yaw is not None and np.isfinite(yaw))


def plan_body_grasp(tools, object_id, relation, reference_id, q_start):
    """Try two centred body grasps with the existing complete collision checks. relation None: grasp and hold (no
    put-down); otherwise the complete transfer to reference_id.

    Local surface/rim fits may select a narrow, off-centre patch that the
    enclosing collision body cannot admit. This fallback changes the grasp
    proposal only. Object geometry, obstacles and contact exclusions stay intact.
    It makes no claim to grip a handle or to prove physical retention.
    """
    planner, g, _, _, _ = tools._grasp_inputs(object_id)
    if not body_grasp_available(g):
        raise PlanningError("body grasp requires a measured orientation and body width at most 80 mm")
    index = int(np.argmin(g["extents"]))
    width, length = float(g["extents"][index]), float(g["extents"][1 - index])
    base = float(g["yaw_deg"] - 90. if index == 0 else g["yaw_deg"])
    top = np.array([*g["centre"][:2], g["top_z"]])
    candidates = []
    for yaw in (base, base + 180.):
        try:
            planner.check_width(width)
            hover, q, yaw = planner.hover(np.asarray(q_start), top, yaw, 360.)
            body, offset = tools._body_bounds(g, top, yaw)
            approach, lift, q, held = planner.grasp(q, top, yaw, f"obj_{object_id}", width, length,
                tools._support_name(g), g["height"], body_size=body, body_offset=offset)
            grasp = {"method": "measured_body_top_down", "yaw_deg": float(yaw), "tilt_deg": 0.,
                     "width_mm": width * 1000, "height_mm": g["height"] * 1000,
                     "centre_x_m": float(top[0]), "centre_y_m": float(top[1]), "centre_z_m": float(top[2]),
                     "body_width_m": body[0], "body_length_m": body[1],
                     "clearance": "full body, approach and lift collision-checked" if relation is None else
                                  "full body, approach, lift, transfer, release, retreat and HOME collision-checked"}
            if relation is None:
                plan = PickPlan(object_id, hover, approach, lift, [], held, grasp,
                                list(map(float, g["centre"])), float(g["top_z"]), "hold", None)
            else:
                place, centre, top_z = tools._plan_place(planner, q, held, g, relation, reference_id, "robot")
                plan = PickPlan(object_id, hover, approach, lift, place, held, grasp,
                                list(map(float, centre)), float(top_z), relation, reference_id)
                plan.home = tools.plan_transfer_home(plan)
            candidates.append({"yaw_deg": yaw, "ok": True})
            tools.log("grasp_candidates", object_id=object_id, family="measured_body_top_down", candidates=candidates)
            return plan
        except PlanningError as error:
            candidates.append({"yaw_deg": yaw, "ok": False, "reason": str(error)})
    tools.log("grasp_candidates", object_id=object_id, family="measured_body_top_down", candidates=candidates)
    raise PlanningError("no complete centred body grasp: " + "; ".join(candidate["reason"] for candidate in candidates))
