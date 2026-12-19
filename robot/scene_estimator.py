"""The dialogue's observation -> physical scene boundary.

Detector marks are evidence, not object identities. Reconcile stationary split
observations, stage release evidence, and confirm births before committing a
world update. The legacy world remains the planner's compatibility interface;
only a successful scene transaction publishes it or the resolved observation.
Names and simulator truth do not participate in association.
"""
from copy import copy, deepcopy
from dataclasses import dataclass
import json

import numpy as np

from perception.capture import ObservationError
from control.collision import Box
from perception.world_model import ObjectRecord, appearance_agrees, mask_iou
from robot.release_tracking import ReleaseTracker, world_points


@dataclass(frozen=True)
class SceneSnapshot:
    revision: int
    frame_id: str
    camera: str
    # JSON is immutable and does not expose the estimator's mutable records.
    payload: str

    def as_dict(self):
        return json.loads(self.payload)


@dataclass
class Evidence:
    frame: object
    pose: np.ndarray
    geometry: dict
    mask: np.ndarray
    frame_id: str


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _working_observation(observation):
    result = copy(observation)
    for field in ("marks", "measured", "descriptions", "scores", "object_ids"):
        setattr(result, field, deepcopy(getattr(observation, field, {})))
    result.object_ids = {}
    result._live_labels_written = False
    return result


def _drop(observation, mark):
    for field in ("marks", "measured", "descriptions", "scores", "object_ids"):
        getattr(observation, field, {}).pop(mark, None)


class SceneEstimator:
    def __init__(self):
        self.releases = ReleaseTracker()
        self.references = {}
        self.tentative = []
        self.names = {}
        self.snapshot = None
        self.revision = 0
        self.unresolved = []
        self.predictions = {}

    @property
    def needs_confirmation(self):
        return bool(self.tentative)

    def problem(self):
        # A new observation awaiting its confirming capture is an obstacle (prediction_boxes), not a reason to stop:
        # a fixture's fragments split differently between captures and would otherwise block every task.
        blocking = [item for item in self.unresolved if not item.get("pending")]
        if blocking:
            return "Scene identity is unresolved: " + "; ".join(item["reason"] for item in blocking)
        if self.predictions:
            return "Released objects await a fresh measured association."
        return None

    def prediction_boxes(self):
        """Unverified occupancy is conservative, never measured identity: releases not yet seen again, and new
        observations awaiting a confirming capture (as their measured boxes)."""
        boxes = [Box(f"scene_prediction_{oid}", np.array(value["centre"]), np.eye(3), np.array(value["half"]))
                 for oid, value in self.predictions.items()]
        for i, item in enumerate(item for item in self.unresolved if item.get("pending")):
            b = ObjectRecord(-1, item["geometry"]).box()
            boxes.append(Box(f"scene_unconfirmed_{i}", b.centre, b.R, b.half))
        return boxes

    def accept_expanded_geometry(self, oid, geometry, observation, tools, *, source):
        """Commit checked additional sensor surfaces for an established object.

        Wrist association/calibration and subsequent grasp rescreening remain
        the wrist pipeline's responsibility. This boundary enforces that its
        accepted evidence cannot silently shrink known collision dimensions.
        """
        old = tools.world.objects[oid].geometry
        geometry = deepcopy(geometry)
        if (any(a < b - .000001 for a, b in zip(sorted(geometry["extents"]), sorted(old["extents"])))
                or geometry["height"] < old["height"] - .000001
                or abs(geometry["support_z"] - old["support_z"]) > .001):
            raise ObservationError("additional sensor evidence cannot shrink the known body or move its support")
        geometry["geometry_source"] = str(source)
        json.dumps(geometry, default=_json, allow_nan=False)
        tools.world.objects[oid].geometry = geometry
        self.revision += 1
        tools.scene_revision = self.revision
        observation.scene_revision = self.revision
        if oid in self.references:
            self.references[oid].geometry = deepcopy(geometry)
        self.publish(observation, tools)
        tools.log("scene_measurement", object_id=oid, revision=self.revision, source=str(source))

    def remember_release(self, plan, observation, tools):
        """Record an execution prediction without making its target a measured pose."""
        self.releases.remember(plan, observation, tools)
        record = tools.world.objects[plan.object_id]
        held = getattr(plan, "held", None)
        size = (getattr(held, "body_size", None) or
                (*record.geometry["extents"][:2], record.geometry["height"]))
        height = max(record.geometry["height"], size[2])
        radius = float(np.hypot(*size[:2]) / 2)
        centre = list(plan.target_centre)
        if len(centre) == 2:
            support = tools.world.objects.get(plan.reference_id)
            floor = tools._container_floor(support.geometry) if support is not None else 0.
            centre.append(floor + height / 2)
        self.predictions[plan.object_id] = {"centre": centre, "half": [radius, radius, height/2],
                                            "state": "released_unverified"}
        record.status = "occluded"
        tools.clear_held()
        # Keep the last measured geometry as a conservative obstacle until the
        # next observation. Possession/release is an execution state transition.
        tools.log("scene_prediction", object_id=plan.object_id, support_id=plan.reference_id,
                  target_centre=list(plan.target_centre), state="released_unverified")

    @staticmethod
    def _same_camera(reference, observation, pose):
        frame = observation.frame
        return (frame is not None and frame.depth.shape == reference.frame.depth.shape
                and np.allclose(pose, reference.pose, rtol=0, atol=.0001)
                and np.allclose(frame.K, reference.frame.K, rtol=0, atol=.0001))

    @staticmethod
    def _distinct_capture(reference, observation):
        a, b = getattr(reference.frame, "stamp", None), getattr(observation.frame, "stamp", None)
        return b > a if a is not None and b is not None else reference.frame_id != observation.frame_id

    def _stable(self, reference, observation, pose):
        if not self._same_camera(reference, observation, pose):
            return False
        a, b = reference.frame.depth, observation.frame.depth
        pixels = reference.mask & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        if pixels.sum() < max(60, reference.mask.sum() * .60):
            return False
        unchanged = pixels & (np.abs(a - b) < .003)
        if unchanged[pixels].mean() < .65:
            return False
        # An unchanged flat interior alone does not prove that a rectangular
        # support stayed put. Where available, require two rim directions too.
        g = reference.geometry
        if g.get("yaw_deg") is not None:
            xyz = world_points(reference.frame, reference.pose)
            angle = np.radians(g["yaw_deg"])
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            local = (xyz[:, :, :2] - g["centre"][:2]) @ rotation
            rim = reference.mask & np.isfinite(xyz[:, :, 2]) & (np.abs(xyz[:, :, 2]-g["top_z"]) < .003)
            x = rim & (np.abs(local[:, :, 0]) > g["extents"][0] * .4)
            y = rim & (np.abs(local[:, :, 1]) > g["extents"][1] * .4)
            if min(x.sum(), y.sum()) >= 30:
                return all((unchanged & band).sum() >= max(30, band.sum() * .40) for band in (x, y))
        return True

    @staticmethod
    def _contained(points, geometry):
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < 60:
            return False
        angle = np.radians(geometry.get("yaw_deg") or 0.)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        local = (points[:, :2] - geometry["centre"][:2]) @ rotation
        inside = (np.abs(local) <= np.asarray(geometry["extents"][:2]) / 2 + .008).all(axis=1)
        inside &= points[:, 2] <= geometry["top_z"] + .008
        inside &= points[:, 2] >= geometry.get("support_z", 0.) - .008
        return inside.mean() >= .97

    def _reconcile(self, observation, world, pose):
        """Many detector marks can explain one stationary physical object."""
        xyz = world_points(observation.frame, pose)
        stable = {oid: ref for oid, ref in self.references.items()
                  if oid in world.objects and world.objects[oid].status not in ("held", "merged", "missing")
                  and self._stable(ref, observation, pose)}
        groups, unresolved = {}, []
        lineage = {mark: [mark] for mark in observation.measured}
        for mark, geometry in list(observation.measured.items()):
            mask = observation.marks[mark]
            owners = [oid for oid, ref in stable.items()
                      if abs(geometry["top_z"] - ref.geometry["top_z"]) < .010
                      and mask_iou(mask, ref.mask) >= .10
                      and appearance_agrees(geometry, ref.geometry)
                      and self._contained(xyz[mask], ref.geometry)]
            # A merged foreground observation must not create a third object
            # over two still-visible stationary bodies. A support below those
            # bodies has a different top height and is not a contender.
            covered = [oid for oid, ref in stable.items()
                       if abs(geometry["top_z"] - ref.geometry["top_z"]) < .010
                       and (mask & ref.mask).sum() >= max(60, ref.mask.sum() * .35)]
            if len(owners) > 1 or (not owners and len(covered) > 1):
                unresolved.append({"marks": [mark], "reason": f"mark {mark} spans competing physical objects {covered or owners}"})
                _drop(observation, mark)
            elif owners:
                groups.setdefault(owners[0], []).append(mark)
        bindings = {}
        for oid, marks in groups.items():
            ref = stable[oid]
            # Selection depends on evidence, not mark enumeration or a name.
            selected = max(marks, key=lambda k: (mask_iou(observation.marks[k], ref.mask), -k))
            mask = np.logical_or.reduce([observation.marks[k] for k in marks])
            # Segmentation leakage from objects above a support is not support
            # geometry. Preserve those objects' own observations separately.
            mask &= np.isfinite(xyz[:, :, 2]) & (xyz[:, :, 2] <= ref.geometry["top_z"] + .008)
            observation.marks[selected] = mask
            observation.measured[selected] = deepcopy(ref.geometry)
            lineage[selected] = sorted(marks)
            for mark in marks:
                if mark != selected:
                    _drop(observation, mark)
                    lineage.pop(mark, None)
            # Prime only the staged world. The legacy matcher then retains the
            # established identity even when the visible support is fragmented.
            world.objects[oid].mask = mask.copy()
            world.objects[oid].geometry = deepcopy(ref.geometry)
            bindings[selected] = oid
        # Exact/near-exact duplicate observations can also occur at startup.
        # Without a stationary reference, require both silhouette AND geometry
        # agreement; touching objects or merely similar names never suffice.
        for a in list(observation.measured):
            if a not in observation.measured:
                continue
            for b in list(observation.measured):
                if b <= a or b not in observation.measured:
                    continue
                ga, gb = observation.measured[a], observation.measured[b]
                if (mask_iou(observation.marks[a], observation.marks[b]) >= .85
                        and abs(ga["top_z"] - gb["top_z"]) < .005
                        and np.linalg.norm(np.asarray(ga["centre"][:2]) - gb["centre"][:2]) < .01
                        and np.allclose(sorted(ga["extents"]), sorted(gb["extents"]), rtol=.10, atol=.003)
                        and appearance_agrees(ga, gb)
                        and not (a in bindings and b in bindings and bindings[a] != bindings[b])):
                    observation.marks[a] |= observation.marks[b]
                    lineage[a] += lineage.pop(b)
                    if b in bindings:
                        bindings[a] = bindings.pop(b)
                    _drop(observation, b)
        # Partial overlaps without a validated owner cannot be promoted into
        # independent physical objects. Keep the ambiguity explicit instead of
        # guessing that every remaining segmentation is a separate body.
        conflicted = set()
        for a, ga in observation.measured.items():
            for b, gb in observation.measured.items():
                if b <= a or abs(ga["top_z"] - gb["top_z"]) >= .010:
                    continue
                ma, mb = observation.marks[a], observation.marks[b]
                overlap = int((ma & mb).sum())
                if overlap >= max(60, min(ma.sum(), mb.sum()) * .30):
                    conflicted.update((a, b))
        if conflicted:
            unresolved.append({"marks": sorted(conflicted), "reason": f"overlapping observations {sorted(conflicted)} lack a unique physical owner"})
            for mark in conflicted:
                _drop(observation, mark)
        return lineage, unresolved, bindings

    def update(self, observation, tools, update_world):
        """Prepare on private copies, validate, then publish one coherent scene."""
        if observation.camera != "table" or observation.frame is None:
            return update_world(observation)
        # Immutable raw recording is made BEFORE any reconciliation/refinement.
        ReleaseTracker._record_input(observation, tools)
        waiting = set(self.predictions)  # releases made before this picture: this picture is their one chance to match
        working, staged_world = _working_observation(observation), deepcopy(tools.world)
        releases = deepcopy(self.releases)
        staged_tools = copy(tools)
        staged_tools.world, staged_tools.live, staged_tools.run_dir = staged_world, None, None
        pose = tools._camera_pose(observation.frame)
        lineage, unresolved, bindings = self._reconcile(working, staged_world, pose)
        releases.associate(working, staged_tools)
        proposal = deepcopy(staged_world)
        proposed = proposal.observe_frame(working.measured, working.marks, working.descriptions)
        tentative, claimed = [], set()
        for mark, oid in proposed.items():
            if oid in staged_world.objects:
                continue
            geometry, mask = working.measured[mark], working.marks[mark]
            contenders = [old_id for old_id, old in staged_world.objects.items()
                          if old.status not in ("held", "merged") and old.mask is not None
                          and old.mask.shape == mask.shape and mask_iou(old.mask, mask) >= .30
                          and abs(old.geometry["top_z"] - geometry["top_z"]) < .015
                          and np.linalg.norm(np.asarray(old.geometry["centre"][:2])-geometry["centre"][:2])
                          < max(old.geometry["extents"][:2]) / 2]
            if contenders:
                unresolved.append({"marks": lineage[mark], "geometry": deepcopy(geometry),
                    "reason": f"observation {lineage[mark]} conflicts with existing identities {contenders}"})
                _drop(working, mark)
                continue
            previous = [i for i, ref in enumerate(self.tentative)
                        if self._same_camera(ref, working, pose)
                        and self._distinct_capture(ref, working)
                        and mask_iou(ref.mask, mask) >= .50
                        and abs(ref.geometry["top_z"] - geometry["top_z"]) < .010
                        and np.linalg.norm(np.asarray(ref.geometry["centre"][:2]) - geometry["centre"][:2]) < .02
                        and appearance_agrees(ref.geometry, geometry)]
            if len(previous) == 1 and previous[0] not in claimed:
                claimed.add(previous[0])
                continue
            tentative.append(Evidence(working.frame, pose.copy(), deepcopy(geometry), mask.copy(), working.frame_id))
            unresolved.append({"marks": lineage[mark], "geometry": deepcopy(geometry), "pending": True,
                               "reason": f"new observation {lineage[mark]} awaits a distinct confirming capture"})
            _drop(working, mark)
        original_world, original_live = tools.world, getattr(tools, "live", None)
        original_revision = getattr(tools, "scene_revision", 0)
        try:
            tools.world, tools.live = staged_world, None
            moved = update_world(working)
            if len(set(working.object_ids.values())) != len(working.object_ids):
                raise ObservationError("scene transaction assigned one physical ID to multiple canonical objects")
            for mark, oid in bindings.items():
                if mark in working.object_ids and working.object_ids[mark] != oid:
                    raise ObservationError("scene transaction contradicted stationary identity evidence")
            # Publication must be representable before anything is committed.
            json.dumps([obj.geometry for obj in staged_world.objects.values() if obj.status != "merged"],
                       default=_json, allow_nan=False)
        except BaseException:
            tools.scene_revision = original_revision
            raise
        finally:
            tools.world, tools.live = original_world, original_live
        # Commit only after all association checks succeeded. Existing references
        # to the legacy world object continue to see this single committed state.
        original_world.__dict__.update(staged_world.__dict__)
        self.releases, self.tentative, self.unresolved = releases, tentative, unresolved
        self.predictions = {oid: value for oid, value in self.predictions.items()
                            if oid not in working.object_ids.values()}
        for oid in waiting & set(self.predictions):
            # Not found in the first picture after its release: its position is unknown. Say so and go on; a missing
            # object must not block every later task. "lost" keeps it out of the obstacles, and a later picture can
            # still match it again.
            del self.predictions[oid]
            if oid in original_world.objects:
                original_world.objects[oid].status = "lost"
            tools.log("release_identity", object_id=oid, state="lost",
                      reason="not found in the first table picture after its release; its position is unknown")
        self.revision += 1
        tools.scene_revision = self.revision
        for field in ("marks", "measured", "descriptions", "scores", "object_ids"):
            setattr(observation, field, getattr(working, field))
        observation._live_labels_written = False
        observation.scene_revision = self.revision
        observation.scene_lineage = {mark: lineage[mark] for mark in observation.object_ids}
        observation.scene_unresolved = deepcopy(unresolved)
        # Relations are measured hypotheses, never inferred from planned release.
        relations = []
        for oid, ref in releases.stationary.items():
            if oid in observation.object_ids.values() and ref.support_id is not None:
                relations.append({"object_id": oid, "support_id": ref.support_id, "relation": ref.relation,
                                  "evidence": "fresh_rgbd_association"})
        observation.scene_relations = relations
        for mark, oid in observation.object_ids.items():
            self.references[oid] = Evidence(observation.frame, pose.copy(),
                deepcopy(original_world.objects[oid].geometry), observation.marks[mark].copy(), observation.frame_id)
        self.publish(observation, tools)
        return moved

    def publish(self, observation, tools):
        """Publish names and geometry from the same committed revision."""
        records = []
        visible = {oid: mark for mark, oid in observation.object_ids.items()}
        for oid, record in tools.world.objects.items():
            if record.status == "merged":
                continue
            mark = visible.get(oid)
            geometry = deepcopy(record.geometry)
            # Every consumer gets the committed geometry, not the earlier raw fit.
            if mark is not None:
                observation.measured[mark] = geometry
            records.append({"object_id": oid, "mark": mark, "name": self.names.get(oid),
                            "geometry": geometry, "status": record.status, "visible": mark is not None,
                            "input_marks": getattr(observation, "scene_lineage", {}).get(mark, [])})
        payload = {"revision": self.revision, "frame_id": observation.frame_id, "camera": observation.camera,
                   "objects": records, "unresolved": deepcopy(self.unresolved),
                   "predictions": deepcopy(self.predictions),
                   "relations": getattr(observation, "scene_relations", [])}
        self.snapshot = SceneSnapshot(self.revision, observation.frame_id, observation.camera,
                                      json.dumps(payload, default=_json, allow_nan=False))
        tools.log("scene_committed", **payload)
