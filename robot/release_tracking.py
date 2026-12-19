"""Associate the first fresh observation after an executed release.

The checked release region is a search prior, never a final object pose. A
unique newly visible RGB-D surface must agree in appearance and height before
it can retain the source ID. Uncertain matches leave the ordinary tracker alone.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from perception.geometry import measure
from perception.world_model import mask_iou


@dataclass
class Release:
    object_id: int
    support_id: int | None
    target_xy: np.ndarray
    geometry: dict
    frame: object
    camera_pose: np.ndarray
    mask: np.ndarray
    relation: str = "in"


@dataclass
class Support:
    geometry: dict
    frame: object
    camera_pose: np.ndarray
    mask: np.ndarray
    rim_x: np.ndarray
    rim_y: np.ndarray


def world_points(frame, pose):
    v, u = np.mgrid[:frame.depth.shape[0], :frame.depth.shape[1]]
    depth = np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, np.nan)
    fx, fy, cx, cy = frame.K
    return np.stack([(u - cx) / fx * depth, (v - cy) / fy * depth, depth], axis=-1) @ pose[:3, :3].T + pose[:3, 3]


class ReleaseTracker:
    def __init__(self):
        self.pending = None
        self.stationary = {}
        self.supports = {}

    def remember(self, plan, observation, tools):
        self.pending = None
        self.stationary.pop(plan.object_id, None)
        if observation is None or observation.frame is None:
            return
        mark = next((mark for mark, oid in observation.object_ids.items() if oid == plan.object_id), None)
        if mark is None:
            return
        self._remember_support(plan.reference_id, observation, tools)
        self.pending = Release(plan.object_id, plan.reference_id, np.array(plan.target_centre[:2]),
                               deepcopy(tools.world.objects[plan.object_id].geometry), observation.frame,
                               tools._camera_pose(observation.frame).copy(), observation.marks[mark].copy(),
                               getattr(plan, "relation", "in"))

    def associate(self, observation, tools):
        if observation.camera != "table":
            return
        release = self.pending
        if release is not None or self.stationary:
            self._record_input(observation, tools)
        self.pending = None  # consume only the first post-release table frame
        for oid in list(self.supports):
            self._restore_support(oid, observation, tools)
        for oid, previous in list(self.stationary.items()):
            if release is not None and oid == release.object_id:
                continue
            record = tools.world.objects.get(oid)
            if record is None or record.status != "on_surface" or not self._associate(previous, observation, tools, moved=False):
                self.stationary.pop(oid, None)
        if release is not None:
            self._associate(release, observation, tools, moved=True)

    def _associate(self, release, observation, tools, *, moved):
        frame = observation.frame
        if frame is None or frame.depth.shape != release.frame.depth.shape:
            return
        T = tools._camera_pose(frame)
        if not np.allclose(T, release.camera_pose, rtol=0, atol=.0001) or not np.allclose(frame.K, release.frame.K):
            tools.log("release_identity", object_id=release.object_id, state="unconfirmed", reason="camera changed")
            return
        support = self._support(release, observation, tools)
        if release.support_id is not None and support is None:
            tools.log("release_identity", object_id=release.object_id, state="unconfirmed", reason="support not measured")
            return
        floor = (support["top_z"] if release.relation == "on" else tools._container_floor(support)) if support is not None else 0.
        rim = support["top_z"] if support is not None else 0.
        depth = np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, np.nan)
        xyz = world_points(frame, T)
        before = release.frame.depth
        newly_visible = np.isfinite(before) & (before > 0) & (before - depth > .01)
        departed = np.isfinite(before) & np.isfinite(depth) & (depth - before > .01)
        if moved and (not release.mask.any() or departed[release.mask].mean() < .35):
            tools.log("release_identity", object_id=release.object_id, state="unconfirmed", reason="source disappearance not confirmed")
            return
        candidates = []
        for mark, raw in observation.measured.items():
            if abs((raw["top_z"] - floor) - release.geometry["height"]) > max(.015, release.geometry["height"] * .15):
                continue
            signature = raw.get("colour_signature")
            old_signature = release.geometry.get("colour_signature")
            if signature is None or old_signature is None:
                continue
            similarity = float(np.sqrt(np.array(signature) * old_signature).sum() / 3)
            if not np.isfinite(similarity) or similarity < .80:
                continue
            # Destination floor/rim pixels can leak into the object mask. Use
            # surfaces above the freshly measured rim to locate the rigid body.
            mask = observation.marks[mark] & np.isfinite(xyz[:, :, 2]) & (xyz[:, :, 2] > rim + .005)
            if mask.sum() < max(60, release.mask.sum() * .25):
                continue
            if moved:
                if newly_visible[mask].mean() < .5:
                    continue
            else:
                overlap = mask & release.mask
                if mask_iou(mask, release.mask) < .60 or not overlap.any():
                    continue
                if (np.abs(before[overlap] - depth[overlap]) < .004).mean() < .85:
                    continue
            centre = np.median(xyz[mask, :2], axis=0)
            distance = float(np.linalg.norm(centre - release.target_xy))
            if distance > (.08 if moved else .025):
                continue
            # What it stands on. After a release the robot knows: it put the object on this support, and the top
            # height check above already confirms it stands there. Perception cannot see a support that the object
            # now covers (a box on a box snaps to the table), so its guess is not used for a release.
            if moved:
                base = floor
            elif raw.get("support_confident", False) and abs(raw["support_z"] - floor) <= .012:
                base = raw["support_z"]
            else:
                continue
            geometry, reason = measure(mask, frame.depth, frame.K, T, None)
            if geometry is None:
                continue
            refined = geometry.to_dict()
            # The generic round fit can turn a mug's rim/handle into a large
            # circular envelope. Identity gates use the actual observed body
            # spans, not the size of that conservative collision approximation.
            observed_size = cv2.minAreaRect(xyz[mask, :2].astype(np.float32))[1]
            size, old_size = sorted(observed_size), sorted(release.geometry["footprint"])
            if any(a < b * .65 or a > b * 1.8 for a, b in zip(size, old_size)):
                continue
            # Retain all upper-body surfaces and the prior rigid-body size;
            # a partial view must not shrink the collision envelope.
            points = xyz[mask, :2] - refined["centre"][:2]
            if refined["yaw_deg"] is None:
                diameter = max(float(np.linalg.norm(points, axis=1).max() * 2 + .002), max(old_size))
                refined["extents"] = [diameter, diameter]
            else:
                angle = np.radians(refined["yaw_deg"])
                R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                bounds = 2 * np.abs(points @ R).max(axis=0) + .002
                order = np.argsort(bounds)
                bounds[order] = np.maximum(bounds[order], old_size)
                refined["extents"] = bounds.tolist()
            refined["footprint"] = sorted(refined["extents"], reverse=True)
            refined["observed_footprint"] = cv2.convexHull(xyz[mask, :2].astype(np.float32)).reshape(-1, 2).tolist()
            refined["identity_evidence"] = "executed_release_new_rgbd"
            refined["top_z"] = max(refined["top_z"], raw["top_z"], base + release.geometry["height"])
            refined.update(support_z=base, support_confident=True,
                           height=refined["top_z"] - base, colour_signature=signature)
            refined["centre"][2] = base + refined["height"] / 2
            candidates.append((mark, mask, refined, similarity, distance))
        if len(candidates) != 1:
            tools.log("release_identity", object_id=release.object_id,
                      state="ambiguous" if candidates else "unconfirmed", candidate_marks=[row[0] for row in candidates])
            return
        mark, mask, geometry, similarity, distance = candidates[0]
        contenders = [oid for oid, old in tools.world.objects.items() if oid not in (release.object_id, release.support_id)
                      and old.status not in ("held", "merged") and old.mask is not None
                      and old.mask.shape == mask.shape and mask_iou(old.mask, mask) >= .30]
        if contenders:
            tools.log("release_identity", object_id=release.object_id, state="ambiguous", competing_ids=contenders)
            return
        record = tools.world.objects[release.object_id]
        raw_footprint = list(observation.measured[mark]["footprint"])
        # Supply fresh measured pose/mask before the normal one-to-one matcher;
        # this makes it retain the source ID without accepting a planned pose.
        record.mask, record.geometry = mask.copy(), deepcopy(geometry)
        observation.marks[mark], observation.measured[mark] = mask, geometry
        self.stationary[release.object_id] = Release(release.object_id, release.support_id,
            np.array(geometry["centre"][:2]), release.geometry, frame, T.copy(), mask.copy(), release.relation)
        tools.log("release_identity", object_id=release.object_id, state="matched" if moved else "retained", mark=mark,
                  appearance_similarity=similarity, search_distance_mm=distance * 1000,
                  raw_footprint=raw_footprint,
                  measured_centre=geometry["centre"], measured_footprint=geometry["footprint"],
                  evidence=("unique newly visible surface above measured support rim" if moved else
                            "same surface mask and depth at the last observed pose"))
        return True

    def _remember_support(self, oid, observation, tools):
        if oid is None or oid in self.supports:
            return
        mark = next((mark for mark, current in observation.object_ids.items() if current == oid), None)
        if mark is None:
            return
        geometry = tools.world.objects[oid].geometry
        if not geometry.get("support_confident", False):
            return
        frame, mask = observation.frame, observation.marks[mark]
        T = tools._camera_pose(frame)
        xyz = world_points(frame, T)
        angle = np.radians(geometry.get("yaw_deg") or 0.)
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        local = (xyz[:, :, :2] - geometry["centre"][:2]) @ R
        rim = mask & np.isfinite(xyz[:, :, 2]) & (np.abs(xyz[:, :, 2] - geometry["top_z"]) < .003)
        x = rim & (np.abs(local[:, :, 0]) > geometry["extents"][0] * .4)
        y = rim & (np.abs(local[:, :, 1]) > geometry["extents"][1] * .4)
        if min(x.sum(), y.sum()) >= 30:
            self.supports[oid] = Support(deepcopy(geometry), frame, T.copy(), mask.copy(), x, y)

    def _restore_support(self, oid, observation, tools):
        """Occluded floor measurements may drift; two stationary rim directions anchor the rigid support."""
        saved = self.supports[oid]
        frame = observation.frame
        if (frame is None or frame.depth.shape != saved.frame.depth.shape
                or not np.allclose(tools._camera_pose(frame), saved.camera_pose, rtol=0, atol=.0001)):
            self.supports.pop(oid)
            return
        unchanged = np.isfinite(frame.depth) & (frame.depth > 0) & (np.abs(frame.depth - saved.frame.depth) < .003)
        x_count, y_count = int((unchanged & saved.rim_x).sum()), int((unchanged & saved.rim_y).sum())
        if x_count < max(30, saved.rim_x.sum() * .4) or y_count < max(30, saved.rim_y.sum() * .4):
            self.supports.pop(oid)
            tools.log("support_tracking", object_id=oid, state="unconfirmed", reason="stationary rim evidence lost")
            return
        marks = [mark for mark, mask in observation.marks.items() if mask_iou(mask, saved.mask) >= .30]
        if len(marks) != 1:
            return
        mark = marks[0]
        observation.measured[mark] = deepcopy(saved.geometry)
        tools.world.objects[oid].geometry = deepcopy(saved.geometry)
        tools.world.objects[oid].mask = observation.marks[mark].copy()
        tools.log("support_tracking", object_id=oid, state="retained", mark=mark,
                  unchanged_rim_x=x_count, unchanged_rim_y=y_count,
                  evidence="fresh depth agrees on two perpendicular rim directions")

    @staticmethod
    def _support(release, observation, tools):
        if release.support_id is None:
            return None
        if release.support_id not in tools.world.objects:
            return None
        expected = tools.world.objects[release.support_id].geometry
        candidates = [g for g in observation.measured.values()
                      if np.linalg.norm(np.array(g["centre"][:2]) - expected["centre"][:2]) < .02
                      and abs(g["top_z"] - expected["top_z"]) < .01
                      and g.get("support_confident", False)]
        return candidates[0] if len(candidates) == 1 else None

    @staticmethod
    def _record_input(observation, tools):
        """Preserve overlapping raw masks; display labels discard overlaps."""
        directory = getattr(tools, "run_dir", None)
        if directory is None:
            return
        try:
            directory = Path(directory) / "images"
            directory.mkdir(parents=True, exist_ok=True)
            prefix = observation.frame_id + "_tracking"
            np.savez_compressed(directory / (prefix + ".npz"),
                                **{str(mark): mask for mark, mask in observation.marks.items()})
            (directory / (prefix + ".json")).write_text(json.dumps({"frame_id": observation.frame_id,
                "masks_file": prefix + ".npz", "measured": observation.measured},
                default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)) + "\n")
        except (OSError, ValueError) as error:
            tools.log("tracking_export_error", frame_id=observation.frame_id, error=str(error))
