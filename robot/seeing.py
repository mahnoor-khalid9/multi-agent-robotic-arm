"""Seeing: the table camera's picture turned into measured objects, and the pictures the workers are shown.

YOLO outlines, corrected with what the robot knows it put down (Outlines) and with the bottle-cap rule (parts);
The library's depth geometry measures each outline; the scene estimator keeps identities across pictures. Nothing is
decided here.
"""
import shutil
import time

import cv2
import numpy as np

from agent.tools import perception as library_perception
from dataclasses import replace

from perception.detector import Detection
from robot.scene_change import scene_changed
from robot.scene_estimator import SceneEstimator

_library_parts = library_perception.parent_of_parts


def parts(masks, measured):
    """Which YOLO outlines are a part of another object: {part: body}.

    The library's rule, plus the case it misses: YOLO outlines a bottle's cap separately from the bottle. The cap is a
    smaller outline whose centre is inside a tall body's footprint, reaching at most 35 mm above the body's top
    and touching it in the picture. Joined, they are measured as one object again."""
    parents = _library_parts(masks, measured)
    for k, g in measured.items():
        if k in parents or k in parents.values():
            continue
        bodies = []
        for j, h in measured.items():
            if j == k or j in parents or masks[j].sum() < 1.5 * masks[k].sum():
                continue
            apart = np.hypot(g["centre"][0] - h["centre"][0], g["centre"][1] - h["centre"][1])
            near = cv2.dilate(masks[j].astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
            if (h["height"] > 1.3 * max(h["footprint"]) and max(g["footprint"]) < min(h["footprint"])
                    and -0.006 < g["top_z"] - h["top_z"] < 0.035 and apart < 0.5 * min(h["footprint"])
                    and (masks[k] & near).any()):
                bodies.append(j)
        if len(bodies) == 1:
            parents[k] = bodies[0]
    return parents


def solid(patch, smallest=150):
    """The compact pieces of a pixel patch, largest first; thin rims and specks are dropped."""
    opened = cv2.morphologyEx(patch.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    sizes = {i: stats[i, cv2.CC_STAT_AREA] for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= smallest}
    return [labels == i for i in sorted(sizes, key=sizes.get, reverse=True)]


class Outlines:
    """YOLO's outlines, corrected with what the robot knows it put down. library_hooks puts it in place of the detector.

    The table camera does not move, so after a release the pixels that came closer to the camera since the last
    table picture are the object just put down. That patch is remembered for as long as its depth stays the same.
    1. YOLO often draws the tray's outline, or one ring around a group, over a put-down object. The patch is cut
       out of every such outline, so a tray is measured as a tray and not as tall as the carton standing on it.
    2. When YOLO draws no outline of its own for a put-down object, the patch is its outline.
    3. An extra outline that only lies on other outlines is dropped."""

    def __init__(self, tools):
        self.yolo, self.snapshot = tools.detector, tools.bridge.snapshot
        self.frame = self.depth = self.home = None  # the frame looked at; the last table picture's depth; the arm's pose in it
        self.released, self.placed = False, []  # an object was just put down; the patches of put-down objects

    def take(self, camera):
        self.frame = self.snapshot(camera)
        return self.frame

    def __getattr__(self, name):  # unified perception: verify() and last of the wrapped detector
        if name == "yolo":
            raise AttributeError(name)
        return getattr(self.yolo, name)

    def detect(self, rgb):
        found = self.yolo.detect(rgb)
        if self.frame is None or self.frame.camera != "table":
            return found
        depth, q = np.nan_to_num(self.frame.depth, posinf=0.0), np.asarray(self.frame.q)
        self.home = q if self.home is None else self.home
        if np.abs(q - self.home).max() < 0.03:  # only pictures with the arm in the same pose are compared
            if self.depth is not None:
                changed = np.abs(depth - self.depth) > 0.01
                new = solid(changed & (depth > 0) & (depth < self.depth))[:1] if self.released else []
                for patch in new:  # the new object hides part of what was put down before it
                    self.placed = [old & ~patch for old in self.placed]
                self.placed = [p for p in self.placed if p.sum() >= 150 and changed[p].mean() < 0.5] + new
            self.depth, self.released = depth, False
        cut = []  # what is left of the outlines that reached over a put-down object
        for patch in self.placed:
            size, wide = patch.sum(), cv2.dilate(patch.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            inside = [d for d in found if (d.mask & patch).sum() > 0.5 * d.mask.sum()]  # its outline, or its cap's
            own = [d for d in inside if (d.mask & patch).sum() > 0.5 * size]
            for d in [d for d in found if (d.mask & patch).any() and not any(d is i for i in inside)]:
                rest = np.any(solid(d.mask & ~wide) or [np.zeros_like(patch)], axis=0)  # a tray, a ring around a group
                reached = (d.mask & patch).sum() > 0.2 * size or any(d is c for c in cut)
                found, cut = [f for f in found if f is not d], [c for c in cut if c is not d]
                if rest.any():
                    found.append(replace(d, mask=rest))
                    cut += [found[-1]] if reached else []
            if not own:  # YOLO drew no outline of its own for it: the patch is its outline
                found.append(Detection(patch, 1.0))
        for d in sorted(cut, key=lambda d: d.mask.sum()):  # a ring's rest lies on the tray: not an object
            others = np.any([f.mask for f in found if f is not d], axis=0)
            if (d.mask & others).sum() > 0.6 * d.mask.sum():
                found = [f for f in found if f is not d]
        # Internal class-agnostic outlines (unified perception) are pieces, not objects: they never make an object's
        # outline look like a group (the grill over its grate pieces, live 2026-12-16).
        # Internal outlines are never dropped here either: they stay as evidence (registered only if verified).
        resolved = [d for d in found if d.resolved]
        # A small object only the open-vocabulary channels found lies wholly inside big outlines (grill, table): only
        # smaller outlines can be its "parts". YOLO's outlines keep the study-v1 rule.
        return [d for d in found if not d.resolved or not self.group(
            d, resolved if d.yolo else [f for f in resolved if f.mask.sum() < d.mask.sum()])]

    @staticmethod
    def group(outline, found):
        """Is this an extra outline drawn over parts of two or more objects that have their own outlines?"""
        size = outline.mask.sum()
        parts = [d.mask & outline.mask for d in found if d is not outline]
        parts = [p for p in parts if p.sum() > 0.15 * size]
        return len(parts) >= 2 and np.any(parts, axis=0).sum() > 0.6 * size


class Eyes:
    """The measured scene of the last table picture: view (the library's observation), objects {id: sizes, position, hollow,
    crop}, boxes {id: pixel box}, and the camera's K and pose T."""

    def __init__(self, tools, say):
        self.t, self.say = tools, say
        self.outlines = Outlines(tools)
        self.scene_estimator = SceneEstimator()
        self.names = self.scene_estimator.names  # filled by the team's naming; published with the scene
        self.view = self.K = self.T = None
        self.objects, self.boxes = {}, {}
        self.valid = False

    # ------------------------------------------------------------------ one table picture
    def look(self):
        """Returns (plain picture, numbered picture, {id: measurements + close-up}). A picture with objects not seen
        before is taken twice: a new object is confirmed by a second, distinct capture."""
        self.valid = False
        rgb, numbered, objects = self._measure()
        if self.scene_estimator.needs_confirmation:
            self.say("robot", "confirming new scene objects with another RGB-D capture")
            rgb, numbered, objects = self._measure()
        frame = self.view.frame
        self.K, self.T = frame.K, self.t._camera_pose(frame)
        for oid, depth_mm in self._hollow(objects).items():
            objects[oid]["hollow"] = depth_mm
        self.objects = objects
        self.directory = getattr(self.t, "run_dir", None)
        self.wall_time = time.time() - max(0, time.monotonic() - getattr(self.view, "taken_at", time.monotonic()))
        self.valid = True
        return rgb, numbered, objects

    def _measure(self):
        t = self.t
        obs = t.perceive("table")
        t.update_world(obs)
        t.collision_observation = obs
        numbered, objects = obs.rgb.copy(), {}
        self.view, self.boxes = obs, {}
        for mark, oid in sorted(obs.object_ids.items(), key=lambda item: item[1]):
            if oid == t.held_object or mark not in obs.marks:
                continue
            g, mask = t.world.objects[oid].geometry, obs.marks[mark].astype(np.uint8)
            x, y, w, h = self.boxes[oid] = cv2.boundingRect(mask)
            pad = max(int(0.4 * max(w, h)), 20)
            crop = obs.rgb[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
            scale = max(1, int(np.ceil(448 / max(crop.shape[:2]))))
            objects[oid] = {
                "width": round(g["footprint"][0] * 1000), "length": round(g["footprint"][1] * 1000),
                "height": round(g["height"] * 1000), "x": round(g["centre"][0] * 1000), "y": round(g["centre"][1] * 1000),
                "crop": cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
            }
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(numbered, contours, -1, (0, 0, 0), 2)
            tag = f"#{oid}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            tx, ty = x, max(y - 6, th + 4)
            cv2.rectangle(numbered, (tx - 2, ty - th - 4), (tx + tw + 2, ty + 3), (0, 0, 0), -1)
            cv2.putText(numbered, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(t.run_dir / "images" / f"{obs.frame_id}_numbered.jpg"), cv2.cvtColor(numbered, cv2.COLOR_RGB2BGR))
        return obs.rgb, numbered, objects

    def _hollow(self, objects):
        """For every object, how many mm its inside lies below its rim (a tray, a box without lid; 0 for a solid)."""
        frame = self.view.frame
        fx, fy, cx, cy = frame.K
        v, u = np.mgrid[:frame.depth.shape[0], :frame.depth.shape[1]]
        z = np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, np.nan)
        world = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=-1) @ self.T[:3, :3].T + self.T[:3, 3]
        hollow = {}
        for mark, oid in self.view.object_ids.items():
            if oid not in objects:
                continue
            g = self.t.world.objects[oid].geometry
            points = world[self.view.marks[mark].astype(bool)]
            points = points[np.isfinite(points[:, 2])]
            a = np.radians(g.get("yaw_deg") or 0.0)
            along = (points[:, :2] - g["centre"][:2]) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            share = np.abs(along / (np.asarray(g["extents"][:2]) / 2)).max(axis=1)  # 0 in the middle, 1 at the edge
            middle, rim = points[share < 0.6, 2], points[(share > 0.8) & (share < 1.05), 2]
            deep = float(np.percentile(rim, 90) - np.median(middle)) if len(middle) > 50 and len(rim) > 50 else 0.0
            hollow[oid] = max(round(deep * 1000), 0)
        return hollow

    # ------------------------------------------------------------------ is the scene still the one measured?
    def problem(self):
        """Why the measured scene cannot be used for motion now (unresolved identities, unmatched releases), or None."""
        return self.scene_estimator.problem()

    def is_current(self):
        if not self.valid or not self.t.is_fresh(self.view) or self.problem():
            return False
        return not scene_changed(self.view.frame, self.t.bridge.snapshot("table"))

    def revision(self):
        return self.scene_estimator.revision

    # ------------------------------------------------------------------ publishing (logs and the live screen)
    def publish_names(self, names):
        """Publish names for the current measured masks, without changing world geometry."""
        visible = {}
        for mark, oid in self.view.object_ids.items():
            if oid in self.objects and names.get(oid):
                description = dict(self.view.descriptions.get(mark) or {})
                description["name"] = visible[oid] = names[oid]
                self.view.descriptions[mark] = description
        self.t.log("object_names", frame_id=self.view.frame_id, names=visible)
        self.scene_estimator.publish(self.view, self.t)
        if self.t.live is not None:
            self.t.live.perception(self.view, stamp=getattr(self, "wall_time", None))

    def reuse(self):
        """Carry the cached scene's images into the active log without another inference."""
        source, target = getattr(self, "directory", None), self.t.run_dir
        if source is not None and source != target:
            (target / "images").mkdir(parents=True, exist_ok=True)
            for path in (source / "images").glob(f"{self.view.frame_id}_*"):
                shutil.copy2(path, target / "images" / path.name)
        self.t.log("scene_cache", frame_id=self.view.frame_id, source_dir=str(source))
        self.publish_names(self.names)

    # ------------------------------------------------------------------ pictures for the workers
    def pictures(self):
        """A table picture and a wrist picture as they are now, without re-measuring or re-naming the scene: while
        the arm is in view a new measurement would merge a held object with what it touches."""
        table = self.t.bridge.snapshot("table").rgb
        try:
            wrist = self.t.wrist_picture("situation").get("rgb")
        except Exception as error:  # the table picture alone still lets the worker act
            self.t.log("wrist_picture_error", error=repr(error))
            wrist = None
        return table, wrist

    def zoom(self, box, around=0):
        """A close-up of the table picture around a pixel box (x0, y0, x1, y1), with `around` more pixels of table on
        every side. Returns (picture, (left, top, width, height, scale))."""
        h, w = self.view.rgb.shape[:2]
        pad = max(60, int(0.25 * max(box[2] - box[0], box[3] - box[1]))) + around
        left, top = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
        crop = self.view.rgb[top:min(int(box[3]) + pad, h), left:min(int(box[2]) + pad, w)]
        scale = max(1, round(900 / max(crop.shape[:2])))
        picture = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return picture, (left, top, crop.shape[1], crop.shape[0], scale)

    def pixel(self, point):
        """Where a world point (m) appears in the table picture."""
        fx, fy, cx, cy = self.K
        seen = (np.asarray(point, float) - self.T[:3, 3]) @ self.T[:3, :3]
        return fx * seen[0] / seen[2] + cx, fy * seen[1] / seen[2] + cy

    def ray_at_height(self, u, v, height):
        """The world (x, y) where the camera ray through pixel (u, v) meets the height z = height."""
        fx, fy, cx, cy = self.K
        ray = self.T[:3, :3] @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        return (self.T[:3, 3] + (height - self.T[2, 3]) / ray[2] * ray)[:2]

    # ------------------------------------------------------------------ what stands where
    def floor_of(self, oid):
        """The z an object put on or in this measured object stands at: a container's floor, otherwise its top."""
        g = self.t.world.objects[oid].geometry
        return self.t._container_floor(g) if self.objects[oid].get("hollow", 0) > 10 else g["top_z"]

    def surface_under(self, xy, skip=None):
        """The highest measured object whose footprint contains the point xy (world, m), as (id or None for the
        table, its top z, the z an object put on or in it stands at)."""
        best = (None, 0.0, 0.0)
        for oid in self.objects:
            if oid == skip:
                continue
            g = self.t.world.objects[oid].geometry
            a = np.radians(g.get("yaw_deg") or 0.0)
            local = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ (np.asarray(xy) - g["centre"][:2])
            if np.all(np.abs(local) <= np.asarray(g["extents"][:2]) / 2) and g["top_z"] > best[1]:
                best = (oid, float(g["top_z"]), float(self.floor_of(oid)))
        return best
