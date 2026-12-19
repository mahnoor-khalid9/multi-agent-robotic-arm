#!/usr/bin/env python3
"""The live screen of v3/dialogue: the library's dashboard (src/agent/dashboard.py, not changed) with a second camera panel, so
the table camera and the wrist camera are both visible all the time.

    +-----------------------------+----------------------+
    | main camera + outlines      | the other camera     |
    | ('c' swaps the two)         | (live, no outlines)  |
    +-----------------------------+----------------------+
    | task | state | target                              |
    | live agent logs                                    |
    +----------------------------------------------------+

Read-only like the library's dashboard: its own process, system Python and ROS 2, started by launch.sh.
    keys: q close | c swap the cameras | arrows PgUp PgDn End: logs
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from agent import dashboard as d  # noqa: E402


# One outline and one spaced callout for each resolved physical object.
def draw_scene(image, masks, names, highlights=None):
    out = image.copy()
    highlights = highlights or {}
    if not masks:
        return out, []
    foreground = np.logical_or.reduce(list(masks.values())).astype(np.uint8)
    integral = cv2.integral(foreground)
    height, width = out.shape[:2]
    occupied, labels = [], []
    for oid in sorted(masks, key=lambda oid: (oid not in highlights, oid)):
        mask = masks[oid]
        if not mask.any():
            continue
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        colour = highlights.get(oid, (70, 70, 70))
        cv2.drawContours(out, contours, -1, colour, 2 if oid in highlights else 1)
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        text = f"#{oid} {names.get(oid) or 'naming...'}"[:48]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        bw, bh = tw + 12, th + 12
        if bw + 4 > width or bh + 56 > height:
            continue
        preferred = (x + w/2 - bw/2, y + h + 7)
        candidates = [(preferred[0]+dx, preferred[1]+dy)
                      for dy in (0, -h-bh-14, bh+6, -h-2*bh-20, 2*bh+12)
                      for dx in (0, -bw-8, bw+8)]
        candidates += [(u, v) for v in range(28, max(29, height-bh-26), bh+6)
                       for u in range(2, max(3, width-bw-2), max(20, bw//2))]
        best = None
        for u, v in candidates:
            u, v = int(np.clip(u, 2, max(2, width-bw-2))), int(np.clip(v, 28, max(28, height-bh-26)))
            rect = (u, v, u+bw, v+bh)
            if any(u < r[2]+4 and u+bw+4 > r[0] and v < r[3]+4 and v+bh+4 > r[1] for r in occupied):
                continue
            pixels = integral[v+bh, u+bw]-integral[v, u+bw]-integral[v+bh, u]+integral[v, u]
            score = float(pixels)*1000 + np.hypot(u-preferred[0], v-preferred[1])
            if best is None or score < best[0]:
                best = score, rect
        if best is None:
            # Excessively dense views retain the outline; no overlapping text
            # is painted. The object remains in the scene manifest/catalogue.
            continue
        rect = best[1]
        occupied.append(rect)
        points = np.concatenate(contours).reshape(-1, 2)
        centre = np.array([(rect[0]+rect[2])/2, (rect[1]+rect[3])/2])
        anchor = points[np.argmin(np.linalg.norm(points-centre, axis=1))]
        end = np.clip(anchor, rect[:2], rect[2:]).astype(int)
        cv2.line(out, tuple(map(int, anchor)), tuple(end), colour, 1, cv2.LINE_AA)
        cv2.rectangle(out, rect[:2], rect[2:], (20, 20, 20), -1)
        cv2.putText(out, text, (rect[0]+6, rect[1]+6+th), cv2.FONT_HERSHEY_SIMPLEX, .45,
                    (235, 235, 235), 1, cv2.LINE_AA)
        labels.append({"object_id": oid, "text": text, "rect": rect})
    return out, labels


SIDE = (d.MAIN[2] + 8, 0, 768, d.MAIN[3])  # x, y, w, h: right of the main camera, same height
INSET = (d.MAIN[2] - 328, 32, 320, 240)    # with the GPU column on, the right side is taken: a corner picture


class PerceptionState(d.DashState):
    """Associate detector provenance with the frame actually being displayed."""
    def reset(self, instruction):
        self.segmentations, self.pending_segmentation, self.object_names = {}, None, {}
        super().reset(instruction)

    def apply(self, event, frame_id):
        if event.get("kind") == "segmentation":
            self.pending_segmentation = event
        elif event.get("kind") == "scene_snapshot":
            self.segmentations[event.get("frame_id")] = event
        elif event.get("kind") == "object_names":
            self.object_names[event.get("frame_id")] = {int(k): v for k, v in event.get("names", {}).items()}
        elif event.get("kind") == "tool" and event.get("tool") == "perceive":
            segmentation = self.pending_segmentation or {"backend": "yolo"}
            self.segmentations[event.get("frame_id")] = segmentation
            self.pending_segmentation = None
        super().apply(event, frame_id)
        if event.get("kind") == "state" and event.get("level") == "scene" and event.get("state") == "READY":
            self.status = "WAITING"


class Screen(d.Dashboard):
    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self.rs = PerceptionState()
        if self.gpumon_dir is None:
            self.width = SIDE[0] + SIDE[2]

    def detector_name(self):
        provenance = self.rs.segmentations.get((self.perc or {}).get("frame_id"), {})
        return {"sam3.1": "SAM 3.1", "yolo-sam3.1": "SAM 3.1 (YOLO boxes)", "yolo": "YOLO"}.get(provenance.get("backend"), "SEGMENTATION")

    def annotated(self, cam):
        with self.lock:
            frame = self.frames.get(cam)
            image = frame[0].copy() if frame is not None else None
        if image is not None and not self.rs.moving and self.capture_rgb is not None and (self.perc or {}).get("camera") == cam:
            image = self.capture_rgb.copy()
        if image is None or self.rs.moving or self.labels is None or (self.perc or {}).get("camera") != cam:
            return image
        if image.shape[:2] != self.labels.shape[:2]:
            return image
        independent = None
        filename = self.perc.get("masks_file")
        if filename:
            key = (filename, self.perc.get("scene_revision"))
            if getattr(self, "_scene_mask_key", None) != key:
                try:
                    with np.load(self.live_dir / filename, allow_pickle=False) as archive:
                        loaded = {int(mark): archive[mark].copy() for mark in archive.files}
                    if any(mask.shape != image.shape[:2] or mask.dtype != np.bool_ for mask in loaded.values()):
                        return image
                    self._scene_masks, self._scene_mask_key = loaded, key
                except (OSError, ValueError):
                    return image
            independent = self._scene_masks
        masks, names, highlights = {}, {}, {}
        selected = self.highlight()
        published = self.rs.object_names.get(self.perc.get("frame_id"), {})
        for mark, record in self.perc.get("marks", {}).items():
            oid = record.get("object_id")
            if oid is None:
                continue
            description = record.get("description") or {}
            name = published.get(oid) or description.get("name")
            mask = independent.get(int(mark)) if independent is not None else self.labels == int(mark)
            if mask is not None and mask.any():
                masks[oid], names[oid] = mask, name
                if int(mark) in selected:
                    highlights[oid] = selected[int(mark)][0]
        return draw_scene(image, masks, names, highlights)[0]

    def camera_caption(self, cam):
        perc = self.perc or {}
        samples = self.fps[cam]
        fps = (len(samples) - 1) / (samples[-1] - samples[0]) if len(samples) > 1 and samples[-1] > samples[0] else 0.0
        if perc.get("camera") != cam:
            return f"{cam} LIVE | stream {fps:.1f} fps | no segmentation for this camera"
        mode = "LIVE (motion; masks hidden)" if self.rs.moving else "CAPTURED" if self.capture_rgb is not None else "LIVE"
        age = f"{max(0, time.time() - perc['time']):.0f}s ago" if perc.get("time") else "unknown age"
        count = len(perc.get("marks", {}))
        provenance = self.rs.segmentations.get(perc.get("frame_id"), {})
        raw = provenance.get("raw_masks")
        if raw is None and "instances" in provenance:
            raw = len(provenance["instances"])
        masks = f"{raw} masks -> {count} objects" if raw is not None else f"{count} objects"
        return (f"{self.detector_name()} | {cam} {mode} {perc.get('frame_id', '-')} | {masks} | {age}"
                f" | startup + scene changes | stream {fps:.1f} fps")

    def draw_main(self, canvas):
        x, y, w, h = d.MAIN
        cam = self.active_camera()
        img = self.annotated(cam)
        if img is None:
            canvas[y:y + h, x:x + w] = (20, 20, 20)
            d._put(canvas, f"waiting for the {cam} camera ...", x + 40, y + h // 2, d.MUTED, 0.8, 2)
            return
        canvas[y:y + h, x:x + w] = d.fit(img, w, h)
        cv2.rectangle(canvas, (x, y + h - 24), (x + w, y + h), (0, 0, 0), -1)
        d._put(canvas, self.camera_caption(cam)[:150], x + 8, y + h - 8, (220, 220, 220), 0.4)
        title = f"{cam.upper()} CAMERA + {self.detector_name()}"
        title_width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        cv2.rectangle(canvas, (x, y), (x + min(w, title_width + 300), y + 24), (0, 0, 0), -1)
        d._put(canvas, title, x + 8, y + 17, d.FG, 0.45, 1)
        lx = x + 24 + title_width
        for word, col in (("target", d.TARGET_C), ("destination", d.DEST_C), ("asked", d.CAND_C)):
            cv2.rectangle(canvas, (lx, y + 8), (lx + 16, y + 16), col, -1)
            d._put(canvas, word, lx + 20, y + 17, d.FG, 0.4)
            lx += 30 + cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]

    def draw_second(self, canvas, rect) -> None:
        x, y, w, h = rect
        cam = "table" if self.active_camera() == "wrist" else "wrist"
        with self.lock:
            frame = self.frames.get(cam)
        canvas[y:y + h, x:x + w] = (20, 20, 20)
        if frame is None:
            d._put(canvas, f"waiting for the {cam} camera ...", x + 20, y + h // 2, d.MUTED, 0.6, 1)
        else:
            canvas[y:y + h, x:x + w] = d.fit(frame[0], w, h)
            age = time.time() - frame[1]
            cv2.rectangle(canvas, (x, y), (x + 250, y + 24), (0, 0, 0), -1)
            d._put(canvas, f"{cam.upper()} CAMERA" + ("  live" if age < 2 else f"  last picture {age:.0f} s ago"), x + 8, y + 17, d.FG, 0.45)
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), d.LINE, 1)

    def render(self) -> np.ndarray:
        if self.gpumon_dir is not None:
            canvas = super().render()
            self.draw_second(canvas, INSET)
            return canvas
        canvas = np.full((d.H, self.width, 3), d.BG, np.uint8)
        self.draw_main(canvas)
        self.draw_second(canvas, SIDE)
        self.draw_task(canvas)
        _, y, _, h = d.LOGS
        self.draw_logs(canvas, y0=y + 4, y1=y + h - 4, x0=10, chars=int(125 * self.width / d.MAIN[2]))
        for ax, ay, aw, ah in (d.MAIN, (0, d.TASK[1], self.width, d.TASK[3]), (0, y, self.width, h)):
            cv2.rectangle(canvas, (ax, ay), (ax + aw - 1, ay + ah - 1), d.LINE, 1)
        self.draw_bar(canvas)
        return canvas


if __name__ == "__main__":
    d.Dashboard = Screen
    sys.exit(d.main())
