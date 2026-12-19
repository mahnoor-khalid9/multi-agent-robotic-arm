"""Unified perception behind the existing Detector contract: detect(rgb) -> [Detection].

Channels, run one after another on the GPU:
  YOLO                the existing detector, unchanged: every YOLO detection is still returned
  Gemma inventory     one whole-scene call: the kinds of things visible (reused by the confirming capture)
  Grounding DINO      boxes for those names; SAM 2.1 outlines each box
  SAM 2.1 grid        class-agnostic outlines (one point per grid cell, best of 3, overlap cleanup)
Fusion (mask overlap >= ASSOC is one instance):
  YOLO instance                    returned as today (YOLO's mask), with any DINO label attached
  DINO-labelled instance, no YOLO  returned: an identity hypothesis supported by grounding (YOLO missed it)
  SAM-only instance                returned with resolved=False: perceive() keeps it internal; it becomes an object only
                                   if verify() names it blind and the name is an inventory kind no instance carries
Names shown to the agents still come from the existing blind crop naming (team/perception.py); labels are evidence.
The request is never used. Ported from perception_bench (channels.py sam2_candidates/_nms, gemma_names.py INVENTORY_V2).
"""
from __future__ import annotations

import json
import re
import time

import cv2
import numpy as np

from perception.detector import Detection
import settings

DINO = settings.GROUNDING_DINO  # the models are set in settings.py
SAM = settings.SAM
DINO_REV, SAM_REV = settings.GROUNDING_DINO_REVISION, settings.SAM_REVISION
BOX_THR, TEXT_THR = 0.30, 0.25  # LangSAM defaults, as in the benchmark
GRID, BATCH, PRED_IOU, NMS = 32, 16, 0.80, 0.7  # benchmark sam2_wide; smaller batches for memory
MIN_AREA, MAX_AREA = 80, 0.40  # px; image fraction (0.40 keeps the grill, 17 % of the image)
ASSOC = 0.5  # mask IoU: the same instance
INVENTORY_REUSE_S = 60.0  # the confirming capture follows within seconds: same scene, same inventory
MAX_VERIFY = 6  # blind naming calls per capture at most

INVENTORY = """Look at this table image. List the separate visible objects and containers a person could pick
up, move or put things on, including trays, boxes, bins, boards, stands and appliances. Return ONLY a JSON array of
short singular noun phrases. Name each object by what it is, its everyday category ("jar", "lid", "knife", "steak",
"chicken leg", "shoe", "cup", "block", "tray"), adding a colour or material word only when it helps tell similar
objects apart ("red block", "glass jar"). Do not describe an object by its geometric shape ("cylinder", "disc",
"cube", "box shape") unless you truly cannot tell what it is. List each kind once even if several instances exist.
Do not list the table, robot, gripper, shadows or printed pictures. Do not infer hidden objects. Use at most 32
phrases. If there are no objects, return []."""

SAME_KIND = """Name of one object seen up close: "{name}".
Names of kinds of objects seen in the whole picture: {kinds}.
Which listed name, if any, names the same kind of object (the same thing, not just the same colour or material)?
Answer ONLY with that name copied exactly, or "none"."""


def mask_iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def parse_list(reply: str) -> list[str]:
    m = re.search(r"\[.*\]", reply, re.S)
    try:
        v = json.loads(m[0]) if m else []
    except json.JSONDecodeError:
        return []
    return [str(x).strip() for x in v if isinstance(x, str) and x.strip()][:32]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


class FusionDetector:
    def __init__(self, gemma, yolo, device: str = "cuda:0") -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
        self.torch, self.gemma, self.yolo, self.dev = torch, gemma, yolo, device
        self.dproc = AutoProcessor.from_pretrained(DINO, revision=DINO_REV)
        self.dmodel = AutoModelForZeroShotObjectDetection.from_pretrained(DINO, revision=DINO_REV).to(device).eval()
        self.smodel = Sam2Model.from_pretrained(SAM, revision=SAM_REV).to(device).eval()
        self.sproc = Sam2Processor.from_pretrained(SAM, revision=SAM_REV)
        self.inventory, self.inventory_at = [], -1e9
        self.unaccounted: list[str] = []
        self.last: dict = {}  # timings and counts of the last call, logged by perceive()

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        t, T = time.monotonic(), {}
        self.torch.cuda.reset_peak_memory_stats()
        yolo = self.yolo.detect(rgb)
        T["yolo_s"] = time.monotonic() - t
        t = time.monotonic()
        reused = time.monotonic() - self.inventory_at < INVENTORY_REUSE_S
        if not reused:
            self.inventory = parse_list(self.gemma.ask(INVENTORY, images=[rgb], max_new_tokens=512))
            self.inventory_at = time.monotonic()
        T["inventory_s"] = time.monotonic() - t
        t = time.monotonic()
        labelled = self._ground(rgb) if self.inventory else []
        T["dino_sam_s"] = time.monotonic() - t
        t = time.monotonic()
        grid = self._grid(rgb)
        T["sam_grid_s"] = time.monotonic() - t
        # fusion: YOLO instances first (unchanged), then DINO-labelled outlines, then SAM-only outlines
        inst = [{"mask": d.mask, "score": d.score, "labels": [], "yolo": True} for d in yolo]
        for s, label, m in labelled:
            same = next((x for x in inst if mask_iou(x["mask"], m) >= ASSOC), None)
            if same:
                same["labels"].append(label)
            else:
                inst.append({"mask": m, "score": s, "labels": [label], "yolo": False})
        unresolved = []
        for s, m in grid:
            if not any(mask_iou(x["mask"], m) >= ASSOC for x in inst + unresolved):
                unresolved.append({"mask": m, "score": s, "labels": [], "yolo": False})
        carried = {l for x in inst for l in x["labels"]}
        self.unaccounted = [k for k in self.inventory if k not in carried]
        out = [Detection(x["mask"], float(x["score"]), label=(x["labels"] or [None])[0], resolved=True,
                         yolo=x["yolo"]) for x in inst]
        out += [Detection(x["mask"], float(x["score"]), resolved=False, yolo=False) for x in unresolved]
        self.stages = {"1 YOLO": [d.mask for d in yolo], "2 SAM grid": [m for _, m in grid],
                       "3 DINO+SAM": [m for _, _, m in labelled], "4 fused: resolved": [d.mask for d in out if d.resolved],
                       "4 fused: internal": [d.mask for d in out if not d.resolved]}
        self.last = {**{k: round(v, 3) for k, v in T.items()}, "inventory": self.inventory, "inventory_reused": reused,
                     "unaccounted": self.unaccounted, "yolo": len(yolo), "dino": len(labelled), "sam_grid": len(grid),
                     "dino_only": sum(not x["yolo"] for x in inst), "unresolved": len(unresolved),
                     "peak_gib": round(self.torch.cuda.max_memory_allocated() / 2**30, 2)}
        self.torch.cuda.empty_cache()  # hand SAM's cached blocks back before Gemma's next call
        return out

    def _ground(self, rgb):
        """[(score, inventory name, SAM mask)] for every DINO box on the inventory names."""
        h, w = rgb.shape[:2]
        with self.torch.no_grad():
            inputs = self.dproc(images=rgb, text=". ".join(self.inventory) + ".", return_tensors="pt").to(self.dev)
            r = self.dproc.post_process_grounded_object_detection(self.dmodel(**inputs), inputs.input_ids,
                                                                  threshold=BOX_THR, text_threshold=TEXT_THR,
                                                                  target_sizes=[(h, w)])[0]
            boxes = [(float(s), b.tolist(), str(l)) for s, b, l in zip(r["scores"].cpu(), r["boxes"].cpu(),
                                                                        r.get("text_labels", r.get("labels")))
                     if (b[2] - b[0]) * (b[3] - b[1]) <= MAX_AREA * h * w]
            if not boxes:
                return []
            pin = self.sproc(images=rgb, input_boxes=[[b for _, b, _ in boxes]], return_tensors="pt").to(self.dev)
            o = self.smodel(**pin, multimask_output=False)
            masks = self.sproc.post_process_masks(o.pred_masks.cpu(), pin["original_sizes"])[0][:, 0].numpy().astype(bool)
        # DINO's label is the matched span of the prompt: map it back to the inventory name it came from
        named = [max(self.inventory, key=lambda k: (len(words(k) & words(l)), -len(k))) for _, _, l in boxes]
        return [(s, n, m) for (s, _, _), n, m in zip(boxes, named, masks)]

    def _grid(self, rgb):
        """Class-agnostic SAM outlines: [(predicted IoU, mask)] after overlap cleanup."""
        h, w = rgb.shape[:2]
        ys, xs = (np.arange(GRID) + 0.5) / GRID * h, (np.arange(GRID) + 0.5) / GRID * w
        pts = [[float(x), float(y)] for y in ys for x in xs]
        cand = []
        with self.torch.no_grad():
            emb = self.smodel.get_image_embeddings(self.sproc(images=rgb, return_tensors="pt").to(self.dev)["pixel_values"])
            for i in range(0, len(pts), BATCH):
                chunk = pts[i:i + BATCH]
                pin = self.sproc(images=rgb, input_points=[[[p] for p in chunk]], input_labels=[[[1] for _ in chunk]],
                                 return_tensors="pt").to(self.dev)
                o = self.smodel(image_embeddings=emb, input_points=pin["input_points"], input_labels=pin["input_labels"],
                                multimask_output=True)
                masks = self.sproc.post_process_masks(o.pred_masks.cpu(), pin["original_sizes"])[0]
                iou = o.iou_scores[0].float().cpu().numpy()
                for k in range(masks.shape[0]):
                    j = int(iou[k].argmax())
                    if iou[k, j] >= PRED_IOU:
                        cand.append((float(iou[k, j]), masks[k, j].numpy().astype(bool)))
        keep = []
        for s, m in sorted(cand, key=lambda c: -c[0]):
            if MIN_AREA <= m.sum() <= MAX_AREA * h * w and all(mask_iou(m, k) < NMS for _, k in keep):
                keep.append((s, m))
        return keep

    def verify(self, rgb, candidates: list[tuple[np.ndarray, str]]) -> dict[int, str]:
        """Selective blind naming of measured unresolved outlines: {candidate index: inventory name} for those whose
        blind close-up name is an inventory kind that no instance carries. Runs only when such a kind exists."""
        from team.parse import object_name
        from team.prompts import PERCEPTION_NAME_OBJECT
        t, found, calls = time.monotonic(), {}, 0
        for i, (mask, size) in enumerate(candidates[:MAX_VERIFY]):
            kinds = [k for k in self.unaccounted if k not in found.values()]  # one outline per unaccounted kind
            if not kinds:
                break
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            pad = max(int(0.4 * max(w, h)), 20)
            shown = rgb.copy()
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(shown, contours, -1, (255, 255, 0), 2)  # highlighted: which object is meant
            crop = shown[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
            scale = max(1, int(np.ceil(448 / max(crop.shape[:2]))))
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            name = object_name(self.gemma.ask(PERCEPTION_NAME_OBJECT.format(size=size), images=[crop], max_new_tokens=24))
            calls += 1
            if not name:
                continue
            reply = self.gemma.ask(SAME_KIND.format(name=name, kinds=json.dumps(kinds)), max_new_tokens=16).strip().strip('".')
            calls += 1
            match = next((k for k in kinds if k.lower() == reply.lower()), None)
            if match:
                found[i] = match
        self.last.update(verify_calls=calls, verify_s=round(time.monotonic() - t, 3), promoted=list(found.values()))
        return found


def stage_panels(rgb, stages: dict) -> np.ndarray:
    """One panel per processing stage, each outline in its own colour, the count in the title: where an object is lost."""
    tiles = []
    for title, masks in stages.items():
        img = rgb.copy()
        for i, m in enumerate(masks):
            colour = tuple(int(c) for c in np.random.default_rng(i).integers(60, 256, 3))
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, colour, 3)
        img = cv2.resize(img, (640, 360))
        cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(img, f"{title}: {len(masks)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(img)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])


if __name__ == "__main__":  # self-checks of the pure parts
    assert parse_list('```json\n["grill", "red meat"]\n```') == ["grill", "red meat"]
    assert parse_list("nothing") == []
    a = np.zeros((4, 4), bool); a[:2] = True
    assert mask_iou(a, a) == 1.0 and mask_iou(a, ~a) == 0.0
    panel = stage_panels(np.zeros((72, 128, 3), np.uint8), {"a": [a.repeat(18, 0).repeat(32, 1)], "b": []})
    assert panel.shape == (360, 1920, 3)
    print("ok")
