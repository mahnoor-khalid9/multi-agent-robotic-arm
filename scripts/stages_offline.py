"""Offline check of the unified perception on a saved table picture, without Isaac Sim: the detector, then the live
Outlines wrapper (robot/seeing.py), one panel per stage. Shows where an object is lost before a mission is spent on it.

    HF_HUB_OFFLINE=1 PYTHONPATH=.:src .venv-seg/bin/python scripts/stages_offline.py <run>/images/table_001
    -> <run>/images/table_001_stages_offline.jpg
"""
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from agent.gemma import Gemma
from config import models
from perception.detector import YoloDetector
from perception.fusion import FusionDetector, stage_panels
from robot.seeing import Outlines

stem = sys.argv[1]
rgb = cv2.cvtColor(cv2.imread(f"{stem}_rgb.png"), cv2.COLOR_BGR2RGB)
saved = np.load(f"{stem}_depth.npz")
frame = SimpleNamespace(camera="table", rgb=rgb, depth=saved["depth"], q=saved["q"])
fd = FusionDetector(Gemma(None), YoloDetector(str(models.YOLO_WEIGHTS), models.DETECTOR_IMGSZ, models.DETECTOR_CONF))
outlines = Outlines(SimpleNamespace(detector=fd, bridge=SimpleNamespace(snapshot=lambda camera: frame)))
outlines.take("table")
dets = outlines.detect(rgb)
from control.collision import CollisionChecker  # noqa: E402  stage 6: the live measuring, arm at HOME
from control.kinematics import Kinematics  # noqa: E402
from control.robot import ARM_HOME, GRIPPER_OPEN, gripper_gap  # noqa: E402
from perception.geometry import RobotVolume, measure  # noqa: E402
from perception.instances import clean_mask  # noqa: E402
robot = RobotVolume(CollisionChecker(), ARM_HOME, gripper_gap(GRIPPER_OPEN), None, Kinematics(tip="tool0").fk(ARM_HOME))
K, T = tuple(saved["K"]), saved["T_world_cam"]
kept, why = {"6 measured: resolved": [], "6 measured: internal": []}, []
for d in dets:
    m, fraction = clean_mask(d.mask, SimpleNamespace(depth=frame.depth, K=K), T, robot)
    g, reason = (None, "mostly robot") if fraction > .5 else measure(m, frame.depth, K, T, robot)
    if g is None:
        why.append((d.label, d.yolo, int(d.mask.sum()), reason[:40]))
    else:
        kept["6 measured: resolved" if d.resolved else "6 measured: internal"].append(m)
        if not d.yolo and d.resolved:
            print("open-vocabulary object measured:", d.label, [round(x * 1000) for x in g.footprint], round(g.height * 1000), "mm")
print("not measurable:", [w for w in why if w[0] or not w[1]])
stages = {**fd.stages, "5 after Outlines: resolved": [d.mask for d in dets if d.resolved],
          "5 after Outlines: internal": [d.mask for d in dets if not d.resolved], **kept}
cv2.imwrite(f"{stem}_stages_offline.jpg", cv2.cvtColor(stage_panels(rgb, stages), cv2.COLOR_RGB2BGR))
print({k: len(v) for k, v in stages.items()}, {k: fd.last[k] for k in ("inventory", "unaccounted", "peak_gib")})
