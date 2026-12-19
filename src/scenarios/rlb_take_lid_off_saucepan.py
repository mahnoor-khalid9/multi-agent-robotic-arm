"""RLBench take_lid_off_saucepan, adapted: a saucepan with its lid on, and 0 to 2 blocks that must stay put.

RLBench success: the lid is grasped and lifted above the pan. Here: the lid no longer covers the pan, either set
on the table or still held above it. Difficulty = number of blocks nearby (0, 1, 2; RLBench has none). The lid is
19 cm across: a top-down grasp at its centre (the knob) is the only one the gripper can close on.
"""
import numpy as np

from scenarios.core import Fixture, Part
from scenarios.rlbench_common import (SOURCE_AREA, COLORS, TABLE_CAMERA, facing, item, layout, moved, pos,  # noqa: F401
                                      scatter, scene, rlb_look, rlb_rest)

ID, TITLE, VERSION = "rlb_take_lid_off_saucepan", "Adapted from RLBench: take lid off saucepan", "3.0"
BLOCKS = {"easy": 0, "medium": 1, "hard": 2}
PAN_S = 1.0  # RLBench's saucepan (229 mm) and lid (230 mm), real size
PAN_D, PAN_H, LID_D = 0.229, 0.072, 0.230


def _block(name, rgb):
    oid = f"{name}_block"
    return lambda x, y, yaw: item(oid, "block", x, y, yaw, [Part("box", (0, 0, 0.025), (0.05,) * 3, rgb,
                                                              material="matte", name=f"{oid}/body")],
                                  0.06, f"{name} block", role="distractor", color=name)


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    pxy = tuple(float(v) for v in np.array(SOURCE_AREA['centre']) + (rng.random(2) - 0.5) * 0.08)
    pyaw = facing(pxy) - 90.0  # handle to the robot's right
    parts = rlb_look("saucepan", "take_lid_off_saucepan/saucepan_visual", PAN_S, yaw=90.0, at=(0.1065 * PAN_S, 0, 0))
    pan = Fixture("saucepan", "saucepan", (*pxy, 0.0), pyaw, parts, description="steel saucepan with a lid")
    lid = item("lid", "lid", *pxy, pyaw,
               rlb_look("lid", "take_lid_off_saucepan/saucepan_lid_visual", PAN_S), 0.30, "saucepan lid", role="target",
               support="saucepan", z=rlb_rest("take_lid_off_saucepan/saucepan_lid_visual", "take_lid_off_saucepan/saucepan_visual") + 0.0005)
    names = [COLORS[i] for i in rng.choice(len(COLORS), BLOCKS[difficulty], replace=False)]
    blocks = scatter(rng, [pan], [_block(*c) for c in names], clearance=0.06)
    return scene(ID, TITLE, VERSION, difficulty, seed, "A steel saucepan with its lid on, on the kitchen table.",
                 [pan], [lid, *blocks], [],
                 {"rlbench_task": "take_lid_off_saucepan", "example_requests": requests(None), "pan_centre": pxy,
                  "success": "lid no longer covers the pan (on the table, or held above); blocks not moved",
                  "adaptations": ["lid set down or held counts (RLBench: lid held and lifted)", "RLBench's saucepan and lid meshes, real size"]})


def requests(sc):
    return ["take lid off the saucepan", "using the handle, lift the lid off of the pan", "remove the lid from the pan",
            "grip the saucepan's lid and remove it from the pan", "leave the pan open", "uncover the saucepan"]


def success(sc, truth, start, final):
    p, c = pos(truth, "lid"), np.asarray(sc.notes["pan_centre"])
    off = float(np.hypot(*(p[:2] - c))) > (PAN_D + LID_D) / 2 - 0.02 or p[2] > PAN_H + 0.10
    disturbed = [o.id for o in sc.objects if o.role == "distractor" and moved(truth, start, o.id)]
    return off and not disturbed, {"lid_off": bool(off), "disturbed": disturbed}
