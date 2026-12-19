"""RLBench close_jar, adapted: open jars and a grey lid on the table; the lid goes on the jar of the named colour.

RLBench success: the lid sits on the target jar, nothing grasped (no screwing here: the robot cannot twist).
Added: the other jar stays put. Difficulty: easy = one jar; medium = two jars of different colours (RLBench);
hard = two jars of close colours (red / maroon, lime / green, blue / navy).
"""
import numpy as np

from scenarios.core import Part
from scenarios.rlbench_common import (COLORS, TABLE_CAMERA, gripper_empty, item, layout, moved,  # noqa: F401
                                      pos, scatter, scene)

ID, TITLE, VERSION = "rlb_close_jar", "Adapted from RLBench: close jar", "2.0"
JAR_D, JAR_H, LID_D, LID_H = 0.092, 0.110, 0.074, 0.021  # RLBench's jar (to the top of its neck) and lid
NECK_D, NECK_H = 0.069, 0.007  # RLBench's jar neck: the lid (74 mm) sits on it


def _jar(name, rgb, role):
    oid = f"{name}_jar"
    parts = [Part("cylinder", (0, 0, (JAR_H - NECK_H) / 2), (JAR_D, JAR_D, JAR_H - NECK_H), rgb, name=f"{oid}/body"),
             Part("cylinder", (0, 0, JAR_H - NECK_H / 2), (NECK_D, NECK_D, NECK_H), rgb, name=f"{oid}/neck")]
    return lambda x, y, yaw: item(oid, "jar", x, y, yaw, parts, 0.20,
                                  f"{name} jar", role=role, color=name)


def _lid(x, y, yaw):
    return item("lid", "lid", x, y, yaw, [Part("cylinder", (0, 0, LID_H / 2), (LID_D, LID_D, LID_H), (0.55, 0.55, 0.57),
                                               material="metal", name="lid/body")], 0.04, "jar lid")


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    if difficulty == "hard":
        p = 2 * int(rng.integers(3))
        t, d = (COLORS[i] for i in rng.permutation([p, p + 1]))
    else:
        t, d = (COLORS[i] for i in rng.choice(len(COLORS), 2, replace=False))
    makers = [_jar(*t, "target")] + ([] if difficulty == "easy" else [_jar(*d, "distractor")]) + [_lid]
    objects = scatter(rng, [], makers, clearance=0.07)
    sc = scene(ID, TITLE, VERSION, difficulty, seed, "Open jars and a grey lid on the kitchen table.", [], objects, [],
               {"rlbench_task": "close_jar", "target_color": t[0],
                "success": "lid resting on the target jar; gripper empty; other jar not moved",
                "adaptations": ["lid placed on the jar, not screwed", "procedural jars"]})
    sc.notes["example_requests"] = requests(sc)
    return sc


def requests(sc):
    c = sc.notes["target_color"]
    return [f"close the {c} jar", f"screw on the {c} jar lid",
            f"grasping the lid, lift it from the table and use it to seal the {c} jar",
            f"pick up the lid from the table and put it on the {c} jar"]


def success(sc, truth, start, final):
    jar, lid = pos(truth, f"{sc.notes['target_color']}_jar"), pos(truth, "lid")
    on = float(np.hypot(*(lid[:2] - jar[:2]))) <= 0.02 and JAR_H - 0.005 <= lid[2] - jar[2] <= JAR_H + 0.02
    disturbed = [o.id for o in sc.objects if o.role == "distractor" and moved(truth, start, o.id)]
    empty = gripper_empty(final)
    return on and empty and not disturbed, {"lid_on_jar": bool(on), "gripper_empty": empty, "disturbed": disturbed}
