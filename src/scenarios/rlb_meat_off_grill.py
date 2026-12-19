"""RLBench meat_off_grill, adapted: a steak and a chicken piece on a grill; one of them is requested.

RLBench success: the requested meat is on the table beside the grill. Here: it rests on the table outside the
grill, the gripper is empty, and the other meat stays on the grill. Difficulty: easy = only the requested meat;
medium = both (RLBench); hard = both, turned at random.
"""
import numpy as np

from scenarios.core import Fixture
from scenarios.rlbench_common import (TABLE_CAMERA, gripper_empty, in_box, item, layout, local, moved,  # noqa: F401
                                      pos, rlb_look, rlb_rest, scene)

ID, TITLE, VERSION = "rlb_meat_off_grill", "Adapted from RLBench: meat off grill", "3.0"
GRILL = (0.288, 0.552)  # RLBench's standing grill footprint; its grate height comes from RLBench (rlb_rest, 0.351 m)
GRILL_AREA = dict(centre=(-0.40, 0.40), size=(0.0, 0.06))  # along the left table edge, long side front to back
GRILL_YAW = 180.0  # open hood at the outer (left) table edge, grate facing the arm and the camera
#   (right edge, 0 deg: the grate sat at the robot's end, at the image border, and 3 of 15 grasps clipped the hood)
SPOT = {"steak": (-0.091, -0.047), "chicken": (-0.110, -0.193)}  # RLBench's spots, 4 cm forward: there the open
#   hood (leaning over the grate's back edge) clips a top-down approach (static check: 5 of 15 grasps plan, 15 of 15 here)


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    gxy = tuple(float(v) for v in np.array(GRILL_AREA['centre']) + (rng.random(2) - 0.5) * np.array(GRILL_AREA['size']))
    gyaw = GRILL_YAW
    parts = rlb_look("grill", "meat_off_grill/grill_visual")
    grill = Fixture("grill", "grill", (*gxy, 0.0), gyaw, parts, description="table-top grill")
    target = ["steak", "chicken"][int(rng.integers(2))]
    meats = [target] if difficulty == "easy" else ["steak", "chicken"]
    objects = []
    for k, m in enumerate(meats):
        xy = local(gxy, gyaw, SPOT[m][0] + float(rng.uniform(-0.01, 0.01)), SPOT[m][1] + float(rng.uniform(-0.01, 0.01)))
        yaw = gyaw + (float(rng.uniform(0, 180)) if difficulty == "hard" else 90.0)
        key = f"meat_off_grill/{m}_visual"
        objects.append(item(m, "meat", *xy, yaw, rlb_look(m, key), 0.15, m, role="target" if m == target else "distractor",
                            support="grill", z=rlb_rest(key, "meat_off_grill/grill_visual") + 0.0005))
    sc = scene(ID, TITLE, VERSION, difficulty, seed, f"A standing grill with {' and '.join(meats)} on it.",
               [grill], objects, [],
               {"rlbench_task": "meat_off_grill", "target_meat": target,
                "grill": {"centre": gxy, "size": GRILL, "yaw_deg": gyaw},
                "success": "requested meat on the table off the grill; gripper empty; other meat not moved",
                "adaptations": ["RLBench's grill, steak and chicken meshes, real size, colliding as seen", "any table spot off the grill counts"]})
    sc.notes["example_requests"] = requests(sc)
    return sc


def requests(sc):
    m = sc.notes["target_meat"]
    return [f"take the {m} off the grill", f"pick up the {m} and place it next to the grill",
            f"remove the {m} from the grill and set it down to the side"]


def success(sc, truth, start, final):
    g, m = sc.notes["grill"], sc.notes["target_meat"]
    p = pos(truth, m)
    off = p[2] < 0.03 and not in_box(p, g["centre"], g["size"], g["yaw_deg"])
    disturbed = [o.id for o in sc.objects if o.role == "distractor" and moved(truth, start, o.id)]
    empty = gripper_empty(final)
    return off and empty and not disturbed, {"off_grill": bool(off), "gripper_empty": empty, "disturbed": disturbed}
