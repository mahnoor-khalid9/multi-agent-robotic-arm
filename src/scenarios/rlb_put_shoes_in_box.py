"""RLBench put_shoes_in_box, adapted: a pair of shoes on the table and an open shoe box on the left.

RLBench success: both shoes in the box, nothing grasped. RLBench's box starts closed and the robot opens the lid
first; our box has no lid (the robot cannot open hinged lids). Difficulty: easy = one shoe; medium = two shoes
(RLBench); hard = two shoes turned at random.
"""
import numpy as np

from scenarios.rlbench_common import (TABLE_CAMERA, container, gripper_empty, in_box, item, jitter_xy, layout,  # noqa: F401
                                      pos, region, scatter, scene, rlb_look)

ID, TITLE, VERSION = "rlb_put_shoes_in_box", "Adapted from RLBench: put shoes in box", "3.0"
SHOES = {"easy": 1, "medium": 2, "hard": 2}
RIM = 0.15  # RLBench's shoe box: 360 x 260 x 150 mm
SHOE_SCALE = 1.0  # RLBench's shoes as they are (163 x 100 mm), wider than the 75 mm gripper opening


def _shoe(k):
    def make(x, y, yaw):
        parts = rlb_look(f"shoe{k}", f"put_shoes_in_box/shoe{k}_visual", SHOE_SCALE)
        return item(f"shoe{k}", "shoe", x, y, yaw, parts, 0.30, "shoe")
    return make


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    fx, rg = container("shoe_box", jitter_xy(rng), (0.36, 0.26), RIM, (0.70, 0.55, 0.38), "shoe box", "shoes")
    fx.parts = rlb_look("shoe_box", "put_shoes_in_box/box_base", yaw=0.0)
    yaw = (0.0, 180.0) if difficulty == "hard" else (90.0, 90.0)
    objects = scatter(rng, [fx], [_shoe(k + 1) for k in range(SHOES[difficulty])], clearance=0.06, yaw_range=yaw)
    return scene(ID, TITLE, VERSION, difficulty, seed, "Shoes on the kitchen table and an open shoe box on the left.",
                 [fx], objects, [rg],
                 {"rlbench_task": "put_shoes_in_box", "example_requests": requests(None),
                  "success": "every shoe inside the box; gripper empty",
                  "adaptations": ["open box without a lid (RLBench: the lid must be opened first)", "RLBench's shoe and box meshes, real size"]})


def requests(sc):
    return ["put the shoes in the box", "open the box and place the shoes inside",
            "open the box lid and put the shoes inside"]


def success(sc, truth, start, final):
    b = region(sc, "shoe_box")
    ins = {o.id: in_box(pos(truth, o.id), b.centre, b.size, b.yaw_deg, z_range=(-0.01, RIM)) for o in sc.objects}
    empty = gripper_empty(final)
    return all(ins.values()) and empty, {"in_box": ins, "gripper_empty": empty}
