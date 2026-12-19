"""RLBench put_knife_on_chopping_board, adapted: a knife, a knife block and a wooden chopping board.

RLBench success: the knife is on the board, nothing grasped. Difficulty: easy = the knife lies flat on the table
beside the empty block; medium = the knife stands in the block, handle up (RLBench's set-up); hard = as medium,
block turned up to 40 degrees. Lifting the blade out of the slot needs a vertical pull longer than the blade.
"""
import numpy as np

from scenarios.core import Fixture, Region
from scenarios.rlbench_common import (SOURCE_AREA, TABLE_CAMERA, facing, gripper_empty, in_box, item, jitter_xy, layout,  # noqa: F401
                                      pos, region, scatter, scene, rlb_look, rlb_rest)

ID, TITLE, VERSION = "rlb_put_knife_on_chopping_board", "Adapted from RLBench: put knife on chopping board", "3.0"
BOARD, BOARD_H = (0.411, 0.207), 0.014  # RLBench's board
BLOCK_S = 1.0  # RLBench's block as it is: 164 mm tall, its slot at (+31, -13) mm from its centre


def _block(xy, yaw):
    parts = rlb_look("knife_block", "put_knife_on_chopping_board/knife_block_visual", BLOCK_S,
                     at=(-0.0314 * BLOCK_S, 0.0129 * BLOCK_S, 0.0))
    return Fixture("knife_block", "knife_block", (*xy, 0.0), yaw, parts, description="wooden knife block, one slot")


def _knife_standing(xy, yaw):
    key = "put_knife_on_chopping_board/knife_visual"  # RLBench's knife, 216 mm, standing on the block's floor
    return item("knife", "knife", *xy, yaw, rlb_look("knife", key), 0.12, "kitchen knife", role="target",
                support="knife_block", z=rlb_rest(key, "put_knife_on_chopping_board/knife_block_visual"))


def _knife_flat(x, y, yaw):
    parts = rlb_look("knife", "put_knife_on_chopping_board/knife_lying", yaw=180.0)  # model: blade at -x
    return item("knife", "knife", x, y, yaw, parts, 0.12, "kitchen knife", role="target")


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    bxy = tuple(float(v) for v in np.array(SOURCE_AREA['centre']) + (rng.random(2) - 0.5) * 0.08)
    byaw = facing(bxy) + (float(rng.uniform(-40, 40)) if difficulty == "hard" else 0.0)
    block = _block(bxy, byaw)
    cxy = jitter_xy(rng)
    board = Fixture("chopping_board", "chopping_board", (*cxy, 0.0), facing(cxy),
                    rlb_look("chopping_board", "put_knife_on_chopping_board/chopping_board_visual"),
                    description="wooden chopping board")
    rg = Region("chopping_board", "zone", (*cxy, BOARD_H), BOARD, facing(cxy), "chopping board", "knife", accepts="any")
    if difficulty == "easy":
        objects = scatter(rng, [block, board], [_knife_flat], clearance=0.08, yaw_range=(0.0, 180.0))
    else:
        objects = [_knife_standing(bxy, byaw)]
    return scene(ID, TITLE, VERSION, difficulty, seed,
                 "A kitchen knife, a wooden knife block, and a chopping board on the left of the table.",
                 [block, board], objects, [rg],
                 {"rlbench_task": "put_knife_on_chopping_board", "example_requests": requests(None),
                  "knife_start": "flat on the table" if difficulty == "easy" else "standing in the block",
                  "success": "knife on the board; gripper empty",
                  "adaptations": ["RLBench's knife, block and board meshes, real size", "easy: knife lying flat (not in RLBench)"]})


def requests(sc):
    return ["put the knife on the chopping board",
            "slide the knife out of the knife block and put it down on the chopping board",
            "place the knife on the chopping board", "pick up the knife and leave it on the chopping board",
            "move the knife from the holder to the chopping board"]


def success(sc, truth, start, final):
    r = region(sc, "chopping_board")
    on = in_box(pos(truth, "knife"), r.centre, r.size, r.yaw_deg, z_range=(BOARD_H - 0.01, BOARD_H + 0.06))
    empty = gripper_empty(final)
    return on and empty, {"knife_on_board": on, "gripper_empty": empty}
