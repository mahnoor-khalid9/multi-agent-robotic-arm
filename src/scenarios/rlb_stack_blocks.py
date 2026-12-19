"""RLBench stack_blocks, adapted: 4 blocks of the target colour and 2 + 2 of two other colours; a green square
marks where to stack.

RLBench success: at least N target blocks on the green square, nothing grasped. Added: the top block sits at
level N (a real stack, not blocks side by side). Difficulty = N (2, 3, 4), RLBench's own variations.
"""
import numpy as np

from scenarios.core import Part, Region
from scenarios.parts import surface
from scenarios.rlbench_common import (COLORS, TABLE_CAMERA, gripper_empty, in_box, item, jitter_xy, layout,  # noqa: F401
                                      pos, region, scatter, scene)

ID, TITLE, VERSION = "rlb_stack_blocks", "Adapted from RLBench: stack blocks", "2.0"
N = {"easy": 2, "medium": 3, "hard": 4}
EDGE, PAD = 0.05, 0.075  # RLBench: 50 mm blocks, 75 mm target square


def _block(oid, name, rgb):
    return lambda x, y, yaw: item(oid, "block", x, y, yaw, [Part("box", (0, 0, EDGE / 2), (EDGE,) * 3, rgb,
                                                              material="matte", name=f"{oid}/body")],
                                  0.06, f"{name} block", color=name)


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    t, d1, d2 = (COLORS[i] for i in rng.choice(len(COLORS), 3, replace=False))
    xy = jitter_xy(rng)
    pad = surface("stack_pad", xy, (PAD, PAD), (0.10, 0.60, 0.20), z=0.0006)
    makers = ([_block(f"{t[0]}_block{k + 1}", *t) for k in range(4)] +
              [_block(f"{c[0]}_block{k + 1}", *c) for c in (d1, d2) for k in range(2)])
    yaw = (0.0, 90.0) if difficulty == "hard" else (0.0, 0.0)
    objects = scatter(rng, [pad], makers, clearance=0.05, yaw_range=yaw)
    rg = Region("stack_pad", "zone", (*xy, 0.0), (PAD, PAD), 0.0, "green square", "stacking target", accepts="any")
    sc = scene(ID, TITLE, VERSION, difficulty, seed,
               f"Eight blocks on the kitchen table, four of them {t[0]}; a green square on the left.",
                 [pad], objects, [rg],
                 {"rlbench_task": "stack_blocks", "target_color": t[0], "blocks_to_stack": N[difficulty],
                  "example_requests": None, "success": "N target blocks stacked on the green square; gripper empty",
                  "adaptations": ["green square drawn on the table (RLBench: a thin target plane)",
                                  "stack height checked in addition to RLBench's area check"]})
    sc.notes["example_requests"] = requests(sc)
    return sc


def requests(sc):
    n, c = sc.notes["blocks_to_stack"], sc.notes["target_color"]
    return [f"stack {n} {c} blocks", f"place {n} of the {c} cubes on top of each other",
            f"pick up and set down {n} {c} blocks on top of each other", f"build a tall tower out of {n} {c} cubes",
            f"arrange {n} {c} blocks in a vertical stack on the table top", f"set {n} {c} cubes on top of each other"]


def success(sc, truth, start, final):
    r, n, c = region(sc, "stack_pad"), sc.notes["blocks_to_stack"], sc.notes["target_color"]
    on = [o.id for o in sc.objects if o.attributes.get("color") == c and in_box(pos(truth, o.id), r.centre, r.size, 0.0)]
    top = max((pos(truth, i)[2] for i in on), default=0.0)
    stacked = top >= (n - 1) * EDGE - 0.01
    empty = gripper_empty(final)
    return len(on) >= n and stacked and empty, {"on_pad": on, "top_z": round(float(top), 3), "gripper_empty": empty}
