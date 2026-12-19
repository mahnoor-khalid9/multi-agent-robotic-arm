"""RLBench stack_cups, adapted: open cups of three colours; the others go on top of the cup of the named colour.

RLBench success: the other cups are at the target cup, nothing grasped. Our cups are straight (not tapered), so
they do not nest; a cup stacked "on top" rests on or in the cup below. Difficulty: easy = 2 cups; medium = 3 cups
(RLBench); hard = 3 cups, closer together.
"""
import numpy as np

from scenarios.rlbench_common import (COLORS, TABLE_CAMERA, gripper_empty, item, layout, open_cylinder, pos,  # noqa: F401
                                      scatter, scene)

ID, TITLE, VERSION = "rlb_stack_cups", "Adapted from RLBench: stack cups", "2.0"
CUPS = {"easy": 2, "medium": 3, "hard": 3}
CLEARANCE = {"easy": 0.08, "medium": 0.07, "hard": 0.04}
SIZES = [(0.059, 0.142)] * 3  # RLBench's cups (all one size): 59 mm at the base, 94 mm at the rim, 142 mm tall
TOP_D = 0.094


def _cup(name, rgb, d, h, role):
    oid = f"{name}_cup"
    return lambda x, y, yaw: item(oid, "cup", x, y, yaw, open_cylinder(oid, d, h, rgb, wall=0.003, segments=14, top_d=TOP_D, bands=6), 0.08,
                                  f"{name} cup", role=role, color=name)


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    n = CUPS[difficulty]
    colors = [COLORS[i] for i in rng.choice(len(COLORS), n, replace=False)]
    sizes = [SIZES[i] for i in rng.permutation(3)[:n]]
    makers = [_cup(*c, *s, "target" if k == 0 else "item") for k, (c, s) in enumerate(zip(colors, sizes))]
    objects = scatter(rng, [], sorted(makers, key=lambda m: -m(0, 0, 0).footprint[0]), clearance=CLEARANCE[difficulty])
    sc = scene(ID, TITLE, VERSION, difficulty, seed, f"{n} open cups of different colours on the kitchen table.",
               [], objects, [],
               {"rlbench_task": "stack_cups", "target_color": colors[0][0], "cups": n,
                "success": "every other cup above the target cup's base, centred within 3 cm; gripper empty",
                "adaptations": ["straight cups of three sizes (RLBench: identical tapered cups)"]})
    sc.notes["example_requests"] = requests(sc)
    return sc


def requests(sc):
    c = sc.notes["target_color"]
    out = [f"stack the other cups on top of the {c} cup", "place two of the cups onto the odd cup out",
            f"put the remaining two cups on top of the {c} cup", f"pick up and set the cups down into the {c} cup",
            f"create a stack of cups with the {c} cup as its base",
            f"keeping the {c} cup on the table, stack the other two onto it"]
    return out if sc.notes["cups"] == 3 else [r for r in out if "two" not in r]  # RLBench's phrasings assume 3 cups


def success(sc, truth, start, final):
    base = pos(truth, f"{sc.notes['target_color']}_cup")
    others = {o.id: bool(np.hypot(*(pos(truth, o.id)[:2] - base[:2])) <= 0.03 and pos(truth, o.id)[2] > base[2] + 0.003)
              for o in sc.objects if o.role != "target"}
    empty = gripper_empty(final)
    return all(others.values()) and empty, {"stacked": others, "gripper_empty": empty}
