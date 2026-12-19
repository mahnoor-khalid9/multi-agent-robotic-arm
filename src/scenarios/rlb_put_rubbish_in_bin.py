"""RLBench put_rubbish_in_bin, adapted: a crumpled-paper ball and tomatoes on the table, a bin to the left.

RLBench success: the rubbish is inside the bin. Added: the tomatoes stay where they were (3 cm).
Difficulty = number of tomatoes (medium is RLBench's own set-up) and spacing.
"""
import numpy as np

from scenarios.rlbench_common import (TABLE_CAMERA, container, in_box, item, jitter_xy, layout, moved,  # noqa: F401
                                      pos, region, rlb_look, scatter, scene)

ID, TITLE, VERSION = "rlb_put_rubbish_in_bin", "Adapted from RLBench: put rubbish in bin", "3.0"
TOMATOES = {"easy": 1, "medium": 2, "hard": 2}
CLEARANCE = {"easy": 0.08, "medium": 0.06, "hard": 0.03}
RIM = 0.188  # RLBench's wire bin: 200 mm across, 188 mm tall


def _tomato(k):
    def make(x, y, yaw):
        parts = rlb_look(f"tomato{k}", "put_rubbish_in_bin/tomato1_visual")
        return item(f"tomato{k}", "tomato", x, y, yaw, parts, 0.10, "tomato", role="distractor")
    return make


def _rubbish(x, y, yaw):
    return item("rubbish", "rubbish", x, y, yaw, rlb_look("rubbish", "put_rubbish_in_bin/rubbish_visual"),
                0.01, "crumpled paper", role="target")


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    fx, rg = container("bin", jitter_xy(rng), (0.20, 0.20), RIM, (0.18, 0.19, 0.20), "rubbish bin", "rubbish")
    fx.parts = rlb_look("bin", "put_rubbish_in_bin/bin_visual")  # the round wire bin, as seen
    makers = [_tomato(k + 1) for k in range(TOMATOES[difficulty])] + [_rubbish]
    objects = scatter(rng, [fx], makers, clearance=CLEARANCE[difficulty])
    return scene(ID, TITLE, VERSION, difficulty, seed,
                 "Crumpled paper and tomatoes on the kitchen table; a black wire rubbish bin on the left.",
                 [fx], objects, [rg],
                 {"rlbench_task": "put_rubbish_in_bin", "example_requests": requests(None),
                  "success": "rubbish inside the bin; tomatoes not moved",
                  "adaptations": ["RLBench's meshes, colliding as seen"]})


def requests(sc):
    return ["put rubbish in bin", "drop the rubbish into the bin",
            "pick up the rubbish and leave it in the trash can",
            "throw away the trash, leaving any other objects alone",
            "chuck way any rubbish on the table rubbish"]


def success(sc, truth, start, final):
    b = region(sc, "bin")
    inside = in_box(pos(truth, "rubbish"), b.centre, b.size, b.yaw_deg, z_range=(-0.01, RIM))
    disturbed = [o.id for o in sc.objects if o.role == "distractor" and moved(truth, start, o.id)]
    return inside and not disturbed, {"rubbish_in_bin": inside, "disturbed": disturbed}
