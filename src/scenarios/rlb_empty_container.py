"""RLBench empty_container, adapted: a large open container on the right holding 1 to 3 shapes; two small
containers on the left, one of the target colour.

RLBench success: every item is in the target container. Added: the other small container stays empty.
Difficulty = number of items (1, 2, 3; RLBench uses 3).
"""
import numpy as np

from scenarios.core import Part
from scenarios.rlbench_common import (SOURCE_AREA, COLORS, TABLE_CAMERA, container, facing, in_box, item, layout, local,  # noqa: F401
                                      pos, region, scene)

ID, TITLE, VERSION = "rlb_empty_container", "Adapted from RLBench: empty container", "2.0"
ITEMS = {"easy": 1, "medium": 2, "hard": 3}
SMALL, SMALL_RIM, LARGE, LARGE_RIM, BASE = (0.20, 0.125), 0.05, (0.317, 0.317), 0.05, 0.004  # RLBench's containers
SHAPES = [("cube", lambda c: [Part("box", (0, 0, 0.02), (0.04, 0.04, 0.04), c, material="matte")]),
          ("cylinder", lambda c: [Part("cylinder", (0, 0, 0.025), (0.04, 0.04, 0.05), c, material="matte")]),
          ("bar", lambda c: [Part("box", (0, 0, 0.015), (0.06, 0.035, 0.03), c, material="matte")])]


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    lxy = tuple(float(v) for v in np.array(SOURCE_AREA['centre']) + (rng.random(2) - 0.5) * 0.06)
    lyaw = facing(lxy)
    large, _ = container("large_container", lxy, LARGE, LARGE_RIM, (0.55, 0.57, 0.60), "large container", "source")
    ci = rng.choice(len(COLORS), 2 + ITEMS[difficulty], replace=False)
    target, other = COLORS[ci[0]], COLORS[ci[1]]
    spots = [(-0.20, 0.50), (-0.26, 0.74)]
    if rng.random() < 0.5:
        spots.reverse()
    fixtures, regions = [large], []
    for (name, rgb), xy in zip((target, other), spots):
        xy = tuple(float(v) for v in np.asarray(xy) + (rng.random(2) - 0.5) * 0.03)
        f, r = container(f"{name}_container", xy, SMALL, SMALL_RIM, rgb, f"{name} container", "receiving")
        fixtures.append(f)
        regions.append(r)
    objects = []
    for k, si in enumerate(rng.permutation(len(SHAPES))[:ITEMS[difficulty]]):
        shape, parts = SHAPES[si]
        cname, rgb = COLORS[ci[2 + k]]
        xy = local(lxy, lyaw, (k - 1) * 0.08, float(rng.uniform(-0.015, 0.015)))
        objects.append(item(f"{cname}_{shape}", shape, *xy, float(rng.uniform(0, 90)), parts(rgb), 0.05,
                            f"{cname} {shape}", support="large_container", z=BASE + 0.0005, color=cname))
    sc = scene(ID, TITLE, VERSION, difficulty, seed,
               f"A grey container holding {len(objects)} small shapes; a {target[0]} and a {other[0]} container "
               "on the left.", fixtures, objects, regions,
               {"rlbench_task": "empty_container", "target_color": target[0], "other_color": other[0],
                "success": "all items in the target container; the other container empty",
                "adaptations": ["procedural shapes (RLBench: shape-sorter meshes)", "open boxes as containers"]})
    sc.notes["example_requests"] = requests(sc)
    return sc


def requests(sc):
    c = sc.notes["target_color"]
    return [f"empty the container in the to {c} container",
            f"clear all items from the large tray and put them in the {c} tray",
            f"move all objects from the large container and drop them into the smaller {c} one",
            f"remove whatever you find in the big box in the middle and leave them in the {c} one",
            f"grasp and move all objects into the {c} container"]


def success(sc, truth, start, final):
    t, o = region(sc, f"{sc.notes['target_color']}_container"), region(sc, f"{sc.notes['other_color']}_container")
    ins = {i.id: in_box(pos(truth, i.id), t.centre, t.size, t.yaw_deg, z_range=(-0.01, SMALL_RIM)) for i in sc.objects}
    wrong = [i.id for i in sc.objects if in_box(pos(truth, i.id), o.centre, o.size, o.yaw_deg)]
    return all(ins.values()) and not wrong, {"in_target": ins, "in_other_container": wrong}
