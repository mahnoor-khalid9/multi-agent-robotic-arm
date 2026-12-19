"""RLBench basketball_in_hoop, adapted: a ball on the table and a small hoop with a net in front of the arm.

RLBench success: the ball is in the hoop (its sensor under the ring). Here: the ball rests in the net, inside the
ring. Difficulty: RLBench's hoop at its real size (ring 0.25 m high); hard adds a yellow ball that must stay put.
Placing into a raised, narrow opening is outside the robot's usual table-top placing.
"""
import numpy as np

from scenarios.core import Fixture, Region
from scenarios.rlbench_common import (TABLE_CAMERA, ball_parts, item, jitter_xy, layout, moved,  # noqa: F401
                                      pos, rlb_look, scatter, scene)

ID, TITLE, VERSION = "rlb_basketball_in_hoop", "Adapted from RLBench: basketball in hoop", "4.0"
# v4.0: the ring 0.42-0.46 m in front of the base, backboard and floor stand to its left (-x), so neither the table
# camera's view of the ring nor the arm's way to it crosses the board. Checked on the real mesh (2026-12-18): the
# stand stays >= 32 mm inside the table; at y 0.38 the board's near end touches the arm's j1 link, from y 0.42 the
# unchanged planner picks the ball and releases it just above the ring. v3.0 (ring facing the arm, hidden from the
# table camera): rlb_basketball_in_hoop_v3.py
HOOP_AREA = dict(centre=(0.025, 0.44), size=(0.02, 0.04))
HOOP_YAW = 90.0  # local +y (ring -> backboard -> stand) = world -x
RING_Z = {"easy": 0.247, "medium": 0.247, "hard": 0.247}  # RLBench's hoop as it is: one ring height
INNER, NET_H, BALL = 0.123, 0.13, 0.060  # RLBench's ring (133 mm outside), net, ball
# RLBench hoop model (m; origin = footprint centre, on the table): ring centre x -0.236; backboard x -0.13..-0.104,
# y +-0.216, z 0.157..0.494; floor stand x -0.117..0.301, y +-0.022, z 0..0.385. Here model +x = local +y.
ORANGE = (0.90, 0.42, 0.10)


def _hoop(xy, z):
    yaw = HOOP_YAW
    parts = rlb_look("hoop", "basketball_in_hoop/basket_ball_hoop_visual", yaw=90.0, at=(0.0, 0.236, 0.0))
    net_floor = z - NET_H - 0.003
    return (Fixture("hoop", "hoop", (*xy, 0.0), yaw, parts, description="basketball hoop with a net"),
            Region("hoop", "bin", (*xy, net_floor), (INNER - 0.02, INNER - 0.02), yaw, "hoop", "ball", accepts="any"))


def _ball(oid, name, rgb, role):
    def make(x, y, yaw):
        parts = rlb_look(oid, "basketball_in_hoop/ball") if oid == "basketball" else ball_parts(oid, BALL, rgb)
        return item(oid, "ball", x, y, yaw, parts, 0.06, name, role=role)
    return make


def build(difficulty: str, seed: int):
    rng = np.random.default_rng(seed)
    fx, rg = _hoop(jitter_xy(rng, HOOP_AREA), RING_Z[difficulty])
    makers = [_ball("basketball", "basketball", ORANGE, "target")]
    if difficulty == "hard":
        makers.append(_ball("tennis_ball", "tennis ball", (0.85, 0.90, 0.15), "distractor"))
    objects = scatter(rng, [fx], makers, clearance=0.08)
    return scene(ID, TITLE, VERSION, difficulty, seed,
                 "An orange ball on the kitchen table and a small basketball hoop with a net in front of the arm, its backboard on the left.",
                 [fx], objects, [rg],
                 {"rlbench_task": "basketball_in_hoop", "example_requests": requests(None),
                  "ring_height_m": RING_Z[difficulty], "success": "ball inside the ring, in the net",
                  "adaptations": ["the ball is placed into the net, not thrown", "RLBench's ball and hoop meshes, real size, on its floor stand"]})


def requests(sc):
    return ["put the ball in the hoop", "play basketball", "shoot the ball through the net",
            "pick up the basketball and put it in the hoop", "throw the basketball through the hoop",
            "place the basket ball through the hoop"]


def success(sc, truth, start, final):
    r = next(g for g in sc.regions if g.id == "hoop")
    p = pos(truth, "basketball")
    inside = (float(np.hypot(*(p[:2] - np.asarray(r.centre[:2])))) <= INNER / 2 and
              r.centre[2] - 0.01 <= p[2] <= sc.notes["ring_height_m"])
    disturbed = [o.id for o in sc.objects if o.role == "distractor" and moved(truth, start, o.id)]
    return inside and not disturbed, {"ball_in_hoop": inside, "disturbed": disturbed}
