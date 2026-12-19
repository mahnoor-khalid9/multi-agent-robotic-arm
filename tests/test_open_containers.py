"""Hollow and hanging objects (2026-12-18, the basketball hoop): perception measures an object the camera sees the
support THROUGH (a ring) and one that hangs (rays pass under it); "in" releases above an opening when no floor is seen
to set the object down on. A synthetic camera 1 m above the table looks straight down."""
from types import SimpleNamespace

import numpy as np
import pytest

from agent.tools import manipulation as manip
from agent.tools.manipulation import ManipulationTools
from control.motion import PlanningError
from control.skills import Held
from perception.geometry import mark_elevated, seen_past, seen_through

K = (500.0, 500.0, 320.0, 240.0)
T = np.eye(4)
T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # camera z points down
T[2, 3] = 1.0


def frame(depth):
    return SimpleNamespace(K=K, depth=depth)


def radius_px(depth):
    """Pixel distance of every pixel from the image centre, as world radius at the given depth (m)."""
    v, u = np.mgrid[:480, :640]
    return np.hypot(u - K[2], v - K[3]) * depth / K[0]


def ring_points(z_rim=0.25, hole=(0.0, 0.025)):
    """A ring (radius 30..40 mm) at z_rim and the table points seen at radii `hole`."""
    a = np.linspace(0, 2 * np.pi, 400)
    rim = np.concatenate([np.column_stack([r * np.cos(a), r * np.sin(a), np.full_like(a, z_rim)]) for r in (0.03, 0.035, 0.04)])
    table = np.concatenate([np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros_like(a)]) for r in np.linspace(*hole, 4)])
    pts = np.concatenate([rim, table])
    return pts, pts[:, 2] > 0.005


def test_the_table_seen_through_a_ring_counts_as_the_rings_own():
    assert seen_through(*ring_points(), K, T)


def test_a_flat_decal_and_table_beside_an_edge_stay_rejected():
    assert not seen_through(*ring_points(z_rim=0.01), K, T)
    assert not seen_through(*ring_points(hole=(0.06, 0.08)), K, T)


def hanging(depth_at):
    g = {"visible_bottom_z": 0.20, "support_z": 0.0, "top_z": 0.25, "height": 0.25, "extents": [0.08, 0.08],
         "centre": [0.0, 0.0, 0.125], "yaw_deg": None, "support_confident": False}
    return g, mark_elevated(g, frame(depth_at), T)


def test_a_ring_with_the_table_seen_under_it_hangs():
    depth = np.ones((480, 640))
    depth[(radius_px(0.75) > 0.03) & (radius_px(0.75) < 0.04)] = 0.75  # only the rim stops rays
    g, changed = hanging(depth)
    assert changed and g["elevated"] and g["support_z"] == 0.20 and g["height"] == pytest.approx(0.05)


def test_a_solid_block_hides_what_is_under_it_and_keeps_its_full_column():
    depth = np.ones((480, 640))
    depth[radius_px(0.75) < 0.04] = 0.75
    g, changed = hanging(depth)
    assert not changed and g["support_z"] == 0.0 and "elevated" not in g


def test_seen_past_tells_an_empty_column_from_a_solid_one():
    centre, half = np.array([0.0, 0.0, 0.1]), np.array([0.02, 0.02, 0.09])
    assert seen_past(centre, np.eye(3), half, frame(np.ones((480, 640))), T) == 1.0
    depth = np.ones((480, 640))
    depth[radius_px(0.81) < 0.03] = 0.81  # a column standing 0.19 m tall
    assert seen_past(centre, np.eye(3), half, frame(depth), T) == 0.0


# ---------------------------------------------------------------------------------------------- "in": two modes
BALL = Held(height=0.064, grip_depth=0.03, yaw_deg=0.0, name="obj_1", width=0.064, length=0.064, body_size=(0.064, 0.064))


class Planner:
    """Records each place request; fails the ones `fails` says no to."""
    def __init__(self, fails):
        self.p, self.fails, self.asked = SimpleNamespace(place_clearance=0.005), fails, []

    def place(self, q, held, support, yaw_deg=None):
        self.asked.append(float(support[2]))
        if self.fails(support):
            raise PlanningError("lower: collision, pads with obj_2")
        return ["steps"], q


class Tools:
    CONTAINER_WALL_M = ManipulationTools.CONTAINER_WALL_M
    MAX_CONTAINER_SPOTS = ManipulationTools.MAX_CONTAINER_SPOTS
    MAX_RELEASE_DROP_M = ManipulationTools.MAX_RELEASE_DROP_M
    _plan_in = ManipulationTools._plan_in
    _free_spots = ManipulationTools._free_spots
    _container_floor = ManipulationTools._container_floor
    _container_contents = ManipulationTools._container_contents
    _collisions = staticmethod(ManipulationTools._collisions)
    placement_gap = ManipulationTools.placement_gap
    blocked_by = ManipulationTools.blocked_by
    best_effort, kin = False, None

    def __init__(self, **container):
        g = {"centre": [0.03, 0.44, 0.2], "extents": [0.14, 0.14], "yaw_deg": 0.0, "top_z": 0.25, "support_z": 0.14,
             "visible_bottom_z": 0.14, "footprint": [0.14, 0.14], **container}
        self.world = SimpleNamespace(objects={2: SimpleNamespace(id=2, status="on_surface", geometry=g)})
        self.rel = SimpleNamespace(gap_m=0.02, best_effort_gap_m=0.005, search_step_m=0.01)
        self.logged = []
        self.log = lambda kind, **fields: self.logged.append(fields)
        self.placement_obstacles = lambda relation, rid: []


@pytest.fixture
def planner(monkeypatch):
    made = {}

    def make(fails=lambda support: False):
        made["planner"] = Planner(fails)
        monkeypatch.setattr(manip, "SkillPlanner", lambda *a, **k: made["planner"])
        monkeypatch.setattr(manip, "CollisionChecker", lambda obstacles: None)
        monkeypatch.setattr(manip, "options", lambda tools: SimpleNamespace(carry_speed_scale=1.0))
        return made["planner"]
    return make


def test_a_hanging_ring_gets_a_release_above_its_opening(planner):
    p, tools = planner(), Tools(see_through=True, elevated=True)
    tools._plan_in(None, BALL, 2)
    assert p.asked == [0.25]  # the rim: the ball's bottom place_clearance above it, never down to a floor
    assert tools.logged[-1]["mode"] == "release_above_opening" and tools.logged[-1]["drop_mm"] == pytest.approx(110.0)  # rim + 5 mm down to its bottom + 5 mm


def test_a_tray_still_gets_a_direct_insertion(planner):
    p, tools = planner(), Tools(support_z=0.0, visible_bottom_z=0.012, top_z=0.08)
    tools._plan_in(None, BALL, 2)
    assert p.asked == [0.012] and tools.logged[-1]["mode"] == "insert"


def test_when_every_insertion_fails_the_release_above_is_tried(planner):
    p, tools = planner(fails=lambda support: support[2] < 0.05), Tools(support_z=0.0, visible_bottom_z=0.012, top_z=0.08)
    tools._plan_in(None, BALL, 2)
    assert p.asked[-1] == 0.08 and set(p.asked[:-1]) == {0.012} and tools.logged[-1]["mode"] == "release_above_opening"


def test_a_drop_too_deep_is_refused_without_moving(planner):
    p, tools = planner(), Tools(see_through=True, support_z=0.0, visible_bottom_z=0.0, top_z=0.25)
    with pytest.raises(PlanningError, match="no floor seen"):
        tools._plan_in(None, BALL, 2)
    assert p.asked == []
