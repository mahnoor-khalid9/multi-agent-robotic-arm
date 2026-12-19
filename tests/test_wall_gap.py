"""Spots inside a container keep settings.WALL_GAP_M from its walls (robot/library_hooks.py), through the library's real spot search.

The case of 2026-11-22: the cheez-it box (65 x 158 mm, 213 mm tall) into the tan tray (223 x 303 mm, yaw 5 deg). The library
kept 4 mm from the inner walls; the spots blocked by wall contact that day were 4.6 mm (-602, +7) and 4.2 mm (-711, -123) from
them, the spot that worked 44.7 mm. Spots lie on a 20 mm grid, so each gap is a minimum, not an exact distance.
"""
from types import SimpleNamespace

import numpy as np

import settings
from agent.tools.manipulation import ManipulationTools
from control.skills import Held, grip_rotation
from robot import library_hooks

TRAY = 2
GEOMETRY = {"centre": [-0.6562, -0.0574, 0.0407], "extents": [0.2234, 0.3028], "yaw_deg": 5.0, "top_z": 0.0805,
            "support_z": 0.0, "visible_bottom_z": 0.012, "footprint": [0.2234, 0.3028]}
BOX = Held(height=0.213, grip_depth=0.03, yaw_deg=-85.0, name="obj_3", width=0.065, length=0.158,
           body_size=(0.065, 0.158))


class Tools:
    """The library's tools object with only what the spot search reads."""
    CONTAINER_WALL_M = ManipulationTools.CONTAINER_WALL_M
    _free_spots = ManipulationTools._free_spots
    _container_floor = ManipulationTools._container_floor
    _container_contents = ManipulationTools._container_contents
    placement_gap = ManipulationTools.placement_gap

    def __init__(self, best_effort=False):
        self.best_effort = best_effort
        self.rel = SimpleNamespace(gap_m=0.02, best_effort_gap_m=0.005, search_step_m=0.01)
        tray = SimpleNamespace(id=TRAY, status="on_surface", geometry=GEOMETRY)
        self.world = SimpleNamespace(objects={TRAY: tray})
        self.bridge = SimpleNamespace(snapshot=None)
        self._plan_place = None


def installed(tools):
    eyes = SimpleNamespace(outlines=SimpleNamespace(take=None), scene_estimator=None)
    placer = SimpleNamespace(order_spots=lambda spots, inside, rid: (spots, inside), place_on_table=None)
    library_hooks.install(tools, eyes, placer)
    return tools


def wall_clearance(spots):
    """The smallest distance (m) from the box's footprint at any spot to the tray's inner walls."""
    a = np.radians(GEOMETRY["yaw_deg"])
    tray_axes = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    inner = np.asarray(GEOMETRY["extents"]) / 2 - Tools.CONTAINER_WALL_M
    box = grip_rotation(BOX.yaw_deg)[:2, :2]
    corners = [box @ (np.array(s) * np.asarray(BOX.body_size) / 2) for s in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    centre = np.asarray(GEOMETRY["centre"][:2])
    return min(float(np.min(inner - np.abs(tray_axes.T @ (xy + c - centre)))) for xy in spots for c in corners)


def test_the_library_alone_comes_within_4_mm_of_the_wall():
    spots, _ = Tools()._free_spots(TRAY, BOX, yaw_deg=BOX.yaw_deg)
    assert 0.004 <= wall_clearance(spots) < 0.005


def test_spots_keep_the_wall_gap():
    spots, _ = installed(Tools())._free_spots(TRAY, BOX, yaw_deg=BOX.yaw_deg)
    assert spots and wall_clearance(spots) >= settings.WALL_GAP_M
    assert all(np.hypot(*(np.asarray(s) - [-0.6017, 0.0074])) > 0.005 for s in spots)  # the blocked spot is gone


def test_best_effort_uses_its_smaller_gap():
    spots, _ = installed(Tools(best_effort=True))._free_spots(TRAY, BOX, yaw_deg=BOX.yaw_deg)
    assert spots and wall_clearance(spots) >= 0.005


def test_a_support_top_keeps_its_own_inset():
    tools = installed(Tools())
    assert len(tools._free_spots(TRAY, BOX, yaw_deg=BOX.yaw_deg, inset=0.004)[0]) == \
        len(Tools()._free_spots(TRAY, BOX, yaw_deg=BOX.yaw_deg, inset=0.004)[0])
