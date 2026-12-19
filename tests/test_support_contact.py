"""Stage allowances on measured geometry: free space just above a surface is carved, the support continues under what
rests on it, and the pads may touch the support's surface layer (never a raised part of it)."""
from types import SimpleNamespace

import numpy as np
import pytest

from agent.tools.manipulation import ManipulationTools
from control.collision import Box, CollisionChecker
from control.kinematics import Kinematics
from control.motion import PlanningError
from control.robot import ARM_HOME
from control.scene_obstacles import observed_obstacles
from control.skills import SkillPlanner


def test_space_just_above_a_seen_surface_is_free():
    frame = SimpleNamespace(depth=np.ones((160, 160)), K=(140, 140, 80, 80))  # a surface 1 m in front of the camera
    parts = observed_obstacles(Box("source", np.array([0., 0., .9]), np.eye(3), np.array([.25, .2, .2])), frame, np.eye(4))
    occupied = lambda p: any(np.all(np.abs(np.asarray(p) - b.centre) <= b.half) for b in parts)
    assert not occupied([.05, 0., .99])  # 10 mm off the surface (a 12.5 mm cell on it used to stay solid)
    assert occupied([.05, 0., .999])  # the surface itself


def test_support_continues_behind_a_resting_object():
    down = np.diag([1., -1., -1., 1.]); down[2, 3] = 1.  # camera 1 m up, looking straight down
    depth = np.full((160, 160), .8); depth[70:90, 70:90] = .7  # support plane at z 0.2; a 10 cm object on it
    mask = np.zeros((160, 160), bool); mask[70:90, 70:90] = True
    obs = SimpleNamespace(frame=SimpleNamespace(depth=depth, K=(140, 140, 80, 80)), marks={3: mask}, object_ids={3: 7})
    item = SimpleNamespace(id=7, geometry={"support_z": .2})
    seen = ManipulationTools._support_behind(obs, down, [item]).depth
    assert np.allclose(seen[80, 80], .8) and np.allclose(seen[0, 0], .8) and np.allclose(depth[80, 80], .7)


@pytest.mark.parametrize("top, ok", [(.0615, True), (.070, False)])
def test_pads_may_touch_the_support_surface_not_a_raised_part(top, ok):
    obj = Box("target", np.array([.02, .53, .085]), np.eye(3), np.array([.023, .017, .025]))  # stands on z 0.06
    piece = Box("source/7", np.array([.02, .53, (top + .0575) / 2]), np.eye(3), np.array([.1, .09, (top - .0575) / 2]), owner="source")
    planner = SkillPlanner(Kinematics(), collision=CollisionChecker([obj, piece]))
    _, q, yaw = planner.hover(ARM_HOME, np.array([.02, .53, .11]))
    grasp = lambda: planner.grasp(q, np.array([.02, .53, .11]), yaw, "target", .034, .046, "source", .05)
    if ok:
        grasp()
    else:
        with pytest.raises(PlanningError):
            grasp()
