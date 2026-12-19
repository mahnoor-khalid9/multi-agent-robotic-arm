from types import SimpleNamespace

import numpy as np
import pytest

from control.collision import Box, CollisionChecker
from control.kinematics import Kinematics
from control.motion import PlanningError, Trajectory
from control.robot import ARM_HOME
from control.scene_obstacles import observed_obstacles
from control.skills import Held, MoveStep, SkillPlanner, grip_rotation


def test_depth_carves_visible_space_and_keeps_occluded_space():
    depth = np.ones((160, 160))
    depth[:, :80] = np.nan
    frame = SimpleNamespace(depth=depth, K=(140, 140, 80, 80))
    box = Box("source", np.array([0., 0., .9]), np.eye(3), np.array([.25, .2, .2]))
    parts = observed_obstacles(box, frame, np.eye(4))

    def occupied(point):
        return any(np.all(np.abs(point - part.centre) <= part.half) for part in parts)

    assert not occupied([.12, 0., .85])
    assert occupied([-.12, 0., .85])
    assert occupied([.12, 0., 1.04])
    assert occupied([.12, 0., .999])
    assert len({part.name for part in parts}) == len(parts)
    assert {part.owner for part in parts} == {"source"}


def test_local_refinement_preserves_owner_and_unknown_child():
    depth = np.ones((160, 160))
    depth[:, :80] = np.nan
    frame = SimpleNamespace(depth=depth, K=(140, 140, 80, 80))
    parent = Box("source/12", np.array([0., 0., .9]), np.eye(3),
                 np.array([.03, .01, .01]), owner="source")
    refined = observed_obstacles(parent, frame, np.eye(4), cell_size=.005)
    assert refined
    assert all(part.owner == "source" and part.name.startswith("source/12/") for part in refined)
    assert any(np.all(np.abs(np.array([-.02, 0, .9]) - part.centre) <= part.half) for part in refined)
    assert all(not np.all(np.abs(np.array([.02, 0, .9]) - part.centre) <= part.half) for part in refined)


def test_aperture_sweep_cannot_skip_an_intermediate_collision():
    class Checker(CollisionChecker):
        def evaluate(self, q, opening, held=None, ignore=None):
            from control.collision import Contact

            clearance = .45 * abs(opening - .046) - .001
            return ([Contact("pads", "wall", -clearance)] if clearance < 0 else []), clearance, 1.

    assert not Checker().check_aperture(ARM_HOME, .087, .011).ok


def test_lift_off_keeps_neighbor_and_fingertip_contacts_active():
    kin = Kinematics()
    obj = Box("target", np.array([.02, .53, .085]), np.eye(3), np.array([.023, .017, .025]))
    grate = Box("source/grate", np.array([.02, .53, .03]), np.eye(3), np.array([.1, .09, .03]), owner="source")
    planner = SkillPlanner(kin, collision=CollisionChecker([obj, grate]))
    _, q, yaw = planner.hover(ARM_HOME, np.array([.02, .53, .11]))
    _, lift, _, held = planner.grasp(q, np.array([.02, .53, .11]), yaw, "target", .034, .046, "source", .05)

    # Same owner as the grate, but a different physical obstacle over the load.
    wall = Box("source/wall", np.array([.02, .53, .14]), np.eye(3), np.array([.01, .01, .01]), owner="source")
    blocked = SkillPlanner(kin, collision=CollisionChecker([obj, grate, wall]))
    with pytest.raises(PlanningError, match="lift: collision.*source/wall"):
        blocked.check_lift(lift[0], held.width, held, "source")

    # With an unrealistically wide sensed gap the pads swing clear of the target,
    # but a neighbouring lip still blocks their lift.
    checker = planner.collision
    c, r, groups, names = checker.spheres(lift[0].trajectory.positions[0], .087)
    i = np.flatnonzero(groups == names.index("pads"))[0]
    lip = Box("source/lip", c[i] + [0., 0., -r[i]], np.eye(3), np.array([.004] * 3), owner="source")
    blocked = SkillPlanner(kin, collision=CollisionChecker([obj, grate, lip]))
    with pytest.raises(PlanningError, match="lift: collision.*pads with source/lip"):
        blocked.check_lift(lift[0], .087, held, "source")


def test_retreat_checks_released_payload_at_the_new_pose():
    kin = Kinematics()
    q, ok = kin.ik_best(np.array([.2, .5, .055]), grip_rotation(0.), ARM_HOME)
    assert ok
    planner = SkillPlanner(kin, collision=CollisionChecker())
    retreat = MoveStep(Trajectory(np.array([0.]), q[None], "retreat"), "retreat")
    held = Held(.06, .01, width=.04, length=.04, name="target")
    planner.check_release(retreat, q, held, 0., .04)
    held.body_size = (.11, .04, .06)
    with pytest.raises(PlanningError, match="retreat: collision.*target"):
        planner.check_release(retreat, q, held, 0., .04)


def test_table_to_table_transfer_keeps_old_feasible_case():
    start = np.array([.02, .53, .05])
    target = Box("target", start - [0., 0., .025], np.eye(3), np.array([.023, .017, .025]))
    planner = SkillPlanner(Kinematics(), collision=CollisionChecker([target]))
    _, q, held = planner.pick(ARM_HOME, start, width=.034, length=.046, target="target", height=.05)
    place, q = planner.place(q, held, np.array([.2, .5, 0.]))
    assert [step.label for step in place][-3:] == ["lower", "open gripper", "retreat"]


def test_thin_object_lift_accounts_for_floor_and_finger_squeeze():
    planner = SkillPlanner(Kinematics(), collision=CollisionChecker())
    pick, _, _ = planner.pick(ARM_HOME, np.array([.24, .52, .0162]), width=.023, height=.016)
    assert pick[-1].label == "lift"


def test_tray_opening_stays_available_for_placement_and_retreat():
    from agent.tools.manipulation import ManipulationTools
    from perception.world_model import ObjectRecord
    from config.agent import Relations

    tools = ManipulationTools()
    tools.kin, tools.rel, tools.log = Kinematics(), Relations(), lambda *a, **k: None
    geometry = {"centre": [.2, .5, .02], "top_z": .04, "support_z": 0., "visible_bottom_z": .004,
                "height": .04, "extents": [.28, .20], "footprint": [.28, .20], "yaw_deg": 0.}
    tools.world = SimpleNamespace(objects={1: ObjectRecord(1, geometry)})
    held = Held(.05, .025, width=.05, length=.05)
    place, centre, _ = tools._plan_in(ARM_HOME, held, 1)
    assert centre == pytest.approx([.2, .5, .029])
    assert place[-1].label == "retreat"
