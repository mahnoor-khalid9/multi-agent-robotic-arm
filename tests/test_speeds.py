"""Joint-move speeds through the library's real planner: fast with the gripper empty, the carry speed while holding."""
import numpy as np

import settings
from control.kinematics import Kinematics
from control.robot import ARM_HOME
from control.skills import GRIPPER_OPEN_WIDTH, Held, SkillPlanner
from robot import library_hooks

KIN = Kinematics()
BOX = Held(height=0.213, grip_depth=0.03, width=0.065, length=0.158)
START = np.asarray(ARM_HOME, float)
GOAL = START + np.radians([30.0, 0, 0, 0, 0, 0])  # a J1 turn: the time is set by J1 alone


def duration(step):
    return float(step.trajectory.times[-1])


def test_empty_moves_are_twice_as_fast_as_the_carry():
    planner = SkillPlanner(KIN, params=library_hooks.Speeds())
    empty = planner._joint_step(START, GOAL, "move above object")
    held = planner._joint_step(START, GOAL, "carry", GRIPPER_OPEN_WIDTH, BOX)  # held passed by position
    held_by_name = planner._joint_step(START, GOAL, "carry", held=BOX)
    assert np.isclose(duration(held), 2 * duration(empty)) and np.isclose(duration(held_by_name), duration(held))
    assert planner.p.joint_speed == settings.EMPTY_JOINT_SPEED  # restored after a held move


def test_the_carry_via_its_waypoint_uses_the_carry_speed():
    planner = SkillPlanner(KIN, params=library_hooks.Speeds())
    step = planner._joint_step(START, GOAL, "carry above target", GRIPPER_OPEN_WIDTH, BOX)
    alone = SkillPlanner(KIN, params=library_hooks.Speeds(joint_speed=settings.CARRY_JOINT_SPEED))
    assert np.isclose(duration(step), duration(alone._joint_step(START, GOAL, "carry above target",
                                                                 GRIPPER_OPEN_WIDTH, BOX)))


def test_return_home_is_an_empty_move():
    planner = SkillPlanner(KIN, params=library_hooks.Speeds())
    (step,), _ = planner.home(GOAL)
    assert np.isclose(duration(step), duration(planner._joint_step(GOAL, START, "back")))


def test_speeds_stay_within_the_joint_limits():
    assert settings.EMPTY_JOINT_SPEED < KIN.max_velocity[:3].min()  # J2: 122.5 deg/s
    assert settings.CARRY_JOINT_SPEED <= settings.EMPTY_JOINT_SPEED
