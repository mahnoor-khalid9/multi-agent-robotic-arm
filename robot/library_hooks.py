"""Every change the robot makes to the behaviour of its library (src/), in one place.

No file under src/ is edited for these; each hook replaces one library function or setting at start-up:
  arm speeds          the library's planner settings (SkillParams) and HOME-move speed take settings.py's speeds;
                      a joint move with an object in the gripper uses the carry speed
  bottle caps         the library's perceive() joins a cap outlined apart from its bottle (seeing.parts)
  YOLO outlines       the detector and the table snapshot go through seeing.Outlines (fixes after a release)
  scene identity      perceive/update_world/assume_placed/obstacles go through the scene estimator
  live screen         the screen gets the committed scene (live_channel.SceneChannel), never a raw frame
  free spots          the library's list of free spots on a destination is ordered by placing.Placer.order_spots
  wall gap            spots inside a container keep settings.WALL_GAP_M from its walls (library: 4 mm)
  table placement     the library's placement planner hands "on the table" to placing.Placer.place_on_table
  turned grasp        a grasp turned 180 degrees is not retried after the same transfer failed at the destination
"""
import dataclasses

import settings
from agent.tools import manipulation as library_manipulation
from agent.tools import perception as library_perception
from control.skills import SkillParams, SkillPlanner
from robot.seeing import parts


@dataclasses.dataclass
class Speeds(SkillParams):
    """The library's motion settings with the arm speeds of settings.py."""
    tcp_speed: float = settings.LINE_SPEED
    place_speed: float = settings.LOWER_SPEED
    joint_speed: float = settings.EMPTY_JOINT_SPEED  # a held object: _joint_step below
    grip_squeeze: float = settings.GRIP_SQUEEZE_M


# Module-level settings: in force as soon as the robot package is imported.
library_manipulation.SkillParams = Speeds
# return_home(), which moves only with an empty gripper (park_for_view() also reads it; nothing in v3/dialogue calls it)
library_manipulation.ARM_SPEED = settings.EMPTY_JOINT_SPEED
library_perception.parent_of_parts = parts

_joint_step = SkillPlanner._joint_step


def _joint_step_held_at_carry_speed(self, q, q_goal, label, *args, **kwargs):
    """The library's joint move (approach, carry, via-HOME detours); with an object in the gripper it runs at
    settings.CARRY_JOINT_SPEED instead of the empty-gripper speed."""
    held = kwargs.get("held", args[1] if len(args) > 1 else None)
    if held is None:
        return _joint_step(self, q, q_goal, label, *args, **kwargs)
    params = self.p
    self.p = dataclasses.replace(params, joint_speed=settings.CARRY_JOINT_SPEED)
    try:
        return _joint_step(self, q, q_goal, label, *args, **kwargs)
    finally:
        self.p = params


SkillPlanner._joint_step = _joint_step_held_at_carry_speed


def wall_inset(tools):
    """The library's inset from a container's measured outline (wall thickness + its own 4 mm + the clearance) that keeps a held
    object settings.WALL_GAP_M from the inner walls; best effort: the smaller of that and the best-effort gap."""
    clearance = min(settings.WALL_GAP_M, tools.placement_gap())
    return tools.CONTAINER_WALL_M + clearance - 0.004


def install(tools, eyes, placer):
    """The hooks on the library's tools object (one per session)."""
    outlines = eyes.outlines
    tools.detector, tools.bridge.snapshot = outlines, outlines.take

    free_spots = tools._free_spots

    def spots(rid, held, **options):
        if options.get("inset") is None:  # inside a container (a support's top passes its own inset)
            options["inset"] = wall_inset(tools)
        return placer.order_spots(*free_spots(rid, held, **options), rid)
    tools._free_spots = spots

    if getattr(tools, "live", None) is not None:
        from robot.live_channel import SceneChannel
        tools.live = SceneChannel(tools.live)

    estimator = eyes.scene_estimator
    perceive, update_world = getattr(tools, "perceive", None), getattr(tools, "update_world", None)
    assume_placed, obstacles = getattr(tools, "assume_placed", None), getattr(tools, "obstacles", None)
    if obstacles is not None:
        # a released object not yet seen again is kept as a conservative obstacle
        tools.obstacles = lambda: obstacles() + estimator.prediction_boxes()
    if update_world is not None and assume_placed is not None:
        tools.update_world = lambda observation: estimator.update(observation, tools, update_world)
        tools.assume_placed = lambda plan: estimator.remember_release(plan, eyes.view, tools)
        if perceive is not None:
            def perceive_unpublished(*args, **kwargs):
                # A raw detector frame is not a published physical scene: the live screen gets the scene after
                # association and naming (Eyes.publish_names).
                live, tools.live = tools.live, None
                try:
                    return perceive(*args, **kwargs)
                finally:
                    tools.live = live
            tools.perceive = perceive_unpublished

    placer.library_place = tools._plan_place
    tools._plan_place = placer.place_on_table
    tools.skip_turned_grasp = True
