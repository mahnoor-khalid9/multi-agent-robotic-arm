"""Replay a recorded pickup and table transfer with the suite's CPU planner."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def load_recording(request_dir, frame_id, *, solid=False, scenario_cell=False):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]
    with np.load(request_dir / "images" / f"{frame_id}_depth.npz") as bundle:
        frame = SimpleNamespace(**dict(bundle), T_world_camera=bundle["T_world_cam"])
    if scenario_cell:
        eye = frame.T_world_camera[:3, 3]
        target = eye + frame.T_world_camera[:3, 2]
        os.environ["TABLE_CAMERA"] = ",".join(map(str, [*eye, *target]))

    from agent.tools import Tools
    from agent.tools.perception import unexplained
    from control.collision import CollisionChecker
    from control.kinematics import Kinematics
    from control.robot import gripper_gap
    from perception.geometry import RobotVolume
    from perception.world_model import ObjectRecord
    from robot.robot import Robot

    events = [json.loads(line) for line in (request_dir / "events.jsonl").read_text().splitlines()]
    scene = next(event for event in reversed(events)
                 if event["kind"] == "scene_committed" and event["frame_id"] == frame_id)
    if scene["unresolved"]:
        raise ValueError("the saved scene still has unresolved identity")
    raw = json.loads((request_dir / "images" / f"{frame_id}_tracking.json").read_text())["measured"]
    tools = Tools(SimpleNamespace(q=lambda: frame.q, snapshot=None), None, None, None, lambda *a, **k: None, None)
    robot = Robot(tools)
    for row in scene["objects"]:
        oid = row["object_id"]
        tools.world.objects[oid] = ObjectRecord(oid, row["geometry"], status=row["status"])
    if not solid:
        with np.load(request_dir / "images" / f"{frame_id}_tracking.npz") as masks:
            marks = {int(k): masks[k].astype(bool) for k in masks.files}
        tools.collision_observation = SimpleNamespace(frame=frame, marks=marks, object_ids={
            row["mark"]: row["object_id"] for row in scene["objects"] if row["visible"]})
    volume = RobotVolume(CollisionChecker(), frame.q, gripper_gap(frame.finger), None,
                         Kinematics(tip="tool0").fk(frame.q))
    tools.unexplained = dict(enumerate(unexplained(frame, frame.T_world_camera, volume, list(raw.values()))))
    return robot, frame, scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request_dir", type=Path)
    parser.add_argument("frame")
    parser.add_argument("object_id", type=int)
    parser.add_argument("table_xy", type=float, nargs=2)
    parser.add_argument("--solid", action="store_true", help="Use the original solid envelopes for comparison")
    parser.add_argument("--scenario-cell", action="store_true", help="Recorded cell omitted the default fixed props")
    args = parser.parse_args()
    robot, _, _ = load_recording(args.request_dir, args.frame, solid=args.solid, scenario_cell=args.scenario_cell)
    tools = robot.t

    def log(kind, **fields):
        if kind in ("grasp_select", "grasp_candidates", "planning_failure"):
            print(json.dumps({"kind": kind, **fields}))

    tools.log = log
    # A saved settled empty-gripper capture supplies the start pose. Never invoke preparation motion.
    robot.arm.ready = lambda *args: {"ok": True}
    print(json.dumps({"frame": args.frame, "obstacles": len(tools.obstacles()),
                      "unexplained": len(tools.unexplained), "requested_table_xy": args.table_xy}))
    for relation in (None, "next_to"):
        robot.placer.target = np.array(args.table_xy) if relation else None
        robot.placer.pickup_failures.records.clear()
        plan, stage, reason = robot.placer.grasp(args.object_id, relation, None)
        print(json.dumps({"action": "transfer" if relation else "pickup", "ok": plan is not None,
                          "stage": stage, "reason": reason, "grasp": plan.grasp if plan else None,
                          "steps": [step.label for step in plan.hover + plan.approach + plan.lift + plan.place + plan.home]
                          if plan else [], "target_centre": plan.target_centre if plan else None}))


if __name__ == "__main__":
    main()
