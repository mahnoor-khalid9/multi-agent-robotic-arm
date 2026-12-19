"""Start the robot: load Gemma and YOLO, start Isaac Sim in its own process, connect over ROS 2.

start_sim, stop_sim and connect are copied from src/agent/run.py (the library's old agent), so that its agent loop is
not loaded with them.
"""
import json
import os
import signal
import subprocess
import time
from argparse import Namespace
from pathlib import Path

from robot.robot import Robot
import settings

HERE = Path(__file__).resolve().parents[1]  # v3/dialogue: the simulator runs from here, with its .venv
SIMULATOR_NODE, SIMULATOR_TOPIC = "vt6l_sim", "/safety/events"  # published by the simulator (sim/ros_control.py)


def start(scenario, difficulty, seed, out, gui=False, live=None):
    """Returns (robot, gemma, tools, stop function). live: the folder the live screen reads."""
    from agent.controls import ExecutionControls
    from agent.eventlog import EventLog
    from agent.gemma import Gemma
    from agent.live import LiveChannel
    from agent.tools import Tools
    from config import models
    from perception.detector import YoloDetector

    out.mkdir(parents=True, exist_ok=True)
    print("[start] loading Gemma and YOLO ...", flush=True)
    gemma = Gemma(None)
    detector = YoloDetector(str(models.YOLO_WEIGHTS), models.DETECTOR_IMGSZ, models.DETECTOR_CONF)
    if os.environ.get("PERCEPTION", settings.PERCEPTION) == "fusion":  # PERCEPTION=yolo: the study-v1 detector alone
        from perception.fusion import FusionDetector
        print("[start] loading Grounding DINO and SAM 2.1 (unified perception) ...", flush=True)
        detector = FusionDetector(gemma, detector)
    print("[start] starting Isaac Sim ...", flush=True)
    sim = start_sim(Namespace(scenario=scenario, difficulty=difficulty, seed=seed, gui=gui), out / "sim.log")
    try:
        from agent.ros_bridge import RosBridge
        from execution.ros_executor import RosExecutor
        bridge, executor = RosBridge(), RosExecutor()
        if not connect(bridge, executor):
            raise RuntimeError("the simulator did not become ready")
        run_dir = out / "00_start"
        (run_dir / "images").mkdir(parents=True, exist_ok=True)
        log = EventLog(run_dir / "events.jsonl", echo=False)
        gemma.log, gemma.run_dir = log, run_dir
        tools = Tools(bridge, detector, gemma, executor, log, run_dir, LiveChannel(live) if live else None,
                      ExecutionControls(motion="real"))
        tools.matcher = None
        tools.revalidate_held()
        return Robot(tools), gemma, tools, lambda: stop_sim(sim)
    except BaseException:
        stop_sim(sim)
        raise


def start_sim(a, log: Path) -> subprocess.Popen:
    cmd = [str(HERE / ".venv/bin/python"), "-u", "-m", "sim.run_scenario", "--scenario", a.scenario,
           "--difficulty", a.difficulty, "--seed", str(a.seed)] + ([] if a.gui else ["--headless"])
    with log.open("w") as stream:
        process = subprocess.Popen(cmd, cwd=HERE, stdout=stream, stderr=subprocess.STDOUT,
                                   env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"}, start_new_session=True)
    # Lets the evaluation runner clean up only this simulator if the agent is killed.
    stat = Path(f"/proc/{process.pid}/stat")
    if stat.exists():
        ticks = stat.read_text().rsplit(")", 1)[1].split()[19]
        log.with_suffix(".process.json").write_text(json.dumps({"pid": process.pid, "start_ticks": ticks}))
    return process


def stop_sim(p) -> None:
    if p is None or p.poll() is not None:
        return
    os.killpg(p.pid, signal.SIGINT)
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def connect(bridge, executor) -> bool:
    print("[agent] waiting for the simulator (cameras, joints, clock) ...", flush=True)
    if not (bridge.ready(600) and executor.wait_ready(120)):
        print("[agent] simulator not ready: stopping", flush=True)
        return False
    end = time.monotonic() + 60  # DDS discovery: the simulator must have matched our trajectory publisher
    while executor.traj_pub.get_subscription_count() == 0 and time.monotonic() < end:
        executor.spin(0.2)
    executor.wait_sim(3.0)
    end = time.monotonic() + 30  # the graph must be the simulator, never a physical robot
    while time.monotonic() < end:
        if SIMULATOR_NODE in {i.node_name for i in bridge.node.get_publishers_info_by_topic(SIMULATOR_TOPIC)}:
            print(f"[agent] connected to Isaac Sim (ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0')})", flush=True)
            return True
        time.sleep(0.5)
    print(f"[agent] the ROS 2 graph is not the Isaac Sim simulator (no {SIMULATOR_NODE}): stopping", flush=True)
    return False
