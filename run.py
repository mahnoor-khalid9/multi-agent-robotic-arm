"""Start the system (the robot in robot/, the supervisor and its workers in team/): load the models, start Isaac Sim,
then run the user's instructions one after another.

    ./launch.sh                                  type instructions; an empty line quits
    ./launch.sh --instructions eval/snack_kitchen.json   run a list: [{"request": "...", "answers": ["..."]}]

Every log line shows the time since the request started, how long that step took, and who it is from:
    [ 1:03.0   17.0 s] [master -> manipulation    ] Put the cracker box on the tray, at the far side.
"""

import argparse
import json
import time
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from recording.csv_log import CsvLog
from recording.tokens import TokenRecorder
from robot.start import start as start_robot
from team.supervisor import Supervisor

ROOT = Path(__file__).resolve().parent  # the repository


class Console:
    """The one log function. It prints each line and writes it to the request's event log, which the live screen shows."""
    log, start = None, time.monotonic()  # the event log and the start time of the request being handled

    def __call__(self, who, text, started=None):
        now = time.monotonic()
        clock, took = now - self.start, "" if started is None else f"{now - started:.1f} s"
        head = f"[{int(clock // 60):2d}:{clock % 60:04.1f} {took:>8}] [{who:<26}] "
        print(head + text.replace("\n", "\n" + " " * len(head)), flush=True)
        for line in text.splitlines() if self.log else []:
            self.log("say", who=who, text=line + (f"  ({took})" if took else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="snack_kitchen")
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gui", action="store_true", help="show the Isaac Sim window")
    ap.add_argument("--instructions", type=Path, help="JSON list of {request, answers}")
    ap.add_argument("--truth", action="store_true",
                    help="evaluation only: log the simulator's true object poses after each instruction (the agents never read them)")
    ap.add_argument("--live", type=Path, default=ROOT / "out/live", help="folder the live screen reads")
    ap.add_argument("--out", type=Path, default=ROOT / "out/runs" / time.strftime("%Y-%m-%d") / time.strftime("run_%H%M%S"))
    a = ap.parse_args()

    from agent.eventlog import EventLog
    scripted = json.loads(a.instructions.read_text()) if a.instructions else None
    robot, gemma, tools, stop = start_robot(a.scenario, a.difficulty, a.seed, a.out, a.gui, a.live)
    results = []
    tokens = TokenRecorder.attach(gemma)  # every generated token: chosen-token probability and entropy (tokens.csv)
    idle_log, idle_dir = CsvLog(tools.log, tools.run_dir), tools.run_dir  # events.jsonl plus the CSV tables
    active_log = None
    try:
        answers, say = [], Console()

        def ask_user(question):
            say.log("question", question=question, candidates=[])
            started = time.monotonic()
            if scripted is None:
                reply = input("> ").strip()
            else:
                reply = answers.pop(0) if answers else ""
            say.log("ask_user")
            return reply or "(the user did not answer)"

        robot.say = say
        supervisor = Supervisor(gemma, robot, ask_user, say)

        def probe(**fields):  # evaluation only (--truth): the true poses after each release, for the fault-tree labels
            if active_log is None:
                return
            try:
                active_log("truth_release", objects=tools.ex.ground_truth(), **fields)
            except Exception as error:
                active_log("recording_error", event="truth_release", error=repr(error))
        supervisor.team.probe = probe if a.truth else None

        def bind_idle():
            gemma.log, gemma.run_dir, tokens.sink = idle_log, idle_dir, idle_log
            tools.log, tools.run_dir = idle_log, idle_dir
            if tools.bridge is not None:
                tools.bridge.log = idle_log
            say.log, say.start = idle_log, time.monotonic()
            if tools.live is not None:
                tools.live.start_run(idle_dir, "(waiting for an instruction)")
            if supervisor.scene_ready:
                robot.reuse_scene()

        next_scene_check = 0.0
        def refresh_idle():
            nonlocal next_scene_check
            if time.monotonic() < next_scene_check:
                return
            next_scene_check = time.monotonic() + 2.0
            try:
                if supervisor.ensure_scene():
                    idle_log("state", state="READY", level="scene")
                    say("scene", "named scene ready; waiting for an instruction")
            except Exception as error:
                supervisor.scene_ready = False
                next_scene_check = time.monotonic() + 10.0
                idle_log("scene_error", error=repr(error))
                say("scene", f"observation failed: {error}; will retry while idle")

        bind_idle()
        idle_log("state", state="OBSERVING", level="scene")
        refresh_idle()  # cameras are ready; no user instruction is needed
        n = 0
        while True:
            if scripted is not None:
                if n == len(scripted):
                    break
                request, answers[:] = scripted[n]["request"], scripted[n].get("answers", [])
            else:
                try:
                    request = wait_for_instruction("\ninstruction> ", refresh_idle).strip()
                except EOFError:
                    break
                if not request:
                    break
            n += 1
            run_dir = a.out / f"{n:02d}"
            (run_dir / "images").mkdir(parents=True, exist_ok=True)
            log = CsvLog(EventLog(run_dir / "events.jsonl", echo=False), run_dir)
            active_log = log
            gemma.log, gemma.run_dir, tokens.sink = log, run_dir, log
            tools.begin_instruction(log, run_dir)
            if tools.live is not None:
                tools.live.start_run(run_dir, request)  # the live screen now follows this request's log
            print(f"\n===== {n}. {request}", flush=True)
            log("instruction", text=request)
            if a.truth:
                log("truth_start", objects=tools.ex.ground_truth())  # evaluation only: where everything starts
            start, calls = time.monotonic(), getattr(gemma, "call_count", 0)
            say.log, say.start = log, start
            try:
                status, answer = supervisor.run(request)
            except Exception as error:  # a crash in one instruction must not end the session
                status, answer = "ERROR", repr(error)
            results.append({"request": request, "status": status, "answer": answer,
                            "seconds": round(time.monotonic() - start), "model_calls": getattr(gemma, "call_count", 0) - calls})
            say("result", f"{status}: {answer}  ({results[-1]['model_calls']} model calls)", start)
            log("state", state=status, level="goal")
            try:
                final = robot.state()
                log("final_state", held_id=final.held_id, at_home=final.at_home)
            except Exception as error:  # recording must not end the session
                log("recording_error", event="final_state", error=repr(error))
            if a.truth:
                log("truth", objects=tools.ex.ground_truth())
                log("truth_settled", objects=tools.ex.ground_truth(fresh_after=tools.ex.sim_time + 1.0))  # at rest?
            say.log = None
            log.close()
            active_log = None
            (a.out / "results.json").write_text(json.dumps(results, indent=1))
            bind_idle()
    finally:
        if active_log is not None:
            active_log.close()
        idle_log.close()
        stop()
    print("\n===== results")
    for r in results:
        print(f"{r['status']:<10} {r['seconds']:>4} s  {r['request']}")
    print(f"logs: {a.out}")


def wait_for_instruction(prompt, on_idle, *, reader=None, poll_seconds=.25):
    """Only input runs on a thread. The calling thread owns all model work (on_idle refreshes the scene meanwhile)."""
    reader = input if reader is None else reader
    result = Queue(maxsize=1)

    def read():
        try:
            result.put((reader(prompt), None))
        except BaseException as error:
            result.put((None, error))
    Thread(target=read, name="instruction-input", daemon=True).start()
    while True:
        try:
            answer, error = result.get(timeout=poll_seconds)
        except Empty:
            on_idle()
            continue
        if error is not None:
            raise error
        return answer


if __name__ == "__main__":
    main()
