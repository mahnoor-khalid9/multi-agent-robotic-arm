"""A tee in front of the event log. Every event still goes to events.jsonl (the full record); some kinds are also
appended, one row per event, to CSV tables in the same folder, for analysis without parsing JSON:

    calls.csv       one row per Gemma call (model_output, with the name of the prompt that asked it)
    tokens.csv      one row per generated token (written by recording.tokens.TokenRecorder)
    actions.csv     one row per robot outcome (pick / move / prepare ...: result kind, reason, gripper state)
    messages.csv    one row per conversation line (who -> whom: text)
    placements.csv  one row per planned place (the spot the planner chose)
    timings.csv     one row per timed step (Gemma, motion, planning, capture ...)
    truth.csv       the simulator's true object poses at the start, after each release and at the end (evaluation only)
    ft_events.csv   fault-tree records as they happen: R1 faults, W2 / W_recovered, problems escalated to the supervisor
    checks.csv      every verification verdict and depth check (object, verdict)
    objects.csv     the measured objects after each new picture (id, name, position)
    worker_actions.csv  every action the worker sent, with the objects its message named
    master_messages.csv every supervisor message, with the objects it named
    final.csv       the gripper and arm state at the end of the request

Files are opened once, written with the csv module and flushed after every row, so a crash loses nothing.
"""
import csv
import threading
import time
from pathlib import Path

TABLES = {
    "calls": ["t", "call_id", "prompt", "role", "thinking", "temperature", "input_tokens", "generated_tokens",
              "thinking_tokens", "budget_exhausted", "seconds", "generation_s", "answer"],
    "tokens": ["call_id", "step", "token_id", "token", "p_chosen", "entropy_bits"],
    "actions": ["t", "action", "object_id", "target_id", "on_table", "result", "reason", "held_id", "at_home",
                "under_id", "drop_mm"],
    "messages": ["t", "who", "text"],
    "placements": ["t", "reference_id", "relation", "x_mm", "y_mm", "z_mm", "yaw_deg", "occupants"],
    "timings": ["t", "category", "label", "seconds", "ok"],
    "truth": ["t", "when", "name", "x", "y", "z", "qw", "qx", "qy", "qz"],
    "final": ["t", "held_id", "at_home"],
    "ft_events": ["t", "event", "action", "object_id", "target_id", "detail"],
    "checks": ["t", "check", "object_id", "name", "verdict", "detail"],
    "objects": ["t", "object_id", "name", "x_mm", "y_mm"],
    "worker_actions": ["t", "verb", "object_id", "target_id", "on_table", "message_ids"],
    "master_messages": ["t", "to", "ids", "text"],
}


class CsvLog:
    """Called like the event log it wraps: log(kind, **fields); close() closes both."""

    def __init__(self, events, folder):
        self.events, self.folder = events, Path(folder)
        self.t0 = getattr(events, "t0", time.monotonic())  # the event log's own time origin, so "t" matches
        self.files, self.lock, self.prompt = {}, threading.Lock(), None

    def __call__(self, kind, **fields):
        self.events(kind, **fields)
        try:
            self._record(kind, fields)
        except Exception as error:  # recording must never stop a mission
            self.events("recording_error", event=kind, error=repr(error))

    def write(self, table, rows):
        with self.lock:
            if table not in self.files:
                path = self.folder / f"{table}.csv"
                handle = open(path, "a", newline="")
                writer = csv.writer(handle)
                if path.stat().st_size == 0:
                    writer.writerow(TABLES[table])
                self.files[table] = (handle, writer)
            handle, writer = self.files[table]
            writer.writerows(rows)
            handle.flush()

    def close(self):
        with self.lock:
            for handle, _ in self.files.values():
                handle.close()
            self.files.clear()
        self.events.close()

    def _record(self, kind, f):
        t = round(time.monotonic() - self.t0, 3)
        if kind == "prompt":
            self.prompt = f.get("name") or ""
        elif kind == "model_output":
            name, self.prompt = self.prompt or "", None
            self.write("calls", [[t, f.get("call_id"), name, name.split(".")[0], int(bool(f.get("thinking_tokens"))),
                                  f.get("temperature"), f.get("input_tokens"), f.get("generated_tokens"),
                                  f.get("thinking_tokens"), int(bool(f.get("budget_exhausted"))),
                                  _round(f.get("seconds")), _round(f.get("generation_s")), f.get("answer", "")]])
        elif kind == "outcome":
            state = f.get("state") or {}
            self.write("actions", [[t, f.get("action"), f.get("object_id"), f.get("target_id"), int(bool(f.get("on_table"))),
                                    f.get("result"), f.get("reason", ""), state.get("held_id"), int(bool(state.get("at_home"))),
                                    state.get("under_id"), _round(state.get("drop_mm"))]])
        elif kind == "say":
            self.write("messages", [[t, f.get("who"), f.get("text", "")]])
        elif kind == "tool" and f.get("tool") == "placement_search" and f.get("chosen_mm"):
            x, y, z = f["chosen_mm"]
            self.write("placements", [[t, f.get("reference_id"), f.get("relation"), x, y, z, f.get("yaw_deg"),
                                       f.get("occupants")]])
        elif kind == "timing":
            self.write("timings", [[t, f.get("category"), f.get("label"), _round(f.get("seconds")), int(bool(f.get("ok")))]])
        elif kind in ("truth_start", "truth", "truth_release"):
            when = {"truth_start": "start", "truth": "end"}.get(kind) or f"release #{f.get('object_id')}"
            self.write("truth", [[t, when, name, *pose["position"], *pose["quat_wxyz"]]
                                 for name, pose in sorted((f.get("objects") or {}).items())])
        elif kind == "final_state":
            self.write("final", [[t, f.get("held_id"), int(bool(f.get("at_home")))]])
        elif kind == "ft":
            self.write("ft_events", [[t, f.get("event"), f.get("action"), f.get("object_id"), f.get("target_id"),
                                      f.get("detail", "")]])
        elif kind == "verification_verdict":
            self.write("checks", [[t, "verification", f.get("object_id"), f.get("name"), f.get("verdict"), ""]])
        elif kind == "depth_check":
            self.write("checks", [[t, "depth", f.get("object_id"), "", f.get("verdict"), f.get("detail", "")]])
        elif kind == "measured_objects":
            self.write("objects", [[t, oid, o.get("name"), o.get("x_mm"), o.get("y_mm")]
                                   for oid, o in (f.get("objects") or {}).items()])
        elif kind == "worker_action":
            self.write("worker_actions", [[t, f.get("verb"), f.get("object_id"), f.get("target_id"),
                                           int(bool(f.get("on_table"))), " ".join(map(str, f.get("message_ids", [])))]])
        elif kind == "master_message":
            self.write("master_messages", [[t, f.get("to"), " ".join(map(str, f.get("ids", []))), f.get("text", "")]])


def _round(value, digits=3):
    return round(value, digits) if isinstance(value, float) else value
