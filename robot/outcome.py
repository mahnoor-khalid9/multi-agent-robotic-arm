"""What the robot reports: one record per action, worded by one function.

Every robot action returns an Outcome. The team puts `outcome.text(names)` into the conversation and the supervisor
reads `kind`; the event log keeps the record itself (event "outcome"). Reports state facts only: instructions to
the models live in team/prompts.py.
"""
from dataclasses import asdict, dataclass

# What happened, for code (budgets, ending a request) and for the reliability study. Only `done` is a success.
KINDS = (
    "done",
    "refused_state",        # the gripper state does not allow it (empty / holding something else)
    "refused_scene",        # the measured scene is unresolved or out of date: nothing was moved
    "refused_preparation",  # the arm could not start from HOME with an open, empty gripper
    "refused_pickup",       # no collision-free way to grasp the object, whatever the destination
    "refused_destination",  # no collision-free way to put it down there
    "blocked",              # a guarded move stopped at contact; the arm holds still where it is
    "failed",               # the motion or the grip failed while executing
)


@dataclass
class RobotState:
    held_id: int | None
    at_home: bool
    under_id: int | None = None   # what the held object hangs over (None: the bare table)
    drop_mm: float | None = None  # how far the held object's bottom is above the surface below it

    def text(self, names):
        if self.held_id is None:
            return "Gripper: empty; arm " + ("at HOME." if self.at_home else "not at HOME.")
        below = f"the {name(names, self.under_id)}" if self.under_id is not None else "the bare table"
        return f"Gripper: holds the {name(names, self.held_id)}, its bottom {self.drop_mm:.0f} mm above {below}."


@dataclass
class Outcome:
    action: str                 # prepare, pick, move, place, lift, release here
    ok: bool
    kind: str
    reason: str
    state: RobotState
    object_id: int | None = None
    target_id: int | None = None
    on_table: bool = False      # put down on the table itself, next to target_id

    def __post_init__(self):
        assert self.kind in KINDS, self.kind

    def text(self, names):
        """The one sentence the conversation gets, e.g.
        "place jell-o mix box (#7) -> red cheez-it box (#3): not done (lower: contact). Gripper: holds ..." """
        subject = self.action + (f" {name(names, self.object_id)}" if self.object_id is not None else "")
        if self.target_id is not None:
            subject += f" -> {'the table by ' if self.on_table else ''}{name(names, self.target_id)}"
        elif self.on_table:
            subject += " -> the table"
        verdict = "done" if self.ok else "not done"
        return f"{subject}: {verdict}" + (f" ({self.reason})" if self.reason else "") + f". {self.state.text(names)}"

    def record(self):
        """The fields for the event log; `kind` is logged as `result` (the log's own first field is called kind)."""
        fields = asdict(self)
        fields["result"] = fields.pop("kind")
        return fields


def name(names, oid):
    return f"{names.get(oid, 'object')} (#{oid})"


def preview_text(object_name, off_mm, why, best_effort):
    """The robot's note on a proposed put-down spot (shown as a white outline in the worker's next picture)."""
    if off_mm is None:  # no spot was pointed at: the robot chose a free one on the table
        text = (f"The white outline in your next picture is a free place on the table that the robot chose: the whole "
                f"{object_name} fits on the measured table top there and the arm can put it down safely.")
    else:
        text = f"The white outline in your next picture is where the {object_name} can stand: {off_mm} mm from the spot you pointed at"
        text += f". It is the nearest place where it fits and the arm can put it down safely: {why}." if off_mm > 25 else "."
    if best_effort:
        text += " Best effort: the gap to its neighbours may be only a few millimetres, so it can touch them."
    return text
