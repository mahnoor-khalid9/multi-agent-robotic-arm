"""Reading the models' answers. Only the fixed forms the prompts ask for are parsed; nothing here interprets language.

    master        "to manipulation: ...", "to manipulation (best effort): ...", "to perception: ...",
                  "to verification: ...", "to user: ...", "done: ...", "stop: ..."
    manipulation  "move: A -> B", "move: A -> table by B", "move: A -> table", "pick: A", "report: ..."
    spot check    "fine: ..." / "move it: ..."
    drawing       "box: ymin, xmin, ymax, xmax | ..."  (0..1000)
    names         an object is named by its listed name, written exactly, or by its number "#3"
"""
import re
from dataclasses import dataclass

_MESSAGE = re.compile(r"^\W*(to manipulation(?: \(best effort\))?|to perception|to verification|to user|done|stop)\s*:\s*(.+)",
                      re.I | re.M | re.S)
_COPIED_FORM = re.compile(r"^(\W*)master\s*->\s*(?=(manipulation|perception|verification|user)\s*:)", re.I | re.M)
_NEXT_MESSAGE = re.compile(r"\n\W*(?:to \w+|done|stop)\s*:")
_VERDICT = re.compile(r"^\W*verdict\s*:\s*(.+?)\s*\|\s*(not in place|in place|cannot tell)\b", re.I | re.M)
_ACTION = re.compile(r"^\W*(move|pick(?: up)?|report)\b[ \t]*:?[ \t]*(.*)$", re.I | re.M)


@dataclass
class Message:
    to: str                    # manipulation, perception, verification, user, done, stop
    text: str
    best_effort: bool = False  # "to manipulation (best effort):" - the user insists on a tight placement
    plan: str = ""             # what the master wrote before its message line


def message(answer):
    """The master's message, or None when its answer has no message line. The conversation shows messages as
    "master -> manipulation: ..."; a model that copies that form means "to manipulation: ..."."""
    answer = _COPIED_FORM.sub(r"\1to ", answer)
    found = _MESSAGE.search(answer)
    if found is None:
        return None
    to = found[1].lower()
    return Message(to.replace("to ", "").split(" (")[0], _NEXT_MESSAGE.split(found[2])[0].strip(),
                   to.endswith("(best effort)"), answer[:found.start()].strip())


def plan_only(answer):
    """The master's answer without a trailing, empty message line (its plan on the first turn)."""
    return re.sub(r"\n\W*(to \w+|done|stop)\s*:\s*$", "", answer).strip()


@dataclass
class Action:
    verb: str                  # move, pick, report
    source: str = ""           # the object, as written
    target: str = ""           # the destination, or the thing beside the table spot (move)
    on_table: bool = False     # "table by <thing>", or "table" alone (target "": the table itself)
    text: str = ""             # the report
    complete: bool = True      # a move line has its "->"


def action(answer):
    """The manipulation worker's action line, or None."""
    found = _ACTION.search(answer)
    if found is None:
        return None
    verb, rest = found[1].lower().replace("pick up", "pick"), found[2].strip()
    if verb == "report":
        return Action(verb, text=rest)
    if verb == "pick":
        return Action(verb, rest)
    source, arrow, target = rest.partition("->")
    target = target.strip()
    if target.lower().rstrip(".") in ("table", "the table"):
        return Action(verb, source.strip(), "", True, complete=bool(arrow))
    on_table = target.lower().startswith("table by ")
    return Action(verb, source.strip(), target[len("table by "):] if on_table else target, on_table, complete=bool(arrow))


def line(answer, word):
    """What an answer says after "word:" on a line of its own, or None."""
    found = re.search(r"^\W*" + word + r"[ \t]*:[ \t]*(\S.*)$", answer, re.I | re.M)
    return found[1].strip() if found else None


def box(answer, word="box"):
    """The box written after a word in an answer, as fractions of the picture (x0, y0, x1, y1), or None."""
    found = re.search(word + r"\W*(\d+)\D+(\d+)\D+(\d+)\D+(\d+)", answer, re.I)
    if not found:
        return None
    y0, x0, y1, x1 = (min(int(v), 1000) / 1000 for v in found.groups())
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def plain(name):
    """A name for exact comparison: lower case, words only, without a leading article."""
    words = re.findall(r"[a-z0-9]+", name.lower())
    return " ".join(words[1:] if words and words[0] in ("the", "a", "an") else words)


def resolve(text, names, visible):
    """The visible object a worker named: by its "#id", or by its listed name written exactly. None when the text
    names no single visible object."""
    number = re.search(r"#(\d+)", text)
    if number:
        return int(number[1]) if int(number[1]) in visible else None
    found = [oid for oid in visible if plain(names.get(oid, "")) == plain(text)]
    return found[0] if len(found) == 1 else None


def verdicts(answer):
    """The verification worker's verdict lines: [(the object as written, "in place" | "not in place" | "cannot tell")]."""
    return [(m[1].strip(), m[2].lower()) for m in _VERDICT.finditer(answer)]


def mentioned(text, names):
    """For the study's records only (the team never acts on it): the object ids a message names, by "#id" or by a
    listed name written exactly as whole words."""
    ids = {int(n) for n in re.findall(r"#(\d+)", text)}
    flat = f" {plain(text)} "
    ids |= {oid for oid, name in names.items() if plain(name) and f" {plain(name)} " in flat}
    return sorted(ids)


def object_name(answer):
    """The perception worker's name for a new object (1 to 8 words), or None when it could not name it."""
    name = answer.strip().strip('."').lower()
    if not 1 <= len(name.split()) <= 8 or re.search(r"\b(?:cannot|can't|unable|blurred|sorry|unknown|unidentified)\b", name):
        return None
    return name
