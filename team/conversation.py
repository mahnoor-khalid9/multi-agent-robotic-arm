"""The conversation everyone reads, and the robot's record of the current request.

Every line is "speaker -> addressee: text". The record keeps what the robot reported in this request (its Outcomes
and the measured placement checks), so the prompts can show the robot's own evidence next to the talk. Earlier
requests are kept as short, labelled summaries: context, never authority for new motion.
"""
from collections import deque


class Conversation:
    def __init__(self, say):
        self.say = say
        self.request, self.lines = "", []
        self.outcomes, self.facts = [], []          # this request: Outcome objects, and the record's lines
        self.earlier = deque(maxlen=4)              # (request, its last record lines)

    def begin(self, request):
        if self.request:
            self.earlier.append((self.request, self.facts[-4:]))
        self.request, self.lines, self.outcomes, self.facts = request, [], [], []

    def note(self, speaker, to, text, started=None):
        """One line of the conversation: kept for every later prompt, and logged."""
        self.lines.append(f"{speaker} -> {to}: {text}")
        self.say(f"{speaker} -> {to}", text, started)

    def record(self, outcome, names):
        self.outcomes.append(outcome)
        self.facts.append(outcome.text(names))

    def record_check(self, text):
        self.facts.append(text)

    def last_outcome_for(self, object_id):
        return next((o for o in reversed(self.outcomes) if o.object_id == object_id), None)

    def placed(self):
        """(object, support) for every object the robot put down in this request (support None: the table)."""
        return [(o.object_id, None if o.on_table else o.target_id) for o in self.outcomes
                if o.ok and o.action == "move"]

    def talk(self, users_only=False):
        return "\n".join(t for t in self.lines if not users_only or t.startswith("user -> master"))

    def render(self):
        """The robot record for the prompts' <ROBOT RECORD> block."""
        lines = [f'This request: "{self.request}"', "What the robot did so far in this request (measured, not claims):"]
        lines += [f"- {fact}" for fact in self.facts] or ["- nothing yet"]
        if self.earlier:
            lines.append("Earlier requests (context only; they do not authorize motion now):")
            for request, facts in self.earlier:
                lines.append(f'- "{request}": ' + (" | ".join(facts) if facts else "the robot did nothing"))
        return "\n".join(lines)
