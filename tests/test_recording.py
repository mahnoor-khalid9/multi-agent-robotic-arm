"""Passive recording: the CSV tee and the token recorder (a tiny fake model instead of Gemma)."""
import csv
from types import SimpleNamespace

import torch

from recording.csv_log import CsvLog
from recording.tokens import TokenRecorder
from team import master
from team.prompts import MASTER_NEXT_TURN


class Events:
    def __init__(self):
        self.rows, self.closed, self.t0 = [], False, 0.0

    def __call__(self, kind, **fields):
        self.rows.append((kind, fields))

    def close(self):
        self.closed = True


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def test_csv_tee_writes_tables_and_still_logs_every_event(tmp_path):
    events = Events()
    log = CsvLog(events, tmp_path)
    log("prompt", name="manipulation.action", text="...")
    log("model_output", call_id=7, answer="move: #3 -> #2\nwhy: asked", input_tokens=2000, generated_tokens=20,
        thinking_tokens=0, seconds=6.25, generation_s=6.0, temperature=0.3, budget_exhausted=False)
    log("outcome", action="move", ok=False, result="blocked", reason="lower: contact", object_id=3, target_id=2,
        on_table=False, state={"held_id": 3, "at_home": False, "under_id": 2, "drop_mm": 53.2})
    log("say", who="robot -> manipulation", text="not done")
    log("truth_start", objects={"milk": {"position": [0.1, 0.2, 0.3], "quat_wxyz": [1, 0, 0, 0]}})
    log("images_saved")  # no table: only events.jsonl
    log.close()
    assert [k for k, _ in events.rows] == ["prompt", "model_output", "outcome", "say", "truth_start", "images_saved"]
    assert events.closed
    call = read(tmp_path / "calls.csv")[0]
    assert (call["call_id"], call["prompt"], call["role"], call["answer"]) == ("7", "manipulation.action", "manipulation",
                                                                              "move: #3 -> #2\nwhy: asked")
    action = read(tmp_path / "actions.csv")[0]
    assert (action["result"], action["held_id"], action["drop_mm"]) == ("blocked", "3", "53.2")
    assert read(tmp_path / "truth.csv")[0]["when"] == "start"
    assert read(tmp_path / "messages.csv")[0]["who"] == "robot -> manipulation"


def test_a_recording_error_does_not_stop_the_mission(tmp_path):
    events = Events()
    log = CsvLog(events, tmp_path)
    log("truth", objects={"milk": {"position": "broken"}})  # malformed: no row, but the event is kept
    assert events.rows[0][0] == "truth" and events.rows[1][0] == "recording_error"


class FakeModel(torch.nn.Module):
    """Logits depend on the last input token, like a language model's last position."""

    def __init__(self, vocab=11):
        super().__init__()
        self.table = torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(0)) * 3

    def forward(self, input_ids=None, **kwargs):
        return SimpleNamespace(logits=self.table[input_ids[:, -1]][:, None, :])


def test_token_probabilities_and_entropy_match_a_direct_softmax():
    model = FakeModel()
    tokenizer = SimpleNamespace(convert_ids_to_tokens=lambda ids: [f"t{i}" for i in ids])
    recorder = TokenRecorder(model, tokenizer)
    prompt, produced = torch.tensor([[1, 4, 2, 9]]), [5, 0, 7, 3]
    model(input_ids=prompt)  # prefill
    for token in produced[:-1]:  # each decoding step's input is the token just produced
        model(input_ids=torch.tensor([[token]]))
    rows = recorder.finish(12, torch.tensor(produced))
    inputs = [prompt[0, -1].item()] + produced[:-1]
    for step, (row, last) in enumerate(zip(rows, inputs)):
        logp = torch.log_softmax(model.table[last], -1)
        assert row[:4] == [12, step, produced[step], f"t{produced[step]}"]
        assert abs(row[4] - logp[produced[step]].exp().item()) < 1e-5
        assert abs(row[5] - (-(logp.exp() * logp).sum() / torch.log(torch.tensor(2.0))).item()) < 1e-3
    assert recorder.entropy == [] and recorder.prev is None  # ready for the next call


def test_each_call_records_its_prompt_name(make_team):
    team, names = make_team(["to manipulation: Put the jell-o mix box on the red cheez-it box."]), []
    team.gemma.log = lambda kind, **fields: names.append(fields.get("name")) if kind == "prompt" else None
    master.next_message(team, think=False)
    team.ask(MASTER_NEXT_TURN, [], name="master.next_turn")
    assert names == ["master.first_turn", "master.next_turn"]
