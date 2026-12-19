"""Every generated token of every Gemma call: the probability the model gave the token it produced, and the entropy
(in bits) of its whole next-token distribution. Both come from the model's raw output (temperature 1), so they
describe the model, not the sampling setting.

How, at almost no cost: a forward hook on the model sees each decoding step's last-position logits
(generate() asks for only that row). Per step, on the GPU, it keeps the entropy and one log-probability row; at the
next step, whose input is the token just produced, it reads that token's probability from the kept row. The values
move to the CPU once per call, when Gemma.ask() calls finish() with the generated token ids (the last token's
probability is read there). Thinking tokens are included; they can be told apart later from the token ids.
"""
import math

import torch

LN2 = math.log(2.0)


class TokenRecorder:
    def __init__(self, model, tokenizer):
        self.tokenizer, self.sink = tokenizer, None  # sink: the request's CsvLog (set per request by run.py)
        self.handle = model.register_forward_hook(self._step, with_kwargs=True)
        self._reset()

    @classmethod
    def attach(cls, gemma):
        """Record every call of this Gemma (agent/gemma.py calls gemma.on_generated after each generate())."""
        recorder = cls(gemma.vlm.model, gemma.vlm.processor.tokenizer)
        gemma.on_generated = recorder.finish
        return recorder

    def _reset(self):
        self.entropy, self.chosen, self.prev, self.error = [], [], None, None

    def _step(self, module, args, kwargs, output):
        try:
            ids = kwargs.get("input_ids")
            logp = torch.log_softmax(output.logits[0, -1].float(), dim=-1)
            if ids is None or ids.shape[-1] != 1 or self.prev is None:
                self._reset()  # a prompt (prefill): a new call begins
            else:
                self.chosen.append(self.prev[ids[0, -1]])  # the token produced at the previous step
            self.entropy.append(-(logp.exp() * logp).nansum() / LN2)
            self.prev = logp
        except Exception as error:  # never disturb generation
            self.error = repr(error)

    def finish(self, call_id, generated):
        """Called by Gemma.ask() right after generate(), with the generated token ids (prompt excluded)."""
        try:
            ids = [int(i) for i in generated.tolist()]
            if self.prev is not None and len(self.chosen) == len(ids) - 1:
                self.chosen.append(self.prev[ids[-1]])  # the last token: no forward pass follows it
            entropy = torch.stack(self.entropy).cpu().tolist() if self.entropy else []
            chosen = torch.stack(self.chosen).exp().cpu().tolist() if self.chosen else []
            if self.error or len(entropy) != len(ids) or len(chosen) != len(ids):
                self._report(call_id, f"{self.error or ''} steps {len(entropy)}, chosen {len(chosen)}, tokens {len(ids)}")
                entropy, chosen = _pad(entropy, len(ids)), _pad(chosen, len(ids))
            tokens = self.tokenizer.convert_ids_to_tokens(ids)
            rows = [[call_id, k, ids[k], tokens[k], _r(chosen[k], 6), _r(entropy[k], 4)] for k in range(len(ids))]
            if self.sink is not None:
                self.sink.write("tokens", rows)
            return rows
        except Exception as error:
            self._report(call_id, repr(error))
        finally:
            self._reset()

    def _report(self, call_id, error):
        if self.sink is not None:
            self.sink.events("recording_error", event="tokens", call_id=call_id, error=error)


def _pad(values, n):
    return (values + [None] * n)[:n]


def _r(value, digits):
    return None if value is None else round(value, digits)
