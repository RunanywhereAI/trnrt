"""SamplingParams keeps its fields' positions: a caller that passes them positionally (it is a public dataclass) gets the
same meaning in every release. New fields go after the last one."""

import dataclasses

from trnrt.engine.request import SamplingParams

# release 0.3.0's order
RELEASED = [
    "max_new_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "logprobs",
    "stop",
    "stop_token_ids",
    "ignore_eos",
    "seed",
    "thinking_token_budget",
    "grammar",
    "min_tokens",
]


def test_released_fields_keep_their_positions():
    names = [f.name for f in dataclasses.fields(SamplingParams)]
    assert names[: len(RELEASED)] == RELEASED
    assert names[len(RELEASED) :] == ["prompt_logprobs", "prompt_logprobs_start"]


def test_stop_passed_by_position_is_a_stop():
    p = SamplingParams(16, 0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, None, ("END",))
    assert p.stop == ("END",)
    assert p.prompt_logprobs is None
