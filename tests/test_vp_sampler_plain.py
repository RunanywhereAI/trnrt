"""models/plain.py's vocabulary-parallel sampler (PlainDecoder._sample_vp, TRNRT_VP_SAMPLER=1) through the real engine at
tp=2 on the CPU (the tiny Qwen3.5 model of tests/test_qwen3_5_engine.py; the engine's head is vocab-parallel).

With the knob, each rank samples from its own shard's candidates (sampler.sample_candidates, whose agreement with
sampler.sample is tests/test_sampler.py's); here, end to end: greedy and seeded top-k / top-p sampling give the same tokens
and the same top-2 ids as the full-vocabulary sampler, the logprobs within a few fp32 ulps. The knob is off by default.
"""

from __future__ import annotations

import pytest
import torch

from tests.qwen3_5_util import hf_causal_lm
from trnrt.engine.request import SamplingParams
from trnrt.models import plain


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    hf = hf_causal_lm(seed=4)
    path = str(tmp_path_factory.mktemp("qwen35_vp"))
    hf.save_pretrained(path)
    return path


def run(path, sp, knob: bool, monkeypatch):
    """Greedy or sampled generation at tp=2 with the knob set (in this process and, through the environment, in the
    spawned rank) or not."""
    from trnrt.config import EngineConfig
    from trnrt.engine.engine import LLMEngine

    monkeypatch.setenv("TRNRT_VP_SAMPLER", "1" if knob else "0")
    monkeypatch.setattr(plain, "VP_SAMPLER", knob)
    calls = []
    real = plain.PlainDecoder._sample_vp

    def spy(self, *a):
        calls.append(1)
        return real(self, *a)

    monkeypatch.setattr(plain.PlainDecoder, "_sample_vp", spy)
    eng = LLMEngine(
        EngineConfig(
            model_path=path,
            device="cpu",
            dtype=torch.float32,
            page_size=4,
            num_pages=128,
            max_num_seqs=3,
            max_model_len=128,
            max_prefill_tokens=8,
            tp=2,
        )
    )
    try:
        g = torch.Generator().manual_seed(2)
        ps = [torch.randint(2, 128, (n,), generator=g).tolist() for n in (5, 17, 11)]
        out = [(r.output_ids, r.logprobs) for r in eng.generate(ps, sp)]
    finally:
        eng.close()
    return out, bool(calls)


@pytest.mark.parametrize(
    "sp",
    [
        SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True, logprobs=2),
        SamplingParams(temperature=0.8, top_k=20, top_p=0.9, seed=1234, max_new_tokens=8, ignore_eos=True, logprobs=2),
    ],
    ids=["greedy", "top-k-top-p"],
)
def test_the_shard_sampler_samples_as_the_full_vocabulary(tiny, sp, monkeypatch):
    with monkeypatch.context() as mp:
        off, used_off = run(tiny, sp, False, mp)
    with monkeypatch.context() as mp:
        on, used_on = run(tiny, sp, True, mp)
    assert used_on and not used_off  # the knob routes rank 0's sampling through _sample_vp, and only the knob does
    for (ids_a, lp_a), (ids_b, lp_b) in zip(off, on, strict=True):
        assert ids_a == ids_b
        for (t_a, top_a, v_a), (t_b, top_b, v_b) in zip(lp_a, lp_b, strict=True):
            assert list(map(int, top_a)) == list(map(int, top_b))
            assert abs(t_a - t_b) < 1e-5 and max(abs(x - y) for x, y in zip(v_a, v_b)) < 1e-5


def test_the_knob_is_off_by_default():
    """In a fresh interpreter (reloading models/plain.py here would replace PlainDecoder under the families' subclasses)."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "TRNRT_VP_SAMPLER"}
    code = "import trnrt.models.plain as p; print(p.VP_SAMPLER)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
