"""Prompt logprobs on PlainDecoder models (SamplingParams.prompt_logprobs: models/plain.py PlainDecoder._scored, the
runner's scored prefill call, the engine's rows) through the real engine on the CPU, against transformers' fp32
teacher-forced logprobs of the tiny Qwen3.5 model of tests/test_qwen3_5_engine.py.

At tp=1 (full logits) and tp=2 (each rank's vocabulary shard, _score_rows), with prompts of several prefill chunks: every
prompt position from prompt_logprobs_start has the token's logprob, its rank and the top-n of the same position of
transformers' logits. A request without prompt_logprobs gives the same tokens either way.
"""

from __future__ import annotations

import pytest
import torch

from tests.qwen3_5_util import hf_causal_lm
from trnrt.engine.request import SamplingParams


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    hf = hf_causal_lm(seed=6)
    path = str(tmp_path_factory.mktemp("qwen35_plp"))
    hf.save_pretrained(path)
    return path, hf


def engine(path, tp):
    from trnrt.config import EngineConfig
    from trnrt.engine.engine import LLMEngine

    return LLMEngine(
        EngineConfig(
            model_path=path,
            device="cpu",
            dtype=torch.float32,
            page_size=4,
            num_pages=128,
            max_num_seqs=3,
            max_model_len=128,
            max_prefill_tokens=8,
            tp=tp,
        )
    )


def reference(hf, ids):
    """transformers' fp32 logprobs [L, V] of the next token at each position of ids."""
    return hf(torch.tensor([ids])).logits[0].float().log_softmax(-1)


@pytest.mark.parametrize("tp", [1, 2])
def test_prompt_logprobs_are_the_teacher_forced_ones(tiny, tp):
    path, hf = tiny
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(2, 128, (n,), generator=g).tolist() for n in (19, 6, 13)]
    starts = (1, 0, 9)
    eng = engine(path, tp)
    try:
        reqs = []
        for p, st in zip(prompts, starts, strict=True):
            sp = SamplingParams(max_new_tokens=2, ignore_eos=True, prompt_logprobs=3, prompt_logprobs_start=st)
            reqs += eng.generate([p], sp)
        plain = eng.generate(prompts, SamplingParams(max_new_tokens=2, ignore_eos=True))
    finally:
        eng.close()
    for p, st, r, r0 in zip(prompts, starts, reqs, plain, strict=True):
        assert r.output_ids == r0.output_ids  # scoring leaves the sampled tokens alone
        lp = reference(hf, p)
        assert sorted(r.prompt_logprobs) == list(range(max(1, st), len(p)))
        for q, (v, rank, top_ids, top_lps) in r.prompt_logprobs.items():
            want = lp[q - 1]
            assert abs(v - want[p[q]].item()) < 2e-3, (q, v, want[p[q]].item())
            # the rank, up to the order of near-ties (the arithmetic's to settle)
            assert int((want > want[p[q]] + 2e-3).sum()) + 1 <= rank <= int((want > want[p[q]] - 2e-3).sum()) + 1
            assert len(top_ids) == len(top_lps) == 3
            ref_vals = want.topk(3).values.tolist()
            assert all(abs(a - b) < 2e-3 for a, b in zip(top_lps, ref_vals, strict=True))
            assert all(abs(want[i].item() - v_) < 2e-3 for i, v_ in zip(top_ids, top_lps, strict=True))


def test_no_prompt_logprobs_no_scored_call(tiny):
    """A request without prompt_logprobs never takes the scored prefill graph (its key ends in "plp")."""
    path, _ = tiny
    eng = engine(path, 1)
    try:
        eng.generate([[5, 6, 7, 8, 9, 10, 11, 12, 13, 14]], SamplingParams(max_new_tokens=2, ignore_eos=True))
        keys = list(eng.runner.calls)
        assert keys and not any(k[-1] == "plp" for k in keys)
        eng.generate([[5, 6, 7, 8, 9]], SamplingParams(max_new_tokens=1, prompt_logprobs=0, prompt_logprobs_start=1))
        assert any(k[-1] == "plp" for k in eng.runner.calls)
    finally:
        eng.close()


def test_prompt_logprobs_the_prefill_would_refuse_are_refused_when_added():
    """A model other than the plain decoder (GLM-5.3-Flash's decoder raises NotImplementedError in its prefill),
    DeepSeek-V4.1-Flash (its fp32 vocabulary shards are not what models/plp.py reads: a bf16 run failed in the prefill),
    a token mask or penalties beside them (ModelRunner.prefill raises), or a count outside 0-20: refused by add_request
    (a 400), never mid-step."""
    from types import SimpleNamespace

    from trnrt.engine import engine as E
    from trnrt.models.decoder import DecoderForCausalLM
    from trnrt.models.dsv41_engine import DeepseekV41ForCausalLM
    from trnrt.models.plain import PlainDecoder

    eng = E.LLMEngine.__new__(E.LLMEngine)
    eng.cfg = SimpleNamespace(structured_outputs=True, penalties=True)
    for cls in (DecoderForCausalLM, DeepseekV41ForCausalLM):
        eng.model = cls.__new__(cls)
        with pytest.raises(ValueError, match=f"Qwen3.8-27B's and GLM-5.3's models, not by {cls.__name__}"):
            eng.add_request([1, 2, 3], SamplingParams(prompt_logprobs=1))
    eng.model = PlainDecoder.__new__(PlainDecoder)
    for sp in (
        SamplingParams(prompt_logprobs=1, min_tokens=2),
        SamplingParams(prompt_logprobs=1, presence_penalty=0.5),
    ):
        with pytest.raises(ValueError, match="beside a token mask"):
            eng.add_request([1, 2, 3], sp)
    for n in (-1, 21, 1.5, True):
        with pytest.raises(ValueError, match="must be 0 to 20"):
            eng.add_request([1, 2, 3], SamplingParams(prompt_logprobs=n))
    for n in (0, 20):
        eng._check_prompt_logprobs(SamplingParams(prompt_logprobs=n))  # the plain decoder alone passes
