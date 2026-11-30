"""tools/check_mixed.py's prompt-logprob scoring (score_requests, --score) and its decode-vs-prefill statistic
(compare_plp, --compare-plp) on the tiny Qwen3.5 model at tp 1 on the CPU: a free greedy run scored through the prefill
path passes the registered bars, a planted logprob shift fails the mean and p99, and a planted confident divergence fails
on its own.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os

import pytest
import torch

from tests.qwen3_5_util import hf_causal_lm
from trnrt.engine.request import SamplingParams

TOOLS = os.path.join(os.path.dirname(__file__), "..", "tools")


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def cm():
    spec = importlib.util.spec_from_file_location("check_mixed_score", os.path.join(TOOLS, "check_mixed.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runs(cm, tmp_path_factory):
    """(free run path, scored run path, the scored records) of three prompts on a fresh tiny engine."""
    from trnrt.config import EngineConfig
    from trnrt.engine.engine import LLMEngine

    d = tmp_path_factory.mktemp("cm_score")
    hf_causal_lm(seed=8).save_pretrained(str(d / "m"))
    eng = LLMEngine(
        EngineConfig(
            model_path=str(d / "m"),
            device="cpu",
            dtype=torch.float32,
            page_size=4,
            num_pages=128,
            max_num_seqs=3,
            max_model_len=128,
            max_prefill_tokens=8,
            tp=1,
        )
    )
    try:
        g = torch.Generator().manual_seed(5)
        prompts = [torch.randint(2, 128, (n,), generator=g).tolist() for n in (11, 20, 7)]
        sp = SamplingParams(max_new_tokens=10, temperature=0.0, ignore_eos=True, logprobs=2)
        free = [
            {
                "prompt_len": len(p),
                "output_ids": r.output_ids,
                "text": "",
                "logprobs": [[lp, list(map(int, i)), list(map(float, v))] for lp, i, v in r.logprobs],
            }
            for p, r in zip(prompts, eng.generate(prompts, sp), strict=True)
        ]
        scored = cm.score_requests(eng, prompts, free, frozenset({1}))
    finally:
        eng.close()
    fp, sp_ = d / "free.json", d / "scored.json"
    fp.write_text(json.dumps({"requests": free}))
    sp_.write_text(json.dumps({"forced": str(fp), "requests": scored}))
    return str(fp), str(sp_), free, scored


def test_a_free_run_scored_by_the_prefill_passes(cm, runs, capsys):
    fp, sp_, free, scored = runs
    assert [len(s["plp"]) for s in scored] == [len(f["output_ids"]) for f in free]
    assert "prompt_rows" in scored[1] and len(scored[1]["prompt_rows"]["lp"]) == 19 and "prompt_rows" not in scored[0]
    assert cm.compare_plp(fp, sp_, page=4, rungs=(4, 8, 32)) == 0
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1].endswith("PASS") and "confident 0" in out


def test_its_pool_is_compares(cm, runs, capsys):
    """The registered statistics are --compare's teacher-forced pool: --compare-plp's pooled mean and p99 equal
    --compare FREE SCORED's on the same pair."""
    import re

    fp, sp_, _, _ = runs
    got: dict = {}
    cm.compare(fp, sp_, out=got)
    capsys.readouterr()
    cm.compare_plp(fp, sp_, page=4, rungs=(4, 8, 32))
    pool = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("pool:"))
    mean, p99 = (float(x) for x in re.search(r"mean ([0-9.e-]+), p99 ([0-9.e-]+)", pool).groups())
    assert abs(mean - got["mean"]) < 5e-5 and abs(p99 - got["p99"]) < 5e-5, (pool, got)


def test_a_logprob_shift_fails_the_mean_and_p99(cm, runs, tmp_path):
    _fp, sp_, free, _ = runs
    bad = copy.deepcopy(free)
    for r in bad:
        for x in r["logprobs"][1:]:
            x[0] -= 0.05
    p = tmp_path / "shifted.json"
    p.write_text(json.dumps({"requests": bad}))
    assert cm.compare_plp(str(p), sp_, page=4, rungs=(4, 8, 32)) == 1


def test_a_confident_divergence_fails_alone(cm, runs, tmp_path, capsys):
    """Output 3 of request 0 replaced by a token the free run held confidently while the prefill's top-1 is another
    confident one: the planted run's own logprobs are left equal, so only the divergence count can fail it."""
    _fp, _sp, free, scored = runs
    bad = copy.deepcopy(free)
    x = bad[0]["logprobs"][3]
    bad[0]["output_ids"][3] = scored[0]["plp"][3][2][0] + 1  # not the prefill's top-1
    x[2] = [x[2][0], x[2][0] - 1.0]  # a confident decode margin
    s = copy.deepcopy(scored)
    s[0]["plp"][3][3] = [s[0]["plp"][3][3][0], s[0]["plp"][3][3][0] - 1.0]  # and a confident prefill one
    p, q = tmp_path / "div.json", tmp_path / "div_scored.json"
    p.write_text(json.dumps({"requests": bad}))
    q.write_text(json.dumps({"requests": s}))
    assert cm.compare_plp(str(p), str(q), page=4, rungs=(4, 8, 32)) == 1
    assert "confident 1" in capsys.readouterr().out
