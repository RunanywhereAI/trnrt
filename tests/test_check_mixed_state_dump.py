"""tools/check_mixed.py's TRNRT_DUMP_STATE hook on the CPU engine at tp=2 (gloo ranks), the tiny Qwen3.5 model of
tests/test_qwen3_5_engine.py (3 Gated DeltaNet layers; 2 key / 4 value heads, so 2 value heads a rank).

- Every rank writes each finished request's state row, its own heads (rank 0's and rank 1's recurrent states differ), in
  the pools' shapes; rank 0's file equals its live pool row.
- index.json pairs the dump by canonical request index; two identical runs compare at 0, and a planted change in one
  rank's recurrent state shows in --compare-state.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest
import torch

from tests.qwen3_5_util import hf_causal_lm
from trnrt.engine.request import SamplingParams

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    hf = hf_causal_lm(seed=3)
    path = str(tmp_path_factory.mktemp("qwen35_dump"))
    hf.save_pretrained(path)
    return path


@pytest.fixture
def cm(monkeypatch):
    """tools/check_mixed.py as the module `check_mixed`, importable by the spawned ranks (they unpickle _dump_worker by
    module name; spawn hands them this process's sys.path). The engine's worker entry point is restored afterwards."""
    from trnrt.engine import tp

    monkeypatch.syspath_prepend(TOOLS)
    monkeypatch.setattr(tp, "worker_main", tp.worker_main)
    spec = importlib.util.spec_from_file_location("check_mixed", os.path.join(TOOLS, "check_mixed.py"))
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_mixed", mod)
    spec.loader.exec_module(mod)
    return mod


def engine(path, **kw):
    from trnrt.config import EngineConfig
    from trnrt.engine.engine import LLMEngine

    base = {
        "model_path": path,
        "device": "cpu",
        "dtype": torch.float32,
        "page_size": 4,
        "num_pages": 128,
        "max_num_seqs": 3,
        "max_model_len": 128,
        "max_prefill_tokens": 8,
    }
    base.update(kw)
    return LLMEngine(EngineConfig(**base))


def run(cm, path, d):
    """Three prompts at once (3 seats: none waits), every request's row dumped when it finishes."""
    dump = cm.StateDump(d, cap=8)
    dump.install()
    eng = engine(path, tp=2)
    try:
        g = torch.Generator().manual_seed(1)
        ps = [torch.randint(2, 128, (n,), generator=g).tolist() for n in (5, 17, 11)]
        sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
        reqs = [eng.add_request(p, sp) for p in ps]
        live, rank0 = list(reqs), {}
        while live:
            dump.track(eng, live)
            eng.step()
            for r in live:
                if r.finish_time is not None:
                    dump.finished(eng, reqs.index(r), r)
                    rank0[reqs.index(r)] = [p[dump.rows[r.rid]].clone() for p in eng.runner.state.rec]
            live = [r for r in live if r.finish_time is None]
        dump.close(eng.cfg.tp)
        return rank0
    finally:
        eng.close()


def test_every_rank_dumps_its_own_heads_paired_by_request(cm, tiny, tmp_path, capsys):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    live0 = run(cm, tiny, a)
    run(cm, tiny, b)
    with open(os.path.join(a, "index.json")) as f:
        idx = json.load(f)
    assert idx["world"] == 2 and sorted(idx["requests"]) == ["req0000", "req0001", "req0002"]
    assert [idx["requests"][t]["index"] for t in sorted(idx["requests"])] == [0, 1, 2]
    for t, e in idx["requests"].items():
        r0, r1 = (torch.load(os.path.join(a, f"{t}.rank{k}.pt")) for k in (0, 1))
        assert len(r0["rec"]) == len(r1["rec"]) == len(r0["conv"]) == len(r1["conv"]) == 3  # 3 Gated DeltaNet layers
        assert all(x.shape == (2, 16, 24) and x.dtype == torch.float32 for x in r0["rec"] + r1["rec"])
        assert all(torch.equal(x, y) for x, y in zip(r0["rec"], live0[e["index"]], strict=True))  # rank 0's live row
        assert not torch.equal(r0["rec"][0], r1["rec"][0])  # rank 1 wrote its own heads, not rank 0's
        assert r0["rec"][0].abs().max() > 0  # a real state, not an untouched row
    assert cm.compare_state(a, b) == 0
    assert "rec 0.000e+00, conv 0.000e+00" in capsys.readouterr().out  # two identical CPU runs
    f = os.path.join(b, "req0001.rank1.pt")
    t = torch.load(f)
    t["rec"][2][1, 3, 5] += 1e-3 * t["rec"][2].abs().max()  # the plant: one value of rank 1's last layer
    torch.save(t, f)
    assert cm.compare_state(a, b) == 0
    out = capsys.readouterr().out
    assert "rec 0.000e+00," not in out and "req0001 (request 1): rec 1." in out
    with open(os.path.join(b, "index.json")) as f:
        other = json.load(f)
    for key, value in (("prompt_len", 1), ("prompt_sha256", "0" * 16)):  # other prompts, of another length or not
        bad = json.loads(json.dumps(other))
        bad["requests"]["req0002"][key] = bad["requests"]["req0002"][key] + value if key == "prompt_len" else value
        with open(os.path.join(b, "index.json"), "w") as f:
            json.dump(bad, f)
        assert cm.compare_state(a, b) == 2
        assert "req0002" in capsys.readouterr().out
