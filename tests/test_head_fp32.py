"""kernels/head_fp32.py, the fp32-output vocabulary head (models/plain.py PlainDecoder._head, TRNRT_FP32_HEAD=1).

- emulate is h.float() @ w.float().T; a planted near-tie two logits apart by less than a bf16 step: the bf16 head
  (F.linear on bf16, today's form) ties them exactly, the fp32 form keeps them apart.
- _head with head_t set runs _head_fp32 (plain and vocab-parallel forms), whose result is the kernel's fp32 shard; without
  head_t, _head is today's form. load() lays out head_t only with the knob set and off the CPU.
- In the NKI simulator (needs_nki): the kernel against emulate, at grid 1 and split over the two programs of an LNC 2
  core, at a ragged vocabulary width (a partial last chunk) and an even one.
The kernel has not been run on a device.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn.functional as F

from trnrt.kernels import head_fp32 as hf
from trnrt.models import plain

needs_nki = pytest.mark.skipif(importlib.util.find_spec("nki") is None, reason="needs the NKI package (Neuron venv)")


def test_fp32_keeps_a_near_tie_apart_that_bf16_collapses():
    """Two vocabulary rows whose logits differ by 2^-5 at ~20 (a bf16 step there is 0.125): bf16 output ties them."""
    H = 256
    h = torch.zeros(1, H, dtype=torch.bfloat16)
    h[0, 0], h[0, 1] = 16.0, 1.0
    w = torch.zeros(2, H, dtype=torch.bfloat16)
    w[0, 0], w[1, 0] = 1.25, 1.25
    w[1, 1] = 2.0**-5  # logit 1: 20 + 1/32
    bf = F.linear(h, w).float()
    fp = hf.emulate(h, w)
    assert bf[0, 0] == bf[0, 1]  # the bf16 head: an exact tie
    assert fp[0, 1] - fp[0, 0] == 2.0**-5  # fp32 keeps the products' exact sum


def test_takes_whole_tiles_on_the_device():
    dev = torch.device("meta")
    assert hf.takes(dev, 8, 5120) and hf.takes(dev, 1, 6144) and hf.takes(dev, 128, 4096)
    assert not hf.takes(torch.device("cpu"), 8, 5120)
    assert not hf.takes(dev, 8, 5000) and not hf.takes(dev, 129, 5120)


def tiny_model(V=40, H=128, seed=0):
    """A one-layer Qwen3.5 PlainDecoder with its embedding / head filled (tests/qwen3_5_util), vocab V, hidden H."""
    from tests import qwen3_5_util as U

    cfg = U.text_config(layer_types=["linear_attention"], vocab_size=V, hidden_size=H)
    model, _ = U.one_layer_model(cfg)
    g = torch.Generator().manual_seed(seed)
    model.embed.data.copy_(torch.randn(model.embed.shape, generator=g))
    if model.lm_head is not None:
        model.lm_head.data.copy_(torch.randn(model.lm_head.shape, generator=g))
    return model


def test_head_runs_the_fp32_form_with_head_t(monkeypatch):
    model = tiny_model()
    model.to(torch.bfloat16)
    w = model.embed if model.lm_head is None else model.lm_head
    h = torch.randn(3, w.shape[1]).bfloat16()
    calls = []

    def stand_in(h_, w_t):
        calls.append((tuple(h_.shape), tuple(w_t.shape)))
        return hf.emulate(h_, w_t.t())

    bf16 = model._head(h)  # no head_t: today's form
    model.register_buffer("head_t", w.data.t().contiguous(), persistent=False)
    monkeypatch.setattr(hf, "takes", lambda *a: True)
    monkeypatch.setattr(hf, "logits", stand_in)
    fp = model._head(h)
    assert calls == [((3, w.shape[1]), (w.shape[1], w.shape[0]))]
    want = hf.emulate(
        h, model.head_t.t()
    )  # the stand-in's arithmetic (fp32 BLAS order depends on the operand's layout)
    assert fp.dtype == torch.float32 and torch.equal(fp, want)
    assert torch.equal(bf16, F.linear(h, w).float()) and not torch.equal(bf16, fp)
    # vocab-parallel at one rank: the one-hot placement and the sum keep the fp32 values
    monkeypatch.setattr(model, "vocab_parallel", True)
    monkeypatch.setattr(model, "_all_reduce", lambda x: x)
    assert torch.equal(model._head(h), want[:, : model.cfg.vocab_size])


def test_load_lays_out_head_t_only_with_the_knob_and_off_the_cpu(monkeypatch, tmp_path):
    from tests import qwen3_5_util as U
    from trnrt.models.config import ModelConfig
    from trnrt.models.loader import load_model

    hf_model = U.hf_causal_lm(seed=1)
    hf_model.save_pretrained(str(tmp_path))
    cfg = ModelConfig.from_pretrained(str(tmp_path))
    for knob in (False, True):
        monkeypatch.setattr(plain, "FP32_HEAD", knob)
        m = load_model(str(tmp_path), cfg, torch.float32, torch.device("cpu"), 256)
        assert getattr(m, "head_t", None) is None  # the CPU keeps today's head either way
    # off the CPU (the meta device stands in for a NeuronCore): head_t only with the knob, the head transposed
    for knob in (False, True):
        monkeypatch.setattr(plain, "FP32_HEAD", knob)
        m = load_model(str(tmp_path), cfg, torch.bfloat16, torch.device("meta"), 256)
        head_t = getattr(m, "head_t", None)
        if not knob:
            assert head_t is None
            continue
        assert head_t.shape == (cfg.hidden_size, m.vocab_rows) and head_t.dtype == torch.bfloat16


@needs_nki
@pytest.mark.parametrize(
    ("grid", "T", "H", "V"), [(1, 1, 256, 1100), (2, 1, 256, 1100), (2, 8, 512, 2048), (1, 4, 384, 600)]
)
def test_nki_simulator_matches_emulation(monkeypatch, grid, T, H, V):
    import nki

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    g = torch.Generator().manual_seed(T + H + V + grid)
    h = torch.randn(T, H, generator=g).bfloat16()
    w = (torch.randn(V, H, generator=g) * 0.05).bfloat16()
    want = hf.emulate(h, w)
    kern = hf.head_fp32_kernel if grid == 1 else hf.head_fp32_kernel[2]
    extra = {} if grid == 1 else {"spl": 1}
    got = torch.as_tensor(nki.simulate(kern)(h=h, w_t=w.t().contiguous(), rev=hf.REV, **extra)).float()
    assert got.shape == (T, V)
    assert (got - want).abs().max().item() / want.abs().max().item() < 1e-5
