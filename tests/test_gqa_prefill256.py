"""kernels/gqa_prefill256.py, the head_dim-256 prefill attention route (models/gqa.py, TRNRT_QWEN_ATTN256_PREFILL=1).

- The wrapper's operands (prepare: the block-aligned shift, the page table in 128-token blocks, the null-block tail) fed
  to a torch model of attention_segmented_cte's contract (reference) give the route's result (emulate), at aligned and
  unaligned chunk starts, every prior block-aligned; emulate equals the torch chunk form's bias arithmetic
  (models/gqa.py). Plants: q scaled before the route (which scales it once itself) and the page table unexpanded must move
  the result; no shift (an unaligned prior) must be refused by the kernel's precondition.
- The route: off by default and on the CPU; with it on, models/gqa.py hands the kernel q after RoPE and unscaled, applies
  the output gate after, and models/qwen3_5.py replaces the [C, L] bias by a placeholder.
- In the NKI simulator (needs_nki): the kernel against reference.
The kernel has not been run on a device.
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest
import torch

from trnrt.kernels import gqa_prefill256 as gp
from trnrt.models import gqa

needs_nki = pytest.mark.skipif(importlib.util.find_spec("nki") is None, reason="needs the NKI package (Neuron venv)")
TOL = 1e-5  # fp32 max abs: two softmax orders of the same scores


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


def case(start, C=256, H=3, D=32, ps=256, pages=24, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    N = pages * ps
    k_cache = torch.randn(N, 1, D, generator=g).to(dtype)
    v_cache = torch.randn(N, 1, D, generator=g).to(dtype)
    P = -(-(start + C) // ps)
    table = torch.randperm(pages - 1, generator=g)[:P] + 1  # page 0 is the null page
    q = torch.randn(C, H, D, generator=g).to(dtype)
    return q, k_cache, v_cache, table, torch.tensor([start]), ps


def through_reference(q, k_cache, v_cache, table, start, ps, scale, prep=gp.prepare):
    _C, H, D = q.shape
    qp, tbl, prior, take = prep(q, table, start, ps, scale)
    nb = k_cache.shape[0] // gp.BLOCK
    o = gp.reference(qp, k_cache.reshape(nb, 1, gp.BLOCK, D), v_cache.reshape(nb, 1, gp.BLOCK, D), tbl, prior, H)
    return o.permute(1, 0, 2).index_select(0, take)


@pytest.mark.parametrize("start", [0, 256, 300, 127, 1000, 4096 + 5])
def test_the_kernels_operands_give_the_routes_result(start):
    q, kc, vc, table, st, ps = case(start)
    scale = q.shape[-1] ** -0.5
    want = gp.emulate(q, kc, vc, table, st, ps, scale)
    got = through_reference(q, kc, vc, table, st, ps, scale)
    assert (got - want).abs().max().item() < TOL


def test_emulate_is_the_torch_chunk_forms_arithmetic():
    """models/gqa.py's chunk form with its bias (0 / -1e30 over j <= position), one KV head, at an unaligned start."""
    q, kc, vc, table, st, ps = case(300, C=128)
    C, H, D = q.shape
    scale = D**-0.5
    L = table.shape[0] * ps
    tok = (table.unsqueeze(-1) * ps + torch.arange(ps)).reshape(-1)
    k, v = kc[tok], vc[tok]  # [L, 1, D]
    pos = 300 + torch.arange(C)
    bias = torch.where(torch.arange(L).unsqueeze(0) <= pos.unsqueeze(1), 0.0, -1e30).view(1, 1, C, L)
    s = torch.einsum("chgd,lhd->hgcl", q.view(C, 1, H, D), k).float() * scale + bias
    o = torch.einsum("hgcl,lhd->chgd", torch.softmax(s, dim=-1).to(q.dtype), v).reshape(C, H, D)
    assert (gp.emulate(q, kc, vc, table, st, ps, scale) - o).abs().max().item() < TOL


def test_three_plants_fail():
    q, kc, vc, table, st, ps = case(300)
    scale = q.shape[-1] ** -0.5
    want = gp.emulate(q, kc, vc, table, st, ps, scale)

    def no_shift(q_, table_, start_, ps_, scale_):  # the kernel run from the chunk's own (unaligned) start
        qp, tbl, _prior, take = gp.prepare(q_, table_, start_ - start_ % gp.BLOCK, ps_, scale_)
        return qp, tbl, start_.to(torch.int32).view(1, 1), take

    def unexpanded(q_, table_, start_, ps_, scale_):  # pages handed to the kernel as if they were blocks
        qp, tbl, prior, take = gp.prepare(q_, table_, start_, ps_, scale_)
        n = tbl.shape[1]
        flat = torch.cat([table_, torch.zeros(n, dtype=table_.dtype)])[:n]
        return qp, flat.to(torch.int32).unsqueeze(0), prior, take

    plants = {
        "q scaled twice": through_reference(q * scale, kc, vc, table, st, ps, scale),
        "page table unexpanded": through_reference(q, kc, vc, table, st, ps, scale, prep=unexpanded),
    }
    for name, got in plants.items():
        assert (got - want).abs().max().item() > 100 * TOL, name
    with pytest.raises(ValueError, match="not a multiple of the block size"):  # the kernel's precondition
        through_reference(q, kc, vc, table, st, ps, scale, prep=no_shift)


@pytest.mark.parametrize("start", range(0, 1024, 37))
def test_every_prepared_prior_is_block_aligned(start):
    q, _kc, _vc, table, st, ps = case(start, D=8)
    _, tbl, prior, take = gp.prepare(q, table, st, ps, 1.0)
    p, r = int(prior), int(take[0])
    assert p % gp.BLOCK == 0 and p + r == start and 0 <= r < gp.BLOCK
    assert -(-(p + q.shape[0] + gp.BLOCK) // gp.BLOCK) <= tbl.shape[1]  # the shifted window stays inside the table


def test_takes_the_qwen_tp8_chunk_on_the_device_only():
    dev, cpu = torch.device("meta"), torch.device("cpu")
    assert gp.takes(dev, 256, 1, 256, 4096) and gp.takes(dev, 256, 1, 256, 512)
    assert not gp.takes(cpu, 256, 1, 256, 4096)
    assert not gp.takes(dev, 128, 1, 256, 4096)  # another head dim keeps the torch form
    assert not gp.takes(dev, 256, 2, 256, 4096)  # two KV heads a rank: the cache is not the kernel's layout
    assert not gp.takes(dev, 256, 1, 64, 4096) and not gp.takes(dev, 256, 1, 256, 300)


def test_the_route_is_off_by_default(monkeypatch):
    class M:
        fp8_max, page_size, dtype = None, 256, torch.bfloat16

    class L:
        spec, nkv = type("S", (), {"head_dim": 256})(), 1

    monkeypatch.delenv("TRNRT_QWEN_ATTN256_PREFILL", raising=False)
    monkeypatch.setenv("TRNRT_QWEN_ATTN256_DECODE", "1")  # the other route's knob does not open this one
    try:
        assert importlib.reload(gqa).ATTN256_PREFILL is False
        assert gqa.prefill256_takes(M(), L(), torch.device("meta"), 4096) is False
        monkeypatch.setenv("TRNRT_QWEN_ATTN256_PREFILL", "1")
        assert importlib.reload(gqa).ATTN256_PREFILL is True
        assert gqa.prefill256_takes(M(), L(), torch.device("meta"), 4096) is True
        assert gqa.prefill256_takes(M(), L(), torch.device("cpu"), 4096) is False
        M.dtype = torch.float32
        assert gqa.prefill256_takes(M(), L(), torch.device("meta"), 4096) is False  # a float32 cache: the torch form
        M.dtype, M.fp8_max = torch.bfloat16, 448.0
        assert gqa.prefill256_takes(M(), L(), torch.device("meta"), 4096) is False  # an fp8 cache keeps the torch form
    finally:
        monkeypatch.undo()
        importlib.reload(gqa)


def test_the_chunk_form_runs_the_route_and_qwen_drops_the_bias(monkeypatch):
    """A one-layer Qwen3.5 attention layer (TINY: 4 q heads over 2 KV heads; tp 2 gives one KV head a rank): with the
    route taken, gqa.attend hands gqa_prefill256.attend q after RoPE and unscaled with the layer's caches, the table and
    the chunk's start, and gates the result; the stand-in computes emulate, so the output equals the torch form's. And
    _attn_inputs gives a placeholder for the bias only when the route takes the chunk."""
    from tests import qwen3_5_util as U

    hf_cfg = U.text_config(layer_types=["full_attention"])
    model, layer = U.one_layer_model(hf_cfg, tp=2, rank=0)
    U.randomize(layer, seed=5)
    assert layer.nkv == 1
    ps, pages, C, start = 4, 32, 8, 6
    ((kshape, vshape),) = model.kv_shapes()
    model.bind_kv_cache([torch.zeros(pages * ps, *kshape)], [torch.zeros(pages * ps, *vshape)], ps)
    g = torch.Generator().manual_seed(6)
    layer.k_cache.copy_(torch.randn(layer.k_cache.shape, generator=g))
    layer.v_cache.copy_(torch.randn(layer.v_cache.shape, generator=g))
    k0, v0 = layer.k_cache.clone(), layer.v_cache.clone()
    x = torch.randn(C, hf_cfg.hidden_size, generator=g)
    table = torch.arange(1, -(-(start + C) // ps) + 1)
    positions = start + torch.arange(C)
    slot = table[positions // ps] * ps + positions % ps
    calls = []

    def stand_in(q, kc, vc, table_, st, ps_, scale):
        calls.append((tuple(q.shape), kc is layer.k_cache, int(st[0]), ps_, scale))
        return gp.emulate(q, kc, vc, table_, st, ps_, scale)

    L = table.shape[0] * ps
    vis = torch.arange(L).unsqueeze(0) <= positions.unsqueeze(1)
    out = {}
    for route in ("kernel", "torch"):
        with monkeypatch.context() as mp:
            if route == "kernel":
                mp.setattr(gqa, "prefill256_takes", lambda *a: True)
                mp.setattr(gp, "attend", stand_in)
            layer.k_cache.copy_(k0)
            layer.v_cache.copy_(v0)
            ((bias, tbl),) = model._attn_inputs(vis, table, (1, 1, C)).values()
            out[route] = (gqa.attend(model, layer, x, positions, slot, tbl, bias), bias.shape)
    scale = layer.spec.head_dim**-0.5
    assert calls == [((C, 2, layer.spec.head_dim), True, start, ps, scale)]
    assert out["kernel"][1] == (1, 1, 1, 1) and out["torch"][1] == (1, 1, C, L)
    assert (out["kernel"][0] - out["torch"][0]).abs().max().item() < 1e-4


@needs_nki
@pytest.mark.parametrize("start", [0, 256, 300])
def test_nki_simulator_matches_reference(monkeypatch, start):
    """The kernel itself in the simulator at grid 1: H 3, D 256, C 256 (so S = C + BLOCK = 384 rows), bf16, q scaled by
    prepare and the kernel's scale 1.0 (it refuses another once a chunk has prior tokens)."""
    import nki

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    q, kc, vc, table, st, ps = case(start, C=256, D=256, pages=8, seed=start, dtype=torch.bfloat16)
    H, D = q.shape[1], q.shape[2]
    scale = D**-0.5
    qp, tbl, prior, take = gp.prepare(q, table, st, ps, scale)
    nb = kc.shape[0] // gp.BLOCK
    kb, vb = kc.reshape(nb, 1, gp.BLOCK, D), vc.reshape(nb, 1, gp.BLOCK, D)
    want = gp.reference(qp, kb, vb, tbl, prior, H).float()
    got = nki.simulate(gp.gqa_prefill256_kernel)(
        q=qp,
        k_cache=kb,
        v_cache=vb,
        block_tables=tbl,
        prior_tokens=prior,
        block_size=gp.BLOCK,
        prior_seg_size=gp.SEGMENT,
        scale=1.0,
        num_q_heads=H,
        rev=gp.REV,
    )
    got = torch.as_tensor(got).float().reshape(want.shape)
    rows = take  # only the chunk's rows are defined by the contract
    err = (got[:, rows] - want[:, rows]).abs().max().item()
    assert err < 2e-2, err  # bf16 inputs and output
