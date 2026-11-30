"""kernels/gqa_decode256.py, the head_dim-256 decode attention route (models/gqa.py, TRNRT_QWEN_ATTN256_DECODE=1).

- emulate (fp32) is models/gqa.py's decode arithmetic with its bias.
- Semantics (needs_nkilib): nkilib's own torch reference of attention_tkg (attention_tkg_torch_ref, use_pos_id, block KV)
  on the wrapper's operands (prepare, the d-tiled q / k layout) gives the route's result: the current token, already in
  the cache at pos, counted once. Plants must move the result: the prior including pos (the current token counted
  twice), q scaled twice, two rows' page tables swapped.
- In the NKI simulator (needs_nki): the kernel against emulate.
The kernel has not been run on a device.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

from trnrt.kernels import gqa_decode256 as gd

needs_nki = pytest.mark.skipif(importlib.util.find_spec("nki") is None, reason="needs the NKI package (Neuron venv)")
needs_nkilib = pytest.mark.skipif(importlib.util.find_spec("nkilib") is None, reason="needs nkilib (the Neuron compiler)")
D = gd.D


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


def case(B=3, H=3, ps=256, pages=12, P=4, seed=0, dtype=torch.float32):
    """B rows, each with P pages of its own; positions anywhere past the first page; the current token's key and value
    already in the cache at its position (models/gqa.py stores them before it attends)."""
    g = torch.Generator().manual_seed(seed)
    kc = torch.randn(pages * ps, 1, D, generator=g).to(dtype)
    vc = torch.randn(pages * ps, 1, D, generator=g).to(dtype)
    table = torch.stack([torch.randperm(pages - 1, generator=g)[:P] + 1 for _ in range(B)])
    pos = torch.randint(ps, P * ps - 1, (B,), generator=g)
    slot = table[torch.arange(B), pos // ps] * ps + pos % ps
    q = torch.randn(B, H, D, generator=g).to(dtype)
    return q, kc[slot, 0], vc[slot, 0], kc, vc, table, pos, ps


def test_emulate_is_the_torch_decode_forms_arithmetic():
    q, k, v, kc, vc, table, pos, ps = case()
    B, H, _ = q.shape
    scale = D**-0.5
    L = table.shape[1] * ps
    tok = (table.unsqueeze(-1) * ps + torch.arange(ps)).reshape(B, -1)
    kk, vv = kc[tok], vc[tok]  # [B, L, 1, D]
    bias = torch.where(torch.arange(L).unsqueeze(0) <= pos.unsqueeze(1), 0.0, -1e30).view(B, 1, 1, L)
    s = torch.einsum("bhgd,blhd->bhgl", q.view(B, 1, H, D), kk).float() * scale + bias
    o = torch.einsum("bhgl,blhd->bhgd", torch.softmax(s, dim=-1).to(q.dtype), vv).reshape(B, H, D)
    assert (gd.emulate(q, kc, vc, table, pos, ps, scale) - o).abs().max().item() < 1e-5


def oracle(q, k, v, kc, vc, table, pos, ps, scale, pos_shift=0):
    """nkilib's torch reference of attention_tkg on the wrapper's operands (the kernel's config). The reference takes q
    and k as [d, B H] / [d, B] (it reshapes to (d, B, H, 1) itself), not the kernel's d-tiled SBUF layout."""
    from nkilib.core.attention.attention_tkg_torch import attention_tkg_torch_ref
    from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig

    B, H, _ = q.shape
    qr, kr, vr, tbl, p, mask = gd.prepare(q, k, v, table, pos, scale)
    s_prior = table.shape[1] * ps
    cfg = AttnTKGConfig(bs=B, q_head=H, s_active=1, curr_sprior=s_prior, full_sprior=s_prior, d_head=D, block_len=ps,
                        tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=False, use_gpsimd_sb2sb=True,
                        qk_in_sb=True, k_out_in_sb=False, out_in_sb=False, enable_fa_s_prior_tiling=True)
    out = torch.zeros(B, H, D, 1)
    nb = kc.shape[0] // ps
    attention_tkg_torch_ref[1](q=qr.t().contiguous(), k_active=kr.t().contiguous(), v_active=vr, k_prior=kc.reshape(nb, ps, D),
                               v_prior=vc.reshape(nb, ps, D), mask=mask, out=out, cfg=cfg, sbm=None,
                               rope_pos_ids=p + pos_shift, active_blocks_table=tbl)
    return out.reshape(B, H, D)


@needs_nkilib
def test_the_nkilib_reference_on_the_wrappers_operands_is_the_route():
    q, k, v, kc, vc, table, pos, ps = case()
    scale = D**-0.5
    want = gd.emulate(q, kc, vc, table, pos, ps, scale)
    got = oracle(q, k, v, kc, vc, table, pos, ps, scale)
    assert (got - want).abs().max().item() < 1e-4


@needs_nkilib
def test_three_plants_move_the_result():
    q, k, v, kc, vc, table, pos, ps = case(seed=1)
    scale = D**-0.5
    want = gd.emulate(q, kc, vc, table, pos, ps, scale)
    plants = {
        "current token counted twice (prior includes pos)": oracle(q, k, v, kc, vc, table, pos, ps, scale, pos_shift=1),
        "q scaled twice": oracle(q * scale, k, v, kc, vc, table, pos, ps, scale),
        "two rows' tables swapped": oracle(q, k, v, kc, vc, table[[1, 0, 2]], pos, ps, scale),
    }
    for name, got in plants.items():
        assert (got - want).abs().max().item() > 1e-2, name


def test_takes_the_qwen_tp8_step_on_the_device_only():
    dev, cpu = torch.device("meta"), torch.device("cpu")
    assert gd.takes(dev, 256, 1, 3, 256, 8, 128) and gd.takes(dev, 256, 1, 3, 256, 1, 16)
    assert not gd.takes(cpu, 256, 1, 3, 256, 8, 128)
    assert not gd.takes(dev, 128, 1, 3, 256, 8, 128) and not gd.takes(dev, 256, 2, 3, 256, 8, 128)
    assert not gd.takes(dev, 256, 1, 3, 256, 64, 128)  # 192 query rows: more than one partition tile


@needs_nki
@pytest.mark.parametrize(("grid", "B"), [(1, 2), (2, 2)])
def test_nki_simulator_matches_emulation(monkeypatch, grid, B):
    import nki

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    q, k, v, kc, vc, table, pos, ps = case(B=B, pages=6, P=2, seed=10 + B + grid, dtype=torch.bfloat16)
    H = q.shape[1]
    scale = D**-0.5
    want = gd.emulate(q, kc, vc, table, pos, ps, scale).float()
    qr, kr, vr, tbl, p, mask = gd.prepare(q, k, v, table, pos, scale)
    nb = kc.shape[0] // ps
    kern = gd.gqa_decode256_kernel if grid == 1 else gd.gqa_decode256_kernel[2]
    got = nki.simulate(kern)(q=qr, k=kr, v=vr, k_cache=kc.reshape(nb, ps, D), v_cache=vc.reshape(nb, ps, D), mask=mask,
                             pos=p, table=tbl, B=B, H=H, block_len=ps, s_prior=table.shape[1] * ps, rev=gd.REV)
    got = torch.as_tensor(got).float().reshape(B, H, D)
    err = (got - want).abs().max().item() / want.abs().max().item()
    assert err < 2e-2, err


def test_the_decode_form_runs_the_route_and_qwen_drops_the_bias(monkeypatch):
    """A one-layer Qwen3.5 attention layer (TINY, tp 2: one KV head a rank), a 3-row decode step: with the route taken,
    gqa.attend stores the step's key and value, hands gqa_decode256.attend q after RoPE and unscaled, this step's k / v
    [B, D], the layer's caches, the table and the positions, and gates the result; the stand-in computes emulate, so the
    output equals the torch form's. _attn_inputs gives a placeholder for the bias only when the route takes the step."""
    from tests import qwen3_5_util as U
    from trnrt.models import gqa

    hf_cfg = U.text_config(layer_types=["full_attention"])
    model, layer = U.one_layer_model(hf_cfg, tp=2, rank=0)
    U.randomize(layer, seed=7)
    ps, pages, B, P = 4, 32, 3, 5
    (kshape, vshape), = model.kv_shapes()
    model.bind_kv_cache([torch.zeros(pages * ps, *kshape)], [torch.zeros(pages * ps, *vshape)], ps)
    g = torch.Generator().manual_seed(8)
    layer.k_cache.copy_(torch.randn(layer.k_cache.shape, generator=g))
    layer.v_cache.copy_(torch.randn(layer.v_cache.shape, generator=g))
    k0, v0 = layer.k_cache.clone(), layer.v_cache.clone()
    x = torch.randn(B, hf_cfg.hidden_size, generator=g)
    table = torch.stack([torch.randperm(pages - 1, generator=g)[:P] + 1 for _ in range(B)])
    positions = torch.tensor([3, 9, 17])
    slot = table[torch.arange(B), positions // ps] * ps + positions % ps
    calls = []

    def stand_in(q, k, v, kc, vc, table_, pos, ps_, scale):
        calls.append((tuple(q.shape), tuple(k.shape), kc is layer.k_cache, pos.tolist(), ps_, scale))
        return gd.emulate(q, kc, vc, table_, pos, ps_, scale)

    L = P * ps
    vis = torch.arange(L).unsqueeze(0) <= positions.unsqueeze(1)
    out = {}
    for route in ("kernel", "torch"):
        with monkeypatch.context() as mp:
            if route == "kernel":
                mp.setattr(gqa, "decode256_takes", lambda *a: True)
                mp.setattr(gd, "attend", stand_in)
            layer.k_cache.copy_(k0)
            layer.v_cache.copy_(v0)
            (bias, tbl), = model._attn_inputs(vis, table, (B, 1, 1)).values()
            out[route] = (gqa.attend(model, layer, x, positions, slot, tbl, bias), bias.shape)
    hd = layer.spec.head_dim
    assert calls == [((B, 2, hd), (B, hd), True, positions.tolist(), ps, hd**-0.5)]
    assert out["kernel"][1] == (1, 1, 1, 1) and out["torch"][1] == (B, 1, 1, L)
    assert (out["kernel"][0] - out["torch"][0]).abs().max().item() < 1e-4


def test_the_decode_route_is_off_by_default_and_has_its_own_knob(monkeypatch):
    import importlib

    from trnrt.models import gqa

    class M:
        fp8_max, page_size = None, 256

    class L:
        spec, nkv, nh = type("S", (), {"head_dim": 256})(), 1, 3

    monkeypatch.delenv("TRNRT_QWEN_ATTN256_DECODE", raising=False)
    monkeypatch.setenv("TRNRT_QWEN_ATTN256_PREFILL", "1")  # the other route's knob does not open this one
    try:
        assert importlib.reload(gqa).ATTN256_DECODE is False
        assert gqa.decode256_takes(M(), L(), torch.device("meta"), 8, 128) is False
        monkeypatch.setenv("TRNRT_QWEN_ATTN256_DECODE", "1")
        assert importlib.reload(gqa).ATTN256_DECODE is True
        assert gqa.decode256_takes(M(), L(), torch.device("meta"), 8, 128) is True
        assert gqa.decode256_takes(M(), L(), torch.device("cpu"), 8, 128) is False
    finally:
        monkeypatch.undo()
        importlib.reload(gqa)


def test_every_qwen38_bucket_and_rung_takes_the_routes():
    """The qwen38 build's shapes (trnrt/__main__.py) against both routes' rules: every decode bucket on every decode page
    rung (P x page a multiple of 256, so each LNC 2 half of the prior is a multiple of 128), every prefill bucket on the
    page size (whole 128-token blocks). A build whose shapes a route refused would fall back to the torch form silently."""
    from trnrt import __main__ as cli
    from trnrt.kernels import gqa_prefill256 as gp

    c = cli.engine_config(["--model", "m", "--preset", "qwen38"])
    dev = torch.device("meta")
    for B in c.resolved_decode_batch_buckets():
        for P in c.page_buckets:
            assert gd.takes(dev, 256, 1, 3, c.page_size, B, P), (B, P)
    for C in c.resolved_prefill_token_buckets():
        assert gp.takes(dev, 256, 1, c.page_size, C), C
