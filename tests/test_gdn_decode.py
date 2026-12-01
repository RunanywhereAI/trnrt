"""kernels/gdn_decode.py: the Gated DeltaNet decode step kernel.

- Its emulation against models/gdn.py's decode form (transformers' recurrent rule): the same values in another rounding
  order, so within EMULATE_TOL, not bitwise. Two plants must move the result: a second sigmoid on beta (the kernel takes
  beta after its sigmoid), and q / k read per value head with the value heads under one key head made to diverge (the
  kernel reads them per key head, as repeat_interleave widens them).
- The ring schedule: every program's rows loaded once, before their chunk, and never more rows alive than the ring holds,
  for every head count up to MAX_H and every row count up to 24, on one program and on each half of an LNC split.
- The kernel's source: no PSUM accumulation group (kda_decode's trn2 lesson).
- The route: off by default and on the CPU; with it on, the decode form hands the kernel q / k per key head.
- In the NKI simulator (needs_nki), against the emulation, at grid 1 and split over the two programs of an LNC 2 core.
The kernel has not been run on a device.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect

import pytest
import torch

from trnrt.kernels import gdn_decode as gd
from trnrt.models import gdn
from trnrt.models.config import LinearSpec

needs_nki = pytest.mark.skipif(importlib.util.find_spec("nki") is None, reason="needs the NKI package (Neuron venv)")

EMULATE_TOL = 2e-5  # max abs, fp32: two rounding orders of one step on outputs of order 1


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


def inputs(B=6, R=9, HK=2, H=6, D=128, seed=0):
    """A decode step's operands as gdn.mix hands them over: q, k per key head, L2-normalised, q scaled; beta after its
    sigmoid; g the log decay (negative). Two padding rows on the scratch row, from zero."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.randn(R, H, D, D, generator=g) * 0.05
    slot = torch.randperm(R - 1, generator=g)[:B]
    keep = torch.ones(B, dtype=torch.bool)
    if B >= 3:
        slot[-2:], keep[-2:] = R - 1, False
    q = torch.nn.functional.normalize(torch.randn(B, HK, D, generator=g), dim=-1) * D**-0.5
    k = torch.nn.functional.normalize(torch.randn(B, HK, D, generator=g), dim=-1)
    v = torch.randn(B, H, D, generator=g)
    gl = -torch.rand(B, H, generator=g) * 2.0
    beta = torch.sigmoid(torch.randn(B, H, generator=g))
    return pool, slot, keep, q, k, v, gl, beta


def _slots(pool, slot, keep):
    R = pool.shape[0]
    return torch.stack([torch.where(keep, slot, torch.full_like(slot, R)), slot]).to(torch.int32)


def reference(pool, slot, keep, q, k, v, g, beta, widen=None):
    """models/gdn.py's decode form on the same operands: q, k widened (repeat_interleave unless `widen` says otherwise),
    gdn.recurrent_step, the rows written back."""
    G = v.shape[1] // q.shape[1]
    widen = widen or (lambda t: t.repeat_interleave(G, dim=1))
    out = pool.clone()
    S = out[slot]
    S = torch.where(keep.view(-1, 1, 1, 1), S, torch.zeros_like(S))
    o, S = gdn.recurrent_step(widen(q), widen(k), v, g, beta, S)
    gdn._write_rows(out, slot, S)
    return o, out


def _err(a, b):
    return (a - b).abs().max().item()


def test_emulation_is_the_gdn_decode_form():
    pool, slot, keep, q, k, v, g, beta = inputs()
    R = pool.shape[0]
    o_want, pool_want = reference(pool, slot, keep, q, k, v, g, beta)
    o, pool_got = gd.emulate(pool, _slots(pool, slot, keep), q, k, v, g, beta)
    real = keep.nonzero().flatten()
    assert _err(o[real], o_want[real]) < EMULATE_TOL
    assert _err(pool_got[slot[real]], pool_want[slot[real]]) < EMULATE_TOL
    other = torch.ones(R, dtype=torch.bool)
    other[slot] = False
    assert torch.equal(pool_got[other], pool[other])  # rows no sequence writes are untouched


def test_a_second_sigmoid_on_beta_moves_the_result():
    """The kernel applies no sigmoid: beta arrives after gdn.mix's. A second one compresses beta's range toward 0.5
    and must show far above the rounding tolerance."""
    pool, slot, keep, q, k, v, g, beta = inputs(seed=1)
    o_want, _ = reference(pool, slot, keep, q, k, v, g, beta)
    o_bad, _ = gd.emulate(pool, _slots(pool, slot, keep), q, k, v, g, torch.sigmoid(beta))
    real = keep.nonzero().flatten()
    assert _err(o_bad[real], o_want[real]) > 100 * EMULATE_TOL


def test_q_and_k_are_read_per_key_head():
    """Value head j reads key head j // (H / Hk) (repeat_interleave, gdn.mix's widening). Two plants must move the
    result: the value heads read per value head with the three under one key head made to diverge (a form that took
    widened q, k and read each value head's own copy), and the key heads tiled instead of interleaved (j % Hk)."""
    pool, slot, keep, q, k, v, g, beta = inputs(seed=2)
    G = v.shape[1] // q.shape[1]
    o_want, _ = reference(pool, slot, keep, q, k, v, g, beta)
    o, _ = gd.emulate(pool, _slots(pool, slot, keep), q, k, v, g, beta)
    real = keep.nonzero().flatten()
    assert _err(o[real], o_want[real]) < EMULATE_TOL

    def diverged(t):  # each value head its own copy, the copies under one key head no longer equal
        w = t.repeat_interleave(G, dim=1).clone()
        w[:, 1::G] = torch.nn.functional.normalize(w[:, 1::G].roll(1, dims=-1), dim=-1) * t.norm(dim=-1).mean()
        return w

    o_div, _ = reference(pool, slot, keep, q, k, v, g, beta, widen=diverged)
    assert _err(o_div[real], o[real]) > 100 * EMULATE_TOL
    o_tiled, _ = reference(pool, slot, keep, q, k, v, g, beta, widen=lambda t: t.repeat(1, G, 1))
    assert _err(o_tiled[real], o[real]) > 100 * EMULATE_TOL


@pytest.mark.parametrize("H", range(1, gd.MAX_H + 1))
def test_the_ring_holds_every_row_a_pending_stage_reads(H):
    """_loads, the kernel's schedule: before chunk g's stage A, the rows of chunk g are loaded; the rows that must stay
    in the ring then (chunk g - 1's, read by its stage B after these loads, through the last row loaded) number at most
    _ring(H); every row is loaded once, in order. On one program and on each half of an LNC split."""
    ring = gd._ring(H)
    for B in range(1, 25):
        halves = [(0, B)] + ([(0, (B + 1) // 2), ((B + 1) // 2, B)] if B >= 2 else [])
        for b_lo, b_hi in halves:
            c_lo, c_hi = b_lo * H, b_hi * H
            plan = gd._loads(c_lo, c_hi, H)
            assert len(plan) == -(-(c_hi - c_lo) // gd.CH)
            loaded = [b for lo, hi in plan for b in range(lo, hi)]
            assert loaded == list(range(b_lo, b_hi)), (H, B, b_lo)
            for gg, (_, hi) in enumerate(plan):
                c0 = c_lo + gg * gd.CH
                last = (min(c0 + gd.CH, c_hi) - 1) // H
                assert hi > last, (H, B, gg)  # chunk gg's rows are in
                first_alive = (c_lo + max(gg - 1, 0) * gd.CH) // H
                assert hi - first_alive <= ring, (H, B, gg, hi, first_alive, ring)


KERNEL_SPAN = ("try:  # the Neuron venv", "    gdn_decode_kernel = None")


def test_the_kernel_has_no_psum_accumulation_group():
    """Every matmul is a lone start (accumulate=False): kda_decode's first form lost a started term on trn2."""
    src = inspect.getsource(gd)
    span = src[src.index(KERNEL_SPAN[0]) : src.index(KERNEL_SPAN[1])]
    assert (
        span.count("nisa.nc_matmul(") == 8
    )  # the matvecs, the outer product, the q / k and g transposes, -beta, q . k
    assert "accumulate=True" not in span and "accumulate=(" not in span
    assert span.count("accumulate=False") == span.count("nisa.nc_matmul(")


def test_takes_128_wide_heads_a_multiple_of_the_key_heads_on_the_device_only():
    dev, cpu = torch.empty(2, 8, device="meta"), torch.empty(2, 8)
    assert gd.takes(dev, 128, 128, 2, 6)  # Qwen3.8-27B at tp 8
    assert gd.takes(dev, 128, 128, 1, 3) and gd.takes(dev, 128, 128, 4, 12)  # tp 16, tp 4
    assert not gd.takes(cpu, 128, 128, 2, 6)
    assert not gd.takes(dev, 64, 128, 2, 6) and not gd.takes(dev, 128, 64, 2, 6)
    assert not gd.takes(dev, 128, 128, 4, 6)  # 6 value heads over 4 key heads
    assert not gd.takes(dev, 128, 128, 2, gd.MAX_H + 2)


SPEC = LinearSpec("gdn", 2, 6, 128, 128, 4, "silu")


def test_the_route_is_off_by_default_and_off_on_the_cpu(monkeypatch):
    monkeypatch.delenv("TRNRT_QWEN_GDN_DECODE_KERNEL", raising=False)
    try:
        assert importlib.reload(gdn).GDN_DECODE_KERNEL is False
        assert gdn.decode_kernel_takes(SPEC, torch.zeros(4, 8, device="meta"), 2, 6) is False
        monkeypatch.setenv("TRNRT_QWEN_GDN_DECODE_KERNEL", "1")
        assert importlib.reload(gdn).GDN_DECODE_KERNEL is True
        assert gdn.decode_kernel_takes(SPEC, torch.zeros(4, 8), 2, 6) is False  # set, but on the CPU
        assert gdn.decode_kernel_takes(SPEC, torch.zeros(4, 8, device="meta"), 2, 6) is True
        assert gdn.decode_kernel_takes(SPEC, torch.zeros(2, 8, device="meta"), 2, 6) is True
        one = torch.zeros(1, 8, device="meta")
        assert gdn.decode_kernel_takes(SPEC, one, 2, 6) is False  # B 1 keeps the torch form
    finally:
        monkeypatch.undo()
        importlib.reload(gdn)


def test_the_decode_form_hands_the_kernel_q_and_k_per_key_head(monkeypatch):
    """gdn.mix's decode form on a one-layer Qwen3.5 mixer (2 key / 6 value heads): with the route taken it calls
    decode_step with the layer's pool, state rows, keep mask and q, k per KEY head [B, 2, 128]; the stand-in computes
    the kernel's emulation, so the output and rec_state agree with the torch form. Dropping the route fails here."""
    from tests import qwen3_5_util as U

    hf_cfg = U.text_config(
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        hidden_size=256,
    )
    model, layer = U.one_layer_model(hf_cfg)
    U.randomize(layer, seed=3)
    g = torch.Generator().manual_seed(3)
    B, R = 4, 9
    conv_shape, rec_shape = gdn.state_shape(layer, layer.spec)
    layer.conv_state = torch.zeros(R, *conv_shape, dtype=model.dtype)  # the pools the runner binds (decoder.bind_state)
    layer.rec_state = torch.zeros(R, *rec_shape)
    conv0 = torch.randn(layer.conv_state.shape, generator=g).to(layer.conv_state.dtype)
    rec0 = torch.randn(layer.rec_state.shape, generator=g) * 0.05
    x = torch.randn(B, hf_cfg.hidden_size, generator=g).to(model.dtype)
    positions = torch.arange(B) + 5
    positions[0] = 0
    slot = torch.randperm(R - 1, generator=g)[:B] + 1
    calls = []

    def stand_in(pool, state_slot, keep, q, k, v, g_, beta):
        calls.append((pool is layer.rec_state, state_slot.tolist(), keep.tolist(), tuple(q.shape), tuple(k.shape)))
        slots = torch.stack([torch.where(keep, state_slot, torch.full_like(state_slot, pool.shape[0])), state_slot])
        o, new = gd.emulate(pool, slots, q, k, v, g_, beta)
        pool.copy_(new)
        return o

    out = {}
    for route in ("kernel", "torch"):
        with monkeypatch.context() as mp:
            if route == "kernel":
                mp.setattr(gdn, "decode_kernel_takes", lambda *a: True)
                mp.setattr(gd, "decode_step", stand_in)
            layer.conv_state.copy_(conv0)
            layer.rec_state.copy_(rec0)
            y = gdn.mix(model, layer, x, positions, torch.zeros(B, dtype=torch.long), slot)
            out[route] = (y.clone(), layer.rec_state.clone())
    assert calls == [(True, slot.tolist(), [False, True, True, True], (B, 2, 128), (B, 2, 128))]
    assert torch.allclose(out["kernel"][0].float(), out["torch"][0].float(), rtol=0, atol=1e-3)
    assert _err(out["kernel"][1], out["torch"][1]) < EMULATE_TOL


@needs_nki
@pytest.mark.parametrize(
    ("grid", "B", "HK", "H"),
    [
        (2, 16, 2, 6),
        (2, 8, 2, 6),
        (2, 5, 2, 6),
        (2, 2, 2, 6),
        (1, 1, 2, 6),
        (1, 7, 2, 6),
        (2, 6, 1, 3),
        (2, 4, 4, 12),
        (1, 3, 1, 2),
    ],
)
def test_nki_simulator_matches_emulation(monkeypatch, grid, B, HK, H):
    """grid 2 with spl 1: each program runs its half of the rows (B >= 2, decode_step's rule). The served shape is
    Hk 2 / H 6 (tp 8); H 3 and 12 (tp 16 / tp 4) and H 2 (kda_decode's ring case) check the generalised ring."""
    import nki

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    pool, slot, keep, q, k, v, g, beta = inputs(B=B, R=64, HK=HK, H=H, seed=1000 + 10 * B + grid + H)
    slots = _slots(pool, slot, keep)
    o_want, pool_want = gd.emulate(pool, slots, q, k, v, g, beta)
    kern = gd.gdn_decode_kernel if grid == 1 else gd.gdn_decode_kernel[2]
    extra = {} if grid == 1 else {"spl": 1}
    o, pool_out = nki.simulate(kern)(
        pool=pool.clone(), slots=slots, q=q, k=k, v=v, g=g, beta=beta, ident=torch.eye(128), rev=gd.REV, **extra
    )
    o, pool_out = torch.as_tensor(o), torch.as_tensor(pool_out)
    real = keep.nonzero().flatten()
    assert _err(o[real], o_want[real]) < 1e-5
    assert _err(pool_out[slot[real]], pool_want[slot[real]]) < 1e-5


def as_kda_rows(pool, slots, q, k, v, g, beta):
    """The same step as kda_decode's operands (its ring takes 2 heads a row): the pool viewed as H / 2 rows of 2 heads
    each (the same memory), each sequence row b as rows b H / 2 .. (b + 1) H / 2 - 1, q / k widened as
    repeat_interleave, g repeated over the key channels. tools/check_gdn_decode.py's device reference."""
    R, H, D, _ = pool.shape
    B, G, m = q.shape[0], H // q.shape[1], H // 2
    rows = torch.arange(m, dtype=torch.int32)
    rd, wr = slots[0].view(B, 1), slots[1].view(B, 1)
    kslots = torch.stack(
        [torch.where(rd < R, rd * m + rows, torch.full_like(rd * m, R * m)).reshape(-1), (wr * m + rows).reshape(-1)]
    ).to(torch.int32)
    ops = (
        q.repeat_interleave(G, 1).reshape(B * m, 2, D),
        k.repeat_interleave(G, 1).reshape(B * m, 2, D),
        v.reshape(B * m, 2, D),
        g.unsqueeze(-1).expand(B, H, D).reshape(B * m, 2, D),
        beta.reshape(B * m, 2),
    )
    return (pool.view(R * m, 2, D, D), kslots, *(t.contiguous() for t in ops))


def test_the_kda_rows_view_is_the_same_step():
    """emulate on the GDN operands equals kda_decode.emulate on as_kda_rows' view of them, bitwise: the reference's
    operands are exactly the step's."""
    from trnrt.kernels import kda_decode as kd

    pool, slot, keep, q, k, v, g, beta = inputs(B=5, R=9, seed=4)
    slots = _slots(pool, slot, keep)
    o, new = gd.emulate(pool, slots, q, k, v, g, beta)
    kp, ks, *rest = as_kda_rows(pool.clone(), slots, q, k, v, g, beta)
    ko, knew = kd.emulate(kp, ks, *rest)
    real = keep.nonzero().flatten()
    assert torch.equal(ko.view(o.shape)[real], o[real])
    assert torch.equal(knew.view(new.shape)[slot[real]], new[slot[real]])


@needs_nki
@pytest.mark.parametrize(("grid", "B"), [(2, 8), (2, 5), (1, 4)])
def test_nki_simulator_equals_kda_decode_on_its_rows(monkeypatch, grid, B):
    """In the simulator, the kernel's output and states equal kda_decode's on as_kda_rows' view, bitwise (every
    per-head operation is kda_decode's on the same values). Not a device proof: the simulator does not round fp32
    operands as the device does; tools/check_gdn_decode.py checks the same equality on a NeuronCore."""
    import nki

    from trnrt.kernels import kda_decode as kd

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    pool, slot, keep, q, k, v, g, beta = inputs(B=B, R=32, seed=2000 + B + grid)
    slots = _slots(pool, slot, keep)
    extra = {} if grid == 1 else {"spl": 1}
    gk = gd.gdn_decode_kernel if grid == 1 else gd.gdn_decode_kernel[2]
    kk = kd.kda_decode_kernel if grid == 1 else kd.kda_decode_kernel[2]
    o, p = nki.simulate(gk)(
        pool=pool.clone(), slots=slots, q=q, k=k, v=v, g=g, beta=beta, ident=torch.eye(128), rev=gd.REV, **extra
    )
    kp, ks, kq, kk_, kv, kg, kb = as_kda_rows(pool.clone(), slots, q, k, v, g, beta)
    ko, kpool = nki.simulate(kk)(
        pool=kp, slots=ks, q=kq, k=kk_, v=kv, g=kg, beta=kb, ident=torch.eye(128), rev=kd.REV, **extra
    )
    o, p = torch.as_tensor(o), torch.as_tensor(p)
    ko, kpool = torch.as_tensor(ko).reshape(o.shape), torch.as_tensor(kpool).reshape(p.shape)
    real = keep.nonzero().flatten()
    assert torch.equal(o[real], ko[real])
    assert torch.equal(p[slot[real]], kpool[slot[real]])
