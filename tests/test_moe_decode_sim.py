"""The decode MoE kernels in the NKI simulator at 4 and 6 rows, through the entry points the model reaches them by: the FFN
half (kernels/ffn_half.py run, whose body is ffn_half_pb.half_body_pb) and the plain MTP layer's moe_half_kernel (the kernel
decode_half hands to wrap_nki). Their expert loads go ahead of the shared expert, the expert pipeline runs under
nl.no_reorder and the chosen-score picks are fused (tests/test_moe_decode_order.py pins the source); here the bits come out
as the emulation's: the routed experts are decoder._route's and the output is within the bf16 output's rounding of
moe_half.emulate. The simulator does not model instruction order, so what no_reorder buys is a device measurement."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from tests.test_ffn_half import IS, E, H, K, _ffn_case, _ffn_sim, _Model
from trnrt.kernels import ffn_half as FH
from trnrt.kernels import moe_dedupe as mdd
from trnrt.kernels import moe_half as MH
from trnrt.kernels import rowiso as RI
from trnrt.kernels import shell as SH

NKI = importlib.util.find_spec("nki") is not None
needs_nki = pytest.mark.skipif(not NKI, reason="needs the NKI package (Neuron venv)")
BF16 = torch.bfloat16


def _bound_check(got, want, wrong):
    """got within 1 % of want's largest element, and a wrong reference (the clamp halved) outside it."""
    bound = 0.01 * want.float().abs().max()
    assert (got.float() - want.float()).abs().max() <= bound, ((got.float() - want.float()).abs().max(), bound)
    assert (got.float() - wrong.float()).abs().max() > bound


@needs_nki
@pytest.mark.parametrize("T", [4, 6])
def test_the_ffn_half_at_4_and_6_rows(T, monkeypatch):
    layer, blobs, S, pend = _ffn_case(T, 2)
    model = _Model()
    _, _, _, rp, sp, xn, ids, wts = _ffn_sim(layer, blobs, S, pend, 2, monkeypatch)
    with torch.no_grad():
        topv, topi = model._route(layer, xn)
        want = MH.emulate(model, layer, xn)
        wrong = MH.emulate(_Model(limit=5.0), layer, xn)
    got = SH.add_partials(rp, BF16).float() + SH.add_partials(sp, BF16).float()
    assert torch.equal(ids.long().sort(-1).values, topi.sort(-1).values)
    order = lambda i, v: torch.gather(v.float(), 1, i.long().argsort(-1))  # noqa: E731
    assert torch.allclose(order(ids, wts), order(topi, topv), rtol=1e-2, atol=1e-3)
    _bound_check(got, want, wrong)


def _moe_half_sim(layer, x, npg: int, monkeypatch):
    """moe_half_kernel on the simulator with decode_half's arguments (its packed blobs, w_blob, the offsets), the partials
    added as decode_half adds them."""
    import ml_dtypes
    import nki
    import numpy as np

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setattr(SH, "programs", lambda: npg)
    SH.register_packed(layer, MH.PREFIX, MH.shapes(E, H, IS, npg))
    MH.fill(layer, BF16, npg)

    def to_np(t):
        if not isinstance(t, torch.Tensor):
            return t
        t = getattr(t, "data", t)
        return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == BF16 else t.numpy()

    args = dict(
        x=x.contiguous(),
        bb=layer.mh_blob_bf16,
        bf=layer.mh_blob_f32,
        wb=layer.w_blob,
        Is=IS,
        K=K,
        scale=2.5,
        group=mdd.group_size(1),
        ring=mdd.RING,
        limit=10.0,
        rsp=MH.RSPLIT,
        rev=MH.REV_K,
        fin=RI.FIN,
        **MH.offsets(E, H, IS, npg),
    )
    rp, sp = nki.simulate(MH.moe_half_kernel[npg])(**{n: to_np(v) for n, v in args.items()})
    rp, sp = (torch.from_numpy(np.asarray(a).astype(np.float32)) for a in (rp, sp))
    return mdd.from_pairs(SH.add_partials(rp, BF16), BF16) + SH.add_partials(sp, BF16).to(BF16)


@needs_nki
@pytest.mark.parametrize("T", [4, 6])
def test_the_plain_mtp_layers_moe_half_at_4_and_6_rows(T, monkeypatch):
    layer, _, _, _ = _ffn_case(T, 2)
    model = _Model()
    g = torch.Generator().manual_seed(40 + T)
    x = torch.randn(T, H, generator=g).bfloat16()
    got = _moe_half_sim(layer, x, 2, monkeypatch)
    with torch.no_grad():
        want = MH.emulate(model, layer, x)
        wrong = MH.emulate(_Model(limit=5.0), layer, x)
    assert FH.FB.nki is not None  # the kernels under test are the NKI ones, not their host forms
    _bound_check(got, want, wrong)
