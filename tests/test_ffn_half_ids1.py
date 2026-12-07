"""kernels/ffn_half_pb.py's two exact reorders of the FFN half, served (IDS1 and XC1 True), on the host by the source:
- IDS1: the ids path right after the id clamp and the ring's first loads ahead of the shared expert. The served body does
  both unconditionally (half_body_pb is pinned to it), so the constant is only read by ffn_half.run's router-split refusal;
  the order issues every group's loads once (checked by enumeration);
- XC1: _norm_xc's k-major branch runs the h-layout ops on xk (the multiply by r, the optional bf16 rounding, the weight
  product, the row isolation), with post_norm read k-major, and builds xc with the h-layout path's copy pattern;
- the ring's loads are hardware-DGE gathers (GATHER_HW) in both places.
The simulator's byte-equality against the forms without them, and the trace control (XC1 drops one masked expansion's T
start-only matmuls), need the NKI package (the last test here)."""

from __future__ import annotations

import ast
import importlib.util
import pathlib

import pytest

from trnrt.kernels import ffn_half_pb as FB

SRC = pathlib.Path(FB.__file__).read_text()
NKI = importlib.util.find_spec("nki") is not None
needs_nki = pytest.mark.skipif(not NKI, reason="needs the NKI package (Neuron venv)")


def _fn(name: str) -> ast.FunctionDef:
    return next(f for f in ast.walk(ast.parse(SRC)) if isinstance(f, ast.FunctionDef) and f.name == name)


def _ifs(f, test: str) -> list[ast.If]:
    return [s for s in ast.walk(f) if isinstance(s, ast.If) and ast.unparse(s.test) == test]


def test_the_served_forms():
    assert FB.IDS1 is True and FB.XC1 is True and FB.GATHER_HW is True
    assert FB.SS_XLA  # XC1 reuses that expansion


def test_ids1_is_the_served_order_now():
    """The served body (moe_half.half_body, which half_body_pb is pinned to statement for statement) issues the ids path
    right after the id clamp (not with the router split) and the first NR groups' loads ahead of the shared expert: IDS1's
    reorder is the body's own order, its branches are gone, and the kernel no longer reads the constant."""
    f = _fn("half_body_pb")
    assert not _ifs(f, "IDS1") and not _ifs(f, "not IDS1")
    seq = [ast.unparse(s) for s in f.body]
    early = next(i for i, s in enumerate(seq) if s.startswith("if not rsp_on:\n    mi = nl.ndarray((T, T, KTOP)"))
    assert seq[early - 1].startswith("nisa.tensor_scalar(dst=i8f, data=i8f, op0=nl.maximum")
    assert "e_sb = nl.ndarray((1, NP), dtype=i32, buffer=nl.sbuf)" in seq[early]
    assert seq[early + 1].startswith("tv = nl.ndarray((T, KTOP)")
    pre = next(i for i, s in enumerate(seq) if s.startswith("for gl in range(PRE):"))
    assert seq[pre - 1] == "PRE = min(NR, NL)"
    assert seq[pre + 1].startswith("gps = nl.ndarray((T, J)")  # ahead of the shared expert's matmuls
    assert "dge_mode=nisa.dge_mode.hwdge" in seq[pre]  # the hardware-DGE gather, as the loop's


@pytest.mark.parametrize(("NL", "NR"), [(1, 3), (2, 3), (12, 3), (12, 5), (24, 3), (2, 5)])
def test_every_group_is_loaded_once(NL, NR):
    PD = NR - 2
    PRE = min(NR, NL)
    old = [it + PD for it in range(-PD, NL + 1) if 0 <= it + PD < NL]
    new = list(range(PRE)) + [it + PD for it in range(NL + 1) if PRE <= it + PD < NL]
    assert old == new == list(range(NL))


def test_xc1_branch_mirrors_the_h_layout_ops():
    f = _fn("_norm_xc")
    br = _ifs(f, "XC1")
    assert len(br) == 2  # the k-major post_norm load (first), the k-major ops (after r)
    first, ops = br
    assert "pnorm.ap(pattern=[[1, P], [P, C]], offset=0)" in ast.unparse(first.body[1])
    assert [ast.unparse(s) for s in first.orelse] == [
        "xf = nl.ndarray((P, T, W), dtype=f32, buffer=nl.sbuf)",
        "nisa.tensor_copy(dst=xf, src=xb, engine=VE)",
    ]
    k = [ast.unparse(s) for s in ops.body]
    assert k[0] == (
        "nisa.tensor_tensor(dst=xk, data1=xk, data2=r.ap(pattern=[[T, P], [1, T], [0, C]], offset=0), "
        "op=nl.multiply, engine=VE)"
    )
    src = ast.unparse(f)
    # the h-layout multiply is the same op with W for C
    assert (
        "nisa.tensor_tensor(dst=xf, data1=xf, data2=r.ap(pattern=[[T, P], [1, T], [0, W]], offset=0), op=nl.multiply, "
        "engine=VE)"
    ) in src
    assert any("data1=wk.ap(pattern=[[C, P], [0, T], [1, C]], offset=0), data2=xqk, op=nl.multiply" in s for s in k)
    assert any("RI.finite_or_zero3(xnk.view(u16), x16k, fzk)" in ast.unparse(s) for s in ast.walk(ops))
    # xc: the h-layout path's copy pattern, from SBUF
    assert (
        sum("nisa.tensor_copy(dst=xc.ap(pattern=[[C * T, P], [1, T], [T, C]], offset=0)" in s for s in src.splitlines())
        == 2
    )
    assert k[-1] == "return (xnk, xc)"


@needs_nki
@pytest.mark.parametrize("T", [16, 24])
def test_xc1_traces_one_expansion(monkeypatch, T):
    """The positive control: XC1 traces T fewer start-only matmuls (one masked expansion's)."""
    import collections
    import re

    import ml_dtypes
    import nki as _nki
    import nki.isa as nisa
    import nki.language as nl
    import numpy as np
    from nki.compiler.frontend import FrontendKind, source_to_mlir

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    H = 4096

    @_nki.jit
    def norm_probe(x, pnorm):
        xb = nl.ndarray((128, T, H // 128), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xb, src=x)
        _xn, xc = FB._norm_xc(xb, pnorm, 1e-5, 2, T, H)
        out = nl.ndarray((128, H // 128, T), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=xc)
        return out

    def ops(on: bool):
        monkeypatch.setattr(FB, "XC1", on)
        m = str(
            source_to_mlir(
                norm_probe,
                x=np.zeros((128, T, H // 128), ml_dtypes.bfloat16),
                pnorm=np.zeros((H,), ml_dtypes.bfloat16),
                target="trn2",
                frontend=FrontendKind.TRACER,
            )
        )
        return collections.Counter(re.findall(r"nisa\.[a-z_0-9]+", m))

    off, on = ops(False), ops(True)
    mm = [k for k in off if "matmul" in k]
    assert mm and sum(off[k] for k in mm) - sum(on[k] for k in mm) == T
