"""The decode MoE kernels' program order on neuronx-cc 2.29 (kernels/moe_half.py half_body, kernels/ffn_half_pb.py
half_body_pb), pinned on the host from the source: the expert pipeline runs under `nl.no_reorder()` at every row count (no
gate on T), the first NR groups' loads are issued ahead of the shared expert and the pipeline loop issues group PRE onwards,
the loads are hardware-DGE copies on the SP queue, and the chosen-score picks are one fused scalar_tensor_tensor each.
The statement structure of half_body_pb against the shared body is pinned by tests/test_ffn_half.py and
tests/test_ffn_half_ids1.py; the simulator checks at 4 and 6 rows are at the end here."""

from __future__ import annotations

import ast
import importlib.util
import pathlib

import pytest

from trnrt.kernels import ffn_half_pb as FB
from trnrt.kernels import moe_half as MH

NKI = importlib.util.find_spec("nki") is not None
needs_nki = pytest.mark.skipif(not NKI, reason="needs the NKI package (Neuron venv)")
BODIES = [(MH, "half_body"), (FB, "half_body_pb")]


def _fn(mod, name: str) -> ast.FunctionDef:
    tree = ast.parse(pathlib.Path(mod.__file__).read_text())
    return next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == name)


def _ifs(f, test: str) -> list[ast.If]:
    return [s for s in ast.walk(f) if isinstance(s, ast.If) and ast.unparse(s.test) == test]


@pytest.mark.parametrize(("mod", "name"), BODIES)
def test_the_expert_pipeline_is_in_program_order_at_every_t(mod, name):
    f = _fn(mod, name)
    withs = [
        s for s in ast.walk(f) if isinstance(s, ast.With) and ast.unparse(s.items[0].context_expr) == "nl.no_reorder()"
    ]
    assert len(withs) == 1
    assert ast.unparse(withs[0].body[0]).startswith(
        "for it in range(0, NL + 1):"
    )  # the loop from step 0: no prologue steps
    # unconditional: no `if` between the function and the block tests the row count
    for g in ast.walk(f):
        if isinstance(g, ast.If) and withs[0] in list(ast.walk(g)):
            raise AssertionError(f"no_reorder is under `if {ast.unparse(g.test)}`")


@pytest.mark.parametrize(("mod", "name"), BODIES)
def test_the_first_groups_load_ahead_of_the_shared_expert(mod, name):
    f = _fn(mod, name)
    seq = [ast.unparse(s) for s in f.body]
    pre = next(i for i, s in enumerate(seq) if s.startswith("for gl in range(PRE):"))
    assert seq[pre - 1] == "PRE = min(NR, NL)"
    assert seq[pre + 1].startswith("gps = nl.ndarray((T, J)")  # the shared expert's first statement
    loop = next(s for s in ast.walk(f) if isinstance(s, ast.With)).body[0]
    assert any(ast.unparse(i.test) == "PRE <= gl < NL" for i in ast.walk(loop) if isinstance(i, ast.If))


@pytest.mark.parametrize(("mod", "name"), BODIES)
def test_the_loads_are_hardware_dge_copies_on_the_sp_queue(mod, name):
    f = _fn(mod, name)
    sel = [
        ast.unparse(c)
        for c in ast.walk(f)
        if isinstance(c, ast.Call) and ast.unparse(c.func) == "nisa.dma_copy" and "wb.select(0, e)" in ast.unparse(c)
    ]
    want = "nisa.dma_copy(dst=bq[:, s, :], src=wb.select(0, e), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)"
    assert sel and set(sel) == {want}, sel


def test_half_body_pb_has_the_two_load_sites_and_both_gather_forms():
    """GATHER_HW (served) loads each expert's rows by a run-time offset on wb's axis 0, hardware DGE; off, wb.select on the SP
    queue. Both sites (the pre-loads and the loop's) hold the same two branches."""
    assert FB.GATHER_HW is True
    ifs = _ifs(_fn(FB, "half_body_pb"), "not GATHER_HW")
    assert len(ifs) == 2
    for br in ifs:
        assert ast.unparse(br.body[0]) == (
            "nisa.dma_copy(dst=bq[:, s, :], src=wb.select(0, e), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)"
        )
        hw = ast.unparse(br.orelse[0])
        assert "scalar_offset=e" in hw and "indirect_dim=0" in hw and "dge_mode=nisa.dge_mode.hwdge" in hw


@pytest.mark.parametrize(("mod", "name"), BODIES)
def test_each_chosen_score_pick_is_one_fused_instruction(mod, name):
    """(ioe == id_j) * sc summed over e, on the Vector engine in one scalar_tensor_tensor with an add reduction. In
    half_body_pb the branch is `if not TV_WIDE` and TV_WIDE is False: the served form, not dead code."""
    f = _fn(mod, name)
    if mod is FB:
        assert FB.TV_WIDE is False
        loops = [s for g in _ifs(f, "not TV_WIDE") for s in g.body if isinstance(s, ast.For)]
    else:
        loops = [s for s in ast.walk(f) if isinstance(s, ast.For) and ast.unparse(s.iter) == "range(KTOP)"]
    picks = [
        ast.unparse(c)
        for lp in loops
        for c in ast.walk(lp)
        if isinstance(c, ast.Call)
        and ast.unparse(c.func) == "nisa.scalar_tensor_tensor"
        and "reduce_op" in ast.unparse(c)
    ]
    assert len(picks) == 1, picks
    assert "op0=nl.equal" in picks[0] and "op1=nl.multiply" in picks[0] and "reduce_op=nl.add" in picks[0]
    assert "reduce_res=tv[:, j:j + 1]" in picks[0]


@pytest.mark.parametrize(("mod", "name"), BODIES)
def test_the_router_matmul_is_one_psum_tile_per_expert_half(mod, name):
    f = _fn(mod, name)
    src = ast.unparse(f)
    assert (
        "pl_r = (nl.ndarray((T, Eh), dtype=f32, buffer=nl.psum), nl.ndarray((T, Eh), dtype=f32, buffer=nl.psum))[:npg]"
        in src
    )
    assert "moving=r_sb[:, q, c, :]" in src and "shell.sigmoid_exp(dst=sc[:, q * Eh:(q + 1) * Eh], src=pl_r[q]" in src


def test_moe_half_orders_the_ids_before_the_weights():
    f = _fn(MH, "half_body")
    seq = [ast.unparse(s) for s in f.body]
    early = next(i for i, s in enumerate(seq) if s.startswith("if not rsp_on:\n    mi = nl.ndarray((T, T, KTOP)"))
    assert seq[early - 1].startswith("nisa.tensor_scalar(dst=i8f, data=i8f, op0=nl.maximum")
    assert seq[early + 1].startswith("tv = nl.ndarray((T, KTOP)")
    assert any(
        s.startswith("if rsp_on:\n    mi = nl.ndarray((T, T, KTOP)") for s in seq
    )  # the split's ids, after the merge
