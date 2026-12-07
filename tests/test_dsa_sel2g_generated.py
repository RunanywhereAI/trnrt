"""The 3,072-page decode bucket's generated kernels are the generators' output for the current sources:
trnrt/kernels/dsa_sel2g.py (tools/make_sel2g.py, from dsa_shell.py), dsa_satwfg.py and dsa_satwfcg.py
(tools/make_satwf_sel2g.py, from dsa_satwf.py and dsa_satwfc.py). A source edit without a regeneration fails here, so a copy
can't drift from the kernel it was made from."""

from __future__ import annotations

import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dsa_sel2g_is_the_transform_of_dsa_shell():
    m = _tool("make_sel2g")
    with open(m.SRC) as f:
        want = m.transform(f.read())
    with open(m.DST) as f:
        assert f.read() == want, "trnrt/kernels/dsa_sel2g.py is stale: run python tools/make_sel2g.py"


@pytest.mark.parametrize("name", ["satwfg", "satwfcg"])
def test_satwf_sel2g_copies_are_the_transform_of_their_sources(name):
    m = _tool("make_satwf_sel2g")
    src, dst = m.paths(name)
    with open(src) as f:
        want = m.transform(name, f.read())
    with open(dst) as f:
        assert f.read() == want, f"{os.path.basename(dst)} is stale: run python tools/make_satwf_sel2g.py"


def test_the_copies_hold_no_dispatch_to_themselves():
    """dsa_satwf's SEL2G block (its dispatch to dsa_satwfg) is cut from the copy, so the copy never calls itself."""
    with open(os.path.join(ROOT, "trnrt", "kernels", "dsa_satwfg.py")) as f:
        src = f.read()
    assert "_satwf_pre_sel2g" not in src and "from . import dsa_satwfcg as dsa_satwfc" in src


def test_takes_only_the_partial_chunk_buckets():
    """dsa_sel2g.takes routes a decode call to the copies only where sel2 cannot build: whole 128-page groups whose score
    tile (NT = 8 per group) is past one chunk and not whole 128-column chunks (P3072: NT 192)."""
    torch = pytest.importorskip("torch")
    from trnrt.kernels import dsa_sel2g

    def t(npg):
        return torch.zeros(2, npg, dtype=torch.int32)

    assert dsa_sel2g.takes(t(3072))  # NT 192
    assert not dsa_sel2g.takes(t(1024))  # NT 64: one chunk
    assert not dsa_sel2g.takes(t(4096))  # NT 256: whole chunks
    assert not dsa_sel2g.takes(t(512))


def test_sel2g_dispatch_reads_the_table_in_either_form(monkeypatch):
    """With SEL2G on, dsa_satwf.satwf sends a call whose block table dsa_sel2g.takes to dsa_satwfg, whether the table
    comes positionally (models/mla.py) or by keyword; anything else, and every call with SEL2G off, goes to the call
    below it unchanged (keyword-only calls included: tests/test_dsa_fused_layer.py's comb dispatch)."""
    pytest.importorskip("torch")
    from trnrt.kernels import dsa_satwf, dsa_satwfg, dsa_sel2g

    monkeypatch.setattr(dsa_sel2g, "takes", lambda table: table == "p3072")
    monkeypatch.setattr(dsa_satwfg, "satwf", lambda *a, **k: ("g", a, k))
    monkeypatch.setattr(dsa_satwf, "_satwf_pre_sel2g", lambda *a, **k: ("pre", a, k))
    monkeypatch.setattr(dsa_satwf, "SEL2G", True)
    assert dsa_satwf.satwf(1, 2, 3, "p3072", 5, comb_a=0)[0] == "g"
    assert dsa_satwf.satwf(1, 2, 3, "p1024", comb_a=0)[0] == "pre"
    assert dsa_satwf.satwf(q=1, w=2, pkc=3, table="p3072")[0] == "g"
    monkeypatch.setattr(dsa_satwf, "SEL2G", False)
    assert dsa_satwf.satwf(1, 2, 3, "p3072", comb_a=0) == ("pre", (1, 2, 3, "p3072"), {"comb_a": 0})
    assert dsa_satwf.satwf(comb_a=0) == ("pre", (), {"comb_a": 0})


def test_the_copy_keeps_sel2s_score_pipeline_unwrapped():
    """dsa_shell's sel2 runs its indexer-score pipeline under nl.no_reorder (neuronx-cc 2.29's scheduler moves its engine
    work); dsa_sel2g, and dsa_sel2gc generated from it, keep it as it was, so the 3,072-page bucket's graph keys do not
    move. The generator removes the wrapper and refuses a source that does not carry exactly one."""
    m = _tool("make_sel2g")
    with open(m.SRC) as f:
        src = f.read()
    sel2 = src[src.index("    def dsa_shell_sel2_kernel(") :]
    assert sel2.count("with nl.no_reorder():") == 1
    out = m.transform(src)
    assert "no_reorder" not in out
    with pytest.raises(ValueError, match="expected one"):
        m.transform(src.replace("with nl.no_reorder():", "if True:"))
