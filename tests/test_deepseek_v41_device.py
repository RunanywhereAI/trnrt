"""DeepSeek-V4.1-Flash's device forms, on the CPU: the shapes and host inputs a Trainium2 run needs, each pinned by a test
that fails on the form it replaced (the forms themselves were measured on trn2; these tests check that the host side and
the CPU arithmetic are what that measurement assumed).

- a prefill chunk's padding rows sit at the chunk's first position (ModelRunner.prefill, the model's PAD_AT_CHUNK_START),
  where they see a key; at position 0 a padding row of a chunk past the window sees none.
- Engram's n-gram ids are hashed on the host (the model's host_ids) and reach the graphs as ngram_ids; the engine steps
  the model without overlap, so every input token is on the host when its ids are hashed.
- Engram's key and value are two products with weights transposed at load, never a split of one product.
- above 512 rows (a prefill chunk) the mHC collapse and expand sum one stream at a time, with no [rows, hc, hc, dim]
  temporary; a decode step keeps the broadcast form.
- the deferred cache writes are one plain index_copy_ per tensor (no amax scatter): every destination a flush names twice
  takes equal values, or is a null-page slot nothing reads.
- every graph compiles with -O1 after the platform's arguments, and a prefill graph with the 30M instruction limit too
  (the model's extra_compiler_args, applied by the runner per graph kind and rows); a model without the hook, or whose
  hook returns nothing, compiles every graph with the arguments it had.

The checkpoint is tests/dsv41_engine_util.py's tiny released-format model with Engram (6 layers, window 16), in full
precision (TRNRT_DSV41_QUANTIZE=0, the dsv41 build's).
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from tests import dsv41_engine_util as U
from tests.test_deepseek_v41_engine import engine, prompts
from trnrt.engine.request import SamplingParams
from trnrt.models.plain import PlainDecoder


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(autouse=True)
def full_precision(monkeypatch):
    monkeypatch.setenv("TRNRT_DSV41_QUANTIZE", "0")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("dsv41_device")
    state, args = U.make(path, seed=3)
    return str(path), state, args


# ---------------------------------------------------------------------------------------- padding rows
def prefill_positions(eng, prompt):
    """[(start, live rows, the positions argument)] of every prefill call the runner makes for one request."""
    calls, spans = [], []
    exec_, prefill = eng.runner._exec, eng.runner.prefill

    def spy_exec(name, key, host_args):
        if name == "prefill":
            calls.append(np.array(host_args[1]))
        return exec_(name, key, host_args)

    def spy_prefill(s):
        spans.append((s.start, s.num_tokens))
        return prefill(s)

    eng.runner._exec, eng.runner.prefill = spy_exec, spy_prefill
    eng.generate([prompt], SamplingParams(temperature=0.0, max_new_tokens=1, ignore_eos=True))
    return [(s, n, pos) for (s, n), pos in zip(spans, calls, strict=True)]


def test_padding_rows_sit_at_the_chunks_first_position(tiny):
    """A 29-token prompt in chunks of 8 (bucket 8): chunks start at 0, 8, 16 and 24, the last with 5 live rows and 3
    padding rows, which take position 24, not 0. Chunk 0's padding stays at 0, its own first position."""
    path, _, _ = tiny
    eng = engine(path, max_prefill_tokens=8, prefill_token_buckets=(8,))
    got = prefill_positions(eng, prompts((29,), 1)[0])
    assert [(s, n) for s, n, _ in got] == [(0, 8), (8, 8), (16, 8), (24, 5)]
    for s, n, pos in got:
        np.testing.assert_array_equal(pos[:n], np.arange(s, s + n))
        np.testing.assert_array_equal(pos[n:], np.full(8 - n, s))
    got = prefill_positions(engine(path, max_prefill_tokens=8, prefill_token_buckets=(8,)), prompts((5,), 2)[0])
    np.testing.assert_array_equal(got[0][2], [0, 1, 2, 3, 4, 0, 0, 0])


def test_the_detector_reads_position_zero_when_the_model_does_not_ask(tiny, monkeypatch):
    """The positive control: without the model's attribute (every other family's case) the same spy reads the padding
    rows of the last chunk at 0."""
    from trnrt.models.dsv41_engine import DeepseekV41ForCausalLM

    monkeypatch.setattr(DeepseekV41ForCausalLM, "PAD_AT_CHUNK_START", False)
    path, _, _ = tiny
    got = prefill_positions(engine(path, max_prefill_tokens=8, prefill_token_buckets=(8,)), prompts((29,), 1)[0])
    s, n, pos = got[-1]
    assert (s, n) == (24, 5)
    np.testing.assert_array_equal(pos[n:], np.zeros(3))


def test_only_deepseek_asks_for_it():
    """GLM-5.3-Flash's decoder and the other families' base class keep their padding at 0: their host inputs are as
    before."""
    from trnrt.models.decoder import DecoderForCausalLM
    from trnrt.models.dsv41_engine import DeepseekV41ForCausalLM

    assert not hasattr(DecoderForCausalLM, "PAD_AT_CHUNK_START") and not hasattr(PlainDecoder, "PAD_AT_CHUNK_START")
    assert DeepseekV41ForCausalLM.PAD_AT_CHUNK_START is True


@pytest.mark.parametrize("pad_at_start", [True, False])
def test_every_prefill_row_sees_a_key_only_with_padding_at_the_chunks_start(tiny, monkeypatch, pad_at_start):
    """What the position is for: in the 29-token prompt's last chunk (start 24, past the 16-token window) a padding row
    at position 0 sees no key in the window-only layer, a fully masked row (the device returned NaN for it); at
    position 24 every row of every layer's attention sees one. The logits of the live rows are the same either way on the
    CPU, which handles a fully masked row."""
    from trnrt.models import dsv41_attn as A
    from trnrt.models.dsv41_engine import DeepseekV41ForCausalLM

    monkeypatch.setattr(DeepseekV41ForCausalLM, "PAD_AT_CHUNK_START", pad_at_start)
    blind = []
    real = A.attend

    def spy(q, keys, mask, sink, scale):
        if mask.shape[1] > 1:  # a prefill chunk's rows
            blind.append(int((~mask.any(-1)).sum()))
        return real(q, keys, mask, sink, scale)

    monkeypatch.setattr(A, "attend", spy)
    path, state, _ = tiny
    p = prompts((29,), 1)[0]
    (r,) = engine(path, max_prefill_tokens=8, prefill_token_buckets=(8,)).generate(
        [p], SamplingParams(temperature=0.0, max_new_tokens=3, ignore_eos=True)
    )
    assert r.output_ids == U.greedy(U.reference(state), p, 3)
    assert (sum(blind) == 0) == pad_at_start, blind


# --------------------------------------------------------------------------------------- Engram host ids
def test_the_engine_steps_a_model_with_host_ids_without_overlap(tiny):
    """Every step is read back before the next is scheduled (no step in flight after step()), so a decode row's input
    token is known on the host: with overlap the newest token is still on the device, and the host hash refuses it.
    Greedy tokens of two requests decoding together equal the reference's."""
    path, state, _ = tiny
    eng = engine(path)
    assert eng.runner.host_ids is not None
    ps = prompts((9, 14), 3)
    reqs = [eng.add_request(p, SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)) for p in ps]
    while eng.has_work():
        eng.step()
        assert eng._inflight is None
    for p, r in zip(ps, reqs, strict=True):
        assert r.output_ids == U.greedy(U.reference(state), p, 6)


def test_a_call_without_the_host_ids_is_refused(tiny):
    """The Engram layers' rows come only from the host's ids: a call without them is refused, never run without their
    contribution."""
    from tests.test_deepseek_v41_engine import load

    path, _, _ = tiny
    model = load(path)
    with pytest.raises(ValueError, match="need ngram_ids"):
        model.prep_prefill(torch.tensor([3, 4]), torch.tensor([0, 1]), torch.tensor([1]))
    assert not hasattr(model, "_engram_ids") and len(model.state_layers()) == 1  # no in-graph hash, no history row


def test_engrams_key_and_value_are_two_products_of_weights_transposed_at_load(tiny):
    """The loaded model's Engram gate, traced: two matmuls, no split of one product (which lowered to slices of the
    flattened rows on a Neuron device, right only for row 0) and no transpose of a weight (wkv is held transposed, its own
    weight emptied). The values are the one product's: the reference tests through the engine cover them."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from tests.test_deepseek_v41_engine import load

    path, _, _ = tiny
    model = load(path)
    eng = next(b.engram for b in model.layers if b.engram is not None)
    assert eng.wkv.weight.numel() == 0 and eng.wk_t.shape == (eng.width, eng.hc * eng.dim)
    h, rows = torch.randn(2, 3, eng.hc, eng.dim), torch.randn(2, 3, eng.width)

    def gate(h, r):  # a plain function: make_fx counts a bound method's self among the traced arguments
        return eng.add_lookup(h, r)

    g = make_fx(gate)(h, rows)
    ops = [str(n.target) for n in g.graph.nodes if n.op == "call_function"]
    assert not [o for o in ops if "split" in o or o.startswith(("aten.t.", "aten.transpose", "aten.permute"))], ops
    assert sum(o.startswith(("aten.mm", "aten.matmul", "aten.bmm")) for o in ops) == 2, ops


# ------------------------------------------------------------------------------------------ compiler arguments
class _Layer:
    moe = False


class _StubModel:
    """What ModelRunner.__init__ and _piecewise ask of a model, every graph a trivial function; `hook` is its
    extra_compiler_args (None: no such method, GLM-5.3-Flash's case)."""

    window = None
    tp_rank = 0
    prefill_sp = False

    def __init__(self, hook):
        self.layers = [_Layer(), _Layer()]
        if hook is not None:
            self.extra_compiler_args = hook

    def parameters(self):
        return iter(())

    def kv_shapes(self):
        return [((1, 4), (1, 4))]

    def bind_kv_cache(self, *a, **k):
        pass

    def token_state_shapes(self):
        return [{}]

    def aux_kv_shapes(self):
        return []

    def bind_aux_kv(self, caches):
        pass

    def state_layers(self):
        return []

    def layer_kind(self, i):
        return ("stub", i)

    def layer_tensors(self, i):
        return ()

    def group_fn(self, idxs):
        def run(h, *a, state_slot=None, mixed=None):
            return h + 1

        return run

    def prep_prefill(self, input_ids, positions, block_table, swa_table=None, swa_first=None, ngram_ids=None):
        return input_ids.float().unsqueeze(-1), {None: (torch.zeros(1), block_table)}

    def post_prefill(self, h, *a):
        return h[:1]

    forward_prefill = PlainDecoder.forward_prefill  # its signature: the runner binds a prefill call's arguments by it

    def forward_decode(self, input_ids, *a, **k):
        return input_ids.float()


def compiled_args(monkeypatch, hook):
    """{graph: neuronx-cc arguments} of a runner built on the meta device (a capture's path) for a stub model with
    `hook`, after one decode call of 2 rows and one prefill call of 8; torch.compile is a recorder."""
    from trnrt.config import EngineConfig
    from trnrt.engine import model_runner as mr

    seen = []

    def fake_compile(f, **kw):
        name = getattr(f, "__name__", "?")
        seen.append((name, list(kw["options"]["compiler_args"])))
        return f

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(mr, "neuronx_cc_args", lambda kv_dtype, fp8_weights=False: ["--platform", "--model-type=t"])
    ecfg = EngineConfig(model_path="m", page_size=4, max_num_seqs=2, max_model_len=64, max_prefill_tokens=8)
    runner = mr.ModelRunner(_StubModel(hook), types.SimpleNamespace(), ecfg, 8, torch.device("meta"))
    runner._decode(torch.zeros(2, dtype=torch.long))
    z = torch.zeros(8, dtype=torch.long)
    runner._prefill(z, z, torch.zeros(2, dtype=torch.long), z, torch.zeros(1, dtype=torch.long), *[None] * 7)
    return seen


def test_the_runner_compiles_deepseeks_graphs_with_its_arguments(monkeypatch):
    """The decode graph with -O1 after the platform's and the model type's arguments; the prefill call's prep, layer
    runs and post with -O1 and the instruction limit; each graph compiled once."""
    from trnrt.models.dsv41_engine import PREFILL_INSTRUCTION_LIMIT, DeepseekV41ForCausalLM

    seen = compiled_args(monkeypatch, lambda kind, rows: DeepseekV41ForCausalLM.extra_compiler_args(None, kind, rows))
    base = ["--platform", "--model-type=t"]
    assert ("forward_decode", [*base, "-O1"]) in seen
    pre = [a for n, a in seen if n != "forward_decode"]  # the prep, 2 layer runs and the post
    assert len(pre) == 4 and all(a == [*base, "-O1", PREFILL_INSTRUCTION_LIMIT] for a in pre), seen


@pytest.mark.parametrize("hook", ["none", "empty"])
def test_a_model_without_extra_arguments_compiles_every_graph_as_before(monkeypatch, hook):
    """GLM-5.3-Flash's decoder has no hook, and the other families' base class returns nothing: every graph takes the
    platform's and the model type's arguments only, so no compile key moves."""
    from trnrt.models.decoder import DecoderForCausalLM

    assert not hasattr(DecoderForCausalLM, "extra_compiler_args")
    assert PlainDecoder.extra_compiler_args(None, "prefill", 1024) == ()
    seen = compiled_args(monkeypatch, None if hook == "none" else (lambda kind, rows: ()))
    assert len(seen) == 5 and all(a == ["--platform", "--model-type=t"] for _, a in seen), seen


def test_the_hook_sees_the_graph_kind_and_its_rows_and_compiles_once_per_argument_set():
    """model_compile: kind from kind_of, rows from the call (decode B, verify B x Q, prefill C), one compile per distinct
    argument tuple, the compiled function reused after."""
    from trnrt.engine.model_runner import graph_rows, model_compile

    asked, made = [], []

    def hook(kind, rows):
        asked.append((kind, rows))
        return ("-O1",) if rows >= 2 else ()

    def compile_with(f, extra):
        made.append(extra)
        return f

    fn = model_compile(hook, compile_with, lambda f: "decode")(lambda x: x + 1)
    for b in (1, 2, 4, 2, 1):
        fn(torch.zeros(b))
    assert asked == [("decode", b) for b in (1, 2, 4, 2, 1)] and made == [[], ["-O1"]]
    assert graph_rows("verify", (torch.zeros(4, 3),)) == 12 and graph_rows("prefill", (torch.zeros(1024, 8),)) == 1024


# ------------------------------------------------------------------------------------------------ lean mHC
def _mhc_inputs(rows, hc=4, D=64, dtype=torch.float32):
    g = torch.Generator().manual_seed(rows)
    return (
        torch.randn(1, rows, hc, D, generator=g).to(dtype),  # the streams
        torch.rand(1, rows, hc, generator=g),  # pre
        torch.randn(1, rows, D, generator=g).to(dtype),  # a sublayer's output
        2 * torch.rand(1, rows, hc, generator=g),  # post
        torch.rand(1, rows, hc, hc, generator=g),  # comb
    )


@pytest.mark.parametrize("rows", [513, 1024])
def test_the_lean_mhc_forms_compute_the_broadcast_forms_values(rows):
    """fp32 streams: the lean forms equal the broadcast formulas within fp32 rounding of a four-term sum."""
    from trnrt.models import deepseek_v41 as D

    h, pre, x, post, comb = _mhc_inputs(rows)
    want_c = torch.sum(pre.unsqueeze(-1) * h, dim=-2)
    want_e = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * h.unsqueeze(-2), dim=-3)
    torch.testing.assert_close(D.hc_collapse(h, pre), want_c, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(D.hc_expand(x, h, post, comb), want_e, rtol=1e-6, atol=1e-6)


def _shapes(fn, *args):
    from torch.fx.experimental.proxy_tensor import make_fx

    g = make_fx(fn)(*args)
    return [tuple(n.meta["val"].shape) for n in g.graph.nodes if n.op == "call_function" and "val" in n.meta]


@pytest.mark.parametrize("rows", [512, 1024])
def test_a_prefill_chunk_has_no_stream_by_stream_temporary(rows):
    """Traced: above 512 rows no [.., hc, hc, D] temporary in the expand and no [.., hc, D] fp32 product in the
    collapse (the broadcast forms' spill on the device); at 512 rows and below, the decode steps' broadcast form, as it
    was."""
    from trnrt.models import deepseek_v41 as D

    h, pre, x, post, comb = _mhc_inputs(rows, dtype=torch.bfloat16)
    expand, collapse = _shapes(D.hc_expand, x, h, post, comb), _shapes(D.hc_collapse, h, pre)
    wide = (1, rows, 4, 4, 64) in expand
    product = sum(s == (1, rows, 4, 64) for s in collapse) > 0
    assert (wide, product) == ((False, False) if rows > D.HC_LEAN_ROWS else (True, True)), (expand, collapse)


# ----------------------------------------------------------------------------------------------- the flush
def test_the_flush_graph_is_index_copies_only(tiny):
    """A traced flush holds index_copy (and the concatenations), no scatter_reduce: the combined write is the form that
    ran right on trn2, and the amax scatter's lowering there is unknown."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from tests.test_deepseek_v41_engine import staged_caches

    def flush(target):
        staged_caches(target).flush()
        return target

    ops = {str(n.target) for n in make_fx(flush)(torch.zeros(6, 2)).graph.nodes if n.op == "call_function"}
    assert any("index_copy" in o for o in ops) and not any("scatter" in o for o in ops), ops


def test_a_destination_a_flush_names_twice_takes_equal_values_or_is_a_null_page_slot(tiny, monkeypatch):
    """The flush's invariant (EngineCaches.flush), on the real calls: chunked prefill with padding and an in-chunk
    checkpoint, the warmup's prefill (state row 0 for its row and its checkpoint), decode at B = 2 and 3, and a padded
    batch of 3 (state row 0, a null-page slot). Within each tensor's queue, a destination named twice either carries
    bit-equal rows every time, or is a slot of the null page (rows below page_size of a paged tensor)."""
    from tests.family_harness import Harness
    from tests.test_deepseek_v41_engine import load
    from trnrt.models import dsv41_engine as E

    path, _, _ = tiny
    real = E.EngineCaches.flush
    checked = {"state": 0, "null page": 0}

    def check(self):
        for tag, (_, slots, vals) in self._pending.items():
            slot, val = torch.cat(slots), torch.cat(vals)
            for d in slot.unique():
                rows = val[slot == d]
                if len(rows) < 2:
                    continue
                if tag.startswith(("comp:", "index_k:")):  # a paged tensor: a dead piece's null-page slot
                    assert int(d) < self.ps, (tag, int(d))
                    checked["null page"] += 1
                else:
                    assert all(torch.equal(rows[0], r) for r in rows[1:]), (tag, int(d))
                    checked["state"] += 1
        real(self)

    monkeypatch.setattr(E.EngineCaches, "flush", check)
    h = Harness(load(path), page_size=4, num_pages=64, seqs=3, ckpt_rows=2)
    seqs = prompts((17, 12, 9), 31)
    for s, ids in enumerate(seqs):
        h.prefill(ids[:7], seq=s, bucket=8)
        h.prefill(ids[7:], start=7, seq=s, bucket=16, ckpt=(4, 4) if s == 0 else None)
    h.prefill([0] * 8, seq=0, row=0, bucket=8, ckpt=(8, 0))  # the warmup's form: row 0 for both
    cur = [len(ids) for ids in seqs]
    for b in (2, 3):
        h.decode([5 + s for s in range(b)], cur[:b], seqs=list(range(b)))
        cur[:b] = [c + 1 for c in cur[:b]]
    pos = torch.tensor([cur[0], cur[1], 0])
    table = torch.zeros(3, 8, dtype=torch.int64)
    for b in range(2):
        table[b, : len(h.pages(b)[:8])] = torch.tensor(h.pages(b)[:8])
    slot = torch.stack([h._slots(b, pos[b : b + 1])[0] for b in range(2)] + [torch.tensor(1)])
    ngram = h.ngram([(0, cur[0], [3]), (1, cur[1], [4])], 3)
    h.model.decode_logits(torch.tensor([3, 4, 0]), pos, table, pos + 1, slot, torch.tensor([1, 2, 0]), **ngram)
    assert checked["state"] > 0 and checked["null page"] > 0, checked  # both cases occur
