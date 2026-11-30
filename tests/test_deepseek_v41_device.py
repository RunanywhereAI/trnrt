"""DeepSeek-V4.1-Flash's device forms, on the CPU: the shapes and host inputs a Trainium2 run needs, each pinned by a test
that fails on the form it replaced (the forms themselves were measured on trn2; these tests check that the host side and
the CPU arithmetic are what that measurement assumed).

- a prefill chunk's padding rows sit at the chunk's first position (ModelRunner.prefill, the model's PAD_AT_CHUNK_START),
  where they see a key; at position 0 a padding row of a chunk past the window sees none.
- Engram's n-gram ids are hashed on the host (the model's host_ids) and reach the graphs as ngram_ids; the engine steps
  the model without overlap, so every input token is on the host when its ids are hashed.
- Engram's key and value are two products with weights transposed at load, never a split of one product.

The checkpoint is tests/dsv41_engine_util.py's tiny released-format model with Engram (6 layers, window 16), in full
precision (TRNRT_DSV41_QUANTIZE=0, the dsv41 build's).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests import dsv41_engine_util as U
from tests.test_deepseek_v41_engine import engine, prompts
from trnrt.engine.request import SamplingParams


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
    from trnrt.models.plain import PlainDecoder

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
