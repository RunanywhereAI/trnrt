"""The whole GLM-5.3 model (models/glm_moe_dsa.py) through the real dispatch (ModelConfig.from_pretrained, then
loader.load_model) against transformers 5.17.0 glm_moe_dsa, and driven through tests/family_harness.py's paged caches.

Reference: the reduced random fp32 model of tests/glm_moe_dsa_ref.py (6 layers, hidden 128, 4 heads, 8 experts top 2,
index_topk 8, indexer types full, full, shared, shared, full, shared), saved with save_pretrained and loaded back.
Prompt of 26 tokens in chunks of 7 (padded to 8), then 8 teacher-forced decode steps. Every position's logits must match
the reference within 1e-4 absolute (logits are of order 1 to 6; measured errors are ~1e-5), and greedy generation must
equal the reference's greedy token for token. tp=2 and tp=4 run the ranks as threads of this process with an in-process
all-reduce (tests/glm_moe_dsa_ref.py Ranks): attention heads, the experts' intermediate dimension and the dense MLP are
split over the ranks; the indexer and the latent are replicated."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.family_harness import Harness
from tests.glm_moe_dsa_ref import Ranks, quantize_checkpoint, reference_model
from trnrt.models.config import ModelConfig
from trnrt.models.loader import load_model

ATOL = 1e-4
PROMPT, DECODE = 26, 8


@pytest.fixture(scope="module")
def ref_dir(tmp_path_factory):
    ref = reference_model(seed=5)
    path = str(tmp_path_factory.mktemp("glm_moe_dsa_model"))
    ref.save_pretrained(path)
    return ref, path


def _ids(seed: int = 9) -> list[int]:
    return torch.randint(0, 95, (PROMPT + DECODE,), generator=torch.Generator().manual_seed(seed)).tolist()


def _logits(ref, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return ref(torch.tensor([ids])).logits[0]


def _run(model, ids: list[int]) -> torch.Tensor:
    """fp32 logits [len(ids), V] of every position: the prompt in padded chunks, then teacher-forced decode steps."""
    h = Harness(model, page_size=4, num_pages=64, seqs=2)
    parts = [h.prefill(ids[a : min(a + 7, PROMPT)], start=a, seq=1, bucket=8) for a in range(0, PROMPT, 7)]
    parts += [h.decode([ids[p]], [p], seqs=[1]) for p in range(PROMPT, len(ids))]
    return torch.cat(parts)


def _load(path: str, **kw):
    return load_model(path, ModelConfig.from_pretrained(path), torch.float32, torch.device("cpu"), 256, **kw)


def test_dispatch_builds_the_family_model(ref_dir):
    from trnrt.models.glm_moe_dsa import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    _, path = ref_dir
    cfg = ModelConfig.from_pretrained(path)
    assert isinstance(cfg, GlmMoeDsaConfig)
    model = _load(path)
    assert isinstance(model, GlmMoeDsaForCausalLM)
    assert not model.state_layers() and len(model.kv_layers()) == 6
    # K is the 32-wide latent; V the 16-wide rope key plus the 32-wide indexer key on the full layers
    assert [(k, v) for (k, v) in model.kv_shapes()] == [((1, 32), (1, 48))] * 2 + [((1, 32), (1, 16))] * 2 + [
        ((1, 32), (1, 48)),
        ((1, 32), (1, 16)),
    ]
    assert model.token_state_shapes() == [{}] * 6 and model.aux_kv_shapes() == []


def test_every_position_matches_at_tp1_and_greedy_is_identical(ref_dir):
    ref, path = ref_dir
    ids = _ids()
    want = _logits(ref, ids)
    got = _run(_load(path), ids)
    assert got.shape == want.shape == (PROMPT + DECODE, 96)
    torch.testing.assert_close(got, want, atol=ATOL, rtol=0)
    # greedy: the next token after every position, and a free-running greedy decode of 8 tokens
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    model = _load(path)
    h = Harness(model, page_size=4, num_pages=64, seqs=1)
    seq = ids[:PROMPT]
    logits = h.prefill(seq, start=0, seq=0, bucket=32)[-1]
    out, expect = [], list(seq)
    for _ in range(DECODE):
        nxt = int(logits.argmax())
        assert nxt == int(_logits(ref, expect)[-1].argmax())
        out.append(nxt)
        expect.append(nxt)
        logits = h.decode([nxt], [len(expect) - 1], seqs=[0])[0]
    assert len(out) == DECODE


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_ranks_match_the_reference(ref_dir, tp):
    """tp ranks in threads, each its own shard and caches: attention heads 4 / tp per rank, expert intermediate 32 / tp,
    dense intermediate 192 / tp. Every rank's logits (the all-reduced ones) match the reference within 1e-4."""
    ref, path = ref_dir
    ids = _ids(10)
    want = _logits(ref, ids)
    ranks = Ranks(tp)
    models = [_load(path, tp_rank=r, tp_size=tp) for r in range(tp)]
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
        assert m.layers[0].nh == 4 // tp
    outs = ranks.run(lambda r: _run(models[r], ids))
    for o in outs:
        torch.testing.assert_close(o, want, atol=ATOL, rtol=0)
    assert torch.equal(outs[0].argmax(-1), want.argmax(-1))


def test_vocab_parallel_head_at_tp2(ref_dir):
    ref, path = ref_dir
    ids = _ids(11)
    want = _logits(ref, ids)
    ranks = Ranks(2)
    models = [_load(path, tp_rank=r, tp_size=2, vocab_parallel=True) for r in range(2)]
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
    for o in ranks.run(lambda r: _run(models[r], ids)):
        torch.testing.assert_close(o, want, atol=ATOL, rtol=0)


def test_experts_saved_fused_load_the_same(ref_dir, tmp_path):
    """transformers 5 can save the experts fused (mlp.experts.gate_up_proj [E, 2I, H], gate rows first, and
    mlp.experts.down_proj [E, H, I]); the loader takes that form as well as one tensor per expert."""
    ref, path = ref_dir
    w = load_file(os.path.join(path, "model.safetensors"))
    for i in (2, 3, 4, 5):
        p = f"model.layers.{i}.mlp.experts."
        gu = [torch.cat([w.pop(f"{p}{e}.gate_proj.weight"), w.pop(f"{p}{e}.up_proj.weight")]) for e in range(8)]
        w[p + "gate_up_proj"] = torch.stack(gu).contiguous()
        w[p + "down_proj"] = torch.stack([w.pop(f"{p}{e}.down_proj.weight") for e in range(8)]).contiguous()
    save_file(w, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json")) as f:
        (tmp_path / "config.json").write_text(f.read())
    ids = _ids(12)
    torch.testing.assert_close(_run(_load(str(tmp_path)), ids), _logits(ref, ids), atol=ATOL, rtol=0)


@pytest.mark.parametrize(
    ("block", "tp", "keep_fp8"),
    [
        (32, 1, False),  # dequantized when loaded: the same arithmetic as the reference's dequantized weights
        (128, 1, False),  # 128 x 128 tiles, every weight smaller than one tile in some dimension
        (32, 4, False),  # shards inside one tile or across tile edges
        (32, 1, True),  # FP8 kept, dequantized in the graph; values past e4m3's 240 are halved with their scale doubled
        (32, 2, True),
    ],
)
def test_fp8_block_scaled_checkpoint(ref_dir, tmp_path, block, tp, keep_fp8):
    """A tiny checkpoint quantized to FP8 e4m3 with block x block scales (as the released one is, block 128) loads and
    matches the transformers model holding the dequantized weights: fp32 logits of every position within 1e-4 (measured
    1e-5), greedy tokens equal."""
    _, path = ref_dir
    fp8, deq = str(tmp_path / "fp8"), str(tmp_path / "deq")
    assert quantize_checkpoint(path, fp8, deq, block) == 6 * 5 + 3 * 2 + 2 * 3 + 4 * (
        8 * 3 + 3
    )  # attention, indexers, dense MLPs, experts
    from transformers import GlmMoeDsaForCausalLM

    ref = GlmMoeDsaForCausalLM.from_pretrained(deq, dtype=torch.float32).eval()
    ids = _ids(13)
    want = _logits(ref, ids)
    cfg = ModelConfig.from_pretrained(fp8)
    assert (cfg.quant_block, cfg.quant_blockwise) == (block, True)
    ranks = Ranks(tp)
    models = [_load(fp8, tp_rank=r, tp_size=tp, keep_fp8=keep_fp8) for r in range(tp)]
    m0 = models[0].layers[2]
    assert (m0.w_gu.dtype == torch.float8_e4m3fn) == keep_fp8 and (m0.w_gu_scale is not None) == keep_fp8
    assert (models[0].layers[0].q_b.dtype == torch.float8_e4m3fn) == keep_fp8
    assert models[0].layers[0].idx_wproj.dtype == torch.float32  # weights_proj is never quantized
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
    outs = ranks.run(lambda r: _run(models[r], ids))
    torch.testing.assert_close(outs[0], want, atol=ATOL, rtol=0)
    assert torch.equal(outs[0].argmax(-1), want.argmax(-1))


def test_mtp_is_refused(ref_dir):
    _, path = ref_dir
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        _load(path, mtp=True)


def test_a_missing_tensor_is_named(ref_dir, tmp_path):
    _, path = ref_dir
    w = load_file(os.path.join(path, "model.safetensors"))
    del w["model.layers.3.self_attn.kv_b_proj.weight"]
    save_file(w, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    (tmp_path / "config.json").write_text((Path(path) / "config.json").read_text())
    with pytest.raises(KeyError, match="layer 3"):
        _load(str(tmp_path))


def test_tp_that_does_not_divide_is_refused(ref_dir):
    _, path = ref_dir
    with pytest.raises(ValueError, match="does not divide"):
        _load(path, tp_rank=0, tp_size=3)


def test_dequant_blocks_with_a_partial_last_block():
    """K = 48 in blocks of 32: two scale columns, the second covering 16 columns (quant.dequant would read the block as
    24 wide)."""
    from trnrt.models.glm_moe_dsa import dequant_blocks

    w = torch.arange(2 * 48, dtype=torch.float32).view(2, 48)
    s = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
    got = dequant_blocks(w, s, torch.float32, 32)
    want = w * torch.cat([s[:, :1].expand(2, 32), s[:, 1:].expand(2, 16)], dim=1)
    assert torch.equal(got, want)
    assert torch.equal(dequant_blocks(w, None, torch.float32, 32), w)


def test_dequant_blocks_mixed_pieces_of_a_fused_weight():
    """concat_parts with one piece FP8 and one not: all dequantized, with the configured block width."""
    from trnrt.models.glm_moe_dsa import concat_parts

    w = torch.arange(2 * 48, dtype=torch.float32).view(2, 48).to(torch.float8_e4m3fn)
    s = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
    plain = torch.ones(3, 48)
    full = torch.cat([s[:, :1].expand(2, 32), s[:, 1:].expand(2, 16)], dim=1)
    for parts in ([(w, s), (plain, None)], [(plain, None), (w, s)]):
        got, scale = concat_parts(parts, 32)
        assert scale is None and got.shape == (5, 48)
        quantized = got[:2] if parts[0][1] is not None else got[3:]
        assert torch.equal(quantized, w.float() * full)
    both, scale = concat_parts([(w, s), (w, s)], 32)
    assert both.dtype == torch.float8_e4m3fn and scale.shape == (4, 2)


def test_a_fused_weight_with_one_unquantized_piece_loads(ref_dir, tmp_path):
    """A checkpoint that leaves one projection of a fused pair unquantized (an expert's up_proj, another expert's
    gate_proj, an attention layer's kv_a_proj_with_mqa beside an FP8 q_a_proj) loads, and matches the transformers model
    holding the dequantized weights (block 32, fp32, atol 1e-4)."""
    from transformers import GlmMoeDsaForCausalLM

    _, path = ref_dir
    fp8, deq = str(tmp_path / "fp8"), str(tmp_path / "deq")
    quantize_checkpoint(path, fp8, deq, 32)
    w, d = load_file(os.path.join(fp8, "model.safetensors")), load_file(os.path.join(deq, "model.safetensors"))
    for name in (
        "model.layers.2.mlp.experts.0.up_proj",
        "model.layers.2.mlp.experts.1.gate_proj",
        "model.layers.0.self_attn.kv_a_proj_with_mqa",
        "model.layers.1.mlp.up_proj",
    ):
        w[name + ".weight"] = d[name + ".weight"]
        del w[name + ".weight_scale_inv"]
    save_file(w, os.path.join(fp8, "model.safetensors"), metadata={"format": "pt"})
    ref = GlmMoeDsaForCausalLM.from_pretrained(deq, dtype=torch.float32).eval()
    ids = _ids(14)
    torch.testing.assert_close(_run(_load(fp8), ids), _logits(ref, ids), atol=ATOL, rtol=0)
