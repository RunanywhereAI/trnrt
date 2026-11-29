"""The released GLM-5.3 config.json (tests/fixtures/GLM-5.3-config.json, zai-org/GLM-5.3 at revision
ba32f8c19c8738e2c57c71798c601d477a7bf844) through the family dispatch: 78 layers, 256 experts top 8, the indexer layer
pattern, the cache widths, FP8 block scales, the multi-token prediction fields (parsed, not built)."""

import json
import os

import pytest
import torch

from trnrt.models import families
from trnrt.models.config import ModelConfig

PATH = os.path.join(os.path.dirname(__file__), "fixtures", "GLM-5.3-config.json")


def _c() -> dict:
    with open(PATH) as f:
        return json.load(f)


def test_released_config_parses_through_the_dispatch():
    from trnrt.models.glm_moe_dsa import GlmMoeDsaConfig

    cfg = ModelConfig.from_config_dict(_c(), (154820, 154827, 154829))
    assert isinstance(cfg, GlmMoeDsaConfig) and cfg.architecture == "GlmMoeDsaForCausalLM"
    assert families.family(cfg.architecture) is families.GLM_MOE_DSA
    assert (cfg.num_layers, cfg.hidden_size, cfg.vocab_size, cfg.num_heads) == (78, 6144, 154880, 64)
    assert (cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size) == (256, 8, 2048)
    assert (cfg.n_shared_experts, cfg.routed_scaling_factor, cfg.norm_topk_prob) == (1, 2.5, True)
    assert (cfg.n_group, cfg.topk_group, cfg.router_scoring, cfg.router_bias) == (1, 1, "sigmoid", True)
    assert cfg.moe_layers == tuple(range(3, 78))  # layers 0..2 are dense
    assert cfg.intermediate_size == 12288 and cfg.rope_theta == 8_000_000.0
    assert cfg.eos_token_ids == (154820, 154827, 154829)


def test_indexer_layer_pattern():
    """layers 0-2 full, then full, shared, shared, shared repeating: 21 full layers (0, 1, 2 and every 4th from 6 to 74)."""
    cfg = ModelConfig.from_config_dict(_c())
    assert cfg.indexer_types == tuple(_c()["indexer_types"])
    full = [i for i, t in enumerate(cfg.indexer_types) if t == "full"]
    assert full[:5] == [0, 1, 2, 6, 10] and len(full) == 3 + 18 and full[-1] == 74
    assert all(s.mla.indexer.full == (t == "full") for s, t in zip(cfg.attn_layers, cfg.indexer_types))
    # the pattern is also what the schedule keys give when the explicit list is absent
    c = _c()
    del c["indexer_types"]
    assert ModelConfig.from_config_dict(c).indexer_types == cfg.indexer_types
    c["index_topk_pattern"] = "F" + "S" * 77
    assert ModelConfig.from_config_dict(c).indexer_types == ("full",) + ("shared",) * 77


def test_layer_shapes_and_cache_widths():
    cfg = ModelConfig.from_config_dict(_c())
    full, shared = cfg.attn_layers[0], cfg.attn_layers[3]
    m = full.mla
    assert (m.q_lora_rank, m.kv_lora_rank, m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim) == (
        2048,
        512,
        192,
        64,
        256,
    )
    assert (m.indexer.n_heads, m.indexer.head_dim, m.indexer.topk) == (32, 128, 2048)
    assert m.softmax_scale == pytest.approx(256**-0.5)
    # K = the 512-wide latent; V = the 64-wide rope key, plus the 128-wide indexer key on a layer with an indexer
    assert (full.head_dim, full.v_head_dim, shared.head_dim, shared.v_head_dim) == (512, 64 + 128, 512, 64)
    assert cfg.kv_bytes_per_token(torch.bfloat16) == (21 * (512 + 192) + 57 * (512 + 64)) * 2


def test_fp8_block_quantization_and_mtp_fields():
    cfg = ModelConfig.from_config_dict(_c())
    assert (cfg.quant_block, cfg.quant_expert_block, cfg.quant_blockwise) == (128, 128, True)
    assert "lm_head" in cfg.quant_ignored and "model.layers.36.mlp.gate" in cfg.quant_ignored
    assert cfg.is_quantized("model.layers.5.self_attn.q_b_proj") and not cfg.is_quantized("lm_head")
    assert cfg.is_quantized("model.layers.5.mlp.experts.gate_proj", expert=True)
    assert (cfg.mtp_layers, cfg.mtp_prefix, cfg.mtp_moe, cfg.mtp_index_share) == (1, "model.layers.78", True, True)


def test_unsupported_variants_are_refused():
    for key, val, msg in [
        ("rope_parameters", {"rope_theta": 1e4, "rope_type": "yarn", "factor": 4.0}, "rope scaling"),
        ("indexer_rope_interleave", False, "indexer_rope_interleave"),
        ("attention_bias", True, "attention_bias"),
        ("q_lora_rank", None, "q_lora_rank"),
        ("hidden_act", "gelu", "hidden_act"),
    ]:
        with pytest.raises(NotImplementedError, match=msg):
            ModelConfig.from_config_dict(dict(_c(), **{key: val}))
    c = _c()
    c["indexer_types"] = ["shared", *c["indexer_types"][1:]]
    with pytest.raises(ValueError, match="first layer"):
        ModelConfig.from_config_dict(c)
    with pytest.raises(NotImplementedError, match="quantization"):
        ModelConfig.from_config_dict(dict(_c(), quantization_config={"quant_method": "fp8", "fmt": "e4m3"}))


def test_truncated_keeps_the_indexer_types_in_step():
    cfg = ModelConfig.from_config_dict(_c()).truncated(5)
    assert cfg.num_layers == 5 and len(cfg.attn_layers) == 5 and cfg.indexer_types == tuple(_c()["indexer_types"][:5])
    assert cfg.moe_layers == (3, 4)


def test_an_explicit_zero_routed_scaling_factor_is_kept():
    """transformers multiplies every routed weight by routed_scaling_factor, zero included; only an absent or null
    field takes the default."""
    assert ModelConfig.from_config_dict(dict(_c(), routed_scaling_factor=0.0)).routed_scaling_factor == 0.0
    assert ModelConfig.from_config_dict(dict(_c(), routed_scaling_factor=None)).routed_scaling_factor == 1.0
    assert ModelConfig.from_config_dict(_c()).routed_scaling_factor == 2.5
