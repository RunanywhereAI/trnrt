"""GLM-5.3 (`glm_moe_dsa`, GlmMoeDsaForCausalLM): the text model, experimental.

78 layers over one residual stream (no hyper-connections), each a pre-norm block: multi-head latent attention with
RoPE and a DSA lightning indexer (models/mla_rope.py), then an MLP. The first 3 layers (mlp_layer_types) have a dense
SwiGLU MLP of intermediate_size 12288; the others a mixture of 256 routed experts (sigmoid scores plus a selection
bias, top 8, routed_scaling_factor 2.5, normalised top-k weights) of moe_intermediate_size 2048 and one shared expert.
IndexShare: layers whose indexer_types entry is "shared" reuse the token selection of the nearest earlier "full"
layer. The checkpoint's weights are FP8 e4m3 with 128 x 128 block scales (weight_scale_inv). The multi-token
prediction layer (model.layers.78, num_nextn_predict_layers) is parsed but not built: the model refuses mtp=True.

Numerics follow transformers v5.17.0 src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py and its
configuration_glm_moe_dsa.py; the checkpoint is zai-org/GLM-5.3 at revision ba32f8c19c8738e2c57c71798c601d477a7bf844
(the GLM-5.3 License; config.json: https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json).

Parallelism (models/plain.py): attention heads split over the tp ranks, every expert's and the dense MLP's
intermediate dimension split over the ranks, one all-reduce after the attention output and one after the MLP (routed
and shared experts summed first). The MoE here is the torch expert path: the experts a call routes to are looped over
on the host, so it is a CPU path; a device kernel for it is a separate piece of work.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from . import mla_rope, plain
from .config import AttnSpec, ModelConfig
from .mla_rope import IndexerSpec, RopeMLASpec
from .plain import part
from .quant import FP8, fit_e4m3_max, quantize_fp8_rows

ARCHITECTURES = ("GlmMoeDsaForCausalLM",)


@dataclass(frozen=True)
class GlmMoeDsaConfig(ModelConfig):
    """ModelConfig plus what only this family has. Each layer's MLA and indexer shape is in its `attn_layers` spec
    (AttnSpec.mla, a mla_rope.RopeMLASpec); the cache of every layer is one latent "head", so the generic
    kv_bytes_per_token (K width + V width per layer) is right as it is."""

    indexer_types: tuple[str, ...] = ()  # per layer: "full" runs its own indexer, "shared" reuses the previous full one
    mtp_index_share: bool = False  # index_share_for_mtp_iteration (parsed; the MTP layer is not built)

    def truncated(self, n: int) -> "GlmMoeDsaConfig":
        return dataclasses.replace(
            super().truncated(n), indexer_types=self.indexer_types[:n]
        )


def indexer_types(c: dict, n: int) -> list[str]:
    """Each layer's indexer type, by GlmMoeDsaConfig.__post_init__'s rule: the explicit indexer_types, else
    index_topk_pattern ("F" / "S" characters or a list), else "full" every index_topk_freq layers from
    index_skip_topk_offset on."""
    if c.get("indexer_types"):
        return list(c["indexer_types"])
    pattern = c.get("index_topk_pattern")
    if pattern is not None:
        return [{"F": "full", "S": "shared"}[x] for x in pattern] if isinstance(pattern, str) else list(pattern)
    freq, offset = max(c.get("index_topk_freq", 1), 1), c.get("index_skip_topk_offset", 2)
    return ["full" if (max(i - offset + 1, 0) % freq) == 0 else "shared" for i in range(n)]


def config_from_hf(cls, c: dict, eos_ids: tuple[int, ...] = ()) -> GlmMoeDsaConfig:
    """The ModelConfig of a GlmMoeDsaForCausalLM config.json already read (keys of GlmMoeDsaConfig)."""
    n = c["num_hidden_layers"]
    if c.get("hidden_act", "silu") != "silu":
        raise NotImplementedError(f"hidden_act {c.get('hidden_act')!r}")
    if c.get("attention_bias", False):
        raise NotImplementedError("attention_bias")
    if c.get("q_lora_rank") is None:
        raise NotImplementedError("glm_moe_dsa without q_lora_rank")
    if c.get("scoring_func", "sigmoid") != "sigmoid" or c.get("topk_method", "noaux_tc") != "noaux_tc":
        raise NotImplementedError("only sigmoid / noaux_tc routing (GlmMoeDsaTopkRouter)")
    if not c.get("indexer_rope_interleave", True):
        raise NotImplementedError("indexer_rope_interleave=false (the indexer applies interleaved RoPE)")
    rp = dict(c.get("rope_parameters") or {})
    rp.setdefault("rope_theta", c.get("rope_theta", 10000.0))
    if rp.get("rope_type", "default") != "default":
        raise NotImplementedError(f"rope scaling {rp['rope_type']!r} (default RoPE only)")
    types = indexer_types(c, n)
    if len(types) != n or any(t not in ("full", "shared") for t in types):
        raise ValueError(f"indexer_types must name each of the {n} layers 'full' or 'shared', got {types}")
    if types[0] != "full":
        raise ValueError("the first layer must run its own indexer (indexer_types[0] == 'full')")
    heads = c["num_attention_heads"]
    dn, dr, dv, r = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"]
    di = c.get("index_head_dim", 128)
    if di < dr:
        raise ValueError("index_head_dim must cover the rope dims")
    theta = float(rp["rope_theta"])
    scale = (dn + dr) ** -0.5
    specs = []
    for i in range(n):
        d = IndexerSpec(c.get("index_n_heads", 32), di, c.get("index_topk", 2048), types[i] == "full")
        m = RopeMLASpec(c["q_lora_rank"], r, dn, dr, dv, scale, d)
        kw, vw = mla_rope.cache_widths(m)
        specs.append(AttnSpec(heads, 1, kw, vw, dr, theta, scale, mla=m))
    experts = c.get("n_routed_experts") or 0
    mlp = c.get("mlp_layer_types")
    if mlp is None:
        dense = min(c.get("first_k_dense_replace", 3), n)
        mlp = ["dense"] * dense + ["sparse"] * (n - dense)
    k = int(c.get("num_nextn_predict_layers") or 0)
    mtp = dict(mtp_layers=k, mtp_prefix=f"model.layers.{n}", mtp_moe=bool(experts)) if k else {}
    e = c.get("eos_token_id")
    eos = eos_ids or ((e,) if isinstance(e, int) else tuple(e or ()))
    return GlmMoeDsaConfig(
        architecture=c["architectures"][0], vocab_size=c["vocab_size"], hidden_size=c["hidden_size"],
        intermediate_size=c["intermediate_size"], num_layers=n, num_heads=heads, num_kv_heads=1, head_dim=r,
        rms_norm_eps=c.get("rms_norm_eps", 1e-5), rope_theta=theta,
        max_position_embeddings=c.get("max_position_embeddings", 202752),
        tie_word_embeddings=bool(c.get("tie_word_embeddings", False)), eos_token_ids=tuple(eos),
        num_experts=experts, num_experts_per_tok=c.get("num_experts_per_tok", 0) or 0,
        moe_intermediate_size=c.get("moe_intermediate_size", 0) or 0, norm_topk_prob=c.get("norm_topk_prob", True),
        moe_layers=tuple(i for i in range(n) if experts and mlp[i] == "sparse"), attn_layers=tuple(specs),
        router_scoring="sigmoid", router_bias=bool(experts),
        routed_scaling_factor=float(c.get("routed_scaling_factor") or 1.0),
        n_shared_experts=(c.get("n_shared_experts") or 0) if experts else 0, n_group=c.get("n_group") or 1,
        topk_group=c.get("topk_group") or 1, indexer_types=tuple(types),
        mtp_index_share=bool(c.get("index_share_for_mtp_iteration", False)), **mtp, **cls._quant(c),
    )


class GlmLayer(nn.Module):
    """One decoder layer as a flat module (models/plain.py): the attention weights of mla_rope.py, the norms and the
    MLP (dense, or the routed experts plus the shared expert), all as its own parameters."""

    def __init__(self, cfg: GlmMoeDsaConfig, i: int, dtype: torch.dtype, tp: int, keep_fp8: bool):
        super().__init__()
        spec = cfg.attn_layers[i]
        self.spec, self.moe = spec, i in cfg.moe_layers
        d = spec.mla.indexer
        self.shared = not d.full  # attends with an earlier layer's selection
        # a full layer writes its selection to the scratch when a shared layer follows it
        self.publish = d.full and i + 1 < cfg.num_layers and not cfg.attn_layers[i + 1].mla.indexer.full
        H = cfg.hidden_size
        if spec.num_heads % tp or cfg.intermediate_size % tp or (self.moe and cfg.moe_intermediate_size % tp):
            raise ValueError(f"tp={tp} does not divide the heads, the dense intermediate size and the experts' "
                             "intermediate size")

        def p(*shape, dtype=dtype):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        def lin(name: str, n: int, k: int, module: str, experts: int | None = None):
            """A weight [(experts,) n, k]: FP8 with fp32 block scales [(experts,) n, ceil(k / bk)] when the model
            keeps the checkpoint's FP8 and the module is quantized, else the model dtype."""
            lead = () if experts is None else (experts,)
            bk = cfg.quant_expert_block if experts is not None else cfg.quant_block
            if keep_fp8 and cfg.is_quantized(module, experts is not None):
                setattr(self, name, nn.Parameter(torch.empty(*lead, n, k, dtype=FP8), requires_grad=False))
                setattr(self, name + "_scale", p(*lead, n, -(-k // bk), dtype=torch.float32))
            else:
                setattr(self, name, p(*lead, n, k))
                setattr(self, name + "_scale", None)

        self.in_norm, self.post_norm = p(H), p(H)
        mla_rope.init_layer(self, cfg, spec, i, spec.num_heads // tp, p, lin)
        m = f"model.layers.{i}.mlp."
        if self.moe:
            E, I = cfg.num_experts, cfg.moe_intermediate_size // tp
            self.router = p(E, H)
            self.router_bias = p(E, dtype=torch.float32)
            lin("w_gu", 2 * I, H, m + "experts.gate_proj", experts=E)
            lin("w_down", H, I, m + "experts.down_proj", experts=E)
            Is = cfg.moe_intermediate_size * cfg.n_shared_experts // tp
            lin("shared_gu", 2 * Is, H, m + "shared_experts.gate_proj")
            lin("shared_down", H, Is, m + "shared_experts.down_proj")
        else:
            lin("gate_up", 2 * (cfg.intermediate_size // tp), H, m + "gate_proj")
            lin("down", H, cfg.intermediate_size // tp, m + "down_proj")

    def kv_shape(self):
        k, v = mla_rope.cache_widths(self.spec.mla)
        return (1, k), (1, v)


def route(cfg: GlmMoeDsaConfig, layer, x: torch.Tensor):
    """The routed experts of x [T, H]: (top-k expert ids [T, k], their fp32 weights [T, k]). Sigmoid scores; the
    experts are chosen on score + e_score_correction_bias (within the best topk_group of n_group groups, ranked by
    the sum of a group's two best choice scores) and weighted by the uncorrected score, normalised over the k chosen
    and scaled by routed_scaling_factor (GlmMoeDsaTopkRouter.forward)."""
    scores = F.linear(x.float(), layer.router.float()).sigmoid()
    choice = scores + layer.router_bias
    E, G = cfg.num_experts, cfg.n_group
    group_scores = choice.view(-1, G, E // G).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=cfg.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
    keep = group_mask.unsqueeze(-1).expand(-1, G, E // G).reshape(-1, E).bool()
    ids = torch.topk(choice.masked_fill(~keep, float("-inf")), k=cfg.num_experts_per_tok, dim=-1, sorted=False)[1]
    w = scores.gather(1, ids)
    if cfg.norm_topk_prob:
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return ids, w * cfg.routed_scaling_factor


class GlmMoeDsaForCausalLM(plain.PlainDecoder):
    """GlmMoeDsaForCausalLM on the single-stream decoder base (models/plain.py)."""

    def build_layer(self, i: int) -> nn.Module:
        return GlmLayer(self.cfg, i, self.dtype, self.tp_size, self.keep_fp8)

    def bind_scratch(self, max_rows: int, max_keys: int | None) -> None:
        """IndexShare's selection scratch [max_rows, index_topk] int32, shared by the layers that write or read it."""
        users = [layer for layer in self.layers if layer.publish or layer.shared]
        if not users:
            return
        top = users[0].spec.mla.indexer.topk
        scratch = torch.zeros(max(max_rows, 1), top, dtype=torch.int32, device=users[0].k_cache.device)
        for layer in users:
            layer.dsa_topk = scratch

    def _w(self, layer, name: str) -> torch.Tensor:
        return dequant_blocks(getattr(layer, name), getattr(layer, name + "_scale", None), self.dtype,
                              self.cfg.quant_block or 128)

    def mixer(self, layer, x, positions, slot_mapping, table, bias, state_slot):
        return self._all_reduce(mla_rope.attention(self, layer, x, positions, slot_mapping, table, bias))

    def mlp(self, layer, x):
        if not layer.moe:
            return self._all_reduce(self._swiglu(x, self._w(layer, "gate_up"), self._w(layer, "down")))
        cfg = self.cfg
        ids, w = route(cfg, layer, x)
        out = torch.zeros_like(x)
        # Each expert some token routes to runs on the tokens that chose it, over this rank's slice of its
        # intermediate dimension; the loop is over experts, so the shapes depend on the routing (a CPU path).
        hit = torch.unique(ids).tolist()
        pos_onehot = F.one_hot(ids, cfg.num_experts)  # [T, k, E]
        for e in hit:
            tok, slot = torch.where(pos_onehot[:, :, e].bool())
            bk = cfg.quant_expert_block or 128
            y = self._swiglu(x[tok], dequant_blocks(layer.w_gu[e], _row(layer.w_gu_scale, e), self.dtype, bk),
                             dequant_blocks(layer.w_down[e], _row(layer.w_down_scale, e), self.dtype, bk))
            out.index_add_(0, tok, (y * w[tok, slot, None]).to(out.dtype))
        out = out + self._swiglu(x, self._w(layer, "shared_gu"), self._w(layer, "shared_down"))
        return self._all_reduce(out)

    @staticmethod
    def _swiglu(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        g, u = F.linear(x, gate_up).chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, down)


def _row(t: torch.Tensor | None, e: int) -> torch.Tensor | None:
    return None if t is None else t[e]


def dequant_blocks(w: torch.Tensor, scale: torch.Tensor | None, dtype: torch.dtype, bk: int) -> torch.Tensor:
    """w [..., N, K] (FP8, or already `dtype` when scale is None) times its fp32 block scales [..., N, ceil(K / bk)],
    each scale covering bk consecutive input columns (the last block may be partial; a shard narrower than a block
    keeps the one scale of its block). quant.dequant infers the block width from the number of scale columns, which is
    only right when the columns divide into whole blocks."""
    if scale is None:
        return w
    s = scale.repeat_interleave(bk, dim=-1)[..., : w.shape[-1]]
    return (w.to(torch.float32) * s).to(dtype)


# -- loading ---------------------------------------------------------------------------------


def assign(param, scale_param, w: torch.Tensor, s: torch.Tensor | None, dtype: torch.dtype, bk: int,
           fp8_max: float) -> None:
    """Store checkpoint data (w, s: fp32 scales [N, ceil(K / bk)] or None) into a model weight: FP8 plus scales when
    the model keeps the weight quantized (the checkpoint's FP8 is e4m3fn, max 448, brought within the device's
    fp8_max by quant.fit_e4m3_max; a weight the checkpoint leaves unquantized is quantized here), else dequantized to
    the model dtype (loader._assign's contract, with the block width given instead of inferred, which differs when K is
    not a whole number of blocks)."""
    if scale_param is None:
        param.data.copy_(dequant_blocks(w, s, torch.float32, bk).to(dtype) if s is not None else w.to(dtype))
        return
    if s is None:
        w, s = quantize_fp8_rows(w.float(), bk)
    K = w.shape[-1]
    pad = s.shape[-1] * bk - K  # whole blocks for fit_e4m3_max; zeros change nothing
    w = torch.nn.functional.pad(w.float(), (0, pad)).to(FP8) if pad else w.to(FP8)
    w, s = fit_e4m3_max(w, s, fp8_max)
    param.data.copy_(w[..., :K])
    scale_param.data.copy_(s)


def _load_experts(layer, ck, pre: str, cfg: GlmMoeDsaConfig, rank: int, tp: int, dtype, put) -> None:
    """The routed experts' slice of this rank. The hub checkpoint names each expert (mlp.experts.{e}.gate_proj.weight
    ...); transformers 5 saves them fused as 3-D tensors (mlp.experts.gate_up_proj [E, 2I, H], gate rows first, and
    mlp.experts.down_proj [E, H, I]). Both are accepted."""
    E, I = cfg.num_experts, cfg.moe_intermediate_size
    sl = part(I, rank, tp)
    bk = cfg.quant_expert_block
    layer.router.data.copy_(ck.get(pre + "mlp.gate.weight").to(dtype))
    layer.router_bias.data.copy_(ck.get(pre + "mlp.gate.e_score_correction_bias").float())
    m = pre + "mlp.experts."
    if m + "gate_up_proj" in ck:
        gu, down = ck.get(m + "gate_up_proj"), ck.get(m + "down_proj")
        for e in range(E):
            put(_Slot(layer.w_gu, e), _slot(layer.w_gu_scale, e), torch.cat([gu[e][sl], gu[e][I:][sl]]), None)
            put(_Slot(layer.w_down, e), _slot(layer.w_down_scale, e), down[e][:, sl], None)
        return
    for e in range(E):
        g, gs = ck.linear(f"{m}{e}.gate_proj", sl, block=bk)
        u, us = ck.linear(f"{m}{e}.up_proj", sl, block=bk)
        d, ds = ck.linear(f"{m}{e}.down_proj", cols=sl, block=bk)
        put(_Slot(layer.w_gu, e), _slot(layer.w_gu_scale, e), torch.cat([g, u]),
               torch.cat([gs, us]) if gs is not None else None)
        put(_Slot(layer.w_down, e), _slot(layer.w_down_scale, e), d, ds)


class _Slot:
    """Expert e's slice of a stacked [E, ...] parameter, assignable like a parameter."""

    def __init__(self, param, e: int):
        self.data = param.data[e]


def _slot(param, e: int):
    return None if param is None else _Slot(param, e)


def load_layer(model, layer, ck, i: int, pre: str, fp8_max: float = 240.0) -> None:
    """Fill layer i from the checkpoint names under pre (plain.load's callback)."""
    from . import loader

    cfg, dtype, r, n = model.cfg, model.dtype, model.tp_rank, model.tp_size

    def assign_(param, scale_param, w, s):
        assign(param, scale_param, w, s, dtype, cfg.quant_block or 128, fp8_max)

    def put(param, name):
        param.data.copy_(ck.get(name).float().to(dtype))

    put(layer.in_norm, pre + "input_layernorm.weight")
    put(layer.post_norm, pre + "post_attention_layernorm.weight")
    mla_rope.load_layer(layer, ck, pre, cfg, r, dtype, assign_, loader._concat, put)
    blk = cfg.quant_block
    if layer.moe:
        _load_experts(layer, ck, pre, cfg, r, n, dtype,
                      lambda p_, s_, w_, sc_: assign(p_, s_, w_, sc_, dtype, cfg.quant_expert_block or 128, fp8_max))
        sh = part(cfg.moe_intermediate_size * cfg.n_shared_experts, r, n)
        base = pre + "mlp.shared_experts."
        assign_(layer.shared_gu, layer.shared_gu_scale,
               *loader._concat([ck.linear(base + "gate_proj", sh, block=blk),
                                ck.linear(base + "up_proj", sh, block=blk)]))
        assign_(layer.shared_down, layer.shared_down_scale, *ck.linear(base + "down_proj", cols=sh, block=blk))
    else:
        im = part(cfg.intermediate_size, r, n)
        assign_(layer.gate_up, layer.gate_up_scale,
               *loader._concat([ck.linear(pre + "mlp.gate_proj", im, block=blk),
                                ck.linear(pre + "mlp.up_proj", im, block=blk)]))
        assign_(layer.down, layer.down_scale, *ck.linear(pre + "mlp.down_proj", cols=im, block=blk))


def load_model(path, cfg, dtype, device, max_positions, fp8_max: float = 240.0, **kw):
    """models/loader.py load_model's contract: build on the meta device, fill module by module from the checkpoint."""
    return plain.load(GlmMoeDsaForCausalLM, path, cfg, dtype, device, max_positions,
                      lambda model, layer, ck, i, pre: load_layer(model, layer, ck, i, pre, fp8_max),
                      fp8_max=fp8_max, **kw)
