"""Multi-head latent attention with RoPE and the DSA lightning indexer, as the layers of a models/plain.py decoder
(GlmMoeDsaForCausalLM, models/glm_moe_dsa.py).

Reference: transformers v5.17.0 src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py
(GlmMoeDsaAttention, GlmMoeDsaIndexer); the layer's parameters keep that file's names.

MLA, per layer (r = kv_lora_rank, dn / dr / dv = nope, rope, value head dims):

    q_resid = rmsnorm(q_a_proj(x));  q = q_b_proj(q_resid)    [T, nh, dn + dr]: nope part first, rope part last
    c, kr   = kv_a_proj_with_mqa(x)[:r], [r:];  c = rmsnorm(c)   latent [T, r], shared rope key [T, dr]
    k_h     = [W_UK[h] c | rope(kr)],  v_h = W_UV[h] c           (kv_b_proj: dn rows of W_UK then dv of W_UV per head)

with interleaved RoPE (pairs (x0, x1), (x2, x3) ... each turned by one frequency, the rotated pairs written back as
evens then odds) on the rope part of q and on kr.

Cache and attention form. The paged cache holds, per token, ONE latent "head": K = c [1, r] and V = the rotated rope
key kr [dr], followed on a layer that runs its own indexer by that indexer's key [Di]. Attention is computed on the
latents by weight absorption, algebraically equal to transformers' expanded form (the tests compare them in fp32):

    score_h(l) = (q_nope_h W_UK[h]) . c_l + q_rope_h . kr_l,   out_h = (sum_l p_h(l) c_l) W_UV[h]^T

so no per-head key or value is ever formed and the cache stays kv_lora_rank + rope_dim (+ index_head_dim) values per
token, not 2 * heads * head_dim. The one form serves a decode batch and a prefill chunk; absorbing costs more
multiplications per (query, key) pair than expanding but needs no expansion of the whole context. The indexer's
keys sit in the same V row because the engine's cache contract (models/plain.py kv_shapes) allocates, pages and
copies exactly those two tensors per layer, so the indexer's keys follow their tokens through the prefix cache with no
second cache.

Tensor parallelism: the latent projections (q_a, kv_a) and the indexer are replicated, every rank computes the same
latent and holds a full copy of the latent cache; q_b, kv_b and o_proj split over the heads and the all-reduce follows
the output projection (the caller's, models/plain.py).

DSA: the indexer scores every cached token l for a query t, index[t, l] = sum_h w[t, h] relu(q_I[t, h] . k_I[l] /
sqrt(Di)), with q_I = wq_b(q_resid), k_I = LayerNorm(wk(x)) (both with RoPE on their FIRST dr dims) and
w = weights_proj(x) / sqrt(Hi), all scored in fp32. The query attends only to its index_topk best-scored visible
tokens (models/topk.py). When a call's keys number at most index_topk the selection is every visible token, so the
layer is dense MLA and the indexer only writes its keys.

IndexShare: a layer whose indexer type is "shared" has no indexer and attends with the selection of the nearest
earlier "full" layer in the same call. Layers run in separate graphs (models/plain.py group_fn), so the selection
crosses layers as one scratch tensor of token indices [rows, index_topk] that a full layer writes (when a shared layer
follows it) and the shared layers read, like a KV cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F

from . import topk as _topk
from .plain import NEG_INF, rms_norm

# The latent norms (q_a_layernorm, kv_a_layernorm) and the indexer's key LayerNorm are built with eps 1e-6 in
# transformers' GlmMoeDsa modules, whatever rms_norm_eps says.
LATENT_NORM_EPS = 1e-6
INDEXER_NORM_EPS = 1e-6


@dataclass(frozen=True)
class IndexerSpec:
    n_heads: int  # index_n_heads
    head_dim: int  # index_head_dim
    topk: int  # index_topk
    full: bool  # runs its own indexer (True) or reuses the previous full layer's selection (False)


@dataclass(frozen=True)
class RopeMLASpec:
    """One layer's MLA shape (the `mla` field of its AttnSpec)."""

    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    softmax_scale: float
    indexer: IndexerSpec | None = None
    # The engine's pool sizing (models/decoder.py state_bytes_per_token_rank) asks every MLA spec for a pooled DSA
    # indexer's pool-key cache under this name; this indexer scores single tokens and has none.
    dsa: ClassVar[None] = None


def cache_widths(m: RopeMLASpec) -> tuple[int, int]:
    """(K width, V width) of one token's cache row: the latent; the rope key, then the indexer key of a full layer."""
    d = m.indexer
    return m.kv_lora_rank, m.qk_rope_head_dim + (d.head_dim if d is not None and d.full else 0)


# -- parameters ------------------------------------------------------------------------------


def init_layer(layer, cfg, spec, i: int, nh: int, p, lin) -> None:
    """Create the attention parameters of layer i on `layer` for a rank holding nh of the query heads.
    p(*shape, dtype=None): a plain parameter; lin(name, n, k, module): a [n, k] weight (FP8 plus its block scales when
    the model keeps FP8) named for the checkpoint module `module`."""
    m = spec.mla
    H = cfg.hidden_size
    dn, dr, dv, r, ql = m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim, m.kv_lora_rank, m.q_lora_rank
    a = f"model.layers.{i}.self_attn."
    layer.nh, layer.nkv = nh, 1
    # The replicated projections (every rank holds them whole) are stored in the model dtype, dequantized once at load:
    # dequantized in the graph at every call, w_a's FP8 block dequant was most of a decode step's spills on trn2 (7,468
    # of 8,643 spill instructions; the bf16 copy took a batch-1 step from 158 to 90 ms on GLM-5.3 at tp 64). That costs
    # 1.26 GiB a rank for w_a and ~0.19 GiB for the indexer's over FP8; the head-split weights stay FP8.
    lin("w_a", ql + r + dr, H, a + "q_a_proj", dense=True)  # q_a_proj and kv_a_proj_with_mqa read the same input
    layer.q_a_norm = p(ql)
    lin("q_b", nh * (dn + dr), ql, a + "q_b_proj")
    layer.kv_a_norm = p(r)
    lin("w_uk", nh * dn, r, a + "kv_b_proj")  # W_UK of this rank's heads, head-major rows
    lin("w_uv", nh * dv, r, a + "kv_b_proj")
    lin("o", H, nh * dv, a + "o_proj")
    d = m.indexer
    if d is not None and d.full:
        # the indexer's query weight in two: every head's rope rows (in rope_order), then every head's other rows, so
        # the two query parts come from two matmuls and are never concatenated across the head axis (load_layer)
        lin("idx_wq_r", d.n_heads * dr, ql, a + "indexer.wq_b", dense=True)
        lin("idx_wq_n", d.n_heads * (d.head_dim - dr), ql, a + "indexer.wq_b", dense=True)
        lin("idx_wk", d.head_dim, H, a + "indexer.wk", dense=True)
        layer.idx_knorm_w, layer.idx_knorm_b = p(d.head_dim), p(d.head_dim)
        # weights_proj stays fp32 in transformers (GlmMoeDsaPreTrainedModel._keep_in_fp32_modules)
        layer.idx_wproj = p(d.n_heads, H, dtype=torch.float32)
    layer.dsa_topk = None  # the selection scratch of IndexShare (GlmMoeDsaForCausalLM.bind_scratch)


def load_layer(layer, ck, pre: str, cfg, rank: int, dtype, assign, concat, put) -> None:
    """Fill the attention parameters from a checkpoint (names of zai-org/GLM-5.3), as attention rank `rank`.
    assign(param, scale_param, w, s) and concat(parts) store a weight and row-concatenate (w, scale) pieces
    (glm_moe_dsa.assign / concat_parts), put(param, name) copies a
    norm weight."""
    m = layer.spec.mla
    a = pre + "self_attn."
    blk = cfg.quant_block
    nh, dn, dr, dv, r = layer.nh, m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim, m.kv_lora_rank
    parts = [ck.linear(a + "q_a_proj", block=blk), ck.linear(a + "kv_a_proj_with_mqa", block=blk)]
    w, s = concat(parts)
    ql = m.q_lora_rank
    assign(layer.w_a, layer.w_a_scale, *permute_rope_rows(w, s, w.shape[0], ql + r, dr))  # the rope key, kv_a's last rows
    put(layer.q_a_norm, a + "q_a_layernorm.weight")
    put(layer.kv_a_norm, a + "kv_a_layernorm.weight")
    qd = dn + dr
    w, s = ck.linear(a + "q_b_proj", slice(rank * nh * qd, (rank + 1) * nh * qd), block=blk)
    assign(layer.q_b, layer.q_b_scale, *permute_rope_rows(w, s, qd, dn, dr))  # each head's rope rows, after its nope rows
    kd = dn + dv
    w, s = ck.linear(a + "kv_b_proj", slice(rank * nh * kd, (rank + 1) * nh * kd), block=blk)
    w3 = w.view(nh, kd, -1)
    s3 = s.view(nh, kd, -1) if s is not None else None
    assign(layer.w_uk, layer.w_uk_scale, w3[:, :dn].reshape(nh * dn, -1),
           s3[:, :dn].reshape(nh * dn, -1) if s3 is not None else None)
    assign(layer.w_uv, layer.w_uv_scale, w3[:, dn:].reshape(nh * dv, -1),
           s3[:, dn:].reshape(nh * dv, -1) if s3 is not None else None)
    w, s = ck.linear(a + "o_proj", cols=slice(rank * nh * dv, (rank + 1) * nh * dv), block=blk)
    assign(layer.o, layer.o_scale, w, s)
    d = m.indexer
    if d is None or not d.full:
        return
    Di = d.head_dim
    w, s = permute_rope_rows(*ck.linear(a + "indexer.wq_b", block=blk), Di, 0, dr)
    rope = (torch.arange(d.n_heads).unsqueeze(1) * Di + torch.arange(dr)).reshape(-1)  # every head's first dr rows
    rest = (torch.arange(d.n_heads).unsqueeze(1) * Di + torch.arange(dr, Di)).reshape(-1)
    assign(layer.idx_wq_r, layer.idx_wq_r_scale, w[rope], s[rope] if s is not None else None)
    assign(layer.idx_wq_n, layer.idx_wq_n_scale, w[rest], s[rest] if s is not None else None)
    w, s = permute_rope_rows(*ck.linear(a + "indexer.wk", block=blk), Di, 0, dr)
    assign(layer.idx_wk, layer.idx_wk_scale, w, s)
    # the key's LayerNorm is over the head dim: its weight and bias follow the rows' order (its mean and variance do not
    # depend on the order)
    knw, _ = permute_rope_rows(ck.get(a + "indexer.k_norm.weight").unsqueeze(1), None, Di, 0, dr)
    knb, _ = permute_rope_rows(ck.get(a + "indexer.k_norm.bias").unsqueeze(1), None, Di, 0, dr)
    layer.idx_knorm_w.data.copy_(knw.squeeze(1).to(dtype))
    layer.idx_knorm_b.data.copy_(knb.squeeze(1).to(dtype))
    layer.idx_wproj.data.copy_(ck.get(a + "indexer.weights_proj.weight").float())


# -- forward ---------------------------------------------------------------------------------


def rope_tables(positions: torch.Tensor, dim: int, theta: float, dtype: torch.dtype):
    """cos, sin [T, dim / 2] of the angle position * theta^(-2j / dim) of each rotary pair j, computed in fp32 and
    cast to the activation dtype (transformers' GlmMoeDsaRotaryEmbedding, default rope)."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float, device=positions.device) / dim))
    ang = positions.float().unsqueeze(-1) * inv
    return ang.cos().to(dtype), ang.sin().to(dtype)


def rope_order(dr: int) -> torch.Tensor:
    """A rope block's rows in the order rope_halves reads them: the first member of every rotary pair (x[2j]), then the
    second (x[2j + 1])."""
    return torch.cat([torch.arange(0, dr, 2), torch.arange(1, dr, 2)])


def permute_rope_rows(w: torch.Tensor, s: torch.Tensor | None, period: int, first: int, dr: int):
    """w [N, K] (and its per-row scales s [N, blocks], or None) with rows [first, first + dr) of every `period` rows in
    rope_order: the weight then produces each rope block evens first, which rope_halves rotates with contiguous halves.
    Rows move with their own scales, so an FP8 weight stays exact."""
    idx = torch.arange(w.shape[0])
    for base in range(0, w.shape[0], period):
        idx[base + first : base + first + dr] = base + first + rope_order(dr)
    return w[idx], (s[idx] if s is not None else None)


def rope_halves(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """rope_interleaved of a rope block whose weight rows were stored in rope_order (permute_rope_rows): the same values,
    with the pair members read as the two contiguous halves of x instead of stride-2 slices. On trn2 a stride-2 slice of
    the indexer query's head axis failed to compile (NCC_INLA001: a pattern over 64 partitions from partition 32)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE of x [..., dim] (cos, sin broadcast over x's leading dims, [..., dim / 2]): the pair
    (x[2j], x[2j+1]) is turned by pair j's angle; the result holds the rotated first members, then the rotated second
    members (transformers apply_rotary_pos_emb_interleave)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def project(model, layer, x, cos, sin):
    """q_nope [T, nh, dn], rotated q_pe [T, nh, dr], latent c [T, r], rotated rope key k_pe [T, dr] and the normalised
    q latent q_resid [T, q_lora_rank] (the indexer's input)."""
    m = layer.spec.mla
    T = x.shape[0]
    dn, dr, r, ql = m.qk_nope_head_dim, m.qk_rope_head_dim, m.kv_lora_rank, m.q_lora_rank
    a = F.linear(x, model._w(layer, "w_a"))
    q_resid = rms_norm(a[:, :ql], layer.q_a_norm, LATENT_NORM_EPS)
    kv = a[:, ql:]
    q = F.linear(q_resid, model._w(layer, "q_b")).view(T, layer.nh, dn + dr)
    c = rms_norm(kv[:, :r], layer.kv_a_norm, LATENT_NORM_EPS)
    q_pe = rope_halves(q[..., dn:], cos.unsqueeze(1), sin.unsqueeze(1))  # rope rows in rope_order (load_layer)
    k_pe = rope_halves(kv[:, r:], cos, sin)
    return q[..., :dn], q_pe, c, k_pe, q_resid


def indexer_inputs(model, layer, x, q_resid, cos, sin):
    """The lightning indexer's query as two parts, its rotated rope dims [T, Hi, dr] and its other dims [T, Hi, Di - dr],
    its key [T, Di] (rope dims first, as transformers lays it out, in rope_order) and its head weights [T, Hi] in fp32
    (GlmMoeDsaIndexer.forward before scoring)."""
    d = layer.spec.mla.indexer
    dr = layer.spec.mla.qk_rope_head_dim
    T = x.shape[0]
    q_r = F.linear(q_resid, model._w(layer, "idx_wq_r")).view(T, d.n_heads, dr)
    q_n = F.linear(q_resid, model._w(layer, "idx_wq_n")).view(T, d.n_heads, d.head_dim - dr)
    q = (rope_halves(q_r, cos.unsqueeze(1), sin.unsqueeze(1)), q_n)  # never concatenated (index_scores)
    k = F.linear(x, model._w(layer, "idx_wk"))
    k = F.layer_norm(k, (d.head_dim,), layer.idx_knorm_w, layer.idx_knorm_b, INDEXER_NORM_EPS)
    k = torch.cat([rope_halves(k[..., :dr], cos, sin), k[..., dr:]], dim=-1)  # one head: no head axis to slice
    w = F.linear(x.to(layer.idx_wproj.dtype), layer.idx_wproj).float() * d.n_heads**-0.5
    return q, k, w


def index_scores(d: IndexerSpec, q, w, kI, vis) -> torch.Tensor:
    """Index scores [B, Q, L] of L cached keys: q the query's rope and other parts ([B, Q, Hi, dr], [B, Q, Hi, Di - dr]),
    w [B, Q, Hi] fp32, kI [B, L, Di], vis [B, Q, L] the additive visibility (0 or about -1e30, so an invisible key is
    picked only when fewer than index_topk are visible, as torch.topk(min(index_topk, L)) of transformers would). The
    score is the sum of the two parts' dot products, the query's parts never concatenated."""
    q_r, q_n = q
    dr = q_r.shape[-1]
    s = torch.einsum("bqhd,bld->bqhl", q_r.float(), kI[..., :dr].float())
    s = (s + torch.einsum("bqhd,bld->bqhl", q_n.float(), kI[..., dr:].float())) * d.head_dim**-0.5
    return torch.einsum("bqh,bqhl->bql", w, torch.relu(s)) + vis


def select(index: torch.Tensor, keep: int, kernel: bool) -> torch.Tensor:
    """The indexer's selection, boolean [B, Q, L]: the `keep` best-scored keys of each row (index already carries the
    additive visibility). On a NeuronCore (kernel) it is GLM-5.3-Flash's exact NKI selection (kernels/dsa_topk.py, kp 1,
    no tail) wherever that kernel holds the row; elsewhere, and on the CPU, the counting mask of models/topk.py. Both
    take the same set of visible keys under the same tie rule (lowest index among ties). The kernel never selects an
    invisible key, while topk_mask fills a row with fewer than `keep` visible keys up to `keep` with invisible ones;
    the visibility masks those in attention, and IndexShare's published indices pad such a row with position 0, which
    every row sees and has selected already, so the attended set is the same either way. Why the kernel on the device:
    the mask's 48-round bisection is a long chain of compares that neuronx-cc (2.27) compiles slowly (a 4-layer GLM-5.3
    decode graph with three of them sat in its Simplifier for over 15 minutes at -O1, where one layer's took 127 s), and
    the bisection's square roots made it inexact on the device for scores spanning many binades (trn1, 2026-10). So a
    shape the kernel does not hold is refused on the device (when its graph is traced: at capture, or at warmup), not
    run through the bisection."""
    if not kernel:
        return _topk.topk_mask(index, keep)
    from ..kernels import dsa_topk

    B, Q, L = index.shape
    if not dsa_topk.supported(B * Q, L):
        raise NotImplementedError(
            f"GLM-5.3's indexer selection over {L} keys for {B * Q} query rows has no device kernel: kernels/dsa_topk.py "
            f"holds a row in at most {dsa_topk.MAX_W} scores per partition (rows x pieces <= 128). Serve smaller page "
            "buckets or decode buckets (the glm53 build's are within it)"
        )
    add = dsa_topk.select(index, keep)  # 0 where selected, NEG_INF where not
    return add >= add.new_zeros(())  # a tensor constant: a float literal can lower through f64 (NCC_ESPP004)


def attention(model, layer, x, positions, slot_mapping, table, bias):
    """The attention block of an MLA layer over the paged cache, for a decode batch (table [B, P], bias [B, 1, 1, L])
    and a prefill chunk (table [P], bias [1, 1, C, L]); x [T, H] is already normalised. Writes the layer's cache rows
    for the T tokens, reads the context through the block table. Returns the o_proj output [T, H] before the
    tensor-parallel all-reduce."""
    m = layer.spec.mla
    d = m.indexer
    T = x.shape[0]
    dr, dn, dv, r, nh = m.qk_rope_head_dim, m.qk_nope_head_dim, m.v_head_dim, m.kv_lora_rank, layer.nh
    B, Q = (T, 1) if table.dim() == 2 else (1, T)
    L = table.shape[-1] * model.page_size
    cos, sin = rope_tables(positions, dr, layer.spec.rope_theta, x.dtype)
    q_nope, q_pe, c, k_pe, q_resid = project(model, layer, x, cos, sin)
    full = d.full
    if full:
        qI, kI_new, wI = indexer_inputs(model, layer, x, q_resid, cos, sin)
    model._store(layer.k_cache, slot_mapping, c.unsqueeze(1))
    model._store(layer.v_cache, slot_mapping, (torch.cat([k_pe, kI_new], dim=-1) if full else k_pe).unsqueeze(1))
    kc = model._load(layer.k_cache, table).reshape(B, L, r)
    vc = model._load(layer.v_cache, table).reshape(B, L, -1)
    kpe = vc[..., :dr]
    vis = bias.reshape(B, Q, L)
    if L > d.topk:  # static per call shape: at most index_topk keys means every visible key is selected
        if full:
            q_r, q_n = qI
            qI4 = (q_r.view(B, Q, d.n_heads, -1), q_n.view(B, Q, d.n_heads, -1))
            index = index_scores(d, qI4, wI.view(B, Q, d.n_heads), vc[..., dr:], vis)
            sel = select(index, d.topk, kernel=x.device.type != "cpu")
            if layer.publish:
                layer.dsa_topk[:T] = _topk.mask_indices(sel, d.topk).reshape(T, d.topk).to(torch.int32)
        else:
            idx = layer.dsa_topk[:T].long().reshape(B, Q, d.topk)
            sel = torch.zeros(B, Q, L, dtype=torch.bool, device=x.device).scatter(-1, idx, True)
        vis = vis + torch.where(sel, 0.0, NEG_INF)
    w_uk = model._w(layer, "w_uk").view(nh, dn, r)
    w_uv = model._w(layer, "w_uv").view(nh, dv, r)
    q_lat = torch.einsum("bqhd,hdr->bqhr", q_nope.reshape(B, Q, nh, dn), w_uk)
    s = torch.einsum("bqhr,blr->bhql", q_lat, kc) + torch.einsum("bqhd,bld->bhql", q_pe.reshape(B, Q, nh, dr), kpe)
    p = torch.softmax(s.float() * m.softmax_scale + vis.unsqueeze(1), dim=-1).to(x.dtype)
    o = torch.einsum("bqhr,hvr->bqhv", torch.einsum("bhql,blr->bqhr", p, kc), w_uv)
    return F.linear(o.reshape(T, nh * dv), model._w(layer, "o"))
