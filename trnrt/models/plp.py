"""Prompt logprobs for PlainDecoder models: post_prefill's form with plp_targets (models/plain.py hands its calls here).

A scored prefill call returns the sampled row, as post_prefill samples it, then one row per chunk row scoring that row's
next token in sampler.score_rows's layout (rank, logprob, top-N ids, top-N logprobs). The engine keeps the rows of the
prompt positions a request asked for (SamplingParams.prompt_logprobs, engine.py _prompt_logprobs). The scored call is its
own graph (the runner's ("prefill", C, P, "plp") key): a call without plp_targets traces nothing here.

The logits are the fp32 head's (kernels/head_fp32.py) when load() laid it out, in tiles of its MAX_T rows: the same
arithmetic as a decode step's and a last token's logits, so a teacher-forced prompt logprob and a decode logprob of the
same token at the same position differ only by what the two paths compute before the head.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..engine.sampler import NUM_TOP_LOGPROBS, logsumexp_large, score_rows, topk_large


def scored(model, h, last_index, temperature, top_p, top_k, min_p, noise, board, write_slot, plp_targets):
    """post_prefill(h, ..., plp_targets) of `model` (a PlainDecoder): plp_targets [C], row i's next token. No token mask
    or penalties: the runner never scores a call that has them."""
    hn = model._final(h)
    out = model._sample(hn.index_select(0, last_index), temperature, top_p, top_k, min_p, noise, None, None)
    board.index_put_((write_slot,), out[:, 0])
    return torch.cat([out, score_rows_of(model, hn, plp_targets)])


def shard_logits(model, h: torch.Tensor) -> torch.Tensor:
    """This rank's fp32 logits [T, Vr] of normalised rows: the fp32 head in tiles of head_fp32.MAX_T rows when load()
    laid out head_t, else _head's bf16 matmul widened to fp32."""
    w_t = getattr(model, "head_t", None)
    if w_t is not None:
        from ..kernels import head_fp32

        M, T = head_fp32.MAX_T, h.shape[0]
        if all(head_fp32.takes(h.device, min(M, T - i), h.shape[1]) for i in range(0, T, M)):
            return torch.cat([head_fp32.logits(h[i : i + M], w_t) for i in range(0, T, M)])
    w = model.embed if model.lm_head is None else model.lm_head
    return F.linear(h, w).float()


def score_rows_of(model, hn: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """sampler.score_rows on hn's logits: [R, 2 + 2N]. Vocab-parallel at tp > 1, from each rank's shard (the
    arithmetic of PlainDecoder._sample_vp, whose all-reduce of zero-padded rows replaces the vocabulary's logits): the
    target's logit is its owner's (one value plus zeros over the ranks: exact), its rank the shards' counts of larger
    logits summed, the log-sum-exp combined from the shards', the top N the best of the shards' top N. Elsewhere
    score_rows over the full logits. Ids are fp32 (exact below 2^24); no Python float meets a tensor except where
    _sample_vp's served form does (neuronx-cc refuses an f64 constant)."""
    local = shard_logits(model, hn)
    if not (model.vocab_parallel and model.tp_size > 1):
        return score_rows(local[:, : model.cfg.vocab_size], targets)
    R, Vr, tp, N = hn.shape[0], model.vocab_rows, model.tp_size, NUM_TOP_LOGPROBS
    mine = (torch.arange(tp, device=hn.device) * Vr == model.vocab_start_t).to(torch.float32)  # [tp] one-hot
    start = (mine * torch.arange(tp, device=hn.device, dtype=torch.float32)).sum() * float(Vr)
    col = torch.arange(Vr, device=hn.device, dtype=torch.float32).view(1, Vr) + start
    real = col < torch.full_like(col, float(model.cfg.vocab_size))  # the last shard's padding columns are not ids
    local = torch.where(real, local, torch.full_like(local, -1e30))
    rel = targets.view(R, 1).to(torch.float32) - start
    own = (rel >= torch.zeros_like(rel)) & (rel < torch.full_like(rel, float(Vr)))
    at = torch.minimum(torch.maximum(rel, torch.zeros_like(rel)), torch.full_like(rel, float(Vr - 1)))
    tl = torch.where(own, torch.gather(local, 1, at.to(torch.int64)), torch.zeros_like(rel))
    tgt = model._all_reduce(tl)  # [R, 1]
    larger = (local > tgt).to(torch.float32).sum(1, keepdim=True)
    rank = model._all_reduce(larger) + torch.ones_like(larger)
    lse = torch.logsumexp(model._all_reduce(logsumexp_large(local) * mine.view(1, tp)), dim=-1, keepdim=True)
    vals, idx = topk_large(local, N)
    gid = idx.to(torch.float32) + start
    cv = model._all_reduce((vals.unsqueeze(1) * mine.view(1, tp, 1)).reshape(R, tp * N))
    ci = model._all_reduce((gid.unsqueeze(1) * mine.view(1, tp, 1)).reshape(R, tp * N))
    tv, tj = torch.topk(cv, N, dim=-1)
    return torch.cat([rank, tgt - lse, torch.gather(ci, 1, tj), tv - lse], dim=1)
