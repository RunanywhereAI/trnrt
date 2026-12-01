"""GLM-5.3's router (trnrt/models/glm_moe_dsa.py route): its expert ids stay in [0, E) whatever the scores, as a device
top-k over NaN or -inf does not promise (a padded row's NaN scores would fault the expert gather on trn2), and every row
with finite scores is routed as transformers' GlmMoeDsaTopkRouter routes it, with one group and with several."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from trnrt.models import glm_moe_dsa


def _cfg(E=16, k=4, G=1, topk_group=1):
    return SimpleNamespace(
        num_experts=E,
        num_experts_per_tok=k,
        n_group=G,
        topk_group=topk_group,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )


def _layer(E=16, H=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return SimpleNamespace(router=torch.randn(E, H, generator=g), router_bias=torch.randn(E, generator=g) * 0.1)


def _reference(cfg, layer, x):
    """GlmMoeDsaTopkRouter's arithmetic, written out (no guard): sigmoid scores, the group limit, top-k on score + bias,
    weights from the uncorrected scores, normalised and scaled."""
    E, G = cfg.num_experts, cfg.n_group
    scores = torch.nn.functional.linear(x.float(), layer.router.float()).sigmoid()
    choice = scores + layer.router_bias
    group_scores = choice.view(-1, G, E // G).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=cfg.topk_group, dim=-1, sorted=False)[1]
    keep = torch.zeros_like(group_scores).scatter_(1, group_idx, 1).unsqueeze(-1).expand(-1, G, E // G).reshape(-1, E)
    ids = torch.topk(choice.masked_fill(~keep.bool(), float("-inf")), k=cfg.num_experts_per_tok, dim=-1)[1]
    w = scores.gather(1, ids)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return ids, w * cfg.routed_scaling_factor


@pytest.mark.parametrize(("G", "topk_group"), [(1, 1), (4, 2)])
def test_finite_rows_are_routed_as_transformers_does(G, topk_group):
    cfg, layer = _cfg(G=G, topk_group=topk_group), _layer()
    x = torch.randn(9, 32, generator=torch.Generator().manual_seed(1))
    ids, w = glm_moe_dsa.route(cfg, layer, x)
    rid, rw = _reference(cfg, layer, x)
    # the same expert set per row (top-k order is unspecified: sorted=False), with the same weight for each expert
    for r in range(x.shape[0]):
        got = dict(zip(ids[r].tolist(), w[r].tolist(), strict=True))
        want = dict(zip(rid[r].tolist(), rw[r].tolist(), strict=True))
        assert got.keys() == want.keys(), r
        assert all(abs(got[e] - want[e]) < 1e-6 for e in got), r


@pytest.mark.parametrize(("G", "topk_group"), [(1, 1), (4, 2)])
def test_a_nan_or_infinite_row_gets_expert_ids_in_range(G, topk_group, monkeypatch):
    """torch.topk on a CPU never returns an id out of range, so the device's behaviour is stood in for: over a row with
    NaN or -inf it returns 2**31 - 1, as the trn2 top-k returned 0xFFFFFFFF-like ids. The router must not pass such a
    row to a top-k over expert scores (both call forms are watched), and clamps what comes back. The one top-k that can
    meet -inf is the group top-k (G > 1): a padded row's group sum overflows (docs/KNOWN_ISSUES.md); its ids are
    clamped."""
    cfg, layer = _cfg(G=G, topk_group=topk_group), _layer()
    x = torch.randn(4, 32, generator=torch.Generator().manual_seed(2))
    x[1] = float("nan")  # a padded row: every score NaN
    x[2, 0] = float("inf")  # one input inf: some scores +-inf or NaN after the sigmoid
    rid, _ = _reference(cfg, layer, x)
    real, seen = torch.topk, []

    def device_topk(t, k, dim=-1, largest=True, sorted=True):  # noqa: A002  torch.topk's own argument names
        v, i = real(t, k, dim=dim, largest=largest, sorted=sorted)
        bad = (t != t) | (t == float("-inf"))
        seen.append(bool(bad.any()))
        return v, torch.where(bad.any(dim=dim, keepdim=True), torch.full_like(i, 2**31 - 1), i)

    monkeypatch.setattr(torch, "topk", device_topk)
    monkeypatch.setattr(torch.Tensor, "topk", device_topk)
    ids, _ = glm_moe_dsa.route(cfg, layer, x)
    # the calls in order: G > 1, each group's two best, the group top-k, the expert top-k; G == 1, the expert top-k
    assert len(seen) == (3 if G > 1 else 1)
    assert not any(b for j, b in enumerate(seen) if not (G > 1 and j == 1)), seen
    assert ids.min() >= 0 and ids.max() < cfg.num_experts
    assert set(ids[0].tolist()) == set(rid[0].tolist()) and set(ids[3].tolist()) == set(rid[3].tolist())


@pytest.mark.parametrize(("G", "topk_group"), [(1, 1), (4, 2)])
def test_the_router_clamps_whatever_ids_the_top_k_returns(G, topk_group, monkeypatch):
    """Every top-k answering ids out of range, on finite rows: the router's ids still index the experts."""
    cfg, layer = _cfg(G=G, topk_group=topk_group), _layer()
    x = torch.randn(3, 32, generator=torch.Generator().manual_seed(4))
    real = torch.topk

    def wild_topk(t, k, dim=-1, largest=True, sorted=True):  # noqa: A002  torch.topk's own argument names
        v, i = real(t, k, dim=dim, largest=largest, sorted=sorted)
        return v, torch.full_like(i, 2**31 - 1)

    monkeypatch.setattr(torch, "topk", wild_topk)
    monkeypatch.setattr(torch.Tensor, "topk", wild_topk)
    ids, _ = glm_moe_dsa.route(cfg, layer, x)
    assert ids.min() >= 0 and ids.max() < cfg.num_experts


@pytest.mark.parametrize(("G", "topk_group"), [(1, 1), (4, 2)])
def test_every_top_k_of_the_router_is_sorted(G, topk_group, monkeypatch):
    """neuronx-cc lowers a sorted top-k to its TopK and an unsorted one to a full sort of the row, which it refuses on
    trn2 (NCC_EVRF029 over the router's [1, 256] row, SDK 2.32): the router never asks for sorted=False."""
    cfg, layer = _cfg(G=G, topk_group=topk_group), _layer()
    x = torch.randn(3, 32, generator=torch.Generator().manual_seed(3))
    real, calls = torch.topk, []

    def recording_topk(t, k, dim=-1, largest=True, sorted=True):  # noqa: A002  torch.topk's own argument names
        calls.append(sorted)
        return real(t, k, dim=dim, largest=largest, sorted=sorted)

    monkeypatch.setattr(torch, "topk", recording_topk)
    monkeypatch.setattr(torch.Tensor, "topk", recording_topk)
    glm_moe_dsa.route(cfg, layer, x)
    assert calls and all(calls), calls
