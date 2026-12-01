"""DeepSeek-V4.1-Flash's sort-free indexer selection (trnrt/models/dsv41_select.py) against a stable sort, and its place
in the indexer (dsv41_attn.indexer, TRNRT_DSV41_SELECT).

The tie rule under test: exactly `keep` positions per row; every selected score >= every unselected one; among the
scores equal to the keep-th largest, the lowest indices. torch.topk picks the same SET whenever the keep-th and
(keep + 1)-th scores differ. Short rows (no more than k reachable entries) take their reachable entries.
"""

from __future__ import annotations

import math

import pytest
import torch

from trnrt.models import dsv41_attn as A
from trnrt.models import dsv41_select as S


def _scores(kind: str, rows: int, n: int, g: torch.Generator) -> torch.Tensor:
    if kind == "randn":
        return torch.randn(rows, n, generator=g)
    if kind == "integers":  # many tied at the threshold
        return torch.randint(-3, 4, (rows, n), generator=g).float()
    if kind == "zeros":  # a relu-sum indexer with dead keys: exact 0s of both signs beside tiny values
        s = torch.relu(torch.randn(rows, n, generator=g)) * (torch.rand(rows, n, generator=g) - 0.5) * 1e-6
        s[:, ::3] = 0.0
        s[:, 1::5] = -0.0
        return s
    if kind == "wide":  # magnitudes from underflow to overflow, both signs, infinities
        return torch.sign(torch.randn(rows, n, generator=g)) * torch.exp(torch.randn(rows, n, generator=g) * 30)
    if kind == "unreachable":  # the indexer's rows: reachable scores, the rest -inf
        s = torch.randn(rows, n, generator=g) * 10
        s[:, n // 3 :] = -math.inf
        return s
    if kind == "ulps":  # distinct scores one ulp apart at the threshold
        s = torch.randn(rows, n, generator=g)
        s[:, : n // 2] = 1.0 + torch.randint(0, 4, (rows, n // 2), generator=g).float() * 2**-23
        return s
    if kind == "equal":
        return torch.full((rows, n), 0.37)
    raise ValueError(kind)


KINDS = ["randn", "integers", "zeros", "wide", "unreachable", "ulps", "equal"]


@pytest.mark.parametrize("prefill", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_the_selection_follows_the_tie_rule(kind, prefill):
    """A prefill chunk's scores [1, C, N] (ties filled by the block-wise running count) and a decode step's [B, 1, N]
    (by the count search over the position)."""
    g = torch.Generator().manual_seed(KINDS.index(kind))
    for _ in range(8):
        n = int(torch.randint(16, 2000, (1,), generator=g))
        keep = int(torch.randint(1, n, (1,), generator=g))
        s = _scores(kind, 4, n, g)
        s = s.view(1, 4, n) if prefill else s.view(4, 1, n)
        got = S.topk_mask(s, keep)
        assert torch.equal(got, S.reference_mask(s, keep)), (kind, n, keep)
        assert (got.sum(-1) == keep).all()


@pytest.mark.parametrize("kind", KINDS)
def test_the_bisection_ends_on_adjacent_floats(kind):
    """lo is the keep-th largest score and hi the next float up (or lo == hi == max): exact, in every kind of row and
    within BISECT_ROUNDS. (A keep-th largest of -inf, more picks than reachable entries, is the tie rule's case above:
    lo is -inf and hi any float below the reachable scores.)"""
    g = torch.Generator().manual_seed(100 + KINDS.index(kind))
    for _ in range(8):
        n = int(torch.randint(16, 2000, (1,), generator=g))
        keep = int(torch.randint(1, n // 3 if kind == "unreachable" else n, (1,), generator=g))
        s = _scores(kind, 4, n, g)
        lo, hi = S.kth_value(s, keep)
        t = torch.sort(s, dim=-1, descending=True).values[:, keep - 1 : keep]
        assert torch.equal(lo, t)
        assert ((lo == hi) | (torch.nextafter(lo, torch.full_like(lo, math.inf)) == hi)).all()


def test_the_same_set_as_torch_topk_without_ties():
    g = torch.Generator().manual_seed(7)
    s = torch.randn(16, 4096, generator=g)
    want = torch.zeros_like(s, dtype=torch.bool).scatter(-1, torch.topk(s, 512, dim=-1).indices, True)
    assert torch.equal(S.topk_mask(s, 512), want)
    assert S.topk_mask(s[:, :10], 10).all() and S.topk_mask(s[:, :10], 50).all()


def _case(seed, n=1, T=32, N=96, k=8):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(1, 3 * k, (n, T), generator=g)
    reach = torch.arange(N) < lens.unsqueeze(-1)
    score = torch.randn(n, T, N, generator=g).masked_fill(~reach, -math.inf)
    return score, reach, lens, k


@pytest.mark.parametrize("seed", range(3))
def test_short_rows_take_reach_and_long_rows_the_selection(seed):
    score, reach, lens, k = _case(seed)
    short = lens <= k
    assert short.any() and (~short).any()
    got = S.select_short_rows(score, reach, lens, k)
    assert torch.equal(got[short], reach[short])
    assert torch.equal(got[~short], (S.reference_mask(score, k) & reach)[~short])
    assert (got.sum(-1) == torch.minimum(lens, torch.tensor(k))).all()  # k picks, or every reachable one


@pytest.mark.parametrize(
    ("row", "k", "want"),
    [
        ([2.0, math.nan, 3.0, -math.inf], 1, [0, 0, 1, 0]),  # unread, the NaN bounds picked index 0
        ([-1.0, math.nan, -2.0, 5.0, -math.inf], 2, [1, 0, 0, 1, 0]),  # unread, the row selected nothing
        ([2.0, 1.0, 3.0, -math.inf], 1, [0, 0, 1, 0]),  # the finite control
    ],
)
def test_a_long_row_with_a_nan_score_still_selects_its_best_entries(row, k, want):
    """A long row (more than k reachable entries) holding NaN, as an unwritten cache row a query can reach gives: with
    the NaN in the bisection its bounds were NaN, and the row picked the wrong entries or none. The NaN is read at
    topk_floor first, as safe_topk reads it, so the row keeps its k best finite entries."""
    n = len(row)
    score = torch.tensor(row).view(1, 1, n)
    lens = torch.tensor([[n - 1]])
    reach = torch.arange(n) < lens.unsqueeze(-1)
    assert S.select_short_rows(score, reach, lens, k).view(-1).int().tolist() == want


@pytest.mark.parametrize("shape", [(1, 1, 4), (2, 1, 4), (1, 3, 4)])  # decode rows, and a prefill chunk's
def test_ties_just_above_the_smallest_normal_select_exactly_k(shape):
    """[a, b, b, -inf] with a = 2^-126 and b the next float, k 2: the mean of lo == hi == b, its ends halved apart, came
    out as a, so lo fell below the k-th score and the row took a third entry."""
    a = 2.0**-126
    b = float(torch.nextafter(torch.tensor(a), torch.tensor(math.inf)))
    s = torch.tensor([a, b, b, -math.inf]).expand(*shape).contiguous()
    lens = torch.full(shape[:2], 3)
    reach = torch.arange(4) < lens.unsqueeze(-1)
    assert (S.select_short_rows(s, reach, lens, 2).int() == torch.tensor([0, 1, 1, 0])).all()
    lo, _ = S.kth_value(s, 2)
    assert (lo == b).all()


def test_random_long_rows_with_a_nan_pick_k_entries_as_the_reference_does():
    g = torch.Generator().manual_seed(11)
    for _ in range(50):
        score, reach, lens, k = _case(int(torch.randint(0, 10_000, (1,), generator=g)), n=1, T=8, N=64)
        long_rows = torch.nonzero(lens[0] > k).flatten().tolist()
        for t in long_rows:  # a NaN in every long row, at a reachable entry
            score[0, t, int(torch.randint(0, int(lens[0, t]), (1,), generator=g))] = math.nan
        got = S.select_short_rows(score, reach, lens, k)
        clean = torch.where(torch.isnan(score), torch.full_like(score, torch.finfo(torch.bfloat16).min), score)
        want = S.reference_mask(clean, k) & reach
        for t in long_rows:
            assert torch.equal(got[0, t], want[0, t]) and int(got[0, t].sum()) == k


def test_only_the_guard_keeps_the_short_rows_from_a_selection_that_drops_them(monkeypatch):
    """The positive control: a selection that picks nothing on every row. Only the guard keeps the short rows' picks."""
    score, reach, lens, k = _case(5)
    short = lens <= k
    monkeypatch.setattr(S, "topk_mask", lambda s, keep: torch.zeros_like(s, dtype=torch.bool))
    got = S.select_short_rows(score, reach, lens, k)
    assert torch.equal(got[short], reach[short]) and not got[~short].any()


def test_the_indexer_selects_by_bisection_unless_told_topk(monkeypatch):
    """TRNRT_DSV41_SELECT: bisect by default (the device form), topk on request; anything else is refused."""
    monkeypatch.delenv("TRNRT_DSV41_SELECT", raising=False)
    assert A.select_form() == "bisect"
    monkeypatch.setenv("TRNRT_DSV41_SELECT", "topk")
    assert A.select_form() == "topk"
    monkeypatch.setenv("TRNRT_DSV41_SELECT", "radix")
    with pytest.raises(ValueError, match="bisect or topk"):
        A.select_form()


@pytest.mark.parametrize("form", ["bisect", "topk"])
def test_the_engine_selects_through_the_chosen_form_and_matches_the_reference(tmp_path, monkeypatch, form):
    """The tiny released-format model (index_topk 8 over up to 29 entries: long rows and short ones) through the engine,
    in full precision: the indexer's selections go through select_short_rows exactly when the form is bisect, and either
    form's greedy tokens equal the reference's."""
    from tests import dsv41_engine_util as U
    from tests.test_deepseek_v41_engine import engine, prompts
    from trnrt.engine.request import SamplingParams

    monkeypatch.setenv("TRNRT_DSV41_QUANTIZE", "0")
    monkeypatch.setenv("TRNRT_DSV41_SELECT", form)
    calls = []
    real = S.select_short_rows

    def spy(score, reach, lens, k):
        calls.append(bool((lens > k).any()))
        return real(score, reach, lens, k)

    monkeypatch.setattr(S, "select_short_rows", spy)
    state, _ = U.make(tmp_path, seed=3)
    ps = prompts((23, 11), 4)
    with torch.no_grad():
        got = engine(str(tmp_path)).generate(ps, SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True))
        want = [U.greedy(U.reference(state), p, 6) for p in ps]
    assert [r.output_ids for r in got] == want
    assert (any(calls) and len(calls) > 0) == (form == "bisect")
