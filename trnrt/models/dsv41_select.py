"""DeepSeek-V4.1-Flash's indexer selection without a sort: the `index_topk` largest scores of each row as a mask.

The indexer (dsv41_attn.indexer) scores every addressable compressed entry and keeps the best `index_topk` per query.
On trn2, compiled at -O2, the top-k op that `torch.topk` lowers to gave garbage for this selection at a 3,072-token
context (logprobs down to -2.98e6 nats a token; whether the op or the -O2 build was at fault was not separated, and the
top-k form was never tried at -O1). This bisection, compiled at -O1 and with short rows taking their reachable entries
(`select_short_rows`), passed each correctness check run on the device. Nothing here sorts: the keep-th largest score t of
each row is found by counting, and the selection is returned as a boolean mask.

Bisection over the ORDER of the fp32 values, not over their range. Invariant: count(s >= lo) >= keep > count(s >= hi).
Each round splits (lo, hi) at 0 when it holds both signs, at the geometric mean when one end is more than twice the other
(halving the exponent distance) and at the arithmetic mean otherwise (halving the floats of a binade), so after
BISECT_ROUNDS = 48 rounds lo and hi are ADJACENT floats (worst case about 41: one sign split, 9 to bring any two
magnitudes within a factor 2 of each other, 7 more down to the smallest normal when lo is 0, 24 for a binade), and t = lo
exactly. A bisection of the values themselves cannot separate two scores closer than range / 2^rounds, and these scores
range over many orders of magnitude with the unreachable entries at -inf.

Tie rule (`reference_mask` spells it out): exactly `keep` positions are selected (every position when a row has fewer);
every selected score is >= every unselected one; among the scores equal to the keep-th largest, the lowest indices are
taken. torch.topk returns the same set whenever the keep-th and (keep + 1)-th largest scores differ. -0.0 and +0.0 are
equal. Scores must not be NaN: what a row holding one selects is not defined (it is a mask, so never an index out of
range).

No comparison is written against a float literal (one can lower through f64, which neuronx-cc refuses); counts are float
sums of 0 / 1 (exact below 2^24 positions). The tied positions are filled lowest index first by a count search over the
position ("index": log2(N) + 1 more count rounds) or a running count, a cumsum within blocks of 128 plus the blocks'
prefix ("block"): "block" for a prefill chunk's scores [1, C, N], "index" otherwise, as measured fastest for each form.
"""

from __future__ import annotations

import torch

from .deepseek_v41 import topk_floor

BISECT_ROUNDS = 48
FLT_MAX = float(torch.finfo(torch.float32).max)


def _count(x: torch.Tensor) -> torch.Tensor:
    """How many of each row of the boolean x are True, [..., 1] fp32."""
    return x.float().sum(-1, keepdim=True)


def _split(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """A float strictly inside (lo, hi) that roughly halves the floats between them (rows of [..., 1], lo < hi; lo == hi
    gives lo): 0 when the interval holds both signs; else, on the magnitudes 0 <= x < y of its ends, sqrt(x y) when
    y > 2 x, (x + y) / 2 when y <= 2 x, and when x is 0 sqrt(y) 2^-63 (the geometric mean of y and the smallest normal
    2^-126) while that is below y / 2, y / 2 after."""
    zero = torch.zeros_like(lo)
    neg = hi <= zero  # within (-inf, 0]: mirror it
    pos = lo >= zero
    x = torch.where(neg, -hi, lo)
    y = torch.where(neg, -lo, hi)
    # An infinite end splits like the largest finite float (inf is the next float after it).
    xs, ys = torch.where(x > zero, x, zero), torch.where(y > zero, y, zero).clamp(max=FLT_MAX)
    ry = torch.sqrt(ys)
    tiny = ry * 2.0**-63
    m = torch.where(
        x > zero,
        torch.where(ys > x + x, torch.sqrt(xs) * ry, x * 0.5 + ys * 0.5),
        torch.where(tiny + tiny < ys, tiny, ys * 0.5),
    )
    # as models/topk.py's _split: halving each end apart rounds below the smallest normal, so the mean of lo == hi just
    # above it came out one float below them, and a row of [a, b, b] (b the float after a = 2^-126) selected 3 of k = 2
    m = torch.minimum(torch.maximum(m, xs), ys)  # the means of subnormals can round outside the ends
    m = torch.where((m == xs) & (ys > xs), ys, m)  # the mean rounded onto the lower end (e.g. FLT_MAX below an inf end)
    return torch.where(lo == hi, lo, torch.where(pos | neg, torch.where(neg, -m, m), zero))  # collapsed: keep the end


def _groups(rows: int, n: int) -> int:
    """Pieces each row's scores are cut into for counting, so that rows x pieces fills the 128 partitions of a
    NeuronCore: a count over 8 rows otherwise runs on 8 of them."""
    g = max(1, 128 // max(rows, 1))
    while g > 1 and n % g:
        g //= 2
    return g


def kth_value(scores: torch.Tensor, keep: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(lo, hi) [..., 1] bracketing the keep-th largest score t of each row: count(s >= lo) >= keep > count(s >= hi) and
    no float strictly between them, so t == lo; lo == hi == max when keep or more scores equal the max. Rows need at
    least keep scores."""
    *lead, n = scores.shape
    rows = 1
    for d in lead:
        rows *= d
    g = _groups(rows, n)
    # [rows * g, n / g]: each piece a row of its own (on the partition axis), the threshold of its row broadcast to it,
    # the piece counts summed per row
    s = scores.float().reshape(rows * g, n // g)

    def count(m):  # count(s >= m) per row, [rows, 1]
        c = _count(s >= (m if g == 1 else m.expand(rows, g).reshape(rows * g, 1)))
        return c if g == 1 else c.reshape(rows, g).sum(-1, keepdim=True)

    lo = s.amin(-1, keepdim=True).reshape(rows, g).amin(-1, keepdim=True)
    hi = s.amax(-1, keepdim=True).reshape(rows, g).amax(-1, keepdim=True)
    lo = torch.where(count(hi) >= keep, hi, lo)
    for _ in range(BISECT_ROUNDS):
        mid = _split(lo, hi)
        ok = count(mid) >= keep
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    return lo.reshape(*lead, 1), hi.reshape(*lead, 1)


def _first(tied: torch.Tensor, room: torch.Tensor, ties: str) -> torch.Tensor:
    """The first `room` positions (lowest index) of each row of the boolean `tied`."""
    if ties == "block":  # the running count as a cumsum within blocks of 128 plus the blocks' prefix
        *lead, n = tied.shape
        b = 128 if n >= 128 else n
        pad = -n % b
        t = tied.float()
        if pad:
            t = torch.cat([t, t.new_zeros(*lead, pad)], dim=-1)
        c = t.reshape(*lead, -1, b).cumsum(-1)  # [..., blocks, b]
        tot = c[..., -1]
        run = (c + (tot.cumsum(-1) - tot).unsqueeze(-1)).reshape(*lead, -1)[..., :n]
        return tied & (run <= room)
    N = tied.shape[-1]
    j = torch.arange(N, dtype=torch.int32, device=tied.device)
    lim = torch.zeros(*tied.shape[:-1], 1, dtype=torch.int32, device=tied.device)
    for b in range(N.bit_length() - 1, -1, -1):  # the largest lim with count(tied & j < lim) < room
        cand = lim + (1 << b)
        lim = torch.where(_count(tied & (j < cand)) < room, cand, lim)
    return tied & (j <= lim)


def topk_mask(scores: torch.Tensor, keep: int) -> torch.Tensor:
    """Boolean [..., N]: the `keep` largest scores of each row under the module's tie rule, by bisection."""
    if keep >= scores.shape[-1]:
        return torch.ones_like(scores, dtype=torch.bool)
    ties = "block" if scores.dim() == 3 and scores.shape[0] == 1 and scores.shape[1] > 1 else "index"
    s = scores.float()
    lo, hi = kth_value(s, keep)
    above = (s >= hi) & (hi > lo)  # lo == hi: the max itself is the threshold
    tied = (s >= lo) & ~above
    return above | _first(tied, keep - _count(above), ties)


def select_short_rows(score: torch.Tensor, reach: torch.Tensor, lens: torch.Tensor, k: int) -> torch.Tensor:
    """The indexer's selection [n, T, N]: a row that reaches at most k entries (`lens` <= k) takes `reach` itself, which
    is exactly the reference's pick there (every reachable entry is among its top k); the others take `topk_mask` ANDed
    with `reach`. The bisection sees zeros in the short rows, never a row with fewer than k finite scores: on trn2 it was
    clean at a 3,072-token context but NaN at 768, where every row reaches at most 384 of the 2,048 entries of the static
    width, until the short rows took `reach`. A NaN score (a cache row a query can reach that nothing wrote) is read at
    `topk_floor`, as dsv41_attn.safe_topk reads it: `topk_mask` needs scores without NaN, and a NaN in a long row would
    leave that row's selection empty."""
    short = (lens <= k).unsqueeze(-1)  # [n, T, 1]
    score = torch.where(torch.isnan(score), torch.full_like(score, topk_floor(score.dtype)), score)
    picked = topk_mask(torch.where(short, torch.zeros_like(score), score), k) & reach
    return torch.where(short, reach, picked)


def reference_mask(scores: torch.Tensor, keep: int) -> torch.Tensor:
    """The tie rule spelled out with a stable sort (tests): descending score, then ascending index."""
    if keep >= scores.shape[-1]:
        return torch.ones_like(scores, dtype=torch.bool)
    order = torch.sort(scores.float(), dim=-1, descending=True, stable=True).indices[..., :keep]
    return torch.zeros_like(scores, dtype=torch.bool).scatter(-1, order, True)
