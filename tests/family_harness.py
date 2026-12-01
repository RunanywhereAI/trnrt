"""Drive a models/plain.py PlainDecoder the way ModelRunner does, on the CPU, for the family tests: paged KV caches, a
state pool laid out as engine/state_pool.py lays it out (row 0 the scratch row, the last row the zero row), chunked
prefill with the runner's [row, ckpt_row, k] state slot, and batched decode steps. Returns fp32 logits instead of
sampling, so a test can compare every position against a reference forward. A model with host-computed ids (its
`host_ids`, as ModelRunner reads them) gets them for every call from the tokens each sequence was given, by position."""

from __future__ import annotations

import torch


class Harness:
    def __init__(
        self,
        model,
        page_size: int = 16,
        num_pages: int = 64,
        seqs: int = 4,
        ckpt_rows: int = 4,
        kv_dtype: torch.dtype | None = None,
    ):
        self.model, self.ps = model, page_size
        dt = kv_dtype or model.dtype
        slots = num_pages * page_size
        shapes = model.kv_shapes()
        k = [torch.zeros((slots, *s), dtype=dt) for s, _ in shapes]
        v = [torch.zeros((slots, *s), dtype=dt) for _, s in shapes]
        model.bind_kv_cache(k, v, page_size, max_rows=4096, max_keys=slots)
        states = [
            {n: torch.zeros((slots, *shp), dtype=model.dtype) for n, shp in d.items()}
            for d in model.token_state_shapes()
        ]
        if any(states):
            model.bind_token_states(states)
        model.bind_aux_kv([torch.zeros((slots, *a), dtype=dt) for a in model.aux_kv_shapes()])
        self.rows = 1 + seqs + ckpt_rows + 1  # scratch, seats, checkpoints, zero row (engine/state_pool.py)
        self.zero_row = self.rows - 1
        st = model.state_shapes()
        self.conv = [torch.zeros((self.rows, *c), dtype=model.dtype) for c, _ in st]
        self.rec = [torch.zeros((self.rows, *r), dtype=torch.float32) for _, r in st]
        if st:
            model.bind_state(self.conv, self.rec)
        self.has_state = bool(st)
        # Page 0 is the null page (padding writes there); sequence s owns pages 1 + s * per .. by position.
        self.per = (num_pages - 1) // seqs
        self.tokens: dict[int, dict[int, int]] = {}  # sequence -> position -> token id, for the host ids

    def ngram(self, spans: list[tuple[int, int, list[int]]], rows: int) -> dict:
        """{"ngram_ids": [rows, width]} of a model with host ids (ModelRunner._with_ngram): each (sequence, start, tokens)
        span's tokens recorded at its positions, the span's rows from the sequence's tokens so far, in order from row 0,
        zeros after; {} for a model without them."""
        h = getattr(self.model, "host_ids", None)
        if h is None:
            return {}
        out = torch.zeros(rows, h.width, dtype=torch.int64)
        o = 0
        for seq, start, toks in spans:
            known = self.tokens.setdefault(seq, {})
            known.update({start + i: t for i, t in enumerate(toks)})
            end = start + len(toks)
            ids = h.rows([known[q] for q in range(end)], start, end)  # a position never given is a KeyError
            out[o : o + len(toks)] = torch.from_numpy(ids)
            o += len(toks)
        return {"ngram_ids": out}

    def pages(self, seq: int) -> list[int]:
        return [1 + seq * self.per + j for j in range(self.per)]

    def _slots(self, seq: int, pos: torch.Tensor) -> torch.Tensor:
        pages = torch.tensor(self.pages(seq))
        return pages[pos // self.ps] * self.ps + pos % self.ps

    def prefill(
        self,
        ids: list[int],
        start: int = 0,
        seq: int = 0,
        row: int | None = None,
        bucket: int | None = None,
        ckpt: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Positions start .. start + len(ids) of sequence `seq` as one chunk padded to `bucket` rows; logits of the real
        rows [n, V]. row: its state row (default 1 + seq); ckpt (k, ckpt_row): the state after the chunk's first k rows
        also goes to ckpt_row."""
        n = len(ids)
        C = bucket or n
        ids_t = torch.zeros(C, dtype=torch.int64)
        ids_t[:n] = torch.tensor(ids)
        # padding rows at position 0, or at the chunk's first one for a model that asks for it (ModelRunner.prefill)
        pos = torch.full((C,), start if getattr(self.model, "PAD_AT_CHUNK_START", False) else 0, dtype=torch.int64)
        pos[:n] = torch.arange(start, start + n)
        P = -(-(start + n) // self.ps)
        table = torch.tensor(self.pages(seq)[:P])
        # padding: the null page's slots 1 .. page_size - 1 in turn (ModelRunner.pad_slots), slot 0 at a page of one slot
        slot = (
            (torch.arange(C, dtype=torch.int64) % (self.ps - 1) + 1)
            if self.ps > 1
            else torch.zeros(C, dtype=torch.int64)
        )
        slot[:n] = self._slots(seq, pos[:n])
        state = None
        if self.has_state:
            r = 1 + seq if row is None else row
            state = torch.tensor([r, 0, C]) if ckpt is None else torch.tensor([r, ckpt[1], ckpt[0]])
        extra = self.ngram([(seq, start, list(ids))], C)
        with torch.no_grad():
            return self.model.prefill_logits(ids_t, pos, table, slot, state, **extra)[:n]

    def decode(
        self, tokens: list[int], positions: list[int], seqs: list[int] | None = None, rows: list[int] | None = None
    ) -> torch.Tensor:
        """One token for each of B sequences at the given positions; logits [B, V]."""
        B = len(tokens)
        seqs = list(range(B)) if seqs is None else seqs
        pos = torch.tensor(positions)
        P = max(-(-(p + 1) // self.ps) for p in positions)
        table = torch.zeros(B, P, dtype=torch.int64)
        for b, s in enumerate(seqs):
            pg = self.pages(s)[:P]
            table[b, : len(pg)] = torch.tensor(pg)
        slot = torch.stack([self._slots(s, pos[b : b + 1])[0] for b, s in enumerate(seqs)])
        ctx = pos + 1
        state = None
        if self.has_state:
            state = torch.tensor([1 + s for s in seqs] if rows is None else rows)
        extra = self.ngram([(s, p, [t]) for s, p, t in zip(seqs, positions, tokens, strict=True)], B)
        with torch.no_grad():
            return self.model.decode_logits(torch.tensor(tokens), pos, table, ctx, slot, state, **extra)

    def copy_state(self, src: int, dst: int) -> None:
        """A state checkpoint saved or restored (ModelRunner.copy_state): every pool's row src onto row dst."""
        for p in self.conv + self.rec:
            p[dst] = p[src]
