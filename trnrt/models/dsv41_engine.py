"""DeepSeek-V4.1-Flash as an engine model: the paged compressed-key caches, the per-request state rows and the host's
Engram ids around the decoder of dsv41_model, behind the runner's contract (`models/plain.py` PlainDecoder).

What the engine gives a model: a page pool addressed by one block table per request, a state pool of rows (a request's
row, and checkpoint rows for the prefix cache), and graphs called as `forward_decode` (B sequences x 1 token) and
`forward_prefill` (one sequence's chunk of C tokens). The model's own cache layout, mapped onto that:

  window ring    STATE row, `conv` pool of a pseudo state layer: [n_layers, window, head_dim] in the model dtype. Slot =
                 position mod window; which positions are valid is derived from the query's position, so a row that
                 is reused needs no reset. Each step writes by gather-then-write: a ring slot takes the newest live
                 position of the step that maps to it, else keeps its value, so no scatter has duplicate destinations
                 at any chunk length.
  open group     STATE row, `rec` pool of the same pseudo layer: [ratio-2 key sources, 2 (kv, score), head_dim] in fp32,
                 the last token's compressor inputs, which a ratio-2 group whose first token ended the previous step
                 needs. Ratio 1 has no open group. Only ratios 1 and 2 exist (checked).
  compressed     PAGES: the K cache of one pseudo KV layer per key SOURCE (not per layer) holds the compressed latents,
  keys           its V cache the index keys. An entry of ratio r is stored as r PIECES in the r token slots of its
                 group (entry j, piece i at token position j * r + i), so entries advance at token rate on the
                 request's ordinary block table. A compacted entry page would, on a shared prefix, be written by the
                 second request into a page the first one still owns.

Every row copy the engine makes (prefix checkpoints, restoring one, moving a seat) copies the state pools whole, so the
ring and the open groups follow the request through all of them with no model code. A page boundary must
not split a compressed group (a prefix hit would then close a group in a shared page), so `bind_kv_cache` refuses a page
size that is not a multiple of every ratio.

state_slot: decode [B], the rows of the B sequences (padded rows: the scratch row 0, which they may read and write and
which nothing real reads); prefill [row, ckpt_row, k]: the chunk's row, and the row that takes the state after the
chunk's first k real rows (the prefix cache's in-chunk checkpoint; k = C and the scratch row mean none). A sequence
whose first position is 0 needs no zeroed row: every read of state is of a position the sequence itself wrote or is
masked by position (a ring slot of a negative position).
Padding never writes a live row's state or a real page: padded prefill rows (slot_mapping below page_size) and padded
decode rows write only the scratch state row 0 and slots of the null page.

Engram ids are hashed on the host (`host_ids`, dsv41_engram.EngramHostIds, set at load): the hash is int64 multiply,
XOR and modulo on values up to 2^63, and the table split divides by a row count, which a device whose integer products
go through fp32 does not compute exactly. The runner passes every call's rows as `ngram_ids` [rows, width] (each rank's
owner and local row of every n-gram, zeros for padding rows), and the engine steps the model without overlap, since the
ids read every input token. The first graph of a call (the prefill's prep graph; the whole decode graph) looks every
Engram layer up with ONE all-reduce (dsv41_engram.lookup_rows) and carries the rows beside the embedding in the hidden
state, h [rows, dim + Engram width], to the layers. The ids equal the reference's stateful hash
(tests/test_deepseek_v41_engine.py).

Prefill is ONE graph over all layers. The runner cuts prefill into runs of layers and a layer's attention selects with
the top-k of the last index layer before it, which a cut in between would have to carry across graphs; `group_fn`
therefore runs every layer in the run that starts at layer 0 and returns the hidden state unchanged for the others, and
that first run ends in the final collapse of the streams. `layer_tensors` is empty (the run closes over its modules) and
`layer_kind` is unique per layer. Design concern for a device (not run on one): a graph of all layers, and of the
attention of a whole chunk against every cached entry, is larger than the layer runs the runner otherwise compiles; a
device path would want the runner to cut at index layers, or the selection carried between graphs.

Write form. A graph that writes one tensor from several places (a ring per layer, the open groups per source and half,
a request's row and its checkpoint row), with reads of it between the writes, went wrong on trn2 once a step had two or
more rows: a later layer's ring entries landed in an earlier layer's slots. All the reads first, then ONE combined flat
`index_copy_` per tensor, was right. `EngineCaches` therefore has a deferred form: every write of the graph is queued
under a string tag and `flush()`, called once after the last layer, writes each tensor with ONE flat `index_copy_` of
the concatenated rows. It is used for a prefill chunk (always: each ring layer and open group is written for the
request's row and for the checkpoint row) and for decode at B >= 2; decode at B = 1 keeps its in-place writes. Grouping
is by tag, never by `id(tensor)`: an id() of a tensor in traced code makes the tracer guard on that tensor's identity,
which is avoided. The values written are the same as in place (the CPU caches are bit-equal,
tests/test_deepseek_v41_engine.py). What is deferred, and why no read of the graph needs it:
- the window ring [rows, layers, W, D] and the open groups: a layer reads only its own ring entry and a source's
  open-group entry, and reads each before its single write; no entry is written and then read again in the same graph.
- the paged compressed latents and index keys of each key source: a layer that reads them in the graph takes the entries
  produced in this same graph from their in-graph values (`dsv41_attn._substitute`, which overrides exactly the
  entries a source writes), so no read depends on the write having landed; entries the graph does not write are read
  as they were, and no graph reads a cache after scattering into it.
No two writes of one flush that carry DIFFERENT values share a destination that is read (`flush`), so the plain
`index_copy_` needs no ordering between them.

Not served: speculative decoding (the checkpoint's draft head is not part of this model), mixed batches, an FP8 KV
cache, experts other than the dense slots of the XLA path, attention tensor parallelism that differs from tp (DP
attention)."""

from __future__ import annotations

import os

import torch
from torch import nn

from . import dsv41_attn as A
from .deepseek_v41 import hc_collapse
from .dsv41_engram import compressed_token_map
from .dsv41_model import Block, source_maps, tp_moe_layout, vocab_logits
from .plain import PlainDecoder

# neuronx-cc refuses a graph past 5M instructions; the prefill graphs lift that (extra_compiler_args)
PREFILL_INSTRUCTION_LIMIT = "--internal-max-instruction-limit=30000000"


def _imod(x: torch.Tensor, d: int) -> torch.Tensor:
    return torch.fmod(x, d)


def _quantize_default() -> bool:
    """The released numerics unless TRNRT_DSV41_QUANTIZE is 0 / false / off."""
    return os.environ.get("TRNRT_DSV41_QUANTIZE", "1").strip().lower() not in ("0", "false", "off")


class _KvSource:
    """A pseudo KV layer: the compressed keys (K) and index keys (V) of one key source, one row per token slot."""

    def __init__(self, layer: int, k_width: int, v_width: int):
        self.layer, self._k, self._v = layer, (1, k_width), (1, v_width)
        self.k_cache = self.v_cache = None

    def kv_shape(self):
        return self._k, self._v


class _StateRows:
    """A pseudo state layer: one `conv` row (model dtype) and one `rec` row (fp32) per request."""

    def __init__(self, conv: tuple[int, ...], rec: tuple[int, ...]):
        self._shapes = (conv, rec)
        self.conv_state = self.rec_state = None

    def state_shape(self):
        return self._shapes


class EngineCaches(A.Caches):
    """`dsv41_attn.Caches` over the engine's pools for one call: n requests (rows), their block tables [n, P], their
    state rows [n], and for a prefill chunk the checkpoint row and the number k of real rows it takes the state after.

    Reads of the window and of this step's own compressor inputs are served from the state rows and from the values the
    step just computed; the compressed keys are read and written through the block table.

    defer: every write waits for `flush()` at the end of the graph, one flat `index_copy_` per tensor, the writes of
    several layers (and of a request's row and its checkpoint row) concatenated in call order. Tensors are grouped by a
    string tag, never by `id(tensor)`. See the module docstring for which writes these are and why none is read back."""

    def __init__(self, model: DeepseekV41ForCausalLM, table, rows, step: A.Step, ckpt=None, defer: bool = False):
        self.m, self.table, self.rows, self.step, self.ckpt = model, table, rows, step, ckpt
        self.defer = defer
        self._pending: dict[str, tuple[torch.Tensor, list, list]] = {}
        self.ps = model.page_size
        self.pos0 = step.pos[:, :1]
        self._buf: dict = {}
        self._prev: dict = {}
        T = step.T
        # the rows that count towards the checkpoint: the chunk's first k
        self.live_k = None if ckpt is None else step.live & (torch.arange(T, device=step.pos.device) < ckpt[1])

    # -- addressing -------------------------------------------------------------------------------
    def _slot(self, tok: torch.Tensor) -> torch.Tensor:
        """token position (>= 0, < width) -> flat slot through this request's block table."""
        P = self.table.shape[1]
        page = self.table.gather(1, A._idiv(tok, self.ps).clamp(0, P - 1).flatten(1)).view_as(tok)
        return page * self.ps + _imod(tok, self.ps)

    def width(self, group: str, key: int) -> int:
        return self.table.shape[1] * self.ps // self.m.ratio(key)

    # -- reads ------------------------------------------------------------------------------------
    def read(self, group: str, key: int, idx: torch.Tensor) -> torch.Tensor:
        n = idx.shape[0]
        if group == "window":
            W = self.m.window_size
            ring = self.m.ring[self.rows, key]  # [n, W, D]
            s = _imod(idx + W, W).clamp(0, W - 1)  # idx >= -W
            return ring.gather(1, s.unsqueeze(-1).expand(n, idx.shape[1], ring.shape[-1]))
        if group in ("tok_kv", "tok_score"):
            buf = self._buf[(group, key)]  # [n, T, D] fp32: this step's values
            T = buf.shape[1]
            rel = idx - self.pos0
            inside = (rel >= 0) & (rel < T)
            cur = buf.gather(1, rel.clamp(0, T - 1).unsqueeze(-1).expand(n, idx.shape[1], buf.shape[-1]))
            prev = self._prev[(group, key)].unsqueeze(1)  # [n, 1, D]: the open group's token from before the step
            return torch.where(inside.unsqueeze(-1), cur, prev.expand_as(cur))
        cache, r = self._paged(group, key)
        N = idx.shape[1]
        tok = idx.unsqueeze(-1) * r + torch.arange(r, device=idx.device)  # [n, N, r]
        bad = (idx < 0) | (idx >= self.width(group, key))
        slot = torch.where(bad.unsqueeze(-1), torch.zeros_like(tok), self._slot(tok.clamp(min=0)))
        return cache[slot.flatten()].reshape(n, N, -1)

    # -- writes -----------------------------------------------------------------------------------
    def _stage(self, tag: str, target: torch.Tensor, slots: torch.Tensor, vals: torch.Tensor) -> None:
        """Queue rows `vals` for rows `slots` of the flat view `target`, under the string `tag`."""
        entry = self._pending.setdefault(tag, (target, [], []))
        entry[1].append(slots)
        entry[2].append(vals)

    def flush(self) -> None:
        """The deferred writes, after every read of the graph: ONE flat index_copy_ per tensor of the concatenated rows,
        in the order of the calls that queued them, as the combined write that ran right on trn2 does. index_copy_
        leaves a destination that appears twice in its index undefined, and no write here needs an order, because a
        destination is named twice in one flush only where any order gives the same bytes or nobody reads them:
        - state rows (ring, open groups): a live row is a request's own state row, and a request is in a call once,
          so live writes never share one. A destination repeats only at the scratch row 0, which padded decode rows
          share (and the warmup's prefill, whose row and checkpoint row are both 0); a row that writes there has no
          live position, so every such write carries what row 0 held before the graph: equal values.
        - pages (compressed latents, index keys): a live entry goes to its own token slot of a page its request owns,
          and entries are distinct. A dead one goes to slots 1 .. page_size - 1 of the null page in turn, where several
          may meet with different values; nothing reads those slots unmasked (a padded row reads slot 0 only, and a
          real row's null-page entries are past its reach, zeroed before any matmul).
        The CPU applies the rows in order, as the immediate form does, so its caches stay bit-equal to that form's."""
        for target, slots, vals in self._pending.values():
            target.index_copy_(0, torch.cat(slots), torch.cat(vals))
        self._pending.clear()

    def write(self, group: str, key: int, idx: torch.Tensor, val: torch.Tensor, live: torch.Tensor) -> None:
        n = idx.shape[0]
        if group == "window":
            self._write_ring(key, idx, val, live)
            return
        if group in ("tok_kv", "tok_score"):
            # this step's values, for the reads that follow; the open-group row keeps the LAST live token's, and a
            # group that closes in this step reads the token before it from the row as it was BEFORE this write
            j = self.m.open_index(key)
            g = 0 if group == "tok_kv" else 1
            st = self.m.open_group
            prev = st[self.rows, j, g]
            self._prev[(group, key)] = prev
            self._buf[(group, key)] = val.float()
            self._put_open(st, self.rows, j, g, self._open_after(val, live, prev))
            if self.ckpt is not None:
                self._put_open(st, self.ckpt[0], j, g, self._open_after(val, self.live_k, prev))
            return
        cache, r = self._paged(group, key)
        G = idx.shape[1]
        ok = live & (idx >= 0) & (idx < self.width(group, key))
        tok = idx.unsqueeze(-1) * r + torch.arange(r, device=idx.device)
        # pieces that are not written go to slots 1 .. page_size - 1 of the null page in turn, never slot 0 (a padded
        # row reads slot 0); at page_size 1 the null page has only slot 0, and a spill must not land on page 1
        spill = torch.arange(n * G * r, device=idx.device).view(n, G, r)
        pad = 1 + _imod(spill, self.ps - 1) if self.ps > 1 else torch.zeros_like(spill)
        slot = torch.where(ok.unsqueeze(-1), self._slot(tok.clamp(min=0)), pad)
        if self.defer:
            self._stage(
                f"{group}:{key}",
                cache.view(cache.shape[0], -1),
                slot.flatten(),
                val.reshape(n * G * r, -1).to(cache.dtype),
            )
            return
        cache.index_put_((slot.flatten(),), val.reshape(n * G * r, 1, -1).to(cache.dtype))

    @staticmethod
    def _open_after(val, live, prev) -> torch.Tensor:
        """The open-group row after the step: the last live token's value, or `prev` when none is live."""
        n, T = live.shape
        last = torch.where(live, torch.arange(T, device=val.device), torch.full_like(live, -1, dtype=torch.long)).amax(
            -1
        )
        pick = val.float().gather(1, last.clamp(min=0).view(n, 1, 1).expand(n, 1, val.shape[-1]))[:, 0]
        return torch.where((last >= 0).unsqueeze(-1), pick, prev)

    def _put_open(self, st, rows, j: int, g: int, new: torch.Tensor) -> None:
        if self.defer:  # st [rows, sources, 2, D] as flat rows ((row * sources) + source) * 2 + g
            self._stage("open", st.view(-1, st.shape[-1]), (rows * st.shape[1] + j) * 2 + g, new)
            return
        st.index_put_((rows, torch.full_like(rows, j), torch.full_like(rows, g)), new)

    def _write_ring(self, layer: int, pos: torch.Tensor, val: torch.Tensor, live: torch.Tensor) -> None:
        """Layer `layer`'s window ring, by gather-then-write: ring slot s takes the newest live position q <= last with
        q = s mod W if q lies in this step, else keeps its value. One gather of the read row's ring, before any
        write."""
        ring = self.m.ring
        old = ring[self.rows, layer]  # [n, W, D]
        targets = [(self.rows, live)] + ([] if self.ckpt is None else [(self.ckpt[0], self.live_k)])
        for rows, lv in targets:
            new = self._ring_after(pos, val, lv, old)
            if self.defer:  # ring [rows, layers, W, D] as flat rows row * layers + layer
                self._stage("ring", ring.view(-1, *ring.shape[2:]), rows * ring.shape[1] + layer, new)
            else:
                ring.index_put_((rows, torch.full_like(rows, layer)), new)

    def _ring_after(self, pos, val, live, old) -> torch.Tensor:
        n, T = pos.shape
        W = old.shape[1]
        first = torch.where(self.step.live, pos, torch.full_like(pos, A.POS_BIG)).amin(-1, keepdim=True)
        last = torch.where(live, pos, torch.full_like(pos, -1)).amax(-1, keepdim=True)
        s = torch.arange(W, device=pos.device).unsqueeze(0)
        q = last - _imod(last - s + W, W)  # last - s + W >= 0
        take = (q >= first) & (q >= 0)
        j = (q - self.pos0).clamp(0, T - 1)
        cur = val.gather(1, j.unsqueeze(-1).expand(n, W, val.shape[-1])).to(old.dtype)
        return torch.where(take.unsqueeze(-1), cur, old)

    def _paged(self, group: str, key: int):
        k = self.m.source_index(key)
        return (self.m.kv_sources_layers[k].k_cache if group == "comp" else self.m.kv_sources_layers[k].v_cache), (
            self.m.ratio(key)
        )


class DeepseekV41ForCausalLM(PlainDecoder):
    """The engine's model for `DeepseekV41ForCausalLM` (models/families.py): PlainDecoder's embedding, final norm, head
    and sampler around dsv41_model's blocks, which hold the layers' weights under the reference's names. The residual of
    a token is the model's hc_mult streams: `_run_layers` expands the embedding to them, runs every block, and collapses
    the streams with the last FFN's `pre` (so the hidden state the base class's final norm and head see is [rows, dim]).

    `quantize`: the released model's numerics, the activation roundings of dsv41_quant (the default); the environment
    variable TRNRT_DSV41_QUANTIZE=0 (read when a model is built, so by every tensor-parallel rank) builds the
    full-precision form instead, and the class attribute, when set to True or False, overrides the variable."""

    quantize: bool | None = None
    # The runner puts a prefill chunk's padding rows at the chunk's first position, not 0 (engine/model_runner.py): a
    # layer reads only the window behind a query and the compressed entries up to it, so at position 0 a padding row of
    # a later chunk sees no key at all, and the device's answer for such a row (NaN on trn2) reached the live rows.
    PAD_AT_CHUNK_START = True

    def __init__(
        self,
        cfg,
        dtype: torch.dtype,
        max_positions: int,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group=None,
        keep_fp8: bool = False,
        vocab_parallel: bool = False,
        moe_kernel: str = "xla",
        attn_tp: int | None = None,
        attn_group=None,
        mtp: bool = False,
    ):
        if moe_kernel != "xla":
            raise NotImplementedError(
                f"{cfg.architecture}: moe_kernel {moe_kernel!r}; the dense slots of the XLA path only"
            )
        if cfg.tie_word_embeddings:
            raise NotImplementedError(f"{cfg.architecture}: tied embeddings")
        if tp_size > 1 and not vocab_parallel:
            raise NotImplementedError(
                f"{cfg.architecture}: tp > 1 needs vocab_parallel (the checkpoint reader cuts the rows)"
            )
        v = cfg.v41
        bad = sorted({v.ratio(s) for s in v.kv_source_layers if s < v.n_layers} - {1, 2})
        if bad:
            raise NotImplementedError(f"compress ratios {bad}: the open-group state row holds one token (ratio 2)")
        if v.vocab_size % tp_size:
            raise ValueError(f"tp={tp_size} does not divide vocab_size={v.vocab_size}")
        # attributes the layer builder and the cache hooks read, set before the base class builds the layers
        self.v = v
        self.window_size = v.window_size
        self.kv_sources, self.index_sources, self.kv_source, self.index_owner = source_maps(v)
        self.r2 = tuple(s for s in self.kv_sources if v.ratio(s) == 2)
        self.engram_layers = tuple(i for i in range(v.n_layers) if i in tuple(v.engram_layer_ids))
        self.kv_sources_layers = [
            _KvSource(s, v.head_dim // v.ratio(s), v.index_head_dim // v.ratio(s)) for s in self.kv_sources
        ]
        self._ring_state = _StateRows((v.n_layers, v.window_size, v.head_dim), (max(1, len(self.r2)), 2, v.head_dim))
        self.ring = self.open_group = None
        # the runner's host ids (engine/model_runner.py): the Engram hash, set at load (dsv41_engram.EngramHostIds)
        self.host_ids = None
        self.defer_writes: bool | None = None  # None: the rule of `_run_layers`; True / False force a form (tests)
        self.quantize = _quantize_default() if type(self).quantize is None else type(self).quantize
        super().__init__(
            cfg,
            dtype,
            max_positions,
            tp_rank,
            tp_size,
            tp_group,
            keep_fp8=keep_fp8,
            vocab_parallel=vocab_parallel,
            moe_kernel=moe_kernel,
            attn_tp=attn_tp,
            attn_group=attn_group,
            mtp=mtp,
        )
        # the head is fp32 in the reference whatever the model dtype
        self.lm_head = nn.Parameter(torch.empty(self.vocab_rows, v.dim, dtype=torch.float32), requires_grad=False)

    # -- the layers ---------------------------------------------------------------------------------
    def build_layer(self, i: int) -> nn.Module:
        layout = tp_moe_layout(self.v, self.tp_size, self.tp_rank) if self.tp_size > 1 else None
        blk = Block(
            self.v, i, self.tp_size, self.tp_rank, self._all_reduce if self.tp_size > 1 else None, layout, self.quantize
        )
        blk.spec = self.cfg.attn_layers[i]
        blk.moe = False  # every layer is one run of the runner's plan (see the module docstring on group_fn)
        return blk

    def ratio(self, src: int) -> int:
        return self.v.ratio(src)

    def source_index(self, src: int) -> int:
        return self.kv_sources.index(src)

    def open_index(self, src: int) -> int:
        return self.r2.index(src)

    # -- caches and state ---------------------------------------------------------------------------
    def kv_layers(self) -> list:
        return getattr(self, "kv_sources_layers", [])

    def bind_kv_cache(self, k_caches, v_caches, page_size, fp8_max=None, max_rows=1, max_keys=None) -> None:
        if fp8_max is not None:
            raise NotImplementedError("an FP8 KV cache for DeepSeek-V4.1 (its quality is unmeasured)")
        bad = sorted({self.ratio(s) for s in self.kv_sources if page_size % self.ratio(s)})
        if bad:
            raise ValueError(
                f"page_size {page_size} is not a multiple of compress ratio {bad}: a page boundary would split a "
                "compressed group, and a prefix hit would then close that group in a shared page"
            )
        super().bind_kv_cache(k_caches, v_caches, page_size, fp8_max, max_rows, max_keys)

    def state_layers(self) -> list:
        return [self._ring_state]

    def bind_state(self, conv_states, rec_states) -> None:
        super().bind_state(conv_states, rec_states)
        self.ring, self.open_group = self._ring_state.conv_state, self._ring_state.rec_state

    # -- the hidden state ---------------------------------------------------------------------------
    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return A.rms_norm(x, w, self.cfg.rms_norm_eps)

    def _with_engram(self, e: torch.Tensor, ngram_ids: torch.Tensor | None) -> torch.Tensor:
        """The hidden state a call's first graph hands the layers: the embeddings e [rows, dim], then (with Engram layers)
        every Engram layer's lookup [rows, Engram width] of the host's ids, all-reduced once (dsv41_engram.lookup_rows):
        the rows are bf16 values, exact in the model dtype."""
        if not self.engram_layers:
            return e
        if ngram_ids is None:
            raise ValueError(
                f"Engram layers {self.engram_layers} need ngram_ids: the host's hash of every row (host_ids)"
            )
        from .dsv41_engram import lookup_rows

        engrams = [b.engram for b in self.layers if b.engram is not None]
        rows = lookup_rows(engrams, ngram_ids, self._all_reduce if self.tp_size > 1 else None)
        return torch.cat([e, rows.to(e.dtype)], dim=-1)

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        return vocab_logits(
            self.lm_head,
            h,
            self.vocab_start_t,
            self.vocab_rows,
            self.cfg.vocab_size,
            self._all_reduce if self.vocab_parallel else None,
        )

    def _attn_inputs(self, vis_full, block_table, shape):
        """The layers read the caches and the table: no attention bias is built."""
        return {None: (torch.zeros(1, device=block_table.device), block_table)}

    # -- the graph entry points: PlainDecoder's, with the host's Engram ids (ngram_ids) reaching the first graph -------
    def prep_decode(self, input_ids, positions, block_table, context_lens, board, read_slot,
                    swa_table=None, swa_first=None, ngram_ids=None):
        h, attn = super().prep_decode(input_ids, positions, block_table, context_lens, board, read_slot)
        return self._with_engram(h, ngram_ids), attn

    def prep_prefill(self, input_ids, positions, block_table, swa_table=None, swa_first=None, ngram_ids=None):
        h, attn = super().prep_prefill(input_ids, positions, block_table)
        return self._with_engram(h, ngram_ids), attn

    def forward_decode(self, input_ids, positions, block_table, context_lens, slot_mapping,
                       temperature, top_p, top_k, min_p, noise, board, read_slot, write_slot,
                       bitmask=None, penalties=None, swa_table=None, swa_first=None, state_slot=None,
                       ngram_ids=None):
        h, attn = self.prep_decode(input_ids, positions, block_table, context_lens, board, read_slot,
                                   ngram_ids=ngram_ids)
        h = self._run_layers(h, positions, slot_mapping, attn, state_slot)
        return self.post_decode(h, temperature, top_p, top_k, min_p, noise, board, write_slot, bitmask, penalties)

    def forward_prefill(self, input_ids, positions, block_table, slot_mapping, last_index,
                        temperature, top_p, top_k, min_p, noise, board, write_slot,
                        bitmask=None, penalties=None, swa_table=None, swa_first=None, plp_targets=None,
                        state_slot=None, ngram_ids=None):
        h, attn = self.prep_prefill(input_ids, positions, block_table, ngram_ids=ngram_ids)
        h = self._run_layers(h, positions, slot_mapping, attn, state_slot)
        return self.post_prefill(h, last_index, temperature, top_p, top_k, min_p, noise, board, write_slot,
                                 bitmask, penalties, plp_targets)

    def prefill_logits(self, input_ids, positions, block_table, slot_mapping, state_slot=None,
                       ngram_ids=None) -> torch.Tensor:
        h, attn = self.prep_prefill(input_ids, positions, block_table, ngram_ids=ngram_ids)
        return self._head(self._final(self._run_layers(h, positions, slot_mapping, attn, state_slot)))

    def decode_logits(self, input_ids, positions, block_table, context_lens, slot_mapping, state_slot=None,
                      ngram_ids=None) -> torch.Tensor:
        B = input_ids.shape[0]
        board = torch.zeros(1, device=input_ids.device)
        read = torch.full((B,), -1, dtype=torch.int64, device=input_ids.device)
        h, attn = self.prep_decode(input_ids, positions, block_table, context_lens, board, read, ngram_ids=ngram_ids)
        return self._head(self._final(self._run_layers(h, positions, slot_mapping, attn, state_slot)))

    # -- the layers' graph --------------------------------------------------------------------------
    def _run_layers(self, h, positions, slot_mapping, attn, state_slot=None):
        v = self.v
        table = attn[None][1]
        if table.dim() == 2:  # decode: B sequences x 1 token
            n_g, T, srow, ckpt = positions.shape[0], 1, state_slot.view(-1), None
        else:  # prefill: one chunk of C tokens, state_slot [row, ckpt_row, k]
            n_g, T, srow, ckpt = 1, positions.shape[0], state_slot[:1], (state_slot[1:2], state_slot[2])
        # padded rows (and a padded sequence) write the null page's slots and the scratch state row, never a real one
        live = (slot_mapping >= self.page_size).view(n_g, T) & (srow != 0).view(n_g, 1)
        step = A.Step(pos=positions.view(n_g, T), live=live, decode=table.dim() == 2)
        defer = self.defer_writes if self.defer_writes is not None else (n_g >= 2 or ckpt is not None)
        caches = EngineCaches(self, table.view(n_g, -1), srow, step, ckpt, defer)
        erows = h[:, v.dim :]  # every Engram layer's lookup (_with_engram), layer j's at [j * width, (j + 1) * width)
        x = h[:, : v.dim].reshape(n_g, T, 1, v.dim).expand(-1, -1, v.hc_mult, -1).contiguous()
        shared = {"fresh": {}, "kv_source": self.kv_source, "index_owner": self.index_owner}
        pre_z = None
        for blk in self.layers:
            rows = None
            if blk.engram is not None:
                w = blk.engram.width
                rows = erows[:, blk.engram.index * w : (blk.engram.index + 1) * w].reshape(n_g, T, w)
            x, pre_z = blk(x, pre_z, step, caches, shared, engram_rows=rows)
        caches.flush()
        return hc_collapse(x, self.layers[-1].pre_of(pre_z)).reshape(n_g * T, v.dim)

    # -- the runner's piecewise prefill -------------------------------------------------------------
    def layer_kind(self, i: int) -> tuple:
        """One graph per run: the layers are closed over, not passed, so runs do not share graphs."""
        return ("dsv41", i)

    def layer_tensors(self, i: int) -> tuple:
        return ()

    def group_fn(self, idxs):
        """The run that starts at layer 0 runs every layer (and the final collapse); the others pass h through. See the
        module docstring."""
        idxs = list(idxs)
        if idxs[0] != 0:
            return lambda h, *a, state_slot=None, mixed=None: h

        def f(h, positions, slot_mapping, table, bias, table_w, bias_w, *ts, state_slot=None, mixed=None):
            if mixed is not None:
                raise NotImplementedError("mixed batches for DeepSeek-V4.1")
            return self._run_layers(h, positions, slot_mapping, {None: (bias, table)}, state_slot)

        return f

    def forward_mixed(self, *a, **k):
        raise NotImplementedError("mixed batches for DeepSeek-V4.1")

    def extra_compiler_args(self, kind: str, rows: int) -> tuple[str, ...]:
        """-O1 on every graph, after the platform's -O2 (the order the device form was compiled in): at -O2 the bisection
        selection's graph miscompiled on trn2, and a decode graph of 8 rows failed to compile (NCC_IBCG901). A prefill
        graph also lifts the instruction limit: a 6-layer prefill graph passed neuronx-cc's 5M (NCC_ELUR015 at
        5.39M)."""
        return ("-O1", PREFILL_INSTRUCTION_LIMIT) if kind == "prefill" else ("-O1",)

    def reset_buffers(self, device=None) -> None:
        """Every non-persistent buffer rebuilt on the CPU and moved to `device`, after a meta-device build."""
        self.register_buffer(
            "vocab_start_t",
            torch.tensor(self.vocab_start, dtype=torch.int64, device="cpu").to(device or "cpu"),
            persistent=False,
        )
        for blk in self.layers:
            blk.attn.reset_buffers(device)
            blk.ffn.reset_buffers(device)
            if blk.engram is not None:
                blk.engram.embed.reset_buffers(device)


# ------------------------------------------------------------------------------------------- loading
# floating parameters that stay fp32 whatever the model dtype, as the reference keeps them
KEEP_FP32 = ("lm_head", "attn.attn_sink", "ffn.gate.bias", ".hc_", "compressor.")


def load(
    path: str,
    cfg,
    dtype: torch.dtype,
    device: torch.device,
    max_positions: int,
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group=None,
    keep_fp8: bool = False,
    fp8_max: float = 240.0,
    vocab_parallel: bool = False,
    moe_kernel: str = "xla",
    attn_tp: int | None = None,
    attn_group=None,
    mtp: bool = False,
    **_,
) -> DeepseekV41ForCausalLM:
    """Build the model on the meta device and fill it from the checkpoint at `path` through dsv41_ckpt.V41Checkpoint,
    this rank's part of it (`RankLayout(tp, rank)`: world tensor parallelism, routed experts cut by columns), one module
    at a time: a module gets host storage, is filled, cast and moved to `device` before the next, so it stages and fills
    one layer at a time (peak host memory is not measured). Every parameter must be filled: an unfilled one raises. The
    FP8 weights are dequantized (exactly) and the routed experts, MXFP4 as released, are refit to FP8 and dequantized,
    to `dtype`; `keep_fp8` is not used.

    With Engram layers the checkpoint directory's tokenizer gives the compressed-token map (dsv41_engram
    `compressed_token_map`), whose size must equal the config's `engram_compressed_vocab_size`."""
    from .dsv41_ckpt import RankLayout, V41Checkpoint

    with torch.device("meta"):
        model = DeepseekV41ForCausalLM(
            cfg,
            dtype,
            max_positions,
            tp_rank,
            tp_size,
            tp_group,
            keep_fp8=keep_fp8,
            vocab_parallel=vocab_parallel,
            moe_kernel=moe_kernel,
            attn_tp=attn_tp,
            attn_group=attn_group,
            mtp=mtp,
        )
    lay = RankLayout(tp=tp_size, rank=tp_rank)
    got: set[str] = set()

    def put(mod: nn.Module, rel: str, name: str, t: torch.Tensor, full: str) -> None:
        p = mod.get_parameter(rel)
        if tuple(p.shape) != tuple(t.shape):
            raise ValueError(f"{name}: checkpoint {tuple(t.shape)} at rank {tp_rank}, model {tuple(p.shape)}")
        with torch.no_grad():
            p.copy_(t.to(p.dtype))
        got.add(full)

    def finish(mod: nn.Module, prefix: str) -> None:
        for n, p in mod.named_parameters():
            if p.is_floating_point() and not any(k in prefix + n for k in KEEP_FP32):
                p.data = p.data.to(dtype)
        mod.to(device)

    with V41Checkpoint(path) as ck:
        top = ck.tensors(lay)
        for attr, name, want in (
            ("embed", "embed.weight", dtype),
            ("norm", "norm.weight", dtype),
            ("lm_head", "head.weight", torch.float32),
        ):
            t = top[name]
            p = getattr(model, attr)
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"{name}: checkpoint {tuple(t.shape)} at rank {tp_rank}, model {tuple(p.shape)}")
            setattr(model, attr, nn.Parameter(t.to(want).to(device), requires_grad=False))
            got.add(attr)
        for i, blk in enumerate(model.layers):
            blk.to_empty(device="cpu")
            names = {n for n, _ in blk.named_parameters()}
            pre = f"layers.{i}."
            for name, t in ck.tensors(lay, i).items():
                rel = name[len(pre) :]
                if rel not in names:
                    raise ValueError(f"{name}: in the checkpoint, not in the model")
                put(blk, rel, name, t, name)
            es = ck.experts_fp8(i, lay)
            if es.expert_ids.tolist() != list(blk.ffn._ids) or es.width != blk.ffn.width:
                raise ValueError(f"layer {i}: the checkpoint's expert slots differ from the model's")
            for j in range(len(es.expert_ids)):
                p = f"ffn.experts.{j}."
                for w in ("w1", "w3", "w2"):
                    put(
                        blk,
                        f"{p}{w}.weight",
                        f"{pre}{p}{w}",
                        getattr(es, w)[j].float() * getattr(es, w + "_scale")[j],
                        f"{pre}{p}{w}.weight",
                    )
            if blk.engram is not None:
                rows = ck.engram_rows(i, lay)
                put(blk, "engram.embed.weight", f"{pre}engram.embed.weight", rows.weight, f"{pre}engram.embed.weight")
                put(blk, "engram.embed.scale", f"{pre}engram.embed.scale", rows.scale, f"{pre}engram.embed.scale")
            finish(blk, pre)
            if blk.engram is not None:  # its key and value products' weights, transposed here once, not in every graph
                blk.engram.pretranspose(dtype)
    want = {"embed", "norm", "lm_head"} | {
        f"layers.{i}.{n}" for i, b in enumerate(model.layers) for n, _ in b.named_parameters()
    }
    missing = sorted(want - got)
    if missing:
        raise ValueError(f"{len(missing)} parameters not in the checkpoint, e.g. {missing[:4]}")
    model.reset_buffers(device)
    if model.engram_layers:
        from .dsv41_engram import EngramHasher, EngramHostIds

        v = cfg.v41
        hasher = EngramHasher(v, _token_map(path, v), v.engram_compressed_vocab_size)
        model.host_ids = EngramHostIds(v, tp_size, hasher=hasher)
    return model.eval()


def _token_map(path: str, v) -> list[int]:
    """The compressed-token map of the checkpoint's tokenizer, checked against the config."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: Engram needs the checkpoint's tokenizer for its compressed-token map ({e})") from e
    lookup, n = compressed_token_map(tok)
    if n != v.engram_compressed_vocab_size:
        raise ValueError(
            f"the tokenizer compresses to {n} ids, the config says engram_compressed_vocab_size="
            f"{v.engram_compressed_vocab_size}: every hash multiplier derives from it (wrong tokenizer?)"
        )
    return lookup
