"""Paged grouped-query prefill attention at head_dim 256 (the Qwen3.5 / Qwen3.8 full-attention layers, models/gqa.py) as
one NKI kernel: nkilib's attention_segmented_cte, bundled with the Neuron compiler, called through a thin wrapper.

Why: the chunk form in models/gqa.py builds an fp32 visibility bias [C, L] over the whole page rung and fp32 scores of
the same size. At C 4096 over Qwen3.8-27B's 262,144-token context that bias alone is 4 GiB a rank, and on a trn2 core
at tp 8 (18 Oct) the prefill could not allocate it. attention_segmented_cte reads the paged cache segment by segment
(prior segments in full, the chunk's own keys causally) with an online softmax: no [C, L] tensor exists. The tree's
older vendored segmented attention takes head_dim <= 128; this one takes up to 512.

What the wrapper does, because the kernel's contract is narrower than the engine's chunks:
  - Blocks of BLOCK = 128 tokens: each page of the cache (page_size a multiple of 128) is page_size / 128 blocks, so
    block b of page p is p * page_size / 128 + b, and the block table is the page table expanded that way.
  - A block-aligned start: the kernel needs its prior token count to be a multiple of the block size, and the
    scheduler can start a chunk anywhere (it splits one prefill budget across requests). So the kernel runs from
    s0 = start - r (r = start % BLOCK) over C + BLOCK query rows, the chunk's row i at row r + i: rows 0 .. r - 1 are
    zero queries whose outputs are dropped, and the r tokens of the partial block before the chunk are the kernel's
    first active keys, causally visible to every real row (position s0 + j <= start + i for j <= r + i).
  - The block table is extended by (C + BLOCK) / BLOCK null blocks, so the shifted window never reads past it.
  - One KV head a rank (Qwen3.8-27B at tp 4 or 8): the cache [pages * page_size, 1, D] is then, byte for byte, the
    kernel's [blocks, kv heads, block, D].
The scale: the kernel takes one, but refuses any but 1.0 once a chunk has prior tokens ("SWA/Prefix Caching/CP/
kv_used_len only support scale=1.0", nkilib attention_cte, in the simulator 30 Nov), and it traces that path for every
call. So `prepare` scales q (exactly once: 256^-0.5 = 1/16, a power of two, exact in bf16) and the kernel gets 1.0.
RoPE (partial, on the first rope_dim dims) and the sigmoid output gate stay outside, in models/gqa.py, as in the torch
form.

Contract of `attend`: q [C, H, D] after RoPE and unscaled (the model dtype), the layer's k_cache / v_cache [pages * page_size, 1, D]
already holding the chunk's keys and values (models/gqa.py stores them first), table [P] the sequence's pages, start
[1] the chunk's first position. Returns [C, H, D]; the rows past the chunk's real tokens are padding, as in the torch form.

The kernel is the compiler's (NKILIB_COMPILER below): the route refuses another compiler version rather than run a
kernel no one checked. Not yet run on a device.
"""

from __future__ import annotations

import torch

BLOCK = 128  # tokens a kernel block (the kernel's partition tile; pages are split into blocks of this size)
SEGMENT = 2048  # prior tokens the kernel loads per segment (prior_seg_size): a multiple of BLOCK, <= 2048 at D > 256
NKILIB_COMPILER = "2.27.5334.0+f702b353"  # neuronx-cc whose bundled nkilib this route was written against


def takes(device: torch.device, head_dim: int, kv_heads: int, page_size: int, C: int) -> bool:
    """Whether a chunk of these shapes runs as the kernel: on a device, head_dim 256, one KV head a rank (the cache's
    layout is then the kernel's), pages whole blocks and the chunk whole blocks (the kernel's query tiles)."""
    return (device.type != "cpu" and head_dim == 256 and kv_heads == 1 and page_size % BLOCK == 0
            and C % BLOCK == 0)


def prepare(q: torch.Tensor, table: torch.Tensor, start: torch.Tensor, page_size: int, scale: float,
            null_page: int = 0):
    """The kernel's operands from the chunk's: (qp [H, C + BLOCK, D], block table [1, W] int32, prior [1, 1] int32,
    take [C]): qp row r + i is scale x q[i] (r = start % BLOCK), the other rows zero; the table in BLOCK-token blocks with
    (C + BLOCK) / BLOCK null blocks after it; prior = start - r; take picks the chunk's rows of the kernel's output."""
    C, H, D = q.shape
    dev = q.device
    st = start.reshape(1).long()
    r = st % BLOCK
    z = q.new_zeros(BLOCK, H, D)
    src = torch.arange(C + BLOCK, device=dev) - r + BLOCK  # row j of qp from row j - r + BLOCK of [z, q, z]
    qp = (torch.cat([z, q, z]).index_select(0, src) * scale).permute(1, 0, 2).contiguous()
    sub = page_size // BLOCK
    blocks = (table.long().unsqueeze(-1) * sub + torch.arange(sub, device=dev)).reshape(-1)
    pad = torch.full(((C + BLOCK) // BLOCK,), null_page * sub, dtype=torch.long, device=dev)
    tbl = torch.cat([blocks, pad]).to(torch.int32).unsqueeze(0)
    prior = (st - r).to(torch.int32).view(1, 1)
    take = r + torch.arange(C, device=dev)
    return qp, tbl, prior, take


def reference(qp, k_blocks, v_blocks, tbl, prior, num_q_heads: int, scale: float = 1.0):
    """attention_segmented_cte's documented arithmetic in torch (fp32), for the CPU tests: qp [H, S, D]; caches
    [blocks, 1, BLOCK, D]; query row j sees every prior token [0, prior) and the active tokens prior .. prior + j.
    Returns [H, S, D] in qp's dtype."""
    H, S, D = qp.shape
    p = int(prior.reshape(-1)[0])
    if p % BLOCK:  # the kernel's precondition ("prior_tokens ... Must be multiple of block_size"): it loads whole blocks
        raise ValueError(f"prior {p} is not a multiple of the block size {BLOCK}")
    n = -(-(p + S) // BLOCK)
    idx = tbl.reshape(-1)[:n].long()
    k = k_blocks[idx].reshape(n * BLOCK, D)[: p + S].float()
    v = v_blocks[idx].reshape(n * BLOCK, D)[: p + S].float()
    s = torch.einsum("hsd,ld->hsl", qp.float(), k) * scale
    keep = torch.arange(p + S).unsqueeze(0) <= (p + torch.arange(S)).unsqueeze(1)  # [S, L]
    s = s.masked_fill(~keep, float("-inf"))
    return torch.einsum("hsl,ld->hsd", torch.softmax(s, dim=-1), v).to(qp.dtype)


def emulate(q, k_cache, v_cache, table, start, page_size: int, scale: float):
    """The route's result in torch (CPU): row i of the chunk attends every key at positions 0 .. start + i of the
    sequence (through the page table), one KV head, fp32 softmax. [C, H, D] in q's dtype."""
    C, H, D = q.shape
    s0 = int(start.reshape(-1)[0])
    L = s0 + C
    P = -(-L // page_size)
    tok = (table[:P].long().unsqueeze(-1) * page_size + torch.arange(page_size)).reshape(-1)[:L]
    k, v = k_cache[tok, 0].float(), v_cache[tok, 0].float()
    s = torch.einsum("chd,ld->hcl", q.float(), k) * scale
    keep = torch.arange(L).unsqueeze(0) <= (s0 + torch.arange(C)).unsqueeze(1)
    s = s.masked_fill(~keep, float("-inf"))
    return torch.einsum("hcl,ld->chd", torch.softmax(s, dim=-1), v).to(q.dtype)


try:  # the Neuron venv; elsewhere (CPU tests, a laptop) there is no kernel to build
    import nki
except ImportError:
    nki = None
try:
    import neuronxcc

    COMPILER: str | None = neuronxcc.__version__  # read here, not while dynamo traces attend (it skips the import)
except ImportError:
    COMPILER = None


if nki is not None:
    # At module level: the device's NKI tracer refuses an import inside a kernel ("NKI does not support 'import'
    # statements within a function"; the simulator takes one), and nkilib ships inside the compiler package.
    from nkilib.core.attention.attention_segmented_cte import attention_segmented_cte

    @nki.jit
    def gqa_prefill256_kernel(q, k_cache, v_cache, block_tables, prior_tokens, block_size: int, prior_seg_size: int,
                              scale: float, num_q_heads: int, rev: int):
        """attention_segmented_cte over q [H, S, D] (tp_q: rows per head), caches [blocks, 1, block_size, D], block
        table [1, W] int32, prior [1, 1] int32. rev: this module's revision and the compiler's version (the kernel's
        source is the compiler's, which the compile-cache key does not include)."""
        return attention_segmented_cte(q=q, k_cache=k_cache, v_cache=v_cache, block_tables=block_tables,
                                       prior_tokens=prior_tokens, block_size=block_size, prior_seg_size=prior_seg_size,
                                       scale=scale, tp_q=True, tp_out=False, num_q_heads=num_q_heads)
else:
    gqa_prefill256_kernel = None


def _rev() -> int:
    """CRC-32 of this module's source and the compiler version the kernel comes from, computed once at import (dynamo
    refuses inspect inside a traced call)."""
    import zlib

    return zlib.crc32(repr((BLOCK, SEGMENT, NKILIB_COMPILER, open(__file__).read())).encode())


REV = _rev()


def attend(q, k_cache, v_cache, table, start, page_size: int, scale: float, null_page: int = 0) -> torch.Tensor:
    """The chunk's attention on the device, in the caller's graph (see the module docstring's contract)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .. import platform

    if gqa_prefill256_kernel is None:
        raise RuntimeError("the head_dim-256 prefill attention kernel needs the nki package (the Neuron venv)")
    if COMPILER != NKILIB_COMPILER:
        raise RuntimeError(f"gqa_prefill256: neuronx-cc {COMPILER}, but this route was checked against the "
                           f"nkilib bundled with {NKILIB_COMPILER}; unset TRNRT_QWEN_ATTN256_PREFILL or re-check the kernel")
    C, H, D = q.shape
    qp, tbl, prior, take = prepare(q, table, start, page_size, scale, null_page)
    nb = k_cache.shape[0] // BLOCK
    kb, vb = k_cache.reshape(nb, 1, BLOCK, D), v_cache.reshape(nb, 1, BLOCK, D)
    out = wrap_nki(gqa_prefill256_kernel)[platform.nki_grid()](
        q=qp, k_cache=kb, v_cache=vb, block_tables=tbl, prior_tokens=prior, block_size=BLOCK, prior_seg_size=SEGMENT,
        scale=1.0, num_q_heads=H, rev=REV)
    return out.reshape(H, C + BLOCK, D).permute(1, 0, 2).index_select(0, take)
