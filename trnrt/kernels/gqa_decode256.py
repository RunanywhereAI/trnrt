"""Paged grouped-query decode attention at head_dim 256 (the Qwen3.5 / Qwen3.8 full-attention layers, models/gqa.py) as
one NKI kernel: nkilib's attention_tkg, bundled with the Neuron compiler, called through a thin wrapper.

Why: the decode form in models/gqa.py gathers every row's whole page rung of keys and values ([B, P x page, 1, 256]) and
builds an fp32 bias [B, 1, 1, L] over it, so a step reads the full rung whatever the context. attention_tkg reads the
block-table cache directly, masks by position in-kernel (no bias) and tiles the prior with an online softmax.

The contract, from nkilib's own torch reference (attention_tkg_torch, use_pos_id): the prior window is the table's
pages, s_prior = P x page tokens; position j of it is visible iff j < pos (the row's position); the active key and value
(this step's token) overwrite the window's last slot, which the active mask makes visible. models/gqa.py has already
stored this step's key and value at position pos of the cache: the prior excludes it (j < pos) and the active slot
supplies it, once. The engine's rung holds pos (P x page > pos), so the overwritten last slot is never a visible prior
token (it is pos itself, or past it).

What the wrapper does:
  - q, pre-scaled: the kernel scales q only when it fuses RoPE (fuse_rope), so q is scaled here, exactly once (256^-0.5 =
    1/16, a power of two, exact in bf16); RoPE (partial) and the sigmoid output gate stay in models/gqa.py.
  - q and the new key in the kernel's d-tiled SBUF layout [128, 2 x B x H] / [128, 2 x B] (head_dim > 128: d-tile outermost),
    each produced by a real transpose on the tensor engine (nc_transpose), not a layout-only view of its producer.
  - the cache [pages x page, 1, 256] viewed as blocks [pages, page, 256] (one KV head a rank: the same bytes); the table
    [B, P] int32; positions [B, 1]; the active mask [1, B, H, 1] of ones (uint8).
  - max_context_len = the longest row's context (positions.max() + 1): attention_tkg's flash-tile loop (8K-token tiles)
    then stops after the tiles holding it, its last tile placed right after them with the active slot at its end. So a
    step costs its longest row's context in 8K tiles, not the rung's: the qwen38 rungs are 32K / 128K / 256K, and the
    AgentX replay put P90 at the 256K rung's B2 step (dev/scratch/prefill-sim/qsim.py). Every row stays exact: tiles past
    a shorter row's position are masked for it (j < pos), as without the exit.
  - With the exit, the cache goes in as 64-token blocks (EXIT_BLOCK) and the table as [B, 4P] (page p -> 4p .. 4p + 3),
    the same bytes. Why: at page 256 with 8K flash tiles, attention_tkg cuts each block to 64 tokens itself
    (resize_cache_block_len_for_attention_tkg_kernel), and its block-table loader (_load_and_reshape_active_blk_table)
    applies the exit's runtime tile offset only when it does not cut: on the cut path every tile reloads the first
    tile's blocks. nki.simulate and trn2 both showed it (a row at 14,468 of a 32K rung: 9.8e-2 of the largest output off,
    bitwise right without the exit). Handing it 64-token blocks gives the uncut path, whose offset is applied.
Contract of `attend`: q [B, H, 256] after RoPE and unscaled; k, v [B, 256] this step's key and value (already in the cache
at position pos); the layer's caches; table [B, P]; positions [B]. Returns [B, H, 256].

The kernel is the compiler's (NKILIB_COMPILER): the route refuses another compiler version. Not yet run on a device.
"""

from __future__ import annotations

import torch

D = 256
EXIT_BLOCK = 64  # the block length attention_tkg cuts a 256-token page to at 8K flash tiles: passed in uncut (see above)
EXIT_MAX_ROWS = 4  # trn2 (DEV1-MCL-C3): at B 8 the exit's loop fails neuronx-cc 2.27 at every rung (NCC_IGCA103, a skipping
#                   DMA defined inside the loop cannot spill); B 1 / 2 / 4 compiled and were bitwise the rung-wide form
EXIT_MIN_PRIOR = 65536  # trn2 (DEV1-MCL-C2): on the 32K rung the exit saves at most one 8K tile a program, and at B 4 with a row
#                         past 16K it cost 0.53 ms a call against 0.45 rung-wide; on the 128K / 256K rungs it cut 0.52 -> 0.23
#                         (B 1), 1.28 -> 0.87 (B 2, longest row 117,451 of 256K) and 2.50 -> 1.59 ms (B 4)
EXIT_ALIGN = 2 * 8192  # the early exit needs each program's prior to be whole 8K flash tiles (attention_tkg asserts it); at LNC 2
#                        the prior is split over two programs, so the window must be a multiple of 16K (every qwen38 rung is)
NKILIB_COMPILER = "2.27.5334.0+f702b353"  # neuronx-cc whose bundled nkilib this route was written against


def takes(device: torch.device, head_dim: int, kv_heads: int, q_heads: int, page_size: int, B: int, P: int) -> bool:
    """Whether a decode step of these shapes runs as the kernel: on a device, head_dim 256, one KV head a rank, the
    rows' heads on one partition tile (B x H <= 128), and the prior window a multiple of 256 (at LNC 2 the kernel splits
    it over the two programs, each half a multiple of 128)."""
    return (device.type != "cpu" and head_dim == D and kv_heads == 1 and B * q_heads <= 128
            and (P * page_size) % 256 == 0)


def emulate(q, k_cache, v_cache, table, positions, page_size: int, scale: float):
    """The route's result in torch (CPU, fp32): row b attends every key at positions 0 .. positions[b] of its sequence
    (through its page table; the current token's key and value already in the cache), one KV head. [B, H, D] in q's
    dtype. This is models/gqa.py's decode arithmetic with its bias, in fp32."""
    B, H, _ = q.shape
    out = torch.empty(B, H, q.shape[-1], dtype=torch.float32)
    for b in range(B):
        L = int(positions[b]) + 1
        P = -(-L // page_size)
        tok = (table[b, :P].long().unsqueeze(-1) * page_size + torch.arange(page_size)).reshape(-1)[:L]
        k, v = k_cache[tok, 0].float(), v_cache[tok, 0].float()
        s = torch.einsum("hd,ld->hl", q[b].float(), k) * scale
        out[b] = torch.softmax(s, dim=-1) @ v
    return out.to(q.dtype)


def prepare(q, k, v, table, positions, scale: float):
    """The kernel's operands from the step's: (q rows [B x H, D] scaled, k rows [B, D], v [B, 1, 1, D], table [B, P]
    int32, positions [B, 1] fp32, active mask [1, B, H, 1] uint8 ones, max_context_len [1] int32: the longest row's
    context, positions.max() + 1)."""
    B, H, _ = q.shape
    mcl = (positions.max() + 1).reshape(1).to(torch.int32)
    return ((q * scale).reshape(B * H, D).contiguous(), k.reshape(B, D).contiguous(), v.reshape(B, 1, 1, D).contiguous(),
            table.to(torch.int32).contiguous(), positions.reshape(B, 1).to(torch.float32),
            torch.ones(1, B, H, 1, dtype=torch.uint8, device=q.device), mcl)


def exit_blocks(table: torch.Tensor, page_size: int) -> tuple[torch.Tensor, int]:
    """The early exit's block view: table [B, P] int32 of page_size-token pages -> ([B, r P], EXIT_BLOCK), page p becoming
    blocks r p .. r p + r - 1 (r = page_size / EXIT_BLOCK) of the same cache bytes."""
    r = page_size // EXIT_BLOCK
    t = table.unsqueeze(-1) * r + torch.arange(r, dtype=table.dtype, device=table.device)
    return t.reshape(table.shape[0], -1), EXIT_BLOCK


try:  # the Neuron venv; elsewhere (CPU tests, a laptop) there is no kernel to build
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = None
try:
    import neuronxcc

    COMPILER: str | None = neuronxcc.__version__  # read here, not while dynamo traces attend
except ImportError:
    COMPILER = None


if nki is not None:
    # At module level: the device's NKI tracer refuses an import inside a kernel (the simulator takes one).
    from nkilib.core.attention.attention_tkg import attention_tkg
    from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
    from nkilib.core.utils.allocator import create_auto_alloc_manager

    def _d_tiled(sbm, rows, n: int):
        """rows [n, D] (HBM) -> [128, 2 n] SBUF, d-tile outermost, each tile a tensor-engine transpose."""
        src = sbm.alloc_stack((n, D), dtype=rows.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=src, src=rows)
        dst = sbm.alloc_stack((128, (D // 128) * n), dtype=rows.dtype, buffer=nl.sbuf)
        for i_d in range(D // 128):
            ps = nl.ndarray((128, n), dtype=rows.dtype, buffer=nl.psum)
            nisa.nc_transpose(ps, src[:, nl.ds(i_d * 128, 128)])
            nisa.tensor_copy(dst[:, nl.ds(i_d * n, n)], ps)
        return dst

    @nki.jit
    def gqa_decode256_kernel(q, k, v, k_cache, v_cache, mask, pos, table, mcl, B: int, H: int, block_len: int,
                             s_prior: int, rev: int, early_exit: int = 1):
        """attention_tkg, block KV, use_pos_id: q [B H, D] (scaled), k [B, D], v [B, 1, 1, D], caches [blocks,
        block_len, D], mask [1, B, H, 1] uint8, pos [B, 1] fp32, table [B, P] int32 (s_prior = P x block_len), mcl [1]
        int32 the longest row's context. Returns [B, H, D, 1]. rev: this module's revision and the compiler's version.
        early_exit 1: the flash-tile loop stops after the tiles holding mcl tokens (max_context_len), so a step costs
        its longest row's context, not the rung's; 0: every tile of the rung (the first form, kept to time against)."""
        sbm = create_auto_alloc_manager()
        sbm.open_scope(name="gqa-decode256")
        Q = _d_tiled(sbm, q, B * H)
        K = _d_tiled(sbm, k, B)
        out = nl.ndarray((B, H, D, 1), dtype=q.dtype, buffer=nl.shared_hbm)
        cfg = AttnTKGConfig(bs=B, q_head=H, s_active=1, curr_sprior=s_prior, full_sprior=s_prior, d_head=D,
                            block_len=block_len, tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=False,
                            use_gpsimd_sb2sb=True, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False,
                            enable_fa_s_prior_tiling=True)
        attention_tkg(q=Q, k_active=K, v_active=v, k_prior=k_cache, v_prior=v_cache, mask=mask, out=out, cfg=cfg,
                      sbm=sbm, rope_pos_ids=pos, active_blocks_table=table, max_context_len=mcl if early_exit else None)
        sbm.close_scope()
        return out
else:
    gqa_decode256_kernel = None


def _rev() -> int:
    """CRC-32 of this module's source and the compiler version, computed once at import."""
    import zlib

    return zlib.crc32(repr((D, NKILIB_COMPILER, open(__file__).read())).encode())


REV = _rev()


def attend(q, k, v, k_cache, v_cache, table, positions, page_size: int, scale: float, early_exit: bool = True) -> torch.Tensor:
    """The step's attention on the device, in the caller's graph (see the module docstring's contract)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .. import platform

    if gqa_decode256_kernel is None:
        raise RuntimeError("the head_dim-256 decode attention kernel needs the nki package (the Neuron venv)")
    if COMPILER != NKILIB_COMPILER:
        raise RuntimeError(f"gqa_decode256: neuronx-cc {COMPILER}, but this route was checked against the nkilib bundled "
                           f"with {NKILIB_COMPILER}; unset TRNRT_QWEN_ATTN256_DECODE or re-check the kernel")
    B, H, _ = q.shape
    qr, kr, vr, tbl, pos, mask, mcl = prepare(q, k, v, table, positions, scale)
    s_prior = table.shape[1] * page_size
    early_exit = (early_exit and B <= EXIT_MAX_ROWS and s_prior >= EXIT_MIN_PRIOR and s_prior % EXIT_ALIGN == 0
                  and page_size % EXIT_BLOCK == 0)  # else every tile of the rung
    tbl, block_len = exit_blocks(tbl, page_size) if early_exit else (tbl, page_size)
    mcl = mcl.clamp(max=s_prior)  # a padded row at or past the rung must not run the exit's loop past the window
    nb = k_cache.shape[0] // block_len
    out = wrap_nki(gqa_decode256_kernel)[platform.nki_grid()](
        q=qr, k=kr, v=vr, k_cache=k_cache.reshape(nb, block_len, D), v_cache=v_cache.reshape(nb, block_len, D), mask=mask,
        pos=pos, table=tbl, mcl=mcl, B=B, H=H, block_len=block_len, s_prior=s_prior, rev=REV,
        early_exit=int(early_exit))
    return out.reshape(B, H, D)
