"""The vocabulary head with fp32 logits: logits [T, V] = h [T, H] @ w [V, H]^T, bf16 operands, fp32 output, as one NKI
kernel. models/plain.py's PlainDecoder._head takes it on the device when TRNRT_FP32_HEAD=1 (the experimental families:
Qwen3.5 / Qwen3.8, GLM-5.3; DeepSeek-V4.1's vocab_logits can call `logits` too).

Why: F.linear(h, w) on bf16 operands returns bf16, so the logits are rounded to bf16 before the caller's .float(). Near
the top a logit of ~20 has a bf16 step of 0.125, and two candidates within it tie exactly: Qwen3.8-27B's C3 at tp 8 (30 Nov,
16 prompts) agreed with the CPU fp32 reference on 474 / 512 tokens (bar 0.95); all 6 divergences were exact device ties,
every device margin a multiple of 0.125. The tensor engine already accumulates in fp32 (PSUM): this kernel keeps that
result, where the compiler rounded it on the copy out. The operands stay bf16 (a product of two bf16 values is exact in
fp32), so no fp32 copy of the weight is read or written per call.

Layout. The tensor engine contracts over the partition dimension, so both operands need H on the partitions. h is small:
its [T, 128] blocks are transposed on the tensor engine once per call. The weight is read as w_t = w^T [H, V], a copy laid
out once at load (models/plain.py, +H x V bf16 a rank: 318 MB for Qwen3.8-27B at tp 8, 30 MB for GLM-5.3 at tp 64): its
[128, 512] tiles are contiguous rows, one DMA per 512 vocabulary columns for all H / 128 tiles. Per 512 columns: H / 128
matmuls, h^T's tile stationary and the weight's tile moving, accumulated in one PSUM bank (fp32 [T, 512]), then copied
out as fp32. LNC split: the two programs take alternate 512-column chunks.

Arithmetic: logits = sum over H of bf16 products in fp32: `emulate` (fp32 torch) to fp32 summation order. Not yet run on a
device.
"""

from __future__ import annotations

import zlib

import torch

NV = 512  # vocabulary columns a matmul: one PSUM bank of fp32 (2 KiB a partition)
MAX_T = 128  # rows: h^T's stationary tiles hold T columns


def emulate(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp32 logits [T, V] of bf16 h [T, H] and w [V, H] (the kernel's arithmetic to summation order)."""
    return h.float() @ w.float().t()


def takes(device: torch.device, T: int, H: int) -> bool:
    """On a device, H whole 128-row tiles, at most MAX_T rows."""
    return device.type != "cpu" and H % 128 == 0 and 1 <= T <= MAX_T


try:  # the Neuron venv; elsewhere (CPU tests, a laptop) there is no kernel to build
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = None


if nki is not None:
    F32 = nl.float32

    def _body(h, w_t, spl: int):
        T, H = h.shape
        V = w_t.shape[1]
        KT = H // 128
        NCH = -(-V // NV)
        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if spl == 1 and nl.program_ndim() != 0 else (1, 0)
        out = nl.ndarray((T, V), dtype=F32, buffer=nl.shared_hbm)
        hs = nl.ndarray((T, H), dtype=h.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=hs, src=h)
        hT = nl.ndarray((128, KT, T), dtype=h.dtype, buffer=nl.sbuf)
        for kt in range(KT):  # h^T, one [T, 128] block at a time on the tensor engine
            pt = nl.ndarray((128, T), dtype=h.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=hs[:, kt * 128:(kt + 1) * 128])
            nisa.tensor_copy(dst=hT[:, kt, :], src=pt)
        for c in range(pid, NCH, npg):  # this program's 512-column chunks
            v0 = c * NV
            n = min(NV, V - v0)
            wt = nl.ndarray((128, KT, NV), dtype=w_t.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt[:, :, 0:n], src=w_t.ap(pattern=[[V, 128], [128 * V, KT], [1, n]], offset=v0),
                          dge_mode=nisa.dge_mode.hwdge)
            ps = nl.ndarray((T, NV), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                nisa.nc_matmul(dst=ps[:, 0:n], stationary=hT[:, kt, :], moving=wt[:, kt, 0:n], accumulate=(kt > 0))
            o = nl.ndarray((T, NV), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o[:, 0:n], src=ps[:, 0:n])
            nisa.dma_copy(dst=out[:, v0:v0 + n], src=o[:, 0:n], dge_mode=nisa.dge_mode.hwdge)
        if npg > 1:  # both programs' columns written before either ends
            nisa.core_barrier(data=out, cores=(0, 1))
        return out

    @nki.jit
    def head_fp32_kernel(h, w_t, rev: int, spl: int = 0):
        """h bf16 [T, H] (T <= MAX_T, H a multiple of 128), w_t bf16 [H, V] (the head weight transposed) -> fp32 [T, V].
        rev: this module's kernel source revision. spl 1 (grid 2): the programs take alternate 512-column chunks."""
        return _body(h, w_t, spl)
else:
    head_fp32_kernel = None


def _kernel_rev() -> int:
    src = open(__file__).read()
    a = src.index("try:  # the Neuron venv")
    b = src.index("    head_fp32_kernel = None", a)
    return zlib.crc32(repr((NV, MAX_T)).encode(), zlib.crc32(src[a:b].encode()))


REV = _kernel_rev()


def logits(h: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
    """fp32 logits [T, V] of h [T, H] and the transposed head weight w_t [H, V], on the device, in the caller's graph."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .. import platform

    if head_fp32_kernel is None:
        raise RuntimeError("the fp32 head kernel needs the nki package (the Neuron venv)")
    grid = platform.nki_grid()
    spl = {"spl": 1} if grid == 2 and -(-w_t.shape[1] // NV) >= 2 else {}  # each program at least one chunk
    return wrap_nki(head_fp32_kernel)[grid](h=h.contiguous(), w_t=w_t, rev=REV, **spl)
