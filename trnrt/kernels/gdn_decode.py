"""One decode step of Gated DeltaNet (the Qwen3.5 / Qwen3.8 linear-attention mixer, models/gdn.py) for B sequences
as one NKI kernel: each row's recurrent state is read from the state pool, updated and written back IN PLACE, and the
step's output returned. models/gdn.py's decode form takes it on the device when TRNRT_QWEN_GDN_DECODE_KERNEL=1.

It is kernels/kda_decode.py's kernel (read its docstring for the layout, the quadrant batching, the pipeline and why no
matmul accumulates in PSUM), generalised in three ways and otherwise unchanged:
  - H value heads a rank, not only 2 (Qwen3.8-27B at tp 8: 6). kda_decode's state-row ring is sized for 2 heads a
    row; here the ring holds every row that two consecutive chunks of CH heads and the PD rows ahead can touch, which
    depends on H (_ring).
  - The decay g is ONE scalar per value head (GDN), not one per key channel (KDA). The kernel spreads it over the 128
    key channels on chip (a row of g repeated, transposed as kda_decode transposes its g), so each head's decay
    column holds exp(g) on every partition: E = exp(g) I in kda_decode's arithmetic.
  - q and k come per KEY head, [B, Hk, D] (2 a rank at tp 8), not widened to the value heads in HBM. Value head j
    reads key head j // (H / Hk), as transformers' repeat_interleave does (models/gdn.py `mix`); the kernel copies each
    key head's transposed column into its H / Hk value-head columns (a multiply by 1.0, exact).

Arithmetic per value head (fp32), kda_decode's with a scalar decay e = exp(g):
    r0 = (q e)^T S,  r1 = (k e)^T S,  delta = beta (v - r1),  o = r0 + (q . k) delta,  S' = e S + k delta^T.
models/gdn.py's recurrent_step (transformers' torch_recurrent_gated_delta_rule) decays S first and reads k^T (e S):
the same values in another rounding order, so `emulate` (this order) and recurrent_step agree to fp32 rounding, not
bitwise. Every per-head operation is kda_decode's operation on the same operand values, so the kernel's output and
state are meant to be bitwise those of kda_decode run on the same pool viewed as H / 2 rows of 2 heads, with q and k
widened and g repeated over the key channels: that served kernel is the device reference of tools/check_gdn_decode.py.

Contract (models/gdn.py `mix`, decode form): q and k L2-normalised fp32 and q scaled by Dk^-0.5; beta AFTER its
sigmoid; g the log decay -exp(A_log) softplus(a + dt_bias). The kernel applies no sigmoid and no norm: a second
sigmoid on beta would compress it (tests/test_gdn_decode.py plants one and requires the result to move).

Not yet run on a device.
"""

from __future__ import annotations

import torch

CH = 4  # heads a chunk: one per PSUM quadrant (kda_decode's)
PD = 4  # state rows loaded ahead of the chunk being computed (kda_decode's)
MAX_H = 12  # value heads a rank the ring and the prologue are sized for (Qwen3.8-27B: 12 at tp 4, 6 at tp 8, 3 at tp 16)


def _ring(H: int) -> int:
    """State rows in flight for H heads a row: every row that chunk g - 1 (stage B) and chunk g (stage A) touch, i.e.
    2 CH consecutive heads, at most ceil((2 CH - 1) / H) + 1 rows, and the PD rows loaded ahead of chunk g."""
    return -(-(2 * CH - 1) // H) + 1 + PD


def _loads(c_lo: int, c_hi: int, H: int) -> list[tuple[int, int]]:
    """The state rows a program loads before each chunk's stage A, as (first, stop) per chunk, for the program's
    heads c_lo .. c_hi - 1 at H a row: chunk g's last row and the PD rows after it, the ones not loaded yet. A plain
    function of the shapes (the kernel calls it while tracing), so tests/test_gdn_decode.py checks on the CPU that the
    ring never reuses an entry whose row a pending stage still reads."""
    b_hi = c_hi // H
    nxt, out = c_lo // H, []
    for gg in range(-(-(c_hi - c_lo) // CH)):
        want = min((min(c_lo + (gg + 1) * CH, c_hi) - 1) // H + 1 + PD, b_hi)
        out.append((nxt, max(nxt, want)))
        nxt = max(nxt, want)
    return out


def emulate(pool: torch.Tensor, slots: torch.Tensor, q, k, v, g, beta):
    """The kernel's arithmetic in torch (CPU): (o [B, H, D], the pool after the step). pool [R, H, D, D]; slots [2, B]:
    read rows (>= R: start from zero) and write rows, written in row order (a later row wins a shared write row);
    q, k [B, Hk, D] per key head; v [B, H, D]; g, beta [B, H]. kda_decode's emulation of the same values: q and k
    widened as repeat_interleave, g repeated over the key channels."""
    from . import kda_decode

    G = v.shape[1] // q.shape[1]
    D = q.shape[-1]
    return kda_decode.emulate(pool, slots, q.repeat_interleave(G, dim=1), k.repeat_interleave(G, dim=1), v,
                              g.unsqueeze(-1).expand(*g.shape, D), beta)


try:  # the Neuron venv; elsewhere (CPU tests, a laptop) there is no kernel to build
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = None


if nki is not None:
    F32 = nl.float32
    I32 = nl.int32

    def _sb(shape, dt=None):
        return nl.ndarray(shape, dtype=dt or F32, buffer=nl.sbuf)

    def _ps(shape):
        return nl.ndarray(shape, dtype=F32, buffer=nl.psum)

    def _dq(dst, src, oob: bool = False):
        """A DMA on hardware DGE (out-of-range rows skipped when oob)."""
        if oob:
            nisa.dma_copy(dst=dst, src=src, oob_mode=nisa.oob_mode.skip, dge_mode=nisa.dge_mode.hwdge)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge)

    def _load(X, b):
        """Row b's states into its ring entry; a read row >= R skips the DMA."""
        B, H, D = X["B"], X["H"], X["D"]
        S = X["Sr"][b % X["ring"]]
        nisa.memset(dst=S, value=0.0, engine=nisa.gpsimd_engine)
        ridx = X["sl"].ap(pattern=[[2 * B, 1], [1, 1]], offset=b)
        _dq(S, X["pool"].ap(pattern=[[D, 128], [D * D, H], [1, D]], offset=0, scalar_offset=ridx, indirect_dim=0), oob=True)

    def _stage_a(X, g):
        """Chunk g's heads: r0 / -beta r1 rows at PSUM partition 32 h, then delta and o as one vector op each on [n, D];
        the o rows out."""
        H, D, c_lo, c_hi = X["H"], X["D"], X["c_lo"], X["c_hi"]
        c0 = c_lo + g * CH
        nh = min(CH, c_hi - c0)
        n = 32 * (nh - 1) + 1
        p0, p1 = X["P0"][g % 2], X["P1"][g % 2]
        dl, orow = X["Dq"][g % 2], X["Oq"][g % 2]
        for h in range(nh):
            c, a = c0 + h, 32 * h
            b, j = c // H, c % H
            S = X["Sr"][b % X["ring"]]
            nisa.nc_matmul(dst=p0[a:a + 1, :], stationary=X["QE"][:, c:c + 1], moving=S[:, j, :], accumulate=False)
            nisa.nc_matmul(dst=p1[a:a + 1, :], stationary=X["KEN"][:, c:c + 1], moving=S[:, j, :], accumulate=False)
        gl = (c0 - c_lo) // CH
        nisa.scalar_tensor_tensor(dst=dl[0:n, :], data=X["Vq"][gl][0:n, :], op0=nl.multiply, operand0=X["Bq"][0:n, gl:gl + 1],
                                  op1=nl.add, operand1=p1[0:n, :])
        nisa.scalar_tensor_tensor(dst=orow[0:n, :], data=dl[0:n, :], op0=nl.multiply, operand0=X["Qq"][0:n, gl:gl + 1],
                                  op1=nl.add, operand1=p0[0:n, :])
        for h in range(nh):
            c, a = c0 + h, 32 * h
            _dq(X["of"][:, c * D:(c + 1) * D], orow[a:a + 1, :])

    def _stage_b(X, g):
        """Chunk g's heads: the K = 1 outer product from partition 32 h, S' = S e + k delta^T; a row's states back to
        the pool after its last head (which may sit in a later chunk than its first: H is not a multiple of CH)."""
        B, H, D, c_lo, c_hi = X["B"], X["H"], X["D"], X["c_lo"], X["c_hi"]
        c0 = c_lo + g * CH
        nh = min(CH, c_hi - c0)
        dl = X["Dq"][g % 2]
        gl = (c0 - c_lo) // CH
        for h in range(nh):
            c, a = c0 + h, 32 * h
            b, j = c // H, c % H
            S, Sx = X["Sr"][b % X["ring"]], X["Sn"][b % X["ring"]]
            po = X["Po"][c % 4]
            nisa.nc_matmul(dst=po, stationary=X["Kq"][gl][a:a + 1, :], moving=dl[a:a + 1, :], accumulate=False)
            nisa.scalar_tensor_tensor(dst=Sx[:, j, :], data=S[:, j, :], op0=nl.multiply, operand0=X["E"][:, c:c + 1],
                                      op1=nl.add, operand1=po)
            if j == H - 1:
                widx = X["sl"].ap(pattern=[[2 * B, 1], [1, 1]], offset=B + b)
                _dq(X["pool"].ap(pattern=[[D, 128], [D * D, H], [1, D]], offset=0, scalar_offset=widx, indirect_dim=0), Sx, oob=True)

    def _body(pool, slots, q, k, v, g, beta, ident, spl: int):
        """gdn_decode_kernel's body: the prologue (key-head columns copied to their value heads, the scalar decay
        spread over the key channels), the quadrant placement tiles, the chunk pipeline (kda_decode's)."""
        R, H, D, _ = pool.shape
        B, HK = q.shape[0], q.shape[1]
        G = H // HK
        assert G * HK == H and H <= MAX_H, "value heads a multiple of the key heads, at most MAX_H"
        N, NK = B * H, B * HK
        ring = _ring(H)
        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if spl == 1 and nl.program_ndim() != 0 else (1, 0)
        b_lo, b_hi = (0, B) if npg == 1 else ((0, (B + 1) // 2) if pid == 0 else ((B + 1) // 2, B))
        c_lo, c_hi = b_lo * H, b_hi * H
        o = nl.ndarray((B, H, D), dtype=F32, buffer=nl.shared_hbm)
        sl = _sb((1, 2 * B), I32)
        nisa.dma_copy(dst=sl, src=slots.reshape((1, 2 * B)))
        I = _sb((128, 128))
        nisa.dma_copy(dst=I, src=ident)
        ones = _sb((128, 1))
        nisa.memset(dst=ones, value=1.0, engine=nisa.gpsimd_engine)
        onesr = _sb((1, 128))
        nisa.memset(dst=onesr, value=1.0, engine=nisa.gpsimd_engine)
        onesd = _sb((128, 128))  # rows of ones: a column of scalars times them is that column repeated (exact)
        nisa.memset(dst=onesd, value=1.0, engine=nisa.gpsimd_engine)
        # Key-head columns [128 d, NK]: q and k transposed on the tensor engine as kda_decode transposes them, then each
        # key head's column copied (x 1.0) into its G value-head columns c = (b HK + kh) G + i = b H + kh G + i.
        QW, KW = _sb((128, N)), _sb((128, N))
        q2, k2 = q.reshape((NK, D)), k.reshape((NK, D))
        for t in range(0, NK, 128):
            n = min(128, NK - t)
            rows = []
            for src in (q2, k2):
                a = _sb((128, D))
                nisa.dma_copy(dst=a[0:n, :], src=src[t:t + n, :])
                rows.append(a)
            pt = _ps((128, 2, 128))
            for i in range(2):
                nisa.nc_matmul(dst=pt[:, i, 0:n], stationary=rows[i][0:n, :], moving=I[0:n, 0:n], accumulate=False)
            qt, kt = _sb((128, 128)), _sb((128, 128))
            nisa.activation(dst=qt[:, 0:n], op=nl.copy, data=pt[:, 0, 0:n])
            nisa.activation(dst=kt[:, 0:n], op=nl.copy, data=pt[:, 1, 0:n])
            for u in range(n):
                c0 = (t + u) * G
                nisa.tensor_scalar(dst=QW[:, c0:c0 + G], data=onesd[:, 0:G], op0=nl.multiply, operand0=qt[:, u:u + 1],
                                   engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=KW[:, c0:c0 + G], data=onesd[:, 0:G], op0=nl.multiply, operand0=kt[:, u:u + 1],
                                   engine=nisa.vector_engine)
        # Value-head columns [128 d, N], column c = b H + j: q e, k e, -beta k e (KEN), e; on partition 0: beta, -beta
        # and q . k. g's rows [n, D] are each head's scalar repeated over the key channels, transposed like kda_decode's g.
        QE, KE, KEN, E = _sb((128, N)), _sb((128, N)), _sb((128, N)), _sb((128, N))
        BR = _sb((1, N))
        nisa.dma_copy(dst=BR, src=beta.reshape((1, N)))
        NBR = _sb((1, N))  # -beta
        nisa.tensor_scalar(dst=NBR, data=BR, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine)
        QK = _sb((1, N))
        g2 = g.reshape((N, 1))
        pq4 = _ps((128, N))  # q . k rows at partitions 0 / 32 / 64 / 96 (the same matmul, its output at each quadrant)
        for t in range(0, N, 128):
            n = min(128, N - t)
            gc = _sb((128, 1))
            nisa.dma_copy(dst=gc[0:n, :], src=g2[t:t + n, :])
            grow = _sb((128, D))
            nisa.tensor_scalar(dst=grow[0:n, :], data=onesd[0:n, 0:D], op0=nl.multiply, operand0=gc[0:n, 0:1],
                               engine=nisa.vector_engine)
            ptg = _ps((128, 128))
            nisa.nc_matmul(dst=ptg[:, 0:n], stationary=grow[0:n, :], moving=I[0:n, 0:n], accumulate=False)
            nisa.activation(dst=E[:, t:t + n], op=nl.exp, data=ptg[:, 0:n])
            nisa.tensor_tensor(dst=QE[:, t:t + n], data1=QW[:, t:t + n], data2=E[:, t:t + n], op=nl.multiply)
            nisa.tensor_tensor(dst=KE[:, t:t + n], data1=KW[:, t:t + n], data2=E[:, t:t + n], op=nl.multiply)
            pb = _ps((128, 128))  # -beta on every partition: a K = 1 matmul of a ones row against -beta's row
            nisa.nc_matmul(dst=pb[:, 0:n], stationary=onesr, moving=NBR[:, t:t + n], accumulate=False)
            nisa.tensor_tensor(dst=KEN[:, t:t + n], data1=pb[:, 0:n], data2=KE[:, t:t + n], op=nl.multiply)
            qkp = _sb((128, 128))
            nisa.tensor_tensor(dst=qkp[:, 0:n], data1=QW[:, t:t + n], data2=KW[:, t:t + n], op=nl.multiply)
            pq = _ps((1, 128))
            nisa.nc_matmul(dst=pq[:, 0:n], stationary=ones, moving=qkp[:, 0:n], accumulate=False)  # sum over d
            nisa.activation(dst=QK[:, t:t + n], op=nl.copy, data=pq[:, 0:n])
            for h in range(CH):
                nisa.nc_matmul(dst=pq4[32 * h:32 * h + 1, t:t + n], stationary=ones, moving=qkp[:, 0:n], accumulate=False)
        # The quadrant placements: v rows (per value head) and k rows (its key head's) at partition 32 h by a DMA each;
        # beta's row to each quadrant partition by a DMA; then head h's column of each chunk onto partition 32 h.
        NCH = -(-(c_hi - c_lo) // CH)
        v2 = v.reshape((N, D))
        Vq, Kq = [], []
        for gl in range(NCH):
            vt, kq = _sb((128, D)), _sb((128, D))
            nisa.memset(dst=vt, value=0.0, engine=nisa.gpsimd_engine)
            nisa.memset(dst=kq, value=0.0, engine=nisa.gpsimd_engine)
            for h in range(min(CH, c_hi - c_lo - gl * CH)):
                c, a = c_lo + gl * CH + h, 32 * h
                _dq(vt[a:a + 1, :], v2[c:c + 1, :])
                _dq(kq[a:a + 1, :], k2[c // G:c // G + 1, :])
            Vq.append(vt)
            Kq.append(kq)
        BRq = _sb((128, N))
        Bq, Qq = _sb((128, NCH)), _sb((128, NCH))
        nisa.memset(dst=Bq, value=0.0, engine=nisa.gpsimd_engine)
        nisa.memset(dst=Qq, value=0.0, engine=nisa.gpsimd_engine)
        for h in range(CH):
            a = 32 * h
            _dq(BRq[a:a + 1, :], beta.reshape((1, N)))
            m = max(0, (c_hi - c_lo - h + CH - 1) // CH)  # the chunks that hold a head h (the device tracer's len() takes no range)
            if m:
                nisa.tensor_copy(dst=Bq[a:a + 1, 0:m], src=BRq[a:a + 1, c_lo + h:c_hi:CH])
                nisa.tensor_copy(dst=Qq[a:a + 1, 0:m], src=pq4[a:a + 1, c_lo + h:c_hi:CH])
        of = o.reshape((1, N * D))
        # Rings: every entry a tensor of its own (the compiler tracks dependencies per tensor).
        Sr, Sn = [], []
        for _ in range(ring):
            Sr.append(_sb((128, H, D)))
            Sn.append(_sb((128, H, D)))
        P0 = [_ps((128, D)), _ps((128, D))]
        P1 = [_ps((128, D)), _ps((128, D))]
        for t_ in P0:  # the lanes between quadrants are read (and discarded) by the chunk ops: defined values
            nisa.memset(dst=t_, value=0.0)
        for t_ in P1:
            nisa.memset(dst=t_, value=0.0)
        Po = [_ps((128, D)), _ps((128, D)), _ps((128, D)), _ps((128, D))]
        Dq = [_sb((128, D)), _sb((128, D))]
        Oq = [_sb((128, D)), _sb((128, D))]
        X = {"pool": pool, "sl": sl, "Sr": Sr, "Sn": Sn, "P0": P0, "P1": P1, "Po": Po, "Dq": Dq, "Oq": Oq, "QE": QE, "KEN": KEN, "E": E,
             "Vq": Vq, "Kq": Kq, "Bq": Bq, "Qq": Qq, "of": of, "B": B, "H": H, "D": D, "c_lo": c_lo, "c_hi": c_hi, "ring": ring}
        plan = _loads(c_lo, c_hi, H)
        for gg in range(NCH + 1):
            if gg < NCH:
                for b in range(plan[gg][0], plan[gg][1]):  # chunk gg's rows and PD ahead, not yet loaded
                    _load(X, b)
                _stage_a(X, gg)
            if gg >= 1:
                _stage_b(X, gg - 1)
        if npg > 1:  # LNC: both programs' rows written before either ends (whatever runs next reads all of them)
            nisa.core_barrier(data=o, cores=(0, 1))
            nisa.core_barrier(data=pool, cores=(0, 1))
        return o, pool

    @nki.jit
    def gdn_decode_kernel(pool, slots, q, k, v, g, beta, ident, rev: int, spl: int = 0):
        """pool fp32 [R, H, D, D] (rows slots[1] rewritten in place and returned), slots int32 [2, B] (read rows,
        R = none; write rows), q (scaled), k fp32 [B, Hk, D] per key head, v fp32 [B, H, D], g (log decay) and beta
        fp32 [B, H], ident fp32 [128, 128] the identity (PE transposes); H a multiple of Hk, at most MAX_H. rev: this
        module's kernel source revision. Returns o fp32 [B, H, D] and pool.

        LNC split (spl 1, grid 2): each program (physical core) runs the chunk pipeline of its half of the rows,
        b_lo .. b_hi - 1, on the column tiles both build; both barrier on o and the pool before the kernel ends
        (kda_decode's split). spl 0 or one program: every row."""
        return _body(pool, slots, q, k, v, g, beta, ident, spl)
else:
    gdn_decode_kernel = None


def _kernel_rev() -> int:
    """CRC-32 of this module's kernel source and the module constants it reads, passed as the static argument `rev`:
    the compile-cache key does not include NKI kernel source (kernels/delta_rule.py _kernel_rev)."""
    import inspect
    import zlib

    src = open(__file__).read()
    a = src.index("try:  # the Neuron venv")
    b = src.index("    gdn_decode_kernel = None", a)
    return zlib.crc32(repr((CH, PD, MAX_H, inspect.getsource(_ring), inspect.getsource(_loads))).encode(), zlib.crc32(src[a:b].encode()))


REV = _kernel_rev()


def takes(x: torch.Tensor, Dk: int, Dv: int, Hk: int, H: int) -> bool:
    """Whether a decode step of these shapes runs as the kernel: on the device (x not on the CPU), 128 x 128 heads,
    the value heads a multiple of the key heads and at most MAX_H a rank. Another shape keeps the torch form."""
    return x.device.type != "cpu" and Dk == 128 and Dv == 128 and Hk >= 1 and H % Hk == 0 and H <= MAX_H


def decode_step(pool: torch.Tensor, state_slot: torch.Tensor, keep: torch.Tensor, q, k, v, g, beta) -> torch.Tensor:
    """One decode step on the device, in the caller's graph: pool fp32 [R, H, D, D] updated in place at rows
    state_slot [B]; keep [B] bool (False: the row starts from a zero state, as torch.where(keep, S, 0) does);
    q (scaled), k fp32 [B, Hk, D] per key head; v fp32 [B, H, D]; g, beta [B, H]. Returns o fp32 [B, H, D]."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .. import platform

    if gdn_decode_kernel is None:
        raise RuntimeError("the NKI GDN decode kernel needs the nki package (the Neuron venv)")
    R = pool.shape[0]
    rd = torch.where(keep, state_slot, torch.full_like(state_slot, R))
    slots = torch.stack([rd, state_slot]).to(torch.int32)
    ident = torch.eye(128, dtype=torch.float32, device=q.device)
    # Split the rows over the two programs of an LNC 2 core only when each gets one (a program with no rows would run
    # no chunk; the kernel's barriers still pair).
    spl = {"spl": 1} if platform.nki_grid() == 2 and q.shape[0] >= 2 else {}
    o, _ = wrap_nki(gdn_decode_kernel)[platform.nki_grid()](
        pool=pool, slots=slots, q=q.float().contiguous(), k=k.float().contiguous(), v=v.float().contiguous(),
        g=g.float().contiguous(), beta=beta.float().contiguous(), ident=ident, rev=REV, **spl)
    return o
