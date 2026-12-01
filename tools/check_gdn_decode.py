"""The Gated DeltaNet decode kernel (trnrt/kernels/gdn_decode.py) on one NeuronCore: its compile at each decode
bucket, then a chain of calls checked bitwise against kernels/kda_decode.py, the served kernel it generalises.

    NEURON_RT_VISIBLE_CORES=63 python tools/check_gdn_decode.py --rows 1 2 4 8 16 --chain-rows 8 16 --calls 16

1. Single calls: for each --rows count, one call in its own compiled graph (the kernel's compile at that bucket),
   against gdn_decode.emulate on the host: real rows' outputs and states, largest difference as a share of the largest
   output; every value finite. Two rows start from a zero state and two share a padding write row (rows >= 3).
2. The chain, for each --chain-rows count: --calls calls in ONE compiled graph, the pool threaded from call to call.
   Call i + 1's v is its own random v plus 0.25 x call i's output, so each call computes on the last one's result;
   q, k, g and beta are new each call. Arms:
     G   gdn_decode (Hk 2, H 6: Qwen3.8-27B at tp 8);
     G2  G's graph run again on the same inputs (determinism);
     K   kda_decode on the same pool viewed as H / 2 rows of 2 heads, q and k widened as repeat_interleave, g repeated
         over the key channels (as_kda_rows): the reference. Every per-head operation of gdn_decode is kda_decode's
         on the same values, so K must equal G bitwise;
     P   G's graph with one element of --plant-on (v: value head 0 of row 0; q: key head 0 of row 0) moved by
         --plant-ulps ulps at call --plant-call (the plant). v enters a vector-engine op unrounded; q enters as the
         STATIONARY operand of a matmul, which the device rounds, so one ulp on q can vanish (a VOID plant).
   PASS iff every call of G is finite, non-trivial (largest |o| > 1e-3) and differs from the call before; G == G2 ==
   K bitwise on every call's output and the final pool's rows; P == G on every call before the plant and P != G
   from it.
The last line printed is the verdict: PASS, FAIL or NO-RESULT (a compile, runtime or transfer failure). Needs the
Neuron SDK image on a trn2 instance; at LNC 2 both programs of the core run (the kernel splits its rows over them).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trnrt.kernels import gdn_decode as gd
from trnrt.kernels import kda_decode as kd

D = 128


def operands(B: int, R: int, HK: int, H: int, seed: int, pad: bool):
    """pool, slots [2, B], q, k [B, HK, D] (L2-normalised, q scaled), v [B, H, D], g (log decay), beta (after its
    sigmoid) [B, H]: gdn.mix's decode contract. With pad, the last two rows start from zero on a shared write row."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.randn(R, H, D, D, generator=g) * 0.05
    slot = torch.randperm(R - 1, generator=g)[:B].to(torch.int32)
    rd = slot.clone()
    if pad and B >= 3:
        slot[-2:] = R - 1
        rd[-2:] = R
    q = torch.nn.functional.normalize(torch.randn(B, HK, D, generator=g), dim=-1) * D**-0.5
    k = torch.nn.functional.normalize(torch.randn(B, HK, D, generator=g), dim=-1)
    v = torch.randn(B, H, D, generator=g)
    gl = -torch.rand(B, H, generator=g) * 2.0
    beta = torch.sigmoid(torch.randn(B, H, generator=g))
    return pool, torch.stack([rd, slot]), q, k, v, gl, beta


def kda_slots(slots: torch.Tensor, R: int, m: int) -> torch.Tensor:
    """slots of B rows of H heads as kda_decode's B m rows of 2 heads (m = H / 2): row b is rows b m .. b m + m - 1."""
    rows = torch.arange(m, dtype=torch.int32)
    rd, wr = slots[0].view(-1, 1), slots[1].view(-1, 1)
    return torch.stack(
        [torch.where(rd < R, rd * m + rows, torch.full_like(rd * m, R * m)).reshape(-1), (wr * m + rows).reshape(-1)]
    ).to(torch.int32)


def widen(q: torch.Tensor, G: int, m: int) -> torch.Tensor:
    """[B, HK, D] per key head -> [B m, 2, D]: each value head's copy (repeat_interleave), 2 heads a kda row."""
    return q.repeat_interleave(G, 1).reshape(q.shape[0] * m, 2, D).contiguous()


def share(got: torch.Tensor, want: torch.Tensor) -> float:
    return (got - want).abs().max().item() / max(want.abs().max().item(), 1e-30)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 16], help="single-call buckets")
    ap.add_argument("--chain-rows", type=int, nargs="+", default=[8, 16], help="rows of each chain")
    ap.add_argument("--calls", type=int, default=16, help="calls in one chain graph (>= 16 for the gate)")
    ap.add_argument("--plant-call", type=int, default=11, help="the call whose input the plant moves")
    ap.add_argument("--plant-on", choices=("v", "q"), default="v", help="the input the plant moves")
    ap.add_argument(
        "--plant-ulps",
        type=int,
        default=4096,
        help="ulps the plant moves one element by. 4096 (2^-11 "
        "relative) because smaller plants sit at fp32's rounding edge on this chain: on a trn2 core (30 Nov), "
        "1 ulp on q vanished (q e is a matmul's stationary operand, which the device rounds) and 1 ulp on v "
        "showed at some later calls and rounded away at others (k delta^T adds ~5e-9 to state entries ~0.05)",
    )
    ap.add_argument("--key-heads", type=int, default=2)
    ap.add_argument("--heads", type=int, default=6, help="value heads a rank")
    ap.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="single calls: largest difference from the emulation, as a share of the largest output",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    HK, H = args.key_heads, args.heads
    G, m = H // HK, H // 2
    if H % HK or H % 2 or not 1 <= args.plant_call < args.calls:
        ap.error("heads must be a multiple of key heads and even; 1 <= --plant-call < --calls")

    from trnrt import platform

    try:
        platform.configure_runtime_env()  # before the runtime: NEURON_LOGICAL_NC_CONFIG
        import libtorch_neuronx_lite  # noqa: F401  registers the "neuron" device
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

        dev = torch.device("neuron:0")
        grid = platform.nki_grid()
    except Exception as e:  # noqa: BLE001  any failure to reach the device is a NO-RESULT, with its reason
        print(f"device setup: {type(e).__name__}: {e}")
        print("NO-RESULT")
        return 2
    print(f"grid {grid} (LNC), Hk {HK}, H {H}, gdn_decode REV {gd.REV:#010x}, kda_decode REV {kd.REV:#010x}")
    opts = {
        "backend": canonical_neuron_backend(),
        "fullgraph": True,
        "dynamic": False,
        "options": {"compiler_args": neuronx_cc_args(torch.bfloat16, False)},
    }

    def gdn_call(pool, slots, q, k, v, g, beta):
        ident = torch.eye(128, dtype=torch.float32, device=q.device)  # in the graph, as decode_step builds it
        spl = {"spl": 1} if grid == 2 and q.shape[0] >= 2 else {}  # decode_step's rule
        return wrap_nki(gd.gdn_decode_kernel)[grid](
            pool=pool, slots=slots, q=q, k=k, v=v, g=g, beta=beta, ident=ident, rev=gd.REV, **spl
        )

    def kda_call(pool, slots, q, k, v, g, beta):
        ident = torch.eye(128, dtype=torch.float32, device=q.device)  # in the graph, as decode_step builds it
        spl = {"spl": 1} if grid == 2 else {}  # kda_decode.decode_step's rule (platform.LNC_SPLIT names it)
        return wrap_nki(kd.kda_decode_kernel)[grid](
            pool=pool, slots=slots, q=q, k=k, v=v, g=g, beta=beta, ident=ident, rev=kd.REV, **spl
        )

    failed = no_result = False

    # 1. single calls: the compile at each bucket, against the emulation
    for B in args.rows:
        pool, slots, q, k, v, g, beta = operands(B, 2 * B + 2, HK, H, args.seed + B, pad=True)
        o_want, pool_want = gd.emulate(pool, slots, q, k, v, g, beta)
        t0 = time.time()
        try:
            fn = torch.compile(gdn_call, **opts)
            o, p = fn(*(t.to(dev) for t in (pool, slots, q, k, v, g, beta)))
            o, p = o.cpu(), p.cpu()
        except Exception as e:  # noqa: BLE001  a compile or runtime failure is the result being looked for
            print(f"single rows {B}: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
            no_result = True
            continue
        real = (slots[0] < pool.shape[0]).nonzero().flatten()
        so, sp = share(o[real], o_want[real]), share(p[slots[1][real].long()], pool_want[slots[1][real].long()])
        finite = bool(torch.isfinite(o[real]).all() and torch.isfinite(p).all())
        ok = finite and so <= args.tol and sp <= args.tol
        failed |= not ok
        print(
            f"single rows {B}: first call {time.time() - t0:.0f} s; output {so:.2e}, state {sp:.2e} of the largest "
            f"(tol {args.tol:g}); finite {finite} -> {'ok' if ok else 'FAIL'}"
        )

    # 2. the chains
    def chain(call, pool, slots, qs, ks, vs, gs, betas, to_kda: bool):
        outs = []
        v = vs[0]
        for i in range(qs.shape[0]):
            vi = v.reshape(v.shape[0] * m, 2, D) if to_kda else v
            o, pool = call(pool, slots, qs[i], ks[i], vi, gs[i], betas[i])
            o = o.reshape(v.shape)
            outs.append(o)
            if i + 1 < qs.shape[0]:
                v = vs[i + 1] + 0.25 * o
        return torch.stack(outs), pool

    def g_chain(pool, slots, qs, ks, vs, gs, betas):
        return chain(gdn_call, pool, slots, qs, ks, vs, gs, betas, False)

    def k_chain(pool, slots, qs, ks, vs, gs, betas):
        return chain(kda_call, pool, slots, qs, ks, vs, gs, betas, True)

    for B in args.chain_rows:
        R = B + 1
        n = args.calls
        steps = [operands(B, R, HK, H, args.seed + 1000 * B + i, pad=False) for i in range(n)]
        pool0, slots = steps[0][0], steps[0][1]
        qs, ks, vs, gs, betas = (torch.stack([s[j] for s in steps]) for j in range(2, 7))
        qp, vp = qs.clone(), vs.clone()
        tgt = vp if args.plant_on == "v" else qp
        for _ in range(args.plant_ulps):
            tgt[args.plant_call, 0, 0, 0] = torch.nextafter(tgt[args.plant_call, 0, 0, 0], torch.tensor(1e30))
        kq = torch.stack([widen(x, G, m) for x in qs])
        kk = torch.stack([widen(x, G, m) for x in ks])
        kg = gs.unsqueeze(-1).expand(n, B, H, D).reshape(n, B * m, 2, D).contiguous()
        kb = betas.reshape(n, B * m, 2).contiguous()
        ks_ = kda_slots(slots, R, m)
        res = {}
        t0 = time.time()
        try:
            gf = torch.compile(g_chain, **opts)
            kf = torch.compile(k_chain, **opts)
            for arm, f, ins in (
                ("G", gf, (pool0, slots, qs, ks, vs, gs, betas)),
                ("G2", gf, (pool0, slots, qs, ks, vs, gs, betas)),
                ("P", gf, (pool0, slots, qp, ks, vp, gs, betas)),
                ("K", kf, (pool0.view(R * m, 2, D, D), ks_, kq, kk, vs, kg, kb)),
            ):
                o, p = f(*(t.clone().to(dev) for t in ins))
                res[arm] = (o.cpu(), p.cpu().view(R, H, D, D))
        except Exception as e:  # noqa: BLE001
            print(f"chain rows {B}: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
            no_result = True
            continue
        og, pg = res["G"]
        rows = slots[1].long()
        per_call = []
        for i in range(n):
            fin = bool(torch.isfinite(og[i]).all())
            big = og[i].abs().max().item()
            moved = i == 0 or not torch.equal(og[i], og[i - 1])
            per_call.append(fin and big > 1e-3 and moved)
        live = all(per_call)
        same = {
            a: all(torch.equal(res[a][0][i], og[i]) for i in range(n)) and torch.equal(res[a][1][rows], pg[rows])
            for a in ("G2", "K")
        }
        pc = args.plant_call
        plant_ok = all(torch.equal(res["P"][0][i], og[i]) for i in range(pc)) and all(
            not torch.equal(res["P"][0][i], og[i]) for i in range(pc, n)
        )
        pattern = "".join("=" if torch.equal(res["P"][0][i], og[i]) else "x" for i in range(n))
        first_k = next((i for i in range(n) if not torch.equal(res["K"][0][i], og[i])), None)
        ok = live and same["G2"] and same["K"] and plant_ok
        failed |= not ok
        print(
            f"chain rows {B} x {n} calls ({time.time() - t0:.0f} s): every call finite, non-trivial and moved {live} "
            f"(largest |o| first / last {og[0].abs().max().item():.3g} / {og[-1].abs().max().item():.3g}); "
            f"G == G2 {same['G2']}; G == K (kda_decode reference) {same['K']}"
            f"{'' if first_k is None else f' (first differing call {first_k})'}; "
            f"plant ({args.plant_ulps} ulp on {args.plant_on}) at call {pc}: equal before, differ from it {plant_ok} "
            f"[P vs G by call: {pattern}] -> {'ok' if ok else 'FAIL'}"
        )
        if not same["K"]:
            print(
                f"  G vs K: largest output difference {share(og, res['K'][0]):.2e} of the largest output, "
                f"state {share(pg[rows], res['K'][1][rows]):.2e}"
            )

    print("NO-RESULT" if no_result else ("FAIL" if failed else "PASS"))
    return 2 if no_result else (1 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())
