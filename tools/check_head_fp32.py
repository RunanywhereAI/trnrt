"""The fp32-output vocabulary head (trnrt/kernels/head_fp32.py) on one NeuronCore: its compile at each family's shard
shape, its error against fp32 emulation, its equality with a neutral recompile, its wall against today's bf16 head, and a
chain of calls with a plant.

    NEURON_RT_VISIBLE_CORES=63 python tools/check_head_fp32.py
    NEURON_RT_VISIBLE_CORES=63 python tools/check_head_fp32.py --chain --bar B --plant-target P --plant-max M

Singles: for each --shapes T:H:V (rows, hidden, this rank's vocabulary rows; defaults Qwen3.8-27B at tp 8, GLM-5.3 and an
H 4,096 shard at tp 64), h bf16 [T, H] and w bf16 [V, H]: head_fp32.logits(h, w^T) against emulate (fp32) as a share of
the largest logit; finite; a neutral recompile (an output-only tap of an unrelated input) bitwise; the wall a call; and
today's head, F.linear(h, w).float() (bf16 output), timed the same way, with its own distance from fp32 for contrast.

--chain: --chain-calls calls in ONE graph at the first shape: call i + 1's h is half its own random values plus call i's
first H logits scaled to a largest |value| of 1, so each call works on the last one's output. Arms: G, G2 (G again),
T (neutral recompile), P (a plant at --plant-call: a perturbation added to h on its way into the kernel, not to the h the
graph returns; logits are linear in h, so it is scaled on the host from G's own inputs to --plant-target). PASS iff every
call finite, non-trivial and moved; G == G2 == T bitwise; every call within --bar of emulate on G's returned h; P equal to G
before the plant and different at every call from it; P's planted call beyond --bar (and below --plant-max, else VOID).
--bar, --plant-target and --plant-max (B, P, M above) have no defaults: they are 2, 2.5 and 3 E_head, the head's
registered error, and --chain refuses to run without them.

The last line printed is the verdict: PASS, FAIL or NO-RESULT. Needs the Neuron SDK image on a trn2 instance.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trnrt.kernels import head_fp32 as hf


def shape(s: str) -> tuple[int, int, int]:
    t, h, v = (int(x) for x in s.split(":"))
    return t, h, v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument(
        "--shapes",
        type=shape,
        nargs="+",
        default=[shape(x) for x in ("1:5120:31040", "8:5120:31040", "1:6144:2420", "8:6144:2420", "8:4096:2020")],
    )
    ap.add_argument(
        "--tol", type=float, default=1e-3, help="loose guard: this run measures the registered tolerance's input"
    )
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--chain-calls", type=int, default=16)
    ap.add_argument("--plant-call", type=int, default=11)
    ap.add_argument("--bar", type=float, default=None, help="registered: 2 E_head (required with --chain)")
    ap.add_argument("--plant-target", type=float, default=None, help="registered: 2.5 E_head")
    ap.add_argument(
        "--plant-max", type=float, default=None, help="registered: 3 E_head; at or beyond it the plant is VOID"
    )
    args = ap.parse_args(argv)
    if args.chain and None in (args.bar, args.plant_target, args.plant_max):
        ap.error("--chain needs --bar, --plant-target and --plant-max (the registered numbers)")
    if args.chain and not 1 <= args.plant_call < args.chain_calls:
        ap.error("--plant-call must be in 1 .. --chain-calls - 1")

    from trnrt import platform

    try:
        platform.configure_runtime_env()
        import libtorch_neuronx_lite  # noqa: F401  registers the "neuron" device
        from torch import _dynamo

        from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

        for name in ("recompile_limit", "cache_size_limit"):  # one function, many shapes
            if hasattr(_dynamo.config, name):
                setattr(_dynamo.config, name, 256)
        dev = torch.device("neuron:0")
    except Exception as e:  # noqa: BLE001
        print(f"device setup: {type(e).__name__}: {e}")
        print("NO-RESULT")
        return 2
    print(f"grid {platform.nki_grid()} (LNC); head_fp32 REV {hf.REV:#010x}")
    opts = {
        "backend": canonical_neuron_backend(),
        "fullgraph": True,
        "dynamic": False,
        "options": {"compiler_args": neuronx_cc_args(torch.bfloat16, False)},
    }
    g = torch.Generator().manual_seed(args.seed)

    def share(a, b):
        return (a.float() - b).abs().max().item() / max(b.abs().max().item(), 1e-30)

    def timed(fn, ins):
        fn(*ins)
        t1 = time.time()
        for _ in range(args.reps):
            out = fn(*ins)
            (out[0] if isinstance(out, tuple) else out).cpu()
        return (time.time() - t1) / args.reps

    if args.chain:
        return chain(args, dev, opts, g, share)

    def route(h, w_t):
        return hf.logits(h, w_t)

    def route_tapped(h, w_t, other):
        return hf.logits(h, w_t), other * 2

    def today(h, w):
        return torch.nn.functional.linear(h, w).float()

    failed = no_result = False
    for T, H, V in args.shapes:
        h = torch.randn(T, H, generator=g).bfloat16()
        w = (torch.randn(V, H, generator=g) * 0.02).bfloat16()
        want = hf.emulate(h, w)
        t0 = time.time()
        try:
            f, ft, fb = (torch.compile(x, **opts) for x in (route, route_tapped, today))
            dh, dw, dwt = h.to(dev), w.to(dev), w.t().contiguous().to(dev)
            o = f(dh, dwt).cpu()
            first = time.time() - t0
            o2 = ft(dh, dwt, torch.ones(4).to(dev))[0].cpu()
            wall = timed(f, (dh, dwt))
            ob = fb(dh, dw).cpu()
            wall_b = timed(fb, (dh, dw))
        except Exception as e:  # noqa: BLE001
            print(f"T {T} H {H} V {V}: NO-RESULT {type(e).__name__}: {str(e)[:500]}")
            no_result = True
            continue
        err, err_b = share(o, want), share(ob, want)
        finite, neutral = bool(torch.isfinite(o).all()), torch.equal(o, o2)
        ok = finite and neutral and err <= args.tol
        failed |= not ok
        print(
            f"T {T} H {H} V {V}: first call {first:.0f} s, fp32 head {wall * 1e3:.3f} ms a call, bf16 head "
            f"{wall_b * 1e3:.3f} ms; error vs fp32 {err:.3e} (bf16 head {err_b:.3e}); finite {finite}; neutral recompile "
            f"bitwise {neutral} -> {'ok' if ok else 'FAIL'}",
            flush=True,
        )
    print("NO-RESULT" if no_result else ("FAIL" if failed else "PASS"))
    return 2 if no_result else (1 if failed else 0)


def chain(args, dev, opts, g, share) -> int:
    T, H, V = args.shapes[0]
    n, pc = args.chain_calls, args.plant_call
    hs = torch.randn(n, T, H, generator=g).bfloat16()
    w = (torch.randn(V, H, generator=g) * 0.02).bfloat16()
    w_t = w.t().contiguous()

    def run(h0, wt, plant):
        outs, hin, o = [], [], None
        for i in range(n):
            h = h0[i] if o is None else 0.5 * h0[i] + (o[:, :H] / (o[:, :H].abs().amax() + 1e-6)).to(h0.dtype)
            hin.append(h)
            hk = h + plant if i == pc else h  # the plant reaches the kernel, not the returned h
            o = hf.logits(hk, wt)
            outs.append(o)
        return torch.stack(outs), torch.stack(hin)

    def run_tapped(h0, wt, plant, other):
        return (*run(h0, wt, plant), other * 2)

    def device(fn, plant, *extra):
        return [t.cpu() for t in fn(*(x.to(dev) for x in (hs, w_t, plant, *extra)))[:2]]

    zero = torch.zeros(T, H).bfloat16()
    t0 = time.time()
    try:
        f, ft = torch.compile(run, **opts), torch.compile(run_tapped, **opts)
        G, G2, Tt = device(f, zero), device(f, zero), device(ft, zero, torch.ones(4))
    except Exception as e:  # noqa: BLE001
        print(f"chain: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
        print("NO-RESULT")
        return 2
    og, hg = G
    live = all(
        bool(torch.isfinite(og[i]).all())
        and og[i].abs().max().item() > 1e-3
        and (i == 0 or not torch.equal(og[i], og[i - 1]))
        for i in range(n)
    )
    same = {k: all(torch.equal(r[0][i], og[i]) for i in range(n)) for k, r in (("G2", G2), ("T", Tt))}
    errs = [share(og[i], hf.emulate(hg[i], w)) for i in range(n)]
    within = all(e <= args.bar for e in errs)
    # The plant: the head is exact to fp32 summation order (E ~ 3e-7), finer than a random perturbation of bf16 h can be
    # expressed (it rounds away inside h's bf16). So one element moves by k of its own bf16 ulps (exact in bf16): the
    # smallest-magnitude nonzero element of h, whose ulp is the finest, with k chosen on the host (logits are linear in h).
    clean = hf.emulate(hg[pc], w)
    hp32 = hg[pc].float()
    mag = torch.where(hp32 != 0, hp32.abs(), torch.full_like(hp32, float("inf")))
    t_, j_ = divmod(int(mag.argmin()), H)
    x = hg[pc][t_, j_]
    _, ex = torch.frexp(x.float().abs())  # |x| = m 2^ex, m in [0.5, 1): bf16 keeps 7 bits after the leading one
    ulp = float(2.0 ** (int(ex) - 8))

    def planted_h(k):
        p = torch.zeros(T, H, dtype=torch.bfloat16)
        p[t_, j_] = k * ulp
        return p

    unit = share(hf.emulate(hg[pc] + planted_h(1), w), clean)
    k = max(1, min(255, round(args.plant_target / max(unit, 1e-30))))
    plant = planted_h(k)
    induced = share(hf.emulate(hg[pc] + plant, w), clean)
    print(f"  plant: h[{t_}, {j_}] = {float(x):.3e} moved by {k} ulps of {ulp:.3e}; one ulp induces {unit:.3e}")
    try:
        op, hp = device(f, plant)
    except Exception as e:  # noqa: BLE001
        print(f"chain plant arm: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
        print("NO-RESULT")
        return 2
    pattern = "".join("=" if torch.equal(op[i], og[i]) else "x" for i in range(n))
    planted = share(op[pc], clean)
    void = planted >= args.plant_max
    plant_ok = pattern == "=" * pc + "x" * (n - pc) and planted > args.bar and torch.equal(hp[pc], hg[pc])
    ok = live and same["G2"] and same["T"] and within and plant_ok
    print(
        f"chain T {T} H {H} V {V} x {n} calls ({time.time() - t0:.0f} s): every call finite, non-trivial and moved {live}; "
        f"G == G2 {same['G2']}; G == T (neutral recompile) {same['T']}"
    )
    print(
        f"  G vs emulate by call (bar {args.bar:.3e}): {' '.join(f'{e:.2e}' for e in errs)} -> max {max(errs):.3e} "
        f"{'within' if within else 'BEYOND'}"
    )
    print(
        f"  plant at call {pc}: host-induced share {induced:.3e} (target {args.plant_target:.3e}); P vs G by call "
        f"[{pattern}]; P's call {pc} vs emulate {planted:.3e} -> "
        f"{'VOID (at or beyond --plant-max)' if void else ('ok' if plant_ok else 'FAIL')}"
    )
    if void and live and same["G2"] and same["T"] and within:
        print("NO-RESULT")
        return 2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
