"""The head_dim-256 prefill attention route (trnrt/kernels/gqa_prefill256.py) on one NeuronCore: its compile at each
chunk and page rung, its error against the route's emulation, and its equality with a neutral recompile.

    NEURON_RT_VISIBLE_CORES=63 python tools/check_gqa_prefill256.py --chunks 512 1024 2048 4096 --pages 128 1024

For each --chunks C and --pages P (the prefill page rung: the block table has P pages), the route runs in a compiled
graph over a cache of --pool pages (bf16, one KV head of 256, page --page-size): q [C, --heads, 256] after RoPE and
unscaled, the table, the chunk's start. Starts: 0, an unaligned one past a few pages (--mid) and the aligned one below
it (the shift's cost at the same prior), and, at the smallest C
on the largest rung, one deep in the context (--deep): every start that fits the rung. For each, against
gqa_prefill256.emulate on the host (fp32 softmax over the same bf16 cache): the largest difference as a share of the
largest output, and whether every value is finite. And each (C, P) once more through a second graph that adds an
output-only tap of an unrelated input (a neutral recompile: a different graph key, the same kernel arithmetic), which
must equal the first bitwise. Report: the per-case errors (the measurement the route's tolerance is registered from)
and the device wall a call.

--chain: the route's chain gate instead. --chain-calls calls in ONE compiled graph, as the layers of a prefill piece:
call i has a cache of its own (--chain-pool pages, random prior), its chunk's keys and values written into it in the
graph (once, as the model's store does), a table of --chain-pages pages and an unaligned start of its own; call i + 1's
q and its chunk's v are half their own random values plus call i's output (head 0 for v) scaled to a largest |value| of
1, so a difference in one call's output reaches the next call's bf16 inputs (with 0.25 x the output, whose values are
~0.05 against inputs ~1, a planted difference rounded away by the last call in a CPU dry). Arms, the same inputs:
  G   the chain;
  G2  G's graph again (determinism);
  T   a neutral recompile (G plus an output-only tap of an unrelated input);
  P   G's graph with a plant: at call --plant-call, a perturbation added to the chunk's v on its way into the cache but
      not to the v the graph returns, so the emulation does not see it. Attention is linear in v, so the plant's
      induced error is exactly proportional to its size: it is scaled on the host, from G's own inputs at that call, to
      --plant-target (a share of the largest output).
PASS iff every call of G is finite, non-trivial (largest |o| > 1e-3) and moved from the call before; G == G2 == T
bitwise; every call of G within --bar of gqa_prefill256.emulate run on G's own returned q and v; P equal to G bitwise at
every call before the plant and different at every call from it; and P's planted call beyond --bar against the
emulation of its unplanted inputs.

The last line printed is the verdict: PASS (every case finite, every neutral recompile bitwise, every error below
--tol), FAIL, or NO-RESULT (a compile, runtime or transfer failure). Needs the Neuron SDK image on a trn2 instance.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trnrt.kernels import gqa_prefill256 as gp

D = 256


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--chunks", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--pages", type=int, nargs="+", default=[128, 1024], help="prefill page rungs (table pages)")
    ap.add_argument("--page-size", type=int, default=256)
    ap.add_argument("--pool", type=int, default=2048, help="pages in the cache (the qwen38 build's 8 GiB a rank)")
    ap.add_argument("--heads", type=int, default=3, help="query heads a rank (Qwen3.8-27B at tp 8)")
    ap.add_argument(
        "--mid",
        type=int,
        default=4096 + 37,
        help="an unaligned start past a few pages; the aligned start "
        "below it (a multiple of 128) runs too, so the shift's cost compares at the same prior",
    )
    ap.add_argument("--deep", type=int, default=200_000 + 37, help="a start deep in the context (largest rung)")
    ap.add_argument(
        "--tol",
        type=float,
        default=0.05,
        help="largest difference from the emulation, as a share of the "
        "largest output (a loose guard: this run measures the error the tolerance is registered from)",
    )
    ap.add_argument("--reps", type=int, default=5, help="timed calls after the first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chain", action="store_true", help="the chain gate (see the module docstring)")
    ap.add_argument("--chain-calls", type=int, default=16)
    ap.add_argument("--chain-chunk", type=int, default=512)
    ap.add_argument("--chain-pages", type=int, default=128, help="each call's table pages (the 32K rung)")
    ap.add_argument("--chain-pool", type=int, default=160, help="each call's cache pages")
    ap.add_argument("--plant-call", type=int, default=11)
    ap.add_argument("--bar", type=float, default=1.550e-2, help="registered: 2 E, E = 7.752e-3 (ATT256-C3, 30 Nov)")
    ap.add_argument("--plant-target", type=float, default=1.938e-2, help="registered: 2.5 E, inside (2 E, 3 E)")
    ap.add_argument(
        "--plant-max",
        type=float,
        default=2.326e-2,
        help="registered: 3 E; a planted call measured at or beyond it is a VOID plant (NO-RESULT), not a result",
    )
    args = ap.parse_args(argv)
    ps, H = args.page_size, args.heads
    if not args.chain and max(args.pages) >= args.pool:  # a table of pool - 1 pages: a shorter rung than shown
        ap.error(f"--pages {max(args.pages)} needs --pool above it (page 0 is the null page), not {args.pool}")

    from trnrt import platform

    try:
        platform.configure_runtime_env()
        import libtorch_neuronx_lite  # noqa: F401  registers the "neuron" device

        from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

        dev = torch.device("neuron:0")
        g = torch.Generator().manual_seed(args.seed)
        from torch import _dynamo

        # One function recompiled per shape: dynamo's default limit (8 a code object) refused the 9th (DEC256-C1, 30 Nov).
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(_dynamo.config, name):
                setattr(_dynamo.config, name, 256)
        if not args.chain:
            N = args.pool * ps
            kc = torch.randn(N, 1, D, generator=g).bfloat16()
            vc = torch.randn(N, 1, D, generator=g).bfloat16()
            dkc, dvc = kc.to(dev), vc.to(dev)
    except Exception as e:  # noqa: BLE001  any failure to reach the device is a NO-RESULT, with its reason
        print(f"device setup: {type(e).__name__}: {e}")
        print("NO-RESULT")
        return 2
    print(
        f"grid {platform.nki_grid()} (LNC); H {H}, D {D}, page {ps}, pool {args.pool} pages; compiler pin "
        f"{gp.NKILIB_COMPILER}"
    )
    opts = {
        "backend": canonical_neuron_backend(),
        "fullgraph": True,
        "dynamic": False,
        "options": {"compiler_args": neuronx_cc_args(torch.bfloat16, False)},
    }
    scale = D**-0.5
    if args.chain:
        return chain(args, dev, opts, g, scale)

    def route(q, k, v, table, start):
        return gp.attend(q, k, v, table, start, ps, scale)

    def route_tapped(q, k, v, table, start, other):
        return gp.attend(q, k, v, table, start, ps, scale), other * 2  # a tap that reads none of the kernel's operands

    failed = no_result = False
    perm = torch.randperm(args.pool - 1, generator=g) + 1  # page 0 is the null page
    for P in args.pages:
        table = perm[:P].clone()
        for C in args.chunks:
            starts = [0, args.mid // 128 * 128, args.mid]
            if max(args.pages) == P and min(args.chunks) == C:
                starts.append(args.deep)
            starts = [s for s in starts if s + C <= P * ps]
            if not starts:  # a case that runs nothing is no result, never a pass
                print(f"C {C} P {P}: NO-RESULT no start fits a {C}-row chunk in {P} pages of {ps}")
                no_result = True
                continue
            try:
                f, ft = torch.compile(route, **opts), torch.compile(route_tapped, **opts)
            except Exception as e:  # noqa: BLE001
                print(f"C {C} P {P}: NO-RESULT {type(e).__name__}: {str(e)[:500]}")
                no_result = True
                continue
            for s in starts:
                q = torch.randn(C, H, D, generator=g).bfloat16()
                st = torch.tensor([s])
                t0 = time.time()
                try:
                    ins = (q.to(dev), dkc, dvc, table.to(dev), st.to(dev))
                    o = f(*ins).cpu()
                    first = time.time() - t0
                    o2, _ = ft(*ins, torch.ones(4).to(dev))
                    o2 = o2.cpu()
                    t1 = time.time()
                    for _ in range(args.reps):
                        f(*ins).cpu()
                    wall = (time.time() - t1) / max(args.reps, 1)
                except Exception as e:  # noqa: BLE001
                    print(f"C {C} P {P} start {s}: NO-RESULT {type(e).__name__}: {str(e)[:500]}")
                    no_result = True
                    continue
                want = gp.emulate(q, kc, vc, table, st, ps, scale).float()
                err = (o.float() - want).abs().max().item() / max(want.abs().max().item(), 1e-30)
                finite = bool(torch.isfinite(o).all())
                neutral = torch.equal(o, o2)
                ok = finite and neutral and err <= args.tol
                failed |= not ok
                print(
                    f"C {C} P {P} start {s}: first call {first:.0f} s, {wall * 1e3:.2f} ms a call; error {err:.3e} of "
                    f"the largest output; finite {finite}; neutral recompile bitwise {neutral} -> {'ok' if ok else 'FAIL'}",
                    flush=True,
                )
    print("NO-RESULT" if no_result else ("FAIL" if failed else "PASS"))
    return 2 if no_result else (1 if failed else 0)


def chain(args, dev, opts, g, scale: float) -> int:
    """--chain (see the module docstring)."""
    n, C, H, ps, P, pc = (
        args.chain_calls,
        args.chain_chunk,
        args.heads,
        args.page_size,
        args.chain_pages,
        args.plant_call,
    )
    if not 1 <= pc < n:
        raise SystemExit("--plant-call must be in 1 .. --chain-calls - 1")
    N = args.chain_pool * ps
    starts = [37 + 1531 * i for i in range(n)]
    if max(starts) + C > P * ps or args.chain_pool <= P:
        raise SystemExit("the starts must fit the table, and the table the pool (page 0 is the null page)")
    tables = torch.stack([torch.randperm(args.chain_pool - 1, generator=g)[:P] + 1 for _ in range(n)])
    pos = torch.tensor(starts).unsqueeze(1) + torch.arange(C)
    slots = torch.gather(tables, 1, pos // ps) * ps + pos % ps  # [n, C]
    kcs = torch.randn(n, N, 1, D, generator=g).bfloat16()
    vcs = torch.randn(n, N, 1, D, generator=g).bfloat16()
    qs = torch.randn(n, C, H, D, generator=g).bfloat16()
    ks = torch.randn(n, C, D, generator=g).bfloat16()
    vs = torch.randn(n, C, D, generator=g).bfloat16()
    st = torch.tensor(starts)

    def run(q0, k0, v0, tb, sl, s0, plant, *caches):  # caches: call i's K at i, its V at n + i (one tensor each)
        outs, qin, vin, o = [], [], [], None
        for i in range(n):
            q = q0[i] if o is None else 0.5 * q0[i] + o / (o.abs().amax() + 1e-6)
            v = v0[i] if o is None else 0.5 * v0[i] + o[:, 0] / (o[:, 0].abs().amax() + 1e-6)
            qin.append(q)
            vin.append(v)
            vw = v + plant if i == pc else v  # the plant reaches the cache, not the returned v
            kci, vci = caches[i], caches[n + i]
            kci.index_put_((sl[i],), k0[i].unsqueeze(1))
            vci.index_put_((sl[i],), vw.unsqueeze(1))
            o = gp.attend(q, kci, vci, tb[i], s0[i : i + 1], args.page_size, scale)
            outs.append(o)
        return torch.stack(outs), torch.stack(qin), torch.stack(vin)

    def run_tapped(q0, k0, v0, tb, sl, s0, plant, other, *caches):
        return (*run(q0, k0, v0, tb, sl, s0, plant, *caches), other * 2)

    def device(fn, plant, *extra):
        ins = [t.clone().to(dev) for t in (qs, ks, vs, tables, slots, st, plant, *extra, *kcs, *vcs)]
        out = fn(*ins)
        return [t.cpu() for t in out[:3]]

    zero = torch.zeros(C, D).bfloat16()
    t0 = time.time()
    try:
        f, ft = torch.compile(run, **opts), torch.compile(run_tapped, **opts)
        G = device(f, zero)
        G2 = device(f, zero)
        T = device(ft, zero, torch.ones(4))
    except Exception as e:  # noqa: BLE001
        print(f"chain: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
        print("NO-RESULT")
        return 2
    og, qg, vg = G

    def emulate_call(i, plant=None):  # call i's emulation on G's (or P's) own returned q and v
        kc, vc = kcs[i].clone(), vcs[i].clone()
        kc[slots[i]] = ks[i].unsqueeze(1)
        vc[slots[i]] = (vg[i] if plant is None else vg[i] + plant).unsqueeze(1)
        return gp.emulate(qg[i], kc, vc, tables[i], st[i : i + 1], args.page_size, scale).float()

    def share(a, b):
        return (a.float() - b).abs().max().item() / max(b.abs().max().item(), 1e-30)

    live = all(
        bool(torch.isfinite(og[i]).all())
        and og[i].abs().max().item() > 1e-3
        and (i == 0 or not torch.equal(og[i], og[i - 1]))
        for i in range(n)
    )
    # every returned tensor, the chain's q and v as well as its output: a recompile must not move what feeds the next call
    same = {
        a: all(torch.equal(x[i], y[i]) for x, y in zip(r, G, strict=True) for i in range(n))
        for a, r in (("G2", G2), ("T", T))
    }
    errs = [share(og[i], emulate_call(i)) for i in range(n)]
    within = all(e <= args.bar for e in errs)
    # the plant, scaled on the host: attention is linear in v, so its induced share is proportional to its size
    u = torch.randn(C, D, generator=g)
    clean = emulate_call(pc)
    unit = share(emulate_call(pc, u.bfloat16()), clean)
    plant = (u * (args.plant_target / unit)).bfloat16()
    induced = share(emulate_call(pc, plant), clean)
    try:
        op, qp, vp = device(f, plant)
    except Exception as e:  # noqa: BLE001
        print(f"chain plant arm: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
        print("NO-RESULT")
        return 2
    pattern = "".join("=" if torch.equal(op[i], og[i]) else "x" for i in range(n))
    planted = share(op[pc], emulate_call(pc))  # P's planted call against the emulation of its unplanted inputs
    void = planted >= args.plant_max  # beyond 3 E: the plant was not subtle, so it proves nothing (re-run smaller)
    plant_ok = (
        pattern == "=" * pc + "x" * (n - pc)
        and planted > args.bar
        and torch.equal(qp[pc], qg[pc])
        and torch.equal(vp[pc], vg[pc])
    )
    ok = live and same["G2"] and same["T"] and within and plant_ok
    print(
        f"chain C {C} x {n} calls (starts {starts[0]} .. {starts[-1]}, table {P} pages, {time.time() - t0:.0f} s): every "
        f"call finite, non-trivial and moved {live} (largest |o| first / last {og[0].abs().max().item():.3g} / "
        f"{og[-1].abs().max().item():.3g}); G == G2 {same['G2']}; G == T (neutral recompile) {same['T']}"
    )
    print(
        f"  G vs emulate by call (bar {args.bar:.3e}): {' '.join(f'{e:.2e}' for e in errs)} -> max {max(errs):.3e} "
        f"{'within' if within else 'BEYOND'}"
    )
    print(
        f"  plant at call {pc}: host-induced share {induced:.3e} (target {args.plant_target:.3e}); P vs G by call "
        f"[{pattern}]; P's call {pc} vs emulate {planted:.3e} {'>' if planted > args.bar else '<='} bar -> "
        f"{'VOID (at or beyond --plant-max)' if void else ('ok' if plant_ok else 'FAIL')}"
    )
    if void and live and same["G2"] and same["T"] and within:
        print("NO-RESULT")
        return 2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
