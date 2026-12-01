"""The head_dim-256 decode attention route (trnrt/kernels/gqa_decode256.py) on one NeuronCore: its compile at each decode
bucket and page rung, its error against the route's fp32 emulation, its equality with a neutral recompile, and its wall
against the torch form's decode attention at the same shapes.

    NEURON_RT_VISIBLE_CORES=63 python tools/check_gqa_decode256.py --rows 1 2 4 8 --pages 128 512 1024

For each --rows B and --pages P (the decode page rung: every row's table has P pages), over a cache of --pool pages (bf16,
one KV head of 256, page --page-size): q [B, --heads, 256] after RoPE and unscaled, this step's key and value (already in
the cache at the row's position, as models/gqa.py stores them first), the tables and positions. Positions: --short rows
near the start of the rung and the rest spread over it. Against gqa_decode256.emulate on the host (fp32): the largest
difference as a share of the largest output, every value finite; a second graph that adds an output-only tap of an
unrelated input (a neutral recompile), which must equal the first bitwise; the device wall a call. With --baseline, the
torch form's attention at the same shapes too (gather of the rung, fp32 bias, the einsums of models/gqa.py), timed the
same way: what the route replaces.

--chain: the route's chain gate. --chain-calls calls in ONE graph, as the layers of a decode step: call i has a cache of
its own (--chain-pool pages, random), B --chain-rows rows of --chain-pages-page tables and positions of their own; the
call stores this step's key and value at each row's position (once, as models/gqa.py does) and attends. Call i + 1's q and
this step's v are half their own random values plus call i's output scaled to a largest |value| of 1. Arms: G, G2 (G
again), T (a neutral recompile), P (a plant at --plant-call: a perturbation added to this step's v on its way into the
cache, not to the v the graph returns; the output is linear in v, so it is scaled on the host from G's own inputs to
--plant-target). PASS iff every call finite, non-trivial and moved; G == G2 == T bitwise; every call within --bar of
emulate on G's returned q, k, v; P equal to G before the plant and different at every call from it; P's planted call beyond
--bar (at or beyond --plant-max: a VOID plant, NO-RESULT).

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

from trnrt.kernels import gqa_decode256 as gd

D = 256


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--pages", type=int, nargs="+", default=[128, 512, 1024], help="decode page rungs (table pages)")
    ap.add_argument("--page-size", type=int, default=256)
    ap.add_argument("--pool", type=int, default=2048, help="pages in the cache (the qwen38 build's 8 GiB a rank)")
    ap.add_argument("--heads", type=int, default=3, help="query heads a rank (Qwen3.8-27B at tp 8)")
    ap.add_argument("--short", type=int, default=1, help="rows whose position is within the rung's first page")
    ap.add_argument(
        "--tol", type=float, default=0.05, help="loose guard: this run measures the registered tolerance's input"
    )
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--baseline", action="store_true", help="also time the torch form's decode attention")
    ap.add_argument(
        "--pos-frac",
        type=float,
        nargs=2,
        default=(0.5, 1.0),
        help="the non-short rows' positions, as a "
        "fraction of the rung (the early exit gains where the longest row is short of the rung)",
    )
    ap.add_argument(
        "--compare-exit",
        action="store_true",
        help="also run the rung-wide form (early_exit 0): its wall, "
        "and its largest difference from the early-exit form as a share of the largest output",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--chain-calls", type=int, default=16)
    ap.add_argument("--chain-rows", type=int, default=8)
    ap.add_argument("--chain-pages", type=int, default=128)
    ap.add_argument("--chain-pool", type=int, default=1100, help="each call's cache pages (8 rows x 128 pages + spare)")
    ap.add_argument("--plant-call", type=int, default=11)
    ap.add_argument("--bar", type=float, default=1.342e-2, help="registered: 2 E_dec, E_dec = 6.711e-3 (DEC256-C3)")
    ap.add_argument("--plant-target", type=float, default=1.678e-2, help="registered: 2.5 E_dec")
    ap.add_argument("--plant-max", type=float, default=2.013e-2, help="registered: 3 E_dec")
    args = ap.parse_args(argv)
    ps, H = args.page_size, args.heads
    if not args.chain and max(args.pages) >= args.pool:  # a table of pool - 1 pages: a shorter rung than shown
        ap.error(f"--pages {max(args.pages)} needs --pool above it (page 0 is the null page), not {args.pool}")
    if not 0 <= args.pos_frac[0] < args.pos_frac[1] <= 1:  # positions inside the rung, from a non-empty range
        ap.error(f"--pos-frac needs 0 <= low < high <= 1, not {args.pos_frac[0]} {args.pos_frac[1]}")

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
        f"{gd.NKILIB_COMPILER}"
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

    def route(q, k, v, kcache, vcache, table, pos):
        return gd.attend(q, k, v, kcache, vcache, table, pos, ps, scale)

    def route_noexit(q, k, v, kcache, vcache, table, pos):
        return gd.attend(q, k, v, kcache, vcache, table, pos, ps, scale, early_exit=False)

    def route_tapped(q, k, v, kcache, vcache, table, pos, other):
        return gd.attend(q, k, v, kcache, vcache, table, pos, ps, scale), other * 2

    def torch_form(q, kcache, vcache, table, pos):  # models/gqa.py's decode attention: rung gather, fp32 bias, einsums
        B = q.shape[0]
        L = table.shape[1] * ps
        tok = (table.unsqueeze(-1) * ps + torch.arange(ps, device=q.device)).reshape(B, L)
        kk, vv = kcache[tok], vcache[tok]
        bias = torch.where(torch.arange(L, device=q.device).unsqueeze(0) <= pos.unsqueeze(1), 0.0, -1e30).view(
            B, 1, 1, L
        )
        s = torch.einsum("bhgd,blhd->bhgl", q.view(B, 1, H, D), kk).float() * scale + bias
        return torch.einsum("bhgl,blhd->bhgd", torch.softmax(s, dim=-1).to(q.dtype), vv)

    def timed(fn, ins):
        fn(*ins)
        t1 = time.time()
        for _ in range(args.reps):
            out = fn(*ins)
            out = out[0] if isinstance(out, tuple) else out
            out.cpu()
        return (time.time() - t1) / max(args.reps, 1)

    failed = no_result = False
    perm = torch.randperm(args.pool - 1, generator=g) + 1  # page 0 is the null page
    for P in args.pages:
        for B in args.rows:
            table = torch.stack([perm[torch.randperm(args.pool - 1, generator=g)[:P]] for _ in range(B)])
            L = P * ps
            pos = torch.randint(int(L * args.pos_frac[0]), int(L * args.pos_frac[1]) - 1, (B,), generator=g)
            pos[: min(args.short, B)] = torch.randint(1, ps, (min(args.short, B),), generator=g)
            slot = table[torch.arange(B), pos // ps] * ps + pos % ps
            q = torch.randn(B, H, D, generator=g).bfloat16()
            k, v = kc[slot, 0], vc[slot, 0]  # this step's key and value: already in the cache at its position
            t0 = time.time()
            try:
                f, ft = torch.compile(route, **opts), torch.compile(route_tapped, **opts)
                ins = (q.to(dev), k.to(dev), v.to(dev), dkc, dvc, table.to(dev), pos.to(dev))
                o = f(*ins).cpu()
                first = time.time() - t0
                o2 = ft(*ins, torch.ones(4).to(dev))[0].cpu()
                wall = timed(f, ins)
                base = None
                nx = None
                if args.compare_exit:
                    fx = torch.compile(route_noexit, **opts)
                    ox = fx(*ins).cpu()
                    nx = (
                        timed(fx, ins),
                        (o.float() - ox.float()).abs().max().item() / max(ox.float().abs().max().item(), 1e-30),
                    )
                if args.baseline:
                    fb = torch.compile(torch_form, **opts)
                    base = timed(fb, (q.to(dev), dkc, dvc, table.to(dev), pos.to(dev)))
            except Exception as e:  # noqa: BLE001
                print(f"B {B} P {P}: NO-RESULT {type(e).__name__}: {str(e)[:500]}")
                no_result = True
                continue
            want = gd.emulate(q, kc, vc, table, pos, ps, scale).float()
            err = (o.float() - want).abs().max().item() / max(want.abs().max().item(), 1e-30)
            finite = bool(torch.isfinite(o).all())
            neutral = torch.equal(o, o2)
            ok = finite and neutral and err <= args.tol
            failed |= not ok
            bl = "" if base is None else f"; torch form {base * 1e3:.2f} ms a call"
            if nx is not None:
                bl += f"; rung-wide {nx[0] * 1e3:.2f} ms a call (diff {nx[1]:.2e})"
            print(
                f"B {B} P {P} (positions {pos.min().item()}..{pos.max().item()}): first call {first:.0f} s, route "
                f"{wall * 1e3:.2f} ms a call{bl}; error {err:.3e} of the largest output; finite {finite}; neutral "
                f"recompile bitwise {neutral} -> {'ok' if ok else 'FAIL'}",
                flush=True,
            )
    print("NO-RESULT" if no_result else ("FAIL" if failed else "PASS"))
    return 2 if no_result else (1 if failed else 0)


def chain(args, dev, opts, g, scale: float) -> int:
    n, B, P, H, ps, pc = (
        args.chain_calls,
        args.chain_rows,
        args.chain_pages,
        args.heads,
        args.page_size,
        args.plant_call,
    )
    if not 1 <= pc < n or args.chain_pool <= B * P:
        raise SystemExit("--plant-call in 1 .. calls - 1, and rows x pages must fit the pool (page 0 is the null page)")
    N = args.chain_pool * ps
    tables = torch.stack(
        [torch.randperm(args.chain_pool - 1, generator=g)[: B * P].reshape(B, P) + 1 for _ in range(n)]
    )
    pos = torch.stack([torch.randint(ps, P * ps - 1, (B,), generator=g) for _ in range(n)])  # [n, B]
    slots = torch.gather(tables, 2, (pos // ps).unsqueeze(-1)).squeeze(-1) * ps + pos % ps  # [n, B]
    kcs = torch.randn(n, N, 1, D, generator=g).bfloat16()
    vcs = torch.randn(n, N, 1, D, generator=g).bfloat16()
    qs = torch.randn(n, B, H, D, generator=g).bfloat16()
    ks = torch.randn(n, B, D, generator=g).bfloat16()
    vs = torch.randn(n, B, D, generator=g).bfloat16()

    def run(q0, k0, v0, tb, ps_, sl, plant, *caches):  # caches: call i's K at i, its V at n + i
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
            o = gd.attend(q, k0[i], vw, kci, vci, tb[i], ps_[i], args.page_size, scale)
            outs.append(o)
        return torch.stack(outs), torch.stack(qin), torch.stack(vin)

    def run_tapped(q0, k0, v0, tb, ps_, sl, plant, other, *caches):
        return (*run(q0, k0, v0, tb, ps_, sl, plant, *caches), other * 2)

    def device(fn, plant, *extra):
        ins = [t.clone().to(dev) for t in (qs, ks, vs, tables, pos, slots, plant, *extra, *kcs, *vcs)]
        return [t.cpu() for t in fn(*ins)[:3]]

    def share(a, b):
        return (a.float() - b).abs().max().item() / max(b.abs().max().item(), 1e-30)

    zero = torch.zeros(B, D).bfloat16()
    t0 = time.time()
    try:
        f, ft = torch.compile(run, **opts), torch.compile(run_tapped, **opts)
        G, G2, Tt = device(f, zero), device(f, zero), device(ft, zero, torch.ones(4))
    except Exception as e:  # noqa: BLE001
        print(f"chain: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
        print("NO-RESULT")
        return 2
    og, qg, vg = G

    def emulate_call(i, plant=None, fp32=False):  # call i on G's returned q and v, its cache after the store
        kc, vc = kcs[i].clone(), vcs[i].clone()
        kc[slots[i]] = ks[i].unsqueeze(1)
        vc[slots[i]] = (vg[i] if plant is None else vg[i] + plant).unsqueeze(1)
        q = qg[i].float() if fp32 else qg[i]  # emulate returns q's dtype: bf16 rounds the output, fp32 keeps it
        return gd.emulate(q, kc, vc, tables[i], pos[i], args.page_size, scale).float()

    live = all(
        bool(torch.isfinite(og[i]).all())
        and og[i].abs().max().item() > 1e-3
        and (i == 0 or not torch.equal(og[i], og[i - 1]))
        for i in range(n)
    )
    same = {k: all(torch.equal(r[0][i], og[i]) for i in range(n)) for k, r in (("G2", G2), ("T", Tt))}
    errs = [share(og[i], emulate_call(i)) for i in range(n)]
    within = all(e <= args.bar for e in errs)
    # The plant is sized against the fp32 oracle: at long contexts the step's own value carries ~1e-5 of the softmax, so
    # a plant's effect can sit below one bf16 ulp of the output, and a bf16-rounded oracle reads every such plant as one
    # ulp (DEV1-MCL-CH1: unit, x10 and the planted call all 5.814e-3 = 1 ulp of 2.1e-2). Linear in v, so one unit sizes it.
    u = torch.randn(B, D, generator=g)
    clean = emulate_call(pc)
    clean32 = emulate_call(pc, fp32=True)
    unit = share(emulate_call(pc, u.bfloat16(), fp32=True), clean32)
    plant = (u * (args.plant_target / unit)).bfloat16()
    induced = share(emulate_call(pc, plant, fp32=True), clean32)
    print(
        f"  plant sizing (fp32 oracle): unit {unit:.3e}; plant max |.| {plant.float().abs().max().item():.3e}; positions "
        f"{pos[pc].tolist()}; max |clean| {clean32.abs().max().item():.3e}"
    )
    try:
        op, qp, vp = device(f, plant)
    except Exception as e:  # noqa: BLE001
        print(f"chain plant arm: NO-RESULT {type(e).__name__}: {str(e)[:600]}")
        print("NO-RESULT")
        return 2
    pattern = "".join("=" if torch.equal(op[i], og[i]) else "x" for i in range(n))
    planted = share(op[pc], clean)
    void = planted >= args.plant_max
    plant_ok = (
        pattern == "=" * pc + "x" * (n - pc)
        and planted > args.bar
        and torch.equal(qp[pc], qg[pc])
        and torch.equal(vp[pc], vg[pc])
    )
    ok = live and same["G2"] and same["T"] and within and plant_ok
    print(
        f"chain B {B} x {n} calls ({P}-page tables, {time.time() - t0:.0f} s): every call finite, non-trivial and moved "
        f"{live}; G == G2 {same['G2']}; G == T (neutral recompile) {same['T']}"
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
