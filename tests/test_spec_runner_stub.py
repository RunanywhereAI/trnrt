"""ModelRunner's speculative setup and warmup, on a stub model whose graph calls are recorders.

The graphs of the whole-call decode, prefill and verify are recorders returning the outputs a real model's would (shapes
only), so what runs for real is the runner: its bucket families and page ladders, the state pool it builds, the
speculative board and the small graphs around the verify (engine/spec_async.py, executed on the CPU here, so their
argument lists and shapes must agree with what the runner passes them), the MTP passes and the order of it all.

Every build's warmup must request exactly the graphs its families name. The speculative build: the verify family only at
the speculative buckets and the speculative ladder, and no plain decode graph at all (its speculation never turns off).
The builds without speculation: the plain decode at their buckets and page ladder, and none of the speculative
machinery. Each warms its prefill chunks at their page buckets."""

from __future__ import annotations

import types

import pytest
import torch

from trnrt import __main__ as cli
from trnrt.config import prefill_pages
from trnrt.engine import model_runner as mr
from trnrt.engine.sampler import VERIFY_COLS

H = 8
COLS = 2 + 2 * 20


class StubModel:
    """What ModelRunner.__init__ and the warmup ask of a model; every graph call is replaced by a recorder (see _build)."""

    mtp = object()
    window = None
    tp_rank = 0
    tp_size = 1
    prefill_sp = False

    def __init__(self):
        self.norm = torch.zeros(H)
        self.sp_onehot = torch.zeros(1)

    def state_layers(self):
        return [0]

    def state_shapes(self):
        return [((3, 8), (2, 4, 4))]

    def bind_state(self, conv, rec):
        self.state_pools = (conv, rec)

    def kv_shapes(self):
        return [((1, 4), (1, 4))]

    def bind_kv_cache(self, *a, **k):
        self.kv_call = (a, k)

    def token_state_shapes(self):
        return []

    def aux_kv_shapes(self):
        return []

    def bind_aux_kv(self, caches):
        pass

    def parameters(self):
        return iter(())

    def _sp_on(self):
        return False

    def mtp_kv_takes(self, q, p):
        return q >= 64

    def forward_decode(
        self,
        input_ids,
        positions,
        block_table,
        context_lens,
        slot_mapping,
        temperature,
        top_p,
        top_k,
        min_p,
        noise,
        board,
        read_slot,
        write_slot,
        bitmask=None,
        penalties=None,
        swa_table=None,
        swa_first=None,
        state_slot=None,
        ngram_ids=None,
    ):
        raise AssertionError("replaced by a recorder")

    def forward_prefill(
        self,
        input_ids,
        positions,
        block_table,
        slot_mapping,
        last_index,
        temperature,
        top_p,
        top_k,
        min_p,
        noise,
        board,
        write_slot,
        bitmask=None,
        penalties=None,
        plp_targets=None,
        swa_table=None,
        swa_first=None,
        state_slot=None,
        ngram_ids=None,
    ):
        raise AssertionError("replaced by a recorder")

    def forward_extend(
        self,
        input_ids,
        positions,
        block_table,
        slot_mapping,
        temperature,
        top_p,
        top_k,
        min_p,
        noise,
        u_accept,
        draft,
        swa_table=None,
        swa_first=None,
        state_slot=None,
        ngram_ids=None,
    ):
        raise AssertionError("replaced by a recorder")

    def forward_mtp_k(
        self,
        input_ids,
        positions,
        block_table,
        slot_mapping,
        hsrc,
        hidx,
        last_index,
        src_norm,
        pos_rest=None,
        slot_rest=None,
        swa_table=None,
        swa_first=None,
        swa_rest=None,
        swa_first_rest=None,
        sp_onehot=None,
    ):
        B = input_ids.shape[0]
        k = 1 if pos_rest is None else 1 + pos_rest.shape[1]
        return torch.zeros(B, k), torch.zeros(B, H)

    def forward_mtp_kv(self, input_ids, positions, block_table, slot_mapping, hsrc, hidx, src_norm, sp_onehot=None):
        return torch.zeros(1)


def _recorders(log, hooks=None):
    """Recorders for the whole-call graphs. hooks: {"prefill": f(args), "verify": f(args) -> the verify output}."""
    hooks = hooks or {}

    def decode(*a):
        log.append(("decode", a[0].shape[0]))
        return torch.zeros(a[0].shape[0], COLS), torch.zeros(a[0].shape[0], H)

    def prefill(*a):
        log.append(("prefill", a[0].shape[0]))
        if "prefill" in hooks:
            hooks["prefill"](a)
        return torch.zeros(1, COLS), torch.zeros(a[0].shape[0], H)

    def extend(*a):
        B, Q = a[0].shape
        log.append(("verify", B))
        out = hooks["verify"](a) if "verify" in hooks else torch.zeros(B * Q, VERIFY_COLS)
        return out, torch.zeros(B * Q, H)

    return decode, prefill, extend


def build(preset: str, monkeypatch, *extra, hooks=None, model=None):
    ecfg = cli.engine_config(["--model", "m", "--preset", preset, "--device", "cpu", "--tp", "1", *extra])
    log: list = []
    monkeypatch.setattr(mr, "_piecewise", lambda *a, **k: _recorders(log, hooks))
    runner = mr.ModelRunner(model or StubModel(), types.SimpleNamespace(), ecfg, 8, torch.device("cpu"))
    return runner, ecfg, log


def keys_of(runner):
    return set(runner.compile_seconds)


def expected(c):
    """The graph keys an engine's warmup builds, from its configuration alone: the plain decode at the plain buckets and
    the page ladder (a build without speculation, or one whose speculation turns off), the verify family at the
    speculative buckets and ladder, the prefill chunks, and the MTP passes over them when the build speculates."""
    spec = c.spec_method == "mtp"
    Q, k = 1 + c.spec_k, c.spec_k
    dec, pb = c.resolved_decode_batch_buckets(), c.resolved_page_buckets()
    sp = tuple(sorted(c.spec_page_buckets or pb))
    plain_b = [b for b in dec if not c.plain_bucket_min or b >= c.plain_bucket_min]
    spec_b = [b for b in dec if not c.spec_bucket_max or b <= c.spec_bucket_max] if spec else []
    out = set()
    if not spec or (c.spec_max_batch and c.plain_decode):
        out |= {("decode", B, P) for B in plain_b for P in pb}
    for B in spec_b:
        for P in sp:
            out |= {
                ("verify", B, Q, P),
                ("spec_prep", B, Q, P),
                ("spec_post", B, Q),
                ("spec_host_init", B),
                ("spec_ckpt", B, Q),
                ("mtp_board", B, Q, P, B * Q, k),
            }
    fill = c.mtp_fill_rows
    for C in c.resolved_prefill_token_buckets():
        for P in prefill_pages(c.resolved_prefill_page_buckets(), c.prefill_page_min_rows, C):
            out.add(("prefill", C, P))
            if not spec:
                continue
            Pm = P if not c.spec_page_buckets else min(x for x in sp if x >= P)
            q = C if not fill or fill >= C else fill
            out |= {("mtp", 1, q, Pm, C, k), ("mtp_prefill_ids", 1, q), ("mtp_post", 1, Q), ("spec_init", 1)}
            if c.mtp_kv_only and c.mtp_chunk_q and q >= 64:
                out.add(("mtp_kv", 1, q, Pm, C))
    out |= {("copy", n) for n in (4, 8, 16, 32)}  # the checkpoint copies
    return out


# The stub is GLM-5.3-Flash's runner (a recurrent model with state checkpoints), so it takes GLM-5.3-Flash's builds; a
# family's build (FAMILY_BUILDS) serves another model, with its own graphs (GLM-5.3's takes no checkpoints at all).
FLASH_BUILDS = sorted(set(cli.PRESETS) - {b for bs in cli.FAMILY_BUILDS.values() for b in bs})


@pytest.mark.parametrize("build_name", FLASH_BUILDS)
def test_the_warmup_requests_exactly_the_graphs_the_families_name(monkeypatch, build_name):
    runner, ecfg, _ = build(build_name, monkeypatch)
    runner.warmup()
    got, want = keys_of(runner), expected(ecfg)
    assert {k[0] for k in want} >= {"prefill", "verify" if ecfg.spec_method else "decode"}  # not an empty comparison
    copies = {k for k in got if k[0] == "copy"}
    got -= copies
    want = {k for k in want if k[0] != "copy"}
    assert got - want == set(), sorted(got - want)[:6]
    assert want - got == set(), sorted(want - got)[:6]
    assert copies, "the checkpoint copies are warmed"


def test_the_latency_build_warms_every_decode_bucket_as_a_verify_and_no_plain_decode(monkeypatch):
    """Literal counts, from the build's own numbers: decode buckets 1 2 4 6 8, every one a verify (spec_bucket_max 8), pages
    1024 2048 4096 for every family, and no plain decode graph (plain_decode False)."""
    runner, _, _ = build("latency", monkeypatch)
    assert runner.plain_buckets == () and runner.spec_buckets == (1, 2, 4, 6, 8)
    runner.warmup()
    keys = keys_of(runner)
    assert not [k for k in keys if k[0] == "decode"], "a plain decode graph in a build that has none"
    assert {k[1:] for k in keys if k[0] == "verify"} == {(B, 3, P) for B in (1, 2, 4, 6, 8) for P in (1024, 2048, 4096)}
    assert {k for k in keys if k[0] == "spec_post"} == {("spec_post", B, 3) for B in (1, 2, 4, 6, 8)}
    with pytest.raises(RuntimeError, match="no plain decode buckets"):
        mr.pick_family(1, runner.plain_buckets, "plain decode")


def test_the_state_pool_has_the_rows_of_the_build(monkeypatch):
    runner, ecfg, _ = build("latency", monkeypatch)
    assert runner.state.rows == mr.state_pool_rows(ecfg) == 34 and not runner.state.mixed_seats


@pytest.mark.parametrize(("build_name", "buckets"), [("balanced", (8, 16, 24)), ("throughput", (16, 24))])
def test_a_build_without_speculation_builds_none_of_it(monkeypatch, build_name, buckets):
    runner, ecfg, _ = build(build_name, monkeypatch)
    assert not runner.spec_async and runner._spec_fns == {} and runner._mtp is None and runner.async_ckpt_t == 0
    assert runner.plain_buckets == runner.spec_buckets == runner.decode_buckets == buckets
    assert runner.spec_page_buckets == tuple(sorted(runner.page_buckets)) and not runner.spec_page_set
    assert runner.mtp_q_buckets == () and runner.state.rows == mr.state_pool_rows(ecfg) == 50
    runner.warmup()
    keys = keys_of(runner)
    assert {k[1:] for k in keys if k[0] == "decode"} == {(B, P) for B in buckets for P in (1024, 3072, 4096)}
    assert not [k for k in keys if k[0] in ("verify", "mtp", "mtp_board", "spec_prep")]


class MtpRecordingModel(StubModel):
    def __init__(self):
        super().__init__()
        self.mtp_calls = []
        self.kv_calls = []

    def forward_mtp_kv(self, input_ids, positions, block_table, slot_mapping, hsrc, hidx, src_norm, sp_onehot=None):
        self.kv_calls.append({"ids": input_ids.clone(), "pos": positions.clone(), "hidx": hidx.clone()})
        return super().forward_mtp_kv(input_ids, positions, block_table, slot_mapping, hsrc, hidx, src_norm, sp_onehot)

    def forward_mtp_k(
        self, input_ids, positions, block_table, slot_mapping, hsrc, hidx, last_index, src_norm, *rest, **kw
    ):
        self.mtp_calls.append(
            {
                "ids": input_ids.clone(),
                "pos": positions.clone(),
                "slot": slot_mapping.clone(),
                "last": last_index.clone(),
                "hidx": hidx.clone(),
            }
        )
        return super().forward_mtp_k(
            input_ids, positions, block_table, slot_mapping, hsrc, hidx, last_index, src_norm, *rest, **kw
        )


def test_a_blind_step_runs_the_real_board_graphs_with_the_arguments_the_device_semantics_need(monkeypatch):
    """Prefill a request, start its board (spec_init, the MTP pass over the chunk), verify blind twice. The board graphs
    (engine/spec_async.py) run for real on the CPU between recorder graphs, so what the verify is handed (ids, positions, KV
    slots, state rows) is what spec_prep builds from the board, and the board after spec_post and the MTP pass is the next
    verify's input: accepted count, newest token, positions, the state row of the last accepted position."""
    from trnrt.engine.request import Request, SamplingParams
    from trnrt.engine.scheduler import BLIND, ScheduledSeq

    verify_args = []

    def prefill_hook(a):  # the prefill graph samples token 77 into the board at its write slot
        a[10].index_put_((a[11],), torch.tensor([77.0]))

    def verify_hook(
        a,
    ):  # the verify's output: row j of every sequence has y = 1000 + j, replacement 2000 + j; the first draft is accepted
        verify_args.append([x.clone() if isinstance(x, torch.Tensor) else x for x in a])
        B, Q = a[0].shape
        out = torch.zeros(B * Q, VERIFY_COLS)
        for j in range(Q):
            out[j::Q, 0] = 1000 + j
            out[j::Q, 2] = 2000 + j
        out[0::Q, 1] = 1.0
        return out

    model = MtpRecordingModel()
    runner, ecfg, _ = build("latency", monkeypatch, hooks={"prefill": prefill_hook, "verify": verify_hook}, model=model)
    ps, Q, k = ecfg.page_size, 3, 2
    req = Request("r", list(range(100, 110)), SamplingParams(max_new_tokens=8))
    req.pages = [3]
    seq = ScheduledSeq(req, 0, 10, True)
    runner.prefill(seq)
    runner.spec_after_prefill([seq], runner.last_hidden)
    slot = runner.slot(req)
    rows = runner.state.rows_of(req)
    assert rows == [1, 2, 3] and runner.state.row(req) == 1
    board = runner.spec_board[slot].tolist()
    assert board == [77.0, 0.0, 0.0, 0.0, 10.0, 1.0, 1.0, 0.0, 0.0], board  # T, acc, base, cur, nd, drafts
    assert req.spec_ready and model.mtp_calls[-1]["last"].tolist() == [9]  # the pass over the chunk reads its last row
    first = model.mtp_calls[
        -1
    ]  # the pass over the chunk: positions 0 .. 9 take the token after them, the last the sampled one
    assert first["ids"][0, :10].tolist() == [*range(101, 110), 77] and first["pos"][0, :10].tolist() == list(range(10))

    def step(start):
        s = ScheduledSeq(req, start, Q, True, [BLIND] * k)
        out, res = runner.verify_async([s], Q)
        runner.mtp_async()
        return out.cpu(), res.cpu()

    step(10)
    ids, pos, table, slots = verify_args[0][:4]
    assert ids.tolist() == [[77, 0, 0]] and pos.tolist() == [[10, 11, 12]]
    assert slots.tolist() == [[3 * ps + 10, 3 * ps + 11, 3 * ps + 12]] and table[0, 0] == 3
    assert verify_args[0][-1].tolist() == [
        [1, 1, 2, 3]
    ]  # state_slot: the row to read, then the rows that receive each position's state
    # spec_post: one draft accepted -> tokens [the accepted draft, the replacement 2001], acc 1, newest at 10 + 1 + 1, state row rows[1]
    assert runner.spec_board[slot].tolist() == [0.0, 2001.0, 0.0, 1.0, 12.0, 2.0, 1.0, 0.0, 0.0]
    mp = model.mtp_calls[-1]  # the decode-side MTP pass: over the verified positions, its last index the accepted count
    assert mp["ids"].tolist() == [[0, 2001, 0]] and mp["pos"].tolist() == [[10, 11, 12]] and mp["last"].tolist() == [1]
    assert mp["slot"].tolist() == [[3 * ps + 10, 3 * ps + 11, 3 * ps + 12]]
    step(12)  # the host's start bound may be past the device's base: the board decides
    ids, pos, _, slots = verify_args[1][:4]
    assert ids.tolist() == [[2001, 0, 0]] and pos.tolist() == [[12, 13, 14]]
    assert slots.tolist() == [[3 * ps + 12, 3 * ps + 13, 3 * ps + 14]] and verify_args[1][-1].tolist() == [[2, 1, 2, 3]]
    assert runner.spec_board[slot].tolist()[3:6] == [1.0, 14.0, 2.0]


def test_a_blind_verify_of_three_requests_one_of_them_cold(monkeypatch):
    """Two requests with a board row from their prefill and one the host starts (its newest token a prompt token: spec_host_init,
    a draftless verify): the call is padded to bucket 4, every sequence reads its own rows of the board and its own hidden rows."""
    from trnrt.engine.request import Request, SamplingParams
    from trnrt.engine.scheduler import BLIND, ScheduledSeq

    seen = {}
    token = iter([61.0, 62.0])

    def prefill_hook(a):
        a[10].index_put_((a[11],), torch.tensor([next(token)]))

    def verify_hook(a):
        seen["args"] = [x.clone() if isinstance(x, torch.Tensor) else x for x in a]
        B, Q = a[0].shape
        return torch.zeros(B * Q, VERIFY_COLS)

    model = MtpRecordingModel()
    runner, ecfg, _ = build("latency", monkeypatch, hooks={"prefill": prefill_hook, "verify": verify_hook}, model=model)
    ps, Q, k = ecfg.page_size, 3, 2
    reqs = []
    for i, (n, page) in enumerate(((10, 3), (6, 4), (5, 5))):
        r = Request(f"r{i}", list(range(100 * (i + 1), 100 * (i + 1) + n)), SamplingParams(max_new_tokens=8))
        r.pages = [page]
        reqs.append(r)
    for r in reqs[:2]:  # prefilled, board started
        sq = ScheduledSeq(r, 0, r.num_tokens, True)
        runner.prefill(sq)
        runner.spec_after_prefill([sq], runner.last_hidden)
    cold = reqs[2]
    assert not cold.spec_ready
    seqs = [ScheduledSeq(r, r.num_tokens, Q, True, [BLIND] * k) for r in reqs[:2]]
    seqs.append(ScheduledSeq(cold, 4, Q, True, [BLIND] * k))  # its newest token, token_ids[4], is a prompt token
    runner.verify_async(seqs, Q)
    runner.mtp_async()
    ids, pos, table, slots = seen["args"][:4]
    assert ids.shape == (4, Q) and table.shape[0] == 4, "padded to the bucket of 4 rows"
    assert ids[:3].tolist() == [[61, 0, 0], [62, 0, 0], [304, 0, 0]]
    assert pos[:3].tolist() == [[10, 11, 12], [6, 7, 8], [4, 5, 6]]
    assert slots[:3].tolist() == [
        [3 * ps + 10 + j for j in range(3)],
        [4 * ps + 6 + j for j in range(3)],
        [5 * ps + 4 + j for j in range(3)],
    ]
    assert [t[0].item() for t in table[:3]] == [3, 4, 5] and table[3, 0] == 0, "the padding row reads the null page"
    assert cold.spec_ready
    board = [runner.spec_board[runner.slot(r)].tolist() for r in reqs]
    assert [b[6] for b in board] == [1.0, 1.0, 1.0], "the MTP pass after the verify wrote drafts for all three"
    mp = model.mtp_calls[-1]
    assert mp["hidx"][:3].tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]], (
        "each sequence reads its own rows of the verify's hidden states"
    )
    assert mp["hidx"][3].tolist() == [0, 0, 0], "the padding row reads the first row"
    assert mp["last"][:3].tolist() == [0, 0, 0] and mp["pos"][:3].tolist() == [[10, 11, 12], [6, 7, 8], [4, 5, 6]]


def test_a_long_chunk_fills_the_mtp_layers_kv_in_windows_and_only_the_last_carries_the_sampled_token(monkeypatch):
    """A final prefill chunk of 2,500 rows in a 4,096-row call, with mtp_fill_rows 1,024: two KV-only windows over the
    chunk's rows 0 .. 2047, then the full pass over the last 452 rows, whose last id is the token the prefill sampled, read
    from the token board. Every window is the same 1,024 rows wide (the graph warmup built) and reads the one hidden stash."""
    from trnrt.engine.request import Request, SamplingParams
    from trnrt.engine.scheduler import ScheduledSeq

    def prefill_hook(a):
        a[10].index_put_((a[11],), torch.tensor([77.0]))

    model = MtpRecordingModel()
    runner, ecfg, _ = build("latency", monkeypatch, hooks={"prefill": prefill_hook}, model=model)
    assert runner.after_prefill_rows == 1024 and runner._mtp_kv is not None
    n = 2500
    req = Request("r", [(7 * i) % 997 + 10 for i in range(n)], SamplingParams(max_new_tokens=4))
    req.pages = list(range(3, 3 + -(-n // ecfg.page_size) + 1))
    seq = ScheduledSeq(req, 0, n, True)
    runner.prefill(seq)
    runner.spec_after_prefill([seq], runner.last_hidden)
    assert [c["hidx"][0].tolist() for c in model.kv_calls] == [list(range(1024)), list(range(1024, 2048))]
    assert [c["pos"][0, 0].item() for c in model.kv_calls] == [0, 1024]
    assert [c["ids"][0, :3].tolist() for c in model.kv_calls] == [req.token_ids[1:4], req.token_ids[1025:1028]]
    (full,) = model.mtp_calls
    assert full["ids"].shape == (1, 1024) and full["last"].tolist() == [n - 2048 - 1]
    assert full["ids"][0, n - 2048 - 1].item() == 77 and full["pos"][0, 0].item() == 2048
    assert full["hidx"][0, : n - 2048].tolist() == list(range(2048, n))
    assert full["ids"][0, : n - 2048 - 1].tolist() == req.token_ids[2049:n]
