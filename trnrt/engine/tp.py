"""Tensor-parallel process group.

One process per rank; rank 0 runs the scheduler and the API, ranks > 0 replay every graph
call rank 0 makes (ModelRunner.serve), so all ranks execute identical graphs on identical
inputs and meet at the same in-graph collectives. Host-side coordination is gloo; rank 0's
calls reach the other ranks through a shared-memory channel (ShmChannel below; TRNRT_TP_SHM=0
sends them over gloo instead).

On Neuron each rank sees exactly one NeuronCore (NEURON_RT_VISIBLE_CORES) and all ranks
share one CCOM bootstrap endpoint (NEURON_RT_ROOT_COMM_ID). The CCOM port is the gloo port + 1 so the two
never collide (libtorch_neuronx_lite defaults the CCOM root to MASTER_PORT otherwise).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import errno
import logging
import os
import socket
import sys
import threading
import time
from typing import Any

import torch.distributed as dist

from ..log import configure as configure_logging

logger = logging.getLogger(__name__)

# Ranks > 0 wait in a broadcast while rank 0 compiles a new bucket, which can take tens of
# minutes for a large model; the default 30-minute gloo timeout would kill a healthy job.
TIMEOUT = dt.timedelta(hours=4)


def port_free(p: int) -> bool:
    """Whether p can be bound on EVERY local address, as rank 0's TCPStore binds it (it listens on
    all interfaces). Free on 127.0.0.1 is not enough: gloo's own listeners sit on the host's
    address, and a long-lived process collects them (a test session held two dozen gloo listeners
    on the host's address, free_port probing 127.0.0.1 returned one of them, and rank 0's TCPStore
    bind failed)."""
    # every interface (S104), as rank 0's TCPStore binds
    families = [(socket.AF_INET, "0.0.0.0")] + ([(socket.AF_INET6, "::")] if socket.has_ipv6 else [])  # noqa: S104
    for fam, host in families:
        try:
            with socket.socket(fam) as s:
                s.bind((host, p))
        except OSError as e:
            if fam == socket.AF_INET6 and e.errno in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL):  # no IPv6 here
                continue
            return False
    return True


# Ports of a multi-rank job on a Neuron device: p (rank 0's TCPStore, held for the job's life) and p + 1 (the runtime's
# collectives root, NEURON_RT_ROOT_COMM_ID, bound only while a graph's collectives load). Picked by bind(0), both fell
# in the kernel's ephemeral range (32768-60999 on a trn2), and p + 1 is free between loads: an engine's graph
# first-load found its root port taken ("Failed to bind(127.0.0.1<port>), error: Address already in use", and a rank
# reached a foreign listener there) while another engine on the host was tearing down. So
# a device job takes its pair from a band of its own: PORT_BAND ports per first logical core, below the ephemeral
# range, where neither a bind(0) nor another core base's job can land.
PORT_BAND0 = 21000
PORT_BAND = 20


def port_band(core_base: int) -> range:
    """The ports a job whose first logical core is core_base may use: PORT_BAND of them, disjoint across core bases."""
    lo = PORT_BAND0 + core_base * PORT_BAND
    return range(lo, lo + PORT_BAND)


def free_port(core_base: int | None = None) -> int:
    """A port p such that p and p + 1 were both free on every local address a moment ago. With core_base (a device job:
    rank r runs on logical core core_base + r), the pair comes from port_band(core_base), and none free there is an
    error rather than a fall back into the ephemeral range. Without (CPU runs, tests), any pair bind(0) offers."""
    if core_base is not None:
        b = port_band(core_base)
        for p in range(b.start, b.stop - 1, 2):
            if port_free(p) and port_free(p + 1):
                return p
        raise RuntimeError(
            f"no free port pair in core base {core_base}'s band {b.start}-{b.stop - 1}: another job on "
            f"the same cores, or its sockets still in TIME_WAIT"
        )
    for _ in range(50):
        with socket.socket() as a:
            a.bind(("0.0.0.0", 0))  # noqa: S104  # every interface, as rank 0's TCPStore will
            p = a.getsockname()[1]
        if port_free(p) and port_free(p + 1):
            return p
    raise RuntimeError("no free port pair")


# Process state init_rank / neuron_env change in the calling process, which rank 0 (the engine's
# own process: a server, a test session) restores on LLMEngine.close.
_ENV_KEYS = ("MASTER_ADDR", "MASTER_PORT", "NEURON_RT_VISIBLE_CORES", "NEURON_RT_ROOT_COMM_ID")


def process_state() -> dict:
    import torch

    return {
        "env": {k: os.environ.get(k) for k in _ENV_KEYS},
        "threads": torch.get_num_threads(),
        "affinity": os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None,
    }


def restore_process_state(saved: dict) -> None:
    import torch

    for k, v in saved["env"].items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    torch.set_num_threads(saved["threads"])
    # numa_pin's, on rank 0
    if saved.get("affinity") is not None and os.sched_getaffinity(0) != saved["affinity"]:  # type: ignore[attr-defined, unused-ignore]  # Linux-only: mypy elsewhere has no os.sched_*affinity
        os.sched_setaffinity(0, saved["affinity"])  # type: ignore[attr-defined, unused-ignore]  # Linux-only: mypy elsewhere has no os.sched_*affinity


# NUMA pinning (host side only: no graph reads it): each device rank runs on the CPUs of its NeuronCore's NUMA node,
# intersected with the CPUs it was launched on, so a launcher's CPU set (taskset, a cgroup) still bounds it; an empty
# intersection, or no device for the core, leaves the rank as launched. The mapping is the driver's, from
# `neuron-ls --json-output` (each device's neuron_device, nc_count at its logical_neuroncore_config, cpu_affinity):
# the PCI order is not the device order (on a trn2.48xlarge device 0 is 0000:cc:00.0, node 1; devices 0-3 and 12-15
# are node 1 (CPUs 48-95, 144-191) and 4-11 node 0 (0-47, 96-143)).
def parse_cpulist(s: str) -> set[int]:
    """A kernel CPU list ("0-47,96-143") as a set."""
    out: set[int] = set()
    for part in s.split(","):
        if part.strip():
            a, _, b = part.strip().partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


def fmt_cpus(cpus) -> str:
    """A CPU set as a kernel CPU list ("0-47,96-143"), parse_cpulist's inverse."""
    s, out, i = sorted(cpus), [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(str(s[i]) if i == j else f"{s[i]}-{s[j]}")
        i = j + 1
    return ",".join(out)


def ls_records(out: str) -> list[dict]:
    """neuron-ls's JSON as one dict per Neuron device: the `--json-output` form (a list of device records), or a
    top-level object holding exactly one list of device records (dicts with neuron_device), the form announced for
    `--output-format json` ("top-level fields for information that applies to more than one device"; its layout is
    unverified here). Anything else is a ValueError, never a guess."""
    import json

    d = json.loads(out)
    if isinstance(d, list):
        if d and all(isinstance(x, dict) and "neuron_device" in x for x in d):
            return d
        raise ValueError(f"neuron-ls JSON: a list of {len(d)} entries, not a device list")
    if isinstance(d, dict):
        lists = [
            v
            for v in d.values()
            if isinstance(v, list) and v and all(isinstance(x, dict) and "neuron_device" in x for x in v)
        ]
        if len(lists) == 1:
            return lists[0]
        raise ValueError(f"neuron-ls JSON: no single device list among its top-level keys {sorted(d)[:8]}")
    raise ValueError(f"neuron-ls JSON: a {type(d).__name__}, not a device list")


def neuron_devices() -> list[dict]:
    """neuron-ls's device records: `--json-output`, else `--output-format json` (announced to replace -j /
    --json-output in a later Neuron SDK), also when the first exits 0 with output ls_records cannot read (a deprecated
    flag's notice, another layout). Raises when neither gives a device list."""
    import shutil
    import subprocess

    exe = shutil.which("neuron-ls") or "/opt/aws/neuron/bin/neuron-ls"
    errs = []
    for flags in (["--json-output"], ["--output-format", "json"]):
        try:
            r = subprocess.run([exe, *flags], capture_output=True, text=True, timeout=60, check=True)
        except subprocess.CalledProcessError as e:
            errs.append(f"{' '.join(flags)}: exit {e.returncode} ({(e.stderr or '').strip()[:120]})")
            continue
        try:
            return ls_records(r.stdout)
        except ValueError as e:  # json.JSONDecodeError is one
            errs.append(f"{' '.join(flags)}: {e}")
    raise RuntimeError("neuron-ls gave no device JSON: " + "; ".join(errs))


def numa_cpus(core: int, devices: list[dict], lnc: int | None = None) -> set[int] | None:
    """The CPUs local to the device holding logical NeuronCore `core` at logical config `lnc` (default: the one
    neuron-ls reports), or None if no device holds it. A record it cannot read (a field missing, null, not a number, a
    zero core count) is a ValueError, which its callers take as a failed device listing."""
    for d in devices:
        try:
            ls_lnc = int(d.get("logical_neuroncore_config") or 1)
            per_device = int(d["nc_count"]) * ls_lnc // (lnc or ls_lnc)
            if int(d["neuron_device"]) == core // per_device:
                return parse_cpulist(d["cpu_affinity"])
        except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:
            raise ValueError(f"neuron-ls device record {str(d)[:200]} cannot be read ({type(e).__name__}: {e})") from e
    return None


def pin_mask(core: int, devices: list[dict], launched, lnc: int | None = None) -> set[int] | None:
    """numa_cpus(core) & launched, or None when that is empty or no device holds the core."""
    return (numa_cpus(core, devices, lnc) or set()) & set(launched) or None


# What numa_pin saw (core base, devices, launch mask, LNC), for rank_threads: which of the engine's ranks share this
# rank's CPUs. None when the device listing failed (every rank then runs as launched).
_PIN: dict | None = None
# TRNRT_NUMA_PIN_OPTIONAL=1: a device listing that fails leaves the ranks unpinned with a warning instead of failing the
# start, and the start check (engine/start_checks.py) lets an engine start with ranks it cannot pin.
PIN_OPTIONAL = "TRNRT_NUMA_PIN_OPTIONAL"


class NumaPinError(RuntimeError):
    """The device listing failed, so a rank cannot be pinned to its node: the engine's start fails (unless
    TRNRT_NUMA_PIN_OPTIONAL=1)."""


def pin_count(core_base: int, world: int, devices: list[dict], launched, lnc: int | None = None) -> int:
    """How many of an engine's `world` ranks from logical core `core_base` have a pin mask (pin_mask is not None)."""
    return sum(pin_mask(core_base + r, devices, launched, lnc) is not None for r in range(world))


def numa_pin(rank: int, core_base: int, devices: list[dict] | None = None, world: int | None = None) -> set[int] | None:
    """Pin the calling thread, and so every thread it starts after, to pin_mask of logical core core_base + rank
    (the runtime's NEURON_LOGICAL_NC_CONFIG when set, else neuron-ls's). Returns the mask, or None.

    A failed device listing (neuron-ls missing, failing, or JSON it cannot read; or a NEURON_LOGICAL_NC_CONFIG that is
    not a number) raises NumaPinError, so the engine's start fails: it used to leave every rank unpinned with one warning each, which is easy to miss and costs host time
    on every step. TRNRT_NUMA_PIN_OPTIONAL=1 runs unpinned instead, with a warning. A rank whose node has no CPU in the
    launch mask still runs as launched (a launcher's CPU set bounds the pin by design), with a warning. `world` (rank 0
    passes the engine's tp): also log the engine's NUMA-PIN line, how many of its ranks pin."""
    import subprocess

    global _PIN  # noqa: PLW0603  # what the last pin saw, process-wide state that rank_threads reads (tests reset it)
    _PIN = None
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    launched = os.sched_getaffinity(0)  # type: ignore[attr-defined, unused-ignore]  # Linux-only: mypy elsewhere has no os.sched_*affinity
    try:
        if lnc and not lnc.strip().isdigit():
            raise ValueError(f"NEURON_LOGICAL_NC_CONFIG={lnc!r} is not a logical core count")
        lnc_i = int(lnc) if lnc else None
        devs = neuron_devices() if devices is None else devices
        mask = pin_mask(core_base + rank, devs, launched, lnc_i)
        n = pin_count(core_base, world, devs, launched, lnc_i) if world else 0  # every record of the engine's ranks
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as e:
        why = f"{type(e).__name__}: {e}"
        if os.environ.get(PIN_OPTIONAL) != "1":
            raise NumaPinError(
                f"rank {rank} cannot be pinned to its NeuronCore's NUMA node: the device listing failed ({why}). Fix "
                f"neuron-ls, or set {PIN_OPTIONAL}=1 to run unpinned"
            ) from e
        logger.warning("NUMA pin: rank %s NOT PINNED (%s); running as launched under %s=1", rank, why, PIN_OPTIONAL)
        if world:
            logger.warning("NUMA-PIN: off, 0/%s ranks pinned (%s; %s=1)", world, why, PIN_OPTIONAL)
        return None
    _PIN = {"core_base": core_base, "devices": devs, "launched": set(launched), "lnc": lnc_i}
    if world:
        if n == world:
            logger.info("NUMA-PIN: on, %s/%s ranks pinned", n, world)
        else:
            logger.warning(
                "NUMA-PIN: %s, %s/%s ranks pinned; %s as launched (no CPU of their node in the launch mask %s)",
                "partial" if n else "as launched",
                n,
                world,
                world - n,
                fmt_cpus(launched),
            )
    if mask is None:
        logger.warning(
            "NUMA pin: rank %s not pinned (no CPU of core %s's node in the launch mask)", rank, core_base + rank
        )
        return None
    os.sched_setaffinity(0, mask)  # type: ignore[attr-defined, unused-ignore]  # Linux-only: mypy elsewhere has no os.sched_*affinity
    return mask


def neuron_env(rank: int, port: int, core_base: int, world: int | None = None) -> None:
    """Must run before libtorch_neuronx_lite is imported in this process. `world`: rank 0 passes the engine's tp, for
    numa_pin's NUMA-PIN line."""
    from .. import platform

    platform.pin_nki_launch_path()  # LNL's old nki_kernel_wrapper operator, before this process imports LNL
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core_base + rank)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{port + 1}"
    numa_pin(rank, core_base, world=world)


def rank_threads(world: int) -> int:
    """Intra-op threads for this rank: the CPUs it may run on (its affinity, after numa_pin) split over the engine's
    ranks that run on those same CPUs (numa_pin's masks for every rank; all `world` ranks when nothing was pinned).
    os.cpu_count() ignores taskset, cgroups and the pin: a tp=32 engine launched on 80 of a host's 192 CPUs got 6 threads
    a rank, 192 threads on 80 CPUs, and its start ran ~13x slower than with 2 (measured). Launched on every CPU and
    unpinned, this is cpu_count() // world."""
    mine = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count() or 1))
    sharers = world
    if _PIN is not None:
        p = _PIN
        sharers = sum(
            1
            for r in range(world)
            if (pin_mask(p["core_base"] + r, p["devices"], p["launched"], p["lnc"]) or p["launched"]) == mine
        )
        sharers = sharers or world  # the affinity moved since numa_pin: no rank's mask is it, so assume all
    return max(1, len(mine) // sharers)


def init_rank(rank: int, world: int, port: int) -> None:
    # Each rank's torch would otherwise start one intra-op thread per CPU: measured load
    # average 364 on a 128-vCPU host with 8 ranks loading weights.
    import torch
    from torch.distributed import distributed_c10d as c10d

    torch.set_num_threads(rank_threads(world))
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    # torch 2.11 init_process_group names the default group from _world.group_count BEFORE its
    # rendezvous, so a rendezvous that raises leaves the count at 1 with no group to destroy. The
    # next init in this process then names its group "1" while fresh ranks name theirs "0", and
    # gloo's full mesh waits for keys under the other prefix until TIMEOUT: measured, the ranks of a
    # later test engine all in _new_process_group_helper for 10+ minutes after an earlier engine's
    # rank 0 failed to bind its store. Put the count back so a failed init leaves the process as it
    # found it.
    count = c10d._world.group_count
    # c10d's own init_process_group, not the torch.distributed attribute: vllm_neuron (imported with
    # libtorch_neuronx_lite in some Neuron images) replaces that attribute for tcp://127.0.0.1 init methods
    # (vllm_neuron/vllm/patches/port_hold_patch.py), and its rank 0 may rebind to another port that only a patched
    # rank finds. A process that imported it before starting an engine had a patched rank 0 and unpatched workers,
    # and the gloo mesh never formed (measured: a tp=2 CPU engine hung). The port here is chosen by this module.
    try:
        c10d.init_process_group(
            "gloo", rank=rank, world_size=world, init_method=f"tcp://127.0.0.1:{port}", timeout=TIMEOUT
        )
    except BaseException:
        if not dist.is_initialized():
            c10d._world.group_count = count
        raise


def attention_group(world: int, attn_tp: int):
    """This rank's attention group (models/decoder.py DecoderForCausalLM: attention TP): ranks
    g * attn_tp .. (g + 1) * attn_tp - 1 for g = rank // attn_tp, consecutive so that a group spans
    as few chips as possible (an all-reduce within one chip is several times cheaper than one
    across chips). None when no subgroup is needed (attn_tp 1 runs no attention
    collective, attn_tp == world uses the world group). dist.new_group is collective over the
    world, so EVERY rank must call this, with the same arguments, at the same point."""
    if attn_tp in (1, world):
        return None
    if world % attn_tp:
        raise ValueError(f"attention tp={attn_tp} does not divide tp={world}")
    rank, mine = dist.get_rank(), None
    for g in range(world // attn_tp):
        pg = dist.new_group(list(range(g * attn_tp, (g + 1) * attn_tp)))
        if g == rank // attn_tp:
            mine = pg
    return mine


# Rank 0's calls to the other ranks (host only: no graph or cache key reads any of this) go through a shared-memory
# channel unless TRNRT_TP_SHM=0 (rank 0's environment). Every rank of a tensor-parallel engine runs on this one host.
# dist.broadcast_object_list pickles a call, then runs two gloo collectives (its size, then its bytes) over TCP: about
# 3 ms per decode step at 1-4 rows (measured; flat in rows, so latency, not bytes), on the critical path while every
# rank's device idles. Rank 0 writes the pickled call and a sequence number into the segment; each worker polls the
# number (spinning, then backing off), copies the call and acknowledges it, and rank 0 overwrites the payload only once
# every worker has acknowledged the last one. A call larger than the segment goes through broadcast_object_list in its
# turn. The first call announces the segment's name over gloo, so the workers need no setting of their own; None (the
# shutdown) closes it. The segment is TRNRT_TP_SHM_BYTES (64 MiB) in /dev/shm, one per engine.
SHM = os.environ.get("TRNRT_TP_SHM", "1") != "0"
SHM_BYTES = int(os.environ.get("TRNRT_TP_SHM_BYTES", str(64 << 20)))
_SHM_HELLO = "__trnrt_tp_shm__"
# The open channel of this process ("ch"), and whether creating one failed in this engine ("failed": its calls then go
# over gloo, as with TRNRT_TP_SHM=0).
_CH: dict = {"ch": None, "failed": False}
# A waiting party asks whether its peer is still there about once a second once it has backed off to 1 ms sleeps.
_ALIVE_EVERY = 1000


class ShmChannel:
    """One writer (rank 0), world - 1 readers, on a multiprocessing.shared_memory segment: header [seq, length, mode,
    capacity], one acknowledged seq per rank, then the payload. mode 1: the payload holds the call; mode 2: the call
    follows by broadcast_object_list (too large for the segment). The capacity is the creator's request, written into
    the header: the OS may map more (macOS rounds a segment up to its 16 KiB page), and every party must agree."""

    HDR = 64

    def __init__(self, shm, world: int, rank: int, owner: bool, nbytes: int = 0):
        import numpy as np

        self.shm, self.world, self.rank, self.owner = shm, world, rank, owner
        # close() holds it while it unmaps the segment, and lagging() while it reads the acknowledgements from another
        # thread (engine._bounded_stop's log, as a late stop's own close may run): numpy views do not keep a mapping
        self._lock = threading.Lock()
        # numpy arrays over the segment, None once the channel is closed (close, drop_channel): a party still waiting
        # then fails instead of reading an unmapped segment
        self.ctl: Any = np.ndarray((4,), dtype=np.uint64, buffer=shm.buf, offset=0)
        self.acks: Any = np.ndarray((world,), dtype=np.uint64, buffer=shm.buf, offset=self.HDR)
        self.off = self.HDR + -(-8 * world // 64) * 64
        if owner:
            self.ctl[3] = max(0, nbytes - self.off)
        self.cap = int(self.ctl[3])
        # every party starts at 0: a fresh segment's first call is seq 1. A reader that took the segment's current seq
        # when it attached would skip a call written before it attached (the writer announces the segment, then
        # writes its first call at once) and never acknowledge it: the writer would wait on it forever.
        self.seen = 0

    @classmethod
    def create(cls, world: int, nbytes: int = 0) -> ShmChannel:
        from multiprocessing import shared_memory

        nbytes = nbytes or SHM_BYTES
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        if shm.buf is None:
            raise RuntimeError("a new shared-memory segment has no buffer")
        shm.buf[: cls.HDR + 8 * world] = bytes(cls.HDR + 8 * world)
        return cls(shm, world, 0, True, nbytes)

    @classmethod
    def attach(cls, name: str, world: int, rank: int) -> ShmChannel:
        from multiprocessing import resource_tracker, shared_memory

        # A reader never touches the resource tracker: the creator registers the segment and unlinks it. The engine's
        # ranks share the creator's tracker, whose registry holds a name ONCE, so a reader's register-then-unregister
        # (the usual fix for Python < 3.13 tracking every attach) dropped the creator's entry, every later unregister
        # raised KeyError in the tracker, and a killed rank 0 then leaked the segment. Python >= 3.13: track=False;
        # 3.12: register is a no-op during the open.
        try:
            shm = shared_memory.SharedMemory(name=name, track=False)
        except TypeError:
            real = resource_tracker.register
            resource_tracker.register = lambda *_a, **_k: None
            try:
                shm = shared_memory.SharedMemory(name=name)
            finally:
                resource_tracker.register = real
        return cls(shm, world, rank, False)

    @staticmethod
    def _wait(cond, gone=None) -> None:
        """Until cond(). Once the wait has backed off to 1 ms sleeps, gone() (a reader's: whether rank 0's process has
        exited) is asked about once a second, and raises when it answers yes: over gloo a worker's broadcast fails once
        rank 0's connection drops, and a worker left polling the segment of a dead rank 0 would hold its NeuronCore for
        good."""
        import time

        n = 0
        while not cond():
            n += 1
            if n > 2000:  # ~0.5 ms of spinning, then back off: idle workers do not hold a core each
                time.sleep(5e-5 if n < 20000 else 1e-3)
                if gone is not None and n >= 20000 and n % _ALIVE_EVERY == 0 and gone():
                    raise RuntimeError("tensor-parallel rank 0 exited: this rank stops")

    def _acked(self, seq: int) -> bool:
        """Whether every reader has acknowledged call `seq`. Raises once drop_channel closed the channel under a send
        still waiting (a rank had died): that send then fails instead of waiting forever."""
        acks = self.acks
        if acks is None:
            raise RuntimeError("the tensor-parallel channel was closed while rank 0 waited for the other ranks")
        return all(int(acks[r]) >= seq for r in range(1, self.world))

    def send(self, msg) -> None:
        import pickle

        seq = self.seen
        self._wait(lambda: self._acked(seq))
        data = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        big = len(data) > self.cap
        if not big:
            self.shm.buf[self.off : self.off + len(data)] = data
        self.ctl[1] = len(data)
        self.ctl[2] = 2 if big else 1
        self.seen = seq + 1
        self.ctl[0] = seq + 1  # last: a reader that sees it sees the payload, length and mode
        if big:
            dist.broadcast_object_list([msg], src=0)

    def recv(self):
        import pickle

        self._wait(lambda: int(self.ctl[0]) > self.seen, _parent_gone)
        self.seen += 1
        n, mode = int(self.ctl[1]), int(self.ctl[2])
        data = bytes(self.shm.buf[self.off : self.off + n]) if mode == 1 else None
        self.acks[self.rank] = self.seen
        if mode == 2:
            box = [None]
            dist.broadcast_object_list(box, src=0)
            return box[0]
        if data is None:
            raise RuntimeError(f"a shared-memory call in unknown mode {mode}")
        return pickle.loads(data)  # noqa: S301  # rank 0 of this engine wrote it, the trust of broadcast_object_list

    def lagging(self) -> list[int] | None:
        """The ranks whose acknowledged seq lags the last call written, or None once the channel is closed. Safe from a
        thread other than the one that closes it."""
        with self._lock:
            acks = self.acks
            return None if acks is None else [r for r in range(1, self.world) if int(acks[r]) < self.seen]

    def close(self) -> None:
        with self._lock:
            self.ctl = self.acks = None
            self.shm.close()
        if self.owner:
            self.shm.unlink()


def _parent_gone() -> bool:
    """In a spawned worker (multiprocessing.parent_process: rank 0, the engine's process): whether rank 0 has exited.
    False in a process with no parent process record (rank 0 itself, a test's reader threads)."""
    import multiprocessing

    p = multiprocessing.parent_process()
    return p is not None and not p.is_alive()


def unacked_ranks():
    """For a stuck stop (engine._bounded_stop's log): over the shared-memory channel, the ranks whose acknowledged seq
    lags the last call rank 0 wrote; over gloo (no channel open), a note that its broadcast gives no per-rank answer."""
    ch = _CH["ch"]
    if ch is None:
        return "unknown (gloo broadcast: no per-rank acknowledgement)"
    lag = ch.lagging()  # under the channel's lock: the stop's thread may be closing it right now
    return "unknown (the channel closed meanwhile)" if lag is None else lag


def send(msg) -> None:
    ch = _CH["ch"]
    if ch is None and SHM and not _CH["failed"] and msg is not None and dist.get_world_size() > 1:
        try:
            ch = ShmChannel.create(dist.get_world_size())
        except (OSError, ValueError) as e:  # no usable /dev/shm: nothing was announced yet, so the calls go over gloo
            _CH["failed"] = True
            logger.warning(
                "trnrt: no shared-memory channel for the tensor-parallel calls (%s: %s); they go "
                "over gloo, which is slower (TRNRT_TP_SHM=0 chooses gloo from the start)",
                type(e).__name__,
                e,
            )
        else:
            _CH["ch"] = ch
            dist.broadcast_object_list([(_SHM_HELLO, ch.shm.name)], src=0)
    if ch is None:
        dist.broadcast_object_list([msg], src=0)
        return
    ch.send(msg)
    if msg is None:
        ch._wait(lambda: ch._acked(ch.seen))  # every rank has read it
        ch.close()
        _CH["ch"] = None


def recv():
    ch = _CH["ch"]
    if ch is not None:
        msg = ch.recv()
        if msg is None:
            ch.close()
            _CH["ch"] = None
        return msg
    box = [None]
    dist.broadcast_object_list(box, src=0)
    msg = box[0]
    if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == _SHM_HELLO:
        _CH["ch"] = ShmChannel.attach(msg[1], dist.get_world_size(), dist.get_rank())
        return recv()
    return msg


def drop_channel() -> None:
    """Rank 0, when its engine stops: forget and unlink a channel the shutdown call did not close (an engine whose rank
    failed, or that failed to start), so that the next engine of this process opens its own. A send still waiting for
    a dead rank's acknowledgement then raises instead of waiting forever. A no-op after a normal close.

    The mapping is not closed here: that send's thread may be reading the header at this moment, and numpy views do
    not hold the buffer, so unmapping under it would crash the process. The mapping goes with the channel's last
    reference (that thread's, once its send has raised)."""
    ch, _CH["ch"], _CH["failed"] = _CH["ch"], None, False
    if ch is None:
        return
    ch.ctl = ch.acks = None
    with contextlib.suppress(OSError):  # already gone
        ch.shm.unlink()


# How often rank 0 looks at its workers while it waits for them to reach the process group (wait_joining).
JOIN_POLL_S = 0.1


def wait_joining(workers, ready) -> None:
    """Rank 0, before its own init_rank: wait until every worker has set its `ready` event (worker_main sets it just
    before it joins the process group), watching every worker's exit code at each poll meanwhile. A worker that exits
    first, before or after it set its event (its NUMA pin or its device environment failed, or it crashed), fails the
    start at once, naming it: rank 0 would otherwise wait in the rendezvous for a rank that never comes, until the
    process group's TIMEOUT (hours). A worker still not ready after TIMEOUT fails it too, naming the ranks pending.

    Not watched: a worker that dies after this returns (every worker ready) and before rank 0's rendezvous completes.
    Rank 0 waits for it in init_rank until TIMEOUT, as 0.2.0 did for any worker. workers[i] is rank i + 1."""
    deadline = time.monotonic() + TIMEOUT.total_seconds()
    while True:
        dead = [(r, w.exitcode) for r, w in enumerate(workers, 1) if w.exitcode is not None]
        if dead:
            gone = ", ".join(f"{r} (exit code {code})" for r, code in dead)
            raise RuntimeError(
                f"tensor-parallel rank(s) {gone} exited before joining the process group; the worker's error is logged "
                "above"
            )
        pending = [r for r, ev in enumerate(ready, 1) if not ev.is_set()]
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"tensor-parallel rank(s) {', '.join(map(str, pending))} not ready to join the process group after "
                f"{TIMEOUT.total_seconds():g} s (the process group's timeout); each is still running its own start"
            )
        ready[pending[0] - 1].wait(JOIN_POLL_S)


def _dies_with_rank0() -> None:
    """Linux: this worker is killed (SIGKILL) when rank 0 exits (PR_SET_PDEATHSIG), so it never outlives its engine
    holding its NeuronCore. LLMEngine.close stops the workers itself; this covers a rank 0 that dies first (killed past
    `serve`'s grace, or by the OOM killer), whose workers otherwise ran on until their own watchdog or the gloo timeout
    ended them, and a restart was refused because their cores were taken. The signal comes when the thread that started
    the worker exits: LLMEngine starts its workers on the thread that builds it, which the engine's life is bound to."""
    if not sys.platform.startswith("linux"):
        return
    import ctypes
    import multiprocessing
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    parent = multiprocessing.parent_process()
    if parent is not None and os.getppid() != parent.pid:  # rank 0 exited before the prctl took effect
        raise SystemExit("tensor-parallel rank 0 exited before this rank started")


def worker_main(rank: int, cfg, path: str, num_pages: int, port: int, ready=None) -> None:
    """A tensor-parallel worker (rank > 0). `ready` (a multiprocessing Event): set once its own start (the device
    environment and NUMA pin) is done, just before it joins the process group, which rank 0 waits for (wait_joining)."""
    _dies_with_rank0()
    configure_logging()  # a spawned process starts with no logging configuration
    if cfg.device == "neuron":
        neuron_env(rank, port, cfg.tp_core_base)
    if ready is not None:
        ready.set()
    init_rank(rank, cfg.tp, port)
    from .engine import build_shard

    _, runner = build_shard(cfg, path, num_pages, rank)
    runner.serve(recv)
    dist.destroy_process_group()
