"""What trnRT needs to know about the Neuron chip it runs on, in one place.

trnRT targets trn2 (NeuronCore-v3) only. This module answers the target string, the logical NeuronCore config
(LNC), HBM per logical core, the largest finite FP8 E4M3 value, the kernels that split their work over the two
physical cores of a logical core, and the neuronx-cc arguments that follow from them. The rest of the engine asks
this module instead of branching on target strings itself.

The chip has to be known BEFORE the Neuron runtime starts, because the runtime's LNC is an environment variable read
at start-up and must match the compiler's: "AWS Neuron currently doesn't support setting the compiler flag to a
different LNC configuration than the Neuron Runtime environment variable" (aws-neuron-sdk,
about-neuron/arch/neuron-features/logical-neuroncore-config.rst). libtorch_neuronx_lite (LNL) can name the target
only through the runtime (compile/platform.py, _get_target_from_nrt), so `target()` reads what the Neuron driver
itself reads instead: /sys/class/dmi/id/product_name, the EC2 instance type (aws-neuron-driver neuron_arch.c,
narch_get_instance_type_name). After the runtime is up, `check_runtime()` compares that answer with LNL's.
"""

from __future__ import annotations

import glob
import os
import shlex
from dataclasses import dataclass

FAMILY = "trn2"
# HBM per logical NeuronCore in GiB at LNC 2 (LNL compile/platform.py HBM_MEMORY_GB).
HBM_GIB_PER_CORE = 24
NKI_GEN = {FAMILY: 3}  # nki/__init__.py: trn2 = gen3
PHYSICAL_CORES_PER_CHIP = 8
# neuronx-cc --logical-nc-config: "(Only available on trn2; Default: 2)" (compiler/neuronx-cc/api-reference-guide).
LNC = 2
# Device name the driver publishes under neuron<N>/info/architecture/device_name (aws-neuron-driver
# neuron_dhal_v*.c, arch_device_name_suffix).
DEVICE_NAME = "Trainium2"
DMI_PRODUCT = "/sys/class/dmi/id/product_name"
SYSFS_DEVICE_NAME = "/sys/devices/virtual/neuron_device/neuron*/info/architecture/device_name"
# neuronx-cc's arguments for every graph (the compile options), except the optimization level: trnRT keeps
# neuronx-cc's own default -O2, passed explicitly in CC_ARGS so that every call names the level in use.
CC_ARGS = ("--auto-cast=none", "--verbose=35", "-O2")
HLO2TENSORIZER_ARGS = ("--modular-flow-mac-threshold=10",)
BACKEND_ARGS = "--internal-backend-options=--enable-verifier=false --enable-nested-dynamic-loop"
UNSAFE_FP8 = "--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
HLO2TENSORIZER = "--internal-hlo2tensorizer-options="


def family_of(target: str) -> str:
    """'trn2' / 'trn2.48xlarge' / 'trn2u.48xlarge' -> 'trn2'; anything else is refused."""
    if target.startswith(FAMILY):
        return FAMILY
    raise ValueError(f"trnRT targets trn2 (NeuronCore-v3); this host is {target!r}")


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def instance_type() -> str | None:
    """The EC2 instance type, as the Neuron driver reads it (neuron_arch.c)."""
    return _read(DMI_PRODUCT)


def target() -> str | None:
    """The Neuron target string without starting the runtime, or None off Neuron.

    Order: LNL's own override NEURON_PLATFORM_TARGET_OVERRIDE (it also wins inside LNL, so both agree; a CPU compile
    host sets it to trn2); the EC2 instance type; the driver's device name."""
    if os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE"):
        return os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"]
    it = instance_type()
    if it and it.startswith(FAMILY):
        return FAMILY
    for path in sorted(glob.glob(SYSFS_DEVICE_NAME)):
        if _read(path) == DEVICE_NAME:
            return FAMILY
    return None


def lnc(fam: str) -> int:
    """The logical NeuronCore config trnRT runs trn2 at."""
    family_of(fam)
    return LNC


_LNC: int | None = None  # resolved by configure_runtime_env, before anything is traced

# The NKI kernels that split their work over the two physical cores of an LNC 2 logical core (each by program id:
# halves of the rows, query tiles or heads per program; each split is bit-identical to its unsplit form). A kernel
# left out runs the same work on both physical cores. Part of every graph key, since the kernels read it at trace.
LNC_SPLIT = frozenset(("delta_rule", "dsa_topk", "moe_dedupe", "kda_decode", "dsa_decode", "dsa_fused", "moe_ep",
                       "moe_prefill", "dsa_slots_n", "dsa_long_pipe"))


def lnc_split(kernel: str) -> bool:
    return kernel in LNC_SPLIT


def nki_grid() -> int:
    """Grid for an NKI kernel called inside an LNL graph: the runtime's LNC. "The LNC value must match the
    NEURON_LOGICAL_NC_CONFIG environment variable ... Mismatching the two will cause a runtime error"
    (nki/__init__.py). At LNC 2 both physical cores run a kernel that does not split its work by program_id,
    writing the same output.

    Called while dynamo traces a graph, so it must not touch the runtime (torch.classes.neuron.Runtime() is not
    traceable) or the filesystem: it returns the value configure_runtime_env cached."""
    if _LNC is None:
        raise RuntimeError("trnrt.platform.configure_runtime_env() must run before an NKI kernel is traced")
    return _LNC


# SDK 2.34's libtorch_neuronx_lite (LNL 2.11.0.1.0.4089 and 4452) builds TWO operators named
# torch.ops.higher_order.nki_kernel_wrapper: the old one in libtorch_neuronx_lite.nki.nki_hop, which every
# trnrt kernel's `wrap_nki` import and LNL's legacy "neuron_libtorch" route use, and the new one in the vendored
# libtorch_neuronx_lite._compiler.nki_hop, built last at import so it takes the name. The legacy route resolves
# a kernel node by that name and ran the new operator (no XLA lowering, a different kernel registry):
# `KeyError: 'data'` in merge_tensor_constant_args, `Compilation failed - terminating process for cleanup`
# (SDK 2.34 smoke on trn2.48xlarge, 2026-12-05). LNL builds the new operator only by importing
# `_compiler`, and `LITE_DISABLE_VENDORED_COMPILER=1` set before the first import skips that
# (libtorch_neuronx_lite/__init__.py), leaving the old operator alone, the SDK 2.32 shape. LNL ends with Neuron
# 2.34; builds before the vendored compiler ignore the variable.
LNL_OLD_NKI_HOP = "libtorch_neuronx_lite.nki.nki_hop"
LNL_NEW_NKI_HOP = "libtorch_neuronx_lite._compiler.nki_hop"


def pin_nki_launch_path() -> None:
    """Call before libtorch_neuronx_lite is imported, in every process that imports it (server rank, spawned
    rank, capture process): keep LNL from building the new nki_kernel_wrapper operator over the old one the
    kernels and the legacy route use. Forced, not setdefault: with the variable at 0 the engine cannot launch an
    NKI kernel, and check_nki_launch_path says so at start."""
    os.environ["LITE_DISABLE_VENDORED_COMPILER"] = "1"


def check_nki_launch_path() -> dict:
    """After libtorch_neuronx_lite is imported: the operator the legacy neuron_libtorch route resolves a kernel node to must be
    the OLD one, the object in libtorch_neuronx_lite.nki.nki_hop. Both lookups are checked by identity, since either can be
    the stale one (torch.ops.higher_order caches the object on first access, the by-name table is overwritten by each
    construction): torch._ops._higher_order_ops["nki_kernel_wrapper"] and torch.ops.higher_order.nki_kernel_wrapper. Raises
    at start instead of after a long compile ends in `Compilation failed - terminating process for cleanup`. Returns the
    evidence for the log: whether the vendored compiler's nki_hop is loaded is NOT a failure by itself (a rebinding of the name
    leaves it loaded and is a valid route), it is only extra evidence for the environment-switch route."""
    import importlib
    import sys

    import torch

    old = importlib.import_module(LNL_OLD_NKI_HOP).nki_kernel_wrapper
    live = {"torch._ops._higher_order_ops": torch._ops._higher_order_ops.get("nki_kernel_wrapper"),
            "torch.ops.higher_order": getattr(torch.ops.higher_order, "nki_kernel_wrapper", None)}
    vendored = LNL_NEW_NKI_HOP in sys.modules
    stale = [k for k, v in live.items() if v is not old]
    if stale:
        raise RuntimeError(
            f"nki_kernel_wrapper is not {LNL_OLD_NKI_HOP}.nki_kernel_wrapper in {', '.join(stale)} "
            f"({[type(live[k]).__module__ for k in stale]}); {LNL_NEW_NKI_HOP} loaded: {vendored}. The legacy neuron_libtorch "
            "route would resolve trnRT's NKI kernels to the vendored compiler's operator and fail at compile (KeyError 'data'). "
            "Set LITE_DISABLE_VENDORED_COMPILER=1 before the first import of libtorch_neuronx_lite "
            "(trnrt.platform.pin_nki_launch_path) and do not import libtorch_neuronx_lite._compiler")
    return {"active_operator": LNL_OLD_NKI_HOP, "vendored_nki_hop_loaded": vendored,
            "env_switch": os.environ.get("LITE_DISABLE_VENDORED_COMPILER")}


def configure_runtime_env() -> None:
    """Call before libtorch_neuronx_lite is imported. Keeps LNL's old nki_kernel_wrapper operator live
    (pin_nki_launch_path). On trn2 sets NEURON_LOGICAL_NC_CONFIG to the LNC that neuronx_cc_args passes to the
    compiler; off Neuron (CPU tests) the grid is 1."""
    global _LNC
    pin_nki_launch_path()
    t = target()
    if t is not None:
        family_of(t)
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(LNC)
    _LNC = LNC if t is not None else 1


def fp8_max(target_str: str | None = None) -> float:
    """Largest finite FP8 E4M3 value on trn2: it uses e4m3 (with inf), so the
    max finite is 240."""
    return 240.0


def neuronx_cc_args(target_str: str, fp8: bool) -> list[str]:
    """Platform arguments for every neuronx-cc call: --logical-nc-config matching the runtime, plus the
    fixed argument set. The FP8 option joins the one --internal-hlo2tensorizer-options argument, since a second one
    would replace the first."""
    family_of(target_str)
    h2t = list(HLO2TENSORIZER_ARGS) + ([UNSAFE_FP8] if fp8 else [])
    return [f"--logical-nc-config={LNC}", *CC_ARGS, BACKEND_ARGS, HLO2TENSORIZER + " ".join(h2t)]


@dataclass(frozen=True)
class Platform:
    target: str
    instance_type: str | None
    lnc: int = LNC
    family: str = FAMILY

    @property
    def nki_gen(self) -> int:
        return NKI_GEN[FAMILY]

    @property
    def hbm_gib_per_core(self) -> float:
        return HBM_GIB_PER_CORE

    @property
    def fp8_max(self) -> float:
        return fp8_max()

    @property
    def logical_cores_per_chip(self) -> int:
        return PHYSICAL_CORES_PER_CHIP // self.lnc


def detect() -> Platform | None:
    t = target()
    if t is None:
        return None
    family_of(t)
    return Platform(target=t, instance_type=instance_type())


def runtime_target() -> str:
    """The target LNL compiles for (env override, else the runtime). Needs a live device."""
    from libtorch_neuronx_lite.compile.platform import get_platform_target

    return get_platform_target()


def check_runtime() -> dict:
    """After libtorch_neuronx_lite is imported: the runtime's target must be trn2, the family this module set the
    LNC for."""
    check_nki_launch_path()
    p = detect()
    rt = runtime_target()
    if p is not None and not rt.startswith(FAMILY):
        raise RuntimeError(f"runtime target {rt!r} is not trn2 ({DMI_PRODUCT}: {p.instance_type!r})")
    return describe(rt)


def versions() -> dict:
    from importlib import metadata

    out = {}
    for dist in ("neuronx-cc", "libtorch-neuronx-lite", "torch", "nki"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return out


def describe(runtime: str | None = None) -> dict:
    """One record of the platform for logs."""
    p = detect()
    if p is None:
        return {"target": None}
    rec = {"instance_type": p.instance_type, "target": runtime or p.target, "lnc": p.lnc, "nki_gen": p.nki_gen,
           "hbm_gib_per_core": p.hbm_gib_per_core, "fp8_max": p.fp8_max,
           "logical_cores_per_chip": p.logical_cores_per_chip, "env_lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
           "cc_args": shlex.join(neuronx_cc_args(runtime or p.target, fp8=False))}
    rec.update(versions())
    return rec
