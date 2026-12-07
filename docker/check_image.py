"""Check that this environment holds every Neuron piece TrnRT imports, and that they work.

    python docker/check_image.py            # imports, the compiler CLI, the torch.compile backend
    python docker/check_image.py --device   # also compiles one graph and runs it on a NeuronCore

The container build runs the first form (docker/Dockerfile), so an image that lacks a piece is never
built; the second form needs a NeuronCore (`docker run --device=/dev/neuron0 ...`). Every failure is
printed and the exit code is 1: nothing here falls back.

What is checked is what trnrt/ imports (grep for libtorch_neuronx_lite and nki under trnrt/):
  - libtorch_neuronx_lite (LNL): registers the "neuron" torch device and the torch.compile backend
    "neuron_libtorch" that trnrt/engine/model_runner.py canonical_neuron_backend wraps; plus the
    compile-cache, capture and NKI-wrapping modules trnrt/compile/cache.py, trnrt/compile/capture.py and
    trnrt/kernels/*.py use;
  - nki (nki.isa, nki.language, nki.isa.constants.oob_mode): every kernel in trnrt/kernels/;
  - neuronx-cc: the compiler LNL and the compile farm (trnrt/compile/farm.py) run as a CLI;
  - the versions: the Neuron SDK README.md states (2.34: neuronx-cc 2.29.16866.0, nki 0.8.0, LNL 2.11.0.1.0.4452 with
    torch 2.11, and the runtime and collectives packages 2.36.8 and 2.36.0, read with dpkg-query), since a compile cache
    built by another compiler is not this one's; and a transformers with the glm5_next architecture (5.17 and later): the
    engine tests build their tiny GLM-5.3-Flash with it, and skip without it;
  - every trnrt module imports.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import pkgutil
import shutil
import subprocess
import sys
from typing import Any

FAILED: list[str] = []
# distribution -> the version it must have, up to the build suffix after "+" (README.md and docs/DEPLOY.md "What you need":
# Neuron SDK 2.34). A compile cache built by another compiler is not this one's, and
# libtorch-neuronx-lite 2.11 is the torch 2.11 build of the SDK's Lite.
WANT_VERSION = {
    "neuronx-cc": "2.29.16866.0",
    "nki": "0.8.0",
    "libtorch-neuronx-lite": "2.11.0.1.0.4452",
    "torch": "2.11.0",
}
# Debian package (the Neuron apt repository's) -> the version it must have, up to the build suffix after "-"
WANT_DEB = {"aws-neuronx-runtime-lib": "2.36.8", "aws-neuronx-collectives": "2.36.0"}


def check(name: str, fn):
    try:
        out = fn()
    except BaseException as e:  # noqa: BLE001 - report every failure, then exit 1
        FAILED.append(name)
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
        return None
    print(f"ok   {name}" + (f": {out}" if out not in (None, "") else ""), flush=True)
    return out


def attr(module: str, *names: str):
    """`from module import names`: an attribute, or a submodule imported on demand."""
    m = importlib.import_module(module)
    for n in names:
        if not hasattr(m, n):
            importlib.import_module(f"{module}.{n}")
    return


def version_is(have: str, want: str) -> bool:
    """`have` is `want` or `want` followed by a suffix at a version boundary ("+" build tag, "-" package revision, ".")."""
    return have == want or (have.startswith(want) and have[len(want)] in "+-.")


def dist_version(dist: str, version=importlib.metadata.version) -> str:
    """The installed version of `dist`; RuntimeError if WANT_VERSION names a version that it lacks."""
    v = version(dist)
    want = WANT_VERSION.get(dist)
    if want is not None and not version_is(v, want):
        raise RuntimeError(f"{dist} {v}, want {want}")
    return v


def deb_version(package: str, run=subprocess.run) -> str:
    """The installed version of the Debian package `package` (dpkg-query); RuntimeError if it is not installed or is not
    the version WANT_DEB names. The Neuron runtime and collectives are packages, not Python distributions."""
    r = run(
        ["dpkg-query", "-W", "-f", "${db:Status-Abbrev}\t${Version}", package],
        capture_output=True,
        text=True,
        check=False,
    )
    status, _, v = r.stdout.partition("\t")
    if r.returncode != 0 or not status.startswith("ii") or not v.strip():
        raise RuntimeError(
            f"{package} is not installed (dpkg-query status {r.returncode}: {(r.stderr or '').strip()[:200]})"
        )
    v = v.strip()
    want = WANT_DEB.get(package)
    if want is not None and not version_is(v, want):
        raise RuntimeError(f"{package} {v}, want {want}")
    return v


def glm5_next():
    """transformers has GLM-5.3-Flash's architecture (model_type glm5_next: transformers 5.17 and later)."""
    import transformers

    importlib.import_module("transformers.models.glm5_next")
    return f"transformers {transformers.__version__}"


def cli(*argv: str) -> str:
    exe = shutil.which(argv[0])
    if exe is None:
        raise FileNotFoundError(f"{argv[0]} is not on PATH")
    p = subprocess.run([exe, *argv[1:]], capture_output=True, text=True, timeout=120, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(argv)} exited {p.returncode}: {(p.stderr or p.stdout).strip()[-300:]}")
    return " ".join((p.stdout or p.stderr).split())[:160]


def trnrt_versions():
    import trnrt

    want = os.environ.get("TRNRT_VERSION")
    meta = importlib.metadata.version("trnrt")
    if meta != trnrt.__version__:
        raise RuntimeError(f"installed distribution {meta} != trnrt.__version__ {trnrt.__version__}")
    if want and want != trnrt.__version__:
        raise RuntimeError(f"TRNRT_VERSION={want} but trnrt.__version__ is {trnrt.__version__}")
    return f"trnrt {trnrt.__version__} from {os.path.dirname(trnrt.__file__)}"


def trnrt_modules():
    import trnrt

    names = [m.name for m in pkgutil.walk_packages(trnrt.__path__, "trnrt.")]
    for n in names:
        importlib.import_module(n)
    return f"{len(names)} modules"


def runtime_env():
    """What every TrnRT process does before it imports libtorch_neuronx_lite (platform.configure_runtime_env): the checks
    below import it, and on SDK 2.34 an import without LITE_DISABLE_VENDORED_COMPILER=1 builds the second
    nki_kernel_wrapper operator, so this runs first."""
    from trnrt import platform

    platform.configure_runtime_env()
    return f"LITE_DISABLE_VENDORED_COMPILER={os.environ.get('LITE_DISABLE_VENDORED_COMPILER')}"


def nki_launch_path():
    """After the first LNL import: the operator the legacy neuron_libtorch route resolves a kernel node to is the old
    one that wrap_nki uses (platform.check_nki_launch_path, the check every engine rank runs at start)."""
    from trnrt import platform

    return platform.check_nki_launch_path()


def backend():
    """LNL registers "neuron_libtorch" at import only when /dev/neuron* exists (libtorch_neuronx_lite/__init__.py
    _register_compile_backends, SDK 2.32), so without a device only the function it registers is checked."""
    import glob

    import libtorch_neuronx_lite  # noqa: F401  registers the "neuron" device and, with a device, the backend
    import torch._dynamo as dynamo
    from libtorch_neuronx_lite.compile.backend import compile as lnl_compile

    if not glob.glob("/dev/neuron*"):
        dynamo.lookup_backend("neuron_libtorch_graph_capture")
        return f"no /dev/neuron*: {lnl_compile.__module__}.compile present, registered when a device is"
    dynamo.lookup_backend("neuron_libtorch")
    from trnrt.engine.model_runner import canonical_neuron_backend

    return f"neuron_libtorch registered, wrapped as {canonical_neuron_backend().__name__}"


def device_graph():
    """One small graph on a NeuronCore the way TrnRT compiles its own (trnrt/engine/engine.py and
    model_runner.py: the runtime env first, then LNL, device neuron:0, TrnRT's backend wrapper and
    compiler arguments), against the CPU."""
    import torch

    from trnrt import platform

    platform.configure_runtime_env()
    import libtorch_neuronx_lite  # noqa: F401

    from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

    def f(x, w):
        return torch.nn.functional.silu(x @ w) * 2.0 + 1.0

    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(64, 128, generator=g), torch.randn(128, 256, generator=g)
    want = f(x, w)
    dev = torch.device("neuron:0")
    # The Neuron backend takes its compiler arguments as a list, which torch.compile's stub does not describe.
    options: dict[str, Any] = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
    fn = torch.compile(f, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False, options=options)
    got = fn(x.to(dev), w.to(dev)).cpu()
    err = (got - want).abs().max().item()
    if not err < 0.05 * want.abs().max().item():  # a bf16 matmul's error at most
        raise RuntimeError(f"max |device - cpu| {err}")
    return (
        f"max |device - cpu| {err:.3g} (output max {want.abs().max().item():.3g}), {platform.describe().get('target')}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--device", action="store_true", help="also run a graph on a NeuronCore")
    args = ap.parse_args()

    check("python", lambda: sys.version.split()[0])
    check("trnrt version", trnrt_versions)
    check("runtime environment", runtime_env)  # before the first libtorch_neuronx_lite import below
    for dist in (
        "torch",
        "libtorch-neuronx-lite",
        "nki",
        "neuronx-cc",
        "transformers",
        "tokenizers",
        "safetensors",
        "huggingface_hub",
        "fastapi",
        "uvicorn",
        "pydantic",
        "numpy",
    ):
        check(f"dist {dist}", lambda d=dist: dist_version(d))
    for package in WANT_DEB:
        check(f"deb {package}", lambda p=package: deb_version(p))
    check("transformers glm5_next", glm5_next)
    check("nki", lambda: attr("nki", "jit", "simulate"))
    check("nki.isa", lambda: attr("nki.isa", "nc_matmul", "dma_copy", "activation", "memset"))
    check("nki.language", lambda: attr("nki.language", "ndarray", "sbuf", "psum", "shared_hbm"))
    check("nki.isa.constants.oob_mode", lambda: attr("nki.isa.constants", "oob_mode"))
    check("libtorch_neuronx_lite.nki.nki_hop.wrap_nki", lambda: attr("libtorch_neuronx_lite.nki.nki_hop", "wrap_nki"))
    check("nki_kernel_wrapper launch path", nki_launch_path)
    check("libtorch_neuronx_lite.compile.cache", lambda: attr("libtorch_neuronx_lite.compile", "cache"))
    check(
        "libtorch_neuronx_lite.compile.backend",
        lambda: attr("libtorch_neuronx_lite.compile.backend", "_parse_compiler_args", "preprocess_and_validate_inputs"),
    )
    check(  # the name moved between the SDK 2.32 and 2.34 builds; lnl_compat picks the installed build's
        "trnrt.compile.lnl_compat.platform_compiler_args",
        lambda: callable(importlib.import_module("trnrt.compile.lnl_compat").platform_compiler_args),
    )
    check(
        "libtorch_neuronx_lite.compile.capture_backend",
        lambda: attr("libtorch_neuronx_lite.compile.capture_backend", "run_fx_to_hlo_pipeline", "setup_workdir_common"),
    )
    check("libtorch_neuronx_lite.compile.hlo", lambda: attr("libtorch_neuronx_lite.compile.hlo", "load_hlo_module"))
    check(
        "libtorch_neuronx_lite.compile.platform",
        lambda: attr("libtorch_neuronx_lite.compile.platform", "resolve_target", "get_platform_target"),
    )
    check(
        "libtorch_neuronx_lite.compile.schema", lambda: attr("libtorch_neuronx_lite.compile.schema", "create_metadata")
    )
    check("libtorch_neuronx_lite.pyhlo.xla_data_pb2", lambda: attr("libtorch_neuronx_lite.pyhlo", "xla_data_pb2"))
    check(
        "libtorch_neuronx_lite.overrides",
        lambda: attr("libtorch_neuronx_lite.overrides", "neuron_collectives", "xla_collectives"),
    )
    check("torch.compile backend neuron_libtorch", backend)
    check("neuronx-cc --version", lambda: cli("neuronx-cc", "--version"))
    check("trnrt modules", trnrt_modules)
    if args.device:
        check("neuron-ls", lambda: cli("neuron-ls"))
        check("graph on a NeuronCore", device_graph)
    if FAILED:
        print(f"{len(FAILED)} check(s) failed: {', '.join(FAILED)}", flush=True)
        return 1
    print("all checks passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
