"""The NKI launch-path guard (trnrt/platform.py pin_nki_launch_path, check_nki_launch_path): libtorch_neuronx_lite on SDK
2.34 builds two operators named nki_kernel_wrapper, and the legacy neuron_libtorch route must resolve to the old one the
kernels' wrap_nki uses. On the host, with stand-in operators and no Neuron package: the pin forces the environment switch,
the check passes only for the old operator in both lookups, and the engine, the rank's capture and the spawned rank's
environment call them in the order the guard needs (the pin before the first LNL import, the check after it)."""

from __future__ import annotations

import ast
import os
import pathlib
import sys
import types

import pytest

from trnrt import platform

ROOT = pathlib.Path(platform.__file__).parent


def _fake_op(module: str):
    cls = type("NKIKernelWrapper", (), {"__module__": module})
    return cls()


def test_pin_forces_the_environment_switch(monkeypatch):
    monkeypatch.setenv(
        "LITE_DISABLE_VENDORED_COMPILER", "0"
    )  # an explicit 0 is overridden: the engine cannot run on it
    platform.pin_nki_launch_path()
    assert os.environ["LITE_DISABLE_VENDORED_COMPILER"] == "1"


def test_configure_runtime_env_pins(monkeypatch):
    monkeypatch.delenv("LITE_DISABLE_VENDORED_COMPILER", raising=False)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "x")  # recorded here, put back at teardown
    monkeypatch.setattr(platform, "_LNC", platform._LNC)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    platform.configure_runtime_env()
    assert os.environ["LITE_DISABLE_VENDORED_COMPILER"] == "1"
    assert os.environ["NEURON_LOGICAL_NC_CONFIG"] == str(platform.LNC)
    monkeypatch.delenv("LITE_DISABLE_VENDORED_COMPILER")
    monkeypatch.delenv("NEURON_PLATFORM_TARGET_OVERRIDE")
    platform.configure_runtime_env()  # off Neuron too: a CPU capture imports LNL as well
    assert os.environ["LITE_DISABLE_VENDORED_COMPILER"] == "1"
    monkeypatch.delenv("LITE_DISABLE_VENDORED_COMPILER")


def test_check_nki_launch_path(monkeypatch):
    import torch

    old_mod = types.ModuleType(platform.LNL_OLD_NKI_HOP)
    old_mod.nki_kernel_wrapper = old = _fake_op(platform.LNL_OLD_NKI_HOP)
    new = _fake_op(platform.LNL_NEW_NKI_HOP)
    monkeypatch.setitem(sys.modules, platform.LNL_OLD_NKI_HOP, old_mod)
    monkeypatch.delitem(sys.modules, platform.LNL_NEW_NKI_HOP, raising=False)
    ns = types.SimpleNamespace()
    monkeypatch.setattr(torch.ops, "higher_order", ns)
    table = torch._ops._higher_order_ops
    monkeypatch.setitem(table, "nki_kernel_wrapper", old)

    ns.nki_kernel_wrapper = (
        old  # the environment-switch route: the old operator in both, the vendored nki_hop not loaded
    )
    ev = platform.check_nki_launch_path()
    assert ev["active_operator"] == platform.LNL_OLD_NKI_HOP and ev["vendored_nki_hop_loaded"] is False

    # the rebinding route: the vendored module IS loaded, both lookups point at the old operator: not a failure
    monkeypatch.setitem(sys.modules, platform.LNL_NEW_NKI_HOP, types.ModuleType(platform.LNL_NEW_NKI_HOP))
    assert platform.check_nki_launch_path()["vendored_nki_hop_loaded"] is True
    monkeypatch.delitem(sys.modules, platform.LNL_NEW_NKI_HOP)

    ns.nki_kernel_wrapper = new  # the attribute cached the new operator
    with pytest.raises(RuntimeError, match=r"torch\.ops\.higher_order"):
        platform.check_nki_launch_path()
    ns.nki_kernel_wrapper = old
    monkeypatch.setitem(table, "nki_kernel_wrapper", new)  # the by-name table holds the new operator
    with pytest.raises(RuntimeError, match=r"torch\._ops\._higher_order_ops"):
        platform.check_nki_launch_path()
    monkeypatch.setitem(table, "nki_kernel_wrapper", old)
    del ns.nki_kernel_wrapper  # no attribute at all
    with pytest.raises(RuntimeError, match="LITE_DISABLE_VENDORED_COMPILER=1"):
        platform.check_nki_launch_path()


def test_check_runtime_checks_the_launch_path_first(monkeypatch):
    seen = []
    monkeypatch.setattr(platform, "check_nki_launch_path", lambda: seen.append("check") or {})
    monkeypatch.setattr(platform, "detect", lambda: seen.append("detect"))
    monkeypatch.setattr(platform, "runtime_target", lambda: "trn2")
    monkeypatch.setattr(platform, "describe", lambda rt: {"target": rt})
    assert platform.check_runtime() == {"target": "trn2"}
    assert seen == ["check", "detect"]


def _calls(path: str, func: str) -> dict[str, list[int]]:
    """Line numbers of the pin / check / configure calls and of the LNL import in a function of a trnrt module."""
    tree = ast.parse((ROOT / path).read_text())
    f = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func)
    out: dict[str, list[int]] = {"pin": [], "check": [], "configure": [], "import": []}
    for n in ast.walk(f):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            key = {"pin_nki_launch_path": "pin", "check_nki_launch_path": "check", "configure_runtime_env": "configure"}
            if n.func.attr in key:
                out[key[n.func.attr]].append(n.lineno)
        if isinstance(n, ast.Import) and any(a.name == "libtorch_neuronx_lite" for a in n.names):
            out["import"].append(n.lineno)
    return out


@pytest.mark.parametrize(
    ("path", "func"), [("engine/engine.py", "build_shard"), ("compile/capture.py", "capture_rank")]
)
def test_every_rank_checks_after_the_first_lnl_import(path, func):
    c = _calls(path, func)
    assert len(c["configure"]) == len(c["import"]) == len(c["check"]) == 1, c
    assert c["configure"][0] < c["import"][0] < c["check"][0], (
        c
    )  # configure_runtime_env pins; the check follows the import


def test_the_spawned_rank_pins_before_it_imports_lnl():
    c = _calls("engine/tp.py", "neuron_env")
    assert len(c["pin"]) == 1 and not c["import"], (
        c
    )  # neuron_env runs before libtorch_neuronx_lite is imported in the rank
    src = (ROOT / "engine/tp.py").read_text()
    body = src[src.index("def neuron_env") :]
    assert body.index("platform.pin_nki_launch_path()") < body.index('os.environ["NEURON_RT_VISIBLE_CORES"]')
