"""trnrt/compile/lnl_compat.py: the libtorch_neuronx_lite names that moved between LNL 1284 (SDK 2.32) and LNL 4452 (SDK 2.34),
resolved in one place for the host code that calls them (the graph key and the capture). On the host, with stand-ins for the
two builds' modules in sys.modules (the real package is never touched, so the file is skipped where it is installed): the
platform arguments come from the old function on 1284 and from the scoped-then-platform pair on 4452, the capture and the
cache key take them only through here, and the capture reads setup_workdir_common's result as 3 items or 4."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
import types

import pytest

from trnrt.compile import cache, lnl_compat

ROOT = pathlib.Path(lnl_compat.__file__).parents[2]
LNL = "libtorch_neuronx_lite"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec(LNL) is not None, reason="libtorch_neuronx_lite is installed: its modules are not replaced"
)


def _pkg(name: str) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__path__ = []  # a package
    return m


def _install(monkeypatch, *, build: str, log: list) -> None:
    """The modules `build` ("1284" or "4452") has, as stand-ins that record their calls in `log`."""
    backend = types.ModuleType(f"{LNL}.compile.backend")
    backend._parse_compiler_args = lambda s: log.append(("parse", s)) or s.split()
    if build == "1284":
        backend._apply_platform_compiler_args = lambda o: log.append("platform(backend)") or {**o, "via": "backend"}
    mods = {LNL: _pkg(LNL), f"{LNL}.compile": _pkg(f"{LNL}.compile"), f"{LNL}.compile.backend": backend}
    if build == "4452":
        ca = types.ModuleType(f"{LNL}.compile.compiler_args")
        ca.apply_scoped_compiler_args = lambda o: log.append("scoped") or {**o, "scoped": True}
        ca.apply_platform_compiler_args = lambda o: (
            log.append("platform(compiler_args)") or {**o, "via": "compiler_args"}
        )
        mods[f"{LNL}.compile.compiler_args"] = ca
    else:
        mods[f"{LNL}.compile.compiler_args"] = None  # an import of it fails
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)


def test_1284_takes_the_old_function(monkeypatch):
    log: list = []
    _install(monkeypatch, build="1284", log=log)
    assert lnl_compat.platform_compiler_args({"a": 1}) == {"a": 1, "via": "backend"}
    assert log == ["platform(backend)"]


def test_4452_applies_the_scope_then_the_platform_arguments(monkeypatch):
    log: list = []
    _install(monkeypatch, build="4452", log=log)
    assert lnl_compat.platform_compiler_args({"a": 1}) == {"a": 1, "scoped": True, "via": "compiler_args"}
    assert log == ["scoped", "platform(compiler_args)"]


@pytest.mark.parametrize("build", ["1284", "4452"])
def test_parse_compiler_args_is_the_backends(monkeypatch, build):
    log: list = []
    _install(monkeypatch, build=build, log=log)
    assert lnl_compat.parse_compiler_args("--a --b") == ["--a", "--b"]
    assert log == [("parse", "--a --b")]


@pytest.mark.parametrize("build", ["1284", "4452"])
def test_the_cache_key_hashes_the_platform_arguments(monkeypatch, build):
    log: list = []
    _install(monkeypatch, build=build, log=log)
    seen = {}
    c = types.ModuleType(f"{LNL}.compile.cache")
    c.create_cache_hash = lambda gm, inputs, opts: seen.update(gm=gm, inputs=inputs, opts=opts) or "key"
    monkeypatch.setitem(sys.modules, f"{LNL}.compile.cache", c)
    monkeypatch.setattr(sys.modules[f"{LNL}.compile"], "cache", c, raising=False)
    backend = sys.modules[f"{LNL}.compile.backend"]
    backend.preprocess_and_validate_inputs = lambda gm, ins, opts: (gm, ins)
    assert cache.cache_key(types.SimpleNamespace(), [1, 2], {"a": 1}) == "key"
    assert seen["opts"]["a"] == 1 and seen["opts"]["via"] in ("backend", "compiler_args")
    assert seen["inputs"] == [1, 2]


def _src(rel: str) -> str:
    return (ROOT / rel).read_text()


def test_capture_and_cache_name_no_moved_lnl_function():
    """Neither module imports the names LNL moved (they go through lnl_compat), and the capture reads
    setup_workdir_common's result as `workdir, key, base, *_` (LNL 4452 returns a fourth item)."""
    for rel in ("compile/capture.py", "compile/cache.py"):
        src = _src("trnrt/" + rel)
        assert "_apply_platform_compiler_args" not in src.replace("lnl_compat", ""), rel
        tree = ast.parse(src)
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module == "libtorch_neuronx_lite.compile.backend":
                assert not {"_apply_platform_compiler_args", "_parse_compiler_args"} & {a.name for a in n.names}, rel
    tree = ast.parse(_src("trnrt/compile/capture.py"))
    unpacks = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "setup_workdir_common"
    ]
    assert len(unpacks) == 1
    assert [ast.unparse(t) for t in unpacks[0].targets[0].elts] == ["workdir", "key", "base", "*_"]
