"""libtorch_neuronx_lite names that moved between builds, resolved once for the host code that calls them.

LNL 2.11.0.1.0.1284 (SDK 2.32) has `_apply_platform_compiler_args` in compile/backend.py. LNL 4452 (SDK 2.34) moved it to
compile/compiler_args.py as `apply_platform_compiler_args`, and `compile()` there first applies the per-graph scope
(`apply_scoped_compiler_args`), which returns the options untouched when no scope is open. `_parse_compiler_args` is
importable from compile/backend.py on both builds (4452 imports it from utils/utils.py).

The graph key hashes the options these functions return, so `platform_compiler_args` does what the installed build's
`compile()` does and nothing else: on 1284 it is the old function itself.
"""

from __future__ import annotations


def platform_compiler_args(options: dict) -> dict:
    """The options LNL's compile() hashes and compiles with: scoped per-graph arguments (4452 and later), then the
    platform arguments (--logical-nc-config, the trn2 FP8 option, ...)."""
    try:
        from libtorch_neuronx_lite.compile.compiler_args import apply_platform_compiler_args, apply_scoped_compiler_args
    except ImportError:  # LNL 1284
        from libtorch_neuronx_lite.compile.backend import _apply_platform_compiler_args

        return _apply_platform_compiler_args(options)
    return apply_platform_compiler_args(apply_scoped_compiler_args(options))


def parse_compiler_args(compiler_args):
    from libtorch_neuronx_lite.compile.backend import _parse_compiler_args

    return _parse_compiler_args(compiler_args)
