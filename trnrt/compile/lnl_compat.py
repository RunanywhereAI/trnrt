"""The libtorch_neuronx_lite names trnRT's compile code calls moved between the SDK 2.32 build (2.11.0.1.0.1284) and the
SDK 2.34 build (2.11.0.1.0.4452); this module picks the installed build's names once.

The graph key hashes the options `platform_compiler_args` returns, so it returns exactly what the installed build compiles
with.
"""

from __future__ import annotations


def platform_compiler_args(options: dict) -> dict:
    """The options the installed libtorch_neuronx_lite build hashes and compiles with."""
    try:
        from libtorch_neuronx_lite.compile.compiler_args import apply_platform_compiler_args, apply_scoped_compiler_args
    except ImportError:  # the SDK 2.32 build
        from libtorch_neuronx_lite.compile.backend import _apply_platform_compiler_args

        return _apply_platform_compiler_args(options)
    return apply_platform_compiler_args(apply_scoped_compiler_args(options))


def parse_compiler_args(compiler_args):
    from libtorch_neuronx_lite.compile.backend import _parse_compiler_args

    return _parse_compiler_args(compiler_args)
