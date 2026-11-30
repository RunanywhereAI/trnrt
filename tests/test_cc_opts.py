"""engine/model_runner.cc_opts: a model's extra neuronx-cc arguments after the platform's, and a model with
CC_REPLACE_OPT (GLM-5.3) taking its own optimization level in place of the platform's -O2 rather than after it."""

from types import SimpleNamespace

from trnrt.engine.model_runner import cc_opts
from trnrt.models.glm_moe_dsa import GlmMoeDsaForCausalLM

BASE = ["--logical-nc-config=2", "--auto-cast=none", "--verbose=35", "-O2", "--model-type=transformer"]
OPTS = {"backend": "b", "fullgraph": True, "dynamic": False, "options": {"compiler_args": list(BASE)}}


def test_no_extra_arguments_compile_exactly_as_before():
    """A hook returning () (every PlainDecoder family but GLM-5.3 and DeepSeek-V4.1-Flash) keeps the old options, so no
    compile key moves."""
    assert cc_opts(OPTS, SimpleNamespace(), BASE, []) == OPTS
    assert cc_opts(OPTS, SimpleNamespace(CC_REPLACE_OPT=True), BASE, []) == OPTS


def test_extra_arguments_follow_the_platforms_without_the_flag():
    """DeepSeek-V4.1-Flash's form: -O1 after the platform's -O2, the command line its device form was compiled with."""
    got = cc_opts(OPTS, SimpleNamespace(), BASE, ["-O1", "--internal-max-instruction-limit=30000000"])
    assert got["options"]["compiler_args"] == [*BASE, "-O1", "--internal-max-instruction-limit=30000000"]


def test_a_model_that_replaces_the_level_drops_the_platforms():
    got = cc_opts(OPTS, SimpleNamespace(CC_REPLACE_OPT=True), BASE, ["-O1"])["options"]["compiler_args"]
    assert "-O2" not in got and got.count("-O1") == 1 and got[-1] == "-O1"
    assert [a for a in got if a != "-O1"] == [a for a in BASE if a != "-O2"]  # nothing else moves
    # an extra argument that is not a level leaves the platform's -O2 in place
    got = cc_opts(OPTS, SimpleNamespace(CC_REPLACE_OPT=True), BASE, ["--foo"])["options"]["compiler_args"]
    assert got == [*BASE, "--foo"]


def test_glm53_compiles_every_graph_at_O1_in_place_of_O2():
    assert GlmMoeDsaForCausalLM.CC_REPLACE_OPT is True
    m = GlmMoeDsaForCausalLM.__new__(GlmMoeDsaForCausalLM)
    for kind, rows in (("prefill", 1024), ("decode", 1), ("decode", 16), ("other", 1)):
        assert m.extra_compiler_args(kind, rows) == ("-O1",)
        assert "-O2" not in cc_opts(OPTS, m, BASE, list(m.extra_compiler_args(kind, rows)))["options"]["compiler_args"]


def test_qwen38_compiles_only_its_four_row_decode_graphs_at_O1():
    """Qwen3.8-27B's -O1 is the 4-row decode graphs' alone (the 512- and 1,024-page rungs failed at -O2 with an allocator
    assertion); every other graph keeps the platform's options, so its key does not move."""
    from trnrt.models.qwen3_5 import Qwen35ForCausalLM

    m = Qwen35ForCausalLM.__new__(Qwen35ForCausalLM)
    assert Qwen35ForCausalLM.CC_REPLACE_OPT is True
    assert m.extra_compiler_args("decode", 4) == ("-O1",)
    got = cc_opts(OPTS, m, BASE, list(m.extra_compiler_args("decode", 4)))["options"]["compiler_args"]
    assert "-O2" not in got and got[-1] == "-O1"
    for kind, rows in (("decode", 1), ("decode", 2), ("decode", 8), ("prefill", 4), ("prefill", 4096), ("other", 4)):
        assert m.extra_compiler_args(kind, rows) == ()
        assert cc_opts(OPTS, m, BASE, list(m.extra_compiler_args(kind, rows))) == OPTS
