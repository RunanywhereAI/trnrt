"""The device check tools refuse arguments under which they would check less than they report: a page rung the cache
cannot hold (the table would be cut to the pool's pages, a shorter rung than printed) and an empty selection of rows
(nothing would run, and the verdict would read PASS). Each refusal is a usage error before any device is touched; a
valid rung gets past it (to the device setup, which on a host without a NeuronCore is NO-RESULT)."""

from __future__ import annotations

import importlib.util
import os

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(f"refusal_{name}", os.path.join(TOOLS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["check_gqa_prefill256", "check_gqa_decode256"])
def test_a_rung_the_pool_cannot_hold_is_refused(name):
    main = _tool(name).main
    with pytest.raises(SystemExit) as e:
        main(["--pages", "128", "2048", "--pool", "2048"])
    assert e.value.code == 2


@pytest.mark.parametrize("name", ["check_gqa_prefill256", "check_gqa_decode256"])
def test_a_rung_below_the_pool_gets_past_the_arguments(name, capsys):
    if importlib.util.find_spec("libtorch_neuronx_lite") is not None:
        pytest.skip("on a Neuron host this would run the check")
    assert _tool(name).main(["--pages", "128", "--pool", "2048"]) == 2  # device setup: NO-RESULT, not a usage error
    assert capsys.readouterr().out.strip().endswith("NO-RESULT")


@pytest.mark.parametrize("flag", ["--rows", "--chain-rows"])
def test_an_empty_row_selection_is_refused(flag):
    with pytest.raises(SystemExit) as e:
        _tool("check_gdn_decode").main([flag])
    assert e.value.code == 2


@pytest.mark.parametrize("name", ["check_gqa_prefill256", "check_gqa_decode256"])
def test_the_chain_gate_is_not_held_to_the_regular_rungs(name, capsys):
    """--chain takes its own --chain-pages / --chain-pool, so --pages and --pool cannot refuse it."""
    if importlib.util.find_spec("libtorch_neuronx_lite") is not None:
        pytest.skip("on a Neuron host this would run the check")
    assert _tool(name).main(["--chain", "--pool", "64"]) == 2  # device setup: NO-RESULT, not a usage error
    assert capsys.readouterr().out.strip().endswith("NO-RESULT")


@pytest.mark.parametrize("frac", [["0.5", "0.5"], ["0.8", "0.2"], ["-0.1", "0.5"], ["0.5", "1.5"]])
def test_a_position_range_outside_the_rung_or_empty_is_refused(frac):
    with pytest.raises(SystemExit) as e:
        _tool("check_gqa_decode256").main(["--pos-frac", *frac])
    assert e.value.code == 2


@pytest.mark.parametrize(("calls", "plant"), [("16", "0"), ("16", "16"), ("0", "11"), ("-1", "11")])
def test_a_plant_outside_the_head_chain_is_refused(calls, plant):
    registered = ["--bar", "1e-6", "--plant-target", "1.25e-6", "--plant-max", "1.5e-6"]
    with pytest.raises(SystemExit) as e:
        _tool("check_head_fp32").main(["--chain", "--chain-calls", calls, "--plant-call", plant, *registered])
    assert e.value.code == 2
