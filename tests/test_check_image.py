"""docker/check_image.py's version checks, without a Neuron install: the compiler versions it requires are the ones
README.md states, a wrong version fails, and transformers must have glm5_next (the Dockerfile pins one that does)."""

import importlib.util
import inspect
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def ci():
    spec = importlib.util.spec_from_file_location("check_image", os.path.join(ROOT, "docker", "check_image.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_required_compiler_is_the_one_the_readme_states(ci):
    with open(os.path.join(ROOT, "README.md")) as f:
        readme = f.read()
    stated = re.search(r"neuronx-cc (\d+\.\d+)\)", readme)
    assert stated and ci.WANT_VERSION["neuronx-cc"] == stated.group(1) + ".", (stated, ci.WANT_VERSION)
    assert "Neuron SDK 2.32" in readme and ci.WANT_VERSION["libtorch-neuronx-lite"] == "2.11."  # SDK 2.32's


def test_dist_version_fails_another_release(ci):
    have = {"neuronx-cc": "2.27.5334.0+f702b353", "libtorch-neuronx-lite": "2.11.0.1.0.1284", "numpy": "9.9"}
    for d, v in have.items():
        assert ci.dist_version(d, version=have.get) == v
    for d, v in (("neuronx-cc", "2.28.1.0"), ("neuronx-cc", "2.2.1"), ("libtorch-neuronx-lite", "2.13.0.1.0.3112")):
        with pytest.raises(RuntimeError, match=f"{d} {v}, want"):
            ci.dist_version(d, version={d: v}.get)


def test_glm5_next_is_required(ci, monkeypatch):
    pytest.importorskip("transformers.models.glm5_next")
    assert ci.glm5_next().startswith("transformers ")
    monkeypatch.setitem(sys.modules, "transformers.models.glm5_next", None)  # as in a transformers without it
    with pytest.raises(ImportError):
        ci.glm5_next()


def image_pins(dockerfile: str) -> dict:
    """The transformers and tokenizers versions the Dockerfile installs, the last install of each winning: a pin on a
    pip line, or in a hash-locked file a pip line installs (`-r /opt/trnrt/requirements/....txt`, the checkout copied to
    /opt/trnrt), read in place of that reference so the install order holds."""

    def locked(m):
        with open(os.path.join(ROOT, m.group(1))) as f:
            return f.read()

    df = re.sub(r"-r /opt/trnrt/(\S+\.txt)", locked, dockerfile)
    return dict(re.findall(r"\b(transformers|tokenizers)==(\d+\.\d+\.\d+)\b", df))


def test_a_later_downgrade_of_the_locked_pin_is_seen():
    with open(os.path.join(ROOT, "docker", "Dockerfile")) as f:
        df = f.read()
    assert image_pins(df)["transformers"] == "5.17.0"
    assert image_pins(df + "\nRUN pip install transformers==5.15.0\n")["transformers"] == "5.15.0"


def test_the_image_pins_a_transformers_with_glm5_next():
    with open(os.path.join(ROOT, "docker", "Dockerfile")) as f:
        pins = image_pins(f.read())
    assert set(pins) == {"transformers", "tokenizers"}, pins
    # 5.17.0 has glm5_next; the base image's 5.15.0 does not
    assert tuple(int(x) for x in pins["transformers"].split(".")) >= (5, 17, 0), pins


def test_the_runtime_env_is_set_before_the_first_lnl_import(ci, monkeypatch):
    """The checks import libtorch_neuronx_lite, and on SDK 2.34 the first import without the pin builds the second
    nki_kernel_wrapper operator: main() configures the runtime env before any check that imports it."""
    from trnrt import platform

    monkeypatch.delenv("LITE_DISABLE_VENDORED_COMPILER", raising=False)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "x")  # recorded here, put back at teardown
    monkeypatch.setattr(platform, "_LNC", platform._LNC)
    assert ci.runtime_env() == "LITE_DISABLE_VENDORED_COMPILER=1"
    assert os.environ["LITE_DISABLE_VENDORED_COMPILER"] == "1"
    main = inspect.getsource(ci.main)
    first = main.index('check("runtime environment"')
    lnl = [m.start() for m in re.finditer(r"libtorch_neuronx_lite|trnrt_modules|backend\b|device_graph", main)]
    assert lnl and first < min(lnl), (first, lnl)


def test_the_launch_path_check_is_the_platforms(ci, monkeypatch):
    from trnrt import platform

    monkeypatch.setattr(platform, "check_nki_launch_path", lambda: {"active_operator": "old"})
    assert ci.nki_launch_path() == {"active_operator": "old"}

    def refuse():
        raise RuntimeError("nki_kernel_wrapper is not the old operator")

    monkeypatch.setattr(platform, "check_nki_launch_path", refuse)
    with pytest.raises(RuntimeError, match="not the old operator"):
        ci.nki_launch_path()
    main = inspect.getsource(ci.main)
    assert main.index("nki_launch_path") > main.index("libtorch_neuronx_lite.nki.nki_hop.wrap_nki")  # after the import


def test_check_image_requires_the_names_both_lnl_builds_have(ci):
    """docker/check_image.py asks compile.backend for what 1284 and 4452 both have, and for lnl_compat's resolved
    platform_compiler_args (1284: compile.backend._apply_platform_compiler_args; 4452: compile.compiler_args)."""
    src = inspect.getsource(ci.main)
    assert '"_apply_platform_compiler_args"' not in src
    assert '"_parse_compiler_args", "preprocess_and_validate_inputs"' in src
    assert 'importlib.import_module("trnrt.compile.lnl_compat").platform_compiler_args' in src
