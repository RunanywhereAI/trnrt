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
    assert stated and ci.WANT_VERSION["neuronx-cc"].startswith(stated.group(1) + "."), (stated, ci.WANT_VERSION)
    assert "Neuron SDK 2.34" in readme and ci.WANT_VERSION["libtorch-neuronx-lite"].startswith(
        "2.11."
    )  # SDK 2.34's, torch 2.11's


def test_the_required_versions_are_neuron_sdk_2_34s(ci):
    assert ci.WANT_VERSION == {
        "neuronx-cc": "2.29.16866.0",
        "nki": "0.8.0",
        "libtorch-neuronx-lite": "2.11.0.1.0.4452",
        "torch": "2.11.0",
    }
    assert ci.WANT_DEB == {"aws-neuronx-runtime-lib": "2.36.8", "aws-neuronx-collectives": "2.36.0"}


def test_dist_version_fails_another_release(ci):
    have = {
        "neuronx-cc": "2.29.16866.0+afdc7c06",
        "nki": "0.8.0+44686950052.g5b291982",
        "libtorch-neuronx-lite": "2.11.0.1.0.4452+284c23a0",
        "torch": "2.11.0+cpu",
        "numpy": "9.9",
    }
    for d, v in have.items():
        assert ci.dist_version(d, version=have.get) == v
    for d, v in (
        ("neuronx-cc", "2.27.5334.0+f702b353"),  # SDK 2.32's compiler
        ("neuronx-cc", "2.29.16866.01"),  # a longer number is another build, not this one's prefix
        ("nki", "0.6.0+31049202112.g85070674"),
        ("nki", "0.0.1"),  # PyPI's unrelated package of that name
        ("libtorch-neuronx-lite", "2.11.0.1.0.1284+f49d8626"),  # SDK 2.32's Lite
        ("libtorch-neuronx-lite", "2.13.0.1.0.4452+284c23a0"),  # the torch 2.13 build of the same SDK
        ("torch", "2.13.0+cpu"),
    ):
        with pytest.raises(RuntimeError, match=f"{d} {re.escape(v)}, want"):
            ci.dist_version(d, version={d: v}.get)


def test_deb_version_reads_dpkg_and_fails_another_release(ci):
    from types import SimpleNamespace as NS

    def dpkg(out, code=0, err=""):
        return lambda *a, **k: NS(returncode=code, stdout=out, stderr=err)

    assert ci.deb_version("aws-neuronx-runtime-lib", run=dpkg("ii \t2.36.8.0-bc66b3e06")) == "2.36.8.0-bc66b3e06"
    assert ci.deb_version("aws-neuronx-collectives", run=dpkg("ii \t2.36.0.0-b015ace79")) == "2.36.0.0-b015ace79"
    with pytest.raises(
        RuntimeError, match=r"aws-neuronx-runtime-lib 2\.34\.10\.0-ac18d186d, want 2\.36\.8"
    ):  # SDK 2.32's
        ci.deb_version("aws-neuronx-runtime-lib", run=dpkg("ii \t2.34.10.0-ac18d186d"))
    with pytest.raises(RuntimeError, match=r"aws-neuronx-collectives 2\.36\.00\.0-x, want 2\.36\.0"):
        ci.deb_version("aws-neuronx-collectives", run=dpkg("ii \t2.36.00.0-x"))
    with pytest.raises(RuntimeError, match="not installed"):  # removed with its configuration kept, or unknown
        ci.deb_version("aws-neuronx-runtime-lib", run=dpkg("rc \t2.36.8.0-bc66b3e06"))
    with pytest.raises(RuntimeError, match="not installed"):
        ci.deb_version("aws-neuronx-collectives", run=dpkg("", code=1, err="no packages found"))


def test_glm5_next_is_required(ci, monkeypatch):
    pytest.importorskip("transformers.models.glm5_next")
    assert ci.glm5_next().startswith("transformers ")
    monkeypatch.setitem(sys.modules, "transformers.models.glm5_next", None)  # as in a transformers without it
    with pytest.raises(ImportError):
        ci.glm5_next()


def image_pins(dockerfile: str) -> dict:
    """The transformers and tokenizers versions the Dockerfile installs, the last install of each winning: a pin on a
    pip line, or in the hash-locked file a pip line installs (`-r /tmp/image.txt`, copied from requirements/image.txt),
    read in place of that reference so the install order holds."""

    def locked(m):
        with open(os.path.join(ROOT, "requirements", m.group(1))) as f:
            return f.read()

    df = re.sub(r"-r /tmp/(image\.txt)", locked, dockerfile)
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
    """docker/check_image.py asks compile.backend for the names both SDK builds have, and for lnl_compat's resolved
    platform_compiler_args."""
    src = inspect.getsource(ci.main)
    assert '"_apply_platform_compiler_args"' not in src
    assert '"_parse_compiler_args", "preprocess_and_validate_inputs"' in src
    assert 'importlib.import_module("trnrt.compile.lnl_compat").platform_compiler_args' in src


def test_the_neuron_wheels_are_installed_by_exact_url_with_hashes():
    """PyPI has unrelated packages called nki (0.0.1), neuronx-cc and libtorch-neuronx-lite, so the lock names each
    Neuron wheel by its URL on the Neuron index, with a hash, and the install adds no extra index."""
    with open(os.path.join(ROOT, "requirements", "image.txt")) as f:
        lock = f.read()
    for dist, version in (
        ("nki", "0.8.0%2B44686950052.g5b291982"),
        ("neuronx-cc", "2.29.16866.0%2Bafdc7c06"),
        ("libtorch-neuronx-lite", "2.11.0.1.0.4452%2B284c23a0"),
        ("torch-xla", "2.11.0"),
    ):
        entry = re.search(
            rf"^{dist} @ (https://pip\.repos\.neuron\.amazonaws\.com/\S+) \\\n\s+--hash=sha256:[0-9a-f]{{64}}",
            lock,
            re.MULTILINE,
        )
        assert entry and f"-{version}-cp313-cp313-" in entry.group(1).replace("_", "-"), (dist, entry)
        assert not re.search(rf"^{dist}==", lock, re.MULTILINE), dist  # never by bare name
    torch = re.search(
        r"^torch @ (https://download\.pytorch\.org/whl/cpu/torch-2\.11\.0%2Bcpu-cp313\S+) \\\n\s+--hash=sha256:",
        lock,
        re.MULTILINE,
    )
    assert torch, "CPU torch 2.11.0 by URL"
    with open(os.path.join(ROOT, "docker", "Dockerfile")) as f:
        df = f.read()
    assert "--require-hashes" in df and "--only-binary=:all:" in df
    assert "extra-index-url" not in df and "extra-index-url" not in lock
    assert "--index-url" not in lock.replace("# ", "")  # the lock is all URLs and PyPI names, no index line


def test_the_dockerfile_pins_the_runtime_debs_to_the_versions_check_image_requires(ci):
    with open(os.path.join(ROOT, "docker", "Dockerfile")) as f:
        df = f.read()
    runtime = re.search(r"ARG NEURON_RUNTIME_VERSION=(\S+)", df)
    collectives = re.search(r"ARG NEURON_COLLECTIVES_VERSION=(\S+)", df)
    assert runtime and ci.version_is(runtime.group(1), ci.WANT_DEB["aws-neuronx-runtime-lib"]), runtime
    assert collectives and ci.version_is(collectives.group(1), ci.WANT_DEB["aws-neuronx-collectives"]), collectives
    assert re.search(r"ARG NEURON_TOOLS_VERSION=2\.34\.29\.0-c71b80fa5\b", df), "neuron-ls comes from aws-neuronx-tools"
    assert '"aws-neuronx-tools=${NEURON_TOOLS_VERSION}"' in df
    ubuntu = re.search(r"ARG UBUNTU_DIGEST=sha256:[0-9a-f]{64}\b", df)
    assert ubuntu, "the base is pinned by digest"
