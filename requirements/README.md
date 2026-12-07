# Locked requirements

CI installs nothing unpinned (OpenSSF Scorecard's Pinned-Dependencies check,
issue #35): every `pip install` in `.github/workflows/` and `docker/Dockerfile`
reads a hash-locked file with `--require-hashes`, except the two that install
only the local checkout (`pip install -e .` in `ci.yml`, `pip install /opt/trnrt`
in the Dockerfile), which download nothing.

| File | Used by | Contents |
| --- | --- | --- |
| `ci-tools.txt` | `ci.yml` (lint, test, package), `release.yml` (build) | pre-commit, mypy, build, twine |
| `test.txt` | `ci.yml` (test) | CPU torch, transformers, tokenizers, trnrt's runtime and test dependencies |
| `image.in`, `image.txt` | `docker/Dockerfile` | the whole Python environment of the image: the Neuron SDK 2.34 wheels, CPU torch 2.11.0, and everything they and TrnRT need |

`test.txt` leaves trnrt itself out: the test job installs the checkout with
`pip install --no-deps --no-build-isolation -e .` after the locked file, so no
unpinned build download happens. `image.txt` is the image's whole environment
(the Dockerfile installs it with `--no-deps --only-binary=:all:`, then runs `pip check`).
Its Neuron packages are exact wheel URLs on https://pip.repos.neuron.amazonaws.com, each with
its hash, and CPU torch is the exact wheel URL on the PyTorch CPU index. They are never
named bare and never come from an extra index: PyPI has unrelated packages called `nki`
(0.0.1), `neuronx-cc` and `libtorch-neuronx-lite`, and a search across both indexes could
install them. The Neuron packages the image needs are installed from the SDK 2.34 repositories:
the wheels of `image.in` (nki 0.8.0+44686950052.g5b291982, neuronx-cc 2.29.16866.0+afdc7c06,
libtorch-neuronx-lite 2.11.0.1.0.4452+284c23a0, torch-xla 2.11.0) and, from the apt repository
in `docker/Dockerfile`, aws-neuronx-runtime-lib 2.36.8.0-bc66b3e06 and aws-neuronx-collectives
2.36.0.0-b015ace79. nkilib ships inside the neuronx-cc wheel.

## Regenerating

With Python 3.13 on Linux x86-64 (what CI runs: the CPU index has no `torch==2.15.0+cpu` wheel for macOS) and
pip-tools installed:

```bash
pip-compile --generate-hashes --allow-unsafe requirements/ci-tools.in
pip-compile --generate-hashes --allow-unsafe requirements/test.in
```

`ci-tools.in` and `test.in` pin setuptools explicitly (it is otherwise left
out as an "unsafe" package), so both need `--allow-unsafe` to lock it.

`test.txt` needs one manual step after compiling: delete pip-compile's
`-e file://...` line for trnrt itself (the package is installed separately,
as above) and the stale `# WARNING` block about it.

`image.txt` is compiled with uv, not pip-tools: the Neuron wheels are direct URLs, which uv
resolves from the wheels' own metadata, with no Neuron index in the resolution. For CPython
3.13 on Linux x86-64:

```bash
uv pip compile requirements/image.in --generate-hashes --python-version 3.13 \
  --python-platform x86_64-manylinux_2_28 -o requirements/image.txt
```

then restore the header comment (the compile command's own header replaces it) and check that
the five URL entries (nki, neuronx-cc, libtorch-neuronx-lite, torch-xla, torch) still carry
exactly one hash each, equal to the sha256 of the file downloaded from that URL:

```bash
curl -fsSO https://pip.repos.neuron.amazonaws.com/nki/nki-0.8.0%2B44686950052.g5b291982-cp313-cp313-linux_x86_64.whl
sha256sum nki-*.whl
```

To move to another Neuron SDK, change the five URLs in `image.in` to that SDK's wheels (the index
lists every build: `curl -s https://pip.repos.neuron.amazonaws.com/nki/`), the two apt versions
and `WANT_VERSION` and `WANT_DEB` in `docker/check_image.py`, and recompile.

Dependabot's pip ecosystem (`.github/dependabot.yml`) watches this directory,
so the locks get update PRs weekly like `pyproject.toml` does.
