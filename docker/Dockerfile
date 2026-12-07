# TrnRT on Ubuntu 24.04 with Neuron SDK 2.34 (neuronx-cc 2.29, libtorch-neuronx-lite 2.11), Python 3.13.
#
# The image is built from Ubuntu, not from an AWS Neuron image: no AWS image carries this stack. The SDK 2.34 images
# (gallery.ecr.aws/neuron/pytorch-inference-vllm-neuronx and its two siblings) ship torch 2.13 or 2.14 with
# libtorch-neuronx-lite 2.13 on Python 3.14, and TrnRT runs on libtorch-neuronx-lite 2.11 with torch 2.11 on Python 3.13.
# So the layers below put each piece in by exact version:
#   - CPython 3.13.13 from the python.org source tarball (checked by sha256), built with a shared libpython that
#     torch_xla links;
#   - the Neuron runtime and collectives from AWS's apt repository, by full version string;
#   - the EFA software from AWS's EFA installer, the step AWS's own SDK 2.34 vLLM image runs, pinned by version and sha256;
#   - every Python package from requirements/image.txt, one `--require-hashes` install: the Neuron wheels by exact URL
#     on https://pip.repos.neuron.amazonaws.com (never by name: PyPI has unrelated packages called nki, neuronx-cc and
#     libtorch-neuronx-lite), CPU torch 2.11.0 from the PyTorch CPU index, the rest from PyPI;
#   - TrnRT itself, without dependencies, and docker/check_image.py, which fails the build when a piece is missing.
#
# Build from the root of this repository:
#   docker build -f docker/Dockerfile \
#     --build-arg TRNRT_VERSION=<trnrt/__init__.py __version__> --build-arg TRNRT_REVISION=<git commit> \
#     -t trnrt:<version> .
#
# Ubuntu is pinned by digest (the linux/amd64 digest of ubuntu:24.04), so is every download by hash or exact version.
ARG UBUNTU_IMAGE=ubuntu:24.04
ARG UBUNTU_DIGEST=sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

FROM ${UBUNTU_IMAGE}@${UBUNTU_DIGEST} AS python-build

ENV DEBIAN_FRONTEND=noninteractive
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl xz-utils build-essential \
      libssl-dev libffi-dev zlib1g-dev libbz2-dev liblzma-dev libsqlite3-dev libreadline-dev libncurses-dev \
      uuid-dev libexpat1-dev libgdbm-dev \
 && rm -rf /var/lib/apt/lists/*

ARG PYTHON_VERSION=3.13.13
ARG PYTHON_SHA256=2ab91ff401783ccca64f75d10c882e957bdfd60e2bf5a72f8421793729b78a71
WORKDIR /build
# --enable-shared with an rpath: torch_xla loads libpython3.13.so. --enable-optimizations and --with-lto: the usual
# release build (about 4 minutes on 96 cores).
RUN curl -fsSLO "https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tar.xz" \
 && echo "${PYTHON_SHA256}  Python-${PYTHON_VERSION}.tar.xz" | sha256sum -c - \
 && tar -xf "Python-${PYTHON_VERSION}.tar.xz" \
 && cd "Python-${PYTHON_VERSION}" \
 && ./configure --prefix=/opt/python --enable-shared --enable-optimizations --with-lto LDFLAGS="-Wl,-rpath=/opt/python/lib" \
 && make -j"$(nproc)" \
 && make install \
 && /opt/python/bin/python3 -m ensurepip --upgrade \
 && ln -s python3 /opt/python/bin/python \
 && ln -s pip3 /opt/python/bin/pip


FROM ${UBUNTU_IMAGE}@${UBUNTU_DIGEST}

ARG UBUNTU_IMAGE
ARG UBUNTU_DIGEST
ARG TRNRT_VERSION
ARG TRNRT_REVISION

LABEL org.opencontainers.image.title="TrnRT" \
      org.opencontainers.image.description="GLM-5.3-Flash inference on AWS Trainium2" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${TRNRT_VERSION}" \
      org.opencontainers.image.revision="${TRNRT_REVISION}" \
      org.opencontainers.image.base.name="${UBUNTU_IMAGE}" \
      org.opencontainers.image.base.digest="${UBUNTU_DIGEST}"

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PYTHONUNBUFFERED=1

# The libraries CPython's shared build links, plus what the Neuron apt repository and the EFA installer need; libarchive13t64,
# which neuronx-cc's backend loads (its compiles fail without it); and git, which the tests in the image
# (docker run --entrypoint python trnrt -m pytest) run against the mounted checkout.
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg gcc libc6-dev libarchive13t64 git \
      libssl3t64 libffi8 zlib1g libbz2-1.0 liblzma5 libsqlite3-0 libreadline8t64 libncursesw6 libuuid1 libexpat1 libgdbm6t64 \
 && rm -rf /var/lib/apt/lists/*

# The Neuron runtime, collectives (libnrt, libnccom) and tools (neuron-ls, which trnrt's engine start checks run) from AWS's apt
# repository for Ubuntu 24.04 (noble), by full version. The libraries land in /opt/aws/neuron/lib, the tools in /opt/aws/neuron/bin.
ARG NEURON_RUNTIME_VERSION=2.36.8.0-bc66b3e06
ARG NEURON_COLLECTIVES_VERSION=2.36.0.0-b015ace79
ARG NEURON_TOOLS_VERSION=2.34.29.0-c71b80fa5
RUN mkdir -p /etc/apt/keyrings \
 && curl -fsSL https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | gpg --dearmor > /etc/apt/keyrings/neuron.gpg \
 && echo "deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com noble main" > /etc/apt/sources.list.d/neuron.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      "aws-neuronx-runtime-lib=${NEURON_RUNTIME_VERSION}" "aws-neuronx-collectives=${NEURON_COLLECTIVES_VERSION}" \
      "aws-neuronx-tools=${NEURON_TOOLS_VERSION}" \
 && rm -rf /var/lib/apt/lists/*

# The EFA software, the step AWS's SDK 2.34 vLLM image runs (aws-neuron/deep-learning-containers,
# vllm/inference/0.32.0.1.3.0/Dockerfile.neuronx at commit 971aad29e478dbafd04b274ed480074e20663b04): the same installer
# flags (-y -g --skip-kmod --skip-limit-conf --no-verify: no kernel module, no limits changes, the host owns those), and the
# same library paths below. AWS fetches `aws-efa-installer-latest`, which on 2026-12-07 is 1.52.0; this pins that
# version by sha256 in place of its signature check.
ARG EFA_VERSION=1.52.0
ARG EFA_SHA256=e44af72a7916c0f2820393985d45ce9f791598a37c3b19d0dcdea7a22981b569
WORKDIR /tmp/efa
RUN apt-get update \
 && curl -fsSLO "https://efa-installer.amazonaws.com/aws-efa-installer-${EFA_VERSION}.tar.gz" \
 && echo "${EFA_SHA256}  aws-efa-installer-${EFA_VERSION}.tar.gz" | sha256sum -c - \
 && tar -xf "aws-efa-installer-${EFA_VERSION}.tar.gz" \
 && cd aws-efa-installer \
 && ./efa_installer.sh -y -g --skip-kmod --skip-limit-conf --no-verify \
 && cd / && rm -rf /tmp/efa /var/lib/apt/lists/* \
 && apt-get clean

COPY --from=python-build /opt/python /opt/python
ENV PATH=/opt/python/bin:/opt/aws/neuron/bin:/opt/amazon/efa/bin:$PATH \
    LD_LIBRARY_PATH=/opt/aws/neuron/lib:/opt/amazon/efa/lib:/opt/amazon/efa/lib64

# Every Python package, hash-locked. --no-deps: the lock holds the whole closure; --only-binary: nothing is built here;
# --no-cache-dir: no pip cache in the layer. `pip check` and the version print make a wrong or partial install fail the build
# here (the Neuron wheels are installed from exact URLs; PyPI's own nki is 0.0.1).
COPY requirements/image.txt /tmp/image.txt
RUN pip install --no-cache-dir --no-deps --require-hashes --only-binary=:all: -r /tmp/image.txt \
 && pip check \
 && rm /tmp/image.txt

COPY . /opt/trnrt

# --no-deps: the lock above holds everything TrnRT imports; --no-build-isolation: build with the lock's own setuptools
# instead of fetching one; --no-cache-dir: no pip cache in the layer.
RUN test -n "${TRNRT_VERSION}" && test -n "${TRNRT_REVISION}" \
    || { echo "build with --build-arg TRNRT_VERSION=... --build-arg TRNRT_REVISION=..." >&2; exit 1; } \
 && pip install --no-cache-dir --no-deps --no-build-isolation /opt/trnrt \
 && rm -rf /opt/trnrt/build /opt/trnrt/trnrt.egg-info \
 && find /opt/trnrt -name __pycache__ -type d -prune -exec rm -rf {} + \
 && TRNRT_VERSION="${TRNRT_VERSION}" python /opt/trnrt/docker/check_image.py

ENV TRNRT_VERSION=${TRNRT_VERSION}
WORKDIR /opt/trnrt
EXPOSE 8000
ENTRYPOINT ["python", "-m", "trnrt"]
CMD ["--help"]
