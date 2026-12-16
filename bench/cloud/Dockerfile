# Portable benchmark image: the same smoke / benchmark run on any Linux box (x86-64 or arm64).
#
#   docker build -f bench/cloud/Dockerfile --build-arg GIT_REV=$(git rev-parse --short HEAD) \
#       -t ultrafine-bench .                                                            # this checkout
#   docker build -f bench/cloud/Dockerfile --build-arg SOURCE=pypi --build-arg VERSION=0.2.0 \
#       -t ultrafine-bench:0.2.0 .                                                      # a release
#   docker run --rm -v $PWD/bench/cache:/data:ro -v $PWD/bench-out:/out ultrafine-bench
#
# SOURCE=local builds the wheel from the checkout the way a user gets it from pip: a generic
# release build, SIMD tier picked at run time (no `target-cpu=native`; set RUSTFLAGS to compare).
FROM python:3.12-slim-bookworm

ARG SOURCE=local
ARG VERSION=
ARG RUSTFLAGS=
# Commit the image was built from (`.git` is not in the context): --build-arg GIT_REV=$(git rev-parse --short HEAD)
ARG GIT_REV=unknown
ARG RUST_VERSION=1.100.1
ARG UV_VERSION=0.13.13

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl util-linux \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/root/.cargo/bin:$PATH
RUN pip install --no-cache-dir uv==${UV_VERSION} \
    && uv pip install --system --no-cache numpy psutil maturin

WORKDIR /src
COPY . /src
RUN if [ "$SOURCE" = "local" ]; then \
        curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain ${RUST_VERSION} \
        && RUSTFLAGS="${RUSTFLAGS}" maturin build --release --manifest-path python/Cargo.toml --out /wheels \
        && uv pip install --system --no-cache /wheels/*.whl; \
    elif [ "$SOURCE" = "pypi" ]; then \
        uv pip install --system --no-cache "ultrafine-vec==${VERSION:?set VERSION for SOURCE=pypi}"; \
    else echo "SOURCE must be local or pypi" >&2; exit 1; fi \
    && echo "source=${SOURCE} rev=${GIT_REV} version=${VERSION} rustflags=${RUSTFLAGS}" > /build-info.txt

ENV DATA=/data OUT=/out CORES=4
ENTRYPOINT ["bash", "bench/cloud/smoke.sh"]
