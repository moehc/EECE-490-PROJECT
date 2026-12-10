# OPCA images, built from this source tree with no download of source code: run
# scripts/vendor_deps.sh first (third_party/ must be present; the build fails otherwise).
#
#   CPU:   docker build -f deploy/docker/Dockerfile --target inferd   -t opca/inferd:cpu .
#          docker build -f deploy/docker/Dockerfile --target services -t opca/services .
#   CUDA:  docker build -f deploy/docker/Dockerfile --target inferd -t opca/inferd:cuda \
#              --build-arg PRESET=cuda-portable \
#              --build-arg BUILD_BASE=nvidia/cuda:12.8.1-devel-ubuntu24.04 \
#              --build-arg RUNTIME_BASE=nvidia/cuda:12.8.1-runtime-ubuntu24.04 .
# deploy/compose.yaml builds both with the right arguments.
#
# Images: no compilers, no package manager caches, no shell needed at run time, uid 10001, no
# capabilities (compose drops them), read-only root filesystem (compose), weights and configuration
# mounted read-only.

ARG BUILD_BASE=ubuntu:24.04
ARG RUNTIME_BASE=ubuntu:24.04
ARG SERVICES_BASE=ubuntu:24.04

# ---- build ----
FROM ${BUILD_BASE} AS build
ARG PRESET=cpu
ARG NATIVE=OFF
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake ninja-build g++ git libssl-dev libsqlite3-dev ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN test -f third_party/llama_cpp/CMakeLists.txt \
    || { echo "third_party/ is missing: run scripts/vendor_deps.sh before building the image" >&2; exit 1; }
# GGML_NATIVE=OFF by default: the image runs on any x86-64 CPU (NATIVE=ON for the build host's own CPU).
RUN cmake --preset "${PRESET}" -DOPCA_BUILD_TESTS=OFF -DGGML_NATIVE="${NATIVE}" \
 && cmake --build --preset "${PRESET}" --parallel \
 && cmake --install "build/${PRESET}" --prefix /opt/opca --strip

# ---- opca-inferd (CPU, or CUDA with the CUDA runtime base) ----
FROM ${RUNTIME_BASE} AS inferd
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends libssl3t64 libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin opca
COPY --from=build /opt/opca/bin/opca-inferd /usr/local/bin/
USER 10001:10001
EXPOSE 8081
ENTRYPOINT ["/usr/local/bin/opca-inferd"]
CMD ["--config", "/etc/opca/inferd.toml"]

# ---- gateway, context engine, review service and the tools ----
FROM ${SERVICES_BASE} AS services
ENV DEBIAN_FRONTEND=noninteractive
# git: the context engine reads repository mirrors with git plumbing and the review service checks
# patches with git apply --check; clang-tidy and cppcheck: review analyzers.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libssl3t64 libsqlite3-0 libgomp1 git clang-tidy cppcheck \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin opca \
 && mkdir -p /var/lib/opca/index /var/log/opca \
 && chown 10001:10001 /var/lib/opca/index /var/log/opca \
 && chmod 0700 /var/lib/opca/index /var/log/opca
# (A new named volume takes the owner and mode of the directory it is mounted on: the index and the
# audit log stay writable by the service user only.)
COPY --from=build /opt/opca/bin/opca-gatewayd /opt/opca/bin/opca-contextd /opt/opca/bin/opca-reviewd \
     /opt/opca/bin/opca-keys /opt/opca/bin/opca-ca /opt/opca/bin/opca-redact /opt/opca/bin/opca-exec /usr/local/bin/
USER 10001:10001
