# Image for HypoTrek's optional container sandbox (settings.sandbox_backend = "docker").
#
#   docker build -t hypotrek-sandbox:latest -f docker/Dockerfile .
#
# Experiment code runs in it with no network, a read-only root filesystem and only its own
# run directory mounted. Install here every package that experiment code may import: the
# container cannot download anything at run time. The image's HypoTrek version should match
# the host's, because the host and the container exchange files in HypoTrek's own format.
FROM python:3.12-slim

ARG EXTRAS=boosting
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

# Install the versions pinned in uv.lock: the host and the container exchange pickled pandas and
# numpy objects, which need matching library versions.
COPY pyproject.toml uv.lock README.md LICENSE /src/
COPY src /src/src
RUN pip install uv     && cd /src     && uv export --frozen --no-dev --no-emit-project --no-hashes --extra lab --extra ${EXTRAS} > /tmp/requirements.txt     && pip install -r /tmp/requirements.txt     && pip install --no-deps /src     && pip uninstall -y uv     && rm -rf /src /tmp/requirements.txt

# Run as an unprivileged user by default; the worker also passes the host user on Linux/macOS.
RUN useradd --create-home --uid 10001 sandbox
USER sandbox
WORKDIR /io
