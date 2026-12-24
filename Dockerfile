# syntax=docker/dockerfile:1.7

# The shared core package (occiptera-cv-core), built into /core. With a build context named core-src (the monorepo and
# local builds: --build-context core-src=<core checkout>) it is installed from that folder; without one it is installed from
# the release tag pinned in requirements_core.txt, using a read token passed as the BuildKit secret "core_token".
FROM scratch AS core-src
FROM python:3.12-slim AS core
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements_core.txt /tmp/requirements_core.txt
RUN --mount=type=secret,id=core_token --mount=type=bind,from=core-src,target=/src/core,rw \
    set -eu; \
    if [ -f /src/core/pyproject.toml ]; then \
        pip install --no-cache-dir --no-deps --target /core /src/core; \
    else \
        git config --global url."https://x-access-token:$(cat /run/secrets/core_token)@github.com/".insteadOf "https://github.com/"; \
        pip install --no-cache-dir --no-deps --target /core -r /tmp/requirements_core.txt; \
    fi

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt \
    UPLOAD_DIR=/data/uploads

# Run as an unprivileged user; /data is the only writable location.
RUN useradd --uid 10001 --create-home app \
    && mkdir -p /data/uploads /data/jobs \
    && chown -R app /data

WORKDIR /opt

# Every package, direct and indirect, at an exact version with its hash: a changed or swapped file fails the build.
# Regenerate after editing requirements_api.txt (the command is at the top of that file).
COPY requirements_api.lock /tmp/requirements_api.lock
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --require-hashes --no-deps -r /tmp/requirements_api.lock

# Tests are excluded by .dockerignore.
# The shared core package (queue, blob, settings, domain, auth, logging), built in the "core" stage above.
COPY --from=core /core/ /opt/
COPY occiplab_api/ /opt/occiplab_api/
# No local defaults in the image: the package's appsettings.json points at the emulators and is left out of the build. A
# container takes its settings from its environment and the settings store only.
COPY appsettings.image.json /opt/occiplab_api/appsettings.json

LABEL org.opencontainers.image.title="occiplab-api"

USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"
CMD ["python", "-m", "occiplab_api.main"]
