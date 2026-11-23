# syntax=docker/dockerfile:1.7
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
# The shared core package (queue, blob, settings, domain, auth, logging).
COPY packages/cvf_core/cvf_core/ /opt/cvf_core/
COPY foundry_api/ /opt/foundry_api/

LABEL org.opencontainers.image.title="cv-foundry-api"

USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"
CMD ["python", "-m", "foundry_api.main"]
