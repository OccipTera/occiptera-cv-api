# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt \
    UPLOAD_DIR=/data/uploads \
    TRACKING_JOBS_DIR=/data/jobs

# Run as an unprivileged user; /data is the only writable location.
RUN useradd --uid 10001 --create-home app \
    && mkdir -p /data/uploads /data/jobs \
    && chown -R app /data

WORKDIR /opt

COPY requirements_api.txt /tmp/requirements_api.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements_api.txt

# Shared packages the API imports. Tests are excluded by .dockerignore.
COPY common_logging/ /opt/common_logging/
COPY auth_core/ /opt/auth_core/
COPY foundry_api/ /opt/foundry_api/

LABEL org.opencontainers.image.title="cv-foundry-api"

USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"
CMD ["python", "-m", "foundry_api.main"]
