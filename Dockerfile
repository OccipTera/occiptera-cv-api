FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt

WORKDIR /opt

COPY requirements_api.txt /tmp/requirements_api.txt
RUN pip install --no-cache-dir -r /tmp/requirements_api.txt

# Shared packages the API imports (the common logging client + the shared
# auth pipeline). The API is a thin adapter over auth_core and a consumer of
# common_logging — it no longer hosts the log gateway (that is now an
# independent service, see Dockerfile.log-gateway).
COPY common_logging/ /opt/common_logging/
COPY auth_core/ /opt/auth_core/
COPY tracking_api/ /opt/tracking_api/

EXPOSE 8000
CMD ["python", "-m", "tracking_api.main"]
