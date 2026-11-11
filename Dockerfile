FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt

WORKDIR /opt

COPY requirements_api.txt /tmp/requirements_api.txt
RUN pip install --no-cache-dir -r /tmp/requirements_api.txt

COPY tracking_api/ /opt/tracking_api/

EXPOSE 8000
CMD ["python", "-m", "tracking_api.main"]
