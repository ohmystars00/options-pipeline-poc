FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DAGSTER_HOME=/opt/dagster/home

COPY docker/dagster/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /opt/dagster/app
COPY docker/dagster/workspace.yaml /opt/dagster/app/workspace.yaml
# The instance settings sit in DAGSTER_HOME itself, so both containers read the
# same file from the image; nothing is copied at start.
COPY docker/dagster/dagster.yaml /opt/dagster/home/dagster.yaml
COPY pipeline /opt/dagster/app/pipeline

EXPOSE 3300

# The webserver. The daemon service in docker-compose.yml runs
# `dagster-daemon run` from this same image.
CMD ["dagster-webserver", "-h", "0.0.0.0", "-p", "3300", "-w", "/opt/dagster/app/workspace.yaml"]
