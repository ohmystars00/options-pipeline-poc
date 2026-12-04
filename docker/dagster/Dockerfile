FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DAGSTER_HOME=/opt/dagster/home

COPY docker/dagster/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /opt/dagster/app
COPY docker/dagster/workspace.yaml /opt/dagster/app/workspace.yaml
COPY docker/dagster/dagster.yaml /opt/dagster/dagster.yaml
COPY pipeline /opt/dagster/app/pipeline

EXPOSE 3300

CMD ["sh", "-c", "cp /opt/dagster/dagster.yaml \"$DAGSTER_HOME/dagster.yaml\" && exec dagster dev -h 0.0.0.0 -p 3300 -w /opt/dagster/app/workspace.yaml"]
