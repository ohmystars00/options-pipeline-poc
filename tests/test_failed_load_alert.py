"""A real failed load raises a real alert row, run in the dagster container.

Needs the running stack (docker compose up); without it the test is skipped,
and a skip is not a pass. The failing run is produced as in
test_failed_day_checks.py: an unloaded old day with the row bar raised out of
reach, on a throw-away in-memory Dagster instance, never the owner's. The
sensor's own code then writes the alert to a table this test creates and drops,
so market.pipeline_alerts is never touched, and it is given no webhook, so
nothing is posted to the owner's channel.
"""

import json
import sys
import uuid

import pytest
from container import ROOT, run_in_container
from test_failed_day_checks import (  # noqa: F401 - `stack` is a fixture
    RUN_TIMEOUT,
    _ch,
    _live_state,
    _owner_dagster_state,
    _unloaded_old_day,
    stack,
)

sys.path.insert(0, ROOT)

from pipeline import alerts

pytestmark = pytest.mark.usefixtures("stack")

IN_CONTAINER = """
import json, os, sys
from dagster import (DagsterEventType, DagsterInstance, build_run_status_sensor_context,
                     materialize)
from pipeline.definitions import ClickHouse, option_quotes, send_failure_alert

day, table = sys.argv[1], sys.argv[2]
clickhouse = ClickHouse(
    host=os.environ["CLICKHOUSE_HOST"], port=int(os.environ["CLICKHOUSE_PORT"]),
    username=os.environ["CLICKHOUSE_USER"], password=os.environ["CLICKHOUSE_PASSWORD"])
instance = DagsterInstance.ephemeral()
r = materialize(
    [option_quotes], partition_key=day, resources={"clickhouse": clickhouse},
    instance=instance, raise_on_error=False,
    run_config={"ops": {"option_quotes": {"config": {"min_rows": 10_000_000_000}}}},
)
run = instance.get_run_by_id(r.run_id)
failed = instance.all_logs(r.run_id, of_type=DagsterEventType.RUN_FAILURE)
context = build_run_status_sensor_context(
    sensor_name="alert_on_failed_load", dagster_event=failed[-1].dagster_event,
    dagster_instance=instance, dagster_run=run,
).for_run_failure()
send_failure_alert(context, clickhouse.client, table=table, webhook_url="")
print("RESULT " + json.dumps({
    "success": r.success, "run_id": r.run_id, "job": run.job_name,
    "retries": len(instance.all_logs(r.run_id, of_type=DagsterEventType.STEP_UP_FOR_RETRY)),
}))
"""


def _real_alert_rows():
    """Rows in the real alerts table, or None when it does not exist yet."""
    if _ch("EXISTS TABLE market.pipeline_alerts") != "1":
        return None
    return _ch("SELECT count(), max(alerted_at) FROM market.pipeline_alerts")


def test_failed_load_writes_an_alert_row():
    day = _unloaded_old_day()
    table = f"market.pipeline_alerts_test_{uuid.uuid4().hex[:12]}"
    live_before = _live_state(day)
    real_before = _real_alert_rows()
    dagster_before = _owner_dagster_state()
    try:
        p = run_in_container(IN_CONTAINER, day, table, timeout=RUN_TIMEOUT)
        lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
        assert lines, f"no result from the container: {(p.stdout + p.stderr)[-1500:]!r}"
        r = json.loads(lines[-1][len("RESULT ") :])
        assert r["success"] is False, "the bad day's run did not fail"
        assert r["retries"] == 0, "a day that failed its checks was retried"

        rows = _ch(
            f"SELECT run_id, day, job, message, "
            f"dateDiff('second', alerted_at, now64(3)) FROM {table} FORMAT JSONCompact"
        )
        data = json.loads(rows)["data"]
        assert len(data) == 1, data
        run_id, got_day, job, message, age = data[0]
        assert (run_id, got_day, job) == (r["run_id"], day, r["job"])
        assert 0 <= int(age) < 3600, age
        assert message.startswith(
            f"Option quotes for {alerts.describe_day(day)} were not loaded: "
            "the day failed its quality checks, so it was not published: "
            "At least 1,000,000 quotes."
        ), message
        assert r["run_id"] in message, message
    finally:
        # Only ever the table this test made.
        assert table.startswith("market.pipeline_alerts_test_")
        _ch(f"DROP TABLE IF EXISTS {table} SYNC")
    assert _live_state(day) == live_before, f"live table changed for {day}"
    assert _real_alert_rows() == real_before, "market.pipeline_alerts changed"
    assert _owner_dagster_state() == dagster_before, (
        "the owner's Dagster history changed"
    )
