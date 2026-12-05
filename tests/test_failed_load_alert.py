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


# A verify_claims run that fails outside the claims (here: its step cannot get a
# database client at all) must raise no failed-load alert: no row, no webhook.
# Stub database and a recording webhook, so nothing real is touched.
VERIFY_FAILED_IN_CONTAINER = """
import json
from dagster import (DagsterEventType, DagsterInstance, Definitions,
                     build_run_status_sensor_context)
from pipeline import alerts
from pipeline.definitions import (ClickHouse, claim_checks, send_failure_alert,
                                  stored_option_quotes, verify_claims)

class Broken(ClickHouse):
    @property
    def client(self):
        raise RuntimeError("no database client")

class Stub:
    def command(self, sql): pass
    def insert(self, *a, **k): pass

posted, factory_calls = [], []
alerts.post_webhook = lambda url, text, **kw: posted.append(text)
defs = Definitions(
    assets=[stored_option_quotes], asset_checks=[claim_checks], jobs=[verify_claims],
    resources={"clickhouse": Broken(host="x", username="x", password="x")},
)
instance = DagsterInstance.ephemeral()
r = defs.get_job_def("verify_claims").execute_in_process(
    instance=instance, raise_on_error=False)
run = instance.get_run_by_id(r.run_id)
failed = instance.all_logs(r.run_id, of_type=DagsterEventType.RUN_FAILURE)
context = build_run_status_sensor_context(
    sensor_name="alert_on_failed_load", dagster_event=failed[-1].dagster_event,
    dagster_instance=instance, dagster_run=run,
).for_run_failure()
send_failure_alert(context, lambda: (factory_calls.append(1), Stub())[1],
                   table="market.never_written", webhook_url="https://hooks.example.invalid/x")
print("RESULT " + json.dumps({"success": r.success, "job": run.job_name,
      "factory_calls": len(factory_calls), "posted": posted}))
"""


def test_failed_verify_claims_run_raises_no_load_alert():
    p = run_in_container(VERIFY_FAILED_IN_CONTAINER, timeout=RUN_TIMEOUT)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-1500:]!r}"
    r = json.loads(lines[-1][len("RESULT ") :])
    assert (r["success"], r["job"]) == (False, "verify_claims"), r
    assert r["factory_calls"] == 0, "an alert row was written for a verify_claims run"
    assert r["posted"] == [], f"a webhook was posted: {r['posted']}"


# Runs launched from the asset page go through Dagster's implicit asset job. A
# run of only the claim checks loads nothing, so its failure raises no load
# alert; a run that materializes option_quotes still does. The runs are created
# and failed on a throw-away instance without executing anything.
IMPLICIT_JOB_IN_CONTAINER = """
import json
from dagster import (AssetKey, DagsterEventType, DagsterInstance, Definitions,
                     build_run_status_sensor_context)
from pipeline import alerts
from pipeline.definitions import (CHECK_DESCRIPTIONS, ClickHouse, claim_checks,
                                  load_option_quotes, option_quotes,
                                  send_failure_alert, stored_option_quotes)

class Stub:
    def command(self, sql): pass
    def insert(self, *a, **k): pass

posted, factory_calls = [], []
alerts.post_webhook = lambda url, text, **kw: posted.append(text)
defs = Definitions(
    assets=[option_quotes, stored_option_quotes], asset_checks=[claim_checks],
    jobs=[load_option_quotes],
    resources={"clickhouse": ClickHouse(host="x", username="x", password="x")},
)
instance = DagsterInstance.ephemeral()
load_job = defs.resolve_job_def("load_option_quotes")
job = defs.resolve_implicit_global_asset_job_def()

def failed_run(assets, checks, job_def=job, tags=None):
    run = instance.create_run_for_job(job_def, tags=tags)
    instance.report_run_failed(run, "failed before any step")
    # As the asset page records it: the selection is on the run itself.
    run = run._replace(
        asset_selection=None if assets is None else frozenset(assets),
        asset_check_selection=None if checks is None else frozenset(checks))
    failed = instance.all_logs(run.run_id, of_type=DagsterEventType.RUN_FAILURE)
    context = build_run_status_sensor_context(
        sensor_name="alert_on_failed_load", dagster_event=failed[-1].dagster_event,
        dagster_instance=instance, dagster_run=run,
    ).for_run_failure()
    before = (len(factory_calls), len(posted))
    send_failure_alert(context, lambda: (factory_calls.append(1), Stub())[1],
                       table="market.never_written",
                       webhook_url="https://hooks.example.invalid/x")
    return {"job": run.job_name, "rows": len(factory_calls) - before[0],
            "posts": len(posted) - before[1]}

oq_checks = [k for k in job.asset_layer.asset_graph.asset_check_keys
             if k.asset_key == option_quotes.key]
assert len(oq_checks) == len(CHECK_DESCRIPTIONS) > 0, oq_checks
print("RESULT " + json.dumps({
    # As Dagster 1.13 stores them (read from the owner's runs and from the job
    # snapshot of a check-only subset): the UI's check-only run has an EMPTY asset
    # selection, a backfill's partition runs select option_quotes with no
    # checks, a scheduled load selects nothing at all.
    "checks_only": failed_run(frozenset(), set(claim_checks.check_keys)),
    "load": failed_run({AssetKey("option_quotes")}, None),
    "backfill": failed_run({AssetKey("option_quotes")}, None,
                           tags={"dagster/backfill": "abc"}),
    "scheduled": failed_run(None, None, load_job,
                            {"dagster/schedule_name": "load_each_trading_day"}),
    # Shapes Dagster is not seen to store but could: the load job with its own
    # checks selected, or checks of both assets, must still alert.
    "load_job_own_checks": failed_run(None, set(oq_checks), load_job),
    "implicit_own_checks": failed_run(frozenset(), set(oq_checks)),
    "mixed_checks": failed_run(frozenset(),
                               set(oq_checks) | set(claim_checks.check_keys)),
    "nothing_selected": failed_run(frozenset(), frozenset()),
}))
"""


def test_failed_check_only_run_from_the_asset_page_raises_no_load_alert():
    p = run_in_container(IMPLICIT_JOB_IN_CONTAINER, timeout=RUN_TIMEOUT)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-1500:]!r}"
    r = json.loads(lines[-1][len("RESULT ") :])
    assert r["checks_only"] == {"job": "__ASSET_JOB", "rows": 0, "posts": 0}, r
    alerted = {"job": "__ASSET_JOB", "rows": 1, "posts": 1}
    assert r["load"] == alerted, r
    assert r["backfill"] == alerted, r
    assert r["scheduled"] == {"job": "load_option_quotes", "rows": 1, "posts": 1}, r
    assert r["load_job_own_checks"] == {
        "job": "load_option_quotes",
        "rows": 1,
        "posts": 1,
    }, r
    assert r["implicit_own_checks"] == alerted, r
    assert r["mixed_checks"] == alerted, r
    assert r["nothing_selected"] == alerted, r
