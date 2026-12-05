"""The daily schedule and the load's retry policy, run in the dagster container.

Needs the running stack (docker compose up); without it the tests are skipped,
and a skip is not a pass. Nothing here launches a run on the owner's Dagster or
touches ClickHouse: the schedule is only evaluated, and the retry runs use a
throw-away in-memory instance with a stub database.
"""

import datetime as dt
import json

from container import run_in_container

# Evaluates the schedule at 00:05 New York time on every day from FIRST_TICK to
# LAST_TICK and prints what each tick asks for.
SCHEDULE_SCRIPT = """
import datetime as dt, json, sys, warnings
from zoneinfo import ZoneInfo
from dagster import DagsterInstance, build_schedule_context
from pipeline.definitions import defs

warnings.simplefilter("ignore")
repo = defs.get_repository_def()
s = repo.get_schedule_def("load_each_trading_day")
sensor = repo.get_sensor_def("alert_on_failed_load")
job = repo.get_job("load_option_quotes")
ny = ZoneInfo("America/New_York")
instance = DagsterInstance.ephemeral()
first, last = dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2])
ticks = {}
d = first
while d <= last:
    t = dt.datetime(d.year, d.month, d.day, 0, 5, tzinfo=ny)
    r = s.evaluate_tick(build_schedule_context(instance=instance, scheduled_execution_time=t))
    ticks[d.isoformat()] = [
        {"partition": q.partition_key, "run_key": q.run_key, "job": q.job_name or s.job_name}
        for q in (r.run_requests or [])
    ]
    d += dt.timedelta(days=1)
print("RESULT " + json.dumps({
    "cron": s.cron_schedule, "tz": s.execution_timezone,
    "schedule_status": s.default_status.value, "schedule_description": s.description,
    "schedule_job": s.job_name,
    "sensor_status": sensor.default_status.value, "sensor_description": sensor.description,
    "sensor_resources": sorted(sensor.required_resource_keys),
    "job_description": job.description,
    "ticks": ticks,
}))
"""

FIRST_TICK = dt.date(2025, 12, 29)
LAST_TICK = dt.date(2027, 1, 10)

# NYSE's full-day closures in the ticks' span (tests/test_market_holidays.py).
HOLIDAYS = {
    dt.date.fromisoformat(d)
    for d in [
        "2026-01-01",
        "2026-01-19",
        "2026-02-16",
        "2026-04-03",
        "2026-05-25",
        "2026-06-19",
        "2026-07-03",
        "2026-09-07",
        "2026-11-26",
        "2026-12-25",
        "2027-01-01",
    ]
}


def _trading_day(d):
    return d.weekday() < 5 and d not in HOLIDAYS


def _result(p):
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-1500:]!r}"
    return json.loads(lines[-1][len("RESULT ") :])


def _schedule():
    return _result(
        run_in_container(SCHEDULE_SCRIPT, FIRST_TICK.isoformat(), LAST_TICK.isoformat())
    )


def test_schedule_loads_each_trading_day_once_the_day_is_over():
    r = _schedule()
    assert (r["cron"], r["tz"]) == ("5 0 * * *", "America/New_York"), r
    assert r["schedule_status"] == "RUNNING"
    assert r["schedule_job"] == "load_option_quotes"
    ticks = r["ticks"]

    # The examples: Friday 4 December is loaded early on Saturday; the Sunday and
    # Monday ticks ask for nothing; Tuesday's asks for Monday.
    one = {
        "partition": "2026-12-04",
        "run_key": "2026-12-04",
        "job": "load_option_quotes",
    }
    assert ticks["2026-12-05"] == [one]
    assert ticks["2026-12-06"] == []
    assert ticks["2026-12-07"] == []
    assert [q["partition"] for q in ticks["2026-12-08"]] == ["2026-12-07"]
    # Before the first partition (2026-01-01) there is nothing to load, and
    # 2026-01-01 is New Year's Day, so the first request is for 2 January.
    assert ticks["2025-12-29"] == ticks["2025-12-31"] == ticks["2026-01-01"] == []
    assert ticks["2026-01-02"] == []
    assert [q["partition"] for q in ticks["2026-01-03"]] == ["2026-01-02"]

    # Every tick, including both clock changes (8 March, 1 November 2026): at
    # most one request, for the day just ended and only if it is a trading day;
    # so no weekend or holiday is ever asked for and every trading day is asked
    # for exactly once.
    requested = []
    for tick, reqs in ticks.items():
        day_before = dt.date.fromisoformat(tick) - dt.timedelta(days=1)
        expected = (
            [day_before.isoformat()]
            if _trading_day(day_before) and day_before >= dt.date(2026, 1, 1)
            else []
        )
        got = [q["partition"] for q in reqs]
        assert got == expected, (tick, got, expected)
        assert all(q["run_key"] == q["partition"] for q in reqs), (tick, reqs)
        requested += got
    trading_days = [
        d.isoformat()
        for d in (
            dt.date(2026, 1, 1) + dt.timedelta(days=i)
            for i in range((LAST_TICK - dt.date(2026, 1, 1)).days)
        )
        if _trading_day(d)
    ]
    assert requested == trading_days


def test_schedule_and_sensor_are_described_and_on():
    r = _schedule()
    assert r["schedule_description"] == (
        "Loads each trading day's quotes at 00:05 New York time, once the day is over"
    )
    assert r["sensor_status"] == "RUNNING"
    assert r["sensor_description"] == (
        "Records each failed load in market.pipeline_alerts and posts it to "
        "ALERT_WEBHOOK_URL when that is set"
    )
    assert r["sensor_resources"] == ["clickhouse"]
    assert r["job_description"] == "Loads one trading day of options quotes"


# Runs the real asset with a stub database. MODE "checks" makes the day fail its
# quality checks; MODE "transient" makes the first attempt lose its connection
# and the second succeed; MODE "down" loses it on every attempt. Prints the
# attempts made, Dagster's retry events, and the alert a failed run would raise.
RETRY_SCRIPT = """
import json, sys
from dagster import (DagsterEventType, DagsterInstance, build_run_status_sensor_context,
                     materialize)
import pipeline.definitions as d
from pipeline import publish

mode = sys.argv[1]
attempts = []

class Stub:
    def command(self, sql): pass
    def query(self, sql, parameters=None):
        class R: result_rows = [[["hot"]]]
        return R()

class StubClickHouse(d.ClickHouse):
    def client(self):
        return Stub()

def stats(ok):
    return publish.DayStats(
        rows=4_000_000 if ok else 5, crossed=0, negative=0, non_finite=0,
        underlyings=len(publish.EXPECTED_UNDERLYINGS),
        present=publish.EXPECTED_UNDERLYINGS, out_of_bounds=0, parity_breaks=0,
        order_breaks=0, convexity_breaks=0, slope_breaks=0, off_day=0,
        duplicates=0, incomplete=(), recent_days=0, recent_rows=0)

def fake_stage_check_publish(client, day, staging, batches, log, min_rows):
    attempts.append(staging)
    if mode == "checks":
        return stats(False)
    if mode == "down" or len(attempts) == 1:
        raise ConnectionRefusedError("ClickHouse is restarting")
    return stats(True)

publish.stage_check_publish = fake_stage_check_publish
d.remove_leftover_staging = lambda context, client: None
instance = DagsterInstance.ephemeral()
r = materialize(
    [d.option_quotes], partition_key="2026-01-05", instance=instance,
    resources={"clickhouse": StubClickHouse(host="x", username="x", password="x")},
    raise_on_error=False,
)
def count(t):
    return len(instance.all_logs(r.run_id, of_type=t))
alert = None
if not r.success:
    context = build_run_status_sensor_context(
        sensor_name="alert_on_failed_load",
        dagster_event=instance.all_logs(
            r.run_id, of_type=DagsterEventType.RUN_FAILURE)[-1].dagster_event,
        dagster_instance=instance, dagster_run=instance.get_run_by_id(r.run_id),
    ).for_run_failure()
    alert = d.failure_alert(context).message
print("RESULT " + json.dumps({
    "success": r.success,
    "attempts": len(attempts),
    "same_staging": len(set(attempts)) == 1,
    "retries": count(DagsterEventType.STEP_UP_FOR_RETRY),
    "failures": [e.step_failure_data.error.message.splitlines()[0]
                 for e in r.get_step_failure_events()],
    "policy": [d.LOAD_RETRY_POLICY.max_retries, d.LOAD_RETRY_POLICY.delay,
               d.LOAD_RETRY_POLICY.backoff.value],
    "alert": alert,
}))
"""


def test_day_failing_its_checks_is_not_retried():
    r = _result(run_in_container(RETRY_SCRIPT, "checks"))
    assert r["success"] is False, r
    assert r["attempts"] == 1, f"a day that failed its checks was tried again: {r}"
    assert r["retries"] == 0, r
    assert len(r["failures"]) == 1 and "failed checks" in r["failures"][0], r
    # The alert names the day and, in plain words, every check it failed.
    # (Only the row count fails: with no earlier day the day-size check passes.)
    assert r["alert"].startswith(
        "Option quotes for Monday 5 January 2026 (2026-01-05) were not loaded: "
        "the day failed its quality checks, so it was not published: "
        "At least 1,000,000 quotes. Dagster run "
    ), r


def test_passing_error_is_retried_and_the_day_then_loads():
    r = _result(run_in_container(RETRY_SCRIPT, "transient"))
    assert r["policy"] == [2, 30, "EXPONENTIAL"], r
    assert r["attempts"] == 2, f"the load was not tried again: {r}"
    assert r["retries"] == 1, r
    # The retry reuses the run's staging table name, which publish drops first.
    assert r["same_staging"] is True, r
    assert r["success"] is True, r


def test_error_that_outlasts_the_retries_fails_and_alerts_with_its_cause():
    r = _result(run_in_container(RETRY_SCRIPT, "down"))
    assert r["success"] is False, r
    assert (r["attempts"], r["retries"]) == (3, 2), r
    # Dagster reports "Exceeded max_retries"; the alert carries the cause instead.
    assert r["alert"].startswith(
        "Option quotes for Monday 5 January 2026 (2026-01-05) were not loaded: "
        "the load stopped on an error: ConnectionRefusedError: ClickHouse is restarting"
    ), r
