"""A day that fails a quality check, driven through a real Dagster run.

Needs the running stack (docker compose up) on localhost: Dagster on :3300 and
ClickHouse on :8123. Without it the test is skipped, and a skip is not a pass.
The failure is forced by a run-config override of the row threshold, so the
production default (1,000,000) is untouched.

The run happens inside the dagster container against a throw-away in-memory
Dagster instance, never the owner's: a failed run there would mark the day
FAILED on the Dagster page for good. The test asserts that page is unchanged.
"""

import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import pytest
from container import NOT_PASSED, ROOT, run_in_container

sys.path.insert(0, ROOT)

from pipeline.market_calendar import is_trading_day

DAGSTER = "http://localhost:3300"
CLICKHOUSE = "http://localhost:8123"
RUN_TIMEOUT = 15 * 60

# Runs in the dagster container (which has the pipeline code) on stdin.
IN_CONTAINER = """
import json, os, sys
from dagster import DagsterInstance, materialize
from pipeline.definitions import ClickHouse, option_quotes

day, min_rows = sys.argv[1], int(sys.argv[2])
resources = {"clickhouse": ClickHouse(
    host=os.environ["CLICKHOUSE_HOST"], port=int(os.environ["CLICKHOUSE_PORT"]),
    username=os.environ["CLICKHOUSE_USER"], password=os.environ["CLICKHOUSE_PASSWORD"])}
instance = DagsterInstance.ephemeral()
r = materialize(
    [option_quotes], partition_key=day, resources=resources,
    instance=instance, raise_on_error=False,
    run_config={"ops": {"option_quotes": {"config": {"min_rows": min_rows}}}},
)
print("RESULT " + json.dumps({
    "success": r.success,
    "checks": {e.check_name: e.passed for e in r.get_asset_check_evaluations()},
    "sweep_log": [e.user_message for e in instance.all_logs(r.run_id)
                  if "leftover staging" in e.user_message],
}))
"""

CHECKS = {
    "at_least_a_million_rows": False,  # the threshold is raised above any real day
    "bid_not_above_ask": True,
    "no_negative_prices": True,
    "prices_are_finite_numbers": True,
    "prices_within_no_arbitrage_bounds": True,
    "put_call_parity_holds": True,
    "prices_ordered_across_strikes": True,
    "prices_convex_across_strikes": True,
    "every_underlying_present": True,
    # the day is a full generated day, so it is never short of earlier days
    "day_size_near_recent_days": True,
}


def _env():
    out = {}
    with open(os.path.join(ROOT, ".env")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _ch(sql):
    e = _env()
    q = urllib.parse.urlencode(
        {"user": e["CLICKHOUSE_USER"], "password": e["CLICKHOUSE_PASSWORD"]}
    )
    req = urllib.request.Request(f"{CLICKHOUSE}/?{q}", data=sql.encode(), method="POST")
    return urllib.request.urlopen(req, timeout=120).read().decode().strip()


def _gql(query, variables=None):
    req = urllib.request.Request(
        DAGSTER + "/graphql",
        data=json.dumps({"query": query, "variables": variables or {}}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        body = json.loads(urllib.request.urlopen(req, timeout=120).read())
    except urllib.error.HTTPError as ex:
        pytest.fail(f"Dagster refused the request: {ex.read()[:500]!r}")
    assert not body.get("errors"), body["errors"]
    return body["data"]


@pytest.fixture(scope="module")
def stack():
    try:
        _env()
        _ch("SELECT 1")
        _gql("{ version }")
    except (OSError, KeyError) as ex:
        pytest.skip(f"{NOT_PASSED}the stack is not reachable ({type(ex).__name__}).")


def _unloaded_old_day():
    """A trading day at least 60 days old that has no rows in the live table."""
    d = dt.datetime.now(ZoneInfo("America/New_York")).date() - dt.timedelta(days=60)
    while d >= dt.date(2026, 1, 1):
        if is_trading_day(d):
            n = int(
                _ch(
                    f"SELECT count() FROM market.option_quotes WHERE trade_date = '{d}'"
                )
            )
            if n == 0:
                return d.isoformat()
        d -= dt.timedelta(days=1)
    pytest.skip(f"{NOT_PASSED}every old trading day is already loaded.")


def _live_state(day):
    return _ch(
        f"SELECT count(), (SELECT count() FROM system.parts WHERE database = 'market' "
        f"AND table = 'option_quotes' AND active AND partition = '{day}') "
        f"FROM market.option_quotes WHERE trade_date = '{day}'"
    )


def _owner_dagster_state():
    """What the owner's Dagster page shows for the asset: partition statuses and run count."""
    d = _gql(
        """{ assetNodes { assetKey { path } assetPartitionStatuses {
        ... on TimePartitionStatuses { ranges { status startKey endKey } } } }
        runsOrError(limit: 100000) { ... on Runs { results { runId } } } }"""
    )
    return d["assetNodes"], len(d["runsOrError"]["results"])


def _run_in_container(day):
    # 10 billion rows: no real day reaches it
    p = run_in_container(IN_CONTAINER, day, "10000000000", timeout=RUN_TIMEOUT)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, (
        f"no result from the container: {p.stdout[-500:]!r} {p.stderr[-1500:]!r}"
    )
    return json.loads(lines[-1][len("RESULT ") :])


def test_failed_day_records_every_check_and_leaves_live_table(stack):
    day = _unloaded_old_day()
    before = _live_state(day)
    assert before == "0\t0", f"{day} should not be loaded; got {before}"
    dagster_before = _owner_dagster_state()

    result = _run_in_container(day)

    assert result["success"] is False, "the bad day's run did not fail"
    assert result["checks"] == CHECKS, (
        f"check results on the failed run: {result['checks']}"
    )
    # the leftover-staging cleanup ran first and said how many it removed
    assert len(result["sweep_log"]) == 1, result["sweep_log"]
    assert result["sweep_log"][0].startswith("Removed "), result["sweep_log"]
    after = _live_state(day)
    assert after == before, f"live table changed for {day}: {before!r} -> {after!r}"
    assert _owner_dagster_state() == dagster_before, (
        "the owner's Dagster history changed"
    )
