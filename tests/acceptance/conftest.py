"""Helpers for the owner's acceptance tests. They talk to the running stack
(docker compose) the way the owner would: Dagster on :3300, ClickHouse on :8123.
Standard library only."""

import datetime as dt
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DAGSTER = "http://localhost:3300"
CLICKHOUSE = "http://localhost:8123"
TIMEOUT = 20 * 60
NEW_YORK = ZoneInfo("America/New_York")


@pytest.fixture(autouse=True)
def _needs_the_stack():
    """A clone with no .env (GitHub's runner, a fresh checkout) has no stack to
    test: skip, never pass. Where .env exists, a stack that is down still fails."""
    if not os.path.exists(os.path.join(ROOT, ".env")):
        pytest.skip(
            "SKIPPED, NOT PASSED: needs the running stack: docker compose up -d "
            "(no .env file)"
        )


def today():
    """Today's date in New York, the market's timezone (as pipeline/ reckons it)."""
    return dt.datetime.now(NEW_YORK).date()


def _env():
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        pytest.fail(
            "No .env file in the project root, so ClickHouse login "
            "(CLICKHOUSE_USER / CLICKHOUSE_PASSWORD) is unknown."
        )
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("CLICKHOUSE_USER", "CLICKHOUSE_PASSWORD"):
        if k not in out:
            pytest.fail(f".env does not define {k}.")
    return out


def ch(sql):
    """Run SQL on ClickHouse over HTTP; return the text answer."""
    e = _env()
    req = urllib.request.Request(
        CLICKHOUSE
        + "/?"
        + urllib.parse.urlencode(
            {"user": e["CLICKHOUSE_USER"], "password": e["CLICKHOUSE_PASSWORD"]}
        ),
        data=sql.encode(),
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=120).read().decode().strip()
    except (urllib.error.URLError, OSError) as ex:
        pytest.fail(
            f"ClickHouse is not answering at {CLICKHOUSE} ({ex}). The stack is not running or not built yet."
        )


def gql(query, variables=None):
    req = urllib.request.Request(
        DAGSTER + "/graphql",
        data=json.dumps({"query": query, "variables": variables or {}}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        body = json.loads(urllib.request.urlopen(req, timeout=120).read())
    except (urllib.error.URLError, OSError) as ex:
        pytest.fail(
            f"Dagster is not answering at {DAGSTER} ({ex}). The stack is not running or not built yet."
        )
    if body.get("errors"):
        pytest.fail(f"Dagster rejected the request: {body['errors']}")
    return body["data"]


def _nth_weekday(year, month, weekday, n):
    """The n-th given weekday of a month (n = -1: the last one)."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    nxt = dt.date(year + month // 12, month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year):
    """Gregorian Easter Sunday (the anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return dt.date(year, month, day)


def _observed(d):
    """NYSE: a Saturday holiday closes the Friday before, a Sunday one the Monday after."""
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def market_holidays(year):
    """NYSE full-day closures by the exchange's standing rules, worked out here
    independently of the pipeline. New Year's Day on a Saturday closes nothing
    (the Friday before ends the year), so it is left out."""
    out = {
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter(year) - dt.timedelta(days=2),  # Good Friday
        _nth_weekday(year, 5, 0, -1),  # Memorial Day
        _observed(dt.date(year, 6, 19)),  # Juneteenth
        _observed(dt.date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(dt.date(year, 12, 25)),  # Christmas
    }
    new_year = dt.date(year, 1, 1)
    if new_year.weekday() != 5:
        out.add(_observed(new_year))
    return out


def is_trading_day(d):
    return d.weekday() < 5 and d not in market_holidays(d.year)


def weekdays_back(n_after_skip=0):
    """Completed trading days, newest first: weekdays that are not market holidays."""
    d = today() - dt.timedelta(days=1)
    out = []
    while True:
        if is_trading_day(d):
            out.append(d)
        if len(out) >= 40:
            return out
        d -= dt.timedelta(days=1)


def recent_week():
    """The 5 most recent completed trading days (newest first)."""
    return [d.isoformat() for d in weekdays_back()[:5]]


def old_day():
    """A trading day more than 7 days old (and not in the recent week)."""
    cutoff = today() - dt.timedelta(days=10)
    return next(d for d in weekdays_back() if d <= cutoff).isoformat()


ASSET = '{path: ["option_quotes"]}'


def partition_keys():
    d = gql(
        """{ assetNodes(assetKeys: [{path: ["option_quotes"]}]) { partitionKeys } }"""
    )
    nodes = d["assetNodes"]
    if not nodes:
        pytest.fail("Dagster has no asset called option_quotes.")
    return nodes[0]["partitionKeys"]


def materialized_days():
    d = gql("""{ assetNodes(assetKeys: [{path: ["option_quotes"]}]) { assetPartitionStatuses {
        __typename
        ... on TimePartitionStatuses { ranges { startKey endKey status } }
        ... on DefaultPartitionStatuses { materializedPartitions failedPartitions }
    } } }""")
    s = d["assetNodes"][0]["assetPartitionStatuses"]
    days, failed = set(), set()
    if "ranges" in s:
        for r in s["ranges"]:
            a, b = (
                dt.date.fromisoformat(r["startKey"][:10]),
                dt.date.fromisoformat(r["endKey"][:10]),
            )
            x = a
            while x <= b:
                if is_trading_day(x):
                    if r["status"] == "MATERIALIZED":
                        days.add(x.isoformat())
                    elif r["status"] == "FAILED":
                        failed.add(x.isoformat())
                    # anything else (e.g. MATERIALIZING) is "not yet", not a failure
                x += dt.timedelta(days=1)
    else:
        days |= set(s["materializedPartitions"])
        failed |= set(s["failedPartitions"])
    return days, failed


def backfill(days):
    d = gql(
        """mutation($p: LaunchBackfillParams!) { launchPartitionBackfill(backfillParams: $p) {
        __typename ... on LaunchBackfillSuccess { backfillId } ... on PythonError { message } } }""",
        {
            "p": {
                "assetSelection": [{"path": ["option_quotes"]}],
                "partitionNames": list(days),
            }
        },
    )
    r = d["launchPartitionBackfill"]
    if "backfillId" not in r:
        pytest.fail(f"Dagster would not start the backfill: {r}")
    return r["backfillId"]


def wait_backfill(backfill_id, timeout=TIMEOUT):
    """Poll Dagster until the backfill itself reaches a terminal state."""
    end = time.time() + timeout
    status = None
    while time.time() < end:
        d = gql(
            """query($id: String!) { partitionBackfillOrError(backfillId: $id) {
            __typename ... on PartitionBackfill { status } ... on PythonError { message } } }""",
            {"id": backfill_id},
        )["partitionBackfillOrError"]
        status = d.get("status")
        if status is None:
            pytest.fail(f"Dagster could not report on backfill {backfill_id}: {d}")
        if status in ("FAILED", "CANCELED", "CANCELING"):
            pytest.fail(f"Backfill {backfill_id} ended as {status}.")
        if status in ("COMPLETED", "COMPLETED_SUCCESS", "COMPLETED_FAILED"):
            if status == "COMPLETED_FAILED":
                pytest.fail(f"Backfill {backfill_id} ended as {status}.")
            return
        time.sleep(10)
    pytest.fail(
        f"Backfill {backfill_id} did not finish within {timeout}s (last status {status})."
    )


def wait_green(days, backfill_ids, timeout=TIMEOUT):
    """Wait for every given backfill to finish, then require every day green."""
    end = time.time() + timeout
    for bid in backfill_ids:
        wait_backfill(bid, max(1, end - time.time()))
    while True:
        ok, bad = materialized_days()
        if set(days) & bad:
            pytest.fail(
                f"Dagster shows these days as failed: {sorted(set(days) & bad)}"
            )
        if set(days) <= ok:
            return
        if time.time() >= end:
            pytest.fail(f"Not green within {timeout}s: {sorted(set(days) - ok)}")
        time.sleep(10)  # still loading (MATERIALIZING): wait


def count_day(day):
    return int(
        ch(f"SELECT count() FROM market.option_quotes WHERE trade_date = '{day}'")
    )


_loaded = {}


def ensure_loaded():
    """Backfill the recent week plus one old day, once, and wait until green."""
    days = recent_week() + [old_day()]
    if "done" not in _loaded:
        keys = partition_keys()
        missing = [d for d in days if d not in keys]
        if missing:
            pytest.fail(
                f"Dagster does not offer these trading days as partitions: {missing}"
            )
        wait_green(days, [backfill(days)])
        _loaded["done"] = days
    return days
