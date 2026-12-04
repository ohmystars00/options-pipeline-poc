"""A day that fails a quality check must never be swapped into the live table."""

import datetime as dt
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import publish, schema
from pipeline.generator import COLUMNS
from pipeline.market_calendar import is_trading_day

DAY = dt.date(2026, 1, 5)


ALL_NAMES = list(publish.EXPECTED_UNDERLYINGS)


class FakeClient:
    """Answers the gate's three queries: the row pass over staging, the strike
    pass over staging, and the earlier days' row counts from the live table.

    stats = [rows, crossed, negative, underlyings] as before; the rest default to
    a clean day: every name present, no arbitrage, no earlier day."""

    def __init__(
        self, stats, names=None, out=0, strikes=(0, 0, 0), recent=(0, 0), non_finite=0
    ):
        self.answers = {
            "rows": [
                *(stats or [0, 0, 0, 0]),
                ALL_NAMES if names is None else names,
                out,
                non_finite,
            ],
            "strikes": list(strikes),
            "recent": list(recent),
        }
        self.commands = []
        self.queried = []
        self.parameters = []

    def command(self, sql):
        self.commands.append(sql)

    def insert(self, *args, **kwargs):
        pass

    def query(self, sql, parameters=None):
        self.queried.append(sql)
        self.parameters.append(parameters)
        if "groupUniqArray" in sql:
            row = self.answers["rows"]
        elif "parity" in sql:
            row = self.answers["strikes"]
        else:
            assert "trade_date <" in sql, sql
            row = self.answers["recent"]
        return type("R", (), {"result_rows": [row]})()


class FailingInsertClient(FakeClient):
    def insert(self, *args, **kwargs):
        raise RuntimeError("insert blew up")


def _run(stats, client=None):
    client = client or FakeClient(stats)
    batch = {c: np.zeros(1) for c in COLUMNS}
    result = publish.stage_check_publish(
        client, DAY, "market.stg_x", iter([batch]), lambda m: None
    )
    return result, client


def _swaps(client):
    return sum("REPLACE PARTITION" in c for c in client.commands)


def _assert_reads(client):
    """Day stats come from staging; only the earlier days' counts read the live
    table, and only days before the one being loaded."""
    staged = [q for q in client.queried if "market.stg_x" in q]
    live = [q for q in client.queried if "market.stg_x" not in q]
    assert len(staged) == 2, client.queried
    assert len(live) == 1 and f"FROM {schema.TABLE}" in live[0], live
    assert {"d": DAY} in client.parameters


def test_bad_day_is_not_published():
    for stats in ([2_000_000, 5, 0, 10], [2_000_000, 0, 3, 10], [10, 0, 0, 10]):
        result, client = _run(stats)
        assert not result.passed
        assert _swaps(client) == 0, stats
        assert "DROP TABLE" in client.commands[-1]  # staging still dropped
        _assert_reads(client)


def test_good_day_is_published_once():
    result, client = _run([2_000_000, 0, 0, 10])
    assert result.passed
    assert (result.rows, result.underlyings) == (2_000_000, 10)
    assert _swaps(client) == 1
    assert "DROP TABLE" in client.commands[-1]


def _stats(**over):
    clean = {
        "rows": 2_000_000,
        "crossed": 0,
        "negative": 0,
        "non_finite": 0,
        "underlyings": len(ALL_NAMES),
        "present": tuple(ALL_NAMES),
        "out_of_bounds": 0,
        "parity_breaks": 0,
        "order_breaks": 0,
        "convexity_breaks": 0,
        "recent_days": 0,
        "recent_rows": 0,
    }
    return publish.DayStats(**{**clean, **over})


def test_check_names_and_metadata_unchanged():
    stats = _stats(rows=5, crossed=2, negative=3, underlyings=1)
    assert [(c.name, c.passed, c.metadata) for c in stats.checks][:3] == [
        ("at_least_a_million_rows", False, {"rows": 5}),
        ("bid_not_above_ask", False, {"bid_above_ask": 2}),
        ("no_negative_prices", False, {"negative": 3}),
    ]


def test_row_threshold_is_exactly_one_million():
    result, client = _run([999_999, 0, 0, 10])
    assert not result.passed
    assert _swaps(client) == 0
    result, client = _run([1_000_000, 0, 0, 10])
    assert result.passed
    assert _swaps(client) == 1


def test_failed_insert_publishes_nothing_and_drops_staging():
    client = FailingInsertClient([2_000_000, 0, 0, 10])
    with pytest.raises(RuntimeError, match="insert blew up"):
        _run(None, client)
    assert _swaps(client) == 0
    assert client.queried == []
    assert "DROP TABLE" in client.commands[-1]
    assert "market.stg_x" in client.commands[-1]


# ---- against the running ClickHouse -------------------------------------

ENV_PATH = os.path.join(os.path.dirname(__file__), "..", ".env")


def _live_client():
    if not os.path.exists(ENV_PATH):
        pytest.skip(
            "SKIPPED, NOT PASSED: no .env file, so the ClickHouse login is unknown"
        )
    env = {}
    for line in open(ENV_PATH).read().splitlines():  # noqa: SIM115
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("\"'")
    if "CLICKHOUSE_USER" not in env or "CLICKHOUSE_PASSWORD" not in env:
        pytest.skip(
            "SKIPPED, NOT PASSED: .env lacks CLICKHOUSE_USER / CLICKHOUSE_PASSWORD"
        )
    import clickhouse_connect

    try:
        return clickhouse_connect.get_client(
            host="localhost",
            port=8123,
            username=env["CLICKHOUSE_USER"],
            password=env["CLICKHOUSE_PASSWORD"],
            settings={"async_insert": 0},
            send_receive_timeout=600,
        )
    except Exception as ex:  # noqa: BLE001 - any connection failure means "not reachable"
        pytest.skip(
            f"SKIPPED, NOT PASSED: ClickHouse at localhost:8123 not reachable ({type(ex).__name__})"
        )


LIVE_COLUMNS = (
    "trade_date, ts, underlying, expiry, strike, put_call, bid, ask, "
    "bid_size, ask_size, underlying_price, implied_vol, is_synthetic"
)


def _live_state(client, day, source="market.option_quotes"):
    """Row count plus an order-independent hash of EVERY column of the day."""
    return client.query(
        f"SELECT count(), sum(cityHash64({LIVE_COLUMNS})) FROM {source} "
        f"WHERE trade_date = '{day.isoformat()}'"
    ).result_rows[0]


def _staging_exists(client, names):
    rows = client.query(
        "SELECT name FROM system.tables WHERE database = 'market' AND name IN %(n)s",
        parameters={"n": [n.split(".", 1)[1] for n in names]},
    ).result_rows
    return [r[0] for r in rows]


def _pick_empty_day(client):
    """The newest empty trading day BEFORE the Dagster partitions start. No run or
    backfill can load such a day, so nothing else can write to it, and the test
    never touches a day that has data."""
    day = dt.date.fromisoformat(schema.PARTITIONS_START) - dt.timedelta(days=1)
    for _ in range(120):
        if is_trading_day(day) and _live_state(client, day)[0] == 0:
            assert day < dt.date.fromisoformat(schema.PARTITIONS_START)
            return day
        day -= dt.timedelta(days=1)
    pytest.skip("SKIPPED, NOT PASSED: no empty day before the partitions start")


def _drop_day_if_still_mine(client, day, published):
    """Remove the day only if it is exactly what this test published. Anything
    else means another writer touched it: leave it alone and fail loudly."""
    if published is None:
        now = _live_state(client, day)
        assert now[0] == 0, (
            f"{day} holds rows this test never published ({now[0]}); left untouched"
        )
        return
    now = _live_state(client, day)
    assert now == published, (
        f"{day} no longer holds what this test published ({published} -> {now}); "
        "someone else changed it, so it was left untouched and needs a look"
    )
    client.command(
        f"ALTER TABLE market.option_quotes DROP PARTITION '{day.isoformat()}'"
    )


@pytest.mark.parametrize("fault", ["crossed", "negative"])
def test_live_bad_day_leaves_live_partition_untouched(fault):
    import uuid

    from pipeline import schema
    from pipeline.generator import generate_day

    client = _live_client()
    client.command(schema.CREATE_DATABASE)
    client.command(schema.CREATE_TABLE)
    day = _pick_empty_day(client)
    assert day < dt.date.fromisoformat(schema.PARTITIONS_START)
    tag = uuid.uuid4().hex[:8]
    mine = [
        f"market.option_quotes_staging_t{fault}_{tag}_ok",
        f"market.option_quotes_staging_t{fault}_{tag}_bad",
    ]
    batches = list(generate_day(day))
    published = None  # the day's exact contents once THIS test has put them there
    try:
        # the day was empty when picked; if someone loaded it since, publishing
        # would overwrite their data, so stop before touching anything
        assert _live_state(client, day)[0] == 0, f"{day} was loaded by someone else"
        # load the day normally so there is something to protect
        good = publish.stage_check_publish(
            client, day, mine[0], iter(batches), lambda m: None
        )
        assert good.passed
        before = published = _live_state(client, day)
        assert before[0] >= publish.MIN_ROWS_PER_DAY

        bad = dict(batches[0])
        bad["bid"] = bad["bid"].copy()
        if fault == "crossed":
            bad["bid"][0] = bad["ask"][0] + 1.0
        else:
            bad["bid"][0] = -1.0
        result = publish.stage_check_publish(
            client, day, mine[1], iter([bad, *batches[1:]]), lambda m: None
        )
        assert result.rows >= publish.MIN_ROWS_PER_DAY  # only the planted fault fails
        assert not result.passed
        if fault == "crossed":
            assert result.crossed == 1 and result.negative == 0
        else:
            assert result.negative == 1 and result.crossed == 0
        assert _live_state(client, day) == before
        assert _staging_exists(client, mine) == []
    finally:
        _drop_day_if_still_mine(client, day, published)
