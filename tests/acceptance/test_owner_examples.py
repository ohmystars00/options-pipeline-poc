"""Owner's acceptance examples for milestone 1. Sealed: do not edit."""

import time
import urllib.request

import pytest
from conftest import (
    CLICKHOUSE,
    DAGSTER,
    backfill,
    ch,
    count_day,
    ensure_loaded,
    gql,
    materialized_days,
    partition_keys,
    recent_week,
    wait_backfill,
)


def test_dagster_page_lists_trading_days_and_a_week_can_be_backfilled():
    """Owner: "When I open localhost:3300, I see a list of trading days and can backfill a week of them." """
    try:
        page = urllib.request.urlopen(DAGSTER + "/", timeout=30)
        assert page.status == 200
    except OSError as ex:
        pytest.fail(
            f"Nothing answers at {DAGSTER} ({ex}): the Dagster page is not running yet."
        )
    keys = partition_keys()
    week = recent_week()
    assert len(keys) >= 5, f"Dagster lists only {len(keys)} trading days"
    assert all(d in keys for d in week), (
        f"The most recent week {week} is not among the listed trading days"
    )
    assert all(len(k) == 10 and k[4] == "-" for k in keys), (
        "Trading days are not shown as YYYY-MM-DD"
    )
    bid = backfill(week)
    assert bid, "Dagster did not start a backfill of the week"
    wait_backfill(bid)  # fails the test unless this backfill itself succeeded


def test_every_day_is_green_after_the_backfill():
    loaded_days = ensure_loaded()
    """Owner: "When the backfill finishes, every day shows green." """
    ok, bad = materialized_days()
    assert not bad, f"Days shown as failed: {sorted(bad)}"
    assert set(loaded_days) <= ok, f"Days not green: {sorted(set(loaded_days) - ok)}"


def test_clickhouse_page_counts_millions_of_synthetic_rows_for_a_day():
    loaded_days = ensure_loaded()
    """Owner: "When I count quotes for a day on the ClickHouse page, I see millions of rows, all marked synthetic." """
    try:
        page = urllib.request.urlopen(CLICKHOUSE + "/play", timeout=30)
        assert page.status == 200
    except OSError as ex:
        pytest.fail(f"The ClickHouse page at {CLICKHOUSE}/play does not answer ({ex}).")
    day = recent_week()[0]
    total, synth = ch(
        f"SELECT count(), countIf(is_synthetic = 1) FROM market.option_quotes "
        f"WHERE trade_date = '{day}' FORMAT TSV"
    ).split("\t")
    assert int(total) >= 1_000_000, (
        f"{day} has only {total} rows, expected at least 1,000,000"
    )
    assert total == synth, f"Only {synth} of {total} rows are marked synthetic"


def test_reloading_a_day_keeps_the_same_count():
    loaded_days = ensure_loaded()
    """Owner: "When I reload a day, the count stays the same (no duplicates)." """
    day = recent_week()[0]
    before = count_day(day)
    assert before > 0, f"{day} has no rows to reload"
    # Reload the day: just run that day's load again, and look only at the
    # runs that this backfill started (tagged with its id).
    gql_result = gql(
        """mutation($p: LaunchBackfillParams!) { launchPartitionBackfill(backfillParams: $p) {
        __typename ... on LaunchBackfillSuccess { backfillId } ... on PythonError { message } } }""",
        {
            "p": {
                "assetSelection": [{"path": ["option_quotes"]}],
                "partitionNames": [day],
            }
        },
    )
    assert "backfillId" in gql_result["launchPartitionBackfill"], gql_result
    bid = gql_result["launchPartitionBackfill"]["backfillId"]
    deadline = time.time() + 20 * 60
    while time.time() < deadline:
        runs = gql(
            """query($bid: String!) { runsOrError(filter: {tags: [{key: "dagster/backfill", value: $bid}]}) {
            ... on Runs { results { runId status } } } }""",
            {"bid": bid},
        )["runsOrError"].get("results", [])
        if runs and all(
            r["status"] in ("SUCCESS", "FAILURE", "CANCELED") for r in runs
        ):
            break
        time.sleep(10)
    else:
        pytest.fail("The reload of the day did not finish in 20 minutes")
    assert all(r["status"] == "SUCCESS" for r in runs), f"Reload failed: {runs}"
    after = count_day(day)
    assert after == before, f"Count changed on reload: {before} -> {after}"


def test_days_older_than_a_week_are_on_hdd_and_recent_days_on_ssd():
    loaded_days = ensure_loaded()
    """Owner: "When I ask where each day is stored, days older than a week are on the hard drive and recent days are on the SSD." """
    import datetime as dt

    cutoff = (dt.date.today() - dt.timedelta(days=7)).isoformat()
    deadline = time.time() + 15 * 60  # allow the automatic move to finish
    while True:
        rows = ch(
            "SELECT partition, groupUniqArray(disk_name) FROM system.parts "
            "WHERE database = 'market' AND table = 'option_quotes' AND active "
            "GROUP BY partition ORDER BY partition FORMAT TSV"
        )
        where = {}
        for line in rows.splitlines():
            p, disks = line.split("\t")
            where[p] = disks
        wrong = []
        for p, disks in where.items():
            day = p.strip("'")
            want = "cold" if day < cutoff else "hot"
            if disks.replace('"', "").replace("'", "") != f"[{want}]":
                wrong.append((day, disks, want))
        if where and not wrong:
            break
        if time.time() > deadline:
            pytest.fail(
                f"Storage by day is wrong or empty (day, on, should be on): {wrong or 'no data parts at all'}"
            )
        time.sleep(15)
    assert any(d < cutoff for d in (p.strip("'") for p in where)), (
        "No day older than a week is loaded"
    )
    assert any(d >= cutoff for d in (p.strip("'") for p in where)), (
        "No recent day is loaded"
    )
