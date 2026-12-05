"""The claims about the stored data (pipeline/verify.py), each shown passing on
good data and failing on a planted fault.

The decisions that need a clock or the Dagster instance (storage tier by age, the
latest day, the switches) are driven with given inputs. The rest run their SQL on
the running ClickHouse, on test-owned tables only (names the leftover-staging
sweep never matches), dropped at the end. Nothing here writes to
market.option_quotes; the good days are generated for their own dates.
"""

import datetime as dt
import os
import random
import sys
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from test_publish_gate import _live_client, _stats
from test_quote_checks import Tables, _load

from pipeline import generator as g
from pipeline import market_calendar, publish, verify

NY = ZoneInfo("America/New_York")


def ny(*args) -> dt.datetime:
    return dt.datetime(*args, tzinfo=NY)


def by_claim(results):
    return {r.claim: r for r in results}


# ---- the words ----------------------------------------------------------------


def test_every_claim_has_its_words_in_the_one_table():
    for claim in verify.CLAIMS:
        words = verify.TEXT[claim]
        assert {"title", "description", "pass", "fail"} <= set(words), claim
        assert "_" not in words["title"], words["title"]  # no internal ids
    assert len(set(verify.CLAIMS)) == len(verify.CLAIMS) == 7


def test_a_line_reads_status_claim_and_detail():
    r = verify.Result(verify.C3, "FAIL", "2025-06-11 has 5 extra copies")
    assert r.line() == (
        "FAIL  No quote is stored twice  — 2025-06-11 has 5 extra copies"
    )


def test_a_long_list_names_five_and_counts_the_rest():
    days = [dt.date(2025, 6, 7) + dt.timedelta(days=7 * i) for i in range(8)]
    r = verify.trading_day_verdict(days)  # eight Saturdays
    assert r.status == "FAIL"
    assert r.detail.count("Saturday") == 5 and r.detail.endswith("and 3 more")


# ---- C2: trading days (decision) ----------------------------------------------


def test_weekdays_that_are_trading_days_pass():
    days = [dt.date(2025, 6, 10), dt.date(2025, 6, 11), dt.date(2025, 6, 12)]
    r = verify.trading_day_verdict(days)
    assert r.status == "PASS", r.detail


def test_a_saturday_and_a_holiday_fail_and_are_named():
    days = [dt.date(2025, 6, 12), dt.date(2025, 6, 14), dt.date(2025, 6, 19)]
    r = verify.trading_day_verdict(days)
    assert r.status == "FAIL"
    assert "2025-06-14 (Saturday)" in r.detail
    assert "2025-06-19 (market holiday)" in r.detail  # Juneteenth
    assert "2025-06-12" not in r.detail


def test_one_trading_day_is_counted_as_one_day():
    r = verify.trading_day_verdict([dt.date(2025, 6, 10)])
    assert (r.status, r.detail) == ("PASS", "1 day, a trading day")
    r = verify.trading_day_verdict([dt.date(2025, 6, 10), dt.date(2025, 6, 11)])
    assert r.detail == "2 days, all trading days"


def test_no_days_is_a_fail_for_every_day_rule():
    assert verify.trading_day_verdict([]).status == "FAIL"
    assert verify.storage_verdict({}, dt.date(2026, 12, 4)).status == "FAIL"
    assert verify.latest_day_verdict([], ny(2026, 12, 4, 10)).status == "FAIL"
    assert verify.trading_day_verdict([]).detail == verify.TEXT["no_days"]


# ---- C4: storage tier by age (decision) ---------------------------------------

TODAY = dt.date(2026, 12, 4)


def test_a_week_old_day_stays_on_the_ssd_and_an_older_one_is_on_the_hard_drive():
    good = {
        dt.date(2026, 11, 26): ["cold"],  # 8 days old
        dt.date(2026, 11, 27): ["hot"],  # exactly 7 days old
        dt.date(2026, 12, 3): ["hot"],
    }
    r = verify.storage_verdict(good, TODAY)
    assert r.status == "PASS", r.detail
    assert r.metadata == {"days_on_hdd": 1, "days_on_ssd": 2, "days_misplaced": 0}


@pytest.mark.parametrize(
    "cold, hot, detail",
    [
        (1, 1, "1 day on the hard drive, 1 on the SSD"),
        (1, 0, "1 day on the hard drive, 0 on the SSD"),
        (2, 1, "2 days on the hard drive, 1 on the SSD"),
        (0, 3, "0 days on the hard drive, 3 on the SSD"),
    ],
)
def test_storage_counts_read_right_for_one_day(cold, hot, detail):
    old = [dt.date(2026, 11, 20) - dt.timedelta(days=i) for i in range(cold)]
    new = [dt.date(2026, 12, 3) - dt.timedelta(days=i) for i in range(hot)]
    parts = {d: ["cold"] for d in old} | {d: ["hot"] for d in new}
    r = verify.storage_verdict(parts, TODAY)
    assert (r.status, r.detail) == ("PASS", detail)


@pytest.mark.parametrize(
    "day, disks, want",
    [
        (dt.date(2026, 11, 26), ["hot"], "the hard drive"),  # old day still on SSD
        (dt.date(2026, 11, 27), ["cold"], "the SSD"),  # recent day moved early
        (dt.date(2026, 11, 20), ["hot", "cold"], "the hard drive"),  # half moved
        (dt.date(2026, 12, 3), ["hot", "cold"], "the SSD"),
        (dt.date(2026, 12, 3), ["default"], "the SSD"),  # neither tier
    ],
)
def test_a_day_on_the_wrong_disk_fails_and_is_named(day, disks, want):
    parts = {dt.date(2026, 12, 2): ["hot"], day: disks}
    r = verify.storage_verdict(parts, TODAY)
    assert r.status == "FAIL"
    assert f"{day} is on " in r.detail and f"should be on {want}" in r.detail
    assert "2026-12-02" not in r.detail


def test_storage_rule_agrees_with_day_age_on_random_inputs():
    # Property: PASS exactly when every day is on one disk, the hard drive when
    # it is more than 7 calendar days before today and the SSD otherwise.
    # Seeded random inputs with the boundary ages each time (no property-testing
    # library is a dependency here; Hypothesis would search harder).
    rnd = random.Random(20261204)
    choices = [["hot"], ["cold"], ["hot", "cold"]]
    for _ in range(3000):
        today = dt.date(2026, 1, 1) + dt.timedelta(days=rnd.randint(0, 700))
        ages = rnd.sample(range(40), rnd.randint(1, 6))
        ages += [a for a in (7, 8) if rnd.random() < 0.5 and a not in ages]
        parts = {today - dt.timedelta(days=a): rnd.choice(choices) for a in ages}
        right = all(
            disks == (["cold"] if (today - day).days > 7 else ["hot"])
            for day, disks in parts.items()
        )
        r = verify.storage_verdict(parts, today)
        assert (r.status == "PASS") == right, (today, parts, r.detail)


# ---- C6: the latest trading day (decision, fixed 'now') -----------------------


def test_the_last_trading_day_before_today_must_be_loaded():
    now = ny(2026, 12, 4, 10, 0)  # Friday morning: Thursday must be there
    assert verify.expected_days(now) == (dt.date(2026, 12, 3), None)
    assert verify.latest_day_verdict({dt.date(2026, 12, 3)}, now).status == "PASS"
    r = verify.latest_day_verdict({dt.date(2026, 12, 1), dt.date(2026, 12, 2)}, now)
    assert r.status == "FAIL"
    assert "2026-12-03 is not loaded" in r.detail and "2026-12-02" in r.detail


def test_before_one_in_the_morning_the_day_before_also_counts():
    loaded = {dt.date(2026, 12, 3)}
    early = ny(2026, 12, 5, 0, 30)  # Saturday 00:30: Friday may still be loading
    assert verify.expected_days(early) == (dt.date(2026, 12, 4), dt.date(2026, 12, 3))
    r = verify.latest_day_verdict(loaded, early)
    assert r.status == "PASS" and "2026-12-04" in r.detail
    assert verify.latest_day_verdict(loaded, ny(2026, 12, 5, 1, 0)).status == "FAIL"
    # the same moment given in UTC is read as New York time
    utc = early.astimezone(dt.UTC)
    assert verify.latest_day_verdict(loaded, utc).status == "PASS"
    # two days missing is a fail even before one
    assert verify.latest_day_verdict({dt.date(2026, 12, 2)}, early).status == "FAIL"


def test_weekends_and_holidays_are_skipped_back_to_the_trading_day():
    # Monday: Friday. The day after Thanksgiving: the Wednesday before it.
    assert verify.expected_days(ny(2026, 12, 7, 9))[0] == dt.date(2026, 12, 4)
    assert verify.expected_days(ny(2026, 11, 27, 9))[0] == dt.date(2026, 11, 25)
    # Monday 00:30: Friday, or Thursday while Friday... was loaded on Saturday
    assert verify.expected_days(ny(2026, 12, 7, 0, 30)) == (
        dt.date(2026, 12, 4),
        dt.date(2026, 12, 3),
    )


def test_expected_day_is_the_newest_trading_day_before_today_on_random_times():
    # Property, checked by walking the calendar one day at a time.
    rnd = random.Random(7)
    for _ in range(2000):
        now = ny(2026, 1, 1) + dt.timedelta(minutes=rnd.randint(0, 2 * 365 * 24 * 60))
        latest, previous = verify.expected_days(now)
        assert latest < now.date() and market_calendar.is_trading_day(latest)
        between = [
            latest + dt.timedelta(days=i) for i in range(1, (now.date() - latest).days)
        ]
        assert not any(market_calendar.is_trading_day(d) for d in between), now
        if now.time() < dt.time(1, 0):
            assert previous < latest and market_calendar.is_trading_day(previous)
            gap = [
                previous + dt.timedelta(days=i)
                for i in range(1, (latest - previous).days)
            ]
            assert not any(market_calendar.is_trading_day(d) for d in gap)
        else:
            assert previous is None


# ---- C7: the schedule and the sensor (fake state source) ----------------------


@pytest.mark.parametrize(
    "default_running, stored, on",
    [
        (True, [], True),  # never touched: follows the code
        (True, ["DECLARED_IN_CODE"], True),
        (True, ["RUNNING"], True),
        (True, ["STOPPED"], False),  # switched off in the UI
        (False, [], False),
        (False, ["DECLARED_IN_CODE"], False),  # a stale row from an old default
        (False, ["RUNNING"], True),
        (True, ["RUNNING", "STOPPED"], False),
    ],
)
def test_a_switch_is_on_the_way_dagster_decides_it(default_running, stored, on):
    assert verify.is_switched_on(default_running, stored) is on


def test_both_switches_on_pass_and_one_off_fails_by_name():
    on = dict.fromkeys(verify.SWITCHES, True)
    assert verify.switches_verdict(on).status == "PASS"
    r = verify.switches_verdict({**on, "alert_on_failed_load": False})
    assert r.status == "FAIL" and r.detail == "Switched off: the failed-load alert"
    r = verify.switches_verdict({"alert_on_failed_load": True})  # schedule unknown
    assert r.status == "FAIL" and "the nightly load" in r.detail


def test_switches_that_cannot_be_read_are_skipped_never_passed():
    r = verify.switches_verdict(None, "no Dagster instance here")
    assert r.status == "SKIP" and "no Dagster instance here" in str(r.metadata)

    def unknown():
        raise verify.SwitchesUnknown("keeps no schedule state")

    (r,) = verify.run_claims(lambda: None, switches=unknown, claims=[verify.C7])
    assert r.status == "SKIP" and "keeps no schedule state" in str(r.metadata)
    (r,) = verify.run_claims(lambda: None, claims=[verify.C7], switches_reason="host")
    assert r.status == "SKIP"


def test_the_command_skips_the_switches_where_there_is_no_dagster(monkeypatch):
    monkeypatch.delenv("DAGSTER_HOME", raising=False)
    switches, reason = verify._instance_switches()
    assert switches is None and "DAGSTER_HOME" in reason


# ---- run_claims: a broken claim does not hide the others ----------------------


def test_an_unreachable_database_fails_each_data_claim_and_still_reads_the_switches():
    calls = []

    def connect():
        calls.append(1)
        raise ConnectionRefusedError("nobody home")

    logged = []
    results = by_claim(
        verify.run_claims(
            connect,
            now=ny(2026, 12, 4, 10),
            switches=lambda: dict.fromkeys(verify.SWITCHES, True),
            log=logged.append,
        )
    )
    assert list(results) == list(verify.CLAIMS)
    for claim in verify.CLAIMS[:-1]:
        assert results[claim].status == "FAIL"
        assert results[claim].detail.startswith(
            "Could not be checked: ConnectionRefused"
        )
    assert results[verify.C7].status == "PASS"
    assert len(logged) == 6 and "Traceback" in logged[0]


def test_only_the_claims_asked_for_run():
    results = verify.run_claims(
        lambda: None,
        switches=lambda: dict.fromkeys(verify.SWITCHES, True),
        claims=[verify.C7],
    )
    assert [r.claim for r in results] == [verify.C7]


# ---- against the running ClickHouse, on test-owned tables ----------------------

GOOD_DAYS = [dt.date(2025, 6, 10), dt.date(2025, 6, 11), dt.date(2025, 6, 12)]
# Generated into the base table: the good days and the Friday after them. Each
# has 7 expiries, so 4,488,680 quotes.
GENERATED = [*GOOD_DAYS, dt.date(2025, 6, 13)]
AFTER_GOOD = ny(2025, 6, 13, 10, 0)
LOAD_CHECKS = len(_stats().checks)  # Friday: Thursday 2025-06-12 is the latest


@pytest.fixture(scope="module")
def ch():
    tables = Tables(_live_client())
    try:
        yield tables
    finally:
        tables.drop_all()


@pytest.fixture(scope="module")
def base(ch):
    """The GENERATED days, each generated for its own date, so each passes every
    load check (which compares its snapshots and expiries with its date)."""
    table = ch.new()
    for d in GENERATED:
        _load(ch.client, table, g.generate_day(d))
    return table


def copy_day(ch, base, table, day, extra="", limit=None, where=""):
    """Insert the base table's `day` into `table` (for a day not generated, such
    as a Saturday, the first good day relabelled as `day`). `extra` adds column
    overrides to the REPLACE list; `where` and `limit` keep only some rows (a
    WHERE sees the replaced columns, so it must not name them)."""
    source = day if day in GENERATED else GOOD_DAYS[0]
    over = f"toDate('{day.isoformat()}') AS trade_date" + (
        f", {extra}" if extra else ""
    )
    ch.client.command(
        f"INSERT INTO {table} SELECT * REPLACE ({over}) "
        f"FROM (SELECT * FROM {base} WHERE trade_date = '{source.isoformat()}')"
        + (f" WHERE {where}" if where else "")
        + (f" LIMIT {limit}" if limit is not None else "")
    )


def good_table(ch, base, days=GOOD_DAYS):
    table = ch.new()
    for d in days:
        copy_day(ch, base, table, d)
    return table


def data_claims(ch, table, now=AFTER_GOOD):
    claims = [verify.C1, verify.C2, verify.C3, verify.C5, verify.C6]
    return by_claim(
        verify.run_claims(lambda: ch.client, now=now, claims=claims, table=table)
    )


def test_live_good_data_passes_every_claim(ch, base):
    table = good_table(ch, base)
    results = data_claims(ch, table)
    for claim, r in results.items():
        assert r.status == "PASS", (claim, r.detail)
    assert results[verify.C1].detail == (
        "3 days. The smallest has 4,488,680 quotes, all synthetic"
    )
    assert results[verify.C3].metadata["quotes"] == 3 * 4_488_680
    assert results[verify.C5].detail == f"3 days pass all {LOAD_CHECKS} load checks"


def test_live_one_good_day_is_counted_as_one_day(ch, base):
    table = good_table(ch, base, GOOD_DAYS[2:])
    results = data_claims(ch, table)
    assert {c: r.detail for c, r in results.items()} == {
        verify.C1: "1 day. The smallest has 4,488,680 quotes, all synthetic",
        verify.C2: "1 day, a trading day",
        verify.C3: "1 day, 4,488,680 quotes, each stored once",
        verify.C5: f"1 day passes all {LOAD_CHECKS} load checks",
        verify.C6: "2025-06-12 is loaded",
    }


def test_live_an_empty_table_fails_every_claim_with_no_days(ch):
    table = ch.new()
    results = verify.run_claims(
        lambda: ch.client,
        now=AFTER_GOOD,
        claims=verify.CLAIMS[:-1],
        table=table,
    )
    assert len(results) == 6
    for r in results:
        assert (r.status, r.detail) == ("FAIL", "No days are loaded"), r.claim


def test_live_a_short_day_fails_the_million_quotes_claim(ch, base):
    table = good_table(ch, base, GOOD_DAYS[:2])
    copy_day(ch, base, table, GOOD_DAYS[2], limit=publish.MIN_ROWS_PER_DAY - 1)
    r = data_claims(ch, table)[verify.C1]
    assert r.status == "FAIL"
    assert r.detail == "2025-06-12 has only 999,999 quotes"


def test_live_a_day_of_one_quote_is_named_in_the_singular(ch, base):
    table = good_table(ch, base, GOOD_DAYS[:2])
    copy_day(ch, base, table, GOOD_DAYS[2], limit=1)
    r = data_claims(ch, table)[verify.C1]
    assert (r.status, r.detail) == ("FAIL", "2025-06-12 has only 1 quote")


def test_live_one_real_quote_fails_the_synthetic_claim(ch, base):
    table = good_table(ch, base, GOOD_DAYS[:2])
    copy_day(
        ch,
        base,
        table,
        GOOD_DAYS[2],
        extra="toUInt8(rowNumberInAllBlocks() != 7) AS is_synthetic",
    )
    results = data_claims(ch, table)
    assert results[verify.C1].status == "FAIL"
    assert results[verify.C1].detail == "2025-06-12 has 1 quote not marked synthetic"
    assert results[verify.C3].status == "PASS"  # not a duplicate, only relabelled


def test_live_a_saturday_and_a_holiday_partition_fail_the_trading_day_claim(ch, base):
    table = good_table(ch, base, GOOD_DAYS[:1])
    copy_day(ch, base, table, dt.date(2025, 6, 14), limit=10)  # Saturday
    copy_day(ch, base, table, dt.date(2025, 6, 19), limit=10)  # Juneteenth
    r = data_claims(ch, table)[verify.C2]
    assert r.status == "FAIL"
    assert r.detail == (
        "Loaded on days the market was closed: "
        "2025-06-14 (Saturday); 2025-06-19 (market holiday)"
    )


def test_live_a_quote_stored_twice_fails_and_its_day_is_named(ch, base):
    table = good_table(ch, base)
    copy_day(ch, base, table, GOOD_DAYS[1], limit=5)  # five rows of the day again
    results = data_claims(ch, table)
    r = results[verify.C3]
    assert r.status == "FAIL"
    assert r.detail == "Quotes stored more than once: 2025-06-11 has 5 extra copies"
    assert r.metadata["days_with_copies"] == 1


def test_live_the_key_is_the_whole_quote_not_part_of_it(ch, base):
    # The same quote one nanosecond later is a different snapshot, not a copy.
    table = good_table(ch, base, GOOD_DAYS[:1])
    copy_day(
        ch,
        base,
        table,
        GOOD_DAYS[0],
        extra="ts + toIntervalNanosecond(1) AS ts",
        limit=5,
    )
    assert data_claims(ch, table)[verify.C3].status == "PASS"


def test_live_a_day_breaking_one_load_check_fails_and_names_the_check(ch, base):
    table = good_table(ch, base)
    # one extra quote on the middle day, a new snapshot, its bid above its ask
    copy_day(
        ch,
        base,
        table,
        GOOD_DAYS[1],
        extra="ask + 1 AS bid, ts + toIntervalNanosecond(1) AS ts",
        limit=1,
    )
    results = data_claims(ch, table)
    r = results[verify.C5]
    assert r.status == "FAIL"
    assert r.detail.startswith("Failing load checks: 2025-06-11 fails: ")
    assert "bid not above ask" in r.detail
    assert "2025-06-10" not in r.detail and "2025-06-12" not in r.detail
    assert results[verify.C3].status == "PASS"


def test_live_the_size_check_compares_with_the_days_stored_before(ch, base):
    # About 70% of the day's snapshots, whole ones, so every underlying and every
    # strike chain is intact: above the 1,000,000 floor, below 80% of the days
    # stored before it. Missing snapshots also make the day incomplete.
    table = good_table(ch, base)
    day = dt.date(2025, 6, 13)
    copy_day(ch, base, table, day, where="cityHash64(underlying, ts) % 100 < 70")
    (rows,) = ch.client.query(
        f"SELECT count() FROM {table} WHERE trade_date = '{day}'"
    ).result_rows[0]
    assert publish.MIN_ROWS_PER_DAY <= rows < 0.8 * 4_488_680, rows
    results = data_claims(ch, table, now=ny(2025, 6, 16, 10))
    assert results[verify.C1].status == "PASS"
    r = results[verify.C5]
    assert r.status == "FAIL"
    assert (
        r.detail == "Failing load checks: 2025-06-13 fails: "
        "every underlying complete, day size near recent days"
    )


def test_live_a_missing_latest_day_fails(ch, base):
    table = good_table(ch, base)  # up to Thursday 2025-06-12
    latest = lambda now: data_claims(ch, table, now)[verify.C6]
    assert latest(ny(2025, 6, 13, 0, 30)).status == "PASS"
    assert latest(ny(2025, 6, 14, 0, 30)).status == "PASS"  # Friday may be loading
    r = latest(ny(2025, 6, 14, 1, 0))
    assert r.status == "FAIL"
    assert r.detail == "2025-06-13 is not loaded. The newest loaded day is 2025-06-12"
    assert latest(ny(2025, 6, 16, 9)).status == "FAIL"  # Monday, Friday still missing


def test_live_storage_reads_this_tables_parts(ch, base):
    # Where the parts land is up to ClickHouse's TTL mover, so only the reading
    # is checked here: every day of this table is seen, and no other table's.
    table = good_table(ch, base, GOOD_DAYS[:2])
    (r,) = verify.run_claims(
        lambda: ch.client, now=AFTER_GOOD, claims=[verify.C4], table=table
    )
    m = r.metadata
    assert m["days_on_hdd"] + m["days_on_ssd"] + m["days_misplaced"] == 2, r.detail


def test_a_skipped_switch_claim_shows_the_owner_no_technical_reason():
    expected = (
        "Only checked inside the Dagster container "
        "(docker compose exec dagster python -m pipeline.verify)."
    )
    why = "no Dagster instance here (DAGSTER_HOME is not set)"
    r = verify.switches_verdict(None, why)
    assert r.status == "SKIP" and r.detail == expected
    assert why not in r.line() and r.metadata[verify.WHY_NOT_CHECKED] == why

    def unknown():
        raise verify.SwitchesUnknown("keeps no schedule state")

    (r,) = verify.run_claims(lambda: None, switches=unknown, claims=[verify.C7])
    assert r.detail == expected and "schedule state" not in r.line()
    assert r.metadata[verify.WHY_NOT_CHECKED] == "keeps no schedule state"
