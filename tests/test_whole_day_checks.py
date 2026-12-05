"""The checks that the staged rows are exactly one whole day, and the
call-spread slope check, in the style of test_quote_checks.py.

REPLACE PARTITION moves only the named day while every check reads the whole
staging table, so the gate refuses a staging table holding a row of another
day, no row of the day, a quote twice, or a day with a hole in it.

Unit tests drive the decision through the fake client. The live tests load a
test-owned table that every check passes (every name, every expiry, every
snapshot, a few strikes), plant one fault, and show that its own check fails
and every other check still passes. Tables are dropped by the test; nothing
here writes to market.option_quotes.
"""

import datetime as dt
import itertools
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from test_publish_gate import DAY, FakeClient, _live_client, _stats, _swaps
from test_quote_checks import FRIDAY, Tables, _copy, _failed, _load, reference_counts

from pipeline import generator as g
from pipeline import publish, schema

# ---- unit: the decision ------------------------------------------------------


def _check(stats, name):
    (check,) = [c for c in stats.checks if c.name == name]
    return check


def test_a_row_on_another_day_fails_only_the_day_guard():
    stats = _stats(rows=2_000_000, off_day=1)
    assert _failed(stats) == {publish.CHECK_ON_DAY}
    assert _check(stats, publish.CHECK_ON_DAY).metadata == {
        "rows_on_the_day": 1_999_999,
        "rows_on_other_days": 1,
    }


def test_a_day_with_no_rows_of_its_own_fails_the_day_guard():
    # every staged row on another day: the row floor counts them, the guard not
    stats = _stats(rows=2_000_000, off_day=2_000_000)
    assert _failed(stats) == {publish.CHECK_ON_DAY}
    assert _check(stats, publish.CHECK_ON_DAY).metadata["rows_on_the_day"] == 0
    # nothing staged at all
    empty = _stats(rows=0, min_rows=0, present=(), underlyings=0)
    assert publish.CHECK_ON_DAY in _failed(empty)


def test_copies_fail_only_the_duplicate_check():
    stats = _stats(duplicates=3)
    assert _failed(stats) == {publish.CHECK_UNIQUE}
    assert _check(stats, publish.CHECK_UNIQUE).metadata == {"extra_copies": 3}


def test_an_incomplete_underlying_fails_only_the_completeness_check_and_is_named():
    stats = _stats(incomplete=("IWM", "NVDA"))
    assert _failed(stats) == {publish.CHECK_COMPLETE}
    assert _check(stats, publish.CHECK_COMPLETE).metadata == {
        "incomplete_underlyings": 2,
        "incomplete": "IWM, NVDA",
    }


def test_a_too_steep_spread_fails_only_the_slope_check():
    stats = _stats(slope_breaks=2)
    assert _failed(stats) == {publish.CHECK_SLOPE}
    assert _check(stats, publish.CHECK_SLOPE).metadata == {"strike_pairs_too_steep": 2}


@pytest.mark.parametrize(
    "fault, name",
    [
        ({"off_day": 5}, publish.CHECK_ON_DAY),
        ({"duplicates": 1}, publish.CHECK_UNIQUE),
        ({"incomplete": ["SPY"]}, publish.CHECK_COMPLETE),
        ({"strikes": (0, 0, 0, 1)}, publish.CHECK_SLOPE),
    ],
)
def test_the_faulty_day_is_not_published(fault, name):
    client = FakeClient([2_000_000, 0, 0, 20], **fault)
    result = publish.stage_check_publish(
        client, DAY, "market.stg_x", iter([]), lambda m: None
    )
    assert _failed(result) == {name}
    assert _swaps(client) == 0
    assert "DROP TABLE" in client.commands[-1]


def test_the_day_guard_and_completeness_read_the_day_being_loaded():
    rows = publish.rows_sql("market.stg_x", DAY)
    assert "trade_date != toDate('2026-01-05')" in rows
    complete = publish.complete_sql("market.stg_x", DAY)
    for e in g.expiries(DAY):
        assert f"toDate('{e.isoformat()}')" in complete
    assert str(int(g.snapshot_times(DAY)[0])) in complete
    assert f"= {g.SNAPSHOT_MINUTES} " in complete


# ---- an independent verdict on completeness, in plain Python sets --------------


def reference_incomplete(cols, day):
    """Names whose quotes are not a whole day, by the rule written out: every
    session minute and nothing else, the same contracts at every snapshot, the
    contracts every expiry x strike x side, the day's expiries, strikes evenly
    spaced."""
    minutes = {int(t) for t in g.snapshot_times(day)}
    want_expiries = set(g.expiries(day))
    bad = []
    for name in sorted(set(cols["underlying"])):
        m = cols["underlying"] == name
        ts = cols["ts"][m].astype(np.int64)
        expiry = [e.astype(object) for e in cols["expiry"][m]]
        strike, side = cols["strike"][m], cols["put_call"][m]
        by_ts = {}
        for i, t in enumerate(ts):
            by_ts.setdefault(int(t), set()).add((expiry[i], strike[i], side[i]))
        contracts = set().union(*by_ts.values())
        exps, ks = {c[0] for c in contracts}, sorted({c[1] for c in contracts})
        whole = (
            set(by_ts) == minutes
            and all(v == contracts for v in by_ts.values())
            and contracts == {(e, k, p) for e in exps for k in ks for p in "CP"}
            and exps == want_expiries
            and all(
                abs((b - a) - (ks[1] - ks[0])) <= publish.STRIKE_SLACK
                for a, b in itertools.pairwise(ks)
            )
        )
        if not whole:
            bad.append(name)
    return bad


# ---- against the running ClickHouse ------------------------------------------

STRIKE_RANKS = range(18, 22)  # four neighbouring strikes around the middle


@pytest.fixture(scope="module")
def ch():
    tables = Tables(_live_client())
    try:
        yield tables
    finally:
        tables.drop_all()


@pytest.fixture(scope="module")
def whole_day():
    """FRIDAY with every name, every expiry and every snapshot, and the four
    strikes STRIKE_RANKS of each name: whole by every rule, and small."""
    parts = []
    for b in g.generate_day(FRIDAY):
        ks = np.unique(b["strike"])[list(STRIKE_RANKS)]
        keep = np.isin(b["strike"], ks)
        parts.append({c: v[keep] for c, v in b.items()})
    return {c: np.concatenate([p[c] for p in parts]) for c in g.COLUMNS}


def _measure(ch, cols, day=FRIDAY):
    """Every check on `cols`; no row floor and no earlier day, so only the
    planted fault can fail."""
    table = ch.new()
    if len(cols["ts"]):
        _load(ch.client, table, [cols])
    try:
        return publish.measure_day(
            ch.client, day, table, min_rows=0, live=ch.no_history
        )
    finally:
        ch.client.command(schema.drop_staging(table))


def _keep(cols, keep):
    return {c: v[keep] for c, v in cols.items()}


def test_live_the_whole_small_day_passes_every_check(ch, whole_day):
    assert reference_incomplete(whole_day, FRIDAY) == []
    assert reference_counts(whole_day) == (0, 0, 0, 0, 0)
    stats = _measure(ch, whole_day)
    assert _failed(stats) == set()
    assert stats.incomplete == () and stats.off_day == 0 and stats.duplicates == 0


def test_live_a_row_on_another_day_is_refused(ch, whole_day):
    cols = _copy(whole_day)
    cols["trade_date"][1234] = np.datetime64(FRIDAY - dt.timedelta(days=1), "D")
    stats = _measure(ch, cols)
    assert _failed(stats) == {publish.CHECK_ON_DAY}
    assert stats.off_day == 1


def test_live_a_staging_table_with_only_other_days_is_refused(ch, whole_day):
    # rows enough, all checks clean, but none of them on the day being loaded:
    # publishing would replace the live day with an empty one
    cols = _copy(whole_day)
    cols["trade_date"][:] = np.datetime64(FRIDAY - dt.timedelta(days=1), "D")
    stats = _measure(ch, cols)
    assert _failed(stats) == {publish.CHECK_ON_DAY}
    assert stats.rows - stats.off_day == 0


def test_live_an_empty_day_is_refused(ch, whole_day):
    stats = _measure(ch, _keep(whole_day, np.zeros(len(whole_day["ts"]), bool)))
    assert stats.rows == 0
    # an empty day has no underlying either; nothing else may fail
    assert _failed(stats) == {publish.CHECK_ON_DAY, publish.CHECK_UNDERLYINGS}


def test_live_one_quote_staged_twice_is_refused(ch, whole_day):
    i = 777
    cols = {c: np.concatenate([v, v[i : i + 1]]) for c, v in whole_day.items()}
    stats = _measure(ch, cols)
    assert _failed(stats) == {publish.CHECK_UNIQUE}
    assert stats.duplicates == 1


def test_live_the_same_quote_a_nanosecond_later_is_not_a_copy(ch, whole_day):
    # a different snapshot (which completeness then refuses), not a copy
    i = 777
    cols = {c: np.concatenate([v, v[i : i + 1]]) for c, v in whole_day.items()}
    cols["ts"][-1] += 1
    stats = _measure(ch, cols)
    assert stats.duplicates == 0
    assert _failed(stats) == {publish.CHECK_COMPLETE}


def _snapshots(cols, name):
    return np.unique(cols["ts"][cols["underlying"] == name])


def _hole_half_the_snapshots(cols):
    first_half = _snapshots(cols, "NVDA")[: g.SNAPSHOT_MINUTES // 2]
    return ~((cols["underlying"] == "NVDA") & np.isin(cols["ts"], first_half))


def _hole_one_strike_at_one_snapshot(cols):
    m = cols["underlying"] == "AAPL"
    e = np.unique(cols["expiry"][m])[2]
    k = np.unique(cols["strike"][m])[1]
    t = _snapshots(cols, "AAPL")[200]
    return ~(m & (cols["expiry"] == e) & (cols["strike"] == k) & (cols["ts"] == t))


def _hole_one_call_at_one_snapshot(cols):
    m = cols["underlying"] == "AAPL"
    k = np.unique(cols["strike"][m])[1]
    t = _snapshots(cols, "AAPL")[5]
    return ~(m & (cols["strike"] == k) & (cols["ts"] == t) & (cols["put_call"] == "C"))


def _hole_puts_of_one_expiry(cols):
    m = cols["underlying"] == "JPM"
    e = np.unique(cols["expiry"][m])[3]
    return ~(m & (cols["expiry"] == e) & (cols["put_call"] == "P"))


def _hole_one_expiry(cols):
    m = cols["underlying"] == "XOM"
    e = np.unique(cols["expiry"][m])[-1]
    return ~(m & (cols["expiry"] == e))


def _hole_one_strike_everywhere(cols):
    # a middle strike, from every expiry, side and snapshot of the name
    m = cols["underlying"] == "TSLA"
    k = np.unique(cols["strike"][m])[2]
    return ~(m & (cols["strike"] == k))


def _hole_last_snapshot(cols):
    t = _snapshots(cols, "COIN")[-1]
    return ~((cols["underlying"] == "COIN") & (cols["ts"] == t))


HOLES = {
    "half_the_snapshots_of_one_name": (_hole_half_the_snapshots, "NVDA"),
    "one_strike_at_one_snapshot": (_hole_one_strike_at_one_snapshot, "AAPL"),
    "one_call_at_one_snapshot": (_hole_one_call_at_one_snapshot, "AAPL"),
    "the_puts_of_one_expiry": (_hole_puts_of_one_expiry, "JPM"),
    "one_expiry_of_one_name": (_hole_one_expiry, "XOM"),
    "one_middle_strike_everywhere": (_hole_one_strike_everywhere, "TSLA"),
    "the_last_snapshot_of_one_name": (_hole_last_snapshot, "COIN"),
}


@pytest.mark.parametrize("hole", list(HOLES))
def test_live_a_day_with_a_hole_is_refused_and_the_name_given(ch, whole_day, hole):
    fn, name = HOLES[hole]
    cols = _keep(whole_day, fn(whole_day))
    assert len(cols["ts"]) < len(whole_day["ts"])
    assert reference_incomplete(cols, FRIDAY) == [name]
    stats = _measure(ch, cols)
    assert _failed(stats) == {publish.CHECK_COMPLETE}
    assert stats.incomplete == (name,)


def test_live_a_snapshot_off_the_minute_grid_is_refused(ch, whole_day):
    # every contract of one name moved 30 s at one snapshot: still the same
    # contracts at every snapshot and as many snapshots, but one is off the grid
    cols = _copy(whole_day)
    m = (cols["underlying"] == "BAC") & (cols["ts"] == _snapshots(cols, "BAC")[100])
    cols["ts"][m] += 30 * 10**9
    assert reference_incomplete(cols, FRIDAY) == ["BAC"]
    stats = _measure(ch, cols)
    assert _failed(stats) == {publish.CHECK_COMPLETE}
    assert stats.incomplete == ("BAC",)


def test_live_completeness_agrees_with_the_set_rule_on_random_holes(ch, whole_day):
    # Property: for any damage, the SQL's incomplete names equal the plain set
    # rule's. Seeded random rows, whole snapshots or whole contracts dropped from
    # random names. (No property-testing library is a dependency; Hypothesis
    # would search harder.)
    names = [u[0] for u in g.UNDERLYINGS]
    for seed in range(6):
        rnd = np.random.default_rng(seed)
        keep = np.ones(len(whole_day["ts"]), bool)
        for name in rnd.choice(names, size=rnd.integers(0, 4), replace=False):
            m = whole_day["underlying"] == name
            kind = rnd.integers(0, 3)
            if kind == 0:  # random rows
                keep &= ~(m & (rnd.random(len(keep)) < 0.001))
            elif kind == 1:  # whole snapshots
                gone = rnd.choice(_snapshots(whole_day, name), size=3, replace=False)
                keep &= ~(m & np.isin(whole_day["ts"], gone))
            else:  # one contract at every snapshot
                i = rnd.choice(np.flatnonzero(m))
                same = (
                    (whole_day["expiry"] == whole_day["expiry"][i])
                    & (whole_day["strike"] == whole_day["strike"][i])
                    & (whole_day["put_call"] == whole_day["put_call"][i])
                )
                keep &= ~(m & same)
        cols = _keep(whole_day, keep)
        expected = reference_incomplete(cols, FRIDAY)
        assert _measure(ch, cols).incomplete == tuple(expected), seed


# ---- call-spread slope: K1 < K2 at one snapshot and expiry --------------------


def _quote_index(cols, name, expiry_index, side, strike_index, ts_index=0):
    m = (cols["underlying"] == name) & (cols["put_call"] == side)
    e = np.unique(cols["expiry"][m])[expiry_index]
    k = np.unique(cols["strike"][m])[strike_index]
    t = _snapshots(cols, name)[ts_index]
    (i,) = np.flatnonzero(
        m & (cols["expiry"] == e) & (cols["strike"] == k) & (cols["ts"] == t)
    )
    return i


def _discounted_gap(cols, lo, hi):
    close = g._expiry_close_ns(cols["expiry"][lo].astype(object))
    years = (close - int(cols["ts"][lo])) / 1e9 / g.YEAR_SECONDS
    return (cols["strike"][hi] - cols["strike"][lo]) * math.exp(-g.RATE * years)


def plant_call_spread(cols, excess):
    """A call's bid at K1 = its ask at K2 + (K2 - K1) e^(-rT) + excess, at the
    two lowest strikes. The put ask at K1 is widened first, which only loosens
    every check, so that put-call parity still holds at K1."""
    lo = _quote_index(cols, "MSFT", -1, "C", 0, 10)
    hi = _quote_index(cols, "MSFT", -1, "C", 1, 10)
    put = _quote_index(cols, "MSFT", -1, "P", 0, 10)
    cols["ask"][put] += 10.0
    bid = cols["ask"][hi] + _discounted_gap(cols, lo, hi) + excess
    cols["bid"][lo], cols["ask"][lo] = bid, max(cols["ask"][lo], bid)


def plant_put_spread(cols, excess):
    """A put's bid at K2 = its ask at K1 + (K2 - K1) e^(-rT) + excess, at the
    two highest strikes; the call ask at K2 is widened first, for parity."""
    lo = _quote_index(cols, "META", 2, "P", -2, 300)
    hi = _quote_index(cols, "META", 2, "P", -1, 300)
    call = _quote_index(cols, "META", 2, "C", -1, 300)
    cols["ask"][call] += 10.0
    bid = cols["ask"][lo] + _discounted_gap(cols, lo, hi) + excess
    cols["bid"][hi], cols["ask"][hi] = bid, max(cols["ask"][hi], bid)


SLACK = publish.FLOAT_SLACK


@pytest.mark.parametrize("plant", [plant_call_spread, plant_put_spread])
@pytest.mark.parametrize(
    "excess, refused",
    [
        (0.01, True),
        (2 * SLACK, True),  # just past the tolerance
        (SLACK / 2, False),  # inside the tolerance
        (0.0, False),  # exactly on the bound
        (-0.01, False),
    ],
)
def test_live_a_spread_steeper_than_the_strike_gap_is_refused(
    ch, whole_day, plant, excess, refused
):
    cols = _copy(whole_day)
    plant(cols, excess)
    assert (cols["bid"] <= cols["ask"]).all()
    expected = reference_counts(cols)
    assert expected == (0, 0, 0, 0, int(refused)), expected
    stats = _measure(ch, cols)
    assert stats.slope_breaks == int(refused)
    assert _failed(stats) == ({publish.CHECK_SLOPE} if refused else set())
