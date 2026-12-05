"""The no-arbitrage and day-completeness checks of the publish gate.

Unit tests drive the decision through a fake client. The live tests run every
check's SQL on the running ClickHouse, on test-owned tables only (names that the
leftover-staging sweep never matches), and drop exactly what they created:
- a full generated day passes every check;
- each kind of planted violation is caught by its own check;
- on seeded random damage, the SQL's counts equal an independent numpy count;
- a day with a row on another date, no rows, a quote twice, or a hole in it
  (snapshots, a strike, an expiry, a side) fails, by its own check only.
Nothing here writes to market.option_quotes.
"""

import ast
import datetime as dt
import itertools
import math
import os
import random
import sys
import uuid
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from test_publish_gate import DAY, FakeClient, _live_client, _stats, _swaps

from pipeline import generator as g
from pipeline import publish, schema

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

NEW_CHECKS = {
    "out_of_bounds": publish.CHECK_BOUNDS,
    "parity_breaks": publish.CHECK_PARITY,
    "order_breaks": publish.CHECK_STRIKE_ORDER,
    "convexity_breaks": publish.CHECK_CONVEXITY,
    "slope_breaks": publish.CHECK_SLOPE,
}


def _failed(stats):
    return {c.name for c in stats.checks if not c.passed}


# ---- unit: the decision ----------------------------------------------------


def test_a_clean_day_passes_every_check():
    assert _failed(_stats()) == set()


@pytest.mark.parametrize("field", list(NEW_CHECKS))
def test_each_arbitrage_count_fails_only_its_own_check(field):
    stats = _stats(**{field: 3})
    assert _failed(stats) == {NEW_CHECKS[field]}
    (check,) = [c for c in stats.checks if c.name == NEW_CHECKS[field]]
    assert list(check.metadata.values()) == [3]


@pytest.mark.parametrize("field", list(NEW_CHECKS))
def test_an_arbitrage_violation_is_not_published(field):
    order = ["parity_breaks", "order_breaks", "convexity_breaks", "slope_breaks"]
    strikes = [1 if f == field else 0 for f in order]
    out = 1 if field == "out_of_bounds" else 0
    client = FakeClient([2_000_000, 0, 0, 20], out=out, strikes=strikes)
    result = publish.stage_check_publish(
        client,
        DAY,
        "market.stg_x",
        iter([{c: np.zeros(1) for c in g.COLUMNS}]),
        lambda m: None,
    )
    assert _failed(result) == {NEW_CHECKS[field]}
    assert _swaps(client) == 0
    assert "DROP TABLE" in client.commands[-1]


def test_a_missing_underlying_fails_and_is_named():
    names = [u[0] for u in g.UNDERLYINGS if u[0] != "NVDA"]
    stats = _stats(present=tuple(names), underlyings=len(names))
    assert _failed(stats) == {publish.CHECK_UNDERLYINGS}
    (check,) = [c for c in stats.checks if c.name == publish.CHECK_UNDERLYINGS]
    assert check.metadata == {"missing_underlyings": 1, "missing": "NVDA"}
    client = FakeClient([2_000_000, 0, 0, 19], names=names)
    result = publish.stage_check_publish(
        client, DAY, "market.stg_x", iter([]), lambda m: None
    )
    assert not result.passed and _swaps(client) == 0


def test_an_unknown_extra_underlying_does_not_stand_in_for_a_missing_one():
    names = [u[0] for u in g.UNDERLYINGS if u[0] != "SPY"] + ["XYZ"]
    assert _stats(present=tuple(names), underlyings=20).missing == ["SPY"]


def test_day_size_boundary_is_four_fifths_of_the_recent_average():
    # five days of 1000 rows: average 1000, so 800 passes and 799 does not
    assert _stats(rows=800, recent_days=5, recent_rows=5000).required_rows == 800
    assert publish.CHECK_DAY_SIZE in _failed(
        _stats(rows=799, recent_days=5, recent_rows=5000)
    )
    assert publish.CHECK_DAY_SIZE not in _failed(
        _stats(rows=800, recent_days=5, recent_rows=5000)
    )
    # no earlier day: nothing to compare with, only the 1,000,000 floor applies
    assert _failed(_stats(rows=999_999, recent_days=0, recent_rows=0)) == {
        publish.CHECK_ROWS
    }
    assert _failed(_stats(rows=2_000_000, recent_days=0, recent_rows=0)) == set()


def test_day_size_rule_agrees_with_exact_fractions_on_random_inputs():
    # Property: passed <=> rows >= 4/5 * total / days, computed with Fractions.
    # (No property-testing library is a dependency here; seeded random inputs
    # plus the exact boundary each time. Hypothesis would search harder.)
    rnd = random.Random(20261202)
    for _ in range(5000):
        days = rnd.randint(1, publish.RECENT_DAYS)
        total = sum(rnd.randint(0, 9_000_000) for _ in range(days))
        bar = Fraction(4, 5) * Fraction(total, days)
        for rows in {
            rnd.randint(0, 9_000_000),
            int(bar),
            int(bar) + 1,
            max(int(bar) - 1, 0),
        }:
            s = _stats(rows=rows, recent_days=days, recent_rows=total)
            ok = publish.CHECK_DAY_SIZE not in _failed(s)
            assert ok == (rows >= bar), (rows, days, total)


def test_the_short_day_is_not_published():
    # recent days average 4,488,680; a day of 3,500,000 (78%) is refused
    client = FakeClient([3_500_000, 0, 0, 20], recent=(5, 5 * 4_488_680))
    result = publish.stage_check_publish(
        client, DAY, "market.stg_x", iter([]), lambda m: None
    )
    assert _failed(result) == {publish.CHECK_DAY_SIZE}
    assert _swaps(client) == 0


def test_every_check_has_one_dagster_spec_with_a_description():
    # pipeline/definitions.py needs dagster, which the host test tools do not
    # have, so its CHECK_DESCRIPTIONS keys are read from the source.
    with open(os.path.join(ROOT, "pipeline", "definitions.py")) as f:
        tree = ast.parse(f.read())
    (desc,) = [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "CHECK_DESCRIPTIONS" for t in n.targets)
    ]
    keys = [getattr(publish, k.attr) for k in desc.keys]
    assert keys == [c.name for c in _stats().checks]
    assert len(set(keys)) == len(keys)
    assert all(v is not None for v in desc.values)


def test_dividend_yields_reach_the_sql_from_the_generator(monkeypatch):
    sql = publish.rows_sql("market.stg_x", DAY)
    for name, *_ in g.UNDERLYINGS:
        assert f"'{name}'" in sql
    monkeypatch.setitem(g.DIVIDEND_YIELDS, "SPY", 0.123456)
    assert "0.123456" in publish.rows_sql("market.stg_x", DAY)
    assert "0.123456" in publish.strikes_sql("market.stg_x")


# ---- an independent count of the same rules, in numpy -----------------------


def _years(cols):
    close = {e: g._expiry_close_ns(e.astype(object)) for e in np.unique(cols["expiry"])}
    close_ns = np.array([close[e] for e in cols["expiry"]], dtype=np.int64)
    return (close_ns - cols["ts"]) / 1e9 / g.YEAR_SECONDS


def reference_counts(cols):
    """(out_of_bounds, parity_breaks, order_breaks, convexity_breaks,
    slope_breaks) by the textbook rules, written out row by row and group by
    group."""
    t = _years(cols)
    q = np.array([g.dividend_yield(n) for n in cols["underlying"]])
    dq = np.exp(-q * t)
    carried = cols["underlying_price"] * dq
    disc = cols["strike"] * np.exp(-g.RATE * t)
    tol = publish.SPOT_ROUNDING * dq + publish.FLOAT_SLACK
    bid, ask, call = cols["bid"], cols["ask"], cols["put_call"] == "C"
    out = np.where(
        call,
        (bid > carried + tol) | (ask < np.maximum(0, carried - disc) - tol),
        (bid > disc + publish.FLOAT_SLACK)
        | (ask < np.maximum(0, disc - carried) - tol),
    )

    by_strike = {}
    for i in range(len(bid)):
        key = (
            cols["underlying"][i],
            cols["expiry"][i],
            cols["ts"][i],
            cols["strike"][i],
        )
        by_strike.setdefault(key, []).append(i)
    parity = 0
    sides = {}  # (underlying, expiry, ts, side) -> {strike: (best bid, best ask)}
    for key, rows in by_strike.items():
        c = [i for i in rows if call[i]]
        p = [i for i in rows if not call[i]]
        for side, idx in (("C", c), ("P", p)):
            if idx:
                sides.setdefault((*key[:3], side), {})[key[3]] = (
                    max(bid[i] for i in idx),
                    min(ask[i] for i in idx),
                    t[idx[0]],
                )
        if c and p:
            i0 = rows[0]
            lo = max(bid[i] for i in c) - min(ask[i] for i in p)
            hi = min(ask[i] for i in c) - max(bid[i] for i in p)
            s = cols["underlying_price"][rows]
            below = lo > s.min() * dq[i0] - disc[i0] + tol[i0]
            above = hi < s.max() * dq[i0] - disc[i0] - tol[i0]
            parity += below or above
    order = convex = slope = 0
    slack = publish.FLOAT_SLACK
    for (*_, side), quotes in sides.items():
        ks = sorted(quotes)
        for k1, k2 in itertools.pairwise(ks):
            (b1, a1, years), (b2, a2, _) = quotes[k1], quotes[k2]
            order += (b2 > a1 + slack) if side == "C" else (b1 > a2 + slack)
            # a vertical spread pays at most K2 - K1 at expiry
            gap = (k2 - k1) * math.exp(-g.RATE * years)
            slope += (b1 - a2 > gap + slack) if side == "C" else (b2 - a1 > gap + slack)
        for k1, k2, k3 in zip(ks, ks[1:], ks[2:]):
            if abs((k3 - k2) - (k2 - k1)) <= publish.STRIKE_SLACK:
                convex += quotes[k1][1] - 2 * quotes[k2][0] + quotes[k3][1] < -slack
    return int(out.sum()), parity, int(order), int(convex), int(slope)


# ---- against the running ClickHouse -----------------------------------------

FRIDAY = dt.date(2026, 11, 27)  # generated only; never published
SNAPSHOTS = 3  # snapshots per underlying in the small days


class Tables:
    """A live client plus the test-owned tables it made, all dropped at the end."""

    def __init__(self, client):
        self.client = client
        self.made = []
        # Stands in for the live table where a small day must not be compared
        # with real 4.49M-row days: no earlier day, so only the floor applies.
        self.no_history = self.new()

    def new(self):
        name = f"market.option_quotes_staging_tchk_{uuid.uuid4().hex[:10]}"
        assert not schema.STAGING_NAME.fullmatch(name)  # the sweep never takes it
        self.client.command(schema.create_staging(name))
        self.made.append(name)
        return name

    def drop_all(self):
        for name in self.made:
            self.client.command(schema.drop_staging(name))


@pytest.fixture(scope="module")
def ch():
    tables = Tables(_live_client())
    try:
        yield tables
    finally:
        tables.drop_all()


def _load(client, table, batches):
    for b in batches:
        client.insert(
            table,
            [publish._insertable(b[c]) for c in g.COLUMNS],
            column_names=list(g.COLUMNS),
            column_oriented=True,
        )


def _measure(ch, cols, live=None, day=FRIDAY):
    table = ch.new()
    _load(ch.client, table, [cols])
    try:
        return publish.measure_day(ch.client, day, table, live=live or ch.no_history)
    finally:
        ch.client.command(schema.drop_staging(table))


@pytest.fixture(scope="module")
def small_day():
    """The first SNAPSHOTS snapshots of every underlying on FRIDAY, as one
    columns dict: every name present, small enough to load in a moment."""
    parts = []
    for b in g.generate_day(FRIDAY):
        keep = np.isin(b["ts"], np.unique(b["ts"])[:SNAPSHOTS])
        parts.append({c: v[keep] for c, v in b.items()})
    return {c: np.concatenate([p[c] for p in parts]) for c in g.COLUMNS}


def _copy(cols):
    return {c: v.copy() for c, v in cols.items()}


def _counts(stats):
    return (
        stats.out_of_bounds,
        stats.parity_breaks,
        stats.order_breaks,
        stats.convexity_breaks,
        stats.slope_breaks,
    )


def test_live_a_full_generated_day_passes_every_check(ch):
    # judged against the real earlier days in the live table, read only
    table = ch.new()
    _load(ch.client, table, g.generate_day(FRIDAY))
    stats = publish.measure_day(ch.client, FRIDAY, table, live=schema.TABLE)
    ch.client.command(schema.drop_staging(table))
    assert stats.rows == 4_488_680
    assert [c.name for c in stats.checks if not c.passed] == []
    assert _counts(stats) == (0, 0, 0, 0, 0)


def test_live_the_small_day_is_clean_both_ways(ch, small_day):
    assert reference_counts(small_day) == (0, 0, 0, 0, 0)
    stats = _measure(ch, small_day)
    assert _counts(stats) == (0, 0, 0, 0, 0)
    assert stats.missing == []


def _row(cols, name, expiry_index, side, strike_index, ts_index=0):
    """Index of one quote: underlying, nth expiry, side, nth strike, nth snapshot."""
    m = (cols["underlying"] == name) & (cols["put_call"] == side)
    e = np.unique(cols["expiry"][m])[expiry_index]
    m &= cols["expiry"] == e
    k = np.unique(cols["strike"][m])[strike_index]
    t = np.unique(cols["ts"][m])[ts_index]
    (i,) = np.flatnonzero(m & (cols["strike"] == k) & (cols["ts"] == t))
    return i


def _bounds(cols, i):
    t = _years({c: v[i : i + 1] for c, v in cols.items()})[0]
    carried = cols["underlying_price"][i] * np.exp(
        -g.dividend_yield(cols["underlying"][i]) * t
    )
    disc = cols["strike"][i] * np.exp(-g.RATE * t)
    return carried, disc


def _set(cols, i, bid, ask):
    cols["bid"][i], cols["ask"][i] = bid, ask


def plant_call_ask_below_intrinsic(cols, miss=0.02):
    i = _row(cols, "SPY", -1, "C", 0)  # deepest in-the-money call
    carried, disc = _bounds(cols, i)
    ask = carried - disc - miss
    _set(cols, i, min(cols["bid"][i], ask), ask)


def plant_put_ask_below_intrinsic(cols, miss=0.02):
    i = _row(cols, "QQQ", -1, "P", -1)  # deepest in-the-money put
    carried, disc = _bounds(cols, i)
    ask = disc - carried - miss
    _set(cols, i, min(cols["bid"][i], ask), ask)


def plant_call_bid_above_spot(cols, miss=0.02):
    i = _row(cols, "XOM", 0, "C", 0)
    carried, _ = _bounds(cols, i)
    _set(cols, i, carried + miss, carried + miss + 0.05)


def plant_put_bid_above_strike(cols, miss=0.02):
    i = _row(cols, "JPM", 0, "P", -1)
    _, disc = _bounds(cols, i)
    _set(cols, i, disc + miss, disc + miss + 0.05)


def plant_parity_break(cols):
    # the at-the-money call of SPY's longest expiry made dearer by $1 at one
    # snapshot; it stays inside its bounds and its strike neighbours
    i = _row(cols, "SPY", -1, "C", 20)
    _set(cols, i, cols["bid"][i] + 1.0, cols["ask"][i] + 1.0)


def plant_strike_order_break(cols):
    # a call at the higher strike bid above the ask of its lower neighbour
    lo = _row(cols, "AAPL", 2, "C", 20)
    hi = _row(cols, "AAPL", 2, "C", 21)
    _set(cols, hi, cols["ask"][lo] + 0.10, cols["ask"][lo] + 0.20)


def plant_put_strike_order_break(cols):
    lo = _row(cols, "MSFT", 2, "P", 20)
    hi = _row(cols, "MSFT", 2, "P", 21)
    _set(cols, lo, cols["ask"][hi] + 0.10, cols["ask"][hi] + 0.20)


def plant_convexity_break(cols):
    # the middle of three put strikes bid above the average of its neighbours'
    # asks, while still below the upper neighbour's ask (no order break)
    k1, k2, k3 = (_row(cols, "NVDA", -1, "P", s) for s in (30, 31, 32))
    bid = (cols["ask"][k1] + cols["ask"][k3]) / 2 + 0.03
    assert bid < cols["ask"][k3] and cols["bid"][k1] <= cols["ask"][k2]
    _set(cols, k2, bid, bid + 0.01)


PLANTS = {
    "call_ask_below_intrinsic": (plant_call_ask_below_intrinsic, 0),
    "put_ask_below_intrinsic": (plant_put_ask_below_intrinsic, 0),
    "call_bid_above_spot": (plant_call_bid_above_spot, 0),
    "put_bid_above_strike": (plant_put_bid_above_strike, 0),
    "parity_break": (plant_parity_break, 1),
    "strike_order_break": (plant_strike_order_break, 2),
    "put_strike_order_break": (plant_put_strike_order_break, 2),
    "convexity_break": (plant_convexity_break, 3),
}


@pytest.mark.parametrize("plant", list(PLANTS))
def test_live_a_planted_violation_is_caught_by_its_check(ch, small_day, plant):
    fn, target = PLANTS[plant]
    cols = _copy(small_day)
    fn(cols)
    assert (cols["bid"] <= cols["ask"]).all() and (cols["bid"] >= 0).all()
    expected = reference_counts(cols)
    assert expected[target] >= 1, expected  # the plant is a violation by the rules
    stats = _measure(ch, cols)
    assert _counts(stats) == expected
    name = list(NEW_CHECKS.values())[target]
    assert name in _failed(stats)
    # Only arbitrage checks fail (a plant can imply another kind, which the
    # count comparison covers), plus the row floor and the completeness of a
    # day of three snapshots.
    assert _failed(stats) <= {
        publish.CHECK_ROWS,
        publish.CHECK_COMPLETE,
        *NEW_CHECKS.values(),
    }


@pytest.mark.parametrize(
    "fn",
    [
        plant_call_ask_below_intrinsic,
        plant_put_ask_below_intrinsic,
        plant_call_bid_above_spot,
    ],
)
def test_live_a_bound_missed_by_less_than_spot_rounding_is_allowed(ch, small_day, fn):
    # half a cent of spot rounding can move a bound with S in it; 0.002 is inside
    cols = _copy(small_day)
    fn(cols, miss=0.002)
    assert _measure(ch, cols).out_of_bounds == 0


def test_live_the_put_bid_bound_has_no_spot_in_it_so_no_rounding_allowance(
    ch, small_day
):
    cols = _copy(small_day)
    plant_put_bid_above_strike(cols, miss=0.002)
    assert _measure(ch, cols).out_of_bounds == 1


def test_live_the_sql_counts_equal_the_numpy_counts_on_random_damage(ch, small_day):
    # Property: for any damage, the SQL and the independent count agree. Seeded
    # random nudges of bid and ask, on the cent grid, to a random share of rows.
    for seed in range(8):
        rnd = np.random.default_rng(seed)
        cols = _copy(small_day)
        n = len(cols["bid"])
        hit = rnd.random(n) < rnd.choice([0.001, 0.01, 0.05])
        bump = np.round(rnd.normal(0, 0.5, n), 2) * hit
        cols["bid"] = np.maximum(np.round(cols["bid"] + bump, 2), 0.0)
        cols["ask"] = np.maximum(
            np.round(cols["ask"] + bump + np.round(rnd.normal(0, 0.05, n), 2) * hit, 2),
            cols["bid"],
        )
        expected = reference_counts(cols)
        assert sum(expected) > 0, seed
        assert _counts(_measure(ch, cols)) == expected, seed


def test_live_a_day_missing_one_underlying_fails(ch, small_day):
    keep = small_day["underlying"] != "TSLA"
    stats = _measure(ch, {c: v[keep] for c, v in small_day.items()})
    assert stats.missing == ["TSLA"]
    assert publish.CHECK_UNDERLYINGS in _failed(stats)
    assert _counts(stats) == (0, 0, 0, 0, 0)


def test_live_dividend_yields_in_the_sql_match_the_generator(ch):
    names = [u[0] for u in g.UNDERLYINGS]
    got = ch.client.query(
        f"SELECT underlying, {publish._yield_sql()} "
        f"FROM (SELECT arrayJoin({names!r}) AS underlying)"
    ).result_rows
    assert dict(got) == {n: g.dividend_yield(n) for n in names}


def test_live_time_to_expiry_in_the_sql_matches_the_generator(ch):
    # includes expiries across both 2026 clock changes (8 March, 1 November)
    cases = [
        (dt.date(2026, 3, 13), dt.datetime(2026, 3, 6, 14, 30, tzinfo=dt.UTC)),
        (dt.date(2026, 11, 6), dt.datetime(2026, 10, 30, 13, 30, tzinfo=dt.UTC)),
        (dt.date(2026, 12, 18), dt.datetime(2026, 11, 27, 20, 59, tzinfo=dt.UTC)),
        (dt.date(2025, 12, 31), dt.datetime(2025, 12, 31, 20, 59, tzinfo=dt.UTC)),
    ]
    for expiry, ts_utc in cases:
        ts_ns = int(ts_utc.timestamp()) * 10**9
        (got,) = ch.client.query(
            f"SELECT {publish._T} FROM (SELECT toDate(%(e)s) AS expiry, "
            "fromUnixTimestamp64Nano(toInt64(%(t)s), 'UTC') AS ts)",
            parameters={"e": expiry.isoformat(), "t": ts_ns},
        ).result_rows[0]
        want = (g._expiry_close_ns(expiry) - ts_ns) / 1e9 / g.YEAR_SECONDS
        assert got == pytest.approx(want, rel=0, abs=1e-12), expiry


# ---- day size against earlier days, on a test-owned stand-in for the live table


def _rows_on(cols, day, n):
    out = {c: v[:n].copy() for c, v in cols.items()}
    out["trade_date"] = np.full(n, day, dtype="datetime64[D]")
    return out


def test_live_day_size_reads_only_the_five_days_before(ch, small_day):
    day = dt.date(2025, 6, 13)  # before the partitions start; test tables only
    live = ch.new()
    earlier = [day - dt.timedelta(days=d) for d in range(1, 7)]
    counts = [1000, 1000, 1000, 1000, 1000, 100]  # newest first; the 6th is out
    later = day + dt.timedelta(days=3)
    _load(
        ch.client,
        live,
        [_rows_on(small_day, d, n) for d, n in zip(earlier, counts)]
        + [_rows_on(small_day, day, 5000), _rows_on(small_day, later, 9000)],
    )

    def measured(rows):
        return _measure(ch, _rows_on(small_day, day, rows), live=live, day=day)

    short = measured(799)
    assert (short.recent_days, short.recent_rows) == (5, 5000)
    assert short.required_rows == 800
    assert publish.CHECK_DAY_SIZE in _failed(short)
    assert publish.CHECK_DAY_SIZE not in _failed(measured(800))
    (check,) = [c for c in short.checks if c.name == publish.CHECK_DAY_SIZE]
    assert check.metadata == {
        "rows": 799,
        "recent_days": 5,
        "recent_average_rows": 1000.0,
        "required_rows": 800,
    }


def test_live_day_size_with_no_earlier_day_passes(ch, small_day):
    day = dt.date(2025, 6, 13)
    live = ch.new()
    _load(ch.client, live, [_rows_on(small_day, day + dt.timedelta(days=1), 5000)])
    stats = _measure(ch, _rows_on(small_day, day, 10), live=live, day=day)
    assert (stats.recent_days, stats.recent_rows) == (0, 0)
    assert publish.CHECK_DAY_SIZE not in _failed(stats)


# ---- non-finite prices ------------------------------------------------------
# Every comparison with NaN is false, so a NaN price reports zero violations on
# every other check. The gate must fail such a day by name.

FINITE_CHECK = "prices_are_finite_numbers"
PRICE_COLUMNS = ["bid", "ask", "strike", "underlying_price"]


def test_a_non_finite_price_fails_its_check_and_is_not_published():
    client = FakeClient([2_000_000, 0, 0, 20], non_finite=4)
    result = publish.stage_check_publish(
        client,
        DAY,
        "market.stg_x",
        iter([{c: np.zeros(1) for c in g.COLUMNS}]),
        lambda m: None,
    )
    assert _failed(result) == {FINITE_CHECK}
    (check,) = [c for c in result.checks if c.name == FINITE_CHECK]
    assert list(check.metadata.values()) == [4]
    assert _swaps(client) == 0
    assert "DROP TABLE" in client.commands[-1]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "+inf", "-inf"])
@pytest.mark.parametrize("column", PRICE_COLUMNS)
def test_live_a_non_finite_price_fails_the_gate(ch, small_day, column, bad):
    cols = _copy(small_day)
    planted = [3, 50]
    cols[column][planted] = bad
    table = ch.new()
    _load(ch.client, table, [cols])
    try:
        # min_rows=0: the small day's row floor must not be what fails it
        stats = publish.measure_day(
            ch.client, FRIDAY, table, min_rows=0, live=ch.no_history
        )
    finally:
        ch.client.command(schema.drop_staging(table))
    assert not stats.passed
    (check,) = [c for c in stats.checks if c.name == FINITE_CHECK]
    assert not check.passed
    assert list(check.metadata.values()) == [len(planted)]


def test_live_a_finite_day_passes_the_finite_check(ch, small_day):
    stats = _measure(ch, small_day)
    (check,) = [c for c in stats.checks if c.name == FINITE_CHECK]
    assert check.passed and list(check.metadata.values()) == [0]
