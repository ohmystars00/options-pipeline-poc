"""Stage a day, check it, and publish it only if it passes. No Dagster here.

The no-arbitrage checks are price bounds, put-call parity, strike order,
call-spread slope and convexity across strikes, for European options on a stock
with a continuous dividend yield: Merton (1973), "Theory of Rational Option
Pricing"; Hull, "Options, Futures, and Other Derivatives". They compare quotes
of one snapshot and one expiry. Freedom from calendar arbitrage (across
expiries) is not checked on the stored quotes: tests/test_generator.py
checks it on the generator's volatility surface.

The day guard, the duplicate check and the completeness check make sure the
staged rows are exactly one whole day: every check reads the whole staging
table, while REPLACE PARTITION moves only the named day.
"""

import datetime as dt
import re
from dataclasses import dataclass

import numpy as np

from pipeline import schema
from pipeline.generator import (
    COLUMNS,
    DIVIDEND_YIELDS,
    RATE,
    SNAPSHOT_MINUTES,
    UNDERLYINGS,
    YEAR_SECONDS,
    expiries,
    snapshot_times,
)

MIN_ROWS_PER_DAY = 1_000_000

CHECK_ROWS = "at_least_a_million_rows"
CHECK_SPREAD = "bid_not_above_ask"
CHECK_PRICES = "no_negative_prices"
CHECK_FINITE = "prices_are_finite_numbers"
CHECK_BOUNDS = "prices_within_no_arbitrage_bounds"
CHECK_PARITY = "put_call_parity_holds"
CHECK_STRIKE_ORDER = "prices_ordered_across_strikes"
CHECK_SLOPE = "call_spreads_within_the_strike_gap"
CHECK_CONVEXITY = "prices_convex_across_strikes"
CHECK_UNDERLYINGS = "every_underlying_present"
CHECK_ON_DAY = "every_row_is_on_the_day"
CHECK_UNIQUE = "no_quote_staged_twice"
CHECK_COMPLETE = "every_underlying_complete"
CHECK_DAY_SIZE = "day_size_near_recent_days"

# A day must hold at least RECENT_SHARE of the average row count of the last
# RECENT_DAYS days published before it. A day has 7 or 8 expiries, so normal
# days differ by about 1/8 (12.5%); 80% lets that through and stops a day that
# lost a sizeable part of itself. Kept as a fraction so the comparison is exact
# integer arithmetic.
RECENT_DAYS = 5
RECENT_SHARE = (4, 5)

# underlying_price is stored rounded to the cent, while the generator priced the
# options from the unrounded spot, so a stored spot is off by at most half a
# cent. Every bound that contains S * exp(-qT) can move by that much times
# exp(-qT); SPOT_ROUNDING * exp(-qT) is allowed for it.
SPOT_ROUNDING = 0.005
# Float64 sums and exponentials of prices of a few thousand dollars err by about
# 1e-12; a millionth of a dollar covers that and is far below the 0.01 tick, so
# it cannot hide a real violation. Every comparison allows it.
FLOAT_SLACK = 1e-6
# Strikes are a round grid (steps of 0.5 and up), so equal spacing is exact up
# to float noise.
STRIKE_SLACK = 1e-6


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    metadata: dict


def _insertable(column: np.ndarray):
    """clickhouse-connect writes Date and DateTime64 from plain ints (days, ticks)."""
    if column.dtype.kind == "M":
        return column.astype(np.int64).tolist()
    if column.dtype == np.int64:
        return column.tolist()
    return column


EXPECTED_UNDERLYINGS: tuple[str, ...] = tuple(u[0] for u in UNDERLYINGS)


@dataclass
class DayStats:
    rows: int
    crossed: int
    negative: int
    non_finite: int  # rows with a NaN or infinite bid, ask, strike or underlying_price
    underlyings: int
    present: tuple[str, ...]  # distinct underlyings in the day
    out_of_bounds: int  # quotes outside the no-arbitrage price bounds
    parity_breaks: int  # (underlying, expiry, strike, ts) where parity fails
    order_breaks: int  # neighbouring strike pairs priced the wrong way round
    convexity_breaks: int  # equally spaced strike triples that are not convex
    slope_breaks: int  # neighbouring strike pairs whose spread exceeds the gap
    off_day: int  # rows whose trade_date is not the day being loaded
    duplicates: int  # rows beyond the first with the same quote key
    incomplete: tuple[str, ...]  # underlyings missing a snapshot, contract or expiry
    recent_days: int  # days published before this one that were compared
    recent_rows: int  # their total row count
    min_rows: int = MIN_ROWS_PER_DAY

    @property
    def missing(self) -> list[str]:
        return [n for n in EXPECTED_UNDERLYINGS if n not in set(self.present)]

    @property
    def required_rows(self) -> int:
        """Fewest rows the day may have next to recent days: RECENT_SHARE of
        their average, rounded up, in integers (ceil(4 * total / (5 * days)))
        so the boundary is exact. 0 when there is no earlier day."""
        num, den = RECENT_SHARE
        if self.recent_days == 0:
            return 0
        return -(-num * self.recent_rows // (den * self.recent_days))

    @property
    def checks(self) -> list[Check]:
        """The one definition of the quality checks. Both the publish decision
        and the check results shown in Dagster come from here."""
        average = self.recent_rows / self.recent_days if self.recent_days else 0.0
        return [
            Check(CHECK_ROWS, self.rows >= self.min_rows, {"rows": self.rows}),
            Check(CHECK_SPREAD, self.crossed == 0, {"bid_above_ask": self.crossed}),
            Check(CHECK_PRICES, self.negative == 0, {"negative": self.negative}),
            # Every comparison with NaN is false, so a NaN price would pass all the
            # other price checks; this one is what stops such a day.
            Check(
                CHECK_FINITE,
                self.non_finite == 0,
                {"rows_with_non_finite_prices": self.non_finite},
            ),
            Check(
                CHECK_BOUNDS,
                self.out_of_bounds == 0,
                {"quotes_out_of_bounds": self.out_of_bounds},
            ),
            Check(
                CHECK_PARITY,
                self.parity_breaks == 0,
                {"call_put_pairs_off_parity": self.parity_breaks},
            ),
            Check(
                CHECK_STRIKE_ORDER,
                self.order_breaks == 0,
                {"strike_pairs_out_of_order": self.order_breaks},
            ),
            Check(
                CHECK_SLOPE,
                self.slope_breaks == 0,
                {"strike_pairs_too_steep": self.slope_breaks},
            ),
            Check(
                CHECK_CONVEXITY,
                self.convexity_breaks == 0,
                {"strike_triples_not_convex": self.convexity_breaks},
            ),
            Check(
                CHECK_UNDERLYINGS,
                not self.missing,
                {
                    "missing_underlyings": len(self.missing),
                    "missing": ", ".join(self.missing),
                },
            ),
            # REPLACE PARTITION moves only the named day: a row on another day
            # would pass every check above and never be published, and a day
            # with no rows of its own would replace the live day with nothing.
            Check(
                CHECK_ON_DAY,
                self.off_day == 0 and self.rows - self.off_day > 0,
                {
                    "rows_on_the_day": self.rows - self.off_day,
                    "rows_on_other_days": self.off_day,
                },
            ),
            Check(
                CHECK_UNIQUE, self.duplicates == 0, {"extra_copies": self.duplicates}
            ),
            Check(
                CHECK_COMPLETE,
                not self.incomplete,
                {
                    "incomplete_underlyings": len(self.incomplete),
                    "incomplete": ", ".join(self.incomplete),
                },
            ),
            Check(
                CHECK_DAY_SIZE,
                self.rows >= self.required_rows,
                {
                    "rows": self.rows,
                    "recent_days": self.recent_days,
                    "recent_average_rows": round(average, 1),
                    "required_rows": self.required_rows,
                },
            ),
        ]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


# ---- SQL --------------------------------------------------------------------

_NAME = re.compile(r"[A-Z][A-Z0-9.]*")


def _yield_sql() -> str:
    """q per row from pipeline.generator.DIVIDEND_YIELDS, the one source of the
    yields. An unknown underlying gets q = 0 (no dividend)."""
    names = sorted(DIVIDEND_YIELDS)
    assert all(_NAME.fullmatch(n) for n in names), names  # safe as SQL literals
    return (
        "transform(toString(underlying), "
        f"[{', '.join(repr(n) for n in names)}], "
        f"[{', '.join(repr(float(DIVIDEND_YIELDS[n])) for n in names)}], 0.)"
    )


# T in years from the snapshot to the expiry's 16:00 New York close, the way
# the generator computes it (pipeline.generator._expiry_close_ns, YEAR_SECONDS).
_T = (
    "((toUnixTimestamp(makeDateTime(toYear(expiry), toMonth(expiry), "
    "toDayOfMonth(expiry), 16, 0, 0, 'America/New_York')) "
    f"- toUnixTimestamp64Nano(ts) / 1e9) / {YEAR_SECONDS!r})"
)


def _date(day: dt.date) -> str:
    return f"toDate('{day.isoformat()}')"  # isoformat of a date: safe as SQL


# What identifies one quote within a day: the table's sort key
# (schema.CREATE_TABLE: ORDER BY underlying, expiry, strike, put_call, ts).
QUOTE_KEY = ("ts", "underlying", "expiry", "strike", "put_call")


def rows_sql(staging: str, day: dt.date) -> str:
    """One pass over the rows: counts, names, the per-quote price bounds, rows
    dated other than `day`, and copies of a quote key.

    With carried = S*exp(-qT) and disc = K*exp(-rT) (Merton 1973):
      call: bid <= carried,  ask >= max(0, carried - disc)
      put:  bid <= disc,     ask >= max(0, disc - carried)
    """
    tol = f"({SPOT_ROUNDING!r} * dq + {FLOAT_SLACK!r})"
    out = (
        "if(put_call = 'C', "
        f"bid > carried + {tol} OR ask < greatest(0., carried - disc) - {tol}, "
        f"bid > disc + {FLOAT_SLACK!r} OR ask < greatest(0., disc - carried) - {tol})"
    )
    return f"""
SELECT count(), countIf(bid > ask), countIf(bid < 0 OR ask < 0),
       uniqExact(underlying), groupUniqArray(toString(underlying)),
       countIf({out}),
       countIf(NOT (isFinite(bid) AND isFinite(ask) AND isFinite(strike)
                    AND isFinite(underlying_price))),
       countIf(trade_date != {_date(day)}),
       count() - uniqExact({", ".join(QUOTE_KEY)})
FROM (
    SELECT trade_date, ts, expiry, bid, ask, strike, underlying_price, underlying,
           put_call,
           exp(-{_yield_sql()} * {_T}) AS dq,
           underlying_price * dq AS carried,
           strike * exp(-{RATE!r} * {_T}) AS disc
    FROM {staging}
)"""


def strikes_sql(staging: str) -> str:
    """Put-call parity, strike order, call-spread slope and convexity in one
    aggregation.

    Inner: one row per (underlying, expiry, ts, strike). Where a strike holds
    more than one call (or put), the highest bid and lowest ask are kept, the
    strictest pair, so a duplicate can never hide a violation.
    Parity (European, yield q): C - P = S*exp(-qT) - K*exp(-rT). Bid and ask
    bracket each price, so the parity value must lie in
    [C_bid - P_ask, C_ask - P_bid]; checked at the lowest and the highest stored
    spot of the strike, allowing SPOT_ROUNDING * exp(-qT).
    Outer: per (underlying, expiry, ts), the strikes in order. Calls fall and
    puts rise with strike, so for neighbours K1 < K2 a call's bid at K2 may not
    exceed its ask at K1, and a put's bid at K1 may not exceed its ask at K2.
    Nor can they move by more than the discounted strike gap (a call spread
    pays at most K2 - K1 at expiry; Merton 1973): a call's bid at K1 minus its
    ask at K2, and a put's bid at K2 minus its ask at K1, may not exceed
    (K2 - K1) * exp(-rT), which is disc(K2) - disc(K1). No spot in it, so only
    FLOAT_SLACK is allowed.
    Prices are convex in strike (Breeden-Litzenberger: the second derivative is
    the discounted risk-neutral density), so for equally spaced neighbours
    K1 < K2 < K3, ask(K1) - 2 * bid(K2) + ask(K3) may not be negative.
    """
    slack = repr(FLOAT_SLACK)
    tol = f"({SPOT_ROUNDING!r} * dq + {slack})"

    # c and p are each side's (strike, bid, ask, disc) tuples sorted by strike;
    # i runs over neighbouring pairs (i, i + 1) or triples (i, i + 1, i + 2).
    def order(x):
        if x == "c":  # call: bid(K2) above ask(K1)
            bad = f"c[i + 1].2 > c[i].3 + {slack}"
        else:  # put: bid(K1) above ask(K2)
            bad = f"p[i].2 > p[i + 1].3 + {slack}"
        return f"arrayCount(i -> {bad}, arrayEnumerate(arrayPopBack({x})))"

    def slope(x):
        if x == "c":  # call: bid(K1) - ask(K2) above the discounted gap
            bad = f"c[i].2 - c[i + 1].3 > c[i + 1].4 - c[i].4 + {slack}"
        else:  # put: bid(K2) - ask(K1) above the discounted gap
            bad = f"p[i + 1].2 - p[i].3 > p[i + 1].4 - p[i].4 + {slack}"
        return f"arrayCount(i -> {bad}, arrayEnumerate(arrayPopBack({x})))"

    def convex(x):
        return (
            f"arrayCount(i -> abs(({x}[i + 2].1 - {x}[i + 1].1) - ({x}[i + 1].1 - {x}[i].1)) "
            f"<= {STRIKE_SLACK!r} AND {x}[i].3 - 2 * {x}[i + 1].2 + {x}[i + 2].3 < -{slack}, "
            f"arrayEnumerate(arrayPopBack(arrayPopBack({x}))))"
        )

    return f"""
SELECT sum(parity), sum({order("c")} + {order("p")}), sum({convex("c")} + {convex("p")}),
       sum({slope("c")} + {slope("p")})
FROM (
    SELECT sum(parity_off) AS parity,
           arraySort(groupArrayIf((strike, cb, ca, disc), nc > 0)) AS c,
           arraySort(groupArrayIf((strike, pb, pa, disc), np > 0)) AS p
    FROM (
        SELECT underlying, expiry, ts, strike,
               countIf(put_call = 'C') AS nc, countIf(put_call = 'P') AS np,
               maxIf(bid, put_call = 'C') AS cb, minIf(ask, put_call = 'C') AS ca,
               maxIf(bid, put_call = 'P') AS pb, minIf(ask, put_call = 'P') AS pa,
               exp(-{_yield_sql()} * {_T}) AS dq,
               strike * exp(-{RATE!r} * {_T}) AS disc,
               nc > 0 AND np > 0 AND (
                   cb - pa > min(underlying_price) * dq - disc + {tol}
                   OR ca - pb < max(underlying_price) * dq - disc - {tol}
               ) AS parity_off
        FROM {staging}
        GROUP BY underlying, expiry, ts, strike
    )
    GROUP BY underlying, expiry, ts
)"""


def complete_sql(staging: str, day: dt.date) -> str:
    """Per underlying, whether its quotes are a whole day, in one aggregation;
    returns the names of the underlyings that are not, sorted.

    A whole day, as pipeline/generator.py makes it, for each underlying:
    - every snapshot of the session (snapshot_times: SNAPSHOT_MINUTES, one per
      minute from 09:30 New York) and no snapshot off that grid;
    - every snapshot carries the same contracts (expiry, strike, call/put): the
      distinct (snapshot, contract) pairs number contracts x snapshots;
    - the contracts are every expiry x every strike x both sides, so no side is
      missing for an expiry and no strike for one expiry or side;
    - the expiries are exactly generator.expiries(day);
    - the strikes are equally spaced, so none is missing between two others.
    A strike lost at the edge of the grid from every expiry, side and snapshot
    of a name passes; the day-size check is what limits such a loss.
    A name with no rows at all is the every_underlying_present check's.
    """
    times = snapshot_times(day)
    step = int(times[1] - times[0])
    exps = ", ".join(_date(e) for e in expiries(day))
    return f"""
SELECT arraySort(groupArrayIf(name, NOT whole))
FROM (
    SELECT toString(underlying) AS name,
           uniqExactIf(ts, on_grid) = {SNAPSHOT_MINUTES} AND countIf(NOT on_grid) = 0
               AS every_snapshot,
           uniqExact(ts, expiry, strike, put_call)
               = uniqExact(expiry, strike, put_call) * uniqExact(ts) AS same_contracts,
           uniqExact(expiry, strike, put_call)
               = uniqExact(expiry) * uniqExact(strike) * 2
               AND uniqExact(put_call) = 2 AS full_grid,
           arraySort(groupUniqArray(expiry)) = [{exps}] AS every_expiry,
           arraySort(groupUniqArray(strike)) AS ks,
           arrayAll(g -> abs(g - (ks[2] - ks[1])) <= {STRIKE_SLACK!r},
                    arrayPopFront(arrayDifference(ks))) AS evenly_spaced,
           every_snapshot AND same_contracts AND full_grid AND every_expiry
               AND evenly_spaced AS whole
    FROM (
        SELECT underlying, ts, expiry, strike, put_call,
               toUnixTimestamp64Nano(ts) - {int(times[0])} AS since_open,
               since_open >= 0 AND since_open <= {int(times[-1] - times[0])}
                   AND modulo(since_open, {step}) = 0 AS on_grid
        FROM {staging}
    )
    GROUP BY underlying
)"""


def recent_sql(live: str) -> str:
    """Row counts of the last RECENT_DAYS days published before the day."""
    return f"""
SELECT count(), sum(c) FROM (
    SELECT trade_date, count() AS c FROM {live}
    WHERE trade_date < %(d)s
    GROUP BY trade_date ORDER BY trade_date DESC LIMIT {RECENT_DAYS}
)"""


def measure_day(
    client,
    day: dt.date,
    staging: str,
    min_rows: int = MIN_ROWS_PER_DAY,
    live: str = schema.TABLE,
) -> DayStats:
    """Run every check's SQL on the staged day; `live` is only read, for the
    row counts of earlier days."""
    (
        rows,
        crossed,
        negative,
        underlyings,
        present,
        out,
        non_finite,
        off_day,
        duplicates,
    ) = client.query(rows_sql(staging, day)).result_rows[0]
    parity, order, convex, slope = client.query(strikes_sql(staging)).result_rows[0]
    (incomplete,) = client.query(complete_sql(staging, day)).result_rows[0]
    recent_days, recent_rows = client.query(
        recent_sql(live), parameters={"d": day}
    ).result_rows[0]
    return DayStats(
        rows=int(rows),
        crossed=int(crossed),
        negative=int(negative),
        non_finite=int(non_finite),
        underlyings=int(underlyings),
        present=tuple(sorted(present)),
        out_of_bounds=int(out),
        parity_breaks=int(parity),
        order_breaks=int(order),
        convexity_breaks=int(convex),
        slope_breaks=int(slope),
        off_day=int(off_day),
        duplicates=int(duplicates),
        incomplete=tuple(incomplete),
        recent_days=int(recent_days),
        recent_rows=int(recent_rows),
        min_rows=min_rows,
    )


def stage_check_publish(
    client,
    day: dt.date,
    staging: str,
    batches,
    log,
    min_rows: int = MIN_ROWS_PER_DAY,
) -> DayStats:
    """Load `batches` into `staging`, run the quality checks on the staging table,
    and swap the day into the live table only when every check passes. A day that
    fails leaves the live table untouched. Staging is always dropped."""
    client.command(schema.drop_staging(staging))
    client.command(schema.create_staging(staging))
    try:
        inserted = 0
        for batch in batches:
            client.insert(
                staging,
                [_insertable(batch[c]) for c in COLUMNS],
                column_names=list(COLUMNS),
                column_oriented=True,
            )
            inserted += len(batch["ts"])
        log(f"Inserted {inserted} rows for {day} into staging")
        stats = measure_day(client, day, staging, min_rows=min_rows)
        if stats.passed:
            client.command(schema.replace_partition(day, staging))
        else:
            log(f"Checks failed for {day}; not published")
        return stats
    finally:
        client.command(schema.drop_staging(staging))
