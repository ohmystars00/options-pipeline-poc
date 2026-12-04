"""The quotes themselves have the market shape pipeline/generator.py promises.

Measured on quote rows (the columns generate_underlying returns, and the rows
stored in ClickHouse), never on the model functions: a put side richer in
implied vol than the call side, and relative spreads that widen out of the
money. The same check functions run on generated rows, on stored rows, and on
deliberately broken generators, which they must reject.

Implied vol is worked back out of each quote's mid price, never read from the
implied_vol column: that column is the generator's own claim about its prices.
"""

import datetime as dt
import math
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import generator as g
from pipeline import market_calendar

FRIDAY = dt.date(2026, 11, 27)

# Out-of-the-money distance, in standard deviations of the forward, that makes
# an option "near the money" or "far out of the money" for the spread check.
NEAR_SD = 0.5
FAR_SD = 1.5
# A group of one or two quotes is decided by its noise draw and tick rounding;
# an expiry is compared only when each side has at least this many quotes.
MIN_GROUP_QUOTES = 3
# Fewer comparable (underlying, expiry) groups than this and the spread check
# has not seen enough to say anything; a real day gives several dozen.
MIN_SPREAD_GROUPS = 10
# Points per curve at which put-side and call-side vol are compared.
SKEW_POINTS = 40
# Put and call side are compared from this many standard deviations out
# (sd = ATM vol * sqrt(T)). Nearer the forward the two sides differ by less than
# a tick's worth of vol: for the least-skewed names the gap one strike from the
# forward is about 0.0003, while half a tick moves a short expiry's recovered
# vol by 0.003-0.007.
SKEW_FROM_SD = 0.5
# A quote is left out of the skew check when rounding alone could move the vol
# recovered from its mid by more than this (see implied_vols). Measured on 60
# generated days (8,066 curves): with 0.5 sd and 0.005, no real curve fails,
# every underlying keeps a checked curve every day, and a flat-vol mutant fails
# every curve; at 0.01 one real curve failed, with no limit four did.
MAX_VOL_ERROR = 0.005
# Half a cent: underlying_price is stored rounded to the cent, while the
# generator priced from the unrounded spot.
SPOT_ROUNDING = 0.005


# ---- shape checks: plain functions over a columns dict ---------------------


def first_snapshot(cols):
    """Rows of the earliest ts only (every underlying shares the snapshot times)."""
    m = cols["ts"] == cols["ts"].min()
    return {c: v[m] for c, v in cols.items()}


def _curves(cols):
    """Per (underlying, expiry) of a single snapshot: name, expiry, row mask,
    T in years and log-moneyness ln(K/F) of every row.

    T and F are recovered from the rows alone, as the calendar test in
    test_generator.py does: expiry closes 16:00 New York, F = spot * exp((r - q) T)
    with q the name's dividend yield.
    """
    ts = np.unique(cols["ts"])
    assert len(ts) == 1, f"shape checks take one snapshot, got {len(ts)}"
    for name in sorted(set(cols["underlying"])):
        of_name = cols["underlying"] == name
        for e in np.unique(cols["expiry"][of_name]):
            m = of_name & (cols["expiry"] == e)
            close = dt.datetime.combine(
                e.astype(object), dt.time(16), tzinfo=g.NEW_YORK
            )
            t = (close.timestamp() - ts[0] / 1e9) / g.YEAR_SECONDS
            spot = cols["underlying_price"][m][0]
            q = g.dividend_yield(name)
            k = np.log(cols["strike"] / (spot * np.exp((g.RATE - q) * t)))
            yield name, e, m, t, k


def years_to_expiry(cols):
    """T in years of every row: expiry closes 16:00 New York."""
    close = {
        e: dt.datetime.combine(e.astype(object), dt.time(16), tzinfo=g.NEW_YORK)
        for e in np.unique(cols["expiry"])
    }
    close_s = np.array([close[e].timestamp() for e in cols["expiry"]])
    return (close_s - cols["ts"] / 1e9) / g.YEAR_SECONDS


def implied_vols(cols):
    """Black-Scholes-Merton implied vol of every quote's mid, and how far the
    quote's rounding alone could move it. NaN where the mid cannot be inverted
    meaningfully, and those quotes are left out:
    - a zero bid: the quote says only that the option is worth less than its ask;
    - a spread wider than the mid: the mid is mostly spread, not price;
    - a mid at or below intrinsic (carried - disc for a call, disc - carried for
      a put), or at or above the price cap (carried, disc): no vol gives it.
    European, with the name's dividend yield q: carried = S e^(-qT), disc = K e^(-rT).
    Vectorised bisection on vol in [VOL_LOW, VOL_HIGH]; price rises with vol.

    Rounding: bid is floored and ask ceiled to the tick, so the mid is within
    half the larger tick of the model price, and the stored spot is within
    SPOT_ROUNDING of the one priced from; the vol error is at most
    (tick / 2 + |delta| * SPOT_ROUNDING) / vega.
    """
    t = years_to_expiry(cols)
    spot, strike = cols["underlying_price"], cols["strike"]
    is_call = cols["put_call"] == "C"
    q = np.array([g.dividend_yield(n) for n in cols["underlying"]])
    bid, ask = cols["bid"], cols["ask"]
    mid = (bid + ask) / 2
    carried = spot * np.exp(-q * t)
    disc = strike * np.exp(-g.RATE * t)
    intrinsic = np.maximum(np.where(is_call, carried - disc, disc - carried), 0.0)
    cap = np.where(is_call, carried, disc)
    ok = (bid > 0) & (ask - bid <= mid) & (mid > intrinsic) & (mid < cap)

    lo = np.full(mid.shape, VOL_LOW)
    hi = np.full(mid.shape, VOL_HIGH)
    for _ in range(BISECTIONS):
        vol = (lo + hi) / 2
        above = g.black_scholes(spot, strike, t, vol, is_call, q=q) > mid
        hi = np.where(above, vol, hi)
        lo = np.where(above, lo, vol)
    vol = (lo + hi) / 2
    ok &= (vol > VOL_LOW * 2) & (vol < VOL_HIGH / 2)  # not stuck at an end

    sd = vol * np.sqrt(t)
    d1 = (np.log(spot / strike) + (g.RATE - q + 0.5 * vol * vol) * t) / sd
    vega = carried * np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * np.sqrt(t)
    delta = np.exp(-q * t) * np.where(is_call, g.norm_cdf(d1), g.norm_cdf(d1) - 1)
    tick = np.maximum(_max_tick(bid), _max_tick(ask))
    with np.errstate(divide="ignore", over="ignore"):
        error = (tick / 2 + np.abs(delta) * SPOT_ROUNDING) / vega
    return np.where(ok, vol, np.nan), np.where(ok, error, np.inf)


VOL_LOW, VOL_HIGH = 1e-4, 5.0
BISECTIONS = 50  # (VOL_HIGH - VOL_LOW) / 2**50: far below any vol difference here


def skew_gaps(cols):
    """Per curve: put-side vol minus call-side vol at equal distances from the
    forward, from SKEW_FROM_SD standard deviations out to the furthest distance
    both sides reach. Yields (name, expiry, x, gap); gap is None when the curve
    has too few usable quotes to compare.

    The curve is the out-of-the-money one: puts below the forward, calls at or
    above it, the side a desk reads vol from (an in-the-money mid is mostly
    intrinsic value). Only quotes whose vol is known to within MAX_VOL_ERROR.
    """
    iv, error = implied_vols(cols)
    for name, e, m, t, k in _curves(cols):
        otm = np.where(cols["put_call"] == "P", k < 0, k >= 0)
        use = m & otm & np.isfinite(iv) & (error <= MAX_VOL_ERROR)
        order = np.argsort(k[use])
        ku, vu = k[use][order], iv[use][order]
        if (ku < 0).sum() < MIN_GROUP_QUOTES or (ku > 0).sum() < MIN_GROUP_QUOTES:
            yield name, e, None, None
            continue
        start = SKEW_FROM_SD * float(np.interp(0.0, ku, vu)) * math.sqrt(t)
        reach = min(-ku.min(), ku.max())
        if reach <= start:
            yield name, e, None, None
            continue
        # Strikes are not symmetric in log-moneyness, so both sides are read off
        # the curve by linear interpolation at the same distance x from F.
        x = np.linspace(start, reach, SKEW_POINTS)
        yield name, e, x, np.interp(-x, ku, vu) - np.interp(x, ku, vu)


def put_side_richer_failures(cols):
    """Where implied vol below the forward is NOT higher than at the strike an
    equal log-distance above it, and every underlying with no curve to compare.
    Empty list: every comparable curve has negative skew."""
    failures = []
    checked = set()
    for name, e, x, gap in skew_gaps(cols):
        if gap is None:
            continue
        checked.add(name)
        if not (gap > 0).all():
            worst = int(np.argmin(gap))
            failures.append(
                f"{name} {e}: put-side vol is {gap[worst]:+.6f} against the call "
                f"side at ln(K/F) = +/-{x[worst]:.4f}"
            )
    for name in sorted(set(cols["underlying"]) - checked):
        failures.append(f"{name}: no curve with enough usable quotes to compare")
    return failures


def _max_tick(price):
    # The tick is chosen from the unrounded price (0.05 above $3, else 0.01),
    # which the rows do not hold; a stored price just under $3 may have been
    # rounded on the 0.05 grid, so take the larger tick from $2.95 up.
    return np.where(price >= 2.95, 0.05, 0.01)


def far_spreads_wider_failures(cols):
    """Where far out-of-the-money options do NOT carry a wider relative spread,
    (ask - bid) / mid, than near-the-money ones of the same expiry.

    Rounding to the tick grid can only widen a quote, by at most one tick each
    side, so ask - bid - ticks <= true spread <= ask - bid. The check compares
    the far group's lower bound against the near group's upper bound (medians,
    because of the generator's +/-20% noise), so rounding alone cannot make far
    quotes look wider. Under a constant relative spread only the noise draw can
    tip an expiry over, and it does so in a few expiries out of a hundred; one
    expiry failing fails the check.
    """
    failures = []
    groups = 0
    # How far out of the money a quote is, in standard deviations, uses the vol
    # of its own mid; a quote whose mid cannot be inverted is left out (NaN).
    iv, _ = implied_vols(cols)
    for name, e, m, t, k in _curves(cols):
        bid, ask = cols["bid"][m], cols["ask"][m]
        mid = (bid + ask) / 2
        sd = iv[m] * np.sqrt(t)
        is_call = cols["put_call"][m] == "C"
        otm_sd = np.where(is_call, k[m], -k[m]) / sd
        ticks = _max_tick(bid) + _max_tick(ask)
        low = ask - bid - ticks
        # A cheap option's spread is held up by the generator's 0.01 minimum
        # half-spread, which would make far (cheap) options look wide under any
        # spread rule. Its quote is then at most 0.02 plus the rounding, so
        # keep only quotes wider than that, and only those with a bid: a bid
        # floored at zero says nothing about the spread rule either.
        with np.errstate(invalid="ignore"):
            usable = (bid > 0) & (low > 0.02) & (otm_sd >= 0)
        near = usable & (otm_sd <= NEAR_SD)
        far = usable & (otm_sd >= FAR_SD)
        if near.sum() < MIN_GROUP_QUOTES or far.sum() < MIN_GROUP_QUOTES:
            continue
        groups += 1
        near_high = float(np.median((ask - bid)[near] / mid[near]))
        far_low = float(np.median(low[far] / mid[far]))
        if not far_low > near_high:
            failures.append(
                f"{name} {e}: far out-of-the-money spread {far_low:.4f} of mid "
                f"is not above near-the-money {near_high:.4f}"
            )
    if groups < MIN_SPREAD_GROUPS:
        failures.append(
            f"only {groups} expiries have enough near and far quotes to compare "
            f"(need {MIN_SPREAD_GROUPS})"
        )
    return failures


def _snapshot_of_day(trade_date):
    """First snapshot of every underlying on a generated day."""
    parts = [first_snapshot(b) for b in g.generate_day(trade_date)]
    return {c: np.concatenate([p[c] for p in parts]) for c in g.COLUMNS}


@pytest.fixture(scope="module")
def friday():
    return _snapshot_of_day(FRIDAY)


# ---- the real generator ----------------------------------------------------


def test_put_side_vol_is_higher_than_call_side_for_every_underlying(friday):
    assert put_side_richer_failures(friday) == []
    assert {u[0] for u in g.UNDERLYINGS} == set(friday["underlying"])


def test_far_out_of_the_money_spreads_are_wider_share_of_price(friday):
    assert far_spreads_wider_failures(friday) == []


def test_market_shape_holds_on_many_days():
    rnd = random.Random(17)
    # The first trading day after EPOCH (New Year's Day is a holiday), a DST
    # change, and the last day of a year.
    first = dt.date(2026, 1, 2)
    days = [first, dt.date(2026, 3, 9), dt.date(2026, 11, 2), dt.date(2027, 12, 31)]
    while len(days) < 8:
        d = g.EPOCH + dt.timedelta(days=rnd.randrange(3 * 365))
        if market_calendar.is_trading_day(d) and d not in days:
            days.append(d)
    for d in days:
        snap = _snapshot_of_day(d)
        assert put_side_richer_failures(snap) == [], d
        assert far_spreads_wider_failures(snap) == [], d


def _nonsense_column(cols):
    """implied_vol replaced by 5000%: read as vol, it would flatten every
    distance from the forward to nothing and fail both checks."""
    return {**cols, "implied_vol": np.full_like(cols["implied_vol"], 50.0)}


def test_the_checks_do_not_read_the_implied_vol_column(friday):
    assert put_side_richer_failures(_nonsense_column(friday)) == []
    assert far_spreads_wider_failures(_nonsense_column(friday)) == []


# ---- broken generators the checks must reject ------------------------------


def _flat_total_variance(k, t, atm_var, shape):
    return atm_var * t + 0.0 * k


def _checked(snap):
    return [(name, e, gap) for name, e, _, gap in skew_gaps(snap) if gap is not None]


def test_flat_implied_vol_fails_the_skew_check(monkeypatch):
    monkeypatch.setattr(g, "svi_total_variance", _flat_total_variance)
    snap = _snapshot_of_day(FRIDAY)
    assert np.unique(snap["implied_vol"][snap["underlying"] == "SPY"]).size == 1
    _assert_skew_absent(snap)


def _assert_skew_absent(snap):
    """Prices with no skew fail the check on nearly every curve. Not on every
    one: vol read from rounded prices is noisy, and a short expiry compared on
    three or four quotes a side can come out right by chance (3 of 138 curves
    on FRIDAY with a flat smile)."""
    checked = _checked(snap)
    names = {u[0] for u in g.UNDERLYINGS}
    assert {name for name, _, _ in checked} == names
    failing = [(name, e) for name, e, gap in checked if not (gap > 0).all()]
    assert {name for name, _ in failing} == names  # every name is caught
    assert len(failing) >= 0.9 * len(checked), (len(failing), len(checked))
    assert len(put_side_richer_failures(snap)) == len(failing)


def _priced_flat_but_labelled_with_the_smile(real_black_scholes):
    """g.black_scholes pricing every quote of a name at one vol (the median of
    the smile it was handed), while generate_underlying still writes the smile
    into implied_vol."""

    def black_scholes(spot, strike, t, vol, is_call, rate=g.RATE, q=0.0):
        flat = np.full_like(vol, np.median(vol))
        return real_black_scholes(spot, strike, t, flat, is_call, rate, q)

    return black_scholes


def test_prices_from_a_flat_vol_fail_even_when_the_column_shows_a_smile(
    monkeypatch, friday
):
    with monkeypatch.context() as patched:
        # only while generating: the check prices with the real g.black_scholes
        patched.setattr(
            g,
            "black_scholes",
            _priced_flat_but_labelled_with_the_smile(g.black_scholes),
        )
        snap = _snapshot_of_day(FRIDAY)
    # The column is exactly the real day's, smile and all: a check that read it
    # would pass this day. Only the prices changed.
    assert np.array_equal(snap["implied_vol"], friday["implied_vol"])
    assert not np.array_equal(snap["bid"], friday["bid"])
    # The prices carry no skew, and the check reads the prices.
    _assert_skew_absent(snap)


def test_mirrored_smile_fails_the_skew_check(monkeypatch):
    real = g.svi_total_variance
    monkeypatch.setattr(g, "svi_total_variance", lambda k, t, v, s: real(-k, t, v, s))
    assert put_side_richer_failures(_snapshot_of_day(FRIDAY)) != []


def _constant_relative_quote(share):
    """g.quote with the out-of-the-money widening taken out."""

    def quote(price, otm_sd, rng):
        noise = rng.uniform(0.8, 1.2, size=price.shape)
        half = np.maximum(0.01, price * share * noise)
        raw_bid = np.maximum(price - half, 0.0)
        raw_ask = price + half
        bid = np.round(np.floor(raw_bid / g._tick(raw_bid)) * g._tick(raw_bid), 2)
        ask = np.round(np.ceil(raw_ask / g._tick(raw_ask)) * g._tick(raw_ask), 2)
        return bid, ask

    return quote


@pytest.mark.parametrize("share", [0.02, 0.05])
def test_constant_relative_spread_fails_the_spread_check(monkeypatch, share):
    # Shares wide enough that many expiries clear the 0.01 floor, so the
    # mutant is caught by the comparison itself, not by having too few groups.
    monkeypatch.setattr(g, "quote", _constant_relative_quote(share))
    failures = far_spreads_wider_failures(_snapshot_of_day(FRIDAY))
    assert any("is not above" in f for f in failures), failures


def test_constant_relative_spread_keeps_the_skew(monkeypatch):
    # The mutant changes spreads only, so the skew check must still pass on it:
    # the two checks measure different things.
    monkeypatch.setattr(g, "quote", _constant_relative_quote(0.02))
    assert put_side_richer_failures(_snapshot_of_day(FRIDAY)) == []


# ---- the rows stored in ClickHouse -----------------------------------------

ENV_PATH = os.path.join(os.path.dirname(__file__), "..", ".env")


def _live_client():
    """Same login and skip rules as tests/test_publish_gate.py."""
    if not os.path.exists(ENV_PATH):
        pytest.skip(
            "SKIPPED, NOT PASSED: no .env file, so the ClickHouse login is unknown"
        )
    env = {}
    for line in open(ENV_PATH).read().splitlines():  # noqa: SIM115
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, v = line.split("=", 1)
            env[key.strip()] = v.strip().strip("\"'")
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
            send_receive_timeout=600,
        )
    except Exception as ex:  # noqa: BLE001 - any connection failure means "not reachable"
        pytest.skip(
            f"SKIPPED, NOT PASSED: ClickHouse at localhost:8123 not reachable ({type(ex).__name__})"
        )


def _stored_first_snapshot(client):
    """First snapshot of the newest loaded day, read only, as generator columns."""
    exists = client.query(
        "SELECT count() FROM system.tables "
        "WHERE database = 'market' AND name = 'option_quotes'"
    ).result_rows[0][0]
    assert exists, "market.option_quotes does not exist; load a day first"
    rows, newest = client.query(
        "SELECT count(), max(trade_date) FROM market.option_quotes"
    ).result_rows[0]
    assert rows > 0, "market.option_quotes holds no day; load one first"
    r = client.query(
        "SELECT underlying, expiry, strike, toString(put_call), bid, ask, "
        "underlying_price, implied_vol, toUnixTimestamp64Nano(ts) "
        "FROM market.option_quotes "
        "WHERE trade_date = %(d)s AND ts = ("
        "  SELECT min(ts) FROM market.option_quotes WHERE trade_date = %(d)s)",
        parameters={"d": newest},
    )
    c = r.result_columns
    cols = {
        "underlying": np.array(c[0], dtype=object),
        "expiry": np.array(c[1], dtype="datetime64[D]"),
        "strike": np.array(c[2], dtype=np.float64),
        "put_call": np.array(c[3], dtype=object),
        "bid": np.array(c[4], dtype=np.float64),
        "ask": np.array(c[5], dtype=np.float64),
        "underlying_price": np.array(c[6], dtype=np.float64),
        "implied_vol": np.array(c[7], dtype=np.float32),
        "ts": np.array(c[8], dtype=np.int64),
    }
    return newest, cols


def test_stored_quotes_have_the_market_shape():
    newest, snap = _stored_first_snapshot(_live_client())
    assert len(snap["ts"]) > 0, f"no rows at the first snapshot of {newest}"
    assert {u[0] for u in g.UNDERLYINGS} == set(snap["underlying"]), newest
    assert put_side_richer_failures(snap) == [], newest
    assert far_spreads_wider_failures(snap) == [], newest


def test_stored_day_is_judged_by_its_prices_not_its_implied_vol_column():
    newest, snap = _stored_first_snapshot(_live_client())
    # A nonsense implied_vol column changes nothing: the column is not read.
    assert put_side_richer_failures(_nonsense_column(snap)) == [], newest
    assert far_spreads_wider_failures(_nonsense_column(snap)) == [], newest
    # The same quotes re-priced from one flat vol per name, column untouched,
    # fail: the check reads the prices.
    t = years_to_expiry(snap)
    is_call = snap["put_call"] == "C"
    repriced = dict(snap)
    repriced["bid"] = snap["bid"].copy()
    repriced["ask"] = snap["ask"].copy()
    for name, _, vol in g.UNDERLYINGS:
        m = snap["underlying"] == name
        price = g.black_scholes(
            snap["underlying_price"][m],
            snap["strike"][m],
            t[m],
            np.full(m.sum(), vol),
            is_call[m],
            q=g.dividend_yield(name),
        )
        rng = np.random.default_rng(1)
        repriced["bid"][m], repriced["ask"][m] = g.quote(price, np.zeros(m.sum()), rng)
    _assert_skew_absent(repriced)
