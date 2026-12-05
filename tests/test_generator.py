"""Unit tests for the synthetic quote generator. No Docker needed."""

import datetime as dt
import itertools
import math
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import generator as g
from pipeline import market_calendar as mc

FRIDAY = dt.date(2026, 11, 27)
NOV_DST_DAY = dt.date(2026, 11, 2)  # first Monday after US clocks go back
JUL_DAY = dt.date(2026, 7, 15)


@pytest.fixture(scope="module")
def day():
    """A whole day, concatenated (about 4.5 million rows)."""
    batches = list(g.generate_day(FRIDAY))
    return {c: np.concatenate([b[c] for b in batches]) for c in g.COLUMNS}


def test_same_date_gives_identical_data():
    a = g.generate_underlying(FRIDAY, 3)
    b = g.generate_underlying(FRIDAY, 3)
    for c in g.COLUMNS:
        assert np.array_equal(a[c], b[c]), c


def test_different_dates_give_different_data():
    a = g.generate_underlying(FRIDAY, 0)
    b = g.generate_underlying(FRIDAY - dt.timedelta(days=2), 0)  # Thursday is a holiday
    assert not np.array_equal(a["underlying_price"], b["underlying_price"])


def test_a_day_has_millions_of_rows_and_every_underlying(day):
    assert len(day["ts"]) >= 1_000_000
    assert set(day["underlying"]) == {u[0] for u in g.UNDERLYINGS}
    assert all(len(day[c]) == len(day["ts"]) for c in g.COLUMNS)


def test_bid_never_above_ask_and_nothing_negative(day):
    assert (day["bid"] <= day["ask"]).all()
    assert (day["bid"] >= 0).all()
    assert (day["ask"] > 0).all()
    assert (day["strike"] > 0).all()
    assert (day["underlying_price"] > 0).all()
    assert (day["implied_vol"] > 0).all()


PENNY_NAMES = ("SPY", "QQQ", "IWM")


def test_prices_sit_on_the_tick_grid(day):
    penny = np.isin(day["underlying"], PENNY_NAMES)
    for side in ("bid", "ask"):
        cents = np.round(day[side] * 100)
        assert np.allclose(day[side] * 100, cents, atol=1e-6), side
        assert (day[side] == cents / 100).all(), side  # stored exactly as 2 decimals
        # every other name: a nickel at $3.00 or higher
        assert (cents[~penny & (cents >= 300)] % 5 == 0).all(), side
    assert (day["ask"] >= 0.01).all()


@pytest.mark.parametrize("name", PENNY_NAMES)
def test_spy_qqq_and_iwm_quote_in_pennies_above_three_dollars(day, name):
    # Penny Interval Program: $0.01 at every price for these three
    m = day["underlying"] == name
    for side in ("bid", "ask"):
        cents = np.round(day[side][m] * 100)
        above = cents[cents > 300]
        assert len(above) > 1000, (name, side)
        assert (above % 5 != 0).mean() > 0.5, (name, side)  # mostly off the nickel grid
    price = np.array([3.0, 3.01, 25.0, 599.99])
    assert (g._tick(price, name) == 0.01).all()


def test_other_names_quote_in_nickels_from_exactly_three_dollars():
    price = np.array([2.99, 2.999999, 3.0, 3.01, 250.0])
    assert g._tick(price, "AAPL").tolist() == [0.01, 0.01, 0.05, 0.05, 0.05]
    assert set(PENNY_NAMES) == g.PENNY_AT_EVERY_PRICE
    # floored as quote() floors a bid: exactly $3.00 stays $3.00, just under it
    # goes to the cent below, not to $2.95
    raw = np.array([3.0, 2.999, 3.049, 2.951])
    tick = g._tick(raw, "AAPL")
    assert np.round(np.floor(raw / tick) * tick, 2).tolist() == [3.0, 2.99, 3.0, 2.95]


def test_a_nickel_name_has_no_off_grid_price_from_three_dollars_on(day):
    # the boundary itself: $3.00 and above are on the nickel grid for AAPL, and
    # prices just below $3.00 are on the cent grid (some off the nickel grid)
    m = day["underlying"] == "AAPL"
    cents = np.round(np.concatenate([day["bid"][m], day["ask"][m]]) * 100)
    assert (cents[cents >= 300] % 5 == 0).all()
    below = cents[(cents < 300) & (cents >= 200)]
    assert len(below) > 0 and (below % 5 != 0).any()


def _bs_reference(s, k, t, v, call, r=0.045, q=0.0):
    """Textbook Black-Scholes-Merton, one option at a time."""
    n = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))
    d1 = (math.log(s / k) + (r - q + v * v / 2) * t) / (v * math.sqrt(t))
    d2 = d1 - v * math.sqrt(t)
    if call:
        return s * math.exp(-q * t) * n(d1) - k * math.exp(-r * t) * n(d2)
    return k * math.exp(-r * t) * n(-d2) - s * math.exp(-q * t) * n(-d1)


def test_black_scholes_matches_a_reference():
    rnd = random.Random(3)
    for _ in range(2000):
        s, k = rnd.uniform(5, 800), rnd.uniform(5, 800)
        t, v, call = rnd.uniform(0.001, 2), rnd.uniform(0.05, 1.5), rnd.random() < 0.5
        got = g.black_scholes(
            np.array([s]), np.array([k]), np.array([t]), np.array([v]), np.array([call])
        )
        assert got[0] == pytest.approx(_bs_reference(s, k, t, v, call), abs=1e-9)


def test_black_scholes_merton_with_dividend_yield_matches_a_reference():
    rnd = random.Random(4)
    for _ in range(2000):
        s, k = rnd.uniform(5, 800), rnd.uniform(5, 800)
        t, v, call = rnd.uniform(0.001, 2), rnd.uniform(0.05, 1.5), rnd.random() < 0.5
        q = rnd.uniform(0.0, 0.06)
        got = g.black_scholes(
            np.array([s]),
            np.array([k]),
            np.array([t]),
            np.array([v]),
            np.array([call]),
            q=q,
        )
        assert got[0] == pytest.approx(_bs_reference(s, k, t, v, call, q=q), abs=1e-9)


def test_black_scholes_merton_matches_the_textbook_index_option():
    # Hull, Options, Futures, and Other Derivatives: European call on an index,
    # S = 930, K = 900, r = 8%, q = 3%, sigma = 20%, T = 2 months -> 51.83.
    got = g.black_scholes(
        np.array([930.0]),
        np.array([900.0]),
        np.array([2 / 12]),
        np.array([0.2]),
        np.array([True]),
        rate=0.08,
        q=0.03,
    )
    assert got[0] == pytest.approx(51.83, abs=0.005)
    # The yield matters: without it the same call is worth more.
    no_q = g.black_scholes(
        np.array([930.0]),
        np.array([900.0]),
        np.array([2 / 12]),
        np.array([0.2]),
        np.array([True]),
        rate=0.08,
    )
    assert no_q[0] > got[0] + 1.0


def test_model_prices_satisfy_put_call_parity_with_dividends():
    # C - P = S exp(-qT) - K exp(-rT), on every name's own yield.
    rnd = random.Random(6)
    for name in g.DIVIDEND_YIELDS:
        q = g.dividend_yield(name)
        n = 500
        s = np.array([rnd.uniform(5, 800) for _ in range(n)])
        k = s * np.exp(np.array([rnd.uniform(-0.5, 0.5) for _ in range(n)]))
        t = np.array([rnd.uniform(1 / 365, 2) for _ in range(n)])
        v = np.array([rnd.uniform(0.05, 1.5) for _ in range(n)])
        c = g.black_scholes(s, k, t, v, np.ones(n, dtype=bool), q=q)
        p = g.black_scholes(s, k, t, v, np.zeros(n, dtype=bool), q=q)
        parity = s * np.exp(-q * t) - k * np.exp(-g.RATE * t)
        assert np.abs((c - p) - parity).max() <= 1e-9, name


def test_every_underlying_has_a_smile_and_a_dividend_yield():
    names = [u[0] for u in g.UNDERLYINGS]
    assert set(g.SMILES) == set(names)
    assert set(g.DIVIDEND_YIELDS) == set(names)
    for name in names:
        shape = g.smile(name)
        assert -1 < shape.rho < 0, name  # equity skew
        assert shape.b > 0 and shape.sigma > 0, name
        assert 0 <= g.dividend_yield(name) < 0.1, name
    with pytest.raises(KeyError):
        g.dividend_yield("NOPE")


def test_model_price_lies_between_bid_and_ask():
    # Reprice sampled rows from their stored implied vol with the reference formula.
    rnd = random.Random(5)
    for index in (0, 6, 15, 16):
        b = g.generate_underlying(FRIDAY, index)
        q = g.dividend_yield(g.UNDERLYINGS[index][0])
        for i in rnd.sample(range(len(b["ts"])), 1500):
            e = b["expiry"][i].astype(object)
            close = dt.datetime.combine(e, dt.time(16), tzinfo=g.NEW_YORK).timestamp()
            t = (close - b["ts"][i] / 1e9) / g.YEAR_SECONDS
            price = _bs_reference(
                float(b["underlying_price"][i]),
                float(b["strike"][i]),
                t,
                float(b["implied_vol"][i]),
                b["put_call"][i] == "C",
                q=q,
            )
            # underlying_price is stored to the cent, so allow a cent of slack.
            assert b["bid"][i] - 0.01 <= price <= b["ask"][i] + 0.01, i


def test_every_row_is_marked_synthetic(day):
    assert (day["is_synthetic"] == 1).all()


def test_snapshots_are_every_minute_0930_to_1600_new_york():
    for d in (NOV_DST_DAY, JUL_DAY, FRIDAY):
        ts = g.snapshot_times(d)
        assert len(ts) == 391
        assert (np.diff(ts) == 60 * 10**9).all()
        first = dt.datetime.fromtimestamp(ts[0] / 1e9, tz=g.NEW_YORK)
        last = dt.datetime.fromtimestamp(ts[-1] / 1e9, tz=g.NEW_YORK)
        assert (first.date(), first.hour, first.minute) == (d, 9, 30)
        assert (last.date(), last.hour, last.minute) == (d, 16, 0)
    # Stored as UTC: 09:30 New York is 14:30 UTC in winter, 13:30 in summer.
    assert (
        dt.datetime.fromtimestamp(g.snapshot_times(FRIDAY)[0] / 1e9, dt.UTC).hour == 14
    )
    assert (
        dt.datetime.fromtimestamp(g.snapshot_times(JUL_DAY)[0] / 1e9, dt.UTC).hour == 13
    )


def _is_third_friday(d):
    return d.weekday() == 4 and 15 <= d.day <= 21


def test_expiries_known_dates():
    assert g.expiries(FRIDAY) == [
        dt.date(2026, 12, 4),
        dt.date(2026, 12, 11),
        dt.date(2026, 12, 18),
        dt.date(2026, 12, 24),  # Christmas is a Friday
        dt.date(2027, 1, 15),
        dt.date(2027, 2, 19),
        dt.date(2027, 3, 19),
    ]
    # A third Friday is never its own expiry.
    assert dt.date(2026, 11, 20) not in g.expiries(dt.date(2026, 11, 20))


def _friday_of(d):
    return d + dt.timedelta(days=(4 - d.weekday()) % 7)


def test_expiries_rule_holds_for_every_trading_day_of_two_years():
    d = dt.date(2026, 1, 1)
    while d < dt.date(2028, 1, 1):
        if mc.is_trading_day(d):
            ex = g.expiries(d)
            assert ex == sorted(set(ex))
            assert all(e > d for e in ex)
            # Each expiry is its week's Friday, or the trading day before that
            # Friday when it is a market holiday.
            fridays = [_friday_of(e) for e in ex]
            assert all(e == mc.trading_day_on_or_before(f) for e, f in zip(ex, fridays))
            # The Fridays whose expiry is still ahead of the trade date.
            ahead = [d + dt.timedelta(days=i) for i in range(35)]
            ahead = [
                f
                for f in ahead
                if f.weekday() == 4 and mc.trading_day_on_or_before(f) > d
            ]
            assert set(ahead[:4]) <= set(fridays)
            monthly = sorted(f for f in fridays if _is_third_friday(f))
            assert len(monthly) >= 4
            # The four monthlies are consecutive months.
            months = [(e.year * 12 + e.month) for e in monthly[-4:]]
            assert months == list(range(months[0], months[0] + 4))
            assert len(ex) == len(set(ahead[:4]) | set(monthly[-4:]))
        d += dt.timedelta(days=1)


def test_strikes_are_41_round_values_around_spot():
    rnd = random.Random(7)
    spots = [0.9, 4.0, 45.0, 99.9, 100.0, 230.0, 599.0, 1500.0, 4000.0]
    spots += [rnd.uniform(1, 2000) for _ in range(300)]
    for spot in spots:
        ks = g.strikes(spot)
        step = g.strike_step(spot)
        assert (ks > 0).all()
        assert np.allclose(ks / step, np.round(ks / step))
        assert len(ks) == 41 or ks[0] <= step  # only cut short near zero
        assert ks.min() <= spot <= ks.max()
        assert abs(ks[len(ks) // 2] - spot) <= step or len(ks) < 41


def test_total_variance_never_falls_with_expiry():
    # Calendar arbitrage: at fixed log-moneyness, w(k, T) must not decrease in T.
    # Not true of the form alone (the ATM-anchored bracket dips below zero near
    # k = 0 on the call side), so it is checked on every name, every daily vol
    # nudge _atm_var can produce, one day to two years, k in [-3, 3].
    k = np.linspace(-3.0, 3.0, 1201)
    t = np.geomspace(1 / 365, 2.0, 200)  # the generator never quotes under a day
    t = np.union1d(t, ATM_T)
    for name, _, vol in g.UNDERLYINGS:
        for nudge in VOL_NUDGES:
            atm_var = (vol * nudge) ** 2
            w = np.array(
                [g.svi_total_variance(k, ti, atm_var, g.smile(name)) for ti in t]
            )
            assert (w > 0).all(), (name, nudge)
            assert (np.diff(w, axis=0) >= 0).all(), (name, nudge)


def test_generated_vols_are_free_of_calendar_arbitrage():
    # From the stored rows only: w = iv^2 * T against ln(K/F), per expiry, at one
    # snapshot; each later expiry must have at least the variance of the one before.
    for index in range(len(g.UNDERLYINGS)):
        b = g.generate_underlying(FRIDAY, index)
        first = b["ts"] == b["ts"].min()
        calls = first & (b["put_call"] == "C")
        spot = b["underlying_price"][calls][0]
        curves = []
        for e in np.unique(b["expiry"][calls]):
            m = calls & (b["expiry"] == e)
            close = dt.datetime.combine(
                e.astype(object), dt.time(16), tzinfo=g.NEW_YORK
            )
            t = (close.timestamp() - b["ts"][m][0] / 1e9) / g.YEAR_SECONDS
            q = g.dividend_yield(g.UNDERLYINGS[index][0])
            k = np.log(b["strike"][m] / (spot * np.exp((g.RATE - q) * t)))
            w = b["implied_vol"][m].astype(np.float64) ** 2 * t
            curves.append((k, w))
        for (k1, w1), (k2, w2) in itertools.pairwise(curves):
            lo, hi = max(k1.min(), k2.min()), min(k1.max(), k2.max())
            grid = np.linspace(lo, hi, 50)
            later = np.interp(grid, k2, w2)
            earlier = np.interp(grid, k1, w1)
            assert (later >= earlier * (1 - 1e-5)).all(), g.UNDERLYINGS[index][0]


def test_stored_vol_is_the_smile_at_the_dividend_forward():
    # Rebuild implied_vol from the name's own smile with k = ln(K/F),
    # F = S exp((r - q) T), using the unrounded spot of the first snapshot.
    for index, (name, _, _) in enumerate(g.UNDERLYINGS):
        b = g.generate_underlying(FRIDAY, index)
        first = (b["ts"] == b["ts"].min()) & (b["put_call"] == "C")
        spot = g.price_path(FRIDAY, index)[0]
        close = np.array(
            [
                dt.datetime.combine(e, dt.time(16), tzinfo=g.NEW_YORK).timestamp()
                for e in b["expiry"][first].astype(object)
            ]
        )
        t = (close - b["ts"][first] / 1e9) / g.YEAR_SECONDS
        q = g.dividend_yield(name)
        k = np.log(b["strike"][first] / (spot * np.exp((g.RATE - q) * t)))
        w = g.svi_total_variance(k, t, g._atm_var(FRIDAY, index), g.smile(name))
        expected = np.sqrt(w / t)
        stored = b["implied_vol"][first].astype(np.float64)
        assert np.allclose(stored, expected, rtol=1e-6, atol=0), name


def test_smile_has_negative_skew():
    k = np.array([-0.2, 0.0, 0.2])
    for name, shape in g.SMILES.items():
        w = g.svi_total_variance(k, 30 / 365, 0.04, shape)
        assert w[0] > w[2], name


def test_index_etfs_have_steeper_skew_than_the_most_volatile_names():
    index_etfs = ("SPY", "QQQ", "IWM", "DIA")
    flattest_etf = max(g.smile(n).rho for n in index_etfs)
    single = [n for n in g.SMILES if n not in index_etfs]
    assert all(g.smile(n).rho > flattest_etf for n in single)
    by_vol = sorted(g.UNDERLYINGS, key=lambda u: u[2])
    calmest = [u[0] for u in by_vol if u[0] not in index_etfs][:5]
    wildest = [u[0] for u in by_vol][-5:]
    assert max(g.smile(n).rho for n in calmest) < min(g.smile(n).rho for n in wildest)


INDEX_ETFS = ("SPY", "QQQ", "IWM", "DIA")
MOST_VOLATILE = ("NVDA", "AMD", "TSLA", "COIN", "PLTR")


def _vol_points(name, vol, t, k):
    """Implied vol, in points, of the generator's own smile at log-moneyness k."""
    w = g.svi_total_variance(np.array([k]), t, vol * vol, g.smile(name))
    return float(np.sqrt(w[0] / t)) * 100


def _skews_at_30_days(name, vol):
    t = 30 / 365
    atm = _vol_points(name, vol, t, 0.0)
    return _vol_points(name, vol, t, -0.1) - atm, _vol_points(name, vol, t, 0.1) - atm


def test_vol_point_skew_is_realistic_for_every_name_at_30_days():
    # Typical, normal-regime market levels (moderate certainty, not fitted):
    # index ETFs 6-10 vol points of put skew at 10% out of the money, large
    # single stocks 2-5, the most volatile names the least, with a call wing.
    bands = {}
    for name, _, vol in g.UNDERLYINGS:
        if name in INDEX_ETFS:
            bands[name] = (6.0, 10.0)
        elif name in MOST_VOLATILE:
            bands[name] = (0.5, 2.5)
        else:
            bands[name] = (2.0, 5.0)
    assert set(bands) == set(g.SMILES)
    for name, _, vol in g.UNDERLYINGS:
        put, call = _skews_at_30_days(name, vol)
        lo, hi = bands[name]
        assert lo <= put <= hi, f"{name}: put skew {put:.2f} outside {lo}-{hi}"
        if name in MOST_VOLATILE:
            assert call > 0, f"{name}: no call wing ({call:.2f})"
    for name in ("SPY", "DIA"):
        vol = next(u[2] for u in g.UNDERLYINGS if u[0] == name)
        assert _skews_at_30_days(name, vol)[0] >= 8.0, name


def test_every_index_etf_skew_exceeds_every_single_stock_skew():
    put = {n: _skews_at_30_days(n, v)[0] for n, _, v in g.UNDERLYINGS}
    singles = [n for n in put if n not in INDEX_ETFS]
    assert min(put[n] for n in INDEX_ETFS) > max(put[n] for n in singles)
    calm = [n for n in singles if n not in MOST_VOLATILE]
    assert max(put[n] for n in MOST_VOLATILE) < min(put[n] for n in calm)


def test_short_dated_atm_vol_stays_near_the_listed_vol():
    # Steeper skew must not come from inflating ATM vol at short expiries: at
    # k = 0 the implied vol is the day's ATM vol, at every expiry from one day
    # to two years and every daily nudge _atm_var can produce.
    for name, _, vol in g.UNDERLYINGS:
        for nudge in VOL_NUDGES:
            level = vol * nudge
            for t in ATM_T:
                w = g.svi_total_variance(
                    np.array([0.0]), t, level * level, g.smile(name)
                )
                atm = float(np.sqrt(w[0] / t))
                assert abs(atm / level - 1) <= 0.05, (
                    f"{name} T={t * 365:.2f}d nudge={nudge:.2f}: "
                    f"{atm:.4f} vs {level:.4f}"
                )


# ---- butterfly arbitrage: Gatheral & Jacquier (2014) density ----------------


def _svi_with_derivatives(k, t, atm_var, shape):
    """w, dw/dk and d2w/dk2 of the generator's SVI slice, analytically."""
    km = k - shape.m
    root = np.sqrt(km * km + shape.sigma * shape.sigma)
    big_b = shape.b * np.sqrt(t)
    w = atm_var * t + big_b * (
        shape.rho * km + root - g.smile_bracket_at_the_money(shape)
    )
    w1 = big_b * (shape.rho + km / root)
    w2 = big_b * shape.sigma * shape.sigma / root**3
    return w, w1, w2


def butterfly_density(k, t, atm_var, shape):
    """g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2.
    A slice is free of butterfly arbitrage when g(k) > 0 everywhere."""
    w, w1, w2 = _svi_with_derivatives(k, t, atm_var, shape)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1 * w1 / 4) * (1 / w + 0.25) + w2 / 2


BUTTERFLY_K = np.linspace(-3.0, 3.0, 6001)
# 1 day to 2 years: the generator's shortest expiry is one day out (Thursday's
# close to Friday's), its longest about four months.
BUTTERFLY_T = np.geomspace(1 / 365, 2.0, 120)
# _atm_var nudges vol by exp(0.1 z); exp(+/-0.6) is six standard deviations.
VOL_NUDGES = (math.exp(-0.6), math.exp(-0.4), 1.0, math.exp(0.4), math.exp(0.6))
ATM_T = np.geomspace(1 / 365, 2.0, 120)


def _worst_density(shape, vol):
    worst = math.inf
    for nudge in VOL_NUDGES:
        atm_var = (vol * nudge) ** 2
        for t in BUTTERFLY_T:
            worst = min(
                worst, float(butterfly_density(BUTTERFLY_K, t, atm_var, shape).min())
            )
    return worst


def test_analytic_derivatives_match_the_generator_smile():
    # The density is computed from a copy of the SVI formula; tie it to the
    # generator's own function and to finite differences of it.
    h = 1e-5  # well under the sharpest vertex width (sigma = 0.008)
    k = np.linspace(-2.5, 2.5, 501)
    for name, base_vol in ((u[0], u[2]) for u in g.UNDERLYINGS):
        shape = g.smile(name)
        for t in (1 / 365, 0.1, 1.0):
            atm_var = base_vol**2
            w, w1, w2 = _svi_with_derivatives(k, t, atm_var, shape)

            def gen(x, t=t, atm_var=atm_var, shape=shape):
                return g.svi_total_variance(x, t, atm_var, shape)

            assert np.allclose(w, gen(k), rtol=1e-12, atol=0), name
            fd1 = (gen(k + h) - gen(k - h)) / (2 * h)
            fd2 = (gen(k + h) - 2 * gen(k) + gen(k - h)) / (h * h)
            # Finite differences carry rounding error, so compare against each
            # derivative's own scale rather than pointwise.
            assert np.abs(w1 - fd1).max() <= 1e-5 * np.abs(w1).max(), name
            assert np.abs(w2 - fd2).max() <= 1e-5 * np.abs(w2).max(), name


def test_every_smile_is_free_of_butterfly_arbitrage():
    for name, _, vol in g.UNDERLYINGS:
        worst = _worst_density(g.smile(name), vol)
        assert worst > 0, f"{name}: g(k) reaches {worst:.6f}"


def test_an_arbitrageable_smile_fails_the_butterfly_check():
    # Large b, rho near -1 and a sharp vertex at one day: the call price is
    # not convex in strike, and the same check must say so.
    bad = g.Smile(rho=-0.99, b=3.0, sigma=0.01)
    assert _worst_density(bad, 0.15) < 0
    assert butterfly_density(BUTTERFLY_K, 1 / 365, 0.15**2, bad).min() < 0


def test_weekend_is_refused():
    with pytest.raises(ValueError):
        g.generate_underlying(dt.date(2026, 11, 28), 0)


def test_opening_price_continues_from_previous_close():
    for index in (0, 8, 15):
        thu = g.day_prices(dt.date(2026, 11, 26), index)
        fri = g.day_prices(FRIDAY, index)
        assert fri.open == pytest.approx(thu.close)
        mon = g.day_prices(dt.date(2026, 11, 30), index)
        assert mon.open == pytest.approx(fri.close)
        path = g.price_path(FRIDAY, index)
        assert path[0] == pytest.approx(fri.open)
        assert path[-1] == pytest.approx(fri.close)
