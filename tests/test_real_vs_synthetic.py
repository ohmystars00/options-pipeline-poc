"""analysis/real_vs_synthetic.py: the vol solver, the interpolations, the
liquidity and out-of-the-money filters, and the results writer.

None of these needs the network or the stack except the last test, which reads
the stored synthetic snapshot and skips without the stack.
"""

import datetime as dt
import json
import math
import os
import random
import sys

import numpy as np
import pytest
from container import skip_if_stack_absent, skip_without_stack, stack_env

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from analysis import real_vs_synthetic as rvs
from pipeline import generator as g

DAY = dt.date(2026, 12, 1)


# ---- Black-Scholes-Merton ---------------------------------------------------


def test_price_and_delta_match_a_textbook_example():
    # Hull, Options, Futures and Other Derivatives, Example 15.6: S=42, K=40,
    # r=10%, vol=20%, T=0.5, no dividends: call 4.76, put 0.81, d1 = 0.7693.
    call = rvs.bsm_price(42.0, 40.0, 0.5, 0.2, True, 0.0, rate=0.1)
    put = rvs.bsm_price(42.0, 40.0, 0.5, 0.2, False, 0.0, rate=0.1)
    assert round(float(call), 2) == 4.76
    assert round(float(put), 2) == 0.81
    assert float(rvs.bsm_delta(42.0, 40.0, 0.5, 0.2, True, 0.0, rate=0.1)) == (
        pytest.approx(0.7791, abs=1e-4)
    )
    assert float(rvs.bsm_delta(42.0, 40.0, 0.5, 0.2, False, 0.0, rate=0.1)) == (
        pytest.approx(0.7791 - 1, abs=1e-4)
    )


def _vega(spot, strike, t, vol, q, rate=g.RATE):
    d1 = (math.log(spot / strike) + (rate - q + 0.5 * vol * vol) * t) / (
        vol * math.sqrt(t)
    )
    return spot * math.exp(-q * t) * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)


def test_solver_recovers_the_vol_that_made_each_price():
    """For every price made from a known vol, the solver returns that vol. Seeded
    random inputs over the ranges this study meets, plus the corners of them.
    (Hypothesis is not a dependency here; it would search harder.)"""
    rng = random.Random(20261201)
    cases = []
    for _ in range(3000):
        spot = math.exp(rng.uniform(math.log(5), math.log(1000)))
        cases.append(
            (
                spot,
                spot * rng.uniform(0.5, 1.5),
                rng.uniform(1 / 365, 1.5),
                rng.uniform(0.03, 2.0),
                rng.random() < 0.5,
                rng.choice([0.0, 0.005, 0.013, 0.033]),
            )
        )
    for spot in (5.0, 1000.0):
        for m in (0.5, 1.0, 1.5):
            for t in (1 / 365, 1.5):
                for vol in (0.03, 2.0):
                    for is_call in (True, False):
                        cases.append((spot, spot * m, t, vol, is_call, 0.033))
    spot, strike, t, vol, is_call, q = (np.array(c) for c in zip(*cases, strict=True))
    price = rvs.bsm_price(spot, strike, t, vol, is_call, q)
    # Where a price barely moves with vol, no solver can pin the vol down from a
    # float64 price: keep cases whose vega makes 1e-6 of vol worth > 1e-9 dollars.
    vega = np.array([_vega(*c[:4], c[5]) for c in cases])
    usable = vega > 1e-3
    assert usable.sum() > 2000
    iv = rvs.implied_vol(
        price[usable],
        spot[usable],
        strike[usable],
        t[usable],
        is_call[usable],
        q[usable],
    )
    assert not np.isnan(iv).any()
    assert np.max(np.abs(iv - vol[usable])) < 1e-6


def test_solver_gives_no_vol_outside_the_no_arbitrage_bounds():
    spot, strike, t, q = 100.0, 110.0, 0.25, 0.01
    lower, upper = rvs.price_bounds(spot, strike, t, False, q)
    for price in (lower, upper, upper + 1, -0.01):
        assert np.isnan(rvs.implied_vol(price, spot, strike, t, False, q))
    lower, upper = rvs.price_bounds(spot, 90.0, t, True, q)
    assert np.isnan(rvs.implied_vol(upper, spot, 90.0, t, True, q))
    assert np.isnan(rvs.implied_vol(lower, spot, 90.0, t, True, q))


# ---- interpolation ------------------------------------------------------------


def test_30_day_vol_interpolates_total_variance_linearly_in_time():
    # 20 days at 20% and 40 days at 30%: w30 = (0.04*20 + 0.09*40) / 2 / 365,
    # vol = sqrt(w30 / (30/365)) = 0.270801 (worked by hand, not by the code).
    term = [(20 / 365, 0.20), (40 / 365, 0.30)]
    assert rvs.interp_30d(term) == pytest.approx(0.2708013, abs=1e-7)
    # the nearest bracketing pair is used, whatever the order given
    more = [(90 / 365, 0.9), (40 / 365, 0.30), (3 / 365, 0.9), (20 / 365, 0.20)]
    assert rvs.interp_30d(more) == pytest.approx(0.2708013, abs=1e-7)
    # an expiry with no vol is passed over
    gappy = [(25 / 365, None), *term]
    assert rvs.interp_30d(gappy) == pytest.approx(0.2708013, abs=1e-7)


def test_30_day_vol_flat_exact_and_unbracketed():
    assert rvs.interp_30d([(7 / 365, 0.25), (60 / 365, 0.25)]) == pytest.approx(0.25)
    assert rvs.interp_30d([(10 / 365, 0.4), (30 / 365, 0.21)]) == 0.21
    assert rvs.interp_30d([(10 / 365, 0.4), (20 / 365, 0.3)]) is None
    assert rvs.interp_30d([(40 / 365, 0.4), (60 / 365, 0.3)]) is None
    assert rvs.interp_30d([]) is None


def test_25_delta_vol_is_linear_in_delta_between_neighbours():
    deltas = [-0.4, -0.1, -0.3, -0.2]  # not sorted on purpose
    ivs = [0.24, 0.30, 0.26, 0.28]
    assert rvs.interp_at_delta(deltas, ivs, -0.25) == pytest.approx(0.27)
    assert rvs.interp_at_delta(deltas, ivs, -0.3) == pytest.approx(0.26)
    calls = [0.45, 0.35, 0.15, 0.05]
    assert rvs.interp_at_delta(calls, [0.20, 0.21, 0.25, 0.29], 0.25) == (
        pytest.approx(0.23)
    )


def test_25_delta_vol_is_not_extrapolated_or_read_from_too_few_points():
    assert rvs.interp_at_delta([-0.4, -0.35, -0.3], [0.2, 0.2, 0.2], -0.25) is None
    assert rvs.interp_at_delta([-0.2, -0.15, -0.1], [0.2, 0.2, 0.2], -0.25) is None
    assert rvs.interp_at_delta([-0.4, -0.1], [0.2, 0.3], -0.25) is None
    assert rvs.interp_at_delta([-0.4, -0.1], [0.2, 0.3], -0.25, min_points=2) == (
        pytest.approx(0.25)
    )


def test_atm_vol_is_read_at_the_forward():
    # S=100, q=0, T=0.25: F = 100 e^(0.045*0.25) = 101.1314. Strikes 100 and
    # 102 at 20% and 22%: ln(K/F) = -0.011250 and 0.008553, so at ln(K/F)=0 the
    # vol is 0.20 + 0.02 * 0.011250 / 0.019803 = 0.211362 (worked by hand).
    pts = [
        {"strike": s, "iv": v, "put_call": pc}
        for s, v, pc in [
            (96, 0.5, "P"),
            (100, 0.20, "P"),
            (102, 0.22, "C"),
            (105, 0.9, "C"),
        ]
    ]
    iv, why = rvs.atm_iv(pts, 100.0, 0.0, 0.25)
    assert why is None
    assert iv == pytest.approx(0.211362, abs=1e-6)
    iv, why = rvs.atm_iv(pts[:2], 100.0, 0.0, 0.25)
    assert iv is None and why == "no_strike_at_or_above_forward"


# ---- filters ------------------------------------------------------------------


def _bar(close, volume, day="2026-12-01"):
    return {
        "c": close,
        "v": volume,
        "t": f"{day}T05:00:00Z",
        "o": close,
        "h": close,
        "l": close,
        "n": 3,
        "vw": close,
    }


def test_real_filter_keeps_only_liquid_out_of_the_money_trades_of_the_day():
    spot = 100.0
    e = dt.date(2026, 12, 18)
    rows = [
        # kept: an OTM put and an OTM call, traded today with enough volume
        {"expiry": e, "strike": 95.0, "put_call": "P", "bar": _bar(1.20, 10)},
        {"expiry": e, "strike": 105.0, "put_call": "C", "bar": _bar(0.80, 250)},
        # dropped: no bar at all; a bar from the day before
        {"expiry": e, "strike": 90.0, "put_call": "P", "bar": None},
        {
            "expiry": e,
            "strike": 91.0,
            "put_call": "P",
            "bar": _bar(1.0, 500, day="2026-11-30"),
        },
        # dropped: volume 9
        {"expiry": e, "strike": 92.0, "put_call": "P", "bar": _bar(1.0, 9)},
        # dropped: in the money (a call below spot, a put above), and at the money
        {"expiry": e, "strike": 95.0, "put_call": "C", "bar": _bar(6.0, 100)},
        {"expiry": e, "strike": 105.0, "put_call": "P", "bar": _bar(6.0, 100)},
        {"expiry": e, "strike": 100.0, "put_call": "C", "bar": _bar(2.0, 100)},
        # dropped: under five cents
        {"expiry": e, "strike": 130.0, "put_call": "C", "bar": _bar(0.04, 100)},
    ]
    kept, dropped = rvs.filter_real(rows, spot, DAY)
    assert [(k["strike"], k["put_call"], k["premium"]) for k in kept] == [
        (95.0, "P", 1.20),
        (105.0, "C", 0.80),
    ]
    assert dropped == {
        "no_trade_on_day": 2,
        "volume_below_10": 1,
        "not_out_of_the_money": 3,
        "premium_below_0.05": 1,
    }


def test_synthetic_filter_uses_the_mid_and_the_same_out_of_the_money_rule():
    e = dt.date(2026, 12, 18)
    rows = [
        {"expiry": e, "strike": 95.0, "put_call": "P", "bid": 1.0, "ask": 1.2},
        {"expiry": e, "strike": 95.0, "put_call": "C", "bid": 6.0, "ask": 6.2},
        {"expiry": e, "strike": 140.0, "put_call": "C", "bid": 0.0, "ask": 0.05},
        {"expiry": e, "strike": 135.0, "put_call": "C", "bid": 0.03, "ask": 0.06},
    ]
    kept, dropped = rvs.filter_synthetic(rows, 100.0)
    assert [(k["strike"], k["premium"]) for k in kept] == [(95.0, pytest.approx(1.1))]
    assert dropped == {
        "not_out_of_the_money": 1,
        "zero_bid": 1,
        "premium_below_0.05": 1,
    }


def test_bounds_drop_a_price_no_vol_can_give():
    e = dt.date(2027, 1, 15)
    # a put whose price is above the discounted strike: outside the bounds
    kept = [{"expiry": e, "strike": 95.0, "put_call": "P", "premium": 96.0}]
    by_expiry, dropped = rvs.solve_side(kept, 100.0, 0.0, DAY)
    assert by_expiry == {} and dropped == {"outside_no_arbitrage_bounds": 1}


# ---- the synthetic market read back through the whole method -------------------


@pytest.mark.parametrize("name", ["SPY", "AAPL", "COIN"])
def test_method_recovers_the_generators_own_atm_level(name):
    """The generator's ATM vol is its day level at every expiry, so the 30-day
    ATM vol read from its 16:00 quotes must be that level, and an index ETF's
    put skew must come out positive."""
    index = [n for n, _, _ in g.UNDERLYINGS].index(name)
    cols = g.generate_underlying(DAY, index)
    last = cols["ts"] == cols["ts"].max()
    assert dt.datetime.fromtimestamp(
        int(cols["ts"][last][0]) / 1e9, tz=dt.UTC
    ) == rvs.close_snapshot_utc(DAY)
    rows = [
        {
            "expiry": e.astype(object),
            "strike": float(k),
            "put_call": pc,
            "bid": float(b),
            "ask": float(a),
        }
        for e, k, pc, b, a in zip(
            cols["expiry"][last],
            cols["strike"][last],
            cols["put_call"][last],
            cols["bid"][last],
            cols["ask"][last],
            strict=True,
        )
    ]
    spot = float(cols["underlying_price"][last][0])
    kept, dropped = rvs.filter_synthetic(rows, spot)
    out, _ = rvs.analyse_side(kept, dropped, spot, g.dividend_yield(name), DAY)
    level = math.sqrt(g._atm_var(DAY, index))
    assert out["atm_iv_30d"] == pytest.approx(level, abs=0.003)
    if name == "SPY":
        assert out["put_skew_30d"] > 0.02 and out["rr25_30d"] > 0.02


# ---- results file -------------------------------------------------------------


def test_writer_refuses_raw_prices_anywhere_in_the_results(tmp_path):
    path = tmp_path / "out.json"
    for bad in (
        {"underlyings": {"SPY": {"real": {"close": 739.05}}}},
        {"underlyings": {"SPY": {"term_structure": [{"days": 3, "bid": 1.0}]}}},
        {"rows": [{"symbol": "SPY261218C00740000"}]},
        {"x": {"Volume": 12}},
    ):
        with pytest.raises(ValueError, match="raw price"):
            rvs.write_results(bad, str(path))
        assert not path.exists()
    good = {
        "summary": {"median_abs_atm_gap_vol_points": 1.5},
        "underlyings": {"SPY": {"real": {"atm_iv_30d": 0.15}}},
    }
    rvs.write_results(good, str(path))
    assert json.loads(path.read_text()) == good


def test_method_block_and_an_analysed_side_pass_the_writer(tmp_path):
    e = dt.date(2026, 12, 18)
    kept = [{"expiry": e, "strike": 95.0, "put_call": "P", "premium": 1.0}]
    side = rvs.analyse_side(kept, rvs.Counter(), 100.0, 0.0, DAY)
    both = rvs.compare_name(side, side, DAY)
    obj = {
        "method": rvs.method_block(DAY),
        "underlyings": {"X": both},
        "summary": rvs.summarise({"X": both}),
    }
    rvs.write_results(obj, str(tmp_path / "ok.json"))


def test_spearman_against_hand_values():
    assert rvs.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rvs.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # ranks [1,2,3,4] vs [2,1,4,3]: 1 - 6*4/(4*15) = 0.6
    assert rvs.spearman([1, 2, 3, 4], [5, 1, 9, 7]) == pytest.approx(0.6)
    assert rvs.spearman([1, 2], [1, 2]) is None
    # a tie shares its average rank: [1, 2.5, 2.5, 4] against [1, 2, 3, 4]
    # gives 4.5 / sqrt(4.5 * 5) = 0.948683
    assert rvs.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.948683, abs=1e-6)


# ---- needs the stack ------------------------------------------------------------


def test_stored_close_snapshot_is_one_full_grid_per_name():
    env = stack_env()
    import clickhouse_connect

    try:
        client = clickhouse_connect.get_client(
            host="localhost",
            port=8123,
            username=env["CLICKHOUSE_USER"],
            password=env["CLICKHOUSE_PASSWORD"],
        )
        snap = rvs.synthetic_rows(client, DAY)
    except Exception as ex:  # noqa: BLE001 - sorted by skip_if_stack_absent
        skip_if_stack_absent(ex, "ClickHouse at localhost:8123")
    if not snap:
        skip_without_stack(f"{DAY} is not loaded")
    assert sorted(snap) == sorted(n for n, _, _ in g.UNDERLYINGS)
    for _, rows in snap.values():
        assert len(rows) == len(g.expiries(DAY)) * g.N_STRIKES * 2
        assert {r["expiry"] for r in rows} == set(g.expiries(DAY))
        assert {r["put_call"] for r in rows} == {"C", "P"}


def test_put25_call25_rr25_and_put_skew_follow_their_sign_conventions():
    # Puts are priced at 30% vol and calls at 20% vol, flat across strikes, at
    # two expiries bracketing 30 days. The 25-delta put must read the put side
    # (30%), the 25-delta call the call side (20%), rr25 = put25 - call25 is
    # then positive, and put skew = put25 - ATM.
    spot = 100.0
    put_vol, call_vol = 0.30, 0.20
    kept = []
    for days in (20, 45):
        expiry = DAY + dt.timedelta(days=days)
        t = rvs.years_to_expiry(DAY, expiry)
        for strike in range(60, 111, 2):
            price = float(rvs.bsm_price(spot, float(strike), t, put_vol, False, 0.0))
            kept.append(
                {
                    "strike": float(strike),
                    "put_call": "P",
                    "premium": price,
                    "expiry": expiry,
                }
            )
        for strike in range(90, 151, 2):
            price = float(rvs.bsm_price(spot, float(strike), t, call_vol, True, 0.0))
            kept.append(
                {
                    "strike": float(strike),
                    "put_call": "C",
                    "premium": price,
                    "expiry": expiry,
                }
            )
    out, per_expiry = rvs.analyse_side(kept, rvs.Counter(), spot, 0.0, DAY)
    assert out["expiry_points_missing"] == []
    for e in per_expiry.values():
        assert e["put25"] == pytest.approx(put_vol, abs=1e-4)
        assert e["call25"] == pytest.approx(call_vol, abs=1e-4)
    assert out["put25_iv_30d"] == pytest.approx(put_vol, abs=1e-3)
    assert out["call25_iv_30d"] == pytest.approx(call_vol, abs=1e-3)
    assert out["rr25_30d"] == pytest.approx(put_vol - call_vol, abs=2e-3)
    assert out["rr25_30d"] > 0
    atm = out["atm_iv_30d"]
    assert call_vol <= atm <= put_vol
    assert out["put_skew_30d"] == pytest.approx(out["put25_iv_30d"] - atm, abs=2e-4)
    assert out["put_skew_30d"] >= 0
