"""The synthetic market next to the real US options market on one day.

    python -m analysis.real_vs_synthetic

writes analysis/results/<day>.json: per underlying, for the real market
(Alpaca daily option bars) and the synthetic one (ClickHouse
market.option_quotes, the 16:00 New York snapshot), the 30-day ATM implied vol,
the 30-day 25-delta risk reversal and put skew, the ATM term structure and how
many contracts were used or dropped and why; plus a summary across names.

Both sides go through the same code from a price to a vol: the out-of-the-money
filter, the price floor, the no-arbitrage bounds, the Black-Scholes-Merton
inversion and the interpolations. Only the source of the price differs: a real
contract's price is its last trade of the day (with a volume floor), a synthetic
one's is its 16:00 mid.

Raw vendor responses are cached under analysis/cache/ (gitignored, never
committed). The results file holds derived numbers only: write_results refuses
any key that names a raw price or a per-trade field.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterable

import numpy as np

from pipeline import generator as g

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(ROOT, ".env")
CACHE_DIR = os.path.join(ROOT, "analysis", "cache", "alpaca")
RESULTS_DIR = os.path.join(ROOT, "analysis", "results")

TRADE_DATE = dt.date(2026, 12, 1)
NAMES = tuple(name for name, _, _ in g.UNDERLYINGS)

# ---- filters (decided in the brief; repeated in the results' method block) --
MIN_VOLUME = 10  # contracts traded on the day, real side only
MIN_PREMIUM = 0.05  # dollars per share, both sides
# Real contracts are listed only with strikes inside spot * (1 -/+ this): far
# enough for a 25-delta point at a 3.5-month expiry on a 70%-vol name (about
# 0.7 sd = 0.7 * 0.7 * sqrt(0.3) = 27% out), and it keeps the request count down.
STRIKE_WINDOW = 0.5

# ---- interpolation ----------------------------------------------------------
TARGET_DAYS = 30
TARGET_T = TARGET_DAYS / 365.0
TARGET_DELTA = 0.25
# Fewer kept contracts than this on the put or call side of an expiry and its
# 25-delta point on that side is not read.
MIN_SIDE_POINTS = 3

# ---- IV solver: vectorised bisection on vol, price rises with vol -----------
VOL_LOW, VOL_HIGH = 1e-4, 5.0
BISECTIONS = 60  # (VOL_HIGH - VOL_LOW) / 2**60, far below any difference here

DATA_URL = "https://data.alpaca.markets"
TRADING_URL = "https://paper-api.alpaca.markets"
MAX_SYMBOLS_PER_BARS_CALL = 100  # Alpaca's limit for /v1beta1/options/bars
PAGE_LIMIT = 10000  # Alpaca's maximum page size for bars and contracts
MAX_TRIES = 6

# Keys that would carry a raw vendor price or a per-trade/per-contract row. The
# results file must hold none of them (write_results refuses). The single
# letters are Alpaca's bar fields.
FORBIDDEN_KEYS = frozenset(
    {
        "bid",
        "ask",
        "mid",
        "price",
        "prices",
        "premium",
        "close",
        "open",
        "high",
        "low",
        "vwap",
        "volume",
        "last_trade",
        "trade",
        "trades",
        "quote",
        "quotes",
        "bar",
        "bars",
        "symbol",
        "spot",
        "underlying_price",
        "close_price",
        "c",
        "o",
        "h",
        "l",
        "v",
        "vw",
        "n",
    }
)


# ---- Black-Scholes-Merton ---------------------------------------------------


def years_to_expiry(trade_date: dt.date, expiry: dt.date) -> float:
    """ACT/365 from 16:00 New York on trade_date to 16:00 New York on expiry,
    in elapsed seconds over a 365-day year (the generator's convention)."""
    start = dt.datetime.combine(trade_date, dt.time(16), tzinfo=g.NEW_YORK)
    end = dt.datetime.combine(expiry, dt.time(16), tzinfo=g.NEW_YORK)
    return (end.timestamp() - start.timestamp()) / g.YEAR_SECONDS


_erfc = np.vectorize(math.erfc, otypes=[np.float64])


def norm_cdf(x):
    """Standard normal CDF, elementwise; scalars and 0-d arrays too (the
    generator's norm_cdf needs at least one dimension)."""
    return 0.5 * _erfc(-np.asarray(x, dtype=np.float64) / math.sqrt(2.0))


def bsm_price(spot, strike, t, vol, is_call, q, rate=g.RATE):
    """European Black-Scholes-Merton price with continuous dividend yield q."""
    spot, strike, t, vol, q = (
        np.asarray(x, dtype=np.float64) for x in (spot, strike, t, vol, q)
    )
    sd = vol * np.sqrt(t)
    d1 = (np.log(spot / strike) + (rate - q + 0.5 * vol * vol) * t) / sd
    d2 = d1 - sd
    carried = spot * np.exp(-q * t)
    disc = strike * np.exp(-rate * t)
    call = carried * norm_cdf(d1) - disc * norm_cdf(d2)
    put = disc * norm_cdf(-d2) - carried * norm_cdf(-d1)
    return np.where(is_call, call, put)


def bsm_delta(spot, strike, t, vol, is_call, q, rate=g.RATE):
    """Spot delta: e^(-qT) N(d1) for a call, e^(-qT) (N(d1) - 1) for a put."""
    spot, strike, t, vol, q = (
        np.asarray(x, dtype=np.float64) for x in (spot, strike, t, vol, q)
    )
    d1 = (np.log(spot / strike) + (rate - q + 0.5 * vol * vol) * t) / (vol * np.sqrt(t))
    n1 = norm_cdf(d1)
    return np.exp(-q * t) * np.where(is_call, n1, n1 - 1.0)


def price_bounds(spot, strike, t, is_call, q, rate=g.RATE):
    """(lower, upper) European no-arbitrage bounds. Lower is the discounted
    intrinsic value (carried - disc for a call, disc - carried for a put, never
    below 0); upper is carried for a call, disc for a put. A price on or outside
    them has no Black-Scholes-Merton vol."""
    carried = np.asarray(spot, dtype=np.float64) * np.exp(-np.asarray(q) * t)
    disc = np.asarray(strike, dtype=np.float64) * np.exp(-rate * np.asarray(t))
    lower = np.maximum(np.where(is_call, carried - disc, disc - carried), 0.0)
    upper = np.where(is_call, carried, disc)
    return lower, upper


def implied_vol(price, spot, strike, t, is_call, q, rate=g.RATE):
    """Black-Scholes-Merton implied vol of each price; NaN where none exists
    (the price on or outside the bounds) or the solve ends at an end of
    [VOL_LOW, VOL_HIGH]. Vectorised bisection."""
    price = np.asarray(price, dtype=np.float64)
    shape = price.shape
    spot, strike, t, q = (
        np.broadcast_to(np.asarray(x, dtype=np.float64), shape)
        for x in (spot, strike, t, q)
    )
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), shape)
    lower, upper = price_bounds(spot, strike, t, is_call, q, rate)
    ok = (price > lower) & (price < upper) & (t > 0)
    lo = np.full(shape, VOL_LOW)
    hi = np.full(shape, VOL_HIGH)
    safe_t = np.where(t > 0, t, 1.0)
    for _ in range(BISECTIONS):
        vol = (lo + hi) / 2
        above = bsm_price(spot, strike, safe_t, vol, is_call, q, rate) > price
        hi = np.where(above, vol, hi)
        lo = np.where(above, lo, vol)
    vol = (lo + hi) / 2
    ok &= (vol > 2 * VOL_LOW) & (vol < VOL_HIGH / 2)
    return np.where(ok, vol, np.nan)


# ---- filters ------------------------------------------------------------------


def otm(strike: float, put_call: str, spot: float) -> bool:
    """Out of the money against the spot: a put below it, a call above it."""
    return strike < spot if put_call == "P" else strike > spot


def filter_real(rows: Iterable[dict], spot: float, trade_date: dt.date):
    """Real contracts kept for the vol fit, and a count of the dropped ones by
    reason. Each row: expiry, strike, put_call, and `bar` (the contract's daily
    bar for trade_date as Alpaca returns it, or None when it did not trade).

    Kept rows carry `premium` = the bar's close, the last trade of the day.
    Checked in order: traded on the day, volume, out of the money, price floor.
    The bounds check needs T and q and is shared with the synthetic side
    (solve_side)."""
    kept, dropped = [], Counter()
    for r in rows:
        bar = r.get("bar")
        if bar is None or _bar_day(bar) != trade_date:
            dropped["no_trade_on_day"] += 1
        elif bar["v"] < MIN_VOLUME:
            dropped[f"volume_below_{MIN_VOLUME}"] += 1
        elif not otm(r["strike"], r["put_call"], spot):
            dropped["not_out_of_the_money"] += 1
        elif bar["c"] < MIN_PREMIUM:
            dropped[f"premium_below_{MIN_PREMIUM}"] += 1
        else:
            kept.append(
                {
                    "expiry": r["expiry"],
                    "strike": r["strike"],
                    "put_call": r["put_call"],
                    "premium": float(bar["c"]),
                }
            )
    return kept, dropped


def filter_synthetic(rows: Iterable[dict], spot: float):
    """Synthetic quotes kept for the vol fit, and dropped counts by reason. Each
    row: expiry, strike, put_call, bid, ask. Kept rows carry `premium` = mid.
    A zero bid is dropped: such a quote says only that the option is worth less
    than its ask."""
    kept, dropped = [], Counter()
    for r in rows:
        mid = (r["bid"] + r["ask"]) / 2
        if not otm(r["strike"], r["put_call"], spot):
            dropped["not_out_of_the_money"] += 1
        elif r["bid"] <= 0:
            dropped["zero_bid"] += 1
        elif mid < MIN_PREMIUM:
            dropped[f"premium_below_{MIN_PREMIUM}"] += 1
        else:
            kept.append(
                {
                    "expiry": r["expiry"],
                    "strike": r["strike"],
                    "put_call": r["put_call"],
                    "premium": mid,
                }
            )
    return kept, dropped


def _bar_day(bar: dict) -> dt.date:
    """New York calendar day of a daily bar's timestamp (Alpaca stamps a daily
    bar at midnight New York, e.g. 2026-12-01T05:00:00Z)."""
    ts = dt.datetime.fromisoformat(bar["t"])
    return ts.astimezone(g.NEW_YORK).date()


# ---- per side: vols, per-expiry points, 30-day numbers -------------------------


def solve_side(kept: list[dict], spot: float, q: float, trade_date: dt.date):
    """IV and delta of every kept contract. Returns (points per expiry,
    dropped counts): points are dicts with strike, put_call, t, iv, delta.
    Contracts on or outside the no-arbitrage bounds, or whose vol cannot be
    solved, are dropped with that reason."""
    dropped = Counter()
    by_expiry: dict[dt.date, list[dict]] = {}
    if not kept:
        return by_expiry, dropped
    strike = np.array([r["strike"] for r in kept])
    is_call = np.array([r["put_call"] == "C" for r in kept])
    premium = np.array([r["premium"] for r in kept])
    t = np.array([years_to_expiry(trade_date, r["expiry"]) for r in kept])
    lower, upper = price_bounds(spot, strike, t, is_call, q)
    in_bounds = (premium > lower) & (premium < upper)
    iv = implied_vol(premium, spot, strike, t, is_call, q)
    delta = bsm_delta(spot, strike, t, np.where(np.isnan(iv), 0.2, iv), is_call, q)
    for i, r in enumerate(kept):
        if not in_bounds[i]:
            dropped["outside_no_arbitrage_bounds"] += 1
        elif np.isnan(iv[i]):
            dropped["iv_not_solved"] += 1
        else:
            by_expiry.setdefault(r["expiry"], []).append(
                {
                    "strike": r["strike"],
                    "put_call": r["put_call"],
                    "t": float(t[i]),
                    "iv": float(iv[i]),
                    "delta": float(delta[i]),
                }
            )
    return by_expiry, dropped


def interp_at_delta(deltas, ivs, target, min_points=MIN_SIDE_POINTS):
    """IV at `target` delta, linear in delta among the given points; None when
    there are fewer than min_points or the target is not between the smallest
    and largest delta (no extrapolation)."""
    d = np.asarray(deltas, dtype=np.float64)
    v = np.asarray(ivs, dtype=np.float64)
    if d.size < min_points or not (d.min() <= target <= d.max()):
        return None
    order = np.argsort(d, kind="stable")
    return float(np.interp(target, d[order], v[order]))


def atm_iv(points: list[dict], spot: float, q: float, t: float):
    """IV at the forward F = S e^((r-q)T), linear in ln(K/F) between the
    nearest kept strikes on each side of it. (iv, None) or (None, reason)."""
    if not points:
        return None, "no_points"
    fwd = spot * math.exp((g.RATE - q) * t)
    x = np.array([math.log(p["strike"] / fwd) for p in points])
    v = np.array([p["iv"] for p in points])
    below, above = x <= 0, x >= 0
    if not below.any():
        return None, "no_strike_at_or_below_forward"
    if not above.any():
        return None, "no_strike_at_or_above_forward"
    i = np.flatnonzero(below)[np.argmax(x[below])]
    j = np.flatnonzero(above)[np.argmin(x[above])]
    if x[i] == x[j]:
        return float(v[i]), None
    return float(v[i] + (v[j] - v[i]) * (0 - x[i]) / (x[j] - x[i])), None


def expiry_points(points: list[dict], spot: float, q: float):
    """ATM, 25-delta put and 25-delta call IV of one expiry, each None when it
    cannot be read, with the reasons."""
    t = points[0]["t"]
    atm, atm_why = atm_iv(points, spot, q, t)
    puts = [p for p in points if p["put_call"] == "P"]
    calls = [p for p in points if p["put_call"] == "C"]
    put25 = interp_at_delta(
        [p["delta"] for p in puts], [p["iv"] for p in puts], -TARGET_DELTA
    )
    call25 = interp_at_delta(
        [p["delta"] for p in calls], [p["iv"] for p in calls], TARGET_DELTA
    )
    why = {}
    if atm_why:
        why["atm"] = atm_why
    if put25 is None:
        why["put25"] = _delta_reason(puts, -TARGET_DELTA)
    if call25 is None:
        why["call25"] = _delta_reason(calls, TARGET_DELTA)
    return {"t": t, "atm": atm, "put25": put25, "call25": call25}, why


def _delta_reason(side: list[dict], target: float) -> str:
    if len(side) < MIN_SIDE_POINTS:
        return f"fewer_than_{MIN_SIDE_POINTS}_contracts"
    return f"no_contract_beyond_{abs(target):g}_delta"


def interp_30d(term: list[tuple[float, float]], target_t: float = TARGET_T):
    """Vol at target_t from (T, vol) pairs: total variance vol^2 T linear in T
    between the two nearest expiries bracketing target_t. None when no expiry
    lies on one side. An expiry exactly at target_t is returned as is."""
    pts = sorted((t, v) for t, v in term if v is not None and t > 0)
    for t, v in pts:
        if t == target_t:
            return v
    before = [(t, v) for t, v in pts if t < target_t]
    after = [(t, v) for t, v in pts if t > target_t]
    if not before or not after:
        return None
    (t1, v1), (t2, v2) = before[-1], after[0]
    w1, w2 = v1 * v1 * t1, v2 * v2 * t2
    w = w1 + (w2 - w1) * (target_t - t1) / (t2 - t1)
    if w <= 0:
        return None
    return math.sqrt(w / target_t)


def analyse_side(
    kept: list[dict], dropped: Counter, spot: float, q: float, trade_date: dt.date
):
    """Per-expiry and 30-day numbers for one side of one underlying."""
    by_expiry, more_dropped = solve_side(kept, spot, q, trade_date)
    dropped = dropped + more_dropped
    per_expiry, skipped = {}, []
    for expiry in sorted(by_expiry):
        vals, why = expiry_points(by_expiry[expiry], spot, q)
        per_expiry[expiry] = vals
        if why:
            skipped.append({"days": (expiry - trade_date).days, **why})

    def at_30(key):
        return interp_30d([(e["t"], e[key]) for e in per_expiry.values()])

    atm30, put30, call30 = at_30("atm"), at_30("put25"), at_30("call25")
    out = {
        "atm_iv_30d": _r(atm30),
        "rr25_30d": _r(put30 - call30)
        if put30 is not None and call30 is not None
        else None,
        "put_skew_30d": _r(put30 - atm30)
        if put30 is not None and atm30 is not None
        else None,
        "put25_iv_30d": _r(put30),
        "call25_iv_30d": _r(call30),
        "contracts_used": sum(len(v) for v in by_expiry.values()),
        "contracts_dropped": dict(sorted(dropped.items())),
        "expiry_points_missing": skipped,
    }
    return out, per_expiry


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


# ---- across names -------------------------------------------------------------


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their average rank."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for val in np.unique(x):
        tie = x == val
        ranks[tie] = ranks[tie].mean()
    return ranks


def spearman(a, b):
    """Spearman rank correlation of paired values; None under 3 pairs or when
    either side has no spread."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def summarise(per_name: dict) -> dict:
    def pairs(key):
        out = [
            (n, d["real"][key], d["synthetic"][key])
            for n, d in per_name.items()
            if d["real"].get(key) is not None and d["synthetic"].get(key) is not None
        ]
        return out

    atm = pairs("atm_iv_30d")
    rr = pairs("rr25_30d")
    skew = pairs("put_skew_30d")
    gaps = [abs(s - r) * 100 for _, r, s in atm]
    return {
        "names": len(per_name),
        "names_with_atm_both_sides": len(atm),
        "median_abs_atm_gap_vol_points": _r(np.median(gaps), 2) if gaps else None,
        "mean_atm_gap_synthetic_minus_real_vol_points": (
            _r(np.mean([(s - r) * 100 for _, r, s in atm]), 2) if atm else None
        ),
        "names_with_rr_both_sides": len(rr),
        "names_rr_sign_agrees": sum(1 for _, r, s in rr if np.sign(r) == np.sign(s)),
        "names_puts_dearer_real": sum(1 for _, r, _ in rr if r > 0),
        "names_puts_dearer_synthetic": sum(1 for _, _, s in rr if s > 0),
        "median_abs_rr_gap_vol_points": (
            _r(np.median([abs(s - r) * 100 for _, r, s in rr]), 2) if rr else None
        ),
        "names_with_put_skew_both_sides": len(skew),
        "names_put_skew_sign_agrees": sum(
            1 for _, r, s in skew if np.sign(r) == np.sign(s)
        ),
        "spearman_atm_iv_30d": _r(
            spearman([r for _, r, _ in atm], [s for *_, s in atm])
        ),
        "spearman_rr25_30d": _r(spearman([r for _, r, _ in rr], [s for *_, s in rr])),
        "spearman_put_skew_30d": _r(
            spearman([r for _, r, _ in skew], [s for *_, s in skew])
        ),
    }


def compare_name(real: tuple, synthetic: tuple, trade_date: dt.date) -> dict:
    """One underlying: each side's numbers and the ATM term structure on the
    expiries both sides have an ATM vol for."""
    (r_out, r_exp), (s_out, s_exp) = real, synthetic
    term = []
    for e in sorted(set(r_exp) & set(s_exp)):
        ra, sa = r_exp[e]["atm"], s_exp[e]["atm"]
        if ra is not None and sa is not None:
            term.append(
                {
                    "days": (e - trade_date).days,
                    "real_atm_iv": _r(ra),
                    "synthetic_atm_iv": _r(sa),
                }
            )
    gap = None
    if r_out["atm_iv_30d"] is not None and s_out["atm_iv_30d"] is not None:
        gap = _r((s_out["atm_iv_30d"] - r_out["atm_iv_30d"]) * 100, 2)
    return {
        "real": r_out,
        "synthetic": s_out,
        "atm_gap_30d_synthetic_minus_real_vol_points": gap,
        "term_structure": term,
    }


# ---- results file -------------------------------------------------------------


def forbidden_keys(obj, path="$"):
    """Paths of every key in obj (nested dicts and lists) that names a raw
    price or a per-trade field."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                found.append(f"{path}.{k}")
            found += forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list | tuple):
        for i, v in enumerate(obj):
            found += forbidden_keys(v, f"{path}[{i}]")
    return found


def write_results(obj: dict, path: str) -> None:
    """Write obj as JSON; refuse (ValueError, nothing written) if any key names
    a raw price or per-trade field."""
    bad = forbidden_keys(obj)
    if bad:
        raise ValueError(f"results hold raw price fields: {', '.join(bad)}")
    text = json.dumps(obj, indent=2, sort_keys=False) + "\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


# ---- real side: Alpaca --------------------------------------------------------


def _read_env() -> dict:
    env = {}
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip().strip("\"'")
    return env


class Alpaca:
    """GET with an on-disk cache of each response body. The keys go in the
    request headers only: never in a URL, the cache, a log or an error."""

    def __init__(self, cache_dir: str = CACHE_DIR):
        env = _read_env()
        key = os.environ.get("ALPACA_API_KEY_ID") or env.get("ALPACA_API_KEY_ID")
        secret = os.environ.get("ALPACA_API_SECRET_KEY") or env.get(
            "ALPACA_API_SECRET_KEY"
        )
        if not key or not secret:
            raise SystemExit(
                "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are needed, in .env "
                "or the environment"
            )
        self._headers = {
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Accept": "application/json",
        }
        self.cache_dir = cache_dir
        self.calls = 0
        self.cached = 0

    def get(self, url: str, params: dict) -> dict:
        query = urllib.parse.urlencode(sorted(params.items()))
        full = f"{url}?{query}"
        name = hashlib.sha256(full.encode()).hexdigest()[:32] + ".json"
        path = os.path.join(self.cache_dir, name)
        if os.path.exists(path):
            self.cached += 1
            with open(path) as f:
                return json.load(f)["body"]
        body = self._fetch(full)
        os.makedirs(self.cache_dir, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"url": full, "body": body}, f)
        os.replace(tmp, path)
        return body

    def _fetch(self, full: str) -> dict:
        for attempt in range(MAX_TRIES):
            self.calls += 1
            req = urllib.request.Request(full, headers=self._headers)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.load(resp)
                    remaining = resp.headers.get("X-Ratelimit-Remaining")
                    if remaining is not None and int(remaining) < 5:
                        _sleep_until_reset(resp.headers.get("X-Ratelimit-Reset"))
                    return body
            except urllib.error.HTTPError as ex:
                if ex.code == 429:
                    _sleep_until_reset(ex.headers.get("X-Ratelimit-Reset"))
                    continue
                if ex.code >= 500 and attempt < MAX_TRIES - 1:
                    time.sleep(2 * (attempt + 1))
                    continue
                detail = ex.read()[:300].decode(errors="replace")
                raise RuntimeError(
                    f"Alpaca answered {ex.code} for {full.split('?')[0]}: {detail}"
                ) from None
            except (urllib.error.URLError, TimeoutError) as ex:
                if attempt < MAX_TRIES - 1:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Alpaca not reachable at {full.split('?')[0]}: {ex}"
                ) from None
        raise RuntimeError(f"Alpaca kept refusing {full.split('?')[0]} (rate limit)")


def _sleep_until_reset(reset) -> None:
    """Wait for the rate-limit window to reset: at most 65 s."""
    try:
        wait = float(reset) - time.time() + 1
    except (TypeError, ValueError):
        wait = 30
    time.sleep(min(max(wait, 1.0), 65.0))


def real_spots(client: Alpaca, names, trade_date: dt.date) -> dict:
    """Each name's daily close on trade_date (SIP feed, raw prices)."""
    body = client.get(
        f"{DATA_URL}/v2/stocks/bars",
        {
            "symbols": ",".join(names),
            "timeframe": "1Day",
            "start": trade_date.isoformat(),
            "end": trade_date.isoformat(),
            "adjustment": "raw",
            "feed": "sip",
            "limit": PAGE_LIMIT,
        },
    )
    spots = {}
    for name, bars in (body.get("bars") or {}).items():
        for bar in bars:
            if _bar_day(bar) == trade_date:
                spots[name] = float(bar["c"])
    return spots


def real_contracts(client: Alpaca, name: str, spot: float, expiry: dt.date):
    """Listed standard contracts (100 shares of `name`) for one expiry with
    strikes inside the window, active and expired. Returns (contracts,
    count of non-standard ones left out)."""
    found, nonstandard = {}, 0
    for status in ("active", "inactive"):
        token = None
        while True:
            params = {
                "underlying_symbols": name,
                "expiration_date": expiry.isoformat(),
                "status": status,
                "strike_price_gte": f"{spot * (1 - STRIKE_WINDOW):.2f}",
                "strike_price_lte": f"{spot * (1 + STRIKE_WINDOW):.2f}",
                "limit": PAGE_LIMIT,
            }
            if token:
                params["page_token"] = token
            body = client.get(f"{TRADING_URL}/v2/options/contracts", params)
            for c in body.get("option_contracts") or []:
                if c["root_symbol"] != name or c.get("multiplier") != "100":
                    nonstandard += 1
                    continue
                found[c["symbol"]] = {
                    "symbol": c["symbol"],
                    "expiry": dt.date.fromisoformat(c["expiration_date"]),
                    "strike": float(c["strike_price"]),
                    "put_call": "C" if c["type"] == "call" else "P",
                }
            token = body.get("next_page_token")
            if not token:
                break
    return list(found.values()), nonstandard


def real_bars(client: Alpaca, symbols: list[str], trade_date: dt.date) -> dict:
    """Daily bar on trade_date per contract symbol (absent: no trade)."""
    out = {}
    for i in range(0, len(symbols), MAX_SYMBOLS_PER_BARS_CALL):
        chunk = sorted(symbols[i : i + MAX_SYMBOLS_PER_BARS_CALL])
        token = None
        while True:
            params = {
                "symbols": ",".join(chunk),
                "timeframe": "1Day",
                "start": trade_date.isoformat(),
                "end": trade_date.isoformat(),
                "limit": PAGE_LIMIT,
            }
            if token:
                params["page_token"] = token
            body = client.get(f"{DATA_URL}/v1beta1/options/bars", params)
            for sym, bars in (body.get("bars") or {}).items():
                for bar in bars:
                    if _bar_day(bar) == trade_date:
                        out[sym] = bar
            token = body.get("next_page_token")
            if not token:
                break
    return out


# ---- synthetic side: ClickHouse -----------------------------------------------


def clickhouse_client():
    import clickhouse_connect

    env = _read_env()
    user = os.environ.get("CLICKHOUSE_USER") or env.get("CLICKHOUSE_USER")
    password = os.environ.get("CLICKHOUSE_PASSWORD") or env.get("CLICKHOUSE_PASSWORD")
    if not user or password is None:
        raise SystemExit("CLICKHOUSE_USER and CLICKHOUSE_PASSWORD are needed in .env")
    return clickhouse_connect.get_client(
        host="localhost",
        port=8123,
        username=user,
        password=password,
        send_receive_timeout=600,
    )


def close_snapshot_utc(trade_date: dt.date) -> dt.datetime:
    """16:00 New York on trade_date, in UTC."""
    close = dt.datetime.combine(trade_date, dt.time(16), tzinfo=g.NEW_YORK)
    return close.astimezone(dt.UTC)


def synthetic_rows(client, trade_date: dt.date) -> dict:
    """The stored 16:00 New York snapshot per underlying: (spot, rows). Read
    only. The implied_vol column is not read."""
    ts = close_snapshot_utc(trade_date).strftime("%Y-%m-%d %H:%M:%S")
    result = client.query(
        "SELECT underlying, expiry, strike, toString(put_call), bid, ask, "
        "underlying_price FROM market.option_quotes "
        "WHERE trade_date = %(d)s AND ts = toDateTime64(%(ts)s, 9, 'UTC')",
        parameters={"d": trade_date, "ts": ts},
    )
    out: dict[str, tuple[float, list]] = {}
    for name, expiry, strike, pc, bid, ask, spot in result.result_rows:
        _, rows = out.setdefault(name, (float(spot), []))
        rows.append(
            {"expiry": expiry, "strike": strike, "put_call": pc, "bid": bid, "ask": ask}
        )
    return out


# ---- the run ------------------------------------------------------------------


def method_block(trade_date: dt.date) -> dict:
    return {
        "trade_date": trade_date.isoformat(),
        "real_source": (
            "Alpaca market data: daily option bars (/v1beta1/options/bars), "
            "contracts from /v2/options/contracts (active and inactive), "
            "underlying daily close from /v2/stocks/bars (SIP feed, raw)"
        ),
        "real_price": (
            "close of the contract's daily bar: its last trade of the day, not a "
            "closing quote, and not synchronous with the underlying close"
        ),
        "synthetic_source": "ClickHouse market.option_quotes, read only",
        "synthetic_price": "mid of the 16:00 America/New_York snapshot",
        "synthetic_implied_vol_column": "not used; vol is solved from the mid",
        "filters": {
            "real_min_volume_contracts": MIN_VOLUME,
            "real_traded_on_trade_date": True,
            "real_strike_window_around_spot": STRIKE_WINDOW,
            "real_standard_contracts_only": "root symbol = underlying, multiplier 100",
            "out_of_the_money_only": (
                "both sides: puts with strike < spot, calls with strike > spot "
                "(US single-stock and ETF options are American; out-of-the-money "
                "prices carry little early-exercise premium)"
            ),
            "min_premium_usd": MIN_PREMIUM,
            "synthetic_zero_bid_dropped": True,
            "drop_reasons_in_order": {
                "real": [
                    "nonstandard_deliverable",
                    "no_trade_on_day",
                    f"volume_below_{MIN_VOLUME}",
                    "not_out_of_the_money",
                    f"premium_below_{MIN_PREMIUM}",
                    "outside_no_arbitrage_bounds",
                    "iv_not_solved",
                ],
                "synthetic": [
                    "not_out_of_the_money",
                    "zero_bid",
                    f"premium_below_{MIN_PREMIUM}",
                    "outside_no_arbitrage_bounds",
                    "iv_not_solved",
                ],
                "note": "each contract is counted once, under the first reason",
            },
            "no_arbitrage_bounds": (
                "European: above max(0, discounted intrinsic) and below S e^(-qT) "
                "(call) or K e^(-rT) (put)"
            ),
        },
        "iv_model": {
            "model": "Black-Scholes-Merton, European, continuous dividend yield",
            "rate": g.RATE,
            "dividend_yield": (
                "the generator's per-name constant yield on both sides; for the "
                "real side this is an approximation of the market's dividends"
            ),
            "dividend_yields": {n: g.dividend_yield(n) for n in NAMES},
            "time_to_expiry": (
                "ACT/365 from 16:00 New York on the trade date to 16:00 New York "
                "on the expiry date"
            ),
            "solver": f"bisection on vol in [{VOL_LOW}, {VOL_HIGH}], {BISECTIONS} steps",
        },
        "atm": (
            "forward ATM: IV interpolated linearly in ln(K/F) between the nearest "
            "kept strikes either side of F = S e^((r-q)T)"
        ),
        "delta_points": (
            f"{TARGET_DELTA:g}-delta put and call: IV interpolated linearly in BSM "
            "spot delta (computed with each contract's own solved IV) among the "
            f"kept puts or calls of an expiry; needs at least {MIN_SIDE_POINTS} "
            "contracts on that side and a contract on each side of the target, no "
            "extrapolation"
        ),
        "thirty_day": (
            f"{TARGET_DAYS} calendar days: total variance (IV^2 T) linear in T "
            "between the two nearest expiries bracketing it; for ATM, 25-delta put "
            "and 25-delta call separately"
        ),
        "rr25": "25-delta put IV minus 25-delta call IV; positive = puts dearer",
        "put_skew": "25-delta put IV minus ATM IV",
        "units": "IV as a decimal (0.20 = 20%); gaps in vol points (1 = 0.01)",
        "expiries": (
            "the synthetic day's listed expiries; the real side uses the same "
            "dates so both sides interpolate across the same expiries"
        ),
        "accepted_noise": (
            "real last trades happen at different times of day from each other "
            "and from the underlying close; no put-call-parity forward is used "
            "because the trades are not simultaneous"
        ),
        "known_biases": [
            {
                "name": "spot_offset_real_underlying_close",
                "affects": "real ATM IV, real rr25_30d, real put_skew_30d (and so the gaps)",
                "direction": (
                    "real put IVs up, real call IVs down, so real rr25 and put "
                    "skew are inflated, i.e. the real-minus-synthetic skew gap is "
                    "biased positive"
                ),
                "size": (
                    "SPY and QQQ: the underlying daily close sat about 0.15-0.2% "
                    "above the spot implied by put-call parity on near-the-money "
                    "2027-01-15 trades, a 1-2 vol-point step between the put "
                    "side and the call side at the money. Not estimated for the "
                    "other names and not subtracted from any number here"
                ),
                "cause": (
                    "non-synchronous last trades, and December ex-dividend dates "
                    "that a constant dividend yield understates"
                ),
            },
            {
                "name": "forward_atm_straddles_put_call_seam",
                "affects": "real ATM IV and real put_skew_30d",
                "direction": (
                    "kept points are puts below spot and calls above spot, so the "
                    "strikes either side of the forward can be a put and a call "
                    "and the interpolation then spans the put/call step above; "
                    "the sign of the ATM error is not determined here"
                ),
                "size": "not estimated; about the 1-2 vol-point step at most for SPY and QQQ",
            },
            {
                "name": "american_exercise_vs_european_model",
                "affects": "real IVs, mostly long-dated puts",
                "direction": "pushes long-dated real put IVs up slightly",
                "size": "not estimated; out-of-the-money filtering limits it",
            },
            {
                "name": "last_trade_vs_16:00_mid",
                "affects": "real IVs, especially in the wings (25-delta points)",
                "direction": (
                    "no systematic sign; the real side is noisier than the "
                    "synthetic side, so a real-vs-synthetic gap on one name can "
                    "be noise"
                ),
                "size": "not estimated",
            },
            {
                "name": "selection_differences",
                "affects": "which strikes feed ATM, rr25 and put_skew on each side",
                "direction": (
                    "real keeps only traded contracts above the volume floor; "
                    "synthetic drops only zero-bid quotes. The counts differ per "
                    "name (SPY uses many more real contracts than synthetic), so "
                    "the two sides are not interpolated over the same strikes"
                ),
                "size": (
                    "see contracts_used and contracts_dropped for each name and side"
                ),
            },
        ],
    }


def run(trade_date: dt.date = TRADE_DATE, log=print) -> dict:
    ch = clickhouse_client()
    synth = synthetic_rows(ch, trade_date)
    if not synth:
        raise SystemExit(f"no synthetic 16:00 snapshot stored for {trade_date}")
    expiries = sorted({r["expiry"] for _, rows in synth.values() for r in rows})
    log(f"synthetic: {len(synth)} names, expiries {[e.isoformat() for e in expiries]}")

    client = Alpaca()
    spots = real_spots(client, NAMES, trade_date)
    log(f"real underlying closes: {len(spots)} of {len(NAMES)} names")

    per_name, notes = {}, []
    for name in NAMES:
        q = g.dividend_yield(name)
        if name in synth:
            s_spot, s_rows = synth[name]
            kept, dropped = filter_synthetic(s_rows, s_spot)
            s_side = analyse_side(kept, dropped, s_spot, q, trade_date)
        else:
            notes.append(f"{name}: no synthetic snapshot stored")
            s_side = (_empty_side("no synthetic snapshot stored"), {})

        if name not in spots:
            notes.append(f"{name}: Alpaca returned no underlying close")
            r_side = (_empty_side("no underlying close from Alpaca"), {})
        else:
            spot = spots[name]
            contracts, nonstandard = [], 0
            for e in expiries:
                cs, ns = real_contracts(client, name, spot, e)
                contracts += cs
                nonstandard += ns
            listed = {c["expiry"] for c in contracts}
            for e in expiries:
                if e not in listed:
                    notes.append(f"{name}: no real contracts listed for {e}")
            bars = real_bars(client, [c["symbol"] for c in contracts], trade_date)
            rows = [{**c, "bar": bars.get(c["symbol"])} for c in contracts]
            kept, dropped = filter_real(rows, spot, trade_date)
            if nonstandard:
                dropped["nonstandard_deliverable"] += nonstandard
            r_side = analyse_side(kept, dropped, spot, q, trade_date)
        per_name[name] = compare_name(r_side, s_side, trade_date)
        r, s = per_name[name]["real"], per_name[name]["synthetic"]
        log(
            f"{name:6s} atm30 real {r['atm_iv_30d']} synth {s['atm_iv_30d']} | "
            f"rr25 real {r['rr25_30d']} synth {s['rr25_30d']} | "
            f"used {r['contracts_used']}/{s['contracts_used']}"
        )
    log(f"Alpaca: {client.calls} requests, {client.cached} answered from cache")
    return {
        "title": f"Synthetic vs real US options market, {trade_date.isoformat()}",
        "method": method_block(trade_date),
        "summary": summarise(per_name),
        "data_notes": notes,
        "underlyings": per_name,
    }


def _empty_side(reason: str) -> dict:
    return {
        "atm_iv_30d": None,
        "rr25_30d": None,
        "put_skew_30d": None,
        "put25_iv_30d": None,
        "call25_iv_30d": None,
        "contracts_used": 0,
        "contracts_dropped": {},
        "expiry_points_missing": [],
        "unavailable": reason,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", default=TRADE_DATE.isoformat(), help="YYYY-MM-DD")
    args = ap.parse_args(argv)
    day = dt.date.fromisoformat(args.date)
    results = run(day)
    path = os.path.join(RESULTS_DIR, f"{day.isoformat()}.json")
    write_results(results, path)
    print(f"wrote {os.path.relpath(path, ROOT)}")
    print(json.dumps(results["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
