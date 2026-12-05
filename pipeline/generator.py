"""Synthetic US equity options quotes for one trading day.

Everything here is made up and marked as such. The same date always gives the
same data: every random draw is seeded from the date (and the underlying), so
reloading a day reproduces it exactly.

Per underlying, per trading day:
- the opening price continues from the previous weekday's close (a seeded daily
  log-return per weekday since EPOCH), and the intraday path is geometric
  Brownian motion pinned to that day's close with a Brownian bridge;
- snapshots every minute 09:30-16:00 America/New_York (SNAPSHOT_MINUTES),
  stored as UTC;
- expiries: the next 4 weekly Fridays and the next 4 monthly third Fridays
  after the trade date, deduplicated; a Friday that is a market holiday
  expires on the trading day before it;
- 41 strikes centred on the opening price on a round grid;
- implied vol from an SVI total-variance smile with each name's own shape
  (index ETFs the steepest negative skew, the most volatile names the flattest),
  scaled in time so ATM vol is the day's level at every expiry and total variance
  never falls as expiry lengthens (no calendar arbitrage, checked by tests);
- each name's own constant continuous dividend yield q, so the forward is
  F = S * exp((r - q) * T) and log-moneyness is ln(K/F);
- Black-Scholes-Merton prices (r = 4.5%, yield q, European), and bid/ask around
  them on the Penny Program tick grid (PENNY_AT_EVERY_PRICE), wider for far
  out-of-the-money strikes.
"""

import datetime as dt
import math
from collections.abc import Iterator
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import numpy as np

from pipeline import market_calendar

NEW_YORK = ZoneInfo("America/New_York")
RATE = 0.045
YEAR_SECONDS = 365.0 * 24 * 3600
TRADING_DAYS_PER_YEAR = 252
N_STRIKES = 41
SNAPSHOT_MINUTES = 391  # 09:30 to 16:00 inclusive, one per minute
EPOCH = dt.date(2026, 1, 1)  # prices start from BASE prices on this date

# Real tickers, plausible starting prices and annual vols (synthetic data).
UNDERLYINGS: tuple[tuple[str, float, float], ...] = (
    ("SPY", 590.0, 0.15),
    ("QQQ", 510.0, 0.19),
    ("IWM", 225.0, 0.22),
    ("DIA", 430.0, 0.14),
    ("AAPL", 235.0, 0.25),
    ("MSFT", 425.0, 0.23),
    ("NVDA", 140.0, 0.45),
    ("AMZN", 205.0, 0.30),
    ("TSLA", 260.0, 0.55),
    ("META", 590.0, 0.33),
    ("GOOGL", 175.0, 0.28),
    ("AMD", 145.0, 0.45),
    ("NFLX", 760.0, 0.33),
    ("AVGO", 175.0, 0.40),
    ("JPM", 235.0, 0.21),
    ("BAC", 45.0, 0.24),
    ("XOM", 118.0, 0.22),
    ("UNH", 560.0, 0.26),
    ("COIN", 255.0, 0.70),
    ("PLTR", 62.0, 0.65),
)


@dataclass(frozen=True)
class Smile:
    """One name's SVI shape. Total variance per expiry T is
      w(k, T) = a * T + b * sqrt(T) * (bracket(k) - bracket(0)),
      bracket(k) = rho * (k - m) + sqrt((k - m)^2 + sigma^2),
    with a the day's ATM variance level: raw SVI with a_T = a*T - b*sqrt(T)*bracket(0)
    and b_T = b*sqrt(T). Subtracting bracket(0) makes w(0, T) = a*T, so the ATM
    vol is a's at every expiry.
    Calendar arbitrage is NOT excluded by the form: bracket(k) - bracket(0) is
    negative near k = 0 on the call side, so
      dw/dT = a + b / (2 sqrt(T)) * (bracket(k) - bracket(0))
    can go negative when a is small and T short. It holds for the parameters and
    the vol range the generator produces, and tests/test_generator.py checks total
    variance non-decreasing in T at every k for every name and nudge.
    Freedom from butterfly arbitrage does not follow from the form either; it
    depends on the parameters, so tests/test_generator.py checks Gatheral-Jacquier's
    density g(k) > 0 for every name (Gatheral & Jacquier 2014,
    "Arbitrage-free SVI volatility surfaces", Quantitative Finance 14(1)).
    """

    rho: float  # skew: negative for equities, |rho| < 1
    b: float  # wing level, per sqrt(year)
    sigma: float  # ATM curvature: smaller is sharper
    m: float = 0.0  # horizontal shift


# Per-name smile shapes (synthetic). At a 30-day expiry and the name's listed vol,
# the put skew vol(k=-0.1) - vol(k=0) is about 7-8.5 vol points for index ETFs, 3-4
# for large single stocks, and 1-2 for the most volatile names, which also show a
# call wing; tests/test_generator.py pins these bands. sigma is kept small for SPY
# and DIA because the ATM-anchored smile dips below the ATM variance on the call
# side, and at one day total variance must stay positive and rising in T; the tests
# check that. Index options carry more put skew than single stocks: Bakshi,
# Kapadia & Madan (2003), Review of Financial Studies 16(1).
SMILES: dict[str, Smile] = {
    "SPY": Smile(rho=-0.95, b=0.0487, sigma=0.008),
    "QQQ": Smile(rho=-0.85, b=0.0645, sigma=0.016),
    "IWM": Smile(rho=-0.85, b=0.0619, sigma=0.016),
    "DIA": Smile(rho=-0.95, b=0.0461, sigma=0.008),
    "AAPL": Smile(rho=-0.50, b=0.0446, sigma=0.03),
    "MSFT": Smile(rho=-0.50, b=0.0375, sigma=0.03),
    "AMZN": Smile(rho=-0.45, b=0.0549, sigma=0.03),
    "META": Smile(rho=-0.45, b=0.0656, sigma=0.03),
    "GOOGL": Smile(rho=-0.45, b=0.0516, sigma=0.03),
    "NFLX": Smile(rho=-0.40, b=0.0724, sigma=0.03),
    "AVGO": Smile(rho=-0.40, b=0.0864, sigma=0.03),
    "JPM": Smile(rho=-0.55, b=0.0367, sigma=0.03),
    "BAC": Smile(rho=-0.55, b=0.0479, sigma=0.03),
    "XOM": Smile(rho=-0.50, b=0.0336, sigma=0.03),
    "UNH": Smile(rho=-0.45, b=0.0437, sigma=0.03),
    "NVDA": Smile(rho=-0.30, b=0.0589, sigma=0.05),
    "AMD": Smile(rho=-0.30, b=0.0589, sigma=0.05),
    "TSLA": Smile(rho=-0.25, b=0.0561, sigma=0.05),
    "COIN": Smile(rho=-0.22, b=0.0586, sigma=0.05),
    "PLTR": Smile(rho=-0.22, b=0.0591, sigma=0.05),
}

# Constant continuous dividend yield per name: approximate trailing yields,
# synthetic. Non-payers are 0.
DIVIDEND_YIELDS: dict[str, float] = {
    "SPY": 0.013,
    "QQQ": 0.006,
    "IWM": 0.012,
    "DIA": 0.017,
    "AAPL": 0.005,
    "MSFT": 0.008,
    "NVDA": 0.0003,
    "AMZN": 0.0,
    "TSLA": 0.0,
    "META": 0.0035,
    "GOOGL": 0.0045,
    "AMD": 0.0,
    "NFLX": 0.0,
    "AVGO": 0.013,
    "JPM": 0.021,
    "BAC": 0.023,
    "XOM": 0.033,
    "UNH": 0.015,
    "COIN": 0.0,
    "PLTR": 0.0,
}


def dividend_yield(name: str) -> float:
    """Constant continuous dividend yield q of underlying `name` (KeyError if unknown)."""
    return DIVIDEND_YIELDS[name]


def smile(name: str) -> Smile:
    """SVI smile shape of underlying `name` (KeyError if unknown)."""
    return SMILES[name]


def forward(
    spot: np.ndarray, t: np.ndarray, q: float, rate: float = RATE
) -> np.ndarray:
    """Forward price F = S * exp((r - q) * T)."""
    return spot * np.exp((rate - q) * t)


STRIKE_STEPS = (0.5, 1.0, 2.5, 5.0, 10.0, 25.0)

COLUMNS = (
    "trade_date",
    "ts",
    "underlying",
    "expiry",
    "strike",
    "put_call",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "underlying_price",
    "implied_vol",
    "is_synthetic",
)


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(key)))


def is_weekday(d: dt.date) -> bool:
    return d.weekday() < 5


def _third_friday(year: int, month: int) -> dt.date:
    first = dt.date(year, month, 1)
    first_friday = first + dt.timedelta(days=(4 - first.weekday()) % 7)
    return first_friday + dt.timedelta(days=14)


def expiries(trade_date: dt.date) -> list[dt.date]:
    """Next 4 weekly and next 4 monthly expiries after trade_date.

    Each is a Friday (a third Friday for the monthlies), or the trading day
    before it when that Friday is a market holiday, as the options exchanges do.
    An expiry that moves onto the trade date itself is not listed.
    """
    friday = trade_date + dt.timedelta(days=(4 - trade_date.weekday()) % 7)
    weekly: list[dt.date] = []
    while len(weekly) < 4:
        e = market_calendar.trading_day_on_or_before(friday)
        if e > trade_date:
            weekly.append(e)
        friday += dt.timedelta(weeks=1)
    monthly: list[dt.date] = []
    year, month = trade_date.year, trade_date.month
    while len(monthly) < 4:
        e = market_calendar.trading_day_on_or_before(_third_friday(year, month))
        if e > trade_date:
            monthly.append(e)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return sorted(set(weekly) | set(monthly))


def strike_step(spot: float) -> float:
    """Smallest round step that is at least 1% of spot, so 41 strikes span about +/-20%."""
    for step in STRIKE_STEPS:
        if step >= 0.01 * spot:
            return step
    return STRIKE_STEPS[-1]


def strikes(spot: float) -> np.ndarray:
    step = strike_step(spot)
    centre = round(spot / step) * step
    half = N_STRIKES // 2
    grid = centre + step * np.arange(-half, half + 1)
    return grid[grid > 0]


def snapshot_times(trade_date: dt.date) -> np.ndarray:
    """Minute snapshots 09:30-16:00 New York time, as UTC nanoseconds since 1970."""
    open_ny = dt.datetime.combine(trade_date, dt.time(9, 30), tzinfo=NEW_YORK)
    open_ns = int(open_ny.timestamp()) * 1_000_000_000
    return open_ns + np.arange(SNAPSHOT_MINUTES, dtype=np.int64) * 60_000_000_000


def _expiry_close_ns(expiry: dt.date) -> int:
    close = dt.datetime.combine(expiry, dt.time(16, 0), tzinfo=NEW_YORK)
    return int(close.timestamp()) * 1_000_000_000


def svi_total_variance(
    k: np.ndarray, t: np.ndarray, atm_var: float, shape: Smile
) -> np.ndarray:
    """Total implied variance w(k, T) for log-moneyness k = ln(K/F) and T in years.

    The wing bracket is taken relative to its value at k = 0, so w(0, T) =
    atm_var * T exactly: the ATM vol is atm_var's at every expiry.
    """
    km = k - shape.m
    return atm_var * t + shape.b * np.sqrt(t) * (
        shape.rho * km
        + np.sqrt(km * km + shape.sigma * shape.sigma)
        - smile_bracket_at_the_money(shape)
    )


def smile_bracket_at_the_money(shape: Smile) -> float:
    """The SVI bracket rho*(k-m) + sqrt((k-m)^2 + sigma^2) at k = 0."""
    return -shape.rho * shape.m + math.sqrt(shape.m**2 + shape.sigma**2)


_erfc = np.frompyfunc(math.erfc, 1, 1)


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * _erfc(-np.asarray(x, dtype=np.float64) / math.sqrt(2.0)).astype(
        np.float64
    )


def black_scholes(
    spot: np.ndarray,
    strike: np.ndarray,
    t: np.ndarray,
    vol: np.ndarray,
    is_call: np.ndarray,
    rate: float = RATE,
    q: float = 0.0,
) -> np.ndarray:
    """European option price, Black-Scholes-Merton with continuous dividend yield q."""
    sd = vol * np.sqrt(t)
    d1 = (np.log(spot / strike) + (rate - q + 0.5 * vol * vol) * t) / sd
    d2 = d1 - sd
    disc = strike * np.exp(-rate * t)
    carried = spot * np.exp(-q * t)
    call = carried * norm_cdf(d1) - disc * norm_cdf(d2)
    put = disc * norm_cdf(-d2) - carried * norm_cdf(-d1)
    return np.where(is_call, call, put)


# Penny Interval Program (options listing plan, Section 3.1; SEC Release
# 34-87681 and its approval 34-88532): QQQ, SPY and IWM options quote in $0.01
# at every price; other classes in $0.01 below $3.00 and $0.05 at $3.00 or
# higher.
PENNY_AT_EVERY_PRICE = frozenset({"SPY", "QQQ", "IWM"})
NICKEL_FROM = 3.0


def _tick(price: np.ndarray, name: str) -> np.ndarray:
    """Minimum quoting increment of underlying `name`'s options at each price:
    0.01 at every price for SPY, QQQ and IWM; for every other name 0.01 below
    $3.00 and 0.05 at $3.00 or higher."""
    if name in PENNY_AT_EVERY_PRICE:
        return np.full(np.shape(price), 0.01)
    return np.where(price >= NICKEL_FROM, 0.05, 0.01)


def quote(
    price: np.ndarray, otm_sd: np.ndarray, rng: np.random.Generator, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Bid and ask around a model price on `name`'s tick grid; never negative,
    bid <= ask.

    otm_sd is how far out of the money the option is, in standard deviations
    (0 when in the money); the spread widens with it.
    """
    noise = rng.uniform(0.8, 1.2, size=price.shape)
    half = np.maximum(0.01, price * (0.005 + 0.02 * np.minimum(otm_sd, 5.0)) * noise)
    raw_bid = np.maximum(price - half, 0.0)
    raw_ask = price + half
    bid_tick, ask_tick = _tick(raw_bid, name), _tick(raw_ask, name)
    # Rounding to 2 decimals after floor/ceil removes binary noise (0.30000000000000004).
    bid = np.round(np.floor(raw_bid / bid_tick) * bid_tick, 2)
    ask = np.round(np.ceil(raw_ask / ask_tick) * ask_tick, 2)
    return bid, ask


@dataclass(frozen=True)
class DayPrices:
    open: float
    close: float


def day_prices(trade_date: dt.date, index: int) -> DayPrices:
    """Open and close for underlying `index`, continuous across weekdays since EPOCH."""
    _, base, vol = UNDERLYINGS[index]
    daily_sd = vol / math.sqrt(TRADING_DAYS_PER_YEAR)
    log_open = math.log(base)
    d = EPOCH
    while d < trade_date:
        # Holidays take a step too: skipping them would reprice every stored day.
        if is_weekday(d):
            log_open += _daily_return(d, index, daily_sd)
        d += dt.timedelta(days=1)
    return DayPrices(
        open=math.exp(log_open),
        close=math.exp(log_open + _daily_return(trade_date, index, daily_sd)),
    )


def _daily_return(d: dt.date, index: int, daily_sd: float) -> float:
    z = _rng(d.toordinal(), index, 0).standard_normal()
    return -0.5 * daily_sd * daily_sd + daily_sd * z


def price_path(trade_date: dt.date, index: int) -> np.ndarray:
    """Underlying price at each snapshot: GBM from the open, pinned to the close."""
    p = day_prices(trade_date, index)
    n = SNAPSHOT_MINUTES
    z = _rng(trade_date.toordinal(), index, 1).standard_normal(n - 1)
    w = np.concatenate([[0.0], np.cumsum(z)])  # random walk, w[0] = 0
    frac = np.arange(n) / (n - 1)
    bridge = w - frac * w[-1]  # starts and ends at 0
    _, _, vol = UNDERLYINGS[index]
    minute_sd = vol / math.sqrt(TRADING_DAYS_PER_YEAR * (n - 1))
    log_path = math.log(p.open) + frac * math.log(p.close / p.open) + minute_sd * bridge
    return np.exp(log_path)


def _atm_var(trade_date: dt.date, index: int) -> float:
    """ATM variance level for the day: the name's vol, nudged per day."""
    _, _, vol = UNDERLYINGS[index]
    level = vol * math.exp(
        0.1 * _rng(trade_date.toordinal(), index, 2).standard_normal()
    )
    return level * level


def generate_underlying(trade_date: dt.date, index: int) -> dict[str, np.ndarray]:
    """All quotes for one underlying on one day, as columns (see COLUMNS)."""
    if not is_weekday(trade_date):
        raise ValueError(f"{trade_date} is not a weekday")
    if not market_calendar.is_trading_day(trade_date):
        raise ValueError(f"{trade_date} is a market holiday: the market is closed")
    name = UNDERLYINGS[index][0]
    q = dividend_yield(name)
    shape = smile(name)
    rng = _rng(trade_date.toordinal(), index, 3)
    spots = price_path(trade_date, index)
    times = snapshot_times(trade_date)
    exps = expiries(trade_date)
    ks = strikes(float(spots[0]))
    atm_var = _atm_var(trade_date, index)

    # Grid in the table's sort order: expiry, strike, put_call, ts.
    e_idx, k_idx, cp_idx, t_idx = np.meshgrid(
        np.arange(len(exps)),
        np.arange(len(ks)),
        np.arange(2),
        np.arange(len(times)),
        indexing="ij",
    )
    e_idx, k_idx, cp_idx, t_idx = (a.ravel() for a in (e_idx, k_idx, cp_idx, t_idx))
    n = e_idx.size

    exp_close_ns = np.array([_expiry_close_ns(e) for e in exps], dtype=np.int64)
    ts = times[t_idx]
    t = (exp_close_ns[e_idx] - ts) / 1e9 / YEAR_SECONDS
    spot = spots[t_idx]
    strike = ks[k_idx]
    is_call = cp_idx == 0

    k = np.log(strike / forward(spot, t, q))  # also the out-of-the-money distance below
    w = svi_total_variance(k, t, atm_var, shape)
    vol = np.sqrt(w / t)
    price = black_scholes(spot, strike, t, vol, is_call, q=q)

    sd = np.sqrt(w)
    otm_sd = np.where(is_call, np.maximum(k, 0.0), np.maximum(-k, 0.0)) / sd
    bid, ask = quote(price, otm_sd, rng, name)

    return {
        "trade_date": np.full(n, trade_date, dtype="datetime64[D]"),
        "ts": ts,
        "underlying": np.full(n, name, dtype=object),
        "expiry": np.array(exps, dtype="datetime64[D]")[e_idx],
        "strike": strike,
        "put_call": np.where(is_call, "C", "P").astype(object),
        "bid": bid,
        "ask": ask,
        "bid_size": rng.integers(1, 500, size=n, dtype=np.uint32),
        "ask_size": rng.integers(1, 500, size=n, dtype=np.uint32),
        "underlying_price": np.round(spot, 2),
        "implied_vol": vol.astype(np.float32),
        "is_synthetic": np.ones(n, dtype=np.uint8),
    }


def generate_day(trade_date: dt.date) -> Iterator[dict[str, np.ndarray]]:
    """One batch of columns per underlying, so a day never sits in memory whole."""
    for index in range(len(UNDERLYINGS)):
        yield generate_underlying(trade_date, index)
