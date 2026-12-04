"""Market holidays: the NYSE calendar and what the generator does with it. No Docker."""

import datetime as dt
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import generator as g
from pipeline import market_calendar as mc

# NYSE "Holidays & Trading Hours" (nyse.com/trade/hours-calendars), 2026-2028.
# 2028 has no New Year closure: 1 January 2028 is a Saturday.
NYSE_PUBLISHED = {
    2026: "01-01 01-19 02-16 04-03 05-25 06-19 07-03 09-07 11-26 12-25",
    2027: "01-01 01-18 02-15 03-26 05-31 06-18 07-05 09-06 11-25 12-24",
    2028: "01-17 02-21 04-14 05-29 06-19 07-04 09-04 11-23 12-25",
}

THANKSGIVING = dt.date(2026, 11, 26)


def _published(year):
    return {
        dt.date.fromisoformat(f"{year}-{md}") for md in NYSE_PUBLISHED[year].split()
    }


@pytest.mark.parametrize("year", sorted(NYSE_PUBLISHED))
def test_holidays_equal_nyse_published_closures(year):
    assert mc.market_holidays(year) == _published(year)


def test_trading_days_around_thanksgiving():
    assert not mc.is_trading_day(THANKSGIVING)
    assert mc.is_trading_day(dt.date(2026, 11, 25))
    assert mc.is_trading_day(dt.date(2026, 11, 27))
    assert not mc.is_trading_day(dt.date(2026, 11, 28))  # Saturday
    assert not mc.is_trading_day(dt.date(2026, 11, 29))  # Sunday


def test_holidays_between_spans_years_and_includes_both_ends():
    got = mc.holidays_between(dt.date(2026, 12, 25), dt.date(2027, 1, 18))
    assert got == [dt.date(2026, 12, 25), dt.date(2027, 1, 1), dt.date(2027, 1, 18)]


# Easter Sundays from published tables, including the earliest (22 March 2285)
# and latest (25 April 2038) and the epact corner cases of 1954 and 1981.
KNOWN_EASTERS = [
    "1818-03-22", "1886-04-25", "1943-04-25", "1954-04-18", "1981-04-19",
    "2000-04-23", "2008-03-23", "2011-04-24", "2016-03-27", "2019-04-21",
    "2024-03-31", "2025-04-20", "2026-04-05", "2027-03-28", "2028-04-16",
    "2029-04-01", "2030-04-21", "2038-04-25", "2049-04-18", "2285-03-22",
]  # fmt: skip


def test_easter_matches_published_dates():
    for s in KNOWN_EASTERS:
        d = dt.date.fromisoformat(s)
        assert mc.easter(d.year) == d, s


def _anonymous_gregorian_easter(year):
    """A second, unrelated method (Meeus/Jones/Butcher) to check the module's against."""
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * (b % 4) + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def test_easter_agrees_with_a_second_method_for_every_gregorian_year():
    for year in range(1583, 4100):
        assert mc.easter(year) == _anonymous_gregorian_easter(year), year


def test_holiday_rules_hold_for_every_year_to_2200():
    # What must hold whatever the year, checked against the calendar itself
    # rather than the module's own arithmetic.
    for year in range(2022, 2201):
        days = mc.market_holidays(year)
        new_year_saturday = dt.date(year, 1, 1).weekday() == 5
        assert len(days) == (9 if new_year_saturday else 10), year
        assert all(d.weekday() < 5 and d.year == year for d in days), year
        if new_year_saturday:
            # Neither the Friday before (last year) nor the Monday after closes.
            assert dt.date(year, 1, 3) not in days
            assert dt.date(year - 1, 12, 31) not in mc.market_holidays(year - 1)
        by_month = {}
        for d in days:
            by_month.setdefault(d.month, []).append(d)
        jan = sorted(by_month[1])
        mlk = jan[-1]
        assert mlk.weekday() == 0 and 15 <= mlk.day <= 21, year
        (feb,) = by_month[2]
        assert feb.weekday() == 0 and 15 <= feb.day <= 21, year
        good_friday = next(d for d in days if d.month in (3, 4))
        assert good_friday.weekday() == 4, year
        assert dt.date(year, 3, 20) <= good_friday <= dt.date(year, 4, 23), year
        (memorial,) = by_month[5]
        assert memorial.weekday() == 0 and memorial.day >= 25, year
        assert min(by_month[6]) - dt.date(year, 6, 19) in _OBSERVED_SHIFTS
        assert min(by_month[7]) - dt.date(year, 7, 4) in _OBSERVED_SHIFTS
        (labor,) = by_month[9]
        assert labor.weekday() == 0 and labor.day <= 7, year
        (thanks,) = by_month[11]
        assert thanks.weekday() == 3 and 22 <= thanks.day <= 28, year
        (xmas,) = by_month[12]
        assert xmas - dt.date(year, 12, 25) in _OBSERVED_SHIFTS


_OBSERVED_SHIFTS = {dt.timedelta(days=n) for n in (-1, 0, 1)}


def test_trading_day_on_or_before_is_the_nearest_open_day():
    rnd = random.Random(11)
    days = [
        dt.date(2026, 1, 1) + dt.timedelta(days=rnd.randrange(3650)) for _ in range(400)
    ]
    days += [
        THANKSGIVING,
        dt.date(2026, 12, 25),
        dt.date(2028, 1, 1),
        dt.date(2027, 1, 3),
    ]
    for d in days:
        got = mc.trading_day_on_or_before(d)
        assert got <= d and mc.is_trading_day(got), d
        between = [got + dt.timedelta(days=i) for i in range(1, (d - got).days + 1)]
        assert not any(mc.is_trading_day(x) for x in between), d
    assert mc.trading_day_on_or_before(dt.date(2026, 12, 25)) == dt.date(2026, 12, 24)
    assert mc.trading_day_on_or_before(dt.date(2027, 1, 3)) == dt.date(2026, 12, 31)


def test_generator_refuses_a_market_holiday():
    with pytest.raises(ValueError, match="2026-11-26"):
        g.generate_underlying(THANKSGIVING, 0)
    with pytest.raises(ValueError, match="2026-11-26"):
        next(g.generate_day(THANKSGIVING))


def test_generator_still_makes_the_days_around_thanksgiving():
    for d in (dt.date(2026, 11, 25), dt.date(2026, 11, 27)):
        assert len(g.generate_underlying(d, 0)["ts"]) > 0


def test_monthly_expiry_on_juneteenth_moves_to_thursday():
    # June 2026's third Friday is Juneteenth.
    ex = g.expiries(dt.date(2026, 6, 1))
    assert dt.date(2026, 6, 18) in ex
    assert dt.date(2026, 6, 19) not in ex


def test_weekly_expiry_on_christmas_moves_to_thursday():
    ex = g.expiries(dt.date(2026, 12, 21))
    assert ex[:4] == [
        dt.date(2026, 12, 24),
        dt.date(2026, 12, 31),
        dt.date(2027, 1, 8),
        dt.date(2027, 1, 15),
    ]
    assert dt.date(2026, 12, 25) not in ex


def test_an_expiry_moved_onto_the_trade_date_is_not_listed():
    # On Thursday 2026-12-24 the Christmas-week weekly expires that same day, so
    # the next four weeklies are the ones after it; same for June's monthly.
    ex = g.expiries(dt.date(2026, 12, 24))
    assert min(ex) == dt.date(2026, 12, 31)
    ex = g.expiries(dt.date(2026, 6, 18))
    assert min(ex) == dt.date(2026, 6, 26)
    assert dt.date(2026, 7, 17) in ex  # the next monthly


def test_every_expiry_is_a_trading_day_after_the_trade_date():
    d = dt.date(2026, 1, 1)
    while d < dt.date(2029, 1, 1):
        if mc.is_trading_day(d):
            ex = g.expiries(d)
            assert all(e > d and mc.is_trading_day(e) for e in ex), d
            # A moved expiry is the trading day before its Friday, never earlier
            # in the week than it has to be.
            for e in ex:
                friday = e + dt.timedelta(days=(4 - e.weekday()) % 7)
                assert e == mc.trading_day_on_or_before(friday), (d, e)
        d += dt.timedelta(days=1)


def test_an_unscheduled_closure_is_a_holiday(monkeypatch):
    day = dt.date(2027, 3, 3)
    monkeypatch.setattr(mc, "UNSCHEDULED_CLOSURES", frozenset({day}))
    assert day in mc.market_holidays(2027)
    assert not mc.is_trading_day(day)
    assert mc.market_holidays(2026) == _published(2026)


def test_no_unscheduled_closure_is_on_a_weekend():
    assert all(d.weekday() < 5 for d in mc.UNSCHEDULED_CLOSURES)
