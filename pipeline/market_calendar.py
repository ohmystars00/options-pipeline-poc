"""NYSE full-day closures, worked out from the exchange's standing rules.

Standard library only. The rules are the ones in force since Juneteenth was
added in 2022 (NYSE Rule 7.2 and https://www.nyse.com/trade/hours-calendars):

- New Year's Day (1 Jan), Juneteenth (19 Jun), Independence Day (4 Jul) and
  Christmas (25 Dec): a Saturday one closes the Friday before, a Sunday one the
  Monday after. Except New Year's Day on a Saturday, which closes nothing: the
  Friday before is the last trading day of the old year, and the exchange stays
  open then (2022, 2028).
- Martin Luther King Jr. Day (3rd Monday of January), Washington's Birthday
  (3rd Monday of February), Memorial Day (last Monday of May), Labor Day (1st
  Monday of September), Thanksgiving (4th Thursday of November).
- Good Friday: two days before Gregorian Easter Sunday.

Early closes (1 p.m. on some days next to holidays) are not modelled here.
"""

import datetime as dt

MONDAY, THURSDAY, SATURDAY, SUNDAY = 0, 3, 5, 6

# Closures the exchange decides at short notice and no rule predicts (a national
# day of mourning, a storm), from the first partition day (2026-01-01) on. Add the
# day here when the exchange announces it. Earlier ones (2025-01-09, for
# President Carter) are left out: no partition covers them.
UNSCHEDULED_CLOSURES: frozenset[dt.date] = frozenset()


def easter(year: int) -> dt.date:
    """Gregorian Easter Sunday: Knuth's algorithm E (TAOCP vol. 1, 1.3.2)."""
    golden = year % 19 + 1
    century = year // 100 + 1
    skipped_leap = 3 * century // 4 - 12
    moon_fix = (8 * century + 5) // 25 - 5
    sunday = 5 * year // 4 - skipped_leap - 10
    epact = (11 * golden + 20 + moon_fix - skipped_leap) % 30
    if (epact == 25 and golden > 11) or epact == 24:
        epact += 1
    full_moon = 44 - epact
    if full_moon < 21:
        full_moon += 30
    n = full_moon + 7 - (sunday + full_moon) % 7
    return dt.date(year, 4, n - 31) if n > 31 else dt.date(year, 3, n)


def _nth(year: int, month: int, weekday: int, n: int) -> dt.date:
    """The n-th `weekday` of the month, counting from 1."""
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last(year: int, month: int, weekday: int) -> dt.date:
    """The last `weekday` of the month."""
    following = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    end = following - dt.timedelta(days=1)
    return end - dt.timedelta(days=(end.weekday() - weekday) % 7)


def _weekday_observed(day: dt.date) -> dt.date:
    """Saturday moves to the Friday before, Sunday to the Monday after."""
    if day.weekday() == SATURDAY:
        return day - dt.timedelta(days=1)
    if day.weekday() == SUNDAY:
        return day + dt.timedelta(days=1)
    return day


def market_holidays(year: int) -> set[dt.date]:
    """Every weekday of `year` the exchange is closed for the whole day."""
    closed = {
        _nth(year, 1, MONDAY, 3),  # Martin Luther King Jr. Day
        _nth(year, 2, MONDAY, 3),  # Washington's Birthday
        easter(year) - dt.timedelta(days=2),  # Good Friday
        _last(year, 5, MONDAY),  # Memorial Day
        _weekday_observed(dt.date(year, 6, 19)),  # Juneteenth
        _weekday_observed(dt.date(year, 7, 4)),  # Independence Day
        _nth(year, 9, MONDAY, 1),  # Labor Day
        _nth(year, 11, THURSDAY, 4),  # Thanksgiving
        _weekday_observed(dt.date(year, 12, 25)),  # Christmas
    }
    new_year = dt.date(year, 1, 1)
    if new_year.weekday() != SATURDAY:
        closed.add(_weekday_observed(new_year))
    closed |= {d for d in UNSCHEDULED_CLOSURES if d.year == year}
    return closed


def is_trading_day(day: dt.date) -> bool:
    """A weekday the exchange is open."""
    return day.weekday() < SATURDAY and day not in market_holidays(day.year)


def holidays_between(first: dt.date, last: dt.date) -> list[dt.date]:
    """The market holidays from `first` to `last`, both included, in order."""
    return sorted(
        d
        for year in range(first.year, last.year + 1)
        for d in market_holidays(year)
        if first <= d <= last
    )


def trading_day_on_or_before(day: dt.date) -> dt.date:
    """`day` if the exchange is open then, otherwise the last trading day before it."""
    while not is_trading_day(day):
        day -= dt.timedelta(days=1)
    return day
