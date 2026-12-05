"""Check what this project claims about the data it serves. No Dagster here.

Each claim is a plain function that reads the live table (read-only) and returns
a Result: PASS or FAIL with a one-line detail, or SKIP when it cannot be checked
where it runs. definitions.py wraps the same functions as Dagster asset checks on
stored_option_quotes; `python -m pipeline.verify` prints them, one line per claim.

Every query here is a SELECT. Nothing inserts, alters, drops, launches runs or
switches schedules or sensors.
"""

import datetime as dt
import os
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

from pipeline import market_calendar, publish, schema

NEW_YORK = ZoneInfo("America/New_York")

# A day older than this many days (by the New York calendar date) must be on the
# cold disk; the rest on hot. Same cutoff as the owner's storage example.
HOT_DAYS = 7
HOT_DISK, COLD_DISK = "hot", "cold"

# Before this New York time the 00:05 load of the newest trading day may still be
# running, so the trading day before it also counts as current.
LOAD_GRACE_UNTIL = dt.time(1, 0)

# The schedule and sensor that must be switched on, by their Dagster names.
SWITCHES = ("load_each_trading_day", "alert_on_failed_load")

# At most this many days are named in one detail line; the rest are counted.
MAX_NAMED = 5

C1 = "every_day_has_a_million_synthetic_quotes"
C2 = "every_day_is_a_trading_day"
C3 = "no_quote_stored_twice"
C4 = "storage_matches_age"
C5 = "every_day_passes_the_load_checks"
C6 = "latest_trading_day_is_loaded"
C7 = "nightly_load_and_alerts_switched_on"

CLAIMS = (C1, C2, C3, C4, C5, C6, C7)

# Metadata key holding why a claim could not be checked: for whoever debugs it,
# never part of the detail line the owner reads.
WHY_NOT_CHECKED = "why_not_checked"

# Every word the owner reads, in one place. "title" is the claim; "description"
# says the rule (it may name tables and columns); the other entries are the
# detail lines, filled in with str.format.
TEXT = {
    "no_days": "No days are loaded",
    "could_not_check": "Could not be checked: {error}",
    "and_more": "and {n} more",
    "skip_outside_dagster": (
        "Only checked inside the Dagster container "
        "(docker compose exec dagster python -m pipeline.verify)."
    ),
    "disks": {HOT_DISK: "the SSD", COLD_DISK: "the hard drive"},
    "switches": {
        "load_each_trading_day": "the nightly load",
        "alert_on_failed_load": "the failed-load alert",
    },
    C1: {
        "title": "Every loaded day has at least 1,000,000 quotes, all synthetic",
        "description": (
            f"Each trade_date in {schema.TABLE} holds at least "
            f"{publish.MIN_ROWS_PER_DAY:,} rows, and every row has is_synthetic = 1."
        ),
        "pass": "{days} days. The smallest has {smallest:,} quotes, all synthetic",
        "pass_one": "1 day. The smallest has {smallest:,} quotes, all synthetic",
        "fail": "{items}",
        "short": "{day} has only {rows:,} quotes",
        "short_one": "{day} has only 1 quote",
        "real": "{day} has {count:,} quotes not marked synthetic",
        "real_one": "{day} has 1 quote not marked synthetic",
    },
    C2: {
        "title": "Every loaded day is a day the stock market was open",
        "description": (
            f"Every trade_date in {schema.TABLE} is an NYSE trading day: "
            "no weekends and no market holidays (pipeline/market_calendar.py)."
        ),
        "pass": "{days} days, all trading days",
        "pass_one": "1 day, a trading day",
        "fail": "Loaded on days the market was closed: {items}",
        "weekend": "{day} ({weekday})",
        "holiday": "{day} (market holiday)",
    },
    C3: {
        "title": "No quote is stored twice",
        "description": (
            "For each trade_date, count() equals the number of distinct quote keys "
            "(snapshot time, underlying, expiry, strike, call/put)."
        ),
        "pass": "{days} days, {rows:,} quotes, each stored once",
        "pass_one": "1 day, {rows:,} quotes, each stored once",
        "fail": "Quotes stored more than once: {items}",
        "item": "{day} has {extra:,} extra copies",
        "item_one": "{day} has 1 extra copy",
    },
    C4: {
        "title": "Days older than a week are on the hard drive, newer days on the SSD",
        "description": (
            f"Each day's active parts (system.parts) sit entirely on disk "
            f"'{COLD_DISK}' when the day is more than {HOT_DAYS} days before today "
            f"(New York date). Otherwise they sit entirely on disk '{HOT_DISK}'."
        ),
        "pass": "{cold} days on the hard drive, {hot} on the SSD",
        "pass_one": "1 day on the hard drive, {hot} on the SSD",
        "fail": "On the wrong drive: {items}",
        "item": "{day} is on {on}, should be on {want}",
    },
    C5: {
        "title": "Every stored day passes the checks a day must pass to be loaded",
        "description": (
            "Each stored day, read from the live table, passes every quality check "
            "of the load (pipeline/publish.py). This includes the size check "
            f"against the {publish.RECENT_DAYS} days stored before it."
        ),
        "pass": "{days} days pass all {checks} load checks",
        "pass_one": "1 day passes all {checks} load checks",
        "fail": "Failing load checks: {items}",
        "item": "{day} fails: {checks}",
    },
    C6: {
        "title": "The latest trading day is loaded",
        "description": (
            "The last trading day before today (New York) is in the table. Before "
            "1 a.m. New York, the trading day before that also counts, because the "
            "00:05 load may still be running."
        ),
        "pass": "{day} is loaded",
        "pass_loading": "{previous} is loaded. {day} may still be loading",
        "fail": "{day} is not loaded. The newest loaded day is {newest}",
    },
    C7: {
        "title": "The nightly load and the failed-load alert are switched on",
        "description": (
            "The Dagster schedule load_each_trading_day and the sensor "
            "alert_on_failed_load are running (read from the Dagster instance)."
        ),
        "pass": "Both are switched on",
        "fail": "Switched off: {items}",
    },
}


@dataclass(frozen=True)
class Result:
    claim: str  # one of CLAIMS
    status: str  # "PASS", "FAIL" or "SKIP"
    detail: str
    metadata: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    @property
    def title(self) -> str:
        return TEXT[self.claim]["title"]

    def line(self) -> str:
        return f"{self.status}  {self.title}  — {self.detail}"


def _text(claim: str, key: str, **values) -> str:
    return TEXT[claim][key].format(**values)


def _ok(claim, key="pass", metadata=None, **values) -> Result:
    return Result(claim, "PASS", _text(claim, key, **values), metadata or {})


def _fail(claim, key="fail", metadata=None, **values) -> Result:
    return Result(claim, "FAIL", _text(claim, key, **values), metadata or {})


def _pass_key(days: int) -> str:
    """The pass line for a count of days: "pass_one" reads "1 day"."""
    return "pass_one" if days == 1 else "pass"


def _no_days(claim: str) -> Result:
    return Result(claim, "FAIL", TEXT["no_days"], {"days": 0})


def _listed(items: list[str]) -> str:
    shown = items[:MAX_NAMED]
    if len(items) > MAX_NAMED:
        shown.append(TEXT["and_more"].format(n=len(items) - MAX_NAMED))
    return "; ".join(shown)


def _split(table: str) -> tuple[str, str]:
    database, name = table.split(".", 1)
    return database, name


# ---- C1 ---------------------------------------------------------------------


def check_quote_counts(client, table: str = schema.TABLE) -> Result:
    rows = client.query(
        f"SELECT trade_date, count(), countIf(is_synthetic != 1) FROM {table} "
        "GROUP BY trade_date ORDER BY trade_date"
    ).result_rows
    if not rows:
        return _no_days(C1)
    items = []
    for day, n, real in rows:
        if n < publish.MIN_ROWS_PER_DAY:
            items.append(_text(C1, "short_one" if n == 1 else "short", day=day, rows=n))
        if real:
            items.append(
                _text(C1, "real_one" if real == 1 else "real", day=day, count=real)
            )
    meta = {"days": len(rows), "smallest_day_quotes": min(r[1] for r in rows)}
    if items:
        return _fail(C1, metadata=meta, items=_listed(items))
    return _ok(
        C1,
        _pass_key(len(rows)),
        metadata=meta,
        days=len(rows),
        smallest=min(r[1] for r in rows),
    )


# ---- C2 ---------------------------------------------------------------------


def trading_day_verdict(days: Iterable[dt.date]) -> Result:
    days = sorted(days)
    if not days:
        return _no_days(C2)
    items = []
    for d in days:
        if market_calendar.is_trading_day(d):
            continue
        if d.weekday() >= market_calendar.SATURDAY:
            items.append(_text(C2, "weekend", day=d, weekday=f"{d:%A}"))
        else:
            items.append(_text(C2, "holiday", day=d))
    meta = {"days": len(days), "closed_days": len(items)}
    if items:
        return _fail(C2, metadata=meta, items=_listed(items))
    return _ok(C2, _pass_key(len(days)), metadata=meta, days=len(days))


def check_trading_days(client, table: str = schema.TABLE) -> Result:
    rows = client.query(
        f"SELECT trade_date FROM {table} GROUP BY trade_date"
    ).result_rows
    return trading_day_verdict(r[0] for r in rows)


# ---- C3 ---------------------------------------------------------------------

# What identifies one quote: the day (the partition) and the table's sort key.
# The load's no_quote_staged_twice check uses the same key.
QUOTE_KEY = publish.QUOTE_KEY


def check_no_duplicates(client, table: str = schema.TABLE) -> Result:
    rows = client.query(
        f"SELECT trade_date, count(), uniqExact({', '.join(QUOTE_KEY)}) "
        f"FROM {table} GROUP BY trade_date ORDER BY trade_date"
    ).result_rows
    if not rows:
        return _no_days(C3)
    items = [
        _text(
            C3, "item_one" if n - distinct == 1 else "item", day=day, extra=n - distinct
        )
        for day, n, distinct in rows
        if n != distinct
    ]
    total = sum(r[1] for r in rows)
    meta = {"days": len(rows), "quotes": total, "days_with_copies": len(items)}
    if items:
        return _fail(C3, metadata=meta, items=_listed(items))
    return _ok(C3, _pass_key(len(rows)), metadata=meta, days=len(rows), rows=total)


# ---- C4 ---------------------------------------------------------------------


def storage_verdict(disks_by_day: Mapping[dt.date, Iterable[str]], today: dt.date):
    """Each day's active parts must all be on one disk: cold when the day is
    more than HOT_DAYS days before `today`, hot otherwise."""
    if not disks_by_day:
        return _no_days(C4)
    cutoff = today - dt.timedelta(days=HOT_DAYS)
    names = TEXT["disks"]
    items, hot, cold = [], 0, 0
    for day in sorted(disks_by_day):
        on = sorted(set(disks_by_day[day]))
        want = COLD_DISK if day < cutoff else HOT_DISK
        if on == [want]:
            hot += want == HOT_DISK
            cold += want == COLD_DISK
            continue
        items.append(
            _text(
                C4,
                "item",
                day=day,
                on=" and ".join(names.get(d, d) for d in on),
                want=names[want],
            )
        )
    meta = {"days_on_hdd": cold, "days_on_ssd": hot, "days_misplaced": len(items)}
    if items:
        return _fail(C4, metadata=meta, items=_listed(items))
    # Only the hard-drive count names "days"; "1 on the SSD" already reads right.
    return _ok(C4, _pass_key(cold), metadata=meta, cold=cold, hot=hot)


def check_storage(client, today: dt.date, table: str = schema.TABLE) -> Result:
    database, name = _split(table)
    rows = client.query(
        "SELECT partition, groupUniqArray(disk_name) FROM system.parts "
        "WHERE database = %(db)s AND table = %(t)s AND active GROUP BY partition",
        parameters={"db": database, "t": name},
    ).result_rows
    return storage_verdict(
        {dt.date.fromisoformat(p.strip("'")): disks for p, disks in rows}, today
    )


# ---- C5 ---------------------------------------------------------------------


def _one_day(table: str, day: dt.date) -> str:
    """The live table restricted to one day, in place of a staging table."""
    return f"(SELECT * FROM {table} WHERE trade_date = '{day.isoformat()}')"


def check_load_checks(client, table: str = schema.TABLE) -> Result:
    """The publish gate's own SQL and decisions (publish.measure_day), run on each
    stored day. The size check compares with the RECENT_DAYS days stored before
    the day, which is what it compared with at load time when days were loaded in
    order. One pass of the gate's three queries per day."""
    days = [
        r[0]
        for r in client.query(
            f"SELECT trade_date FROM {table} GROUP BY trade_date ORDER BY trade_date"
        ).result_rows
    ]
    if not days:
        return _no_days(C5)
    items, count = [], 0
    for day in days:
        stats = publish.measure_day(client, day, _one_day(table, day), live=table)
        count = len(stats.checks)
        failed = [c.name.replace("_", " ") for c in stats.checks if not c.passed]
        if failed:
            items.append(_text(C5, "item", day=day, checks=", ".join(failed)))
    meta = {"days": len(days), "days_failing": len(items)}
    if items:
        return _fail(C5, metadata=meta, items=_listed(items))
    return _ok(C5, _pass_key(len(days)), metadata=meta, days=len(days), checks=count)


# ---- C6 ---------------------------------------------------------------------


def expected_days(now: dt.datetime) -> tuple[dt.date, dt.date | None]:
    """The trading day that must be loaded at `now`, and the one before it when
    that still counts (before LOAD_GRACE_UNTIL New York time), else None."""
    local = now.astimezone(NEW_YORK)
    latest = market_calendar.trading_day_on_or_before(
        local.date() - dt.timedelta(days=1)
    )
    if local.time() >= LOAD_GRACE_UNTIL:
        return latest, None
    return latest, market_calendar.trading_day_on_or_before(
        latest - dt.timedelta(days=1)
    )


def latest_day_verdict(loaded: Iterable[dt.date], now: dt.datetime) -> Result:
    loaded = set(loaded)
    if not loaded:
        return _no_days(C6)
    latest, previous = expected_days(now)
    meta = {
        "expected_day": latest.isoformat(),
        "newest_loaded": max(loaded).isoformat(),
    }
    if latest in loaded:
        return _ok(C6, metadata=meta, day=latest)
    if previous is not None and previous in loaded:
        return _ok(C6, "pass_loading", metadata=meta, day=latest, previous=previous)
    return _fail(C6, metadata=meta, day=latest, newest=max(loaded))


def check_latest_day(client, now: dt.datetime, table: str = schema.TABLE) -> Result:
    latest, previous = expected_days(now)
    since = previous or latest
    count, newest, recent = client.query(
        f"SELECT count(), max(trade_date), groupUniqArrayIf(trade_date, "
        f"trade_date >= %(since)s) FROM {table}",
        parameters={"since": since},
    ).result_rows[0]
    if not count:
        return _no_days(C6)
    return latest_day_verdict({newest, *recent}, now)


# ---- C7 ---------------------------------------------------------------------

# Dagster's instigator statuses, as their string values. DECLARED_IN_CODE means
# "follow the default in the code" (Dagster's RemoteSchedule/RemoteSensor
# get_current_instigator_state reads it that way).
RUNNING, DECLARED_IN_CODE = "RUNNING", "DECLARED_IN_CODE"


class SwitchesUnknown(Exception):
    """The schedule and sensor states cannot be read where this runs; the
    message says why. Their claim is then SKIP, never PASS."""


def is_switched_on(default_running: bool, stored: Iterable[str]) -> bool:
    """Whether a schedule or sensor runs, the way Dagster decides it: with no
    stored state it follows its default; a stored state wins otherwise, and a
    stored DECLARED_IN_CODE counts only while the default is to run."""
    stored = list(stored)
    if not stored:
        return default_running
    on = {RUNNING, DECLARED_IN_CODE} if default_running else {RUNNING}
    return all(s in on for s in stored)


def switches_verdict(states: Mapping[str, bool] | None, reason: str = "") -> Result:
    """`states` maps each of SWITCHES to whether it is on; None means the Dagster
    instance could not be read here, and `reason` says why."""
    if states is None:
        return Result(
            C7,
            "SKIP",
            TEXT["skip_outside_dagster"],
            {WHY_NOT_CHECKED: reason} if reason else {},
        )
    names = TEXT["switches"]
    off = [n for n in SWITCHES if not states.get(n, False)]
    meta = {n: "on" if states.get(n, False) else "off" for n in SWITCHES}
    if off:
        return _fail(C7, metadata=meta, items=", ".join(names[n] for n in off))
    return _ok(C7, metadata=meta)


# ---- all of them ------------------------------------------------------------


def _switches_claim(switches, reason: str) -> Result:
    if switches is None:
        return switches_verdict(None, reason)
    try:
        return switches_verdict(switches())
    except SwitchesUnknown as why:
        return switches_verdict(None, str(why))


def run_claims(
    connect: Callable,
    now: dt.datetime | None = None,
    switches: Callable[[], Mapping[str, bool]] | None = None,
    switches_reason: str = "",
    claims: Iterable[str] = CLAIMS,
    table: str = schema.TABLE,
    log: Callable[[str], None] | None = None,
) -> list[Result]:
    """Run the named claims in CLAIMS order. `connect()` returns a ClickHouse
    client; it is called once, when the first claim needs it. A claim that raises
    (ClickHouse unreachable included) is a FAIL whose detail names the error; the
    traceback goes to `log`."""
    now = now or dt.datetime.now(NEW_YORK)
    wanted = set(claims)
    clients = []

    class _Lazy:
        def __getattr__(self, name):
            if not clients:
                clients.append(connect())
            return getattr(clients[0], name)

    client = _Lazy()
    runners = {
        C1: lambda: check_quote_counts(client, table),
        C2: lambda: check_trading_days(client, table),
        C3: lambda: check_no_duplicates(client, table),
        C4: lambda: check_storage(client, now.astimezone(NEW_YORK).date(), table),
        C5: lambda: check_load_checks(client, table),
        C6: lambda: check_latest_day(client, now, table),
        C7: lambda: _switches_claim(switches, switches_reason),
    }
    results = []
    for claim in CLAIMS:
        if claim not in wanted:
            continue
        try:
            results.append(runners[claim]())
        except Exception as ex:  # noqa: BLE001 - one broken claim must not hide the rest
            if log:
                log(traceback.format_exc())
            error = " ".join(f"{type(ex).__name__}: {ex}".split())[:300]
            results.append(
                Result(claim, "FAIL", TEXT["could_not_check"].format(error=error))
            )
    return results


# ---- the command ------------------------------------------------------------

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")


def _settings() -> dict:
    """ClickHouse login: the environment inside the container; on the host,
    localhost:8123 and the user and password in .env (as the tests read it)."""
    if os.environ.get("CLICKHOUSE_HOST"):
        env = os.environ
        host, port = env["CLICKHOUSE_HOST"], int(env.get("CLICKHOUSE_PORT", "8123"))
    else:
        env = {}
        with open(ENV_PATH) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip().strip("\"'")
        host, port = "localhost", 8123
    return {
        "host": host,
        "port": port,
        "username": env["CLICKHOUSE_USER"],
        "password": env["CLICKHOUSE_PASSWORD"],
    }


def _instance_switches():
    """(read the switches, None) inside the Dagster container, or
    (None, why not) where there is no Dagster instance to read."""
    if not os.environ.get("DAGSTER_HOME"):
        return None, "no Dagster instance here (DAGSTER_HOME is not set)"
    try:
        from pipeline import definitions  # needs dagster: the container has it
    except ImportError as ex:
        return None, f"Dagster is not installed here ({ex.name})"
    return definitions.read_switches, None


def main() -> int:
    import clickhouse_connect

    switches, reason = _instance_switches()
    results = run_claims(
        lambda: clickhouse_connect.get_client(**_settings(), send_receive_timeout=600),
        switches=switches,
        switches_reason=reason or "",
        log=lambda m: print(m, file=sys.stderr),
    )
    for r in results:
        print(r.line())
        if WHY_NOT_CHECKED in r.metadata:
            print(f"{r.claim}: {r.metadata[WHY_NOT_CHECKED]}", file=sys.stderr)
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
