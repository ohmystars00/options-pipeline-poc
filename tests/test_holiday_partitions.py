"""Market holidays are not Dagster partitions, and the schedule never asks for one.

Run in the dagster container, like tests/test_schedule_and_retries.py: needs the
running stack (docker compose up), and without it the tests are skipped, which is
not a pass. Nothing here launches a run: the partitions are only listed and the
schedule only evaluated, on a throw-away in-memory instance.
"""

import datetime as dt
import json

import pytest
from container import run_in_container

# Lists the partition keys as of FIRST_JAN_AFTER and evaluates the schedule at
# 00:05 New York time on each day given.
SCRIPT = """
import datetime as dt, json, sys, warnings
from zoneinfo import ZoneInfo
from dagster import DagsterInstance, build_schedule_context
from pipeline.definitions import defs, trading_days

warnings.simplefilter("ignore")
ny = ZoneInfo("America/New_York")
keys = trading_days.get_partition_keys(
    current_time=dt.datetime.fromisoformat(sys.argv[1]).replace(tzinfo=ny))
s = defs.get_repository_def().get_schedule_def("load_each_trading_day")
instance = DagsterInstance.ephemeral()
ticks = {}
for day in sys.argv[2].split(","):
    d = dt.date.fromisoformat(day)
    t = dt.datetime(d.year, d.month, d.day, 0, 5, tzinfo=ny)
    r = s.evaluate_tick(build_schedule_context(instance=instance, scheduled_execution_time=t))
    ticks[day] = [q.partition_key for q in (r.run_requests or [])]
print("RESULT " + json.dumps({"keys": keys, "ticks": ticks}))
"""

# NYSE's published full-day closures; see tests/test_market_holidays.py.
HOLIDAYS_2026 = [
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
]  # fmt: skip
FIRST_JAN_AFTER = "2027-01-01T12:00:00"

TICKS = {
    "2026-11-26": ["2026-11-25"],  # Thanksgiving's tick loads Wednesday
    "2026-11-27": [],  # Thanksgiving itself is never asked for
    "2026-11-28": ["2026-11-27"],  # Friday after Thanksgiving is
    "2026-12-26": [],  # Christmas, a Friday
    "2026-12-27": [],
    "2026-12-28": [],
    "2026-12-29": ["2026-12-28"],
    "2027-01-01": ["2026-12-31"],
    "2027-01-02": [],  # New Year's Day 2027, a Friday
    "2027-01-05": ["2027-01-04"],
    "2027-01-19": [],  # Martin Luther King Jr. Day 2027
    "2027-11-26": [],  # Thanksgiving 2027
    "2028-07-05": [],  # Independence Day 2028
    "2041-11-29": [],  # Thanksgiving 2041 is excluded too, years ahead
    "2041-11-30": ["2041-11-29"],
}


@pytest.fixture(scope="module")
def result():
    p = run_in_container(SCRIPT, FIRST_JAN_AFTER, ",".join(TICKS))
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-1500:]!r}"
    return json.loads(lines[-1][len("RESULT ") :])


def test_thanksgiving_is_not_a_partition_and_the_days_around_it_are(result):
    keys = result["keys"]
    assert "2026-11-26" not in keys
    assert "2026-11-25" in keys and "2026-11-27" in keys


def test_the_2026_partitions_are_every_weekday_but_the_holidays(result):
    keys = result["keys"]
    days = (dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(365))
    expected = [
        d.isoformat()
        for d in days
        if d.weekday() < 5 and d.isoformat() not in HOLIDAYS_2026
    ]
    assert keys == expected


def test_the_schedule_skips_the_tick_after_a_holiday(result):
    assert result["ticks"] == TICKS
