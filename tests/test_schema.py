"""Unit tests for the ClickHouse SQL. No Docker needed."""

import datetime as dt
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import schema


def test_cold_boundary_matches_older_than_a_week():
    # ClickHouse moves a day once today >= trade_date + COLD_AFTER_DAYS. The owner's
    # rule: a day is on the HDD exactly when it is older than today - 7 days.
    for today_offset in range(400):
        today = dt.date(2026, 1, 1) + dt.timedelta(days=today_offset)
        for back in range(30):
            day = today - dt.timedelta(days=back)
            moved = today >= day + dt.timedelta(days=schema.COLD_AFTER_DAYS)
            assert moved == (day < today - dt.timedelta(days=7)), (today, day)
    assert (
        f"INTERVAL {schema.COLD_AFTER_DAYS} DAY TO VOLUME 'cold'" in schema.CREATE_TABLE
    )


def test_each_run_gets_its_own_staging_table():
    day = dt.date(2026, 11, 27)
    a = schema.staging_table(day, "6cbca8ff-7c1d-4a2e-9a35-0b7f4a1c2d3e")
    b = schema.staging_table(day, "1d9109b0-2f3e-4b5a-8c6d-7e8f9a0b1c2d")
    assert a != b
    assert schema.staging_table(dt.date(2026, 11, 26), "x1") != schema.staging_table(
        day, "x1"
    )
    for name in (a, b):
        assert re.fullmatch(r"market\.option_quotes_staging_20261127_[a-z0-9]+", name)


def test_replace_names_the_day_and_its_staging_table():
    day = dt.date(2026, 11, 18)
    staging = schema.staging_table(day, "abc")
    sql = schema.replace_partition(day, staging)
    assert "REPLACE PARTITION '2026-11-18'" in sql
    assert sql.endswith(f"FROM {staging}")
    assert (
        schema.create_staging(staging)
        == f"CREATE TABLE {staging} AS market.option_quotes"
    )
