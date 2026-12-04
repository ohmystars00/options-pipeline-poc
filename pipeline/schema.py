"""ClickHouse DDL for the quotes table, and the SQL for replacing one day."""

import datetime as dt
import re

DATABASE = "market"
TABLE = f"{DATABASE}.option_quotes"

# A day lives on 'hot' (SSD) for its first week, then on 'cold' (HDD).
# "Older than a week" means trade_date < today - 7 days. A Date TTL fires once
# now() >= trade_date + N days, i.e. trade_date <= today - N, so N = 8 makes the
# day that is exactly 7 days old stay hot and every earlier day go cold.
COLD_AFTER_DAYS = 8

# First day the Dagster partitions cover. Days before it can never be loaded by
# a run or backfill, so live tests use only those days.
PARTITIONS_START = "2026-01-01"

CREATE_DATABASE = f"CREATE DATABASE IF NOT EXISTS {DATABASE}"

CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS {TABLE}
(
    trade_date       Date,
    ts               DateTime64(9, 'UTC') CODEC(DoubleDelta, ZSTD),
    underlying       LowCardinality(String),
    expiry           Date,
    strike           Float64,
    put_call         Enum8('C' = 1, 'P' = 2),
    bid              Float64,
    ask              Float64,
    bid_size         UInt32 CODEC(T64, ZSTD),
    ask_size         UInt32 CODEC(T64, ZSTD),
    underlying_price Float64,
    implied_vol      Float32,
    is_synthetic     UInt8 DEFAULT 1
)
ENGINE = MergeTree
PARTITION BY trade_date
ORDER BY (underlying, expiry, strike, put_call, ts)
TTL trade_date + INTERVAL {COLD_AFTER_DAYS} DAY TO VOLUME 'cold'
SETTINGS storage_policy = 'tiered'
"""


# One row per failed load, written by the run-failure sensor. Its own table:
# option_quotes is never altered for alerts.
ALERTS_TABLE = f"{DATABASE}.pipeline_alerts"


def create_alerts_table(table: str = ALERTS_TABLE) -> str:
    """`day` is the run's partition key (YYYY-MM-DD), '' when the run had none."""
    return f"""
CREATE TABLE IF NOT EXISTS {table}
(
    alerted_at DateTime64(3, 'UTC'),
    run_id     String,
    day        String,
    job        String,
    message    String
)
ENGINE = MergeTree
ORDER BY (alerted_at, run_id)
"""


def staging_tag(run_id: str) -> str:
    """The part of a staging table's name that says which run made it."""
    return "".join(ch for ch in run_id if ch.isalnum())[:12]


def staging_table(trade_date: dt.date, run_id: str) -> str:
    """One staging table per day and run. Two runs of the same day at once (two
    backfills that overlap) must never share one, or one run would drop or add
    to the other's rows; each swaps in a complete day and the last one wins."""
    return f"{DATABASE}.option_quotes_staging_{trade_date:%Y%m%d}_{staging_tag(run_id)}"


# Exactly the names staging_table() gives a Dagster run (its run ids are
# lower-case uuids), and nothing else: the tests' own staging tables and the live
# table must never match. ASCII-only so \d-style Unicode digits cannot slip in.
STAGING_NAME = re.compile(
    rf"{re.escape(DATABASE)}\.option_quotes_staging_([0-9]{{8}})_([a-z0-9]{{1,12}})",
    re.ASCII,
)


def create_staging(staging: str) -> str:
    # AS copies columns, engine, partitioning, TTL and storage policy, which
    # REPLACE PARTITION requires to match.
    return f"CREATE TABLE {staging} AS {TABLE}"


def drop_staging(staging: str) -> str:
    return f"DROP TABLE IF EXISTS {staging} SYNC"


def replace_partition(trade_date: dt.date, staging: str) -> str:
    return (
        f"ALTER TABLE {TABLE} REPLACE PARTITION '{trade_date.isoformat()}' "
        f"FROM {staging}"
    )
