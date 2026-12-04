"""Leftover staging tables are removed by the sweep code the dagster container runs.

Needs the running stack (docker compose up): ClickHouse on localhost:8123 and the
dagster container. Without it the tests are skipped, and a skip is not a pass.

Every sweep here is restricted to names this test created, so it can never drop
anything else; the owner's loaded days and their partitions are not touched.
"""

import datetime as dt
import json
import os
import sys
import time
import uuid

import pytest
from container import run_in_container
from test_publish_gate import _live_client

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import schema

# A day before the partitions start: no run or backfill ever stages it.
DAY = dt.date(2025, 12, 31)

# Runs in the dagster container on stdin: one sweep, restricted to `only`.
SCRIPT = """
import json, os, sys
import clickhouse_connect
from pipeline import sweep

only, active, min_age = json.loads(sys.argv[1]), set(json.loads(sys.argv[2])), int(sys.argv[3])
client = clickhouse_connect.get_client(
    host=os.environ["CLICKHOUSE_HOST"], port=int(os.environ["CLICKHOUSE_PORT"]),
    username=os.environ["CLICKHOUSE_USER"], password=os.environ["CLICKHOUSE_PASSWORD"])

class Log:
    lines = []
    def info(self, m): self.lines.append(m)
    def warning(self, m): self.lines.append("WARNING " + m)

log = Log()
dropped = sweep.sweep_staging(client, active, log, min_age_seconds=min_age, only=set(only))
print("RESULT " + json.dumps({"dropped": dropped, "log": log.lines}))
"""


def _sweep(only, active=(), min_age=0):
    p = run_in_container(
        SCRIPT, json.dumps(sorted(only)), json.dumps(sorted(active)), min_age
    )
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-800:]!r}"
    return json.loads(lines[-1][len("RESULT ") :])


def _exists(client, full):
    db, name = full.split(".", 1)
    return bool(
        client.query(
            "SELECT count() FROM system.tables WHERE database = %(d)s AND name = %(n)s",
            parameters={"d": db, "n": name},
        ).result_rows[0][0]
    )


def _age(client, full):
    db, name = full.split(".", 1)
    return client.query(
        "SELECT dateDiff('second', metadata_modification_time, now()) "
        "FROM system.tables WHERE database = %(d)s AND name = %(n)s",
        parameters={"d": db, "n": name},
    ).result_rows[0][0]


@pytest.fixture
def mine():
    """A fresh loader-style staging table and a tests-style one, both unique to
    this run of the test, dropped afterwards whatever happened."""
    client = _live_client()
    client.command(schema.CREATE_DATABASE)
    client.command(schema.CREATE_TABLE)
    tag = uuid.uuid4().hex[:12]
    leftover = schema.staging_table(DAY, tag)
    tests_style = f"market.option_quotes_staging_tsweep_{tag[:8]}_ok"
    for name in (leftover, tests_style):
        assert not _exists(client, name), f"{name} already exists; not touching it"
        client.command(schema.create_staging(name))
    try:
        yield client, tag, leftover, tests_style
    finally:
        for name in (leftover, tests_style):
            client.command(schema.drop_staging(name))


def test_live_leftover_is_removed_and_the_rest_is_untouched(mine):
    client, _, leftover, tests_style = mine

    # Old enough by ClickHouse's own clock that an age worked out backwards
    # (negative) would keep the table and fail here.
    deadline = time.time() + 30
    while _age(client, leftover) < 2:
        assert time.time() < deadline, "ClickHouse's table age is not advancing"
        time.sleep(0.5)
    result = _sweep({leftover, tests_style}, min_age=1)

    assert result["dropped"] == [leftover], result
    assert result["log"] == [f"Removed 1 leftover staging table: {leftover}"], result
    assert not _exists(client, leftover)
    assert _exists(client, tests_style), "a tests-style table was removed"
    assert _exists(client, schema.TABLE), "the live table was removed"


def test_live_table_of_an_active_run_survives(mine):
    client, tag, leftover, _ = mine
    result = _sweep({leftover}, active={tag})
    assert result["dropped"] == [], result
    assert result["log"] == ["Removed 0 leftover staging tables"], result
    assert _exists(client, leftover)


def test_live_young_table_survives_the_default_age(mine):
    client, _, leftover, _ = mine
    result = _sweep({leftover}, min_age=3600)
    assert result["dropped"] == [], result
    assert _exists(client, leftover)
