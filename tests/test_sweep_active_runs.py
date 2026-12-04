"""The asset keeps the staging tables of runs its Dagster instance reports active.

Needs the dagster container (docker compose up); skipped without it, and a skip
is not a pass. Runs against a throw-away in-memory Dagster instance, never the
owner's, and a stub ClickHouse client: nothing real is listed or dropped.
"""

import json

import pytest
from container import run_in_container

# One run per status Dagster can store directly (QUEUED needs a job origin, so it
# is covered by the status list check), each with an old staging table, plus a
# table of the current run. Prints which tables the asset's cleanup dropped.
SCRIPT = """
import datetime as dt, json, uuid
from dagster import DagsterInstance, DagsterRunStatus
from dagster._core.storage.dagster_run import DagsterRun
from pipeline import definitions, schema

class Log:
    def __init__(self): self.lines = []
    def info(self, m): self.lines.append(m)
    def warning(self, m): self.lines.append("WARNING " + m)

class Client:
    def __init__(self, names): self.names, self.commands = names, []
    def query(self, sql, parameters=None):
        rows = [(n.split(".", 1)[1], 7200) for n in self.names]
        return type("R", (), {"result_rows": rows})()
    def command(self, sql): self.commands.append(sql)

class Context:
    def __init__(self, instance, run_id): self.instance, self.run_id, self.log = instance, run_id, Log()

class BrokenInstance:
    def get_runs(self, filters=None): raise RuntimeError("run storage down")

instance = DagsterInstance.ephemeral()
tables = {}
for s in DagsterRunStatus:
    if s is DagsterRunStatus.QUEUED:
        continue
    run_id = str(uuid.uuid4())
    instance.add_run(DagsterRun(job_name="j", run_id=run_id, status=s))
    tables[s.name] = schema.staging_table(dt.date(2026, 3, 2), run_id)
own = str(uuid.uuid4())
tables["OWN"] = schema.staging_table(dt.date(2026, 3, 2), own)

client, ctx = Client(list(tables.values())), Context(instance, own)
definitions.remove_leftover_staging(ctx, client)
dropped = sorted(k for k, n in tables.items() if schema.drop_staging(n) in client.commands)

broken_client, broken = Client(list(tables.values())), Context(BrokenInstance(), own)
definitions.remove_leftover_staging(broken, broken_client)

print("RESULT " + json.dumps({
    "statuses": sorted(s.name for s in definitions.ACTIVE_RUN_STATUSES),
    "dropped": dropped,
    "log": ctx.log.lines,
    "broken_commands": broken_client.commands,
    "broken_log": broken.log.lines,
}))
"""


@pytest.fixture(scope="module")
def result():
    p = run_in_container(SCRIPT)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-1500:]!r}"
    return json.loads(lines[-1][len("RESULT ") :])


def test_active_runs_and_the_current_run_keep_their_staging_tables(result):
    r = result
    # Finished runs (and MANAGED, which is not in the active list) lose theirs.
    assert r["dropped"] == ["CANCELED", "FAILURE", "MANAGED", "SUCCESS"], r
    assert len(r["log"]) == 1 and r["log"][0].startswith(
        "Removed 4 leftover staging tables: "
    ), r


def test_active_means_the_six_unfinished_statuses(result):
    assert result["statuses"] == sorted(
        ["NOT_STARTED", "QUEUED", "STARTING", "STARTED", "CANCELING", "SUSPENDED"]
    )


def test_cleanup_is_skipped_with_a_warning_when_runs_cannot_be_listed(result):
    r = result
    assert r["broken_commands"] == [], r
    assert len(r["broken_log"]) == 1 and r["broken_log"][0].startswith("WARNING "), r
