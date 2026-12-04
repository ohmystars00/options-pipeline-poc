"""The row-count bar cannot be lowered by run config.

Needs the running stack (docker compose up). Runs inside the dagster container
against a throw-away in-memory Dagster instance. A below-bar value must be
refused by the min_rows floor itself and nothing published; raising the bar must
still be accepted and reach the (stub) database client.
"""

import json

import pytest
from container import run_in_container

# Never reaches a real ClickHouse: the client is a stub that stops the run.
# Prints one RESULT line: whether the run succeeded and every step error's
# class and message, so the test can tell which thing stopped it.
SCRIPT = """
import json, sys
from dagster import DagsterInstance, materialize
from pipeline.definitions import option_quotes, ClickHouse

class Boom(ClickHouse):
    def client(self):
        raise SystemExit("REACHED_CLICKHOUSE")

r = materialize(
    [option_quotes], partition_key="2026-01-05",
    resources={"clickhouse": Boom(host="x", username="x", password="x")},
    instance=DagsterInstance.ephemeral(), raise_on_error=False,
    run_config={"ops": {"option_quotes": {"config": {"min_rows": int(sys.argv[1])}}}},
)
errors = [
    {"cls": e.step_failure_data.error.cls_name,
     "message": e.step_failure_data.error.message}
    for e in r.get_step_failure_events()
]
print("RESULT " + json.dumps({"success": r.success, "errors": errors}))
"""


def _run(min_rows):
    p = run_in_container(SCRIPT, min_rows)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-800:]!r}"
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("low", [0, 1, 999_999])
def test_below_bar_is_refused_by_the_floor(low):
    r = _run(low)
    assert r["success"] is False, f"min_rows={low} was accepted: {r}"
    assert len(r["errors"]) == 1, r
    err = r["errors"][0]
    # Recognisably the min_rows constraint, not some other crash.
    assert err["cls"] == "ValidationError", r
    for part in ("QuotesConfig", "min_rows", "greater_than_equal", "1000000"):
        assert part in err["message"], f"{part!r} missing from the refusal: {r}"
    assert "REACHED_CLICKHOUSE" not in err["message"], r


def test_raised_bar_is_accepted_and_reaches_the_client():
    r = _run(10_000_000_000)
    # The run is stopped by the stub client, which proves the config was accepted.
    assert r["success"] is False, r
    assert len(r["errors"]) == 1, r
    err = r["errors"][0]
    assert err["cls"] == "SystemExit", r
    assert "REACHED_CLICKHOUSE" in err["message"], r
