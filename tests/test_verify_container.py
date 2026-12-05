"""The claim checks as Dagster runs them, inside the dagster container.

Needs the running stack (docker compose up); without it the tests are skipped,
and a skip is not a pass. The checks run on a throw-away Dagster instance in a
temporary directory, never the owner's, and only read ClickHouse. The owner's
instance is only read: for the stored state of the schedule (copied, as
stopped, into the throw-away instance) and by `python -m pipeline.verify`.
"""

import json

from container import run_in_container
from test_publish_gate import _stats

SCRIPT = """
import datetime as dt, json, subprocess, sys, warnings
from zoneinfo import ZoneInfo
warnings.simplefilter("ignore")
from dagster import AssetCheckKey, AssetKey, DagsterInstance, build_schedule_context
from pipeline import definitions as d, verify

repo = d.defs.get_repository_def()
job = repo.get_job("verify_claims")
load = repo.get_job("load_option_quotes")
sched = repo.get_schedule_def("verify_claims_each_morning")
specs = {s.name: s.description for s in d.claim_checks.check_specs}
spec_assets = sorted({s.asset_key.to_user_string() for s in d.claim_checks.check_specs})
node = d.defs.resolve_asset_graph().get(AssetKey("stored_option_quotes"))
claims_asset = {"materializable": node.is_materializable,
                "parents": sorted(k.to_user_string() for k in node.parent_keys),
                "partitioned": node.partitions_def is not None,
                "description": node.description}

ny = ZoneInfo("America/New_York")
tick = sched.evaluate_tick(build_schedule_context(
    instance=DagsterInstance.ephemeral(),
    scheduled_execution_time=dt.datetime(2026, 12, 5, 6, 0, tzinfo=ny)))
requests = [(r.job_name or sched.job_name, r.partition_key) for r in tick.run_requests or []]

def evaluations(result):
    return {
        e.check_name: {
            "passed": e.passed,
            "severity": e.severity.value,
            "detail": e.metadata["detail"].value if "detail" in e.metadata else None,
        }
        for e in result.get_asset_check_evaluations()
    }

with DagsterInstance.local_temp() as inst:
    run = d.defs.get_job_def("verify_claims").execute_in_process(
        instance=inst, raise_on_error=False)
    whole = {"success": run.success, "checks": evaluations(run)}
    failed_steps = [e.step_key for e in run.all_events if e.is_step_failure]

    # what the Checks tab's Execute button launches: the asset job, this one
    # check, nothing materialized, no partition
    one = AssetCheckKey(AssetKey("stored_option_quotes"), verify.C6)
    sub = d.defs.resolve_implicit_global_asset_job_def().get_subset(
        asset_selection=set(), asset_check_selection={one})
    alone = sub.execute_in_process(instance=inst, raise_on_error=False)
    single = {"success": alone.success, "checks": evaluations(alone),
              "materialized": len(alone.get_asset_materialization_events())}

    defaults = d.switch_states(inst)
    # the owner's stored schedule state, copied as stopped (the owner's is untouched)
    with DagsterInstance.get() as owner:
        theirs = [s for s in owner.all_instigator_state()
                  if s.instigator_name == "load_each_trading_day"]
    from dagster._core.scheduler.instigation import InstigatorStatus
    for s in theirs:
        inst.add_instigator_state(s.with_status(InstigatorStatus.STOPPED))
    stopped = d.switch_states(inst)

try:
    d.switch_states(DagsterInstance.ephemeral())
    ephemeral = "read"
except verify.SwitchesUnknown as ex:
    ephemeral = str(ex)

cli = subprocess.run([sys.executable, "-m", "pipeline.verify"], capture_output=True,
                     text=True, cwd="/opt/dagster/app", timeout=600)

print("RESULT " + json.dumps({
    "job_partitioned": job.partitions_def is not None,
    "job_description": job.description,
    "job_nodes": sorted(n.name for n in job.graph.node_defs),
    "load_nodes": sorted(n.name for n in load.graph.node_defs),
    "specs": specs, "spec_assets": spec_assets, "claims_asset": claims_asset,
    "cron": sched.cron_schedule, "tz": sched.execution_timezone,
    "schedule_status": sched.default_status.value, "schedule_job": sched.job_name,
    "schedule_description": sched.description, "requests": requests,
    "whole": whole, "failed_steps": failed_steps, "single": single,
    "defaults": defaults, "stored_copied": len(theirs), "stopped": stopped,
    "ephemeral": ephemeral,
    "cli": {"code": cli.returncode, "out": cli.stdout.splitlines()},
}))
"""


def _result():
    p = run_in_container(SCRIPT, timeout=900)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-2000:]!r}"
    return json.loads(lines[-1][len("RESULT ") :])


CLAIMS = [
    "every_day_has_a_million_synthetic_quotes",
    "every_day_is_a_trading_day",
    "no_quote_stored_twice",
    "storage_matches_age",
    "every_day_passes_the_load_checks",
    "latest_trading_day_is_loaded",
    "nightly_load_and_alerts_switched_on",
]


def test_claims_are_registered_run_and_read_only():
    r = _result()

    # registered: one check per claim on the whole stored table, each described;
    # that asset is declared after option_quotes and nothing materializes it
    assert sorted(r["specs"]) == sorted(CLAIMS)
    assert r["spec_assets"] == ["stored_option_quotes"]
    assert r["claims_asset"]["materializable"] is False
    assert r["claims_asset"]["parents"] == ["option_quotes"]
    assert r["claims_asset"]["partitioned"] is False
    assert r["claims_asset"]["description"]
    assert all(r["specs"][c] and "_" not in r["specs"][c].split(".")[0] for c in CLAIMS)
    # the job runs exactly the claims, unpartitioned; the nightly load does not
    assert r["job_nodes"] == ["verify_claims_checks"]
    assert r["job_partitioned"] is False
    assert r["job_description"]
    assert r["load_nodes"] == ["option_quotes"]
    # the schedule: every day at 06:00 New York, on by default, one plain run
    assert (r["cron"], r["tz"]) == ("0 6 * * *", "America/New_York")
    assert r["schedule_status"] == "RUNNING"
    assert r["schedule_job"] == "verify_claims"
    assert r["schedule_description"]
    assert r["requests"] == [["verify_claims", None]]

    # run against the live table: a result for every claim, none an error
    whole = r["whole"]
    assert whole["success"] is True and r["failed_steps"] == []
    assert sorted(whole["checks"]) == sorted(CLAIMS)
    for name, c in whole["checks"].items():
        assert c["detail"], name
        assert not c["detail"].startswith("Could not be checked"), (name, c)
        assert c["passed"] or c["severity"] == "ERROR", (name, c)
    # a throw-away instance has stored nothing, so the code's defaults hold
    assert whole["checks"]["nightly_load_and_alerts_switched_on"]["passed"] is True

    # one check alone, as the UI launches it: no partition, nothing loaded
    single = r["single"]
    assert single["success"] is True and single["materialized"] == 0
    assert list(single["checks"]) == ["latest_trading_day_is_loaded"]

    # the switches as read from an instance
    assert r["defaults"] == {
        "load_each_trading_day": True,
        "alert_on_failed_load": True,
    }
    assert r["stored_copied"] >= 1, "the owner's instance has no schedule state to copy"
    assert r["stopped"] == {
        "load_each_trading_day": False,
        "alert_on_failed_load": True,
    }
    assert r["ephemeral"] == "this Dagster instance keeps no schedule state"

    # the command: one line per claim, the switches read from the owner's instance
    cli = r["cli"]
    assert len(cli["out"]) == len(CLAIMS), cli
    assert all(line.split("  ", 1)[0] in ("PASS", "FAIL") for line in cli["out"]), cli
    assert not any("Could not be checked" in line for line in cli["out"]), cli
    assert cli["code"] == (1 if any(x.startswith("FAIL") for x in cli["out"]) else 0)


# A backfill run, the nightly load and the UI's Materialize name option_quotes and
# no checks; Dagster then runs every check of the selected assets. A stand-in for
# the load (same key, partitions and load checks, writes nothing) is run that way
# beside the real claim checks, on a throw-away instance.
LOAD_SCRIPT = """
import json, warnings
warnings.simplefilter("ignore")
from dagster import (AssetCheckResult, DagsterInstance, Definitions,
                     MaterializeResult, asset)
from pipeline import definitions as d

real = d.option_quotes
specs = list(real.check_specs)

@asset(key=real.key, partitions_def=real.partitions_def, check_specs=specs)
def option_quotes_stand_in():
    return MaterializeResult(check_results=[
        AssetCheckResult(check_name=s.name, passed=True) for s in specs])

defs = Definitions(
    assets=[option_quotes_stand_in, *[a for a in d.defs.assets if a is not real]],
    asset_checks=list(d.defs.asset_checks or []),
    resources=d.defs.resources,
)
job = defs.resolve_implicit_global_asset_job_def().get_subset(
    asset_selection={real.key})
run = job.execute_in_process(instance=DagsterInstance.ephemeral(),
                             partition_key="2026-12-03", raise_on_error=False)
print("RESULT " + json.dumps({
    "success": run.success,
    "materialized": [e.partition for e in run.get_asset_materialization_events()],
    "checks": sorted(e.check_name for e in run.get_asset_check_evaluations()),
    "load_checks": sorted(s.name for s in specs),
    "steps": sorted({e.step_key for e in run.all_events if e.step_key}),
}))
"""


def test_loading_a_day_runs_no_claim():
    p = run_in_container(LOAD_SCRIPT, timeout=900)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, f"no result from the container: {(p.stdout + p.stderr)[-2000:]!r}"
    r = json.loads(lines[-1][len("RESULT ") :])
    assert r["success"] is True and r["materialized"] == ["2026-12-03"], r
    # the load's own checks ran, so checks were evaluated in this run at all
    assert r["checks"] == r["load_checks"] and len(r["load_checks"]) == len(
        _stats().checks
    ), r
    assert not set(CLAIMS) & set(r["checks"]), r
    assert r["steps"] == ["option_quotes"], r  # the claims op never started
