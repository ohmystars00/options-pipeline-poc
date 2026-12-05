"""Dagster definitions: one asset, one trading day per partition."""

import datetime as dt
import os

import clickhouse_connect
from clickhouse_connect.driver.client import Client
from dagster import (
    AssetCheckExecutionContext,
    AssetCheckResult,
    AssetCheckSeverity,
    AssetCheckSpec,
    AssetExecutionContext,
    AssetSelection,
    AssetSpec,
    Backoff,
    Config,
    ConfigurableResource,
    DagsterInstance,
    DagsterRunStatus,
    DefaultScheduleStatus,
    DefaultSensorStatus,
    Definitions,
    EnvVar,
    Failure,
    MaterializeResult,
    MetadataValue,
    RetryPolicy,
    RunFailureSensorContext,
    RunsFilter,
    ScheduleDefinition,
    TimeWindowPartitionsDefinition,
    asset,
    build_schedule_from_partitioned_job,
    define_asset_job,
    multi_asset_check,
    run_failure_sensor,
)
from pydantic import Field

from pipeline import alerts, market_calendar, publish, schema, sweep, verify
from pipeline.generator import generate_day

# Market holidays are excluded up to the end of this year. Dagster takes them as a
# fixed list of days; raise it well before it is reached.
HOLIDAYS_THROUGH_YEAR = 2050

# Midnight New York time on each holiday: Dagster reads a naive datetime in the
# partitions' timezone and excludes the window that starts then.
HOLIDAY_EXCLUSIONS = [
    dt.datetime.combine(d, dt.time())
    for d in market_calendar.holidays_between(
        dt.date.fromisoformat(schema.PARTITIONS_START),
        dt.date(HOLIDAYS_THROUGH_YEAR, 12, 31),
    )
]

# One partition per trading day, keyed YYYY-MM-DD. Daily windows with weekends
# and market holidays excluded: a day's window closes at midnight New York time,
# so a day is listed once it is over -- including Friday, which a "0 0 * * 1-5"
# schedule would only list on Monday (its window runs Friday to Monday).
trading_days = TimeWindowPartitionsDefinition(
    cron_schedule="0 0 * * *",
    exclusions=["0 0 * * 6,0", *HOLIDAY_EXCLUSIONS],
    fmt="%Y-%m-%d",
    start=schema.PARTITIONS_START,
    timezone="America/New_York",
)


class ClickHouse(ConfigurableResource):
    """ClickHouse over HTTP."""

    host: str
    port: int = 8123
    username: str
    password: str

    def client(self) -> Client:
        return clickhouse_connect.get_client(
            host=self.host,
            port=self.port,
            username=self.username,
            password=self.password,
            # Synchronous inserts: each batch is a part on disk before the next one.
            settings={"async_insert": 0},
            send_receive_timeout=600,
        )


# Runs that may still be writing a staging table. Dagster's IN_PROGRESS_RUN_STATUSES
# (STARTING, STARTED, CANCELING, SUSPENDED) plus the two that have not begun yet.
ACTIVE_RUN_STATUSES = [
    DagsterRunStatus.NOT_STARTED,
    DagsterRunStatus.QUEUED,
    DagsterRunStatus.STARTING,
    DagsterRunStatus.STARTED,
    DagsterRunStatus.CANCELING,
    DagsterRunStatus.SUSPENDED,
]


def remove_leftover_staging(context, client) -> None:
    """Drop staging tables a killed run left behind. Never fails the run."""
    try:
        runs = context.instance.get_runs(
            filters=RunsFilter(statuses=ACTIVE_RUN_STATUSES)
        )
        keep = sweep.excluded_tags([r.run_id for r in runs], context.run_id)
    except Exception as ex:  # noqa: BLE001 - cleanup must never fail the run
        context.log.warning(
            f"Did not look for leftover staging tables: active runs unknown ({ex})"
        )
        return
    sweep.sweep_staging(client, keep, context.log)


CHECK_ROWS = publish.CHECK_ROWS
CHECK_SPREAD = publish.CHECK_SPREAD
CHECK_PRICES = publish.CHECK_PRICES

# Shown in the Dagster UI next to each check; one per check in publish.DayStats.
CHECK_DESCRIPTIONS = {
    publish.CHECK_ROWS: "At least 1,000,000 quotes",
    publish.CHECK_SPREAD: "Every bid is at most its ask",
    publish.CHECK_PRICES: "No negative bid or ask",
    publish.CHECK_FINITE: "Every bid, ask, strike and underlying price is a finite number",
    publish.CHECK_BOUNDS: "No quote outside the no-arbitrage price bounds",
    publish.CHECK_PARITY: "Calls and puts of the same strike agree with put-call parity",
    publish.CHECK_STRIKE_ORDER: "Calls get cheaper and puts dearer as the strike rises",
    publish.CHECK_SLOPE: (
        "A call's bid at one strike, less its ask at the next strike up, is at "
        "most the discounted gap between the two strikes; likewise a put's bid "
        "less its ask at the next strike down"
    ),
    publish.CHECK_CONVEXITY: "Prices are convex across equally spaced strikes",
    publish.CHECK_UNDERLYINGS: "Every underlying is in the day",
    publish.CHECK_ON_DAY: "The day has quotes, and every quote is dated that day",
    publish.CHECK_UNIQUE: "No quote appears twice",
    publish.CHECK_COMPLETE: (
        "Every underlying has a snapshot for every minute of the session, and "
        "the same calls and puts at every strike of every expiry"
    ),
    publish.CHECK_DAY_SIZE: (
        f"At least {publish.RECENT_SHARE[0] * 100 // publish.RECENT_SHARE[1]}% of the "
        f"average rows of the last {publish.RECENT_DAYS} loaded days"
    ),
}


FAILED_CHECKS_KEY = "failed_checks"


class QuotesConfig(Config):
    """Run config. The default is the real rule; a test raises it to make a day fail.

    The bar can be raised, never lowered: a lower value fails validation when the
    step builds its config, so a run is created and then fails at that step before
    anything is loaded.
    """

    min_rows: int = Field(default=publish.MIN_ROWS_PER_DAY, ge=publish.MIN_ROWS_PER_DAY)


# A load that fails on something passing (ClickHouse restarting, a dropped
# connection) is tried twice more, 30 s and then 90 s later. Every attempt starts
# over: stage_check_publish drops the run's staging table before it begins. A day
# that fails its quality checks raises Failure(allow_retries=False), which Dagster
# never retries whatever the policy says.
LOAD_RETRY_POLICY = RetryPolicy(max_retries=2, delay=30, backoff=Backoff.EXPONENTIAL)


@asset(
    partitions_def=trading_days,
    description="Synthetic options quotes for one trading day",
    retry_policy=LOAD_RETRY_POLICY,
    check_specs=[
        AssetCheckSpec(name, asset="option_quotes", description=description)
        for name, description in CHECK_DESCRIPTIONS.items()
    ],
)
def option_quotes(
    context: AssetExecutionContext, config: QuotesConfig, clickhouse: ClickHouse
):
    day = dt.date.fromisoformat(context.partition_key)
    client = clickhouse.client()
    client.command(schema.CREATE_DATABASE)
    client.command(schema.CREATE_TABLE)
    remove_leftover_staging(context, client)

    # Load into a staging table, check it there, and only a passing day is swapped
    # in (one REPLACE PARTITION): a reload replaces the day (never a second copy),
    # readers never see half a day, and a bad day never reaches the live table.
    staging = schema.staging_table(day, context.run_id)
    stats = publish.stage_check_publish(
        client,
        day,
        staging,
        generate_day(day),
        context.log.info,
        min_rows=config.min_rows,
    )
    rows, crossed, negative, underlyings = (
        stats.rows,
        stats.crossed,
        stats.negative,
        stats.underlyings,
    )
    check_results = [
        AssetCheckResult(
            check_name=c.name,
            passed=c.passed,
            severity=AssetCheckSeverity.ERROR,
            metadata=c.metadata,
        )
        for c in stats.checks
    ]
    if not stats.passed:
        # Results are yielded first so the failed checks show in the Dagster UI.
        yield from check_results
        failed = [r.check_name for r in check_results if not r.passed]
        # allow_retries=False: the same data would fail the same checks again.
        raise Failure(
            f"{day} not published; failed checks: {', '.join(failed)}",
            metadata={
                "rows": rows,
                "bid_above_ask": crossed,
                "negative": negative,
                # read by the alert sensor to name the checks in plain words
                FAILED_CHECKS_KEY: ", ".join(failed),
            },
            allow_retries=False,
        )
    disks = client.query(
        "SELECT groupUniqArray(disk_name) FROM system.parts WHERE database = %(db)s "
        "AND table = 'option_quotes' AND active AND partition = %(p)s",
        parameters={"db": schema.DATABASE, "p": day.isoformat()},
    ).result_rows[0][0]

    yield MaterializeResult(
        metadata={
            "rows": MetadataValue.int(rows),
            "underlyings": MetadataValue.int(underlyings),
            "stored_on": MetadataValue.text(", ".join(sorted(disks)) or "none"),
        },
        check_results=check_results,
    )


# ---- the claims this project makes about its data (pipeline/verify.py) ------

# The whole stored table, the thing the claims are about. Declared only: no job
# materializes it. The claims are its checks rather than option_quotes', because
# Dagster runs every check of an asset in any run that materializes it without
# naming checks -- each run of a backfill does -- and claim 5 reads every stored
# day, so a backfill of N days would read the table N times.
stored_option_quotes = AssetSpec(
    "stored_option_quotes",
    deps=[option_quotes],
    description="The whole stored quotes table, every loaded day together",
)

CLAIM_SPECS = [
    AssetCheckSpec(
        claim,
        asset=stored_option_quotes.key,
        description=(
            f"{verify.TEXT[claim]['title']}. {verify.TEXT[claim]['description']}"
        ),
    )
    for claim in verify.CLAIMS
]

# Dagster's name for this code location: the module workspace.yaml loads.
CODE_LOCATION = __name__


def switch_states(instance) -> dict[str, bool]:
    """Whether each of verify.SWITCHES is on, from what the instance has stored
    and the defaults in this file. Only reads."""
    defaults = {
        load_each_trading_day.name: load_each_trading_day.default_status
        == DefaultScheduleStatus.RUNNING,
        alert_on_failed_load.name: alert_on_failed_load.default_status
        == DefaultSensorStatus.RUNNING,
    }
    if instance.schedule_storage is None:  # e.g. DagsterInstance.ephemeral()
        raise verify.SwitchesUnknown("this Dagster instance keeps no schedule state")
    stored: dict[str, list[str]] = {name: [] for name in defaults}
    for state in instance.all_instigator_state():
        location = state.origin.repository_origin.code_location_origin.location_name
        if location == CODE_LOCATION and state.instigator_name in stored:
            stored[state.instigator_name].append(state.status.value)
    return {
        name: verify.is_switched_on(defaults[name], stored[name]) for name in defaults
    }


def read_switches() -> dict[str, bool]:
    """switch_states of the instance in DAGSTER_HOME (the owner's, in the container)."""
    with DagsterInstance.get() as instance:
        return switch_states(instance)


# One op for all claims; can_subset lets the UI run any one of them alone. The
# claims are not partitioned: each reads the whole table. They never raise: a
# claim that errors is a failed check with the error in its detail, and the run
# stays green.
@multi_asset_check(
    specs=CLAIM_SPECS,
    can_subset=True,
    name="verify_claims_checks",
    description="Checks the claims made about the stored quotes",
)
def claim_checks(context: AssetCheckExecutionContext, clickhouse: ClickHouse):
    wanted = {key.name for key in context.selected_asset_check_keys}
    results = verify.run_claims(
        clickhouse.client,
        switches=lambda: switch_states(context.instance),
        claims=wanted,
        log=context.log.error,
    )
    for r in results:
        context.log.info(r.line())
        if verify.WHY_NOT_CHECKED in r.metadata:
            context.log.info(f"{r.claim}: {r.metadata[verify.WHY_NOT_CHECKED]}")
        yield AssetCheckResult(
            asset_key=stored_option_quotes.key,
            check_name=r.claim,
            passed=r.passed,
            severity=AssetCheckSeverity.ERROR
            if r.status == "FAIL"
            else AssetCheckSeverity.WARN,
            description=r.detail,
            metadata={"detail": MetadataValue.text(r.detail), **r.metadata},
        )


# partitions_def is redundant for the job itself and Dagster marks it deprecated
# (removed in 2.0), but it is what makes the schedule below skip weekend ticks:
# build_schedule_from_partitioned_job adds its should_execute for excluded days
# only when the job's partitions are known up front. Without it the Sunday and
# Monday ticks ask for Friday again, and only the run key stops a second run.
# The claims are on stored_option_quotes, so the nightly load runs only the
# load's own checks.
load_option_quotes = define_asset_job(
    "load_option_quotes",
    selection=AssetSelection.assets(option_quotes),
    partitions_def=trading_days,
    description="Loads one trading day of options quotes",
)

# Built by Dagster from the partitions: it ticks daily at 00:05 New York time and
# asks for the newest closed partition, so Saturday's tick loads Friday. Because
# the partitions exclude weekends and holidays, Dagster skips the Sunday and
# Monday ticks (their newest window would start on Saturday or Sunday) and the
# tick after a holiday. The run key is the day, so a tick never starts a second
# run of a day it already started.
load_each_trading_day = build_schedule_from_partitioned_job(
    load_option_quotes,
    name="load_each_trading_day",
    description=(
        "Loads each trading day's quotes at 00:05 New York time, once the day is over"
    ),
    minute_of_hour=5,
    default_status=DefaultScheduleStatus.RUNNING,
)


# Exactly the claims, nothing materialized; not partitioned.
verify_claims = define_asset_job(
    "verify_claims",
    selection=AssetSelection.checks(*claim_checks.check_keys),
    description="Checks every claim made about the stored quotes; reads only",
)

# Every day at 06:00 New York time, well after the 00:05 load has finished.
verify_claims_each_morning = ScheduleDefinition(
    name="verify_claims_each_morning",
    job=verify_claims,
    cron_schedule="0 6 * * *",
    execution_timezone="America/New_York",
    description="Checks every claim about the stored quotes at 06:00 New York time",
    default_status=DefaultScheduleStatus.RUNNING,
)


def _failed_checks(event) -> list[str]:
    """The plain descriptions of the checks a step failure says the day failed."""
    data = event.step_failure_data
    user = data.user_failure_data if data else None
    if user is None or FAILED_CHECKS_KEY not in (user.metadata or {}):
        return []
    names = [n.strip() for n in str(user.metadata[FAILED_CHECKS_KEY].value).split(",")]
    return [CHECK_DESCRIPTIONS.get(n, n) for n in names if n]


def _error_text(event) -> str:
    data = event.step_failure_data
    if data is None or data.error is None:
        return event.message or ""
    if data.user_failure_data is not None and data.user_failure_data.description:
        return data.user_failure_data.description
    # The cause is the user's exception; the error itself can be Dagster's wrapper
    # ("Error occurred while executing op", "Exceeded max_retries of 2"). Its
    # message already starts with the exception's class name.
    err = data.error.cause or data.error
    return err.message


def failure_alert(context: RunFailureSensorContext) -> alerts.Alert:
    """The alert for one failed run, from what Dagster recorded about it."""
    run = context.dagster_run
    steps = context.get_step_failure_events()
    checks = [c for e in steps for c in _failed_checks(e)]
    if steps:
        error = "; ".join(_error_text(e) for e in steps)
    else:  # failed before any step ran
        error = context.failure_event.message or ""
    day = run.tags.get("dagster/partition", "")
    return alerts.Alert(
        alerted_at=dt.datetime.now(dt.timezone.utc),
        run_id=run.run_id,
        day=day,
        job=run.job_name,
        message=alerts.alert_message(
            day, alerts.failure_reason(checks, error), run.run_id, run.job_name
        ),
    )


def loads_option_quotes(run) -> bool:
    """False only for a run that certainly loads nothing: the verify_claims job,
    or a run that selects no option_quotes and whose every selected check belongs
    to stored_option_quotes (the claims), as the asset page records a check-only
    launch. Anything else, including a run whose selection is empty or odd, is
    taken for a load: a missed alert costs more than a needless one."""
    if run.job_name == verify_claims.name:
        return False
    if option_quotes.key in (run.asset_selection or ()):
        return True
    checks = run.asset_check_selection
    return not (checks and all(c.asset_key == stored_option_quotes.key for c in checks))


def send_failure_alert(
    context: RunFailureSensorContext,
    client_factory,
    table: str = schema.ALERTS_TABLE,
    webhook_url: str | None = None,
) -> None:
    """The sensor's work. The container test calls it with its own table, and
    with no webhook so it never posts to the owner's channel."""
    if webhook_url is None:
        webhook_url = os.environ.get(alerts.WEBHOOK_ENV, "").strip()
    if not loads_option_quotes(context.dagster_run):
        # Claim checks load nothing: a failed-load alert for one would tell the
        # owner a day of quotes failed to load when none was involved.
        context.log.info(
            f"Run {context.dagster_run.run_id} of {context.dagster_run.job_name} "
            "failed; it loads no option quotes, so no alert."
        )
        return
    alert = failure_alert(context)
    alerts.raise_alert(client_factory, alert, webhook_url, context.log.error, table)
    context.log.info(f"Alert recorded for run {alert.run_id}: {alert.message}")


# No monitored_jobs: every run in this code location, so a load launched from the
# asset page or a backfill (Dagster's implicit asset job) alerts too, not only
# the schedule's runs. Runs that only check claims, which load nothing, are left
# out (loads_option_quotes). Each failed run is handled once; an error here shows on
# the sensor's tick and does not repeat.
@run_failure_sensor(
    name="alert_on_failed_load",
    description=(
        "Records each failed load in market.pipeline_alerts and posts it to "
        "ALERT_WEBHOOK_URL when that is set"
    ),
    default_status=DefaultSensorStatus.RUNNING,
)
def alert_on_failed_load(context: RunFailureSensorContext, clickhouse: ClickHouse):
    send_failure_alert(context, clickhouse.client)


defs = Definitions(
    assets=[option_quotes, stored_option_quotes],
    asset_checks=[claim_checks],
    jobs=[load_option_quotes, verify_claims],
    schedules=[load_each_trading_day, verify_claims_each_morning],
    sensors=[alert_on_failed_load],
    resources={
        "clickhouse": ClickHouse(
            host=EnvVar("CLICKHOUSE_HOST"),
            port=EnvVar.int("CLICKHOUSE_PORT"),
            username=EnvVar("CLICKHOUSE_USER"),
            password=EnvVar("CLICKHOUSE_PASSWORD"),
        )
    },
)
