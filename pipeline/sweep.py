"""Remove staging tables that a killed run left behind. No Dagster here.

publish.stage_check_publish drops its staging table in a `finally`, but a hard
kill (container stopped, process killed) skips that, and the table stays.
"""

from collections.abc import Collection, Iterable

from pipeline import schema

# A table is only removed once it is at least this old. Tests load days on their
# own throw-away Dagster instance, whose runs this instance cannot see as active;
# the age keeps their in-flight staging tables safe.
MIN_AGE_SECONDS = 3600

# The age is worked out by ClickHouse against its own clock, never Python's.
# metadata_modification_time is when the table was created (inserts leave it).
LIST_STAGING = (
    "SELECT name, dateDiff('second', metadata_modification_time, now()) "
    "FROM system.tables WHERE database = %(db)s "
    "AND startsWith(name, 'option_quotes_staging_')"
)


def excluded_tags(active_run_ids: Iterable[str], own_run_id: str) -> set[str]:
    """Tags whose staging tables must stay: every active run's, and this run's."""
    return {schema.staging_tag(r) for r in active_run_ids} | {
        schema.staging_tag(own_run_id)
    }


def leftover_staging(
    tables: Iterable[tuple[str, int]],
    active_tags: Collection[str],
    min_age_seconds: int = MIN_AGE_SECONDS,
    only: Collection[str] | None = None,
) -> list[str]:
    """From (full name, age in seconds) pairs, the names to drop: a name the
    loader makes, at least `min_age_seconds` old, of no active run. `only`, when
    given, further limits the choice to those names (the live test uses it so it
    can only ever drop its own tables)."""
    picked = []
    for name, age in tables:
        m = schema.STAGING_NAME.fullmatch(name)
        if m is None or m.group(2) in active_tags or age < min_age_seconds:
            continue
        if only is not None and name not in only:
            continue
        picked.append(name)
    return picked


def _tables(n: int) -> str:
    return "table" if n == 1 else "tables"


def sweep_staging(
    client,
    active_tags: Collection[str],
    log,
    min_age_seconds: int = MIN_AGE_SECONDS,
    only: Collection[str] | None = None,
) -> list[str]:
    """Drop leftover staging tables and log how many went. Never raises: a day
    load must not fail because cleanup did. Returns the names dropped."""
    try:
        rows = client.query(
            LIST_STAGING, parameters={"db": schema.DATABASE}
        ).result_rows
    except Exception as ex:  # noqa: BLE001 - cleanup must never fail the run
        log.warning(f"Could not look for leftover staging tables: {ex}")
        return []
    tables = [(f"{schema.DATABASE}.{name}", int(age)) for name, age in rows]
    dropped = []
    for name in leftover_staging(tables, active_tags, min_age_seconds, only):
        try:
            client.command(schema.drop_staging(name))
        except Exception as ex:  # noqa: BLE001 - one bad table must not stop the rest
            log.warning(f"Could not remove leftover staging table {name}: {ex}")
            continue
        dropped.append(name)
    line = f"Removed {len(dropped)} leftover staging {_tables(len(dropped))}"
    log.info(f"{line}: {', '.join(dropped)}" if dropped else line)
    return dropped
