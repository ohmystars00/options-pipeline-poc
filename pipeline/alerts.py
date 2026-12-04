"""What happens when a load fails: one row in ClickHouse, and a post to a webhook
when one is set. No Dagster here, so all of it is tested on the host; the
run-failure sensor in definitions.py only gathers the facts and calls in.
"""

import datetime as dt
import json
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pipeline import schema

# Optional. Where alerts are posted; unset or empty means the table only.
WEBHOOK_ENV = "ALERT_WEBHOOK_URL"
WEBHOOK_TIMEOUT_SECONDS = 10
# Discord refuses a message over 2000 characters; Slack accepts far more.
MAX_MESSAGE_CHARS = 1900
# An error message can carry a whole SQL statement; on call needs its start.
MAX_REASON_CHARS = 600
# Discord's front door refuses urllib's default User-Agent ("Python-urllib/3.x").
USER_AGENT = "options-pipeline-poc-alerts/1"

COLUMNS = ("alerted_at", "run_id", "day", "job", "message")


@dataclass(frozen=True)
class Alert:
    alerted_at: dt.datetime  # UTC
    run_id: str
    day: str  # the run's partition key, YYYY-MM-DD; '' when it had none
    job: str
    message: str


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())  # one line: tracebacks and SQL span many
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def describe_day(day: str) -> str:
    """'Friday 4 December 2026 (2026-12-04)'; anything not a date is shown as is."""
    try:
        d = dt.date.fromisoformat(day)
    except (TypeError, ValueError):
        return day or "an unknown day"
    return f"{d:%A} {d.day} {d:%B %Y} ({d.isoformat()})"


def failure_reason(failed_checks: Sequence[str], error: str) -> str:
    """Why the day was not loaded, in words for whoever is on call.

    `failed_checks` are the plain descriptions of the quality checks the day
    failed (empty when it failed for another reason); `error` is the error the
    load stopped on."""
    if failed_checks:
        return _clip(
            "the day failed its quality checks, so it was not published: "
            + "; ".join(failed_checks),
            MAX_REASON_CHARS,
        )
    error = error.strip()
    if not error:
        return "the run failed and gave no reason; open the run in Dagster for details"
    return _clip(f"the load stopped on an error: {error}", MAX_REASON_CHARS)


def alert_message(day: str, reason: str, run_id: str, job: str) -> str:
    # Dagster's own jobs (a load from the asset page or a backfill runs in
    # "__ASSET_JOB") mean nothing to a reader; the row still records the name.
    job_part = "" if job.startswith("__") else f" ({job})"
    text = (
        f"Option quotes for {describe_day(day)} were not loaded: {reason}. "
        f"Dagster run {run_id}{job_part}."
    )
    return _clip(text, MAX_MESSAGE_CHARS)


def record(client, alert: Alert, table: str = schema.ALERTS_TABLE) -> None:
    """Append the alert as one row, creating the table the first time."""
    client.command(schema.create_alerts_table(table))
    client.insert(
        table,
        [[getattr(alert, c) for c in COLUMNS]],
        column_names=list(COLUMNS),
    )


def webhook_payload(text: str) -> bytes:
    # Slack reads "text", Discord reads "content"; each ignores the other key.
    return json.dumps({"text": text, "content": text}).encode()


def post_webhook(
    url: str,
    text: str,
    timeout: float = WEBHOOK_TIMEOUT_SECONDS,
    urlopen: Callable = urllib.request.urlopen,
) -> None:
    """POST the message. Raises on any failure; the caller decides what that means."""
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        # urlopen would also open file:// and ftp:// URLs.
        raise ValueError(f"{WEBHOOK_ENV} must be an http(s) URL")
    req = urllib.request.Request(
        url,
        data=webhook_payload(text),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        resp.read()


def raise_alert(
    client_factory: Callable,
    alert: Alert,
    webhook_url: str | None,
    log_error: Callable[[str], None],
    table: str = schema.ALERTS_TABLE,
    urlopen: Callable = urllib.request.urlopen,
) -> None:
    """Write the row, then post the webhook when one is set.

    The row goes first so a webhook that fails cannot cost it. A webhook failure
    is logged and swallowed. A row that cannot be written is logged, the webhook
    is still tried (ClickHouse being down is one of the things worth alerting
    on), and the error is raised afterwards so the sensor's tick shows it."""
    row_error = None
    try:
        record(client_factory(), alert, table)
    except Exception as ex:  # noqa: BLE001 - the webhook must still be tried
        row_error = ex
        log_error(f"Could not save the alert for run {alert.run_id} to {table}: {ex}")
    if webhook_url:
        try:
            post_webhook(webhook_url, alert.message, urlopen=urlopen)
        except Exception as ex:  # noqa: BLE001 - a webhook never stops the alert
            # The URL is a secret of sorts (it can post to the channel): not logged.
            log_error(
                f"Could not post the alert for run {alert.run_id} to the webhook: "
                f"{type(ex).__name__}: {ex}"
            )
    if row_error is not None:
        raise row_error
