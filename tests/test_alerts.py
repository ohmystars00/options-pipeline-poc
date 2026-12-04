"""Unit tests for the failed-load alert: the row, the webhook, the message. No Docker."""

import datetime as dt
import json
import os
import random
import sys
import urllib.error

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import alerts, schema

WHEN = dt.datetime(2026, 12, 5, 5, 5, tzinfo=dt.timezone.utc)
URL = "https://hooks.example.invalid/services/T000/B000/xyz"


def _alert(**over):
    kw = {
        "alerted_at": WHEN,
        "run_id": "6cbca8ff-7c1d-4a2e-9a35-0b7f4a1c2d3e",
        "day": "2026-12-04",
        "job": "load_option_quotes",
        "message": "Option quotes for Friday 4 December 2026 (2026-12-04) were not loaded",
    }
    kw.update(over)
    return alerts.Alert(**kw)


class FakeClient:
    def __init__(self, fail=None):
        self.commands, self.inserts, self.fail = [], [], fail

    def command(self, sql):
        if self.fail:
            raise self.fail
        self.commands.append(sql)

    def insert(self, table, rows, column_names):
        self.inserts.append((table, rows, column_names))


class FakeUrlopen:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def __call__(self, req, timeout=None):
        self.calls.append((req, timeout))
        if self.fail:
            raise self.fail
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b"ok"


def _run(client, url, urlopen, table=schema.ALERTS_TABLE, alert=None):
    errors = []
    alerts.raise_alert(
        lambda: client, alert or _alert(), url, errors.append, table, urlopen=urlopen
    )
    return errors


# --- the row ---------------------------------------------------------------


def test_row_written_with_every_field():
    client, post = FakeClient(), FakeUrlopen()
    a = _alert()
    assert _run(client, "", post, alert=a) == []
    assert len(client.commands) == 1
    assert "CREATE TABLE IF NOT EXISTS market.pipeline_alerts" in client.commands[0]
    assert client.inserts == [
        (
            "market.pipeline_alerts",
            [[a.alerted_at, a.run_id, a.day, a.job, a.message]],
            ["alerted_at", "run_id", "day", "job", "message"],
        )
    ]


def test_row_goes_to_the_table_asked_for():
    client = FakeClient()
    _run(client, "", FakeUrlopen(), table="market.pipeline_alerts_test_abc")
    assert client.inserts[0][0] == "market.pipeline_alerts_test_abc"
    assert "market.pipeline_alerts_test_abc\n" in client.commands[0]


def test_alerts_table_is_new_and_never_option_quotes():
    ddl = schema.create_alerts_table()
    assert ddl.strip().startswith("CREATE TABLE IF NOT EXISTS market.pipeline_alerts")
    assert "option_quotes" not in ddl
    for col in alerts.COLUMNS:
        assert f"\n    {col} " in ddl, col


# --- the webhook -----------------------------------------------------------


def test_webhook_not_called_when_unset():
    for unset in ("", None):
        post = FakeUrlopen()
        _run(FakeClient(), unset, post)
        assert post.calls == []


def test_webhook_called_with_text_and_content():
    post = FakeUrlopen()
    a = _alert()
    assert _run(FakeClient(), URL, post, alert=a) == []
    assert len(post.calls) == 1
    req, timeout = post.calls[0]
    assert req.full_url == URL
    assert req.get_method() == "POST"
    assert req.get_header("Content-type") == "application/json"
    assert req.get_header("User-agent") == alerts.USER_AGENT
    assert json.loads(req.data) == {"text": a.message, "content": a.message}
    assert timeout == alerts.WEBHOOK_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "fail",
    [
        urllib.error.HTTPError(URL, 500, "Server Error", {}, None),
        urllib.error.URLError("timed out"),
        TimeoutError("timed out"),
        ConnectionResetError("reset"),
    ],
)
def test_webhook_failure_is_logged_and_the_row_kept(fail):
    client, post = FakeClient(), FakeUrlopen(fail=fail)
    errors = _run(client, URL, post)  # does not raise
    assert len(post.calls) == 1
    assert len(client.inserts) == 1, "the row was lost"
    assert len(errors) == 1 and "webhook" in errors[0], errors
    assert URL not in errors[0], "the webhook URL leaked into the log"


def test_webhook_refuses_a_non_http_url():
    post = FakeUrlopen()
    errors = _run(FakeClient(), "file:///etc/passwd", post)
    assert post.calls == []
    assert len(errors) == 1 and "http" in errors[0]


def test_row_failure_still_posts_then_raises():
    boom = ConnectionRefusedError("clickhouse down")
    client, post = FakeClient(fail=boom), FakeUrlopen()
    errors = []
    with pytest.raises(ConnectionRefusedError):
        alerts.raise_alert(lambda: client, _alert(), URL, errors.append, urlopen=post)
    assert len(post.calls) == 1, "the webhook was not tried"
    assert len(errors) == 1 and "Could not save" in errors[0]


def test_client_that_cannot_connect_still_posts_then_raises():
    def no_client():
        raise OSError("connection refused")

    post = FakeUrlopen()
    with pytest.raises(OSError):
        alerts.raise_alert(no_client, _alert(), URL, lambda m: None, urlopen=post)
    assert len(post.calls) == 1


# --- the message -----------------------------------------------------------


def test_message_names_the_day_and_the_failed_checks():
    reason = alerts.failure_reason(
        ["At least 1,000,000 quotes", "Every bid is at most its ask"], "ignored"
    )
    text = alerts.alert_message("2026-12-04", reason, "abc-123", "load_option_quotes")
    assert text == (
        "Option quotes for Friday 4 December 2026 (2026-12-04) were not loaded: "
        "the day failed its quality checks, so it was not published: "
        "At least 1,000,000 quotes; Every bid is at most its ask. "
        "Dagster run abc-123 (load_option_quotes)."
    )


def test_message_leaves_out_dagsters_own_job_names():
    text = alerts.alert_message("2026-12-04", "x", "abc-123", "__ASSET_JOB")
    assert text.endswith("Dagster run abc-123.")
    assert "__ASSET_JOB" not in text


def test_message_for_an_error_carries_the_error_on_one_line():
    reason = alerts.failure_reason(
        [], "OperationalError: Error HTTPConnectionPool(host='clickhouse')\n  line 2"
    )
    assert reason == (
        "the load stopped on an error: OperationalError: "
        "Error HTTPConnectionPool(host='clickhouse') line 2"
    )


def test_message_without_any_reason():
    assert "open the run in Dagster" in alerts.failure_reason([], "  ")


def test_day_that_is_not_a_date_is_shown_as_is():
    assert alerts.describe_day("") == "an unknown day"
    assert alerts.describe_day("2026-13-40") == "2026-13-40"
    assert alerts.describe_day("2026-11-30") == "Monday 30 November 2026 (2026-11-30)"


def test_messages_fit_a_discord_post_and_keep_day_and_reason_start():
    """Any day, error and run id: the post fits Discord's 2000 characters, is
    one line, names the day, and starts the reason with the error's own start."""
    rng = random.Random(20261202)
    alphabet = "abcXYZ019 :;,.'\"\n\t-_()[]{}é漢"
    for i in range(2000):
        day = (
            dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(0, 800))
        ).isoformat()
        n = rng.choice(
            [0, 1, 50, 599, 600, 601, 1999, 2000, 5000, rng.randrange(10000)]
        )
        error = "E" + "".join(rng.choice(alphabet) for _ in range(n))
        checks = rng.choice([[], ["At least 1,000,000 quotes"] * rng.randrange(1, 200)])
        run_id = "r" * rng.choice([8, 36, 3000])
        text = alerts.alert_message(
            day, alerts.failure_reason(checks, error), run_id, "j"
        )
        assert len(text) <= alerts.MAX_MESSAGE_CHARS <= 2000, (i, len(text))
        assert "\n" not in text and "\t" not in text
        assert f"({day})" in text, (i, day)
        if not checks:
            head = " ".join(error.split())[:20]
            assert f"error: {head}" in text, (i, head)
        payload = json.loads(alerts.webhook_payload(text))
        assert payload == {"text": text, "content": text}
