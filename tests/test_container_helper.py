"""The container helper reports a hung run as a failure, never as a skip."""

import json
import subprocess

import container
import pytest


def test_a_container_run_that_hangs_fails(monkeypatch):
    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])

    monkeypatch.setattr(container.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(container.subprocess, "run", hang)
    with pytest.raises(pytest.fail.Exception, match="did not finish within 7s"):
        container._exec("print(1)", [], 7)


def test_a_hung_run_is_stopped_in_the_container_and_the_failure_says_so(monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, "stopped 42\n", "")

    monkeypatch.setattr(container.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(container.subprocess, "run", run)
    with pytest.raises(pytest.fail.Exception, match="was stopped"):
        container._exec("print(1)", [], 7)
    first, second = calls[0][0], calls[1][0]
    # The marker tagged on the first run is the only thing the stop looks for.
    marker = first[first.index("-e") + 1]
    assert marker.startswith(container.MARKER_VAR + "=")
    assert marker.split("=", 1)[1] in second
    assert "dagster" in second and "exec" in second
    assert "python" in second


@pytest.mark.parametrize(
    "stop_result",
    [
        subprocess.CompletedProcess([], 0, "", ""),  # exit 0, killed nothing
        subprocess.CompletedProcess([], 1, "stopped 42\n", "boom"),  # stop failed
    ],
)
def test_a_stop_that_killed_nothing_does_not_claim_it_stopped(monkeypatch, stop_result):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
        return stop_result

    monkeypatch.setattr(container.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(container.subprocess, "run", run)
    with pytest.raises(pytest.fail.Exception, match="may still be running") as e:
        container._exec("print(1)", [], 7)
    assert "docker compose exec" in str(e.value)
    assert "was stopped" not in str(e.value)


def test_a_hung_run_that_cannot_be_stopped_says_what_to_run(monkeypatch):
    def run(cmd, **kwargs):
        if "-e" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

    monkeypatch.setattr(container.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(container.subprocess, "run", run)
    with pytest.raises(pytest.fail.Exception, match="may still be running") as e:
        container._exec("print(1)", [], 7)
    assert "docker compose exec" in str(e.value)
    assert "docker compose restart dagster" not in str(e.value)


def test_the_stop_script_only_matches_the_tagged_process():
    import os
    import subprocess as sp
    import sys
    import time

    marker = "abc123"
    env = dict(os.environ, **{container.MARKER_VAR: marker})
    tagged = sp.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env=env)
    other = sp.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        time.sleep(0.3)
        sp.run([sys.executable, "-c", container.STOP_SCRIPT, marker], check=True)
        time.sleep(0.3)
        assert tagged.poll() is not None
        assert other.poll() is None
    finally:
        tagged.kill()
        other.kill()


def _fake_exec(hashes_by_service):
    def fake(script, args, timeout, service="dagster"):
        out = "HASHES " + json.dumps(hashes_by_service[service]) + "\n"
        return subprocess.CompletedProcess([], 0, out, "")

    return fake


def _tree_hashes():
    import hashlib
    import os

    d = os.path.join(container.ROOT, "pipeline")
    return {
        n: hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest()
        for n in os.listdir(d)
        if n.endswith(".py")
    }


def test_a_daemon_on_older_code_than_the_tree_is_refused(monkeypatch):
    mine = _tree_hashes()
    old = dict(mine, **{min(mine): "0" * 64})
    monkeypatch.setattr(
        container, "_exec", _fake_exec({"dagster": mine, "dagster-daemon": old})
    )
    with pytest.raises(AssertionError, match="dagster-daemon.*differs") as e:
        container.assert_container_runs_this_tree()
    assert "docker compose up -d --build dagster dagster-daemon" in str(e.value)


def test_both_containers_on_the_tree_pass(monkeypatch):
    mine = _tree_hashes()
    monkeypatch.setattr(
        container, "_exec", _fake_exec({"dagster": mine, "dagster-daemon": mine})
    )
    container.assert_container_runs_this_tree()
