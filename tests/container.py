"""Shared by the tests that run a script inside the dagster container.

The container imports pipeline/ from its built image. A test that ran against an
image older than the tree would silently test old code, so every run first checks
the two match and fails (never skips) when they do not.
"""

import errno
import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import uuid

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOT_PASSED = "SKIPPED, NOT PASSED: "
# The one skip reason every test that needs the live stack gives, so a clone
# with no stack (GitHub's runner, a reviewer's laptop) shows a single cause.
STACK_NEEDED = "needs the running stack: docker compose up -d"
ENV_PATH = os.path.join(ROOT, ".env")

_EXEC = ["docker", "compose", "exec", "-T"]
_TAIL = ["python", "-"]

# Every script we start in the container carries this variable (children inherit
# it). The stop script kills only processes that carry our value, so it can never
# touch the dagster webserver/daemon, and it runs in the dagster container only.
MARKER_VAR = "DPI_TEST_RUN"
STOP_SCRIPT = """
import os, signal, sys
mark = (sys.argv[1]).encode()
me = os.getpid()
for pid in filter(str.isdigit, os.listdir("/proc")):
    if int(pid) == me:
        continue
    try:
        env = open(f"/proc/{pid}/environ", "rb").read().split(b"\\0")
        if (MARKER + b"=" + mark) in env:
            os.kill(int(pid), signal.SIGKILL)
            print("stopped", pid)
    except OSError:
        pass
""".replace("MARKER", repr(MARKER_VAR.encode()))

HASH_IN_CONTAINER = """
import glob, hashlib, json
print("HASHES " + json.dumps({
    f.rsplit("/", 1)[1]: hashlib.sha256(open(f, "rb").read()).hexdigest()
    for f in glob.glob("/opt/dagster/app/pipeline/*.py")}))
"""


def skip_without_stack(missing):
    """Skip, never pass, a test whose stack is not here; `missing` names the part."""
    pytest.skip(f"{NOT_PASSED}{STACK_NEEDED} ({missing})")


_NOBODY_THERE = {errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH}


def nobody_answered(ex):
    """True when `ex` means nothing is listening (connection refused, host or
    network unreachable, name not found). An answer that is an error (login
    refused, HTTP error, query error) is False: the stack is there but broken."""
    seen = set()
    stack = [ex]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, socket.gaierror):
            return True
        if isinstance(e, OSError) and e.errno in _NOBODY_THERE:
            return True
        reason = getattr(e, "reason", None)
        stack += [e.__cause__, e.__context__]
        if isinstance(reason, BaseException):
            stack.append(reason)
    return False


def skip_if_stack_absent(ex, what):
    """Skip when `ex` shows the stack is not there; otherwise raise `ex`, so a
    stack that is up but rejects the request fails with its real error."""
    if nobody_answered(ex):
        skip_without_stack(f"{what} not reachable: {type(ex).__name__}")
    raise ex


def stack_env():
    """The .env values the stack runs with. Skips when there is no .env (a fresh
    clone) or it lacks the ClickHouse login."""
    if not os.path.exists(ENV_PATH):
        skip_without_stack("no .env file")
    env = {}
    with open(ENV_PATH) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip("\"'")
    if "CLICKHOUSE_USER" not in env or "CLICKHOUSE_PASSWORD" not in env:
        skip_without_stack(".env lacks CLICKHOUSE_USER / CLICKHOUSE_PASSWORD")
    return env


def _exec(script, args, timeout, service="dagster"):
    """Run a script in a dagster container: skip (never pass) when the stack is
    absent, fail when it is there but does not finish in time."""
    if shutil.which("docker") is None:
        skip_without_stack("docker not available")
    marker = uuid.uuid4().hex
    try:
        p = subprocess.run(
            _EXEC
            + ["-e", f"{MARKER_VAR}={marker}", service]
            + _TAIL
            + [str(a) for a in args],
            input=script,
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        # A stack that is up but never answers is broken, not absent: fail.
        # Killing the local client does not stop the script inside the container.
        stop = _EXEC + [service, "python", "-c", STOP_SCRIPT, marker]
        stopped = False
        try:
            r = subprocess.run(
                stop, capture_output=True, text=True, cwd=ROOT, check=False, timeout=60
            )
            # Exit 0 also means "found nothing", so trust the script's own report.
            stopped = r.returncode == 0 and any(
                line.startswith("stopped ") for line in r.stdout.splitlines()
            )
        except (subprocess.TimeoutExpired, OSError):
            pass
        if stopped:
            pytest.fail(
                f"the {service} container did not finish within {timeout}s; "
                "the script this test started there was stopped. "
                f"Check `docker compose ps` and `docker compose logs {service}`"
            )
        pytest.fail(
            f"the {service} container did not finish within {timeout}s, and the script "
            f"this test started there may still be running in the {service} container. "
            f"Stop it with: {shlex.join(stop)}   "
            "(it only kills processes tagged with this run). "
            f"Also check `docker compose ps` and `docker compose logs {service}`"
        )
    out = p.stdout + p.stderr
    if 'service "dagster" is not running' in out or "no such service" in out:
        skip_without_stack("stack not running")
    return p


def assert_container_runs_this_tree():
    """Fail, never skip, when a Dagster container's pipeline/ differs from the tree.

    Both are checked: the webserver and the daemon, which runs every real load."""
    mine = {}
    for name in sorted(os.listdir(os.path.join(ROOT, "pipeline"))):
        if name.endswith(".py"):
            with open(os.path.join(ROOT, "pipeline", name), "rb") as f:
                mine[name] = hashlib.sha256(f.read()).hexdigest()
    for service in ("dagster", "dagster-daemon"):
        p = _exec(HASH_IN_CONTAINER, [], 120, service=service)
        lines = [x for x in p.stdout.splitlines() if x.startswith("HASHES ")]
        assert lines, (
            f"could not read the {service} container's pipeline/: {p.stderr[-500:]!r}"
        )
        theirs = json.loads(lines[-1][len("HASHES ") :])
        stale = sorted(
            n for n in mine.keys() | theirs.keys() if mine.get(n) != theirs.get(n)
        )
        assert not stale, (
            f"the {service} container's pipeline/ differs from the tree ({', '.join(stale)}); "
            "run `docker compose up -d --build dagster dagster-daemon` and try again"
        )


def run_in_container(script, *args, timeout=300):
    """Run `script` (on stdin) in the dagster container, after the tree check."""
    # Without .env compose cannot even read the stack's config (its required
    # variables are unset), so a clone with no stack would fail, not skip.
    if not os.path.exists(ENV_PATH):
        skip_without_stack("no .env file")
    assert_container_runs_this_tree()
    return _exec(script, args, timeout)
