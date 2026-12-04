"""Shared by the tests that run a script inside the dagster container.

The container imports pipeline/ from its built image. A test that ran against an
image older than the tree would silently test old code, so every run first checks
the two match and fails (never skips) when they do not.
"""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import uuid

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOT_PASSED = "SKIPPED, NOT PASSED: "

_EXEC = ["docker", "compose", "exec", "-T"]
_TAIL = ["dagster", "python", "-"]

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


def _exec(script, args, timeout):
    """Run a script in the container: skip (never pass) when the stack is absent,
    fail when it is there but does not finish in time."""
    if shutil.which("docker") is None:
        pytest.skip(f"{NOT_PASSED}docker not available")
    marker = uuid.uuid4().hex
    try:
        p = subprocess.run(
            _EXEC + ["-e", f"{MARKER_VAR}={marker}"] + _TAIL + [str(a) for a in args],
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
        stop = _EXEC + ["dagster", "python", "-c", STOP_SCRIPT, marker]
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
                f"the dagster container did not finish within {timeout}s; "
                "the script this test started there was stopped. "
                "Check `docker compose ps` and `docker compose logs dagster`"
            )
        pytest.fail(
            f"the dagster container did not finish within {timeout}s, and the script "
            "this test started there may still be running in the dagster container. "
            f"Stop it with: {shlex.join(stop)}   "
            "(it only kills processes tagged with this run). "
            "Also check `docker compose ps` and `docker compose logs dagster`"
        )
    out = p.stdout + p.stderr
    if 'service "dagster" is not running' in out or "no such service" in out:
        pytest.skip(f"{NOT_PASSED}stack not running")
    return p


def assert_container_runs_this_tree():
    """Fail, never skip, when the container's pipeline/ differs from the tree."""
    p = _exec(HASH_IN_CONTAINER, [], 120)
    lines = [x for x in p.stdout.splitlines() if x.startswith("HASHES ")]
    assert lines, f"could not read the container's pipeline/: {p.stderr[-500:]!r}"
    theirs = json.loads(lines[-1][len("HASHES ") :])
    mine = {}
    for name in sorted(os.listdir(os.path.join(ROOT, "pipeline"))):
        if name.endswith(".py"):
            with open(os.path.join(ROOT, "pipeline", name), "rb") as f:
                mine[name] = hashlib.sha256(f.read()).hexdigest()
    stale = sorted(
        n for n in mine.keys() | theirs.keys() if mine.get(n) != theirs.get(n)
    )
    assert not stale, (
        f"the dagster container's pipeline/ differs from the tree ({', '.join(stale)}); "
        "run `docker compose up -d --build dagster` and try again"
    )


def run_in_container(script, *args, timeout=300):
    """Run `script` (on stdin) in the dagster container, after the tree check."""
    assert_container_runs_this_tree()
    return _exec(script, args, timeout)
