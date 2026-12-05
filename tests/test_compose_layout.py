"""What the stack exposes, read from compose's own resolved config.

Postgres (Dagster's run and schedule history) is reachable only inside the
stack; nothing gets the host's Docker socket; every published port is bound to
127.0.0.1. Needs the docker CLI (no running stack): skipped, never passed,
without it.
"""

import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOT_PASSED = "SKIPPED, NOT PASSED: "


def services():
    if shutil.which("docker") is None:
        pytest.skip(f"{NOT_PASSED}needs the docker CLI with its compose plugin")
    # --no-interpolate: the .env values (passwords) are never read into the output.
    p = subprocess.run(
        ["docker", "compose", "config", "--format", "json", "--no-interpolate"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
        timeout=60,
    )
    assert p.returncode == 0, f"docker compose config failed: {p.stderr[-500:]}"
    return json.loads(p.stdout)["services"]


def test_postgres_publishes_no_port_and_shares_no_host_network():
    pg = services()["postgres"]
    assert not pg.get("ports"), f"postgres publishes {pg['ports']}"
    assert pg.get("network_mode") is None, f"postgres network_mode {pg['network_mode']}"


def test_no_service_mounts_the_docker_socket():
    for name, svc in services().items():
        for v in svc.get("volumes", []):
            assert "docker.sock" not in str(v.get("source", "")), (
                f"{name} mounts {v['source']}"
            )


def test_every_published_port_is_bound_to_localhost():
    published = [
        (name, p) for name, svc in services().items() for p in svc.get("ports", [])
    ]
    assert published, "no published ports found; the config was not read"
    for name, p in published:
        assert p.get("host_ip") == "127.0.0.1", f"{name} publishes {p}"


def test_both_dagster_services_share_the_image_and_the_daemon_runs_the_daemon():
    s = services()
    assert s["dagster"]["image"] == s["dagster-daemon"]["image"]
    assert s["dagster-daemon"]["command"][:2] == ["dagster-daemon", "run"]
    assert "-w" in s["dagster-daemon"]["command"]


def test_instance_config_reads_the_postgres_password_from_the_environment():
    with open(os.path.join(ROOT, "docker", "dagster", "dagster.yaml")) as f:
        text = f.read()
    assert re.search(
        r"^\s+password:\n\s+env: DAGSTER_PG_PASSWORD$", text, re.MULTILINE
    ), "dagster.yaml must take the Postgres password from DAGSTER_PG_PASSWORD"


def test_a_run_whose_process_died_is_bounded_by_a_maximum_runtime():
    # DefaultRunLauncher cannot report worker health, so run_monitoring alone
    # never fails a dead run; only max_runtime_seconds does. Shown live: kill
    # the daemon container mid-run and the run reaches FAILED within the bound.
    with open(os.path.join(ROOT, "docker", "dagster", "dagster.yaml")) as f:
        text = f.read()
    block = re.search(r"^run_monitoring:\n((?:[ ]+.*\n)+)", text, re.MULTILINE)
    assert block, "dagster.yaml has no run_monitoring block"
    m = re.search(r"^\s+max_runtime_seconds:\s*(\d+)\s*$", block.group(1), re.MULTILINE)
    assert m, (
        "run_monitoring needs max_runtime_seconds: without it a dead run stays STARTED"
    )
    assert 60 <= int(m.group(1)) <= 3600


def test_the_daemon_builds_the_same_image_so_a_fresh_up_never_pulls():
    s = services()
    assert s["dagster-daemon"]["build"] == s["dagster"]["build"]
