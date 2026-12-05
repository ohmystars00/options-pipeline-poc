"""A skip means the stack is not there; a stack that answers with an error fails.

Uses a throwaway local HTTP server standing in for ClickHouse, so it needs no
stack and never reads the real .env.
"""

import http.server
import socket
import threading

import container
import pytest
import test_publish_gate
import test_quote_shape
from container import nobody_answered


class _Refuses(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(401)
        self.end_headers()
        self.wfile.write(b"Code: 516. Authentication failed")

    do_POST = do_GET

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("CLICKHOUSE_USER=u\nCLICKHOUSE_PASSWORD=wrong\n")
    monkeypatch.setattr(container, "ENV_PATH", str(env))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _point_at(monkeypatch, module, port):
    import clickhouse_connect

    real = clickhouse_connect.get_client
    monkeypatch.setattr(
        clickhouse_connect,
        "get_client",
        lambda **kw: real(**{**kw, "host": "127.0.0.1", "port": port}),
    )


@pytest.mark.parametrize("module", [test_publish_gate, test_quote_shape])
def test_rejected_login_fails_instead_of_skipping(fake_env, monkeypatch, module):
    server = http.server.HTTPServer(("127.0.0.1", 0), _Refuses)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        _point_at(monkeypatch, module, server.server_port)
        with pytest.raises(Exception) as caught:
            module._live_client()
        assert not isinstance(caught.value, pytest.skip.Exception)
    finally:
        server.shutdown()


@pytest.mark.parametrize("module", [test_publish_gate, test_quote_shape])
def test_nothing_listening_still_skips(fake_env, monkeypatch, module):
    _point_at(monkeypatch, module, _free_port())
    with pytest.raises(pytest.skip.Exception) as caught:
        module._live_client()
    assert container.STACK_NEEDED in str(caught.value)


def test_http_error_is_not_an_absent_stack():
    import urllib.error

    ex = urllib.error.HTTPError("http://x", 401, "Unauthorized", {}, None)
    assert not nobody_answered(ex)
    assert nobody_answered(urllib.error.URLError(ConnectionRefusedError(111, "no")))
