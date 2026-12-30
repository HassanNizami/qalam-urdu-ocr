"""Tests for the Kimi proxy helpers (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PROXY = Path(__file__).resolve().parents[1] / "scripts" / "ai" / "kimi_proxy.py"


@pytest.fixture(scope="module")
def proxy():
    spec = importlib.util.spec_from_file_location("kimi_proxy_under_test", PROXY)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_kimi_model_and_retry_budget(proxy) -> None:
    assert proxy.MODEL == "moonshotai/kimi-k3.1-pro"
    assert proxy.MAX_RETRIES >= 4
    assert proxy.RETRY_CAP >= proxy.RETRY_BASE


def test_retry_delay_is_jittered_and_capped(proxy) -> None:
    samples = [proxy.retry_delay(None, 8) for _ in range(50)]
    assert all(0 < value <= proxy.RETRY_CAP + proxy.RETRY_JITTER for value in samples)
    assert len(set(round(value, 3) for value in samples)) > 1


def test_retry_after_header_is_honored(proxy) -> None:
    assert proxy.retry_delay({"Retry-After": "30"}, 0) == 30.0
    assert proxy.retry_delay({"Retry-After": "9999"}, 0) <= 120.0


def test_no_neon_route_in_proxy(proxy) -> None:
    source = PROXY.read_text(encoding="utf-8").lower()
    assert "neon" not in source
    assert not hasattr(proxy, "neon_request")


class _FakeSSE:
    def __init__(self) -> None:
        self.headers = {"Content-Type": "text/event-stream"}
        self.status = 200
        self._lines = [
            b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n',
            b"data: [DONE]\n",
        ]

    def readline(self) -> bytes:
        return self._lines.pop(0) if self._lines else b""

    def close(self) -> None:
        return None


def _start_proxy(proxy, monkeypatch, fake):
    import threading

    monkeypatch.setattr(proxy, "KEEPALIVE_INTERVAL", 0.05)
    monkeypatch.setattr(proxy, "open_upstream", fake)
    monkeypatch.setattr(proxy, "_key", "test")
    server = proxy.Server(("127.0.0.1", 0), proxy.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_stream_sends_keepalive_while_upstream_retries(proxy, monkeypatch) -> None:
    import threading
    import time
    import urllib.request

    release = threading.Event()

    def fake(body, auth, cancel=None):
        release.wait(1.0)
        return _FakeSSE(), None

    server, thread = _start_proxy(proxy, monkeypatch, fake)
    try:
        port = server.server_address[1]
        body = b'{"model":"moonshotai/kimi-k3.1-pro","messages":[{"role":"user","content":"hi"}],"stream":true}'
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer x"},
        )
        started = time.monotonic()
        response = urllib.request.urlopen(request, timeout=5)
        assert response.status == 200
        lines = []
        for _ in range(6):
            line = response.readline()
            if not line:
                break
            lines.append(line)
            if b"keepalive" in line:
                break
        assert time.monotonic() - started < 1.0
        assert any(b"keepalive" in line for line in lines)
        release.set()
        rest = response.read()
        assert b"[DONE]" in rest
        response.close()
    finally:
        server.shutdown()
        server.server_close()


def test_stream_client_disconnect_cancels_retry(proxy, monkeypatch) -> None:
    import socket
    import time

    cancelled = []

    def fake(body, auth, cancel=None):
        if cancel is not None and cancel.wait(2.0):
            cancelled.append(True)
            return None, (499, "application/json", b'{"error":{"message":"client disconnected"}}')
        return _FakeSSE(), None

    server, thread = _start_proxy(proxy, monkeypatch, fake)
    try:
        port = server.server_address[1]
        body = b'{"model":"moonshotai/kimi-k3.1-pro","messages":[],"stream":true}'
        raw = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nAuthorization: Bearer x\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode() + body
        sock = socket.create_connection(("127.0.0.1", port), timeout=2)
        sock.sendall(raw)
        sock.recv(64)
        sock.close()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not cancelled:
            time.sleep(0.02)
        assert cancelled == [True]
    finally:
        server.shutdown()
        server.server_close()


class _FakeJSON:
    def __init__(self) -> None:
        self.headers = {"Content-Type": "application/json"}
        self.status = 200
        self._raw = b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}'

    def read(self) -> bytes:
        return self._raw

    def close(self) -> None:
        return None


def test_non_stream_request_returns_json_not_sse(proxy, monkeypatch) -> None:
    import json
    import urllib.request

    def fake(body, auth, cancel=None):
        return _FakeJSON(), None

    server, thread = _start_proxy(proxy, monkeypatch, fake)
    try:
        port = server.server_address[1]
        body = b'{"model":"moonshotai/kimi-k3.1-pro","messages":[],"stream":false}'
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer x"},
        )
        response = urllib.request.urlopen(request, timeout=5)
        assert response.status == 200
        assert "application/json" in response.headers.get("Content-Type", "")
        payload = json.loads(response.read())
        assert payload["choices"][0]["message"]["content"] == "ok"
        response.close()
    finally:
        server.shutdown()
        server.server_close()


def test_retry_deadline_bounds_waiting(proxy, monkeypatch) -> None:
    import time

    monkeypatch.setattr(proxy, "RETRY_DEADLINE", 0.01)
    started = time.monotonic()
    response, error = proxy.open_upstream(b"{}", "Bearer x")
    assert response is None
    assert error is not None and error[0] == 504
    assert time.monotonic() - started < 1.0
