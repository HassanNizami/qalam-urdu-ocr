#!/usr/bin/env python3
"""Small local rate-limit proxy for the NVIDIA Kimi endpoint.

Native Pi talks to this proxy instead of NVIDIA directly. The proxy serializes
request starts and enforces a minimum interval between upstream Kimi calls,
which prevents tool-call bursts from hitting the NVIDIA RPM limit. It streams
SSE responses through, retries only 429/5xx with bounded backoff, and never logs
keys or request bodies.
"""

from __future__ import annotations

import json
import os
import queue
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HOST = os.environ.get("KIMI_PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("KIMI_PROXY_PORT", "43117"))
MIN_INTERVAL = float(os.environ.get("KIMI_MIN_INTERVAL_S", "1.5"))
MAX_RETRIES = int(os.environ.get("KIMI_MAX_RETRIES", "8"))
RETRY_BASE = float(os.environ.get("KIMI_RETRY_BASE_S", "4.0"))
# NVIDIA returns 503 "upstream_error" in 15-20s clusters; a retry inside that
# cluster always fails too. Spread retries with jitter over a longer window so
# the next attempt lands after the burst instead of inside it.
RETRY_JITTER = float(os.environ.get("KIMI_RETRY_JITTER_S", "5.0"))
RETRY_CAP = float(os.environ.get("KIMI_RETRY_CAP_S", "60.0"))
RATE_LIMIT_COOLDOWN = float(os.environ.get("KIMI_429_COOLDOWN_S", "20.0"))
# A max-reasoning Kimi reply can legitimately wait well over a minute before
# the first byte; the old hard 300s socket timeout turned those long thinks
# into TimeoutError retries that burned more RPM. Keep it configurable and
# long so a slow-but-valid response is never killed mid-think.
UPSTREAM_TIMEOUT = float(os.environ.get("KIMI_UPSTREAM_TIMEOUT_S", "120.0"))
# Total time one client request may spend in the retry loop before returning an
# error. Without this a dead upstream that 504s after 5 minutes per attempt
# keeps a Kimi turn "thinking" for ~45 minutes.
RETRY_DEADLINE = float(os.environ.get("KIMI_RETRY_DEADLINE_S", "180.0"))
# omp's HTTP client aborts a request that has not produced response headers
# within 300s. Send SSE headers immediately and emit comment keepalives while
# the upstream retry loop is still running so the client waits instead of
# reporting "Request timed out."; keepalives also reset the client body timeout.
KEEPALIVE_INTERVAL = float(os.environ.get("KIMI_KEEPALIVE_S", "10.0"))
MODEL = "moonshotai/kimi-k3.1-pro"
UPSTREAM = "https://integrate.api.nvidia.com/v1/chat/completions"
LOG_PATH = Path.home() / ".config" / "deepai-code" / "ai" / "kimi_proxy.log"

_lock = threading.Lock()
_next_at = 0.0
_log_fh: Any = None
_key = ""


def log(message: str) -> None:
    global _log_fh
    if _log_fh is None:
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            _log_fh = os.fdopen(fd, "a", encoding="utf-8")
        except OSError:
            return
    _log_fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")
    _log_fh.flush()


def load_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if key:
        return key
    env_file = Path.home() / ".config" / "deepai-code" / "ai" / ".env.local"
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("NVIDIA_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def wait_for_slot() -> None:
    """Serialize request starts and hold a minimum gap between them."""
    global _next_at
    with _lock:
        now = time.monotonic()
        delay = _next_at - now
        if delay > 0:
            time.sleep(delay)
        _next_at = time.monotonic() + MIN_INTERVAL


def retry_delay(headers: Any, attempt: int) -> float:
    raw = headers.get("Retry-After") if headers is not None else None
    if raw:
        try:
            return max(1.0, min(120.0, float(raw)))
        except ValueError:
            pass
    # Exponential backoff with full jitter, capped so a burst of 503s is
    # ridden out over a couple of minutes rather than failing the client turn.
    backoff = min(RETRY_CAP, RETRY_BASE * (2 ** attempt))
    return backoff / 2 + random.uniform(0, backoff / 2 + RETRY_JITTER)


def _client_gone_error() -> tuple[int, str, bytes]:
    return (499, "application/json", json.dumps({
        "error": {"message": "client disconnected; retry loop cancelled", "type": "client_disconnected"}
    }).encode())


def _wait_or_cancel(delay: float, cancel: threading.Event | None) -> bool:
    """Sleep for delay unless the client disconnects; True means cancelled."""
    if cancel is None:
        time.sleep(delay)
        return False
    return cancel.wait(delay)


def _timeout_error() -> tuple[int, str, bytes]:
    return (504, "application/json", json.dumps({
        "error": {"message": "upstream did not respond before the retry deadline", "type": "upstream_timeout"}
    }).encode())


def open_upstream(
    body: bytes,
    auth: str,
    cancel: threading.Event | None = None,
) -> tuple[Any, tuple[int, str, bytes] | None]:
    last_error: tuple[int, str, bytes] | None = None
    deadline = time.monotonic() + RETRY_DEADLINE
    for attempt in range(MAX_RETRIES + 1):
        if cancel is not None and cancel.is_set():
            log(f"upstream=cancelled attempt={attempt + 1} reason=client_disconnected")
            return None, _client_gone_error()
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            log(f"upstream=deadline attempt={attempt} reason=retry_budget_exhausted")
            return None, last_error or _timeout_error()
        wait_for_slot()
        if cancel is not None and cancel.is_set():
            log(f"upstream=cancelled attempt={attempt + 1} reason=client_disconnected")
            return None, _client_gone_error()
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            log(f"upstream=deadline attempt={attempt} reason=retry_budget_exhausted")
            return None, last_error or _timeout_error()
        request = urllib.request.Request(
            UPSTREAM,
            data=body,
            method="POST",
            headers={
                "Authorization": auth,
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json",
            },
        )
        started = time.monotonic()
        log(f"dispatch attempt={attempt + 1} model={MODEL}")
        try:
            response = urllib.request.urlopen(
                request, timeout=min(UPSTREAM_TIMEOUT, max(1.0, remaining))
            )
            log(
                f"upstream=200 attempt={attempt + 1} "
                f"waited_ms={round((time.monotonic() - started) * 1000)}"
            )
            return response, None
        except urllib.error.HTTPError as exc:
            raw = exc.read(200_000)
            last_error = (exc.code, exc.headers.get("Content-Type", "application/json"), raw)
            log(f"upstream={exc.code} attempt={attempt + 1} retry={exc.code in {429, 500, 502, 503, 504} and attempt < MAX_RETRIES}")
            if exc.code in {429, 500, 502, 503, 504} and attempt < MAX_RETRIES:
                delay = retry_delay(exc.headers, attempt)
                if exc.code == 429:
                    # A burst of 429s means the RPM window is exhausted; pause all
                    # new Kimi starts, not just this retry.
                    global _next_at
                    # Hold every new Kimi start at least as long as both the
                    # configured cooldown and any Retry-After the upstream gave.
                    with _lock:
                        _next_at = max(
                            _next_at, time.monotonic() + max(RATE_LIMIT_COOLDOWN, delay)
                        )
                if time.monotonic() + delay >= deadline:
                    log(f"upstream=deadline attempt={attempt + 1} reason=retry_budget_exhausted")
                    return None, last_error
                if _wait_or_cancel(delay, cancel):
                    log(f"upstream=cancelled attempt={attempt + 1} reason=client_disconnected")
                    return None, _client_gone_error()
                continue
            return None, last_error
        except Exception as exc:
            if isinstance(exc, TimeoutError):
                last_error = (504, "application/json", json.dumps({
                    "error": {"message": "NVIDIA Kimi upstream timed out with no response", "type": "upstream_timeout"}
                }).encode())
                log(f"upstream=timeout attempt={attempt + 1} after_ms={round((time.monotonic() - started) * 1000)}")
            else:
                last_error = (502, "application/json", json.dumps({
                    "error": {"message": f"local proxy transport error: {type(exc).__name__}", "type": "proxy_error"}
                }).encode())
                log(f"upstream=transport_error attempt={attempt + 1} type={type(exc).__name__}")
            if attempt < MAX_RETRIES:
                # Back off before re-dispatching a timed-out/transported request
                # so retries do not themselves flood the NVIDIA RPM window.
                delay = max(retry_delay(None, attempt), MIN_INTERVAL)
                if time.monotonic() + delay >= deadline:
                    log(f"upstream=deadline attempt={attempt + 1} reason=retry_budget_exhausted")
                    return None, last_error
                if _wait_or_cancel(delay, cancel):
                    log(f"upstream=cancelled attempt={attempt + 1} reason=client_disconnected")
                    return None, _client_gone_error()
                continue
            return None, last_error
    return None, last_error


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _local(self) -> bool:
        return self.client_address[0] in {"127.0.0.1", "::1"}

    def do_GET(self) -> None:
        if not self._local():
            self._json(403, {"error": "local only"})
            return
        if self.path.split("?", 1)[0] != "/health":
            self._json(404, {"error": "not found"})
            return
        self._json(200, {
            "ok": True,
            "model": MODEL,
            "min_interval_s": MIN_INTERVAL,
            "upstream_timeout_s": UPSTREAM_TIMEOUT,
            "retry_deadline_s": RETRY_DEADLINE,
            "keepalive_s": KEEPALIVE_INTERVAL,
            "max_retries": MAX_RETRIES,
            "key_present": bool(_key),
            "reasoning_effort": os.environ.get("KIMI_REASONING_EFFORT", "max").strip().lower(),
        })

    def _read_body(self) -> bytes | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 5_000_000:
            self._json(411, {"error": "content length required"})
            return None
        return self.rfile.read(length)

    def do_POST(self) -> None:
        if not self._local():
            self._json(403, {"error": "local only"})
            return
        path = self.path.split("?", 1)[0]
        if path not in {"/v1/chat/completions", "/chat/completions"}:
            self._json(404, {"error": "not found"})
            return
        body = self._read_body()
        if body is None:
            return
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid json"})
            return
        if payload.get("model") != MODEL:
            self._json(400, {"error": f"only {MODEL} is allowed"})
            return
        effort = os.environ.get("KIMI_REASONING_EFFORT", "max").strip().lower()
        if effort in {"low", "high", "max"}:
            payload["reasoning_effort"] = effort
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        auth = self.headers.get("Authorization", "")
        if not auth:
            if not _key:
                self._json(401, {"error": "NVIDIA_API_KEY not configured"})
                return
            auth = f"Bearer {_key}"
        if payload.get("stream"):
            self._stream(body, auth)
            return
        response, error = open_upstream(body, auth)
        if error is not None:
            self._upstream_error(error)
            return
        assert response is not None
        self._emit_upstream(response)

    def _upstream_error(self, error: tuple[int, str, bytes]) -> None:
        code, _content_type, raw = error
        # Never forward an error body as SSE: the client parses SSE and
        # reports a misleading "malformed server-sent event JSON".
        try:
            detail = json.loads(raw)
        except Exception:
            detail = {"error": raw.decode("utf-8", "replace")[:1000]}
        self._json(code, {"error": "upstream_error", "status": code, "detail": detail})

    def _sse_error(self, error: tuple[int, str, bytes]) -> None:
        code, _content_type, raw = error
        try:
            detail = json.loads(raw)
        except Exception:
            detail = raw.decode("utf-8", "replace")[:1000]
        payload = {
            "error": {
                "message": f"upstream_error status={code}",
                "type": "upstream_error",
                "code": str(code),
                "detail": detail,
            }
        }
        event = b"data: " + json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
        try:
            self.wfile.write(event)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log("client_disconnected")

    def _emit_upstream(self, response: Any) -> None:
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" not in content_type.lower():
            raw = response.read()
            try:
                payload = json.loads(raw)
            except Exception:
                payload = {"error": raw.decode("utf-8", "replace")[:1000]}
            self._json(response.status, payload)
            response.close()
            return
        self._relay_sse(response, content_type)

    def _stream(self, body: bytes, auth: str) -> None:
        """Open the SSE response to the client immediately, then wait upstream.

        omp aborts when no response headers arrive for 300s; sending headers and
        comment keepalives keeps the client turn alive while the proxy retries.
        If the client disconnects, the retry loop is cancelled so stale
        requests do not keep hitting NVIDIA.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log("client_disconnected_before_upstream")
            return
        cancel = threading.Event()
        result: queue.Queue[tuple[Any, tuple[int, str, bytes] | None]] = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                result.put(open_upstream(body, auth, cancel))
            except Exception as exc:  # pragma: no cover - defensive
                result.put((None, (502, "application/json", json.dumps({
                    "error": {"message": f"local proxy error: {type(exc).__name__}", "type": "proxy_error"}
                }).encode())))

        threading.Thread(target=worker, daemon=True).start()
        while True:
            try:
                response, error = result.get(timeout=KEEPALIVE_INTERVAL)
                break
            except queue.Empty:
                try:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    cancel.set()
                    log("client_disconnected_keepalive")
                    return
        if error is not None:
            self._sse_error(error)
            return
        assert response is not None
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" in content_type.lower():
            self._relay_sse(response, content_type)
            return
        raw = response.read()
        response.close()
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"error": raw.decode("utf-8", "replace")[:1000]}
        event = b"data: " + json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
        try:
            self.wfile.write(event)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log("client_disconnected")

    def _relay_sse(self, response: Any, content_type: str) -> None:
        def synthetic_finish() -> bytes:
            payload = {
                "id": "proxy-finish",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            return b"data: " + json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n\n"

        saw_finish = False
        saw_done = False
        try:
            while True:
                line = response.readline()
                if not line:
                    break
                if line.startswith(b"data:"):
                    raw = line[5:].strip()
                    if raw == b"[DONE]":
                        if not saw_finish:
                            self.wfile.write(synthetic_finish())
                            log("stream_missing_finish_reason repaired")
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        saw_done = True
                        break
                    try:
                        event = json.loads(raw)
                        choices = event.get("choices") if isinstance(event, dict) else None
                        if isinstance(choices, list) and any(isinstance(c, dict) and c.get("finish_reason") for c in choices):
                            saw_finish = True
                    except Exception:
                        pass
                self.wfile.write(line)
                self.wfile.flush()
            if not saw_done:
                if not saw_finish:
                    self.wfile.write(synthetic_finish())
                    log("stream_closed_without_finish_reason repaired")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log("client_disconnected")
        except (TimeoutError, OSError) as exc:
            log(f"upstream_stream_error type={type(exc).__name__}")
            try:
                self.wfile.write(synthetic_finish())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception:
                log("client_disconnected")
        finally:
            response.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    global _key
    _key = load_key()
    if not _key:
        log("startup=no_key")
    log(
        f"startup host={HOST} port={PORT} interval={MIN_INTERVAL} "
        f"timeout={UPSTREAM_TIMEOUT} max_retries={MAX_RETRIES}"
    )
    server = Server((HOST, PORT), Handler)
    print(f"kimi-proxy listening on http://{HOST}:{PORT} interval={MIN_INTERVAL}s", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
