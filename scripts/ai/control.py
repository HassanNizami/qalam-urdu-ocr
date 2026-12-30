#!/usr/bin/env python3
"""Local control plane for the Kimi / DeepSeek 1017 workflow.

This is deliberately small and dependency-free. It does not claim to be the
official DeepAI meter. It applies conservative local gates from the live model
catalog when that catalog is readable, and from a dated config snapshot when it
is not.

Commands:
  status                  show counters and the local Theo estimate
  price                   read live model prices from the DeepAI provider cache
  guard                   decide whether one paid call is allowed
  record                  append a paid call to the local ledger
  usage                   record a confirmed remaining allowance
  prompt                  increment the substantial-engineering counter (not simple Q&A)
  checkpoint              write a free checkpoint and reset the 10-prompt counter
  health [--dry-run]      check NVIDIA / native Pi / paid-model readiness
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

ROOT = Path(os.environ.get("AI_CONTROL_ROOT", Path.home() / ".config" / "deepai-code" / "ai")).resolve()
if (ROOT / ".ai" / "config.json").exists():
    AI = ROOT / ".ai"
elif (ROOT / "config.json").exists():
    AI = ROOT
else:
    AI = ROOT / ".ai"
CONFIG_PATH = AI / "config.json"
STATE_PATH = AI / "state.json"
USAGE_PATH = AI / "USAGE_LOG.md"
CHECKPOINTS_PATH = AI / "CHECKPOINTS.md"
HEALTH_PATH = AI / "provider_health.json"
LOCK_PATH = AI / "local" / "control.lock"

SECRET_RE = re.compile(
    r"(nvapi-[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|"
    r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})"
)


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def today() -> str:
    return dt.date.today().isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


@contextmanager
def locked() -> Any:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a+", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load_config() -> dict[str, Any]:
    config = _read_json(CONFIG_PATH)
    for key in ("theos", "paid_models", "free_models", "lead", "worker", "catalog"):
        if key not in config:
            raise ValueError(f"config is missing {key!r}")
    return config


def _default_state(config: dict[str, Any]) -> dict[str, Any]:
    daily = int(config["theos"]["daily_allowance"])
    return {
        "version": 1,
        "date": today(),
        "theos": {
            "spent_today": 0,
            "remaining_estimate": daily,
            "confirmed_remaining": None,
            "confirmed_at": None,
        },
        "prompts_since_checkpoint": 0,
        "prompts_since_audit": 0,
        "total_engineering_prompts": 0,
        "paid_calls_today": 0,
        "per_model_today": {},
        "last_free_checkpoint": None,
        "last_paid_audit": None,
        "last_health_check": None,
        "notes": "Local estimate only; not the official DeepAI meter.",
    }


def load_state(config: dict[str, Any]) -> dict[str, Any]:
    if not STATE_PATH.exists():
        return _default_state(config)
    state = _read_json(STATE_PATH)
    for key, value in _default_state(config).items():
        state.setdefault(key, value)
    daily = int(config["theos"]["daily_allowance"])
    if state.get("date") != today():
        state["date"] = today()
        state["theos"] = {
            "spent_today": 0,
            "remaining_estimate": daily,
            "confirmed_remaining": None,
            "confirmed_at": None,
        }
        state["paid_calls_today"] = 0
        state["per_model_today"] = {}
    spent = float(state["theos"].get("spent_today", 0))
    state["theos"]["remaining_estimate"] = max(0.0, daily - spent)
    return state


def save_state(state: dict[str, Any]) -> None:
    _atomic_json(STATE_PATH, state)


def _cache_dir() -> Path:
    override = os.environ.get("AI_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".deepai-code" / "caches"


def read_catalog() -> tuple[dict[str, dict[str, Any]], str]:
    """Return model metadata keyed by slug, plus the source description."""
    models: dict[str, dict[str, Any]] = {}
    sources: list[str] = []
    cache = _cache_dir()
    for filename in ("deepai.json", "deepai-deepseek.json"):
        path = cache / filename
        if not path.exists():
            continue
        try:
            data = _read_json(path)
        except Exception:
            continue
        for item in data.get("models", []):
            slug = str(item.get("slug") or "").strip()
            if not slug:
                continue
            raw = item.get("theosPerRequest")
            try:
                price = float(raw) if raw is not None else None
            except (TypeError, ValueError):
                price = None
            models[slug] = {
                "label": item.get("name") or slug,
                "price": price,
                "provider": data.get("displayName") or filename,
            }
        checked = data.get("checkedAt")
        if checked:
            sources.append(f"{filename}@{checked}")
    if models:
        return models, ", ".join(sources) or str(cache)
    return {}, "config snapshot (live cache unavailable)"


def model_price(config: dict[str, Any], model: str) -> tuple[float | None, str, str]:
    """Return (price, source, label). Prefer the live cache, then the snapshot."""
    catalog, source = read_catalog()
    entry = catalog.get(model)
    if entry and entry.get("price") is not None:
        return float(entry["price"]), source, str(entry.get("label") or model)
    for bucket in ("paid_models", "free_models"):
        spec = config.get(bucket, {}).get(model)
        if spec and spec.get("theos_per_request") is not None:
            return float(spec["theos_per_request"]), "config snapshot", str(spec.get("label") or model)
    return None, source, model


def _safe_text(value: str, label: str, limit: int = 240) -> str:
    text = " ".join(value.split())
    if SECRET_RE.search(text):
        raise ValueError(f"{label} looks like it contains a credential; refusing to store it")
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def _print_prices(config: dict[str, Any]) -> None:
    catalog, source = read_catalog()
    print(f"catalog: {source}")
    if not catalog:
        print("No live cache entries found. Falling back to the dated config snapshot.")
    order = list(config.get("paid_models", {})) + list(config.get("free_models", {}))
    seen: set[str] = set()
    for model in order:
        if model in seen:
            continue
        seen.add(model)
        price, src, label = model_price(config, model)
        shown = "unknown" if price is None else f"{price:g}"
        print(f"{model}\t{shown} Theos\t{label}\t[{src}]")


def cmd_status(args: argparse.Namespace) -> int:
    config = load_config()
    state = load_state(config)
    theat = config["theos"]
    daily = int(theat["daily_allowance"])
    spent = float(state["theos"].get("spent_today", 0))
    confirmed = state["theos"].get("confirmed_remaining")
    remaining = max(0.0, daily - spent)
    due_checkpoint = int(state.get("prompts_since_checkpoint", 0)) >= int(theat["checkpoint_every"])
    print(f"date: {state['date']}")
    print(f"local Theo estimate: spent={spent:g} remaining={remaining:g} allowance={daily} (not the official meter)")
    print(f"confirmed remaining: {'unknown' if confirmed is None else confirmed}")
    print(f"prompts since checkpoint: {state.get('prompts_since_checkpoint', 0)}/{theat['checkpoint_every']}  free checkpoint due={due_checkpoint}")
    print(f"paid calls today: {state.get('paid_calls_today', 0)}  per model: {state.get('per_model_today') or '{}'}")
    if theat.get("enforce_budget", True):
        print(f"gates: soft={theat['soft_warning']} hard={theat['hard_stop']} reserve={theat['reserve']}")
        if spent >= int(theat["hard_stop"]):
            print("state: HARD STOP — no optional paid call")
        elif spent >= int(theat["soft_warning"]):
            print("state: SOFT WARNING — no optional paid review")
        else:
            print("state: within target")
    else:
        print("quota: external; no local daily request cap")
    if args.json:
        print(json.dumps({"state": state, "config": config}, ensure_ascii=False))
    return 0


def cmd_price(args: argparse.Namespace) -> int:
    config = load_config()
    if args.model:
        price, source, label = model_price(config, args.model)
        print(json.dumps({"model": args.model, "label": label, "theos_per_request": price, "source": source, "official_meter": False}, ensure_ascii=False))
        return 0 if price is not None else 2
    _print_prices(config)
    return 0


def cmd_guard(args: argparse.Namespace) -> int:
    config = load_config()
    state = load_state(config)
    theat = config["theos"]
    model = args.model.strip()
    purpose = _safe_text(args.purpose, "purpose")
    if len(purpose) < 8:
        print("DENY reason=purpose too short; paid calls need a specific purpose")
        return 2

    price, source, label = model_price(config, model)
    if price is None:
        print(f"DENY reason=unknown price for {model}; no optional paid call without a verified price")
        return 2

    free = config.get("free_models", {}).get(model, {})
    if model in config.get("free_models", {}) and price == 0 and free.get("role") in {"lead", "worker"}:
        print(f"ALLOW model={model} price=0 source={source} label={label} free_role={free['role']}")
        return 0

    if model not in config.get("paid_models", {}):
        print(f"DENY reason={model} is not an approved paid role")
        return 2
    spec = config["paid_models"][model]
    role = str(spec.get("role", ""))
    if role == "worker":
        # The designated subagent (DeepSeek V4.1 Flash 1017, thinking max) is
        # the only cheap paid role; it is a worker, not an auditor/architect,
        # so the review/architecture kind checks and the paid-review budget
        # stops do not apply to it.
        print(f"ALLOW model={model} role=worker price={price:g} source={source} label={label}")
        print(f"purpose: {purpose}")
        print("subagent worker; thinking max; official_meter=false; verify the live allowance before sending.")
        return 0
    if args.kind == "review" and role != "auditor":
        print(f"DENY reason={model} is not the auditor")
        return 2
    if args.kind == "architecture" and role != "architect":
        print(f"DENY reason={model} is not the architect")
        return 2

    spent = float(state["theos"].get("spent_today", 0))
    confirmed = state["theos"].get("confirmed_remaining")
    daily = float(theat["daily_allowance"])
    soft = float(theat["soft_warning"])
    hard = float(theat["hard_stop"])
    reserve = float(theat["reserve"])
    enforce_budget = bool(theat.get("enforce_budget", True))
    per_day = int(state.get("per_model_today", {}).get(model, 0))
    raw_max = spec.get("max_per_day")
    max_per_day = None if raw_max in (None, 0, "") else int(raw_max)

    if enforce_budget and spent >= hard:
        print(f"DENY reason=hard stop already reached (spent={spent:g} >= {hard:g})")
        return 2
    if enforce_budget and spent + price > hard:
        print(f"DENY reason=call would breach the hard stop (spent={spent:g} + price={price:g} > {hard:g}); protect the {reserve:g}-Theo reserve")
        return 2
    if max_per_day is not None and per_day >= max_per_day:
        print(f"DENY reason=daily cap for {model} reached ({per_day}/{max_per_day})")
        return 2
    if enforce_budget and confirmed is not None and float(confirmed) < price:
        print(f"DENY reason=confirmed remaining {confirmed} < price {price:g}")
        return 2
    if enforce_budget and args.kind == "review" and spent >= soft:
        print(f"DENY reason=soft warning reached (spent={spent:g} >= {soft:g}); no optional paid review")
        return 2
    if enforce_budget and args.kind == "architecture" and spent >= soft and not args.approve:
        print("DENY reason=soft warning reached; architecture spend needs --approve")
        return 2

    projected = spent + price
    if enforce_budget:
        print(f"ALLOW model={model} role={role} price={price:g} source={source} spent={spent:g} projected={projected:g} reserve_left={daily - projected:g}")
    else:
        print(f"ALLOW model={model} role={role} price={price:g} source={source} spent={spent:g} projected={projected:g}")
    print(f"purpose: {purpose}")
    print("official_meter=false; verify the live allowance before sending.")
    return 0


def _append_usage(row: str) -> None:
    USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not USAGE_PATH.exists():
        USAGE_PATH.write_text(
            "# Paid DeepAI usage log\n\n| Date/time | Model | Purpose | Theos | Basis | Remaining after (local) |\n| --- | --- | --- | ---: | --- | ---: |\n",
            encoding="utf-8",
        )
    with USAGE_PATH.open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")


def cmd_record(args: argparse.Namespace) -> int:
    config = load_config()
    state = load_state(config)
    theat = config["theos"]
    model = args.model.strip()
    purpose = _safe_text(args.purpose, "purpose")
    if model not in config.get("paid_models", {}):
        print(f"DENY reason={model} is not an approved paid model; free calls do not belong in USAGE_LOG")
        return 2
    expected_role = "auditor" if args.kind == "review" else "architect"
    if config["paid_models"][model].get("role") != expected_role:
        print(f"DENY reason={model} is not the {expected_role}")
        return 2
    if args.cost is not None:
        price = float(args.cost)
        basis = "actual"
    else:
        price, source, _ = model_price(config, model)
        if price is None:
            print("DENY reason=no verified price; pass --cost with the actual charge")
            return 2
        basis = "estimated"
    if price <= 0:
        print("DENY reason=cost must be positive")
        return 2
    spent = float(state["theos"].get("spent_today", 0)) + price
    state["theos"]["spent_today"] = spent
    state["theos"]["remaining_estimate"] = max(0.0, float(theat["daily_allowance"]) - spent)
    state["paid_calls_today"] = int(state.get("paid_calls_today", 0)) + 1
    state["per_model_today"][model] = int(state["per_model_today"].get(model, 0)) + 1
    state["last_health_check"] = state.get("last_health_check")
    save_state(state)
    remaining = state["theos"]["remaining_estimate"]
    _append_usage(f"| {now_iso()} | {model} | {purpose} | {price:g} | {basis} | {remaining:g} |")
    print(f"RECORDED model={model} cost={price:g} basis={basis} spent_today={spent:g} remaining_estimate={remaining:g}")
    if spent >= int(theat["hard_stop"]):
        print("WARNING: local hard stop reached; stop optional paid calls and verify the official meter.")
    elif spent >= int(theat["soft_warning"]):
        print("WARNING: local soft warning reached; no optional paid reviews.")
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    config = load_config()
    state = load_state(config)
    if args.clear:
        state["theos"]["confirmed_remaining"] = None
        state["theos"]["confirmed_at"] = None
        save_state(state)
        print("cleared confirmed remaining")
        return 0
    if args.remaining is None:
        print("pass --remaining N (observed live) or --clear")
        return 2
    state["theos"]["confirmed_remaining"] = float(args.remaining)
    state["theos"]["confirmed_at"] = now_iso()
    save_state(state)
    print(f"confirmed remaining={args.remaining:g} at {state['theos']['confirmed_at']} (still not the official meter)")
    return 0


def cmd_prompt(args: argparse.Namespace) -> int:
    config = load_config()
    state = load_state(config)
    files = int(args.files)
    complex_task = bool(args.complex)
    if files <= 0 and not complex_task:
        print("NOT COUNTED: no file was changed/touched and the task was not complex.")
        return 0
    state["prompts_since_checkpoint"] = int(state.get("prompts_since_checkpoint", 0)) + 1
    state["prompts_since_audit"] = int(state.get("prompts_since_audit", 0)) + 1
    state["total_engineering_prompts"] = int(state.get("total_engineering_prompts", 0)) + 1
    save_state(state)
    every = int(config["theos"]["checkpoint_every"])
    since = state["prompts_since_checkpoint"]
    print(f"prompt counted: files={files} complex={complex_task} since_checkpoint={since}/{every} total={state['total_engineering_prompts']}")
    if since >= every:
        print("FREE CHECKPOINT DUE: write a short checkpoint before unrelated work.")
    return 0


def cmd_checkpoint(args: argparse.Namespace) -> int:
    config = load_config()
    state = load_state(config)
    count = int(state.get("prompts_since_checkpoint", 0))
    line = " ".join(f"{args.summary}".split())
    CHECKPOINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = CHECKPOINTS_PATH
    if not handle.exists():
        handle.write_text("# Checkpoints\n\n", encoding="utf-8")
    with handle.open("a", encoding="utf-8") as fh:
        fh.write(f"## {now_iso()}\n\n{line}\n\n")
    state["prompts_since_checkpoint"] = 0
    state["last_free_checkpoint"] = now_iso()
    save_state(state)
    print(f"CHECKPOINT WRITTEN prompts_covered={count} counter_reset=0")
    return 0


def _load_local_env() -> tuple[bool, str | None]:
    path = AI / ".env.local"
    if not path.exists():
        path = ROOT / ".env.local"
    if not path.exists():
        return False, "missing .env.local"
    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        return False, f".env.local permissions are {mode:o}; run chmod 600 .env.local"
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value
    return bool(os.environ.get("NVIDIA_API_KEY")), None


def _proxy_healthy(config: dict[str, Any]) -> bool:
    health = str(config.get("lead", {}).get("proxy_health") or "").strip()
    if not health:
        return False
    try:
        with urllib.request.urlopen(health, timeout=2) as response:
            return response.status == 200
    except Exception:
        return False

def cmd_health(args: argparse.Namespace) -> int:
    config = load_config()
    state = load_state(config)
    key_present, key_error = _load_local_env()
    key = os.environ.get("NVIDIA_API_KEY", "")
    pi_ok = bool(shutil.which("claude"))
    model = config["lead"].get("provider_model", config["lead"]["model"])
    model_listed = pi_ok
    proxy_ok = _proxy_healthy(config)
    result: dict[str, Any] = {
        "checked_at": now_iso(),
        "mode": "dry-run" if not args.live else "live",
        "key_present": bool(key),
        "key_file_error": key_error,
        "model": config["lead"]["model"],
        "provider_model": model,
        "base_url": config["lead"]["base_url"],
        "proxy_url": config["lead"].get("proxy_url"),
        "reasoning_effort": config["lead"].get("reasoning_effort"),
        "proxy_healthy": proxy_ok,
        "via": "proxy" if proxy_ok else "direct",
        "claude_present": pi_ok,
        "provider_model_ready": model_listed,
    }
    if not args.live:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print("NO NETWORK CALL: dry-run only. Use --live after the owner enters the key.")
        if not key_present:
            print(f"key: absent ({key_error or 'NVIDIA_API_KEY is empty'})")
        if not model_listed:
            print("warning: Claude Code binary not found on PATH")
        return 0 if model_listed else 2

    if not key_present or not key:
        print(f"BLOCKED key absent ({key_error or 'NVIDIA_API_KEY is empty'}); no network call")
        return 2

    if proxy_ok:
        url = str(config["lead"]["proxy_url"]).rstrip("/") + config["lead"].get("chat_path", "/chat/completions")
    else:
        url = config["lead"]["base_url"].rstrip("/") + config["lead"].get("chat_path", "/chat/completions")
    body = json.dumps({
        "model": config["lead"]["model"],
        "messages": [
            {"role": "system", "content": "You are a connection test. Reply with exactly OK."},
            {"role": "user", "content": "ping"},
        ],
        "max_tokens": 16,
        "temperature": 0,
        "stream": True,
    }).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    started = time.monotonic()
    status = "error"
    http_code: int | None = None
    detail = ""
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            http_code = response.status
            raw = response.read(200_000).decode("utf-8", "replace")
        content = ""
        done = False
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            if not data:
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or choices[0].get("message") or {}
                content += str(delta.get("content") or "")
        if not content and raw.lstrip().startswith("{"):
            payload = json.loads(raw)
            choices = payload.get("choices") or []
            if choices:
                content = str((choices[0].get("message") or {}).get("content") or "")
        if not content and not done:
            raise RuntimeError("NVIDIA returned 200 without streamed content")
        status = "healthy"
        detail = content.strip()[:200]
    except urllib.error.HTTPError as exc:
        http_code = exc.code
        raw = exc.read(20_000).decode("utf-8", "replace")
        try:
            parsed = json.loads(raw)
            detail = str(parsed.get("error") or parsed.get("detail") or raw)[:600]
        except Exception:
            detail = raw[:600]
        status = "blocked" if exc.code in {401, 403, 404, 429} else "error"
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"[:600]
    latency = round((time.monotonic() - started) * 1000)
    result.update({
        "status": status,
        "http_code": http_code,
        "latency_ms": latency,
        "detail": SECRET_RE.sub("[redacted]", detail),
    })
    _atomic_json(HEALTH_PATH, result)
    state["last_health_check"] = result["checked_at"]
    save_state(state)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if status == "healthy":
        print("NVIDIA: healthy. Kimi is usable through the ACP provider, subject to NVIDIA quota.")
        return 0
    print("NVIDIA: not healthy. Do not claim setup complete; report this exact status and ask the owner.")
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local control plane for the four-model workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_price = sub.add_parser("price")
    p_price.add_argument("--model")
    p_price.set_defaults(func=cmd_price)

    p_guard = sub.add_parser("guard")
    p_guard.add_argument("--model", required=True)
    p_guard.add_argument("--kind", choices=["review", "architecture"], required=True)
    p_guard.add_argument("--purpose", required=True)
    p_guard.add_argument("--approve", action="store_true", help="allow architecture spend between soft and hard")
    p_guard.set_defaults(func=cmd_guard)

    p_record = sub.add_parser("record")
    p_record.add_argument("--model", required=True)
    p_record.add_argument("--purpose", required=True)
    p_record.add_argument("--kind", choices=["review", "architecture"], required=True)
    p_record.add_argument("--cost", type=float)
    p_record.set_defaults(func=cmd_record)

    p_usage = sub.add_parser("usage")
    p_usage.add_argument("--remaining", type=float)
    p_usage.add_argument("--clear", action="store_true")
    p_usage.set_defaults(func=cmd_usage)

    p_prompt = sub.add_parser("prompt")
    p_prompt.add_argument("--files", type=int, default=0, help="number of files changed or touched")
    p_prompt.add_argument("--complex", action="store_true", help="mark a complex task even if no file count is given")
    p_prompt.set_defaults(func=cmd_prompt)

    p_checkpoint = sub.add_parser("checkpoint")
    p_checkpoint.add_argument("--summary", required=True)
    p_checkpoint.set_defaults(func=cmd_checkpoint)

    p_health = sub.add_parser("health")
    p_health.add_argument("--live", action="store_true")
    p_health.add_argument("--dry-run", action="store_true")
    p_health.set_defaults(func=cmd_health)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "health" and not args.live:
        args.dry_run = True
    try:
        if args.command in {"record", "usage", "prompt", "checkpoint", "health"}:
            with locked():
                return int(args.func(args))
        return int(args.func(args))
    except ValueError as exc:
        print(f"ERROR {exc}")
        return 2
    except FileNotFoundError as exc:
        print(f"ERROR missing file: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
