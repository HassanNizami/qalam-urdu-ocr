"""Tests for the local AI control plane and provider wiring.

These tests never make network calls and never touch the real .ai/state.json.
The system is Kimi (owner/boss/lead) plus DeepSeek V4.1 Flash 1017 subagents;
there are no paid reviewer or architect models.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "scripts" / "ai" / "control.py"


def _make_root(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "repo"
    (root / ".ai").mkdir(parents=True)
    fixtures = ROOT / "tests" / "fixtures" / "ai"
    for name in ("config.json", "state.json", "USAGE_LOG.md"):
        shutil.copy(fixtures / name, root / ".ai" / name)
    state = json.loads((root / ".ai" / "state.json").read_text(encoding="utf-8"))
    state["date"] = dt.date.today().isoformat()
    state["theos"]["spent_today"] = 0
    state["theos"]["remaining_estimate"] = 250
    state["prompts_since_checkpoint"] = 0
    state["total_engineering_prompts"] = 0
    state["paid_calls_today"] = 0
    state["per_model_today"] = {}
    (root / ".ai" / "state.json").write_text(json.dumps(state), encoding="utf-8")
    env_file = root / ".env.local"
    env_file.write_text("NVIDIA_API_KEY=\n", encoding="utf-8")
    env_file.chmod(0o600)

    cache = tmp_path / "cache"
    cache.mkdir()
    catalog = {
        "displayName": "DeepAI",
        "checkedAt": "2026-12-05T00:00:00Z",
        "models": [
            {"slug": "deepai/gemini-4-neon", "name": "Gemini 4 Neon", "theosPerRequest": "12"},
            {"slug": "deepai/claude-fable-5-2", "name": "Claude Fable 5.2", "theosPerRequest": "20"},
            {"slug": '["deepai","deepseek-v4.1-flash"]', "name": "DeepSeek V4.1 Flash 1017", "theosPerRequest": "0"},
            {"slug": "deepai/deepseek-v4.1-flash-fast", "name": "DeepSeek V4.1 Flash 1017 Fast", "theosPerRequest": "2"},
            {"slug": "deepai/deepseek-v4.1-flash-1214", "name": "DeepSeek V4.1 Flash 1214", "theosPerRequest": "0.1"},
        ],
    }
    (cache / "deepai.json").write_text(json.dumps(catalog), encoding="utf-8")
    env = {
        **os.environ,
        "AI_CONTROL_ROOT": str(root),
        "AI_CACHE_DIR": str(cache),
        "PATH": os.environ.get("PATH", ""),
    }
    return root, env


def _run(root: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CONTROL), *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_prices_come_from_live_cache(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    result = _run(root, env, "price")
    assert result.returncode == 0, result.stderr
    assert "deepai/deepseek-v4.1-flash\t0 Theos" in result.stdout


def test_deepseek_1017_is_the_worker_role(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    result = _run(root, env, "guard", "--model", "deepai/deepseek-v4.1-flash",
                  "--kind", "review", "--purpose", "subagent worker check")
    assert result.returncode == 0, result.stdout
    assert "ALLOW" in result.stdout
    assert "free_role=worker" in result.stdout
    config = json.loads((root / ".ai" / "config.json").read_text(encoding="utf-8"))
    assert config["worker"]["app_model"] == "deepai/deepseek-v4.1-flash"
    assert config["worker"]["thinking"] == "max"


def test_no_paid_models_and_no_neon_config() -> None:
    for path in (ROOT / "tests" / "fixtures" / "ai" / "config.json",
                 Path.home() / ".config" / "deepai-code" / "ai" / "config.json"):
        if not path.exists():
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        assert config["paid_models"] == {}
        assert "auditor" not in config
        assert "architect" not in config
        assert "control_plane" not in config
        assert config["lead"]["model"] == "moonshotai/kimi-k3.1-pro"
        assert config["lead"]["reasoning_effort"] == "max"


def test_guard_denies_unknown_and_retired_models(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    for model in ("deepai/not-a-model", "deepai/deepseek-v4.1-flash-fast",
                  "deepai/gemini-4-neon", "deepai/claude-fable-5-2"):
        result = _run(root, env, "guard", "--model", model,
                      "--kind", "review", "--purpose", "not an approved model")
        assert result.returncode == 2, (model, result.stdout)
        assert "DENY" in result.stdout


def test_guard_denies_secret_like_purpose(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    purpose = "nvapi-" + "a" * 24
    result = _run(root, env, "guard", "--model", "deepai/deepseek-v4.1-flash",
                  "--kind", "review", "--purpose", purpose)
    assert result.returncode == 2
    assert "credential" in result.stdout


def test_prompt_counter_and_checkpoint_reset(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    for _ in range(10):
        result = _run(root, env, "prompt", "--files", "1")
        assert result.returncode == 0
    assert "FREE CHECKPOINT DUE" in result.stdout
    checkpoint = _run(root, env, "checkpoint", "--summary", "tests and diff reviewed")
    assert checkpoint.returncode == 0
    state = json.loads((root / ".ai" / "state.json").read_text(encoding="utf-8"))
    assert state["prompts_since_checkpoint"] == 0
    assert state["total_engineering_prompts"] == 10
    assert "tests and diff reviewed" in (root / ".ai" / "CHECKPOINTS.md").read_text(encoding="utf-8")


def test_prompt_without_file_change_is_not_counted(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    result = _run(root, env, "prompt")
    assert result.returncode == 0
    assert "NOT COUNTED" in result.stdout
    state = json.loads((root / ".ai" / "state.json").read_text(encoding="utf-8"))
    assert state["total_engineering_prompts"] == 0


def test_complex_prompt_is_counted(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    result = _run(root, env, "prompt", "--complex")
    assert result.returncode == 0
    assert "prompt counted" in result.stdout
    state = json.loads((root / ".ai" / "state.json").read_text(encoding="utf-8"))
    assert state["total_engineering_prompts"] == 1


def test_health_dry_run_does_not_need_a_key(tmp_path: Path) -> None:
    root, env = _make_root(tmp_path)
    result = _run(root, env, "health", "--dry-run")
    assert "NO NETWORK CALL" in result.stdout
    assert "key_present" in result.stdout


def test_agents_use_live_model_roles() -> None:
    for path in (ROOT / "AGENTS.md", Path.home() / ".agents" / "AGENTS.md"):
        agents = path.read_text(encoding="utf-8")
        assert "deepseek-v4.1-flash" in agents
        assert "deepai/deepseek-v4.1-flash" in agents
        lowered = agents.lower()
        assert "gemini-4-neon" not in lowered
        assert "claude-fable-5-2" not in lowered
        assert "neon-state" not in lowered
        assert "auditor" not in lowered


def test_init_repo_creates_state_without_overwrite(tmp_path: Path) -> None:
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    first = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ai" / "init_repo.py"), str(repo)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert first.returncode == 0, first.stderr
    assert (repo / ".ai" / "CEO_STATE.md").exists()
    assert (repo / ".ai" / "ROADMAP.md").exists()
    state = (repo / ".ai" / "CEO_STATE.md").read_text(encoding="utf-8")
    assert "Python" in state
    assert "Gemini 4 Neon" not in state
    state_before = state
    second = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ai" / "init_repo.py"), str(repo)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert second.returncode == 0
    assert (repo / ".ai" / "CEO_STATE.md").read_text(encoding="utf-8") == state_before


def test_secret_files_are_ignored() -> None:
    for rel in (".env.local", ".ai/local/control.lock"):
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ignored.returncode == 0, rel
    sample = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "NVIDIA_API_KEY=\n" in sample
    assert "nvapi-" not in sample
