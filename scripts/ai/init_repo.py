#!/usr/bin/env python3
"""Create per-repository .ai state without overwriting existing work."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

NOISE = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache",
         "build", "dist", "target", ".next", "data", "logs", "checkpoints", "runs"}


def git(repo: Path, *args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def package_json(repo: Path) -> dict:
    path = repo / "package.json"
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def detect(repo: Path) -> dict[str, object]:
    pkg = package_json(repo)
    def has(name: str) -> bool:
        return (repo / name).exists()
    stack: list[str] = []
    commands: list[str] = []
    if has("pyproject.toml") or has("requirements.txt") or has("setup.py"):
        stack.append("Python")
        venv = repo / ".venv" / "bin" / "python"
        py = str(venv) if venv.exists() else "python3"
        commands += [f"{py} -m pytest -q", "ruff check <changed files>"]
        if has("pyproject.toml"):
            text = (repo / "pyproject.toml").read_text(encoding="utf-8", errors="ignore")
            if "build-system" in text:
                commands.append("python -m build")
    if pkg:
        manager = "npm"
        for name, candidate in (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"),
                                ("bun.lockb", "bun"), ("bun.lock", "bun")):
            if has(name):
                manager = candidate
                break
        stack.append(f"Node.js ({manager})")
        scripts = pkg.get("scripts") if isinstance(pkg.get("scripts"), dict) else {}
        for name in ("test", "lint", "typecheck", "build"):
            if name in scripts:
                commands.append(f"{manager} run {name}")
    if has("Cargo.toml"):
        stack.append("Rust")
        commands += ["cargo test", "cargo clippy --all-targets --all-features"]
    if has("go.mod"):
        stack.append("Go")
        commands += ["go test ./...", "go vet ./..."]
    if has("pom.xml"):
        stack.append("Java (Maven)")
        commands += ["mvn test", "mvn verify"]
    if has("build.gradle") or has("build.gradle.kts"):
        stack.append("Java/Kotlin (Gradle)")
        commands += ["./gradlew test", "./gradlew check"]
    if has("Gemfile"):
        stack.append("Ruby")
        commands.append("bundle exec rspec")
    if has("composer.json"):
        stack.append("PHP")
        commands.append("composer test")
    return {"stack": stack or ["Not detected"], "commands": commands or ["Not detected"]}


def tree(repo: Path) -> list[str]:
    lines: list[str] = []
    try:
        entries = sorted(repo.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError:
        return lines
    for entry in entries:
        if entry.name in NOISE or (entry.name.startswith(".") and entry.name not in {".ai"}):
            continue
        lines.append(f"{entry.name}/" if entry.is_dir() else entry.name)
        if len(lines) >= 30:
            lines.append("... (truncated)")
            break
    return lines


def build_state(repo: Path, facts: dict[str, object]) -> str:
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    head = git(repo, "log", "-1", "--pretty=%h %s") or "no commits"
    stack = ", ".join(facts["stack"])
    commands = "\n".join(f"- {command}" for command in facts["commands"])
    tree_lines = "\n".join(f"  {line}" for line in tree(repo)) or "  Not detected"
    return f"""# CEO_STATE — {repo.name}

Living repository state. Read the global ~/.agents/AGENTS.md; this file only adds project facts. The live DeepAI meter and model picker are authoritative.

## Health

- Overall: bootstrap state, not yet verified by a working session.
- Last free checkpoint: never.
- Last paid audit: none.
- Engineering prompts since free checkpoint: 0 (global counter is authoritative).
- Branch: {branch}
- HEAD: {head}

## Detected stack

- {stack}
- Working directory: {repo}

## Commands

{commands}

## Top-level map

{tree_lines}

## Entry points and state contracts

- Not detected yet. Fill these in after inspecting the code.

## Architecture invariants and conventions

- Not detected yet. Add only rules actually observed in the code or docs.

## Model routing

- Owner / boss / lead: Kimi K3.1 Pro via NVIDIA NIM, native Pi Custom API Endpoint.
- Subagent (worker): DeepSeek V4.1 Flash 1017 (`deepai/deepseek-v4.1-flash`), thinking max, bounded scoped chunks.

## Theo controls

- Daily allowance: 250; routine target 100–125; soft 125; hard 175; reserve 75.
- Use ~/.agents/bin/ai-control guard before a paid call and record after it.
- The local ledger is not the official meter.

## Active owner directives

- Preserve existing conventions and uncommitted work.
- Never expose credentials or run destructive operations without explicit approval.

## Unresolved risks

- Fill in after the first real inspection.

## Recent activity

1. Bootstrap: created .ai state with the global initializer.
2. No engineering work recorded yet.

## Next actions

1. Inspect the repository and replace the Not detected sections.
2. Run the real test/lint/build commands and record the results.
3. Keep this file under 200 lines.
"""


ROADMAP = """# Roadmap

Active plans for work spanning five or more files, or an approved foundational architecture change.

## No active plan

Add a plan here before starting a five-plus-file change. Include objective, scope, file map, ordered steps, acceptance criteria, tests, risks, and status.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create per-repository .ai state")
    parser.add_argument("path", nargs="?", default=".", help="repository root (default: current directory)")
    parser.add_argument("--no-agents", action="store_true", help="do not create a missing AGENTS.md addendum")
    args = parser.parse_args(argv)
    repo = Path(args.path).expanduser().resolve()
    if not repo.is_dir():
        print(f"ERROR not a directory: {repo}")
        return 2
    ai = repo / ".ai"
    ai.mkdir(exist_ok=True)
    created: list[str] = []
    state_path = ai / "CEO_STATE.md"
    if not state_path.exists():
        state_path.write_text(build_state(repo, detect(repo)), encoding="utf-8")
        created.append(str(state_path))
    roadmap_path = ai / "ROADMAP.md"
    if not roadmap_path.exists():
        roadmap_path.write_text(ROADMAP, encoding="utf-8")
        created.append(str(roadmap_path))
    agents_path = repo / "AGENTS.md"
    if not agents_path.exists() and not args.no_agents:
        agents_path.write_text(
            f"# {repo.name} — project addendum\n\n"
            "The global operating system lives in ~/.agents/AGENTS.md. This file adds only project facts.\n\n"
            "Read .ai/CEO_STATE.md before editing. Add the detected stack, commands, entry points, invariants, "
            "and testing conventions here without replacing the global model roles or budget gates.\n",
            encoding="utf-8",
        )
        created.append(str(agents_path))
    if created:
        print("created:")
        for path in created:
            print(f"  {path}")
    else:
        print("nothing to create; existing files preserved")
    print("next: fill the detected facts, run the real checks, then update .ai/CEO_STATE.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
