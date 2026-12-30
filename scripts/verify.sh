#!/usr/bin/env bash
# verify.sh — repository checks for the Kimi/DeepSeek 1017 workflow.
#
#   exit 0 = all checks passed
#   exit 1 = at least one check failed; read the printed log
#
# Writes a filtered diff and logs under .git/verify. Never touches data/ or logs/.

set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

GIT_DIR="$(git rev-parse --git-dir 2>/dev/null || true)"
if [[ -z "$GIT_DIR" ]]; then
  ART="${TMPDIR:-/tmp}/verify-$$"
elif [[ "$GIT_DIR" = /* ]]; then
  ART="$GIT_DIR/verify"
else
  ART="$ROOT/$GIT_DIR/verify"
fi
mkdir -p "$ART" 2>/dev/null || ART="${TMPDIR:-/tmp}/verify-$$"
mkdir -p "$ART"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$ART/run.lock"
  if ! flock -n 9; then
    echo "verify: another run holds $ART/run.lock; refusing to overlap" >&2
    exit 3
  fi
fi

LOG="$ART/last.log"
DIFF="$ART/last.diff"
STAT="$ART/last.stat"
: > "$LOG"
say() { printf '%s\n' "$*" | tee -a "$LOG"; }

DIFF_FILTER=(-- . ':!*lock*' ':!*.lock' ':!*.svg' ':!*.min.*' ':!dist/*' ':!build/*'
  ':!data/*' ':!logs/*' ':!*.jsonl' ':!*.parquet' ':!*.safetensors' ':!*.ckpt'
  ':!*.pt' ':!*.pth' ':!*.bin' ':!*.onnx' ':!*.npz' ':!*.npy')
EXCLUDES=(':(exclude)data' ':(exclude)data/**' ':(exclude)logs' ':(exclude)logs/**'
  ':(exclude)build' ':(exclude)build/**' ':(exclude)dist' ':(exclude)dist/**'
  ':(exclude)*.jsonl' ':(exclude)*.parquet' ':(exclude)*.safetensors'
  ':(exclude)*.ckpt' ':(exclude)*.pt' ':(exclude)*.pth' ':(exclude)*.bin'
  ':(exclude)*.onnx' ':(exclude)*.npz' ':(exclude)*.npy' ':(exclude)*.zip')

FAILED=()
FIRST_FAIL_LOG=""
CHANGED_PY=()

# ---- filtered diff ---------------------------------------------------------
: > "$DIFF"; : > "$STAT"
if [[ -n "$GIT_DIR" ]]; then
  IDX="$ART/verify.index"
  cp "$(git rev-parse --git-path index)" "$IDX" 2>/dev/null || git read-tree HEAD
  export GIT_INDEX_FILE="$IDX"
  git add -N -- . "${EXCLUDES[@]}" 2>/dev/null
  git diff HEAD "${DIFF_FILTER[@]}" > "$DIFF" 2>/dev/null
  git diff --stat HEAD "${DIFF_FILTER[@]}" > "$STAT" 2>/dev/null
  while IFS= read -r f; do [[ -n "$f" ]] && CHANGED_PY+=("$f"); done \
    < <(git diff --name-only --diff-filter=ACMR HEAD -- '*.py')
  unset GIT_INDEX_FILE
  rm -f "$IDX"
  say "diff: $(wc -l < "$DIFF") lines vs HEAD -> $DIFF"
else
  say "git: no repository; diff skipped"
fi

# ---- JSON syntax -----------------------------------------------------------
JSON_FAIL=0
for f in .ai/config.json .ai/state.json; do
  if [[ -f "$f" ]]; then
    if python3 -m json.tool "$f" >/dev/null 2>&1; then
      say "PASS  json $f"
    else
      say "FAIL  json $f"
      JSON_FAIL=1
    fi
  fi
done
if (( JSON_FAIL )); then FAILED+=("json"); FIRST_FAIL_LOG="$LOG"; fi

# ---- secret scan -----------------------------------------------------------
if python3 - "$DIFF" ".env.example" >"$ART/secrets.log" 2>&1 <<'PY'
import re, sys
diff_path, env_example = sys.argv[1:3]
pat = re.compile(r"(nvapi-[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})")
hits = []
with open(diff_path, errors="ignore") as fh:
    current = ""
    for line in fh:
        if line.startswith("+++ "):
            current = line[6:].strip().removeprefix("b/")
        elif line.startswith("+") and not line.startswith("+++") and pat.search(line):
            hits.append(f"{current}: <redacted-key-like-token>")
try:
    example = open(env_example, encoding="utf-8").read()
    for line in example.splitlines():
        if line.startswith("NVIDIA_API_KEY=") and line.split("=", 1)[1].strip():
            hits.append(".env.example: NVIDIA_API_KEY is not blank")
except FileNotFoundError:
    pass
if hits:
    print("secret-like token or non-blank tracked credential field:")
    for hit in hits[:10]:
        print(hit)
    sys.exit(1)
PY
then
  say "PASS  secrets (no key-like token in added lines; .env.example blank)"
else
  say "FAIL  secrets"
  FAILED+=("secrets")
  [[ -z "$FIRST_FAIL_LOG" ]] && FIRST_FAIL_LOG="$ART/secrets.log"
fi

# ---- escape-hatch scan -----------------------------------------------------
if python3 - "$DIFF" >"$ART/guardrails.log" 2>&1 <<'PY'
import re, sys
pat = re.compile(r"(: any\b|as any\b|@ts-ignore|@ts-expect-error|eslint-disable|type: ignore|# noqa)")
code = re.compile(r"\.(pyi?|m?js|cjs|tsx?|jsx|go|rs|rb|php|java|kt|sh)$")
hits, current = [], ""
with open(sys.argv[1], errors="ignore") as fh:
    for line in fh:
        if line.startswith("+++ "):
            current = line[6:].strip().removeprefix("b/")
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        if not code.search(current):
            continue
        if pat.search(line):
            hits.append(f"{current}: {line.rstrip()[:160]}")
if hits:
    print("forbidden escape hatch in added code lines:")
    for hit in hits[:10]:
        print(hit)
    sys.exit(1)
PY
then
  say "PASS  guardrails (no escape hatches in added code)"
else
  say "FAIL  guardrails (escape hatch detected)"
  FAILED+=("guardrails")
  [[ -z "$FIRST_FAIL_LOG" ]] && FIRST_FAIL_LOG="$ART/guardrails.log"
fi

# ---- ruff on changed Python ------------------------------------------------
RUFF=""
for candidate in "$ROOT/../.venv/bin/ruff" "$ROOT/.venv/bin/ruff"; do
  [[ -x "$candidate" ]] && RUFF="$candidate" && break
done
[[ -z "$RUFF" ]] && RUFF="$(command -v ruff 2>/dev/null || true)"
if [[ -n "$RUFF" && ${#CHANGED_PY[@]} -gt 0 ]]; then
  say "==> ruff check (${#CHANGED_PY[@]} changed py files)"
  if CI=1 "$RUFF" check "${CHANGED_PY[@]}" >"$ART/ruff.log" 2>&1; then
    say "PASS  ruff"
  else
    say "FAIL  ruff"
    FAILED+=("ruff")
    [[ -z "$FIRST_FAIL_LOG" ]] && FIRST_FAIL_LOG="$ART/ruff.log"
  fi
elif [[ -n "$RUFF" ]]; then
  say "ruff: skipped (no changed Python files)"
fi

# ---- tests -----------------------------------------------------------------
PYTEST=""
for candidate in "$ROOT/../.venv/bin/pytest" "$ROOT/.venv/bin/pytest"; do
  [[ -x "$candidate" ]] && PYTEST="$candidate" && break
done
[[ -z "$PYTEST" ]] && PYTEST="$(command -v pytest 2>/dev/null || true)"
PYTEST_BASE="$ART/pytest"
rm -rf -- "$PYTEST_BASE"
if [[ -n "$PYTEST" ]]; then
  say "==> pytest -q"
  if CI=1 "$PYTEST" -q --basetemp="$PYTEST_BASE" >"$ART/pytest.log" 2>&1; then
    say "PASS  pytest"
  else
    say "FAIL  pytest"
    FAILED+=("pytest")
    [[ -z "$FIRST_FAIL_LOG" ]] && FIRST_FAIL_LOG="$ART/pytest.log"
  fi
elif python3 -c 'import pytest' >/dev/null 2>&1; then
  say "==> python3 -m pytest -q"
  if CI=1 python3 -m pytest -q --basetemp="$PYTEST_BASE" >"$ART/pytest.log" 2>&1; then
    say "PASS  pytest"
  else
    say "FAIL  pytest"
    FAILED+=("pytest")
    [[ -z "$FIRST_FAIL_LOG" ]] && FIRST_FAIL_LOG="$ART/pytest.log"
  fi
else
  say "pytest: not available"
fi

# ---- state and file checks -------------------------------------------------
if [[ -f .ai/CEO_STATE.md ]]; then
  STATE_LINES="$(wc -l < .ai/CEO_STATE.md)"
  if (( STATE_LINES > 200 )); then
    say "FAIL  CEO_STATE line count: $STATE_LINES > 200"
    FAILED+=("state-size")
  else
    say "PASS  CEO_STATE line count: $STATE_LINES"
  fi
else
  say "FAIL  missing .ai/CEO_STATE.md"
  FAILED+=("state-file")
fi
for f in scripts/ai/control.py scripts/ai/kimi_proxy.py scripts/ai/init_repo.py scripts/ai/install-global.sh scripts/ai/omp-update.sh; do
  if [[ -x "$f" ]]; then
    say "PASS  executable $f"
  else
    say "FAIL  not executable: $f"
    FAILED+=("permissions-$f")
  fi
done

# ---- global control plane --------------------------------------------------
CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
GLOBAL_AI="$CONFIG_HOME/deepai-code/ai"
for f in "$HOME/.agents/AGENTS.md" "$HOME/.agents/ai/control.py" "$HOME/.agents/ai/init_repo.py" "$HOME/.agents/bin/kimi-proxy" "$HOME/.config/systemd/user/kimi-proxy.service" "$HOME/.agents/bin/omp-update" "$HOME/.config/systemd/user/omp-update.timer" "$GLOBAL_AI/config.json" "$GLOBAL_AI/state.json"; do
  if [[ -e "$f" ]]; then
    say "PASS  global $f"
  else
    say "FAIL  missing global $f"
    FAILED+=("global-$f")
  fi
done
if [[ -f "$GLOBAL_AI/.env.local" ]]; then
  PERMS="$(stat -c %a "$GLOBAL_AI/.env.local" 2>/dev/null || true)"
  if [[ "$PERMS" == "600" ]]; then
    say "PASS  global key file permissions 600"
  else
    say "FAIL  global key file permissions are ${PERMS:-unknown}; run chmod 600 $GLOBAL_AI/.env.local"
    FAILED+=("global-key-perms")
  fi
else
  say "FAIL  missing global key field: $GLOBAL_AI/.env.local"
  FAILED+=("global-key-file")
fi
# Kimi runs on the app's custom endpoint. The app rewrites the omp models.json
# from T3_PI_ENDPOINT_MODELS on discovery, so the 500k window must be pinned in
# the settings spec as `id=500000`; a separate timer only patches residually.
SETTINGS_JSON="$HOME/.deepai-code/userdata/settings.json"
if [[ -f "$SETTINGS_JSON" ]]; then
  if CHECK_STATE="$(python3 - "$SETTINGS_JSON" <<'PYCHECK'
import json, sys
data = json.load(open(sys.argv[1]))
pi = data.get("providerInstances", {}).get("pi")
if pi is None:
    print("retired")
    sys.exit(0)
try:
    spec = next(e["value"] for e in pi["environment"] if e["name"] == "T3_PI_ENDPOINT_MODELS")
except Exception:
    sys.exit(1)
sys.exit(0 if spec.strip().endswith("=500000") else 1)
PYCHECK
  )"; then
    if [[ "$CHECK_STATE" == "retired" ]]; then
      say "PASS  kimi endpoint context check retired (pi provider removed; layered providers active)"
    else
      say "PASS  kimi endpoint context pinned to 500k in settings"
    fi
  else
    say "FAIL  kimi endpoint context is not pinned to 500k in $SETTINGS_JSON (T3_PI_ENDPOINT_MODELS must end with =500000)"
    FAILED+=("kimi-context-500k")
  fi
fi
# ---- verdict ---------------------------------------------------------------
if ((${#FAILED[@]} > 0)); then
  say "failing: ${FAILED[*]}"
  [[ -n "$FIRST_FAIL_LOG" ]] && tail -n 30 "$FIRST_FAIL_LOG" | tee -a "$LOG"
  say "verify: FAIL — fix before the next edit."
  exit 1
fi
say "verify: PASS — clean."
exit 0
