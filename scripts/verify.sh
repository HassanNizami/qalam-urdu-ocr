#!/usr/bin/env bash
# verify.sh — hard backpressure for the agent loop (qalam-urdu-ocr).
#
#   exit 0 = clean
#   exit 1 = checks failed once (fix before next edit)
#   exit 2 = locked / circuit breaker tripped (consult required)
#
# Always: resets daily budget counters, refreshes REPO_MAP.md, writes a
# noise-filtered diff of THIS agent's work (vs refs/agent-baseline when it
# exists) to .git/verify/last.diff, runs ruff on changed Python files + the
# pytest suite, and a no-escape-hatch scan. Two consecutive failures create
# .ESCALATE_LOCK and a compact .escalate_packet.txt.
#
#   ./scripts/verify.sh --baseline   freeze the current worktree (including the
#                                    user's uncommitted work) as the diff base.
#                                    Does not touch HEAD, the branch, or the real index.

set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BUDGET="$ROOT/.consult_budget.json"
LOCK="$ROOT/.ESCALATE_LOCK"
PACKET="$ROOT/.escalate_packet.txt"
STATE="$ROOT/.gate_state"
TODAY="$(date +%F)"
NOW="$(date +%s)"

# Noise filter: never diff lockfiles, assets, datasets, or build output.
DIFF_FILTER=(-- . ':!*lock*' ':!*.lock' ':!*.svg' ':!*.min.*' ':!dist/*' ':!build/*'
  ':!data/*' ':!logs/*' ':!*.jsonl' ':!*.parquet' ':!*.safetensors' ':!*.ckpt'
  ':!*.pt' ':!*.pth' ':!*.bin' ':!*.onnx' ':!*.npz' ':!*.npy')

# Never intent-to-add datasets/artifacts into the index.
EXCLUDES=(':(exclude)data' ':(exclude)data/**' ':(exclude)logs' ':(exclude)logs/**'
  ':(exclude)build' ':(exclude)build/**' ':(exclude)dist' ':(exclude)dist/**'
  ':(exclude)*.jsonl' ':(exclude)*.parquet' ':(exclude)*.safetensors'
  ':(exclude)*.ckpt' ':(exclude)*.pt' ':(exclude)*.pth' ':(exclude)*.bin'
  ':(exclude)*.onnx' ':(exclude)*.npz' ':(exclude)*.npy' ':(exclude)*.zip')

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

LOG="$ART/last.log"
DIFF="$ART/last.diff"
STAT="$ART/last.stat"
: > "$LOG"

say() { printf '%s\n' "$*" | tee -a "$LOG"; }

write_state() { # status fails
  python3 - "$STATE" "$1" "$2" "$TODAY" "$NOW" "$DIFF" "$LOG" <<'PY'
import json, sys
p, status, fails, day, now, diff, log = sys.argv[1:8]
with open(p, "w") as fh:
    json.dump({"status": status, "exit": 0 if status == "pass" else 1,
               "consecutive_fails": int(fails), "date": day, "at": int(now),
               "diff": diff, "log": log}, fh, indent=2)
    fh.write("\n")
PY
}

# ---- 0. optional baseline freeze ------------------------------------------
if [[ "${1:-}" == "--baseline" ]]; then
  IDX="$ART/baseline.index"
  cp "$(git rev-parse --git-path index)" "$IDX" 2>/dev/null || git read-tree HEAD
  export GIT_INDEX_FILE="$IDX"
  # Full add (content, not -N) so write-tree includes untracked code/docs.
  git add -A -- . "${EXCLUDES[@]}" 2>/dev/null
  TREE="$(git write-tree)"
  COMMIT="$(git commit-tree "$TREE" -p HEAD -m "agent baseline: $(date -Iseconds)")"
  git update-ref refs/agent-baseline "$COMMIT"
  unset GIT_INDEX_FILE
  rm -f "$IDX"
  echo "baseline: $(git rev-parse --short refs/agent-baseline) — diffs now show only agent work"
  echo "files in baseline: $(git ls-tree -r --name-only refs/agent-baseline | wc -l)"
  exit 0
fi

# ---- 1. daily counter reset ------------------------------------------------
python3 - "$BUDGET" "$TODAY" <<'PY' | tee -a "$LOG"
import json, os, sys
path, today = sys.argv[1], sys.argv[2]
default = {"date": today, "carbon_used": 0, "carbon_max": 6, "fable_used": 0,
           "fable_max": 6, "consecutive_fails": 0, "last_carbon_at": 0,
           "last_carbon_topic": "", "last_carbon_turns": 0, "last_fable_at": 0,
           "last_fable_topic": "", "last_fable_turns": 0,
           "theos_remaining": -1, "theos_spent": 0, "theos_daily": -1}
try:
    with open(path) as fh:
        data = json.load(fh)
except Exception:
    data = {}

if not os.path.exists(path):
    data = dict(default)
elif data.get("date") != today:
    keep_fails = data.get("consecutive_fails", 0)
    keep = {k: data.get(k, default[k]) for k in
            ("carbon_max", "fable_max", "theos_daily", "theos_spent")}
    refill = int(keep["theos_daily"]) if int(keep["theos_daily"]) >= 0 else -1
    data = dict(default, **keep, theos_remaining=refill,
                consecutive_fails=keep_fails, date=today,
                last_carbon_at=0, last_carbon_topic="", last_carbon_turns=0,
                last_fable_at=0, last_fable_topic="", last_fable_turns=0)
else:
    for k, v in default.items():
        data.setdefault(k, v)

with open(path, "w") as fh:
    json.dump(data, fh, indent=2)
    fh.write("\n")
print(f"budget {data['date']}: carbon {data['carbon_used']}/{data['carbon_max']}, "
      f"fable {data['fable_used']}/{data['fable_max']}, fails {data['consecutive_fails']}")
PY

# ---- 2. refresh repo map ---------------------------------------------------
if [[ -f scripts/repo-map.py ]]; then
  if python3 scripts/repo-map.py --quiet >>"$LOG" 2>&1; then
    say "map: REPO_MAP.md refreshed"
  else
    say "map: WARN repo-map.py failed"
    tail -n 10 "$LOG"
  fi
fi

# ---- 3. always produce filtered diff (agent work only) --------------------
: > "$DIFF"; : > "$STAT"
if [[ -n "$GIT_DIR" ]]; then
  BASE="HEAD"
  if git rev-parse --verify -q refs/agent-baseline >/dev/null; then
    BASE="refs/agent-baseline"
  fi
  IDX="$ART/verify.index"
  cp "$(git rev-parse --git-path index)" "$IDX" 2>/dev/null || git read-tree HEAD
  export GIT_INDEX_FILE="$IDX"
  git add -N -- . "${EXCLUDES[@]}" 2>/dev/null
  git diff "$BASE" "${DIFF_FILTER[@]}" > "$DIFF" 2>/dev/null
  git diff --stat "$BASE" "${DIFF_FILTER[@]}" > "$STAT" 2>/dev/null
  CHANGED_PY=()
  while IFS= read -r f; do [[ -n "$f" ]] && CHANGED_PY+=("$f"); done \
    < <(git diff --name-only --diff-filter=ACMR "$BASE" -- '*.py')
  unset GIT_INDEX_FILE
  rm -f "$IDX"
  say "diff: $(wc -l < "$DIFF") lines vs ${BASE} -> $DIFF"
  if [[ "$BASE" == "HEAD" ]]; then
    say "warn: no refs/agent-baseline — diff includes pre-existing uncommitted work; run ./scripts/verify.sh --baseline once"
  fi
else
  CHANGED_PY=()
  say "git: no repository — diff skipped"
fi

# ---- 4. escalation lock ----------------------------------------------------
if [[ -f "$LOCK" ]]; then
  say "BLOCKED: .ESCALATE_LOCK exists — resolve the consult before editing."
  [[ -f "$PACKET" ]] && say "packet: $PACKET"
  say "next: read packet -> consult-carbon / consult-fable -> apply PATCH_SPEC literally -> rm .ESCALATE_LOCK (or /unlock) -> re-run ./scripts/verify.sh"
  exit 2
fi

# ---- 5. checks -------------------------------------------------------------
VENV=""
for v in "$ROOT/.venv" "$ROOT/../.venv"; do
  [[ -x "$v/bin/python" ]] && VENV="$v" && break
done
PY="${VENV:+$VENV/bin/python}"; [[ -z "$PY" ]] && PY="$(command -v python3)"
RUFF="${VENV:+$VENV/bin/ruff}"
[[ -x "${RUFF:-}" ]] || RUFF="$(command -v ruff 2>/dev/null || true)"
PYTEST="${VENV:+$VENV/bin/pytest}"
[[ -x "${PYTEST:-}" ]] || PYTEST="$(command -v pytest 2>/dev/null || true)"
[[ -n "$VENV" ]] && say "runtime: $VENV"

FAILED=()
FIRST_FAIL_LOG=""

# 5a. no escape hatches in added code lines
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
  FIRST_FAIL_LOG="$ART/guardrails.log"
fi

# 5b. ruff on changed Python files only (pre-existing lint debt is not yours)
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

# 5c. tests
# pytest scratch lives in the verify artefacts dir, not /tmp (tmpfs); wipe stale copy each run.
PYTEST_BASE="$ART/pytest"
rm -rf -- "$PYTEST_BASE"
if [[ -x "${PYTEST:-}" ]]; then
  say "==> pytest -q"
  if CI=1 "$PYTEST" -q --basetemp="$PYTEST_BASE" >"$ART/pytest.log" 2>&1; then
    say "PASS  pytest"
  else
    say "FAIL  pytest"
    FAILED+=("pytest")
    [[ -z "$FIRST_FAIL_LOG" ]] && FIRST_FAIL_LOG="$ART/pytest.log"
  fi
elif "$PY" -c 'import pytest' >/dev/null 2>&1; then
  say "==> $PY -m pytest -q"
  if CI=1 "$PY" -m pytest -q --basetemp="$PYTEST_BASE" >"$ART/pytest.log" 2>&1; then
    say "PASS  pytest"
  else
    say "FAIL  pytest"
    FAILED+=("pytest")
    [[ -z "$FIRST_FAIL_LOG" ]] && FIRST_FAIL_LOG="$ART/pytest.log"
  fi
else
  say "pytest: not available"
fi

# ---- 6. verdict ------------------------------------------------------------
if ((${#FAILED[@]} > 0)); then
  FAILS="$(python3 - "$BUDGET" <<'PY'
import json, sys
p = sys.argv[1]
with open(p) as fh:
    d = json.load(fh)
d["consecutive_fails"] = int(d.get("consecutive_fails", 0)) + 1
with open(p, "w") as fh:
    json.dump(d, fh, indent=2)
    fh.write("\n")
print(d["consecutive_fails"])
PY
)"
  say "failing: ${FAILED[*]}"
  [[ -n "$FIRST_FAIL_LOG" ]] && tail -n 25 "$FIRST_FAIL_LOG" | tee -a "$LOG"
  write_state "fail" "$FAILS"

  if (( FAILS >= 2 )); then
    {
      echo "# ESCALATION PACKET — $TODAY"
      echo "## DIFF STAT"
      cat "$STAT" 2>/dev/null || true
      echo
      echo "## DIFF (first 120 lines)"
      head -n 120 "$DIFF" 2>/dev/null || true
      echo
      echo "## FAILING OUTPUT (last 25 lines)"
      tail -n 25 "$FIRST_FAIL_LOG" 2>/dev/null || true
    } > "$PACKET"
    : > "$LOCK"
    say "CIRCUIT BREAKER: $FAILS consecutive failures. Locked."
    say "packet: $PACKET"
    say "next: consult-carbon (bug/logic) or consult-fable (architecture) -> apply PATCH_SPEC -> rm .ESCALATE_LOCK"
    exit 2
  fi

  say "verify: FAIL ($FAILS/2) — fix before the next edit."
  exit 1
fi

python3 - "$BUDGET" <<'PY' >/dev/null
import json, sys
p = sys.argv[1]
with open(p) as fh:
    d = json.load(fh)
d["consecutive_fails"] = 0
with open(p, "w") as fh:
    json.dump(d, fh, indent=2)
    fh.write("\n")
PY

if [[ -f "$LOCK" ]]; then
  rm -f "$LOCK"
  say "lock: cleared (checks clean)"
fi
write_state "pass" 0
say "verify: PASS — clean."
exit 0
