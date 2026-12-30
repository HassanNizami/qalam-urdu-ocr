#!/usr/bin/env bash
# Install the global Kimi/DeepSeek control plane from this repository.
# State, ledger, checkpoints, and the NVIDIA key are never overwritten.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
DEST="$CONFIG_HOME/deepai-code/ai"
FORCE=0
if [[ "${1:-}" == "--force" ]]; then FORCE=1; fi

install -d -m 700 "$HOME/.agents/ai" "$HOME/.agents/bin" "$DEST"
install -m 755 "$ROOT/scripts/ai/control.py" "$HOME/.agents/ai/control.py"
install -m 755 "$ROOT/scripts/ai/init_repo.py" "$HOME/.agents/ai/init_repo.py"
install -m 755 "$ROOT/scripts/ai/omp-update.sh" "$HOME/.agents/bin/omp-update"
install -m 755 "$ROOT/scripts/ai/omp-context" "$HOME/.agents/bin/omp-context"
install -m 755 "$ROOT/scripts/ai/kimi_proxy.py" "$HOME/.agents/bin/kimi-proxy"

cat > "$HOME/.agents/bin/ai-control" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
exec python3 "$HOME/.agents/ai/control.py" "$@"
EOF
cat > "$HOME/.agents/bin/init-repo" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
exec python3 "$HOME/.agents/ai/init_repo.py" "$@"
EOF
chmod 755 "$HOME/.agents/bin/ai-control" "$HOME/.agents/bin/init-repo"

install -d -m 755 "$HOME/.config/systemd/user"
install -m 644 "$ROOT/scripts/ai/kimi-proxy.service" "$HOME/.config/systemd/user/kimi-proxy.service"
install -m 644 "$ROOT/scripts/ai/omp-update.service" "$HOME/.config/systemd/user/omp-update.service"
install -m 644 "$ROOT/scripts/ai/omp-update.timer" "$HOME/.config/systemd/user/omp-update.timer"
install -m 644 "$ROOT/scripts/ai/omp-context.service" "$HOME/.config/systemd/user/omp-context.service"
install -m 644 "$ROOT/scripts/ai/omp-context.timer" "$HOME/.config/systemd/user/omp-context.timer"
if command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload 2>/dev/null || true
  systemctl --user enable --now kimi-proxy.service 2>/dev/null || true
  systemctl --user enable --now omp-update.timer 2>/dev/null || true
  systemctl --user enable --now omp-context.timer 2>/dev/null || true
fi



for file in config.json state.json USAGE_LOG.md CHECKPOINTS.md; do
  if [[ -f "$DEST/$file" ]]; then
    printf '%s\n' "kept existing $DEST/$file"
  else
    printf '%s\n' "missing $DEST/$file; create it from a known-good backup before first use" >&2
  fi
done
if [[ ! -f "$DEST/.env.local" ]]; then
  umask 077
  printf '%s\n' '# Local only. Never commit or print this value.' 'NVIDIA_API_KEY=' > "$DEST/.env.local"
  chmod 600 "$DEST/.env.local"
  printf '%s\n' "created blank $DEST/.env.local"
else
  chmod 600 "$DEST/.env.local" 2>/dev/null || true
  printf '%s\n' "kept existing $DEST/.env.local"
fi

printf '%s\n' "global control installed. Next: put the NVIDIA key in $DEST/.env.local"
