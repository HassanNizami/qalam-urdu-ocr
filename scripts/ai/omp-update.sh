#!/usr/bin/env bash
# Update oh-my-pi (omp) on the stable channel with backup and rollback.
set -euo pipefail

AI_DIR="$HOME/.config/deepai-code/ai"
LOG="$AI_DIR/omp-update.log"
LOCK="$AI_DIR/omp-update.lock"
mkdir -p "$AI_DIR"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -Is) another omp update is running" >>"$LOG"
  exit 0
fi

OMP="$(command -v omp || true)"
if [[ -z "$OMP" || ! -x "$OMP" ]]; then
  echo "$(date -Is) ERROR omp not found" >>"$LOG"
  exit 1
fi

BACKUP="$HOME/.local/bin/omp.previous"
mkdir -p "$(dirname "$BACKUP")"
cp -p "$OMP" "$BACKUP" 2>/dev/null || true
BEFORE="$("$OMP" --version 2>&1 | head -1)"
echo "$(date -Is) start before=$BEFORE" >>"$LOG"

if ! "$OMP" update --stable >>"$LOG" 2>&1; then
  echo "$(date -Is) ERROR update failed; restoring backup" >>"$LOG"
  if [[ -x "$BACKUP" ]]; then cp -p "$BACKUP" "$OMP"; fi
  exit 1
fi

if ! "$OMP" --version >/dev/null 2>&1 || ! "$OMP" --help >/dev/null 2>&1; then
  echo "$(date -Is) ERROR updated omp is broken; restoring backup" >>"$LOG"
  if [[ -x "$BACKUP" ]]; then cp -p "$BACKUP" "$OMP"; fi
  exit 1
fi
AFTER="$("$OMP" --version 2>&1 | head -1)"
echo "$(date -Is) ok before=$BEFORE after=$AFTER" >>"$LOG"
