#!/usr/bin/env bash
# Nightly wrapper around ci/gpu_check.sh for a systemd user timer (see packaging/systemd/).
# Skips the run, instead of disturbing you or producing meaningless numbers, when the GPU is in use
# (busy, or more than OCAK_NIGHTLY_MAX_VRAM_MB of VRAM taken) or when another ocak / llama process is
# running. The full log goes to ~/.local/state/ocak/gpu-check-YYYY-MM-DD.log; a failure raises a
# desktop notification (notify-send, if installed) and a non-zero exit status the unit records.
set -uo pipefail
cd "$(dirname "$0")/.."
STATE="${XDG_STATE_HOME:-$HOME/.local/state}/ocak"
mkdir -p "$STATE"
LOG="$STATE/gpu-check-$(date +%F).log"
MAX_VRAM_MB="${OCAK_NIGHTLY_MAX_VRAM_MB:-3000}"
MAX_BUSY="${OCAK_NIGHTLY_MAX_BUSY:-10}"

skip() { echo "$(date -Is) skipped: $*" | tee -a "$STATE/nightly.log"; exit 0; }

for card in /sys/class/drm/card*/device; do
  [ -r "$card/gpu_busy_percent" ] || continue
  busy=$(cat "$card/gpu_busy_percent")
  used=$(( $(cat "$card/mem_info_vram_used") / 1048576 ))
  [ "$busy" -gt "$MAX_BUSY" ] && skip "GPU ${busy}% busy"
  [ "$used" -gt "$MAX_VRAM_MB" ] && skip "${used} MiB VRAM in use (limit $MAX_VRAM_MB)"
done
pgrep -f '(^|/)(ocakd|ocak|llama-server|llama-bench)( |$)' >/dev/null && skip "another ocak / llama process is running"

if ci/gpu_check.sh "$@" >"$LOG" 2>&1; then
  echo "$(date -Is) ok ($LOG)" >>"$STATE/nightly.log"
else
  echo "$(date -Is) FAILED ($LOG)" >>"$STATE/nightly.log"
  command -v notify-send >/dev/null && notify-send -u critical "ocak nightly GPU check failed" "$(tail -n 3 "$LOG" | tr '\n' ' ')"
  exit 1
fi
