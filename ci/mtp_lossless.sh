#!/usr/bin/env bash
# MTP speculative decoding must be lossless: greedy output with the MTP drafter on must be
# byte-identical to the same run with OCAK_DISABLE_MTP=1. Fails if MTP did not actually draft
# (a silently disabled head would make the comparison vacuous).
#
# Usage: ci/mtp_lossless.sh [backend...]   (default: vk hip)
# Env:   OCAK (binary, default $CARGO_TARGET_DIR/release/ocak), OCAK_MODELS_DIR (default ~/models)
set -uo pipefail

OCAK=${OCAK:-${CARGO_TARGET_DIR:-target}/release/ocak}
DIR=${OCAK_MODELS_DIR:-$HOME/models}
if [ $# -gt 0 ]; then BACKENDS=("$@"); else BACKENDS=(vk hip); fi
MODELS=(RVN-IQ2_S-mtp.gguf)
PROMPTS=(
  "Write a short poem about the sea."
  "List the first twenty prime numbers, separated by commas."
  "Explain in three sentences how a hash map handles collisions."
)
TOKENS=160

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail=0
checked=0

for m in "${MODELS[@]}"; do
  if [ ! -f "$DIR/$m" ]; then
    echo "SKIP $m: not found in $DIR"
    continue
  fi
  for b in "${BACKENDS[@]}"; do
    for i in "${!PROMPTS[@]}"; do
      p=${PROMPTS[$i]}
      tag="$m [$b] prompt $i"
      if ! "$OCAK" run --model "$DIR/$m" --backend "$b" --prompt "$p" --max-tokens $TOKENS \
          > "$tmp/on.txt" 2> "$tmp/on.err"; then
        echo "FAIL $tag: MTP-on run errored"; tail -5 "$tmp/on.err"; fail=1; continue
      fi
      if ! OCAK_DISABLE_MTP=1 "$OCAK" run --model "$DIR/$m" --backend "$b" --prompt "$p" --max-tokens $TOKENS \
          > "$tmp/off.txt" 2> "$tmp/off.err"; then
        echo "FAIL $tag: MTP-off run errored"; tail -5 "$tmp/off.err"; fail=1; continue
      fi
      stats=$(grep -o 'mtp: [0-9]*/[0-9]*' "$tmp/on.err" | tail -1)
      if ! grep -q 'mtp: [0-9]*/[1-9]' "$tmp/on.err"; then
        echo "FAIL $tag: MTP did not draft (${stats:-no mtp stats})"; fail=1; continue
      fi
      if cmp -s "$tmp/on.txt" "$tmp/off.txt"; then
        echo "ok   $tag (${stats})"
      else
        echo "FAIL $tag: output differs with MTP on (${stats})"
        diff <(fold -w 80 "$tmp/off.txt") <(fold -w 80 "$tmp/on.txt") | head -20
        fail=1
      fi
      checked=$((checked + 1))
    done
  done
done

if [ $checked -eq 0 ] && [ $fail -eq 0 ]; then
  echo "FAIL: no MTP model was checked"
  fail=1
fi
exit $fail
