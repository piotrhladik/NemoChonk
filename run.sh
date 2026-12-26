#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODEL="models/nemochonk-nano-95b-fwht64.nchonk"
TOKENIZER=""
PORT=8080
MAX_CTX=""
NO_OPEN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-ctx) MAX_CTX="$2"; shift 2 ;;
    --no-open) NO_OPEN=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

BIN="$ROOT/target/release/nemochonk-cli"
if [[ ! -x "$BIN" ]]; then
  echo "Release binary not found at $BIN. Build with: cargo build --release -p nemochonk-cli"
  exit 1
fi

TOK_ARGS=()
if [[ -n "$TOKENIZER" ]]; then
  TOK_ARGS=(--tokenizer "$TOKENIZER")
fi

CTX_ARGS=()
if [[ -n "$MAX_CTX" ]]; then
  CTX_ARGS=(--max-ctx "$MAX_CTX")
fi

URL="http://127.0.0.1:${PORT}/"
if [[ "$NO_OPEN" -eq 0 ]]; then
  (
    for _ in $(seq 1 90); do
      if curl -sf "${URL}health" >/dev/null 2>&1; then
        OPENED=0
        for bin in microsoft-edge google-chrome chromium chromium-browser; do
          if command -v "$bin" >/dev/null 2>&1; then
            "$bin" --app="$URL" --window-size=1440,920 >/dev/null 2>&1 &
            OPENED=1
            break
          fi
        done
        if [[ "$OPENED" -eq 0 ]] && command -v xdg-open >/dev/null 2>&1; then
          xdg-open "$URL" >/dev/null 2>&1 || true
        fi
        break
      fi
      sleep 1
    done
  ) &
fi

echo "Starting NemoChonk server on $URL (OpenAI API: ${URL}v1)"
exec "$BIN" serve --model "$MODEL" "${TOK_ARGS[@]}" "${CTX_ARGS[@]}" --host 127.0.0.1 --port "$PORT" --graph-segments 4
