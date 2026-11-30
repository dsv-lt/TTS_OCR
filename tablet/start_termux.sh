#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi

cd "${PROJECT_DIR}"

SPEAKER="${1:-eugene}"
shift || true

exec python3 tablet/tts_server.py \
  --speaker "${SPEAKER}" \
  --lower-memory \
  --dict-dir arknights_dict \
  --host 127.0.0.1 \
  --port 5000 \
  "$@"
