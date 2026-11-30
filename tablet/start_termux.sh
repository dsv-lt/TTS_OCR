#!/usr/bin/env bash
set -euo pipefail

export PATH="/data/data/com.termux/files/usr/bin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ ! -t 1 ]; then
  exec >> "${PROJECT_DIR}/server.log" 2>&1
  echo "=== Запуск из Termux RUN_COMMAND: $(date -Iseconds 2>/dev/null || date) ==="
fi

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi

if command -v curl >/dev/null 2>&1 && curl -sf http://127.0.0.1:5000/health >/dev/null 2>&1; then
  echo "TTS-сервер уже запущен на http://127.0.0.1:5000"
  exit 0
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
