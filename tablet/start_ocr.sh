#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi

if ! curl -sf http://127.0.0.1:5000/health >/dev/null 2>&1; then
  echo "TTS-сервер не отвечает на http://127.0.0.1:5000/health" >&2
  echo "Сначала запустите его в соседней сессии Termux: ./tablet/start_termux.sh eugene" >&2
  exit 1
fi

cd "${PROJECT_DIR}"
exec python3 tablet/ocr_watcher.py "$@"
