#!/usr/bin/env bash
set -euo pipefail

export PATH="/data/data/com.termux/files/usr/bin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PID_FILE="${PROJECT_DIR}/.server.pid"
LOCK_FILE="${PROJECT_DIR}/.server.lock"
LOG_FILE="${PROJECT_DIR}/server.log"

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi

if command -v flock >/dev/null 2>&1; then
  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    echo "TTS-сервер уже запускается другим процессом"
    exit 0
  fi
fi

if command -v curl >/dev/null 2>&1 && curl -sf http://127.0.0.1:5000/health >/dev/null 2>&1; then
  echo "TTS-сервер уже запущен на http://127.0.0.1:5000"
  exit 0
fi

if [ -f "${PID_FILE}" ]; then
  OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [ -n "${OLD_PID}" ] && kill -0 "${OLD_PID}" 2>/dev/null; then
    CMDLINE="$(tr '\0' ' ' < "/proc/${OLD_PID}/cmdline" 2>/dev/null || true)"
    if [[ "${CMDLINE}" == *"tts_server.py"* ]]; then
      echo "TTS-сервер уже запускается (PID ${OLD_PID})"
      exit 0
    fi
  fi
  rm -f "${PID_FILE}"
fi

cd "${PROJECT_DIR}"

SPEAKER="${1:-eugene}"
shift || true

SERVER_ARGS=(
  tablet/tts_server.py
  --speaker "${SPEAKER}"
  --auto-speaker
  --enable-ocr
  --ocr-det-max-side 512
  --sentence-pause 0.06
  --lower-memory
  --dict-dir arknights_dict
  --host 127.0.0.1
  --port 5000
  "$@"
)

if [ ! -t 1 ]; then
  if [ -f "${LOG_FILE}" ] && [ "$(wc -c < "${LOG_FILE}" 2>/dev/null || echo 0)" -gt 1048576 ]; then
    mv -f "${LOG_FILE}" "${LOG_FILE}.1"
  fi
  {
    echo "=== Запуск из Termux RUN_COMMAND: $(date -Iseconds 2>/dev/null || date) ==="
    nohup python3 -u "${SERVER_ARGS[@]}" </dev/null >> "${LOG_FILE}" 2>&1 &
    PID=$!
    echo "${PID}" > "${PID_FILE}"
    disown 2>/dev/null || true
    echo "TTS-сервер запущен в фоне (PID ${PID})"
  } >> "${LOG_FILE}" 2>&1
  exit 0
fi

echo "$$" > "${PID_FILE}"
exec python3 -u "${SERVER_ARGS[@]}"
