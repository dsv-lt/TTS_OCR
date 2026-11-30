#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

apt update && apt full-upgrade -y -o Dpkg::Options::="--force-confold"
pkg install -y python git curl tur-repo
pkg update -y
pkg install -y python-onnxruntime python-numpy python-pillow

cd "${PROJECT_DIR}"
if [ -d .git ]; then
  git pull --ff-only || true
fi

python3 -m pip install -q num2words
python3 -m pip install -q --no-deps "https://github.com/some1-in-here/silero-tts-onnx/archive/refs/tags/v0.10.0.tar.gz"

if ! silero-onnx models list 2>/dev/null | grep -q "v5_6_ru"; then
  silero-onnx models download v5_6_ru
fi

python3 tablet/ppocr_onnx.py --download

# Разрешаем Android-приложению запускать сервер в Termux в фоне через RUN_COMMAND.
TERMUX_PROPS_DIR="${HOME}/.termux"
TERMUX_PROPS="${TERMUX_PROPS_DIR}/termux.properties"
mkdir -p "${TERMUX_PROPS_DIR}"
touch "${TERMUX_PROPS}"
if grep -qE "^[#[:space:]]*allow-external-apps[[:space:]]*=" "${TERMUX_PROPS}"; then
  sed -i -E 's/^[#[:space:]]*allow-external-apps[[:space:]]*=.*/allow-external-apps = true/' "${TERMUX_PROPS}"
else
  printf '\nallow-external-apps = true\n' >> "${TERMUX_PROPS}"
fi
if command -v termux-reload-settings >/dev/null 2>&1; then
  termux-reload-settings || true
fi

python3 -c "import onnxruntime, numpy, PIL, num2words, silero_onnx; print('Проверка зависимостей Silero + PP-OCRv5 ONNX: OK')"
python3 -m unittest discover -s tests

chmod +x tablet/start_termux.sh tablet/setup_termux.sh tablet/start_ocr.sh tablet/setup_ocr_termux.sh
if command -v termux-fix-shebang >/dev/null 2>&1; then
  termux-fix-shebang tablet/start_termux.sh || true
fi
echo "Готово! Запуск сервера: ./tablet/start_termux.sh eugene --auto-speaker --enable-ocr"
