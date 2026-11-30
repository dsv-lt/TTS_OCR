#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

apt update && apt full-upgrade -y -o Dpkg::Options::="--force-confold"
pkg install -y python git curl tur-repo
pkg update -y
pkg install -y python-onnxruntime python-numpy

cd "${PROJECT_DIR}"
if [ -d .git ]; then
  git pull --ff-only || true
fi

python3 -m pip install -q num2words
python3 -m pip install -q --no-deps "https://github.com/some1-in-here/silero-tts-onnx/archive/refs/tags/v0.10.0.tar.gz"

if ! silero-onnx models list 2>/dev/null | grep -q "v5_6_ru"; then
  silero-onnx models download v5_6_ru
fi

python3 -c "import onnxruntime, numpy, num2words, silero_onnx; print('Проверка зависимостей Silero ONNX: OK')"
python3 -m unittest discover -s tests

chmod +x tablet/start_termux.sh tablet/setup_termux.sh
echo "Готово! Запуск сервера: ./tablet/start_termux.sh eugene"
