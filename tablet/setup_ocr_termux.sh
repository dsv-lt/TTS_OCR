#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

pkg update -y
pkg install -y tesseract python-pillow play-audio curl

TESSDATA_DIR="${PREFIX:-/usr}/share/tessdata"
mkdir -p "${TESSDATA_DIR}"

if [ ! -s "${TESSDATA_DIR}/rus.traineddata" ]; then
  curl -fsSL -o "${TESSDATA_DIR}/rus.traineddata" \
    "https://github.com/tesseract-ocr/tessdata_fast/raw/main/rus.traineddata"
fi

if [ ! -s "${TESSDATA_DIR}/eng.traineddata" ]; then
  curl -fsSL -o "${TESSDATA_DIR}/eng.traineddata" \
    "https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata"
fi

tesseract --list-langs
python3 -c "import PIL, numpy; print('OCR deps OK')"

cd "${PROJECT_DIR}"
chmod +x tablet/start_ocr.sh tablet/setup_ocr_termux.sh
echo "Готово! Теперь настройте Shizuku (~/rish) и проверьте область: python3 tablet/ocr_watcher.py --calibrate"
