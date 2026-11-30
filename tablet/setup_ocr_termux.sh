#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

WITH_TESSERACT=0
if [ "${1:-}" = "--with-tesseract" ]; then
  WITH_TESSERACT=1
fi

pkg update -y
if [ "${WITH_TESSERACT}" -eq 1 ]; then
  pkg install -y python-pillow play-audio curl tesseract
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
else
  pkg install -y python-pillow play-audio curl
fi

cd "${PROJECT_DIR}"
python3 tablet/ppocr_onnx.py --download
python3 -c "import onnxruntime, numpy, PIL; from tablet.ppocr_onnx import PPOCRv5Onnx; PPOCRv5Onnx(auto_download=False); print('PP-OCRv5 ONNX OK')"

chmod +x tablet/start_ocr.sh tablet/setup_ocr_termux.sh
echo "Готово! Настройте Shizuku (~/rish) и проверьте кадр: python3 tablet/ocr_watcher.py --calibrate"
