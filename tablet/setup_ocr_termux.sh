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
    rm -f "${TESSDATA_DIR}/rus.traineddata.part"
    curl -4 -fsSL --proto '=https' --tlsv1.2 --retry 3 --connect-timeout 10 \
      -o "${TESSDATA_DIR}/rus.traineddata.part" \
      "https://github.com/tesseract-ocr/tessdata_fast/raw/main/rus.traineddata"
    test -s "${TESSDATA_DIR}/rus.traineddata.part"
    mv "${TESSDATA_DIR}/rus.traineddata.part" "${TESSDATA_DIR}/rus.traineddata"
  fi
  if [ ! -s "${TESSDATA_DIR}/eng.traineddata" ]; then
    rm -f "${TESSDATA_DIR}/eng.traineddata.part"
    curl -4 -fsSL --proto '=https' --tlsv1.2 --retry 3 --connect-timeout 10 \
      -o "${TESSDATA_DIR}/eng.traineddata.part" \
      "https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata"
    test -s "${TESSDATA_DIR}/eng.traineddata.part"
    mv "${TESSDATA_DIR}/eng.traineddata.part" "${TESSDATA_DIR}/eng.traineddata"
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
