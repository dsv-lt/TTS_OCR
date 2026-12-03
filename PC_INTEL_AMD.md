# Запуск на ПК с Intel и AMD (CPU, без CUDA и PyTorch)

Сервер [`tablet/tts_server.py`](tablet/tts_server.py) работает поверх **Silero TTS v5.6 ONNX** (`48 кГц`, 5 русских голосов) и **ONNX Runtime** на любом процессоре **Intel** или **AMD** — без NVIDIA GPU, без CUDA и без PyTorch.

---

## 1. Установка (Windows / Linux)

### Windows (PowerShell)
```powershell
git clone https://github.com/dsv-lt/TTS_OCR.git
cd TTS_OCR

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps "https://github.com/some1-in-here/silero-tts-onnx/archive/5449bae2b4afe742185ad39f9d817c3565f6232d.tar.gz"
silero-onnx models download v5_6_ru
```

### Linux (Ubuntu / Debian / Arch / др.)
```bash
git clone https://github.com/dsv-lt/TTS_OCR.git
cd TTS_OCR

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install --no-deps "https://github.com/some1-in-here/silero-tts-onnx/archive/5449bae2b4afe742185ad39f9d817c3565f6232d.tar.gz"
silero-onnx models download v5_6_ru
```

*(Если на Windows команда `python` не найдена, используйте `py` вместо `python`. Пакет `v5_6_ru` весит ~163 МБ и скачивается один раз.)*

---

## 2. Запуск локального TTS-сервера

```bash
python tablet/tts_server.py --speaker eugene
```

Полезные флаги:
- `--speaker` — голос по умолчанию (`eugene`, `aidar`, `xenia`, `baya`, `kseniya`). Диктора также можно передавать прямо в запросе (`&speaker=aidar` или JSON `"speaker": "aidar"`).
- `--auto-speaker` — автоматически переключать голос диктора по префиксу `Имя: ...` согласно [`arknights_dict/character_voices.json`](arknights_dict/character_voices.json).
- `--cache-size 128` — размер LRU-кэша готовых фраз (`0` отключает кэширование).
- `--lower-memory` — экономичный режим памяти для ONNX-сессий.
- `--host 0.0.0.0 --port 5000` — открыть доступ к серверу из локальной сети (по умолчанию слушает только `127.0.0.1:5000`).

---

## 3. Проверка работы

1. **Статус сервера** — откройте в браузере:
   ```text
   http://127.0.0.1:5000/health
   ```
2. **Тестовый синтез WAV:**
   - В браузере:
     ```text
     http://127.0.0.1:5000/tts?text=Доктор,+Кальцит+и+Амия+прибыли+на+Родос+Айленд&speaker=eugene&speed=1.2
     ```
   - В Windows PowerShell (сохранить в `test.wav`):
     ```powershell
     $body = [System.Text.Encoding]::UTF8.GetBytes('{"text": "Доктор, Кальцит и Амия прибыли на Родос Айленд.", "speed": 1.2, "speaker": "eugene"}')
     Invoke-WebRequest -Method Post -Uri "http://127.0.0.1:5000/tts" `
       -ContentType "application/json; charset=utf-8" `
       -Body $body `
       -OutFile test.wav
     ```
   - В Linux (`curl`):
     ```bash
     curl -X POST http://127.0.0.1:5000/tts \
       -H "Content-Type: application/json" \
       -d '{"text": "Доктор, Кальцит и Амия прибыли на Родос Айленд.", "speed": 1.2, "speaker": "eugene"}' \
       --output test.wav
     ```
3. **Перезагрузка словаря Arknights без перезапуска сервера** (после правок и `python arknights_dict/build_dict.py` — сам скрипт работает сразу, а для автоматической генерации русских падежей новых терминов опционально установите `pip install pymorphy3`):
   ```bash
   curl -X POST http://127.0.0.1:5000/reload-dict
   ```
