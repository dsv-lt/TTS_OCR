# Автономный русский TTS для Arknights и OCR-текста (Silero v5.6 ONNX)

> Архив первоначального пайплайна обучения Piper VITS вынесен в отдельный репозиторий: https://github.com/dsv-lt/TTS_Legacy.

---

## О проекте

Лёгкий полностью офлайн синтезатор речи для чтения русского текста по **Arknights** и распознанного с экрана OCR-текста на Android (через Termux + системный TTS-мост) и на ПК (Intel / AMD CPU) поверх **Silero TTS v5.6 ONNX** (`48 кГц`, без PyTorch).

### Что решает проект
1. **Словарь произношения Arknights и очистка OCR (`arknights_dict/`):**
   - `clean_ocr_text` + `repair_ocr_homoglyphs` — склейка переносов строк, удаление UI-глифов, нормализация типографских апострофов (`Kal’tsit`) и починка латино-кириллических омоглифов (`Cарказ` → `Сарказ`).
   - `replacements.json` — транскрипция латиницы, имён, диакритики, цифровых кодов, фракций и аббревиатур (`Rhodes Island` → `Р+одос +Айлэнд`, `Dr. Kal'tsit` → `Д+октор Кальц+ит`, `Młynar`, `Mon3tr`, `L.G.D.`, `W` → `Ви`).
   - `regex_rules.json` — регулярные правила для сложных падежных основ и производных прилагательных (*Урсусский*, *Викторианский*, *Сиракузский*, *Казимежский*).
   - `arknights_stress_dict.json` — развёрнутый словарь ударений (`1667` словоформ), собираемый из `base_terms.json` через `build_dict.py`.
   - Автоматический сбор незнакомых имён собственных с заглавной буквы и неизвестной латиницы в `unknown_words.txt`, быстрый разбор через [`arknights_dict/review_unknown.py`](arknights_dict/review_unknown.py) и горячая перезагрузка словаря по `POST /reload-dict`.
2. **Локальный HTTP TTS-сервер (`tablet/tts_server.py` + `tablet/silero_tts.py`):**
   - Работает исключительно на `onnxruntime` + `numpy` + `num2words` через `silero-onnx-tts` (`v5_6_ru`), **без PyTorch, без GPU и без сборки Rust**.
   - 5 студийных русских голосов (`48 кГц`): `eugene`, `aidar`, `xenia`, `baya`, `kseniya`.
   - Встроенный в Silero v5.6 расстановщик ударений и омографов для обычных слов при полном приоритете явных `+`-ударений из словаря Arknights.
   - Плавная регулировка скорости речи через SSML `<prosody rate="...">` и паузы между предложениями.
3. **Плавающая кнопка Android + автозапуск Termux (`android_app/` + `POST /ocr` + `POST /tts`):**
   - Компактное Android-приложение (готовый APK `v1.0.3` в [**Releases**](https://github.com/dsv-lt/TTS_OCR/releases), автосборка в GitHub Actions) рисует перетаскиваемую кнопку сбоку экрана: **1 нажатие — старт/пауза** без Shizuku, без TalkBack и без ручного открытия Termux перед каждым чтением (`RUN_COMMAND`).
   - Быстрый попредложный конвейер (`POST /ocr` + потоковый предсинтез `/tts`, локальный `pixel-diff` на Android, `det_max_side=512`, пауза `0.06 с`) начинает озвучку за ~0.7–1.0 с после появления субтитров.
   - В приложении выбираются **1 мужской и 1 женский голос** — сервер автоматически определяет пол персонажа по [`arknights_dict/character_genders.py`](arknights_dict/character_genders.py) (с нечётким поиском при мелких опечатках OCR и записью новых спикеров в `unknown_speakers.txt`).
   - Полноэкранный OCR **PP-OCRv5 ONNX (`det` + `eslav_PP-OCRv5_mobile_rec`)** поверх `onnxruntime` + `Pillow` (без `OpenCV`) читает текст в любой части экрана и на любом фоне (тёмном, светлом и полупрозрачном).
4. **Интеграция с Android System TTS (`tablet/tts_server_plugin.js`):**
   - Плагин для **TTS Server 0.9** (Rhino JS + `EditorJS`), позволяющий при желании подключить локальный Silero как системный синтезатор Android (браузеры, читалки).

---

## Структура репозитория

| Путь | Назначение |
| :--- | :--- |
| [`arknights_dict/`](arknights_dict/GLOSSARY_GUIDE.md) | Словарь ударений Arknights, [`character_genders.py`](arknights_dict/character_genders.py) (М/Ж), очистка OCR-омоглифов и [`review_unknown.py`](arknights_dict/review_unknown.py) |
| [`android_app/`](android_app/app/src/main/java/com/dsvlt/ttsocroverlay/OverlayOcrService.kt) | Android-приложение с плавающей кнопкой (готовый APK в [Releases](https://github.com/dsv-lt/TTS_OCR/releases); `MediaProjection` + автозапуск Termux + М/Ж голоса) |
| [`tablet/tts_server.py`](tablet/tts_server.py) | Локальный HTTP-сервер (`GET /health`, `GET/POST /tts`, `POST /ocr`, `POST /ocr-tts`, `POST /ocr-reset`, `POST /reload-dict`) |
| [`tablet/setup_termux.sh`](tablet/setup_termux.sh) | Однокомандный установщик и обновитель зависимостей + `v5_6_ru` в Termux |
| [`tablet/start_termux.sh`](tablet/start_termux.sh) | Скрипт запуска в Termux с `termux-wake-lock` |
| [`tablet/tts_server_plugin.js`](tablet/tts_server_plugin.js) | Плагин для Android **TTS Server 0.9** |
| [`tablet/ocr_watcher.py`](tablet/ocr_watcher.py) | Автономный полноэкранный OCR-наблюдатель (`Shizuku rish` + `PP-OCRv5 ONNX` / `Tesseract` + `play-audio`) без TalkBack |
| [`tablet/ppocr_onnx.py`](tablet/ppocr_onnx.py) | Чистый ONNX-инференс `PP-OCRv5_mobile_det` + `eslav_PP-OCRv5_mobile_rec` (без OpenCV) |
| [`tablet/setup_ocr_termux.sh`](tablet/setup_ocr_termux.sh) | Установщик `python-pillow`, `play-audio` и моделей `PP-OCRv5 ONNX` (~12.5 МБ) в Termux |
| [`tablet/start_ocr.sh`](tablet/start_ocr.sh) | Скрипт запуска фоновой OCR-озвучки в Termux |
| [`tablet/ANDROID_SETUP.md`](tablet/ANDROID_SETUP.md) | Пошаговая инструкция установки и настройки на Android (Termux) |
| [`PC_INTEL_AMD.md`](PC_INTEL_AMD.md) | Инструкция запуска на ПК с Intel / AMD (Windows / Linux, CPU) |
| [`tests/`](tests/test_text_processor.py) | Модульные тесты словаря, обёртки Silero, HTTP-сервера и `ocr_watcher.py` |

---

## Быстрый старт

- **Android (Termux + TTS Server):** подробная инструкция в [`tablet/ANDROID_SETUP.md`](tablet/ANDROID_SETUP.md).
- **ПК (Windows / Linux, без GPU):** подробная инструкция в [`PC_INTEL_AMD.md`](PC_INTEL_AMD.md).

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install --no-deps "https://github.com/some1-in-here/silero-tts-onnx/archive/5449bae2b4afe742185ad39f9d817c3565f6232d.tar.gz"
silero-onnx models download v5_6_ru

python3 tablet/tts_server.py --speaker eugene
```

## Пополнение словаря и тесты

```bash
# Разобрать unknown_words.txt и применить изменения без перезапуска сервера
python3 arknights_dict/review_unknown.py
python3 arknights_dict/review_unknown.py --add-term "тер+езия" --reload

# Пересобрать словарь падежей вручную после правок в arknights_dict/base_terms.json
python3 arknights_dict/build_dict.py

# Обновить словарь работающего сервера без перезапуска
curl -X POST http://127.0.0.1:5000/reload-dict

# Запустить модульные тесты
python3 -m unittest discover -s tests -v
```
