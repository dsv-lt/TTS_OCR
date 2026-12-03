# Настройка офлайн-TTS на Android с нуля (Termux + Silero v5.6 ONNX)

Эта инструкция рассчитана на **чистый или полностью очищенный Termux** («Очистить данные» в настройках Android) и описывает развёртывание полностью автономного русского синтезатора речи (`48 кГц`) со словарём терминов **Arknights** и очисткой OCR-текста: без интернета после установки, без ПК, без PyTorch и без компиляции Rust.

---

## Что понадобится

1. **Termux с GitHub** (`termux/termux-app`).
2. **TTS Server `0.9_202307261647`** (`jing332/tts-server-android`) — системный TTS-мост Android.
3. ~200 МБ свободного места для весов `Silero v5.6 ONNX` (`v5_6_ru`).

---

## Шаг 1. Подготовка чистого Termux (с нуля)

> **Важно:** не ставьте Termux из Google Play — обновления пакетов там отключены. Если ранее стоял Termux из Google Play или F-Droid, удалите его перед установкой APK с GitHub.
>
> После полной очистки данных Termux (`Settings → Apps → Termux → Clear data`) внутри окружения ещё **нет `git` и подключённых репозиториев**. При этом установка пакетов через `pkg` до полного обновления базовой системы может вызвать рассинхрон `libcurl.so` и `openssl`, поэтому начинать нужно с прямого `apt full-upgrade`.

1. Если Termux устанавливается впервые — скачайте APK со страницы релизов `https://github.com/termux/termux-app/releases` (`termux-app_vX.XX.X+github-debug_arm64-v8a.apk` или `universal.apk`) и установите его.
2. Откройте Termux и поочерёдно выполните подготовительные команды:
   ```bash
   termux-setup-storage
   apt update && apt full-upgrade -y -o Dpkg::Options::="--force-confold"
   pkg install -y git
   ```
   - На запрос доступа к памяти нажмите **Разрешить**.
   - Флаг `-o Dpkg::Options::="--force-confold"` автоматически оставляет конфиги по умолчанию без интерактивных вопросов.

---

## Шаг 2. Клонирование проекта и установка Silero v5.6 ONNX

Выполните один блок команд — он скачает репозиторий `TTS_OCR` и запустит автоматический установщик:

```bash
git clone https://github.com/dsv-lt/TTS_OCR.git ~/TTS_OCR
cd ~/TTS_OCR
bash tablet/setup_termux.sh
```

Скрипт [`tablet/setup_termux.sh`](setup_termux.sh) последовательно сделает следующее:
1. Полностью обновит базовые пакеты (`apt update && apt full-upgrade`), затем установит `python`, `git`, `curl` и репозиторий `tur-repo`.
2. Обновит индекс пакетов (`pkg update -y`) и поставит готовые бинарники ARM64: `python-onnxruntime` и `python-numpy`.
3. Поставит `num2words` и движок `silero-tts-onnx` через `python3 -m pip install --no-deps` напрямую из `.tar.gz`-архива релиза (без тяжелого PyTorch, Rust и без зависимости от `git-remote-https`).
4. Скачает русский пакет **`v5_6_ru`** (~163 МБ, с проверкой SHA-256).
5. Проверит импорт всех модулей и прогонит модульные тесты (`unittest`).

<details>
<summary>Ручной вариант установки (если хочется выполнить команды по одной)</summary>

```bash
apt update && apt full-upgrade -y -o Dpkg::Options::="--force-confold"
pkg install -y python git curl tur-repo
pkg update -y
pkg install -y python-onnxruntime python-numpy

git clone https://github.com/dsv-lt/TTS_OCR.git ~/TTS_OCR
cd ~/TTS_OCR

python3 -m pip install num2words
python3 -m pip install --no-deps "https://github.com/some1-in-here/silero-tts-onnx/archive/5449bae2b4afe742185ad39f9d817c3565f6232d.tar.gz"
silero-onnx models download v5_6_ru

chmod +x tablet/start_termux.sh tablet/setup_termux.sh
python3 -m unittest discover -s tests
```

*(Для работы HTTP-сервера `soundfile` / `libsndfile` не требуются. Они нужны только если вы хотите запускать CLI `silero-onnx -o file.wav` напрямую.)*

</details>

Доступные студийные голоса в `v5_6_ru`:
- `eugene` — спокойный мужской (по умолчанию)
- `aidar` — глубокий мужской
- `xenia`, `baya`, `kseniya` — женские голоса

---

## Шаг 3. Запуск и проверка локального TTS-сервера

1. Запустите сервер из папки `~/TTS_OCR`:
   ```bash
   cd ~/TTS_OCR
   ./tablet/start_termux.sh eugene
   ```
   Полезные дополнительные флаги (передаются после имени голоса; `--auto-speaker` и `--enable-ocr` уже включены по умолчанию):
   - `--no-auto-speaker` — отключить автопереключение мужских и женских голосов Silero по префиксам вида `Кальцит: ...` / `Доктор: ...`;
   - `--default-speed 1.2` — базовый множитель скорости речи (по умолчанию `1.0`);
   - `--sentence-pause 0.06` — пауза между предложениями в секундах (по умолчанию `0.06`).

   Пример ручного запуска с переопределением скорости:
   ```bash
   ./tablet/start_termux.sh eugene --default-speed 1.2
   ```
   После загрузки появится строка:
   `TTS-сервер (Silero v5_6_ru) запущен на http://127.0.0.1:5000 ...`

2. **Проверка во второй сессии Termux** (смахните от левого края экрана вправо → **New session**):
   ```bash
   curl http://127.0.0.1:5000/health
   ```
   Вернётся JSON со статусом `ok`, списком голосов, `default_speed`, `sentence_pause` и числом словоформ в словаре Arknights (`dict_entries`).

3. **Проверка синтеза в WAV:**
   ```bash
   curl -G "http://127.0.0.1:5000/tts" \
     --data-urlencode "text=Доктор, Kal'tsit и Cарказ прибыли на Родос Айленд." \
     --data-urlencode "speaker=eugene" \
     --data-urlencode "speed=1.25" \
     -o /sdcard/Download/test_silero.wav
   ```
   Откройте `/sdcard/Download/test_silero.wav` в аудиоплеере и убедитесь в качестве звука (`48 кГц`).

---

## Шаг 4. Подключение к системному синтезу речи Android (`TTS Server 0.9`)

Чтобы этим голосом говорили системные функции Android («Озвучивание при нажатии», браузеры, читалки и т.д.), установите локальный мост **TTS Server**.

1. Скачайте последний стабильный релиз **TTS Server `0.9_202307261647`**:
   `https://github.com/jing332/tts-server-android/releases`
   Установите APK на устройство.

2. Откройте **TTS Server**. На главном экране **System TTS** откройте **верхнее меню** (справа вверху) → **Plugin Manager** *(в левой выдвижной шторке плагинов нет — там только `System TTS`, `System TTS forwarder`, `Microsoft TTS forwarder` и `Settings`)*. Нажмите **«+»** для создания плагина.

3. Вставьте код файла [`tablet/tts_server_plugin.js`](tts_server_plugin.js) целиком:
   ```javascript
   var PluginJS = {
       "name": "Arknights Offline Silero TTS (Termux)",
       "id": "arknights.local.silero.termux",
       "author": "dsv-lt",
       "description": "Локальный TTS-сервер в Termux (словарь Arknights + Silero v5.6 ONNX, 48 кГц)",
       "version": 4,

       "vars": {
           baseUrl: {
               label: "URL локального сервера",
               hint: "http://127.0.0.1:5000/tts"
           }
       },

       "getAudio": function (text, locale, voice, rate, volume, pitch) {
           var host = (typeof ttsrv !== "undefined" && ttsrv.userVars && ttsrv.userVars["baseUrl"])
               ? ttsrv.userVars["baseUrl"]
               : "http://127.0.0.1:5000/tts";

           // В TTS Server 0.9 ползунок Rate имеет шкалу 0..100, где 50 = 1.0x
           var speed = Number(rate);
           if (isNaN(speed) || speed <= 0) {
               speed = 1.0;
           } else if (speed > 5.0) {
               speed = speed / 50.0;
           }
           if (speed < 0.4) speed = 0.4;
           if (speed > 2.5) speed = 2.5;

           var payload = JSON.stringify({
               text: String(text || ""),
               speed: speed,
               speaker: String(voice || "")
           });

           var headers = {
               "Content-Type": "application/json; charset=utf-8",
               "Accept": "audio/wav"
           };

           var resp = ttsrv.httpPost(host, payload, headers);
           if (resp.isSuccessful()) {
               return resp.body().byteStream();
           }
           throw "Local Termux TTS error: HTTP " + resp.code();
       }
   };

   var EditorJS = {
       "getAudioSampleRate": function (locale, voice) {
           return 48000;
       },

       "isNeedDecode": function (locale, voice) {
           return true;
       },

       "getLocales": function () {
           return ["ru-RU"];
       },

       "getVoices": function (locale) {
           return {
               "eugene": "Silero: Евгений (мужской, спокойный)",
               "aidar": "Silero: Айдар (мужской, глубокий)",
               "xenia": "Silero: Ксения (женский)",
               "baya": "Silero: Бая (женский)",
               "kseniya": "Silero: Ксения-2 (женский)"
           };
       },

       "onLoadData": function () {},
       "onLoadUI": function (ctx, linerLayout) {},
       "onVoiceChanged": function (locale, voice) {}
   };
   ```

4. Сохраните плагин, включите его переключателем в **Plugin Manager**, затем нажмите на строку **`Please click here to set variables`** (красный значок **`1`**), введите `http://127.0.0.1:5000/tts` и сохраните.

5. Вернитесь на главный экран **System TTS**:
   - Нажмите **`+` → `Add plugin TTS`** и выберите **Arknights Offline Silero TTS (Termux)**.
   - *(В сборке `0.9_202307261647` при открытии экрана редактирования всплывает окно `NoSuchMethodException: no such method: onLoadData (PluginTtsEditActivity)` — просто нажмите **OK**, оно не мешает работе.)*
   - Выберите **Locale: `русский (Россия)`**, нужный голос **Silero** и темп (`Rate: 50` = `1.0x`, `60–75` = `1.2x–1.5x`). Проверьте кнопкой воспроизведения и сохраните.
   - На главном экране **System TTS** **снимите галочки с китайской группы по умолчанию** (`示例-旁白对话BGM` / `Edge` / `bgm`), оставив галочку только на добавленном голосе.

6. Назначьте **TTS Server** системным синтезатором Android:
   - Откройте **Настройки Android → Специальные возможности → Синтез речи** (или **Система → Язык и ввод → Синтез речи**).
   - В пункте **Предпочитаемый модуль** выберите **TTS Server**.
   - Нажмите **«Прослушать пример»**.

---

## Шаг 5. Настройка фоновой работы и батареи

1. **Исключения энергосбережения:**
   - В **Настройки → Приложения → Termux → Батарея** и **TTS Server → Батарея** выберите **«Не ограничивать» / «Управление вручную»** и разрешите работу в фоне.
2. **Wakelock в Termux:**
   - Скрипт `start_termux.sh` автоматически вызывает `termux-wake-lock`. Убедитесь, что в шторке уведомлений Android висит статус `wake lock held`.
3. **Android 12+ (`[Process completed (signal 9)]`):**
   - В **Настройках для разработчиков** включите **«Отключить ограничение дочерних процессов»** (*Disable child process restrictions*).

---

## Шаг 6. Плавающая боковая кнопка Android (без Shizuku и без TalkBack)

Самый удобный способ озвучки YouTube и сюжета игры — наше небольшое Android-приложение **`Arknights TTS OCR`** (`android_app/`). Оно рисует маленькую перетаскиваемую кнопку сбоку экрана (как быстрая кнопка вызова) и само запускает сервер в Termux в фоне при первом нажатии:

- **Серый ярлык (`▶`)** — выключено / пауза (сканирование остановлено, текущая озвучка прервана, нагрузка 0%);
- **Жёлтый (`…`)** — приложение само запускает локальный сервер в Termux и ждёт готовности;
- **Зелёный (`❚❚`)** — экран сканируется целиком (`PP-OCRv5 ONNX`), реплики читаются мужским или женским голосом в зависимости от персонажа.

1. **Обновите репозиторий в Termux и скачайте готовый APK (`v1.0.3`):**
   - Откройте Termux и обновите серверную часть проекта (важно для работы быстрого конвейера `/ocr` и переключения голосов М/Ж):
     ```bash
     cd ~/TTS_OCR && git pull
     ```
   - Откройте страницу релизов проекта: **`https://github.com/dsv-lt/TTS_OCR/releases`**
   - Скачайте файл **`Arknights-TTS-OCR-v1.0.3.apk`** из последнего релиза и установите его на устройство. *(Самые свежие промежуточные сборки также доступны в GitHub → вкладка **Actions** → последний успешный запуск `Build Android APK` → **Artifacts** → `Arknights-TTS-OCR-debug-apk`.)*

2. **Однократная настройка разрешений:**
   - Убедитесь, что выполнен `bash tablet/setup_termux.sh` — скрипт уже включил `allow-external-apps = true` в `~/.termux/termux.properties` и скачал модели `PP-OCRv5`.
   - В настройках Android для приложения **Termux** разрешите **«Поверх других окон»** (нужно Android 10+ для фонового запуска служб) и снимите ограничения батареи (Шаг 5).
   - Откройте **Arknights TTS OCR**:
     - нажмите **«1. Выдать право "Поверх других окон"»** и включите тумблер;
     - нажмите **«2. Разрешить автозапуск команд в Termux»** (если диалог не открылся, нажмите кнопку ниже **«Настройки приложения» → Разрешения → Дополнительные разрешения → `Run commands in Termux environment`**).

3. **Выберите голоса и покажите боковую кнопку:**
   - В приложении выберите **1 мужской голос** (`eugene` / `aidar`), **1 женский голос** (`xenia` / `baya` / `kseniya`), голос рассказчика, скорость речи и режим (`Очередь` или `Прерывать`).
   - Нажмите **«Показать боковую кнопку OCR»** и подтвердите системный запрос записи экрана один раз (пока кнопка не скрыта, при нажатиях ВКЛ/ВЫКЛ повторный диалог больше не появится).
   - Переключитесь в YouTube, нажмите на серую кнопку сбоку — она станет зелёной и начнёт читать сюжет. Повторное нажатие мгновенно ставит чтение на паузу.

> **Запасной консольный вариант (если не ставить APK):** можно запускать в Termux консольный наблюдатель [`tablet/ocr_watcher.py`](ocr_watcher.py) через Shizuku (`~/rish`): `bash tablet/setup_ocr_termux.sh`, проверка `python3 tablet/ocr_watcher.py --calibrate`, запуск `./tablet/start_ocr.sh --speed 1.25`.

---

## Шаг 7. Разбор и пополнение словаря прямо в Termux

Все незнакомые слова с заглавной буквы в середине фраз и неизвестные латинские токены автоматически сохраняются в `~/TTS_OCR/unknown_words.txt`, а имена говорящих персонажей, которых ещё нет в базе М/Ж пола, — в `~/TTS_OCR/unknown_speakers.txt`. Диагностика автозапуска и распознанных имён пишется в `~/TTS_OCR/server.log`. Для быстрого разбора слов без ручной правки JSON используйте [`arknights_dict/review_unknown.py`](../arknights_dict/review_unknown.py):

```bash
cd ~/TTS_OCR

# Посмотреть накопленных кандидатов
python3 arknights_dict/review_unknown.py

# Добавить русское слово с ударением ('+' перед гласной), пересобрать падежи и обновить работающий сервер
python3 arknights_dict/review_unknown.py --add-term "тал+ант" --reload

# Добавить несклоняемое слово (без генерации падежей)
python3 arknights_dict/review_unknown.py --add-term "янь+у" --indeclinable --reload

# Добавить замену латиницы или сокращения
python3 arknights_dict/review_unknown.py --add-repl "Sui=С+уй" --reload

# Удалить ложное срабатывание из unknown_words.txt
python3 arknights_dict/review_unknown.py --ignore "Второстепенное"
```

---

## Шаг 8. Частые проблемы и решения

| Проблема | Причина и решение |
| :--- | :--- |
| `SSL_set_quic_tls_early_data_enabled` / `Failed to run the 'curl' command` | Рассинхрон `libcurl.so` и старого `openssl` из APK (ломает `pkg`, `curl` и `git` по HTTPS). Исправьте в обход `pkg`: `apt update && apt full-upgrade -y -o Dpkg::Options::="--force-confold"`. |
| `git: command not found` после очистки Termux | Выполните Шаг 1: `apt update && apt full-upgrade -y -o Dpkg::Options::="--force-confold" && pkg install -y git`. |
| `E: Unable to locate package python-onnxruntime` | Нужен `tur-repo` и повторный `pkg update -y`: `pkg install -y tur-repo && pkg update -y && pkg install -y python-onnxruntime python-numpy`. |
| `pip install onnxruntime` пытается собираться из исходников | Не ставьте `onnxruntime` через `pip` в Termux — ставьте бинарный пакет `pkg install -y python-onnxruntime python-numpy`, а `silero-tts-onnx` ставьте с `--no-deps`. |
| `No model bundle found for 'v5_6_ru'` | Выполните `silero-onnx models download v5_6_ru` при включённом интернете. |
| `Connection refused` на `127.0.0.1:5000` | Сервер в Termux не запущен или выгружен системой. Запустите `./tablet/start_termux.sh eugene` и проверьте настройки батареи (Шаг 5). |
| Вспышка `NoSuchMethodException: onLoadData` в TTS Server | Особенность сборки `0.9_202307261647`: нажмите **OK**, на работу плагина не влияет. |
| `Permission denied` / ошибка `dex` при запуске `~/rish` на Android 14+ | Файлы `rish` и `rish_shizuku.dex` должны лежать внутри Termux (`~/`), а не в `/sdcard/`, и иметь права `chmod +x ~/rish`. Перед запуском убедитесь, что служба Shizuku запущена. |
| `ocr_watcher.py` не видит текст или читает лишние надписи интерфейса | Сделайте калибровку на паузе видео (`python3 tablet/ocr_watcher.py --calibrate`), откройте `/sdcard/Download/ocr_debug_boxes.png` и скорректируйте `--min-confidence` (например, `0.70`) или `--crop`. |
| Вылет боковой кнопки / не стартует сервер из APK | Откройте приложение **Arknights TTS OCR** и посмотрите блок **«Последняя зафиксированная ошибка»** (есть кнопка копирования стека), а в Termux проверьте лог фонового запуска: `cat ~/TTS_OCR/server.log`. Также проверьте, что в `~/.termux/termux.properties` есть `allow-external-apps = true`, а у **Termux** и **Arknights TTS OCR** выданы разрешения «Поверх других окон» и `RUN_COMMAND`. |
| Конфликт подписи при установке Termux APK | Ставьте все APK Termux только с GitHub (`termux/termux-app`); при переходе с F-Droid/Google Play предварительно удалите старый Termux. |
