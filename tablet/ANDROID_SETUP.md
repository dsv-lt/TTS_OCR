# Настройка офлайн-TTS на Android (Termux + Silero v5.6 ONNX)

Эта инструкция описывает установку полностью автономного русского синтезатора речи (`48 кГц`) со словарём терминов **Arknights** на Android-устройство: работает без интернета и без ПК, без PyTorch и без компиляции Rust.

---

## Что понадобится

1. **APK-файл Termux** — с официального GitHub (`termux/termux-app`).
2. **APK-файл системного TTS-моста** — **TTS Server `0.9_202307261647`** (`jing332/tts-server-android`).
3. ~200 МБ свободного места для весов `Silero v5.6 ONNX` (`v5_6_ru`, скачиваются один раз командой `silero-onnx`).

---

## Шаг 1. Скачивание и установка Termux с GitHub

> **Важно:** не устанавливайте Termux из Google Play (версия там устарела и не получает обновления пакетов). Также **не смешивайте** сборки из F-Droid и GitHub: все приложения семейства Termux должны быть подписаны одним ключом. Если Termux у вас уже стоял из F-Droid или Google Play — предварительно полностью удалите его.

1. Откройте на Android-устройстве страницу релизов официального репозитория Termux:
   `https://github.com/termux/termux-app/releases`
2. В самом верхнем релизе раскройте **Assets** и скачайте:
   - **`termux-app_vX.XX.X+github-debug_arm64-v8a.apk`** — для современных 64-битных Android-устройств;
   - или **`termux-app_vX.XX.X+github-debug_universal.apk`** — универсальный вариант.
3. Установите скачанный `.apk` (разрешите установку из неизвестных источников при запросе) и откройте **Termux**.
4. Выдайте доступ к общей памяти устройства (папка `Download`) для удобного сохранения тестовых WAV:
   ```bash
   termux-setup-storage
   ```

---

## Шаг 2. Установка зависимостей и модели Silero v5.6

Быстрый вариант одной командой после `git clone https://github.com/dsv-lt/TTS_OCR.git ~/TTS_OCR && cd ~/TTS_OCR`:
```bash
bash tablet/setup_termux.sh
```
Скрипт автоматически поставит `python-onnxruntime`, `python-numpy`, `num2words`, `silero-tts-onnx` и скачает модель `v5_6_ru` (если она ещё не загружена). Либо выполните шаги вручную:

1. Обновите пакеты и установите Python, Git, curl и репозиторий `tur-repo` (готовые бинарники `onnxruntime` и `numpy` под ARM64):
   ```bash
   pkg update && pkg upgrade -y
   pkg install -y python git curl tur-repo
   pkg install -y python-onnxruntime python-numpy
   ```
   *(Если `pkg upgrade` спросит о замене конфигов по умолчанию, нажмите `Enter` — выбрать `N`.)*

2. Склонируйте проект:
   ```bash
   git clone https://github.com/dsv-lt/TTS_OCR.git ~/TTS_OCR
   cd ~/TTS_OCR
   ```

3. Установите `num2words`, движок `silero-tts-onnx` и скачайте русский пакет `v5_6_ru` (~163 МБ, с проверкой SHA-256):
   ```bash
   pip install num2words
   pip install --no-deps "git+https://github.com/some1-in-here/silero-tts-onnx.git@v0.10.0"
   silero-onnx models download v5_6_ru
   ```
   *(Опционально: если планируете сохранять WAV напрямую через консольную утилиту `silero-onnx -o file.wav`, дополнительно выполните `pkg install -y libsndfile && pip install soundfile`. Для работы самого TTS-сервера это не требуется.)*

Доступные студийные голоса в `v5_6_ru`:
- `eugene` — спокойный мужской (по умолчанию)
- `aidar` — глубокий мужской
- `xenia`, `baya`, `kseniya` — женские голоса

---

## Шаг 3. Запуск и проверка локального TTS-сервера

1. Выдайте права на запуск и стартаните сервер:
   ```bash
   cd ~/TTS_OCR
   chmod +x tablet/start_termux.sh
   ./tablet/start_termux.sh eugene
   ```
   *(Чтобы в диалогах вида `Кальцит: ...` / `Доктор: ...` голос автоматически переключался на мужской/женский по [`arknights_dict/character_voices.json`](../arknights_dict/character_voices.json), добавьте `--auto-speaker`: `./tablet/start_termux.sh eugene --auto-speaker`.)*
   Появится строка:
   `TTS-сервер (Silero v5_6_ru) запущен на http://127.0.0.1:5000 ...`

2. **Проверка во второй вкладке Termux** (смахните от левого края экрана вправо → **New session**):
   ```bash
   curl http://127.0.0.1:5000/health
   ```
   Вернётся JSON со списком доступных голосов и количеством форм в словаре Arknights (`dict_entries`).

3. **Проверка синтеза WAV:**
   ```bash
   curl -G "http://127.0.0.1:5000/tts" \
     --data-urlencode "text=Доктор, Кальцит и Амия прибыли на Родос Айленд." \
     --data-urlencode "speaker=eugene" \
     --data-urlencode "speed=1.25" \
     -o /sdcard/Download/test_silero.wav
   ```
   Откройте `/sdcard/Download/test_silero.wav` в любом аудиоплеере и убедитесь в качестве звука.

---

## Шаг 4. Подключение к системному синтезу речи Android (`TTS Server 0.9`)

Чтобы этим голосом говорили встроенные функции Android («Озвучивание при нажатии», браузеры, читалки и т.д.), нужен системный TTS-мост.

1. Скачайте последний стабильный APK **TTS Server** (`0.9_202307261647`) со страницы релизов:
   `https://github.com/jing332/tts-server-android/releases`
   Установите APK на устройство.

2. Откройте **TTS Server** → на главном экране **System TTS** откройте **верхнее меню** (справа вверху) → выберите **Plugin Manager** *(в левой шторке плагинов нет — там только `System TTS`, `System TTS forwarder`, `Microsoft TTS forwarder` и `Settings`)*. Нажмите **«+»** для добавления нового плагина.

3. Вставьте содержимое файла [`tablet/tts_server_plugin.js`](tts_server_plugin.js) из этого репозитория (или скопируйте блок ниже):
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
   Сохраните плагин и включите его переключателем в **Plugin Manager**. После сохранения нажмите **`Please click here to set variables`** (красный значок **`1`**), введите `http://127.0.0.1:5000/tts` и сохраните.

4. Вернитесь на главный экран **System TTS**:
   - Нажмите **`+` → `Add plugin TTS`** → выберите плагин **Arknights Offline Silero TTS (Termux)**.
   - *(Примечание: в сборке `0.9_202307261647` при открытии экрана `Edit the plugin TTS` всплывает окно `NoSuchMethodException: no such method: onLoadData (PluginTtsEditActivity)` — просто нажмите **OK**, это особенность сборки и на работу TTS не влияет.)*
   - Выберите **Locale: `русский (Россия)`**, любой из 5 голосов **Silero** и комфортный темп (`Rate: 50` = `1.0x`, `60–75` = `1.2x–1.5x`). Проверьте кнопкой воспроизведения и сохраните.
   - На главном экране **System TTS** **снимите галочки с китайской группы по умолчанию** (`示例-旁白对话BGM` / `Edge` / `bgm`) и оставьте галочку только на добавленном голосе.

5. Назначьте TTS Server системным движком Android:
   - Откройте **Настройки Android → Специальные возможности → Синтез речи** (или **Система → Язык и ввод → Синтез речи**).
   - В пункте **Предпочитаемый модуль** выберите **TTS Server**.
   - Нажмите **«Прослушать пример»**.

---

## Шаг 5. Настройка фоновой работы и батареи

1. **Исключения энергосбережения:**
   - В **Настройки → Приложения → Termux → Батарея** (и **TTS Server → Батарея**) выберите **«Не ограничивать» / «Управление вручную»** и разрешите работу в фоне.
2. **Wakelock в Termux:**
   - Скрипт `start_termux.sh` автоматически вызывает `termux-wake-lock`. Убедитесь, что в шторке висит уведомление `wake lock held`.
3. **Android 12+ (`[Process completed (signal 9)]`):**
   - В **Настройках для разработчиков** включите **«Отключить ограничение дочерних процессов»** (*Disable child process restrictions*).

---

## Шаг 6. Озвучка текста с YouTube

- **Если текст «вшит» в видео (запись сюжета игры):**
  1. Откройте **Настройки → Специальные возможности → Озвучивание при нажатии** (*Select to Speak*).
  2. Включите плавающую кнопку и **«Чтение текста на изображениях»** (OCR) в настройках функции.
  3. На паузе обведите нужный блок текста — он зачитается через Termux.
- **Если на видео есть субтитры (`CC`):**
  - Можно использовать браузер Android с расширениями (например, Firefox или Edge Canary) и озвучкой субтитров через системный Android TTS.

---

## Шаг 7. Пополнение словаря Arknights на устройстве

Незнакомые слова с заглавной буквы в середине предложений автоматически записываются в `~/TTS_OCR/unknown_words.txt`.

1. Просмотрите новые имена:
   ```bash
   cat ~/TTS_OCR/unknown_words.txt
   ```
2. Добавьте их (со знаком `+` перед ударной гласной) в `~/TTS_OCR/arknights_dict/base_terms.json`, `replacements.json` или `regex_rules.json` и пересоберите словарь *(работает без доп. пакетов; для автогенерации русских падежей опционально поставьте `pip install pymorphy3`)*:
   ```bash
   cd ~/TTS_OCR
   python3 arknights_dict/build_dict.py
   ```
3. Примените правки без перезапуска сервера:
   ```bash
   curl -X POST http://127.0.0.1:5000/reload-dict
   ```

---

## Шаг 8. Частые проблемы и решения

| Проблема | Причина и решение |
| :--- | :--- |
| Конфликт подписи при установке Termux с GitHub | Ранее стоял Termux из F-Droid или Google Play. Полностью удалите старый Termux и установите `.apk` с GitHub заново. |
| `pip install onnxruntime` пытается компилироваться | Ставьте бинарники Termux: `pkg install tur-repo && pkg install python-onnxruntime python-numpy`. |
| `No model bundle found for 'v5_6_ru'` при запуске | Выполните однократно `silero-onnx models download v5_6_ru` (при подключённом интернете). |
| Ошибка `Connection refused` на `127.0.0.1:5000` | Сервер в Termux не запущен или выгружен системой. Запустите `./tablet/start_termux.sh eugene` и проверьте настройки батареи (Шаг 5). |
| Процесс падает с `signal 9` на Android 12+ | Включите **«Отключить ограничение дочерних процессов»** в настройках разработчика. |
