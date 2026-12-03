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
        },
        apiToken: {
            label: "X-API-Token (необязательно)",
            hint: ""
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
        if (typeof ttsrv !== "undefined" && ttsrv.userVars && ttsrv.userVars["apiToken"]) {
            var token = String(ttsrv.userVars["apiToken"]).trim();
            if (token.length > 0) {
                headers["X-API-Token"] = token;
            }
        }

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
