"""Локальный HTTP TTS-сервер для Android / ПК на базе Silero v5.6 ONNX (127.0.0.1:5000)."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Добавляем корень репозитория в sys.path при прямом запуске из Termux.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.text_processor import ArknightsTextProcessor  # noqa: E402
from tablet.silero_tts import SileroOnnxTTS  # noqa: E402


DIALOGUE_PREFIX_RE = re.compile(r"^\s*([А-ЯЁа-яёA-Za-z'\s.-]{2,28})\s*:\s*(.+)$", re.DOTALL)


def load_character_voices(path: Path | None) -> dict[str, str]:
    """Загружает карту 'имя персонажа -> голос Silero'."""
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k).strip().lower(): str(v).strip() for k, v in raw.items() if str(k).strip() and str(v).strip()}


class TTSServiceState:
    """Потокобезопасное состояние сервера (Silero ONNX + словарь Arknights + LRU-кэш)."""

    def __init__(
        self,
        tts: SileroOnnxTTS,
        processor: ArknightsTextProcessor,
        cache_size: int = 128,
        auto_speaker: bool = False,
        character_voices_path: Path | None = None,
        default_speed: float = 1.0,
    ) -> None:
        self.tts = tts
        self.processor = processor
        self.cache_size = max(0, int(cache_size))
        self.auto_speaker = auto_speaker
        self.character_voices_path = character_voices_path
        self.default_speed = round(max(0.4, min(2.5, float(default_speed))), 2)
        self.character_voices: dict[str, str] = load_character_voices(character_voices_path)
        self._cache: OrderedDict[tuple[str, float, str], bytes] = OrderedDict()
        self.lock = threading.Lock()

    def reload_dictionaries(self) -> int:
        """Перезагружает словарь ударений и карту персонажей, сбрасывая кэш аудио."""
        with self.lock:
            self.processor.reload()
            self.character_voices = load_character_voices(self.character_voices_path)
            self._cache.clear()
            return len(self.processor.stress_dict)

    def resolve_dialogue_speaker(self, text: str, explicit_speaker: str | None) -> tuple[str, str | None]:
        """Если включён auto_speaker и строка начинается с 'Имя: ...', подставляет голос персонажа."""
        if not self.auto_speaker:
            return text, explicit_speaker

        match = DIALOGUE_PREFIX_RE.match(text)
        if not match:
            return text, explicit_speaker

        raw_name, body = match.group(1).strip(), match.group(2).strip()
        if not body:
            return text, explicit_speaker

        mapped = self.character_voices.get(raw_name.lower())
        if mapped:
            return body, mapped
        return text, explicit_speaker

    def synthesize_cached(self, text: str, speed: float = 1.0, speaker: str | None = None) -> bytes:
        """Готовит текст, проверяет LRU-кэш и при промахе синтезирует WAV."""
        effective_speed = round(max(0.4, min(2.5, float(speed) * self.default_speed)), 2)
        with self.lock:
            clean_text, routed_speaker = self.resolve_dialogue_speaker(text, speaker)
            active_speaker = self.tts.resolve_speaker(routed_speaker)
            prepared = self.processor.process(clean_text, allowed_chars=self.tts.allowed_chars)
            cache_key = (prepared, effective_speed, active_speaker)

            if self.cache_size > 0 and cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

            wav_bytes = self.tts.synthesize_wav_bytes(prepared, speed=effective_speed, speaker=active_speaker)
            if self.cache_size > 0:
                self._cache[cache_key] = wav_bytes
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return wav_bytes


def make_handler(state: TTSServiceState) -> type[BaseHTTPRequestHandler]:
    class TTSHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_wav(self, wav_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def _health_payload(self) -> dict[str, Any]:
            return {
                "status": "ok",
                "engine": "silero",
                "model": str(state.tts.model_path),
                "sample_rate": state.tts.sample_rate,
                "speaker": state.tts.default_speaker,
                "speakers": state.tts.speakers,
                "default_speed": state.default_speed,
                "sentence_pause": state.tts.sentence_pause_sec,
                "auto_speaker": state.auto_speaker,
                "character_voices": len(state.character_voices),
                "dict_entries": len(state.processor.stress_dict),
                "cache_items": len(state._cache),
                "endpoints": ["GET /", "GET /health", "GET|POST /tts", "POST /reload-dict"],
            }

        def _synthesize_response(self, text: str, speed: float, speaker: str | None = None) -> None:
            if not text.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Параметр text пуст"})
                return
            wav_bytes = state.synthesize_cached(text, speed=speed, speaker=speaker)
            self._send_wav(wav_bytes)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/health"}:
                self._send_json(HTTPStatus.OK, self._health_payload())
                return

            if parsed.path == "/tts":
                params = parse_qs(parsed.query)
                text = params.get("text", [""])[0]
                speaker = (params.get("speaker") or params.get("voice") or [None])[0]
                try:
                    speed = float(params.get("speed", ["1.0"])[0])
                except ValueError:
                    speed = 1.0
                self._synthesize_response(text, speed, speaker=speaker)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Неизвестный маршрут"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/reload-dict":
                count = state.reload_dictionaries()
                self._send_json(HTTPStatus.OK, {"status": "reloaded", "dict_entries": count})
                return

            if parsed.path != "/tts":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Неизвестный маршрут"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len).decode("utf-8", errors="replace") if content_len > 0 else ""
            ctype = self.headers.get("Content-Type", "").lower()

            text = ""
            speed = 1.0
            speaker: str | None = None
            if "application/json" in ctype:
                try:
                    data = json.loads(raw_body or "{}")
                    text = str(data.get("text", ""))
                    speed = float(data.get("speed", 1.0))
                    raw_speaker = data.get("speaker") or data.get("voice")
                    speaker = str(raw_speaker).strip() if raw_speaker else None
                except (json.JSONDecodeError, TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректный JSON"})
                    return
            elif "application/x-www-form-urlencoded" in ctype:
                form = parse_qs(raw_body)
                text = form.get("text", [""])[0]
                speaker = (form.get("speaker") or form.get("voice") or [None])[0]
                try:
                    speed = float(form.get("speed", ["1.0"])[0])
                except ValueError:
                    speed = 1.0
            else:
                text = raw_body

            self._synthesize_response(text, speed, speaker=speaker)

        def log_message(self, format: str, *args: object) -> None:
            sys.stdout.write(f"[TTS] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

    return TTSHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Локальный HTTP TTS-сервер для Android / ПК (Silero v5.6 ONNX)")
    parser.add_argument(
        "--speaker",
        default="eugene",
        help="Голос по умолчанию (eugene, aidar, xenia, baya, kseniya)",
    )
    parser.add_argument("--silero-version", default="v5_6_ru", help="Версия модели silero-onnx")
    parser.add_argument(
        "--silero-model-dir",
        type=Path,
        default=None,
        help="Папка с ONNX-файлами Silero (по умолчанию ~/.local/share/silero-onnx)",
    )
    parser.add_argument(
        "--lower-memory",
        action="store_true",
        help="Экономичный режим ОЗУ для ONNX-сессий Silero",
    )
    parser.add_argument("--dict-dir", type=Path, default=PROJECT_ROOT / "arknights_dict")
    parser.add_argument(
        "--character-voices",
        type=Path,
        default=PROJECT_ROOT / "arknights_dict" / "character_voices.json",
        help="JSON с привязкой имён персонажей к голосам Silero",
    )
    parser.add_argument(
        "--auto-speaker",
        action="store_true",
        help="Автоматически переключать голос по префиксу 'Имя: текст'",
    )
    parser.add_argument(
        "--default-speed",
        type=float,
        default=1.0,
        help="Базовый множитель скорости речи (по умолчанию 1.0)",
    )
    parser.add_argument(
        "--sentence-pause",
        type=float,
        default=0.15,
        help="Пауза между предложениями в секундах (по умолчанию 0.15)",
    )
    parser.add_argument("--cache-size", type=int, default=128, help="Размер LRU-кэша фраз (0 — отключить)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--unknown-log",
        type=Path,
        default=PROJECT_ROOT / "unknown_words.txt",
        help="Файл для записи незнакомых имён с заглавной буквы",
    )
    args = parser.parse_args()

    tts = SileroOnnxTTS(
        model_dir=args.silero_model_dir,
        version=args.silero_version,
        speaker=args.speaker,
        lower_memory=args.lower_memory,
        sentence_pause_sec=max(0.0, args.sentence_pause),
    )
    processor = ArknightsTextProcessor(
        dict_dir=args.dict_dir,
        unknown_words_log=args.unknown_log,
    )
    state = TTSServiceState(
        tts=tts,
        processor=processor,
        cache_size=args.cache_size,
        auto_speaker=args.auto_speaker,
        character_voices_path=args.character_voices,
        default_speed=args.default_speed,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"TTS-сервер (Silero {args.silero_version}) запущен на http://{args.host}:{args.port} "
        f"(голос: {tts.default_speaker}, автоголос: {args.auto_speaker}, словарь: {len(processor.stress_dict)} форм)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
