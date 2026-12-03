"""Локальный HTTP TTS/OCR-сервер для Android / ПК на базе Silero v5.6 ONNX (127.0.0.1:5000)."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hmac
import io
import json
import math
import os
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import parse_qs, quote, urlparse

from PIL import Image, UnidentifiedImageError

# Добавляем корень репозитория в sys.path при прямом запуске из Termux.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.character_genders import (  # noqa: E402
    _normalize_speaker_name,
    all_known_character_names,
    infer_gender_from_speech,
    match_character_name,
)
from arknights_dict.text_processor import ArknightsTextProcessor  # noqa: E402
from tablet.silero_tts import SileroOnnxTTS, split_sentences  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover
    from tablet.ocr_watcher import OCRWatcher


DIALOGUE_PREFIX_RE = re.compile(r"^\s*([^\s:][^:]{0,31})\s*:\s*(.+)$", re.DOTALL)
_TOKEN_REDACT_RE = re.compile(r"([?&]token=)[^&\s\"']+")
MAX_TTS_BODY_BYTES = 256 * 1024
MAX_OCR_IMAGE_BYTES = 10 * 1024 * 1024
MAX_TTS_TEXT_CHARS = 4000
MAX_IMAGE_PIXELS = 16_000_000
MAX_SESSION_SPEAKERS = 512
MAX_UNKNOWN_SPEAKERS = 5000
LOCAL_ORIGIN_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def load_character_voices(path: Path | None) -> dict[str, str]:
    """Загружает карту 'имя персонажа -> голос Silero'."""
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    result: dict[str, str] = {}
    for k, v in raw.items():
        norm = _normalize_speaker_name(str(k))
        voice = str(v).strip()
        if norm and voice:
            result[norm] = voice
    return result


def _open_rgb_image(image_bytes: bytes) -> Any:
    with Image.open(io.BytesIO(image_bytes)) as img:
        return img.convert("RGB")


def _is_allowed_origin(origin: str | None) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin.strip())
    return parsed.hostname in LOCAL_ORIGIN_HOSTS


def _is_loopback_host(host_header: str | None) -> bool:
    if not host_header:
        return False
    parsed = urlparse(f"http://{host_header.strip()}")
    return parsed.hostname in LOCAL_ORIGIN_HOSTS


def _looks_like_speaker_label(raw_name: str) -> bool:
    tokens = [tok.strip(".,:;!?\"'«»()[]") for tok in raw_name.split()]
    tokens = [tok for tok in tokens if tok]
    if not (1 <= len(tokens) <= 3):
        return False
    if any(ch.isdigit() for ch in raw_name):
        return False
    return all((not tok[0].isalpha()) or tok[0].isupper() for tok in tokens)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """HTTP-сервер с SO_REUSEADDR и daemon-потоками для быстрого перезапуска."""

    allow_reuse_address = True
    daemon_threads = True


class TTSServiceState:
    """Потокобезопасное состояние сервера (Silero ONNX + PP-OCRv5 ONNX + словарь Arknights + LRU-кэш)."""

    def __init__(
        self,
        tts: SileroOnnxTTS,
        processor: ArknightsTextProcessor,
        cache_size: int = 128,
        auto_speaker: bool = False,
        character_voices_path: Path | None = None,
        default_speed: float = 1.0,
        male_speaker: str = "eugene",
        female_speaker: str = "xenia",
        ocr_watcher: "OCRWatcher | None" = None,
        ocr_factory: Callable[[], "OCRWatcher"] | None = None,
        api_token: str | None = None,
        unknown_speakers_log: Path | None = None,
        log_text: bool = False,
    ) -> None:
        self.tts = tts
        self.processor = processor
        self.cache_size = max(0, int(cache_size))
        self.auto_speaker = auto_speaker
        self.character_voices_path = character_voices_path
        self.default_speed = round(max(0.4, min(2.5, float(default_speed))), 2)
        self.male_speaker = self.tts.resolve_speaker(male_speaker)
        self.female_speaker = self.tts.resolve_speaker(female_speaker)
        self.character_voices: dict[str, str] = load_character_voices(character_voices_path)
        self.ocr_watcher = ocr_watcher
        self._ocr_factory = ocr_factory
        self.api_token = api_token.strip() if api_token and api_token.strip() else None
        self.unknown_speakers_log = unknown_speakers_log
        self.log_text = bool(log_text)
        self._unknown_speakers_seen: set[str] = self._load_unknown_speakers_seen()
        self._session_speaker_genders: OrderedDict[str, str] = OrderedDict()
        self._cache: OrderedDict[tuple[str, float, str], bytes] = OrderedDict()
        self.lock = threading.Lock()
        self.synth_lock = threading.Lock()
        self.ocr_lock = threading.Lock()
        self.ocr_decode_sem = threading.BoundedSemaphore(2)

    def _load_unknown_speakers_seen(self) -> set[str]:
        if self.unknown_speakers_log is None or not self.unknown_speakers_log.is_file():
            return set()
        return {
            line.strip().lower()
            for line in self.unknown_speakers_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    def _record_unknown_speaker(self, raw_name: str) -> None:
        if self.unknown_speakers_log is None or len(self._unknown_speakers_seen) >= MAX_UNKNOWN_SPEAKERS:
            return
        cleaned = raw_name.strip()
        norm = cleaned.lower()
        if not (2 <= len(cleaned) <= 28) or norm in self._unknown_speakers_seen:
            return
        self._unknown_speakers_seen.add(norm)
        self.unknown_speakers_log.parent.mkdir(parents=True, exist_ok=True)
        with self.unknown_speakers_log.open("a", encoding="utf-8") as f:
            f.write(f"{cleaned}\n")

    def _remember_session_gender(self, norm_name: str, gender: str) -> None:
        self._session_speaker_genders[norm_name] = gender
        self._session_speaker_genders.move_to_end(norm_name)
        while len(self._session_speaker_genders) > MAX_SESSION_SPEAKERS:
            self._session_speaker_genders.popitem(last=False)

    def known_speakers_set(self) -> set[str]:
        """Возвращает объединённый набор известных имён персонажей (из кода и JSON)."""
        return all_known_character_names() | set(self.character_voices.keys())

    def reload_dictionaries(self) -> int:
        """Перезагружает словарь ударений и карту персонажей, сбрасывая кэш аудио."""
        with self.lock:
            self.processor.reload()
            self.character_voices = load_character_voices(self.character_voices_path)
            known = self.known_speakers_set()
            with self.ocr_lock:
                if self.ocr_watcher is not None:
                    self.ocr_watcher.known_speakers = known
            self._session_speaker_genders.clear()
            self._cache.clear()
            return len(self.processor.stress_dict)

    def _voice_for_gender(
        self,
        gender: str,
        *,
        male_speaker: str | None = None,
        female_speaker: str | None = None,
    ) -> str:
        if gender == "male":
            return male_speaker.strip() if male_speaker and male_speaker.strip() else self.male_speaker
        return female_speaker.strip() if female_speaker and female_speaker.strip() else self.female_speaker

    def resolve_dialogue_speaker_info(
        self,
        text: str,
        explicit_speaker: str | None,
        *,
        male_speaker: str | None = None,
        female_speaker: str | None = None,
        from_ocr: bool = False,
    ) -> tuple[str, str | None, str, str | None]:
        """Подбирает голос по полу персонажа и возвращает (clean_text, speaker, raw_name, gender)."""
        explicit_mf = bool((male_speaker and male_speaker.strip()) or (female_speaker and female_speaker.strip()))
        routing_enabled = self.auto_speaker or explicit_mf
        if not routing_enabled:
            return text, explicit_speaker, "", None

        match = DIALOGUE_PREFIX_RE.match(text)
        if not match:
            return text, explicit_speaker, "", None

        raw_name, body = match.group(1).strip(), match.group(2).strip()
        if not body or body.startswith("//"):
            return text, explicit_speaker, "", None

        norm_name = _normalize_speaker_name(raw_name)
        if not explicit_mf and norm_name in self.character_voices:
            return body, self.character_voices[norm_name], raw_name, "custom"

        matched = match_character_name(raw_name, fuzzy=True, allow_adj_heuristic=from_ocr)
        if matched is not None:
            _, gender = matched
            chosen = self._voice_for_gender(gender, male_speaker=male_speaker, female_speaker=female_speaker)
            return body, chosen, raw_name, gender

        if norm_name in self.character_voices:
            return body, self.character_voices[norm_name], raw_name, "custom"

        session_gender = self._session_speaker_genders.get(norm_name)
        if session_gender in {"male", "female"}:
            self._session_speaker_genders.move_to_end(norm_name)
            chosen = self._voice_for_gender(session_gender, male_speaker=male_speaker, female_speaker=female_speaker)
            return body, chosen, raw_name, f"{session_gender}-session"

        if from_ocr or _looks_like_speaker_label(raw_name):
            inferred = infer_gender_from_speech(body)
            if inferred in {"male", "female"}:
                self._remember_session_gender(norm_name, inferred)
                self._record_unknown_speaker(raw_name)
                chosen = self._voice_for_gender(inferred, male_speaker=male_speaker, female_speaker=female_speaker)
                return body, chosen, raw_name, f"{inferred}-speech"

            self._record_unknown_speaker(raw_name)
            return text, explicit_speaker, raw_name, None

        return text, explicit_speaker, "", None

    def resolve_dialogue_speaker(
        self,
        text: str,
        explicit_speaker: str | None,
        *,
        male_speaker: str | None = None,
        female_speaker: str | None = None,
        from_ocr: bool = False,
    ) -> tuple[str, str | None]:
        """Подбирает мужской/женский голос по имени персонажа в 'Имя: реплика'."""
        clean_text, routed_speaker, _, _ = self.resolve_dialogue_speaker_info(
            text,
            explicit_speaker,
            male_speaker=male_speaker,
            female_speaker=female_speaker,
            from_ocr=from_ocr,
        )
        return clean_text, routed_speaker

    def synthesize_cached_with_meta(
        self,
        text: str,
        speed: float = 1.0,
        speaker: str | None = None,
        *,
        male_speaker: str | None = None,
        female_speaker: str | None = None,
        parse_speaker_prefix: bool = True,
    ) -> tuple[bytes, str]:
        """Готовит текст, проверяет LRU-кэш и при промахе синтезирует WAV, возвращая (wav, speaker)."""
        with self.lock:
            effective_speed = round(max(0.4, min(2.5, float(speed) * self.default_speed)), 2)
            if parse_speaker_prefix:
                clean_text, routed_speaker = self.resolve_dialogue_speaker(
                    text,
                    speaker,
                    male_speaker=male_speaker,
                    female_speaker=female_speaker,
                )
            else:
                clean_text, routed_speaker = text, speaker
            active_speaker = self.tts.resolve_speaker(routed_speaker)
            prepared = self.processor.process(clean_text, allowed_chars=self.tts.allowed_chars)
            cache_key = (prepared, effective_speed, active_speaker)

            if self.cache_size > 0 and cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key], active_speaker

        with self.synth_lock:
            t_synth = time.monotonic()
            wav_bytes = self.tts.synthesize_wav_bytes(prepared, speed=effective_speed, speaker=active_speaker)
            synth_ms = (time.monotonic() - t_synth) * 1000.0
        sys.stdout.write(f"[TTS] ms={synth_ms:.1f} speaker='{active_speaker}' chars={len(prepared)}\n")
        sys.stdout.flush()

        with self.lock:
            if self.cache_size > 0:
                self._cache[cache_key] = wav_bytes
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return wav_bytes, active_speaker

    def synthesize_cached(
        self,
        text: str,
        speed: float = 1.0,
        speaker: str | None = None,
        *,
        male_speaker: str | None = None,
        female_speaker: str | None = None,
        parse_speaker_prefix: bool = True,
    ) -> bytes:
        """Готовит текст, проверяет LRU-кэш и при промахе синтезирует WAV."""
        wav_bytes, _ = self.synthesize_cached_with_meta(
            text,
            speed=speed,
            speaker=speaker,
            male_speaker=male_speaker,
            female_speaker=female_speaker,
            parse_speaker_prefix=parse_speaker_prefix,
        )
        return wav_bytes

    def _get_ocr_watcher_locked(self) -> "OCRWatcher":
        if self.ocr_watcher is None:
            if self._ocr_factory is None:
                raise RuntimeError("OCR-наблюдатель не настроен на сервере.")
            watcher = self._ocr_factory()
            watcher.known_speakers = self.known_speakers_set()
            self.ocr_watcher = watcher
        return self.ocr_watcher

    def reset_ocr(self) -> None:
        """Сбрасывает историю распознанных кадров OCR."""
        with self.ocr_lock:
            if self.ocr_watcher is not None:
                self.ocr_watcher.reset()

    def recognize_ocr_frame(
        self,
        image_bytes: bytes,
        *,
        speaker: str | None = None,
        male_speaker: str | None = None,
        female_speaker: str | None = None,
        reset: bool = False,
    ) -> dict[str, Any] | None:
        """Распознаёт кадр экрана, подбирает голос по полу и возвращает разбитые предложения."""
        t0 = time.monotonic()
        with self.ocr_decode_sem:
            rgb_frame = _open_rgb_image(image_bytes)

        with self.ocr_lock:
            watcher = self._get_ocr_watcher_locked()
            if reset:
                watcher.reset()
            phrase = watcher.step(rgb_frame)
            if not phrase or not phrase.strip():
                return None

        if len(phrase) > MAX_TTS_TEXT_CHARS:
            phrase = phrase[:MAX_TTS_TEXT_CHARS]

        with self.lock:
            clean_text, routed_speaker, detected_name, detected_gender = self.resolve_dialogue_speaker_info(
                phrase,
                speaker,
                male_speaker=male_speaker,
                female_speaker=female_speaker,
                from_ocr=True,
            )
            active_speaker = self.tts.resolve_speaker(routed_speaker)

        ocr_ms = (time.monotonic() - t0) * 1000.0
        sentences = split_sentences(clean_text, max_len=180) or [clean_text]
        if self.log_text:
            preview = clean_text.replace("\n", " ")[:80]
            sys.stdout.write(
                f"[OCR] ms={ocr_ms:.1f} character='{detected_name or '-'}' gender='{detected_gender or '-'}' "
                f"voice='{active_speaker}' sentences={len(sentences)} text='{preview}'\n"
            )
        else:
            sys.stdout.write(
                f"[OCR] ms={ocr_ms:.1f} character='{detected_name or '-'}' gender='{detected_gender or '-'}' "
                f"voice='{active_speaker}' sentences={len(sentences)} chars={len(clean_text)}\n"
            )
        sys.stdout.flush()
        return {
            "status": "spoken",
            "raw_text": phrase,
            "text": clean_text,
            "character": detected_name,
            "gender": detected_gender or "",
            "speaker": active_speaker,
            "sentences": sentences,
        }

    def process_ocr_frame(
        self,
        image_bytes: bytes,
        *,
        speed: float = 1.0,
        speaker: str | None = None,
        male_speaker: str | None = None,
        female_speaker: str | None = None,
        reset: bool = False,
    ) -> tuple[bytes | None, str, str]:
        """Распознаёт кадр экрана и при появлении новой реплики синтезирует WAV."""
        with self.ocr_decode_sem:
            rgb_frame = _open_rgb_image(image_bytes)

        with self.ocr_lock:
            watcher = self._get_ocr_watcher_locked()
            if reset:
                watcher.reset()
            phrase = watcher.step(rgb_frame)
            if not phrase or not phrase.strip():
                return None, "", ""

        if len(phrase) > MAX_TTS_TEXT_CHARS:
            phrase = phrase[:MAX_TTS_TEXT_CHARS]
        with self.lock:
            clean_text, routed_speaker, detected_name, detected_gender = self.resolve_dialogue_speaker_info(
                phrase,
                speaker,
                male_speaker=male_speaker,
                female_speaker=female_speaker,
                from_ocr=True,
            )
        wav_bytes, active_speaker = self.synthesize_cached_with_meta(
            clean_text,
            speed=speed,
            speaker=routed_speaker,
            parse_speaker_prefix=False,
        )
        if self.log_text:
            preview = clean_text.replace("\n", " ")[:80]
            sys.stdout.write(
                f"[OCR] character='{detected_name or '-'}' gender='{detected_gender or '-'}' "
                f"voice='{active_speaker}' text='{preview}'\n"
            )
        else:
            sys.stdout.write(
                f"[OCR] character='{detected_name or '-'}' gender='{detected_gender or '-'}' "
                f"voice='{active_speaker}' chars={len(clean_text)}\n"
            )
        sys.stdout.flush()
        return wav_bytes, phrase, active_speaker


def _parse_float_param(value: str | None, default: float = 1.0) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def _safe_header_token(value: str) -> str:
    cleaned = value.replace("\r", "").replace("\n", "").strip()
    try:
        cleaned.encode("latin-1")
        return cleaned
    except UnicodeEncodeError:
        return quote(cleaned, safe="")


def make_handler(state: TTSServiceState, *, server_host: str = "127.0.0.1") -> type[BaseHTTPRequestHandler]:
    server_is_loopback = server_host in LOCAL_ORIGIN_HOSTS

    class TTSHandler(BaseHTTPRequestHandler):
        timeout = 15

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_wav(self, wav_bytes: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            if extra_headers:
                for hdr, val in extra_headers.items():
                    self.send_header(hdr, _safe_header_token(val))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def _check_access(self, query_params: dict[str, list[str]]) -> bool:
            if server_is_loopback and not _is_loopback_host(self.headers.get("Host")):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Недопустимый заголовок Host"})
                return False
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site and sec_site not in {"same-origin", "none"}:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Кросс-сайтовый запрос запрещён"})
                return False
            if not _is_allowed_origin(self.headers.get("Origin")):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Запрос с постороннего Origin запрещён"})
                return False
            if state.api_token is not None:
                provided = self.headers.get("X-API-Token") or (query_params.get("token") or [""])[0]
                if not provided or not hmac.compare_digest(provided, state.api_token):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Требуется корректный X-API-Token"})
                    return False
            return True

        def _read_bounded_body(self, max_bytes: int) -> bytes | None:
            if self.headers.get("Transfer-Encoding"):
                self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Требуется фиксированный Content-Length"})
                return None
            raw_len = self.headers.get("Content-Length", "0").strip()
            try:
                content_len = int(raw_len)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректный Content-Length"})
                return None
            if content_len < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Отрицательный Content-Length"})
                return None
            if content_len > max_bytes:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Размер тела превышает лимит {max_bytes} байт"},
                )
                return None
            return self.rfile.read(content_len) if content_len > 0 else b""

        def _health_payload(self) -> dict[str, Any]:
            with state.lock:
                cache_items = len(state._cache)
                dict_entries = len(state.processor.stress_dict)
                char_voices = len(state.character_voices)
                known_chars = len(state.known_speakers_set())
                ocr_ready = state.ocr_watcher is not None or state._ocr_factory is not None
            return {
                "status": "ok",
                "engine": "silero",
                "model": Path(str(state.tts.model_path)).name,
                "sample_rate": state.tts.sample_rate,
                "speaker": state.tts.default_speaker,
                "male_speaker": state.male_speaker,
                "female_speaker": state.female_speaker,
                "speakers": state.tts.speakers,
                "default_speed": state.default_speed,
                "sentence_pause": state.tts.sentence_pause_sec,
                "auto_speaker": state.auto_speaker,
                "ocr_enabled": ocr_ready,
                "known_characters": known_chars,
                "character_voices": char_voices,
                "dict_entries": dict_entries,
                "cache_items": cache_items,
                "endpoints": [
                    "GET /",
                    "GET /health",
                    "GET|POST /tts",
                    "POST /ocr",
                    "POST /ocr-tts",
                    "POST /ocr-reset",
                    "POST /reload-dict",
                ],
            }

        def _synthesize_response(
            self,
            text: str,
            speed: float,
            speaker: str | None = None,
            male_speaker: str | None = None,
            female_speaker: str | None = None,
            parse_speaker_prefix: bool = True,
        ) -> None:
            if not text.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Параметр text пуст"})
                return
            if len(text) > MAX_TTS_TEXT_CHARS:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Длина текста превышает {MAX_TTS_TEXT_CHARS} символов"},
                )
                return
            try:
                wav_bytes, active_speaker = state.synthesize_cached_with_meta(
                    text,
                    speed=speed,
                    speaker=speaker,
                    male_speaker=male_speaker,
                    female_speaker=female_speaker,
                    parse_speaker_prefix=parse_speaker_prefix,
                )
            except Exception as exc:
                sys.stderr.write(f"[TTS] Ошибка синтеза: {exc}\n")
                sys.stderr.flush()
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Ошибка синтеза речи"})
                return
            self._send_wav(wav_bytes, extra_headers={"X-TTS-Speaker": active_speaker})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            if not self._check_access(params):
                return

            if parsed.path in {"/", "/health"}:
                self._send_json(HTTPStatus.OK, self._health_payload())
                return

            if parsed.path == "/tts":
                text = params.get("text", [""])[0]
                speaker = (params.get("speaker") or params.get("voice") or [None])[0]
                male_speaker = (params.get("male_speaker") or [None])[0]
                female_speaker = (params.get("female_speaker") or [None])[0]
                speed = _parse_float_param(params.get("speed", ["1.0"])[0], default=1.0)
                parse_prefix = params.get("auto_speaker", ["1"])[0].lower() not in {"0", "false", "no"}
                self._synthesize_response(
                    text,
                    speed,
                    speaker=speaker,
                    male_speaker=male_speaker,
                    female_speaker=female_speaker,
                    parse_speaker_prefix=parse_prefix,
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Неизвестный маршрут"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            if not self._check_access(params):
                return

            if parsed.path == "/reload-dict":
                count = state.reload_dictionaries()
                self._send_json(HTTPStatus.OK, {"status": "reloaded", "dict_entries": count})
                return

            if parsed.path == "/ocr-reset":
                state.reset_ocr()
                self._send_json(HTTPStatus.OK, {"status": "reset"})
                return

            if parsed.path == "/ocr":
                raw_bytes = self._read_bounded_body(MAX_OCR_IMAGE_BYTES)
                if raw_bytes is None:
                    return
                if not raw_bytes:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Пустое тело изображения"})
                    return
                speaker = (params.get("speaker") or params.get("voice") or [None])[0]
                male_speaker = (params.get("male_speaker") or [None])[0]
                female_speaker = (params.get("female_speaker") or [None])[0]
                reset_flag = params.get("reset", ["0"])[0].lower() in {"1", "true", "yes"}
                try:
                    result = state.recognize_ocr_frame(
                        raw_bytes,
                        speaker=speaker,
                        male_speaker=male_speaker,
                        female_speaker=female_speaker,
                        reset=reset_flag,
                    )
                except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError) as exc:
                    sys.stderr.write(f"[OCR] Ошибка изображения: {exc}\n")
                    sys.stderr.flush()
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректное или повреждённое изображение"})
                    return
                except Exception as exc:
                    sys.stderr.write(f"[OCR] Внутренняя ошибка: {exc}\n")
                    sys.stderr.flush()
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Внутренняя ошибка OCR на сервере"})
                    return

                if result is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("X-OCR-Status", "unchanged")
                    self.end_headers()
                    return

                self._send_json(HTTPStatus.OK, result)
                return

            if parsed.path == "/ocr-tts":
                raw_bytes = self._read_bounded_body(MAX_OCR_IMAGE_BYTES)
                if raw_bytes is None:
                    return
                if not raw_bytes:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Пустое тело изображения"})
                    return
                speed = _parse_float_param(params.get("speed", ["1.0"])[0], default=1.0)
                speaker = (params.get("speaker") or params.get("voice") or [None])[0]
                male_speaker = (params.get("male_speaker") or [None])[0]
                female_speaker = (params.get("female_speaker") or [None])[0]
                reset_flag = params.get("reset", ["0"])[0].lower() in {"1", "true", "yes"}
                try:
                    wav_bytes, phrase, active_speaker = state.process_ocr_frame(
                        raw_bytes,
                        speed=speed,
                        speaker=speaker,
                        male_speaker=male_speaker,
                        female_speaker=female_speaker,
                        reset=reset_flag,
                    )
                except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError) as exc:
                    sys.stderr.write(f"[OCR] Ошибка изображения: {exc}\n")
                    sys.stderr.flush()
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректное или повреждённое изображение"})
                    return
                except Exception as exc:
                    sys.stderr.write(f"[OCR] Внутренняя ошибка: {exc}\n")
                    sys.stderr.flush()
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Внутренняя ошибка OCR на сервере"})
                    return

                if wav_bytes is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("X-OCR-Status", "unchanged")
                    self.end_headers()
                    return

                self._send_wav(
                    wav_bytes,
                    extra_headers={
                        "X-OCR-Status": "spoken",
                        "X-OCR-Speaker": active_speaker,
                        "X-OCR-Text": quote(phrase, safe=""),
                    },
                )
                return

            if parsed.path != "/tts":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Неизвестный маршрут"})
                return

            raw_bytes = self._read_bounded_body(MAX_TTS_BODY_BYTES)
            if raw_bytes is None:
                return
            raw_body = raw_bytes.decode("utf-8", errors="replace")
            ctype = self.headers.get("Content-Type", "").lower()

            text = ""
            speed = 1.0
            speaker: str | None = None
            male_speaker: str | None = None
            female_speaker: str | None = None
            parse_prefix = True
            if "application/json" in ctype:
                try:
                    data = json.loads(raw_body or "{}")
                    if not isinstance(data, dict):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Ожидался JSON-объект"})
                        return
                    raw_text = data.get("text")
                    text = str(raw_text) if raw_text is not None else ""
                    raw_speed = data.get("speed", 1.0)
                    speed = float(raw_speed) if raw_speed is not None else 1.0
                    if not math.isfinite(speed):
                        speed = 1.0
                    raw_speaker = data.get("speaker") or data.get("voice")
                    speaker = str(raw_speaker).strip() if raw_speaker is not None and str(raw_speaker).strip() else None
                    raw_male = data.get("male_speaker")
                    male_speaker = str(raw_male).strip() if raw_male is not None and str(raw_male).strip() else None
                    raw_female = data.get("female_speaker")
                    female_speaker = str(raw_female).strip() if raw_female is not None and str(raw_female).strip() else None
                    if "auto_speaker" in data and data.get("auto_speaker") is not None:
                        parse_prefix = bool(data.get("auto_speaker"))
                except (json.JSONDecodeError, TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректный JSON"})
                    return
            elif "application/x-www-form-urlencoded" in ctype:
                form = parse_qs(raw_body)
                text = form.get("text", [""])[0]
                speaker = (form.get("speaker") or form.get("voice") or [None])[0]
                male_speaker = (form.get("male_speaker") or [None])[0]
                female_speaker = (form.get("female_speaker") or [None])[0]
                speed = _parse_float_param(form.get("speed", ["1.0"])[0], default=1.0)
                parse_prefix = form.get("auto_speaker", ["1"])[0].lower() not in {"0", "false", "no"}
            else:
                text = raw_body

            self._synthesize_response(
                text,
                speed,
                speaker=speaker,
                male_speaker=male_speaker,
                female_speaker=female_speaker,
                parse_speaker_prefix=parse_prefix,
            )

        def log_message(self, format: str, *args: object) -> None:
            safe_msg = _TOKEN_REDACT_RE.sub(r"\1***", format % args)
            sys.stdout.write(f"[TTS] {self.address_string()} - {safe_msg}\n")
            sys.stdout.flush()

    return TTSHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Локальный HTTP TTS/OCR-сервер для Android / ПК (Silero v5.6 ONNX)")
    parser.add_argument(
        "--speaker",
        default="eugene",
        help="Голос по умолчанию (eugene, aidar, xenia, baya, kseniya)",
    )
    parser.add_argument("--male-speaker", default="eugene", help="Голос для мужских персонажей (по умолчанию eugene)")
    parser.add_argument("--female-speaker", default="xenia", help="Голос для женских персонажей (по умолчанию xenia)")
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
        help="Дополнительный JSON с привязкой имён персонажей к голосам Silero",
    )
    parser.add_argument(
        "--auto-speaker",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Автоматически переключать мужской/женский голос по префиксу 'Имя: текст' (по умолчанию включено)",
    )
    parser.add_argument(
        "--enable-ocr",
        action="store_true",
        help="Предзагрузить PP-OCRv5 ONNX при старте для эндпоинтов POST /ocr и POST /ocr-tts",
    )
    parser.add_argument("--ocr-model-dir", type=Path, default=None, help="Каталог моделей PP-OCRv5 ONNX")
    parser.add_argument("--ocr-min-confidence", type=float, default=0.60, help="Минимальная уверенность OCR (0..1)")
    parser.add_argument("--ocr-pixel-diff", type=float, default=0.005, help="Порог изменения кадра OCR (0..1)")
    parser.add_argument("--ocr-det-max-side", type=int, default=512, help="Макс. сторона детектора PP-OCRv5")
    parser.add_argument(
        "--default-speed",
        type=float,
        default=1.0,
        help="Базовый множитель скорости речи (по умолчанию 1.0)",
    )
    parser.add_argument(
        "--sentence-pause",
        type=float,
        default=0.06,
        help="Пауза между предложениями в секундах (по умолчанию 0.06)",
    )
    parser.add_argument("--cache-size", type=int, default=128, help="Размер LRU-кэша фраз (0 — отключить)")
    parser.add_argument(
        "--api-token",
        default=os.environ.get("TTS_API_TOKEN", ""),
        help="Необязательный токен для заголовка X-API-Token",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--log-text",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Логировать фрагменты распознанного текста в stdout/server.log (по умолчанию выключено)",
    )
    parser.add_argument(
        "--unknown-log",
        type=Path,
        default=PROJECT_ROOT / "unknown_words.txt",
        help="Файл для записи незнакомых имён с заглавной буквы",
    )
    parser.add_argument(
        "--unknown-speakers-log",
        type=Path,
        default=PROJECT_ROOT / "unknown_speakers.txt",
        help="Файл для записи имён говорящих персонажей, отсутствующих в базе пола",
    )
    args = parser.parse_args()

    processor = ArknightsTextProcessor(
        dict_dir=args.dict_dir,
        unknown_words_log=args.unknown_log,
    )
    extra_voices = load_character_voices(args.character_voices)
    known_names = all_known_character_names() | set(extra_voices.keys())

    def _build_tts() -> SileroOnnxTTS:
        return SileroOnnxTTS(
            model_dir=args.silero_model_dir,
            version=args.silero_version,
            speaker=args.speaker,
            lower_memory=args.lower_memory,
            sentence_pause_sec=max(0.0, args.sentence_pause),
        )

    def _build_ocr_watcher() -> "OCRWatcher":
        from tablet.ocr_watcher import OCRWatcher, parse_crop_box

        watcher = OCRWatcher(
            crop_box=parse_crop_box("0.0,0.05,1.0,1.0"),
            engine="ppocr",
            pixel_diff_threshold=args.ocr_pixel_diff,
            min_confidence=args.ocr_min_confidence,
            known_speakers=known_names,
            ocr_model_dir=args.ocr_model_dir,
            det_max_side=args.ocr_det_max_side,
        )
        # Прогреваем сессии ONNX сразу при создании, чтобы первый запрос не ждал загрузки.
        watcher._ensure_ppocr()
        return watcher

    if args.enable_ocr:
        with ThreadPoolExecutor(max_workers=2) as pool:
            tts_fut = pool.submit(_build_tts)
            ocr_fut = pool.submit(_build_ocr_watcher)
            tts = tts_fut.result()
            ocr_watcher = ocr_fut.result()
    else:
        tts = _build_tts()
        ocr_watcher = None

    state = TTSServiceState(
        tts=tts,
        processor=processor,
        cache_size=args.cache_size,
        auto_speaker=args.auto_speaker,
        character_voices_path=args.character_voices,
        default_speed=args.default_speed,
        male_speaker=args.male_speaker,
        female_speaker=args.female_speaker,
        ocr_watcher=ocr_watcher,
        ocr_factory=_build_ocr_watcher,
        api_token=args.api_token or None,
        unknown_speakers_log=args.unknown_speakers_log,
        log_text=args.log_text,
    )

    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(state, server_host=args.host))
    print(
        f"TTS-сервер (Silero {args.silero_version}) запущен на http://{args.host}:{args.port} "
        f"(по умолчанию: {tts.default_speaker}, М: {state.male_speaker}, Ж: {state.female_speaker}, "
        f"автоголос: {args.auto_speaker}, OCR: {args.enable_ocr}, словарь: {len(processor.stress_dict)} форм)"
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
