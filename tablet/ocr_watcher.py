"""Автономный экранный OCR-наблюдатель для Termux (Shizuku rish + PP-OCRv5 ONNX / Tesseract + Silero TTS)."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = 16_000_000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.character_genders import all_known_character_names, get_character_gender  # noqa: E402
from arknights_dict.text_processor import clean_ocr_text  # noqa: E402
from tablet.ppocr_onnx import OCRLine, PPOCRv5Onnx, is_top_right_hud_box  # noqa: E402


DEFAULT_CROP = "0.0,0.05,1.0,1.0"
DEFAULT_RISH_PATHS = (
    Path.home() / "rish",
    Path(os.environ.get("PREFIX", "/usr")) / "bin" / "rish",
)
AUDIO_PLAYERS = ("play-audio", "mpv", "aplay", "paplay", "ffplay")

UI_NOISE_TOKENS = frozenset(
    {
        "AUTO",
        "SKIP",
        "LOG",
        "1X",
        "2X",
        "MENU",
        "HIDE",
        "HD",
        "CC",
        "LIVE",
        "REC",
        "PAUSE",
        "PLAY",
        "SUB",
        "NEXT",
        "PREV",
        "BACK",
        "OK",
        "АВТО",
        "ПРОПУСК",
        "ПРОПУСТИТЬ",
        "ЖУРНАЛ",
        "ЛОГ",
        "МЕНЮ",
        "СКРЫТЬ",
        "ПАУЗА",
        "ПОДПИСАТЬСЯ",
        "ПОДЕЛИТЬСЯ",
        "СОХРАНИТЬ",
        "НРАВИТСЯ",
        "КАЧЕСТВО",
        "СУБТИТРЫ",
    }
)
YOUTUBE_TIME_RE = re.compile(
    r"^\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*/\s*\d{1,2}:\d{2}(?::\d{2})?)?\s*$"
)
HUD_NOISE_RE = re.compile(
    r"^(?:[\[\]()|►▶▷▸»>\s]*"
    r"(?:\d+(?:[.,]\d+)?\s*[xх×]|AUTO|SKIP|LOG|HIDE|MENU|BACKLOG|REVIEW|SPEED|"
    r"АВТО|ПРОПУСК|ПРОПУСТИТЬ|ЛОГ|ЖУРНАЛ|СКРЫТЬ|МЕНЮ)"
    r"[\[\]()|►▶▷▸»>\s]*)+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CropBox:
    """Нормализованная прямоугольная область экрана в долях [0.0, 1.0]."""

    x1: float
    y1: float
    x2: float
    y2: float


def parse_crop_box(raw: str) -> CropBox:
    """Разбирает строку 'x1,y1,x2,y2' в CropBox с валидацией границ."""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Ожидалось 4 координаты 'x1,y1,x2,y2', получено: '{raw}'")
    try:
        x1, y1, x2, y2 = (float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"Некорректное число в координатах '{raw}'") from exc

    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(
            f"Координаты должны удовлетворять 0 <= x1 < x2 <= 1 и 0 <= y1 < y2 <= 1, получено: '{raw}'"
        )
    return CropBox(x1=x1, y1=y1, x2=x2, y2=y2)


def crop_image(image: Image.Image, box: CropBox) -> Image.Image:
    """Вырезает область экрана по нормализованным координатам."""
    width, height = image.size
    left = max(0, min(width - 1, int(round(box.x1 * width))))
    top = max(0, min(height - 1, int(round(box.y1 * height))))
    right = max(left + 1, min(width, int(round(box.x2 * width))))
    bottom = max(top + 1, min(height, int(round(box.y2 * height))))
    return image.crop((left, top, right, bottom))


def preprocess_for_ocr(
    image: Image.Image,
    *,
    text_threshold: int = 165,
    invert_light_text: bool = True,
    min_height: int = 240,
) -> Image.Image:
    """Готовит вырезанную область к Tesseract: отсекает тёмный фон видео, инвертирует и масштабирует."""
    gray = image.convert("L")
    if invert_light_text:
        arr = np.asarray(gray, dtype=np.uint8)
        threshold = max(1, min(254, int(text_threshold)))
        cleaned = np.full_like(arr, 255)
        mask = arr >= threshold
        if np.any(mask):
            scaled = (arr[mask].astype(np.float32) - threshold) / float(255 - threshold)
            cleaned[mask] = np.clip(255.0 * (1.0 - scaled), 0.0, 255.0).astype(np.uint8)
        gray = Image.fromarray(cleaned, mode="L")

    if gray.height < min_height:
        scale = 2
        gray = gray.resize((gray.width * scale, gray.height * scale), Image.Resampling.BICUBIC)
    return gray


def compute_change_score(
    prev_img: Image.Image | None,
    curr_img: Image.Image,
    *,
    size: tuple[int, int] = (160, 90),
) -> float:
    """Вычисляет среднюю нормированную разность (0.0..1.0) двух кадров."""
    if prev_img is None:
        return 1.0
    a = np.asarray(prev_img.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(curr_img.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    return float(np.mean(np.abs(a - b)) / 255.0)


def run_tesseract_ocr(
    image: Image.Image,
    *,
    lang: str = "rus+eng",
    psm: int = 6,
    tesseract_bin: str = "tesseract",
) -> str:
    """Запускает Tesseract OCR через stdin/stdout без временных файлов на диске."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    cmd = [
        tesseract_bin,
        "stdin",
        "stdout",
        "-l",
        lang,
        "--oem",
        "1",
        "--psm",
        str(psm),
    ]
    proc = subprocess.run(
        cmd,
        input=buf.getvalue(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Ошибка Tesseract (код {proc.returncode}): {err}")
    return proc.stdout.decode("utf-8", errors="replace").strip()


def load_known_speakers(path: Path | None) -> set[str]:
    """Загружает множество имён персонажей в нижнем регистре из character_voices.json."""
    if path is None or not path.is_file():
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k).strip().lower() for k in raw.keys() if str(k).strip()}


def filter_ui_lines(
    lines: list[OCRLine],
    min_confidence: float = 0.60,
    *,
    frame_size: tuple[int, int] | None = None,
) -> list[OCRLine]:
    """Отфильтровывает неуверенные распознавания, правый верхний HUD, кнопки и таймкоды."""
    kept: list[OCRLine] = []
    for line in lines:
        if line.confidence < min_confidence:
            continue
        if frame_size is not None and is_top_right_hud_box(line.box, frame_size):
            continue
        cleaned = clean_ocr_text(line.text)
        if not cleaned:
            continue
        if YOUTUBE_TIME_RE.match(cleaned) or HUD_NOISE_RE.match(cleaned):
            continue
        alnum_count = sum(ch.isalnum() for ch in cleaned)
        if alnum_count < 2 and cleaned != "W":
            continue
        tokens = [tok.strip("[]()|•►▶:.,!?-–— ").upper() for tok in cleaned.split()]
        tokens = [tok for tok in tokens if tok]
        if tokens and all(tok in UI_NOISE_TOKENS for tok in tokens):
            continue
        kept.append(OCRLine(text=cleaned, confidence=line.confidence, box=line.box))
    return kept


def assemble_dialogue(lines: list[OCRLine], known_speakers: set[str] | None = None) -> str:
    """Объединяет отфильтрованные строки в текст, выделяя имя персонажа для --auto-speaker."""
    if not lines:
        return ""
    pairs = [(clean_ocr_text(line.text), line.box) for line in lines]
    pairs = [(txt, box) for txt, box in pairs if txt]
    if not pairs:
        return ""

    texts = [txt for txt, _ in pairs]
    if len(pairs) >= 2:
        known = known_speakers or set()
        # Проход 1: поиск известного имени или роли NPC.
        for idx in range(len(pairs) - 1):
            raw_line = texts[idx].strip()
            if raw_line.endswith((".", "!", "?", ",")):
                continue
            candidate = raw_line.strip(" :;-–—")
            if not candidate or len(candidate) > 32 or len(candidate.split()) > 3:
                continue
            bx1, by1, bx2, by2 = pairs[idx][1]
            nx1, ny1, nx2, ny2 = pairs[idx + 1][1]
            cand_h = max(1, by2 - by1)
            if not (by1 < ny1 and by2 <= ny1 + cand_h * 1.2):
                continue
            is_known = candidate.lower() in known or get_character_gender(candidate, fuzzy=True) is not None
            if is_known:
                near_above = [texts[j] for j in range(idx) if pairs[j][1][3] >= by1 - cand_h * 1.8]
                body_parts = near_above + texts[idx + 1 :]
                rest = " ".join(body_parts).strip()
                if rest:
                    return f"{candidate}: {rest}"

        # Проход 2: геометрическая эвристика для неизвестного имени (короткая плашка над широкой строкой реплики).
        for idx in range(len(pairs) - 1):
            raw_line = texts[idx].strip()
            if raw_line.endswith((".", "!", "?", ",", ";", "…")):
                continue
            candidate = raw_line.strip(" :;-–—")
            if not (2 <= len(candidate) <= 26) or len(candidate.split()) > 3:
                continue
            if any(ch.isdigit() for ch in candidate) or any(ch in candidate for ch in '«»"“”'):
                continue
            if not candidate[0].isupper():
                continue

            bx1, by1, bx2, by2 = pairs[idx][1]
            nx1, ny1, nx2, ny2 = pairs[idx + 1][1]
            cand_h = max(1, by2 - by1)
            cand_w = max(1, bx2 - bx1)
            next_w = max(1, nx2 - nx1)
            if not (by1 < ny1 and by2 <= ny1 + cand_h * 0.85 and cand_w <= next_w * 0.58):
                continue

            near_above = [texts[j] for j in range(idx) if pairs[j][1][3] >= by1 - cand_h * 1.8]
            body_parts = near_above + texts[idx + 1 :]
            rest = " ".join(body_parts).strip()
            if len(rest) >= len(candidate) + 10 and (
                len(rest.split()) >= 3 or rest.endswith((".", "!", "?", "…"))
            ):
                return f"{candidate}: {rest}"
    return " ".join(texts)


def normalize_for_compare(text: str) -> str:
    """Нормализует текст для нечёткого сравнения соседних кадров."""
    cleaned = clean_ocr_text(text).lower()
    return "".join(ch for ch in cleaned if ch.isalnum() or ch.isspace()).strip()


def is_duplicate_text(prev_text: str, curr_text: str, similarity_threshold: float = 0.85) -> bool:
    """Определяет, является ли новая строка повтором предыдущей с поправкой на мелкий шум OCR."""
    norm_prev = normalize_for_compare(prev_text)
    norm_curr = normalize_for_compare(curr_text)
    if not norm_prev or not norm_curr:
        return False
    if norm_prev == norm_curr:
        return True
    # Если фраза допечаталась (анимация typewriter), не считаем её дублем.
    if norm_curr.startswith(norm_prev) and len(norm_curr) - len(norm_prev) >= 5:
        return False
    ratio = SequenceMatcher(None, norm_prev, norm_curr).ratio()
    return ratio >= similarity_threshold


def find_rish_binary(explicit_path: str | None = None) -> str:
    """Находит исполняемый файл Shizuku rish в указанном пути, ~/, $PREFIX/bin или PATH."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    candidates.extend(DEFAULT_RISH_PATHS)

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    in_path = shutil.which("rish")
    if in_path:
        return in_path

    raise FileNotFoundError(
        "Не найден исполняемый файл Shizuku 'rish'. Экспортируйте rish и rish_shizuku.dex в ~/ и выполните chmod +x ~/rish."
    )


def capture_screen_png(rish_bin: str, timeout_sec: float = 5.0) -> Image.Image:
    """Снимает текущий экран Android в память через Shizuku rish (screencap -p)."""
    proc = subprocess.run(
        [rish_bin, "-c", "screencap -p"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Ошибка screencap через rish (код {proc.returncode}): {err}")
    return Image.open(io.BytesIO(proc.stdout))


def find_audio_player(explicit_player: str | None = None) -> list[str]:
    """Определяет команду консольного аудиоплеера для воспроизведения WAV."""
    if explicit_player:
        resolved = shutil.which(explicit_player) or explicit_player
        if explicit_player == "mpv" or Path(resolved).name == "mpv":
            return [resolved, "--no-video", "--really-quiet"]
        if explicit_player == "ffplay" or Path(resolved).name == "ffplay":
            return [resolved, "-nodisp", "-autoexit", "-loglevel", "quiet"]
        return [resolved]

    for name in AUDIO_PLAYERS:
        resolved = shutil.which(name)
        if not resolved:
            continue
        if name == "mpv":
            return [resolved, "--no-video", "--really-quiet"]
        if name == "ffplay":
            return [resolved, "-nodisp", "-autoexit", "-loglevel", "quiet"]
        return [resolved]

    raise FileNotFoundError(
        "Не найден аудиоплеер (play-audio, mpv, aplay, paplay или ffplay). Запустите bash tablet/setup_ocr_termux.sh."
    )


def request_tts_wav(
    server_url: str,
    text: str,
    *,
    speed: float = 1.0,
    speaker: str | None = None,
    api_token: str | None = None,
    timeout_sec: float = 15.0,
) -> bytes:
    """Отправляет текст на локальный HTTP TTS-сервер и возвращает WAV-байты."""
    payload: dict[str, object] = {"text": text, "speed": float(speed)}
    if speaker:
        payload["speaker"] = speaker
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8", "Accept": "audio/wav"}
    if api_token and api_token.strip():
        headers["X-API-Token"] = api_token.strip()
    req = urllib.request.Request(
        server_url,
        data=body,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read()


class TTSAudioWorker:
    """Фоновая очередь синтеза и воспроизведения речи с режимами queue и interrupt."""

    def __init__(
        self,
        *,
        server_url: str = "http://127.0.0.1:5000/tts",
        speed: float = 1.0,
        speaker: str | None = None,
        api_token: str | None = None,
        playback_mode: str = "queue",
        max_queue: int = 2,
        player_cmd: list[str] | None = None,
        fetch_tts: Callable[[str], bytes] | None = None,
        play_wav: Callable[[Path], None] | None = None,
    ) -> None:
        if playback_mode not in {"queue", "interrupt"}:
            raise ValueError(f"Неизвестный режим playback_mode: '{playback_mode}'")
        self.server_url = server_url
        self.speed = float(speed)
        self.speaker = speaker
        self.api_token = api_token.strip() if api_token and api_token.strip() else None
        self.playback_mode = playback_mode
        self.max_queue = max(1, int(max_queue))
        self._player_cmd = player_cmd
        self._fetch_tts = fetch_tts or (
            lambda txt: request_tts_wav(
                self.server_url,
                txt,
                speed=self.speed,
                speaker=self.speaker,
                api_token=self.api_token,
            )
        )
        self._play_wav_override = play_wav

        self._queue: deque[str] = deque()
        self._cond = threading.Condition()
        self._stop = False
        self._interrupt_seq = 0
        self._current_proc: subprocess.Popen[bytes] | None = None
        self._active_tmp_path: Path | None = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _stop_proc(proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass

    def submit(self, text: str) -> None:
        """Добавляет новую фразу на озвучку согласно выбранному режиму воспроизведения."""
        if not text.strip():
            return
        proc_to_stop: subprocess.Popen[bytes] | None = None
        with self._cond:
            if self._stop:
                return
            if self.playback_mode == "interrupt":
                self._queue.clear()
                self._interrupt_seq += 1
                proc_to_stop = self._current_proc
            else:
                while len(self._queue) >= self.max_queue:
                    self._queue.popleft()
            self._queue.append(text)
            self._cond.notify_all()
        self._stop_proc(proc_to_stop)

    def _play_file_default(self, wav_path: Path) -> None:
        cmd = list(self._player_cmd or find_audio_player()) + [str(wav_path)]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self._cond:
            self._current_proc = proc
        try:
            proc.wait()
        finally:
            with self._cond:
                if self._current_proc is proc:
                    self._current_proc = None

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                text = self._queue.popleft()
                seq = self._interrupt_seq

            try:
                wav_bytes = self._fetch_tts(text)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                sys.stderr.write(f"[OCR] Ошибка запроса TTS: {exc}\n")
                sys.stderr.flush()
                continue

            with self._cond:
                if self._stop or (self.playback_mode == "interrupt" and seq != self._interrupt_seq):
                    continue

            fd, tmp_name = tempfile.mkstemp(prefix="ocr_tts_", suffix=".wav")
            tmp_path = Path(tmp_name)
            with self._cond:
                self._active_tmp_path = tmp_path
            try:
                os.write(fd, wav_bytes)
                os.close(fd)
                if self._play_wav_override is not None:
                    self._play_wav_override(tmp_path)
                else:
                    self._play_file_default(tmp_path)
            except OSError as exc:
                sys.stderr.write(f"[OCR] Ошибка воспроизведения WAV: {exc}\n")
                sys.stderr.flush()
            finally:
                with self._cond:
                    if self._active_tmp_path == tmp_path:
                        self._active_tmp_path = None
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def close(self, timeout_sec: float = 2.0) -> None:
        """Останавливает фоновый поток и активное воспроизведение."""
        with self._cond:
            self._stop = True
            self._queue.clear()
            proc = self._current_proc
            tmp_path = self._active_tmp_path
            self._cond.notify_all()
        self._stop_proc(proc)
        self._thread.join(timeout=timeout_sec)
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


class OCRWatcher:
    """Отслеживает изменения экрана и передаёт новые реплики на озвучку (PP-OCRv5 или Tesseract)."""

    def __init__(
        self,
        *,
        crop_box: CropBox,
        speaker_box: CropBox | None = None,
        engine: str = "ppocr",
        pixel_diff_threshold: float = 0.005,
        text_threshold: int = 165,
        invert_light_text: bool = True,
        min_chars: int = 4,
        min_confidence: float = 0.60,
        dedup_similarity: float = 0.85,
        known_speakers: set[str] | None = None,
        ppocr_fn: Callable[[Image.Image], list[OCRLine]] | None = None,
        ocr_fn: Callable[[Image.Image], str] | None = None,
        lang: str = "rus+eng",
        psm: int = 6,
        ocr_model_dir: str | Path | None = None,
        det_max_side: int = 512,
    ) -> None:
        if engine not in {"ppocr", "tesseract"}:
            raise ValueError(f"Неизвестный OCR-движок: '{engine}'")
        self.crop_box = crop_box
        self.speaker_box = speaker_box
        self.engine = engine
        self.pixel_diff_threshold = max(0.0, float(pixel_diff_threshold))
        self.text_threshold = text_threshold
        self.invert_light_text = invert_light_text
        self.min_chars = max(1, int(min_chars))
        self.min_confidence = float(min_confidence)
        self.dedup_similarity = float(dedup_similarity)
        self.known_speakers = known_speakers or set()

        self._ocr_fn = ocr_fn or (lambda img: run_tesseract_ocr(img, lang=lang, psm=psm))
        self._ppocr_fn = ppocr_fn
        self._ocr_model_dir = ocr_model_dir
        self._det_max_side = det_max_side

        self._prev_preview: Image.Image | None = None
        self._last_spoken_body: str = ""

    def reset(self) -> None:
        """Сбрасывает запомненный кадр и последнюю озвученную фразу."""
        self._prev_preview = None
        self._last_spoken_body = ""

    def _ensure_ppocr(self) -> Callable[[Image.Image], list[OCRLine]]:
        if self._ppocr_fn is None:
            engine_obj = PPOCRv5Onnx(model_dir=self._ocr_model_dir, max_side=self._det_max_side)
            self._ppocr_fn = engine_obj.recognize_image
        return self._ppocr_fn

    def inspect_ppocr(self, frame: Image.Image) -> tuple[Image.Image, list[OCRLine], list[OCRLine], str]:
        """Распознаёт рабочий кроп через PP-OCRv5 и возвращает (crop, raw_lines, kept_lines, phrase)."""
        cropped = crop_image(frame, self.crop_box).convert("RGB")
        raw_lines = self._ensure_ppocr()(cropped)
        kept_lines = filter_ui_lines(raw_lines, min_confidence=self.min_confidence, frame_size=cropped.size)
        phrase = assemble_dialogue(kept_lines, known_speakers=self.known_speakers)
        return cropped, raw_lines, kept_lines, clean_ocr_text(phrase)

    def extract_text(self, frame: Image.Image) -> tuple[str, str]:
        """Возвращает (body_text, speaker_prefix) для одного кадра без проверки дедупликации."""
        if self.engine == "ppocr":
            _, _, _, phrase = self.inspect_ppocr(frame)
            return phrase, ""

        cropped_body = crop_image(frame, self.crop_box)
        prep_body = preprocess_for_ocr(
            cropped_body,
            text_threshold=self.text_threshold,
            invert_light_text=self.invert_light_text,
        )
        body = clean_ocr_text(self._ocr_fn(prep_body))

        speaker = ""
        if self.speaker_box is not None and body:
            cropped_spk = crop_image(frame, self.speaker_box)
            prep_spk = preprocess_for_ocr(
                cropped_spk,
                text_threshold=self.text_threshold,
                invert_light_text=self.invert_light_text,
            )
            speaker = clean_ocr_text(self._ocr_fn(prep_spk)).strip(" :;-–—")
        return body, speaker

    def step(self, frame: Image.Image) -> str | None:
        """Обрабатывает один кадр; возвращает новую фразу для TTS либо None."""
        cropped_body = crop_image(frame, self.crop_box)

        if self.engine == "ppocr":
            preview = cropped_body.convert("L")
            score = compute_change_score(self._prev_preview, preview, size=(160, 90))
            if self._prev_preview is not None and score < self.pixel_diff_threshold:
                return None

            raw_lines = self._ensure_ppocr()(cropped_body.convert("RGB"))
            kept_lines = filter_ui_lines(raw_lines, min_confidence=self.min_confidence, frame_size=cropped_body.size)
            phrase = clean_ocr_text(assemble_dialogue(kept_lines, known_speakers=self.known_speakers))
            norm_len = len(normalize_for_compare(phrase))
            if 0 < norm_len < self.min_chars:
                # Не фиксируем неполный fade-in кадр, чтобы следующий кадр с полным текстом не был пропущен.
                return None
            self._prev_preview = preview
            if norm_len < self.min_chars:
                return None
            if is_duplicate_text(self._last_spoken_body, phrase, self.dedup_similarity):
                return None
            self._last_spoken_body = phrase
            return phrase

        prep_body = preprocess_for_ocr(
            cropped_body,
            text_threshold=self.text_threshold,
            invert_light_text=self.invert_light_text,
        )
        score = compute_change_score(self._prev_preview, prep_body, size=(160, 48))
        if self._prev_preview is not None and score < self.pixel_diff_threshold:
            return None

        body = clean_ocr_text(self._ocr_fn(prep_body))
        norm_len = len(normalize_for_compare(body))
        if 0 < norm_len < self.min_chars:
            return None
        self._prev_preview = prep_body
        if norm_len < self.min_chars:
            return None
        if is_duplicate_text(self._last_spoken_body, body, self.dedup_similarity):
            return None

        self._last_spoken_body = body
        if self.speaker_box is None:
            return body

        cropped_spk = crop_image(frame, self.speaker_box)
        prep_spk = preprocess_for_ocr(
            cropped_spk,
            text_threshold=self.text_threshold,
            invert_light_text=self.invert_light_text,
        )
        speaker = clean_ocr_text(self._ocr_fn(prep_spk)).strip(" :;-–—")
        if speaker and not body.lower().startswith(f"{speaker.lower()}:"):
            return f"{speaker}: {body}"
        return body


def _draw_debug_boxes(image: Image.Image, lines: list[OCRLine], kept_boxes: set[tuple[int, int, int, int]]) -> Image.Image:
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    for line in lines:
        color = (40, 230, 80) if line.box in kept_boxes else (220, 70, 70)
        draw.rectangle(line.box, outline=color, width=2)
    return vis


def _run_calibrate(args: argparse.Namespace, watcher: OCRWatcher) -> int:
    save_dir = Path(args.save_dir).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.image_file:
        frame = Image.open(args.image_file)
    else:
        rish_bin = find_rish_binary(args.rish_path)
        frame = capture_screen_png(rish_bin)

    raw_crop = crop_image(frame, watcher.crop_box)
    raw_path = save_dir / "ocr_crop_raw.png"
    raw_crop.save(raw_path)

    print(f"Размер экрана: {frame.size[0]}x{frame.size[1]} (движок: {watcher.engine})")
    print(f"Сохранено рабочее окно:  {raw_path}")

    if watcher.engine == "ppocr":
        cropped_rgb, raw_lines, kept_lines, full_text = watcher.inspect_ppocr(frame)
        debug_img = _draw_debug_boxes(cropped_rgb, raw_lines, {ln.box for ln in kept_lines})
        debug_path = save_dir / "ocr_debug_boxes.png"
        debug_img.save(debug_path)
        print(f"Найдено строк (всего/оставлено): {len(raw_lines)}/{len(kept_lines)}")
        for ln in raw_lines:
            mark = "OK" if ln.box in {k.box for k in kept_lines} else "SKIP"
            print(f"  [{mark} {ln.confidence:.2f}] {ln.box}: {ln.text}")
        print(f"Сохранено с рамками:     {debug_path}")
        print(f"Итоговая фраза:          {full_text or '<пусто>'}")
    else:
        prep_crop = preprocess_for_ocr(
            raw_crop,
            text_threshold=args.text_threshold,
            invert_light_text=not args.light_bg,
        )
        prep_path = save_dir / "ocr_crop_preprocessed.png"
        prep_crop.save(prep_path)
        body, speaker = watcher.extract_text(frame)
        full_text = f"{speaker}: {body}" if speaker else body
        print(f"Сохранено для Tesseract: {prep_path}")
        print(f"Распознанный текст:      {full_text or '<пусто>'}")

    if args.speak and full_text:
        wav_bytes = request_tts_wav(
            args.server_url,
            full_text,
            speed=args.speed,
            speaker=args.speaker or None,
            api_token=args.api_token or None,
        )
        fd, tmp_name = tempfile.mkstemp(prefix="ocr_cal_", suffix=".wav")
        tmp_path = Path(tmp_name)
        try:
            os.write(fd, wav_bytes)
            os.close(fd)
            cmd = find_audio_player(args.player) + [str(tmp_path)]
            subprocess.run(cmd, check=False)
        finally:
            tmp_path.unlink(missing_ok=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Автоматический OCR-наблюдатель экрана для озвучки сюжета через локальный Silero TTS"
    )
    parser.add_argument(
        "--engine",
        choices=("ppocr", "tesseract"),
        default="ppocr",
        help="OCR-движок: ppocr (PP-OCRv5 ONNX по всему экрану, по умолчанию) или tesseract",
    )
    parser.add_argument(
        "--ocr-model-dir",
        type=Path,
        default=None,
        help="Каталог моделей PP-OCRv5 ONNX (по умолчанию ~/.local/share/tts-ocr/ppocrv5)",
    )
    parser.add_argument(
        "--det-max-side",
        type=int,
        default=512,
        help="Максимальная сторона кадра для детектора PP-OCRv5 (по умолчанию 512)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.60,
        help="Минимальная уверенность строки PP-OCRv5 (0..1, по умолчанию 0.60)",
    )
    parser.add_argument(
        "--character-voices",
        type=Path,
        default=PROJECT_ROOT / "arknights_dict" / "character_voices.json",
        help="JSON персонажей для выделения префикса 'Имя: текст'",
    )
    parser.add_argument(
        "--crop",
        default=DEFAULT_CROP,
        help=f"Рабочая область x1,y1,x2,y2 в долях экрана (по умолчанию {DEFAULT_CROP} — весь экран без статус-бара)",
    )
    parser.add_argument(
        "--speaker-crop",
        default="",
        help="Отдельная область имени персонажа x1,y1,x2,y2 (актуально для --engine tesseract)",
    )
    parser.add_argument("--interval", type=float, default=0.7, help="Интервал опроса экрана в секундах (по умолчанию 0.7)")
    parser.add_argument(
        "--pixel-diff",
        type=float,
        default=0.005,
        help="Минимальное изменение кадра (0..1) для запуска OCR (по умолчанию 0.005)",
    )
    parser.add_argument(
        "--text-threshold",
        type=int,
        default=165,
        help="(Только tesseract) Порог яркости белого текста (по умолчанию 165)",
    )
    parser.add_argument(
        "--light-bg",
        action="store_true",
        help="(Только tesseract) Отключить инверсию светлого текста",
    )
    parser.add_argument("--lang", default="rus+eng", help="(Только tesseract) Языки Tesseract")
    parser.add_argument("--psm", type=int, default=6, help="(Только tesseract) Режим --psm")
    parser.add_argument("--min-chars", type=int, default=4, help="Минимум букв/цифр для озвучки (по умолчанию 4)")
    parser.add_argument(
        "--dedup-similarity",
        type=float,
        default=0.85,
        help="Порог схожести (0..1) для пропуска повторяющихся кадров (по умолчанию 0.85)",
    )
    parser.add_argument(
        "--playback",
        choices=("queue", "interrupt"),
        default="queue",
        help="Режим озвучки: queue (дочитывать фразу и ставить в очередь) или interrupt (прерывать старую)",
    )
    parser.add_argument("--max-queue", type=int, default=2, help="Максимум ожидающих фраз в режиме queue")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000/tts", help="URL эндпоинта /tts")
    parser.add_argument(
        "--api-token",
        default=os.environ.get("TTS_API_TOKEN", ""),
        help="Необязательный X-API-Token для защищённого сервера",
    )
    parser.add_argument("--speaker", default="", help="Принудительный голос Silero (пусто — голос сервера)")
    parser.add_argument("--speed", type=float, default=1.0, help="Множитель скорости речи (по умолчанию 1.0)")
    parser.add_argument("--rish-path", default="", help="Явный путь к бинарнику Shizuku rish")
    parser.add_argument("--player", default="", help="Явный консольный аудиоплеер (play-audio, mpv и т.д.)")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Снять 1 кадр, сохранить снимки отладки в --save-dir, вывести распознанный текст и выйти",
    )
    parser.add_argument("--image-file", type=Path, default=None, help="Тестовое изображение вместо screencap для калибровки")
    parser.add_argument(
        "--save-dir",
        default="/sdcard/Download",
        help="Папка для снимков калибровки (по умолчанию /sdcard/Download)",
    )
    parser.add_argument("--speak", action="store_true", help="Озвучить распознанный текст при --calibrate")
    parser.add_argument("--verbose", action="store_true", help="Подробный вывод в консоль")
    args = parser.parse_args(argv)

    crop_box = parse_crop_box(args.crop)
    speaker_box = parse_crop_box(args.speaker_crop) if args.speaker_crop.strip() else None
    known_speakers = all_known_character_names() | load_known_speakers(args.character_voices)

    watcher = OCRWatcher(
        crop_box=crop_box,
        speaker_box=speaker_box,
        engine=args.engine,
        pixel_diff_threshold=args.pixel_diff,
        text_threshold=args.text_threshold,
        invert_light_text=not args.light_bg,
        min_chars=args.min_chars,
        min_confidence=args.min_confidence,
        dedup_similarity=args.dedup_similarity,
        known_speakers=known_speakers,
        lang=args.lang,
        psm=args.psm,
        ocr_model_dir=args.ocr_model_dir,
        det_max_side=args.det_max_side,
    )

    if args.calibrate:
        return _run_calibrate(args, watcher)

    rish_bin = find_rish_binary(args.rish_path or None)
    player_cmd = find_audio_player(args.player or None)
    worker = TTSAudioWorker(
        server_url=args.server_url,
        speed=args.speed,
        speaker=args.speaker or None,
        api_token=args.api_token or None,
        playback_mode=args.playback,
        max_queue=args.max_queue,
        player_cmd=player_cmd,
    )
    print(
        f"OCR-наблюдатель запущен (engine={args.engine}, crop={args.crop}, playback={args.playback}, "
        f"интервал={args.interval}s, плеер={Path(player_cmd[0]).name}). Нажмите Ctrl+C для выхода."
    )
    try:
        while True:
            started = time.monotonic()
            try:
                frame = capture_screen_png(rish_bin)
                phrase = watcher.step(frame)
                if phrase:
                    print(f"[OCR] -> {phrase}")
                    worker.submit(phrase)
                elif args.verbose:
                    print("[OCR] кадр без изменений")
            except Exception as exc:
                sys.stderr.write(f"[OCR] Предупреждение: {exc}\n")
                sys.stderr.flush()

            elapsed = time.monotonic() - started
            sleep_for = max(0.05, args.interval - elapsed)
            time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\nОстановка OCR-наблюдателя...")
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
