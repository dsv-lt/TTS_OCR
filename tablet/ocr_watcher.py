"""Автономный экранный OCR-наблюдатель для Termux (Shizuku rish + Tesseract + локальный Silero TTS)."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
import io
import json
import os
from pathlib import Path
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
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.text_processor import clean_ocr_text  # noqa: E402


DEFAULT_CROP = "0.08,0.70,0.92,0.97"
DEFAULT_RISH_PATHS = (
    Path.home() / "rish",
    Path(os.environ.get("PREFIX", "/usr")) / "bin" / "rish",
)
AUDIO_PLAYERS = ("play-audio", "mpv", "aplay", "paplay", "ffplay")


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
        # Пиксели темнее порога (фон/анимация) сначала очищаются в чистый белый (255),
        # чтобы при последующем апскейле фоновый шум не давал паразитных ореолов.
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
    size: tuple[int, int] = (160, 48),
) -> float:
    """Вычисляет среднюю нормированную разность (0.0..1.0) двух предобработанных кропов."""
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
    timeout_sec: float = 15.0,
) -> bytes:
    """Отправляет текст на локальный HTTP TTS-сервер и возвращает WAV-байты."""
    payload: dict[str, object] = {"text": text, "speed": float(speed)}
    if speaker:
        payload["speaker"] = speaker
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        server_url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8", "Accept": "audio/wav"},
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
        self.playback_mode = playback_mode
        self.max_queue = max(1, int(max_queue))
        self._player_cmd = player_cmd
        self._fetch_tts = fetch_tts or (
            lambda txt: request_tts_wav(self.server_url, txt, speed=self.speed, speaker=self.speaker)
        )
        self._play_wav_override = play_wav

        self._queue: deque[str] = deque()
        self._cond = threading.Condition()
        self._stop = False
        self._interrupt_seq = 0
        self._current_proc: subprocess.Popen[bytes] | None = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def submit(self, text: str) -> None:
        """Добавляет новую фразу на озвучку согласно выбранному режиму воспроизведения."""
        if not text.strip():
            return
        with self._cond:
            if self._stop:
                return
            if self.playback_mode == "interrupt":
                self._queue.clear()
                self._interrupt_seq += 1
                proc = self._current_proc
                if proc is not None and proc.poll() is None:
                    proc.terminate()
            else:
                while len(self._queue) >= self.max_queue:
                    self._queue.popleft()
            self._queue.append(text)
            self._cond.notify_all()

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
            if proc is not None and proc.poll() is None:
                proc.terminate()
            self._cond.notify_all()
        self._thread.join(timeout=timeout_sec)


class OCRWatcher:
    """Отслеживает изменения текстовой области экрана и передаёт новые реплики на озвучку."""

    def __init__(
        self,
        *,
        crop_box: CropBox,
        speaker_box: CropBox | None = None,
        pixel_diff_threshold: float = 0.008,
        text_threshold: int = 165,
        invert_light_text: bool = True,
        min_chars: int = 4,
        dedup_similarity: float = 0.85,
        ocr_fn: Callable[[Image.Image], str] | None = None,
        lang: str = "rus+eng",
        psm: int = 6,
    ) -> None:
        self.crop_box = crop_box
        self.speaker_box = speaker_box
        self.pixel_diff_threshold = max(0.0, float(pixel_diff_threshold))
        self.text_threshold = text_threshold
        self.invert_light_text = invert_light_text
        self.min_chars = max(1, int(min_chars))
        self.dedup_similarity = float(dedup_similarity)
        self._ocr_fn = ocr_fn or (lambda img: run_tesseract_ocr(img, lang=lang, psm=psm))

        self._prev_preprocessed: Image.Image | None = None
        self._last_spoken_body: str = ""

    def extract_text(self, frame: Image.Image) -> tuple[str, str]:
        """Возвращает (body_text, speaker_prefix) для одного кадра без проверки дедупликации."""
        cropped_body = crop_image(frame, self.crop_box)
        prep_body = preprocess_for_ocr(
            cropped_body,
            text_threshold=self.text_threshold,
            invert_light_text=self.invert_light_text,
        )
        raw_body = self._ocr_fn(prep_body)
        body = clean_ocr_text(raw_body)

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
        prep_body = preprocess_for_ocr(
            cropped_body,
            text_threshold=self.text_threshold,
            invert_light_text=self.invert_light_text,
        )

        score = compute_change_score(self._prev_preprocessed, prep_body)
        if self._prev_preprocessed is not None and score < self.pixel_diff_threshold:
            return None
        self._prev_preprocessed = prep_body

        body = clean_ocr_text(self._ocr_fn(prep_body))
        if len(normalize_for_compare(body)) < self.min_chars:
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


def _run_calibrate(args: argparse.Namespace, watcher: OCRWatcher) -> int:
    save_dir = Path(args.save_dir).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.image_file:
        frame = Image.open(args.image_file)
    else:
        rish_bin = find_rish_binary(args.rish_path)
        frame = capture_screen_png(rish_bin)

    raw_crop = crop_image(frame, watcher.crop_box)
    prep_crop = preprocess_for_ocr(
        raw_crop,
        text_threshold=args.text_threshold,
        invert_light_text=not args.light_bg,
    )

    raw_path = save_dir / "ocr_crop_raw.png"
    prep_path = save_dir / "ocr_crop_preprocessed.png"
    raw_crop.save(raw_path)
    prep_crop.save(prep_path)

    body, speaker = watcher.extract_text(frame)
    full_text = f"{speaker}: {body}" if speaker else body
    print(f"Размер экрана: {frame.size[0]}x{frame.size[1]}")
    print(f"Сохранено сырое окно:         {raw_path}")
    print(f"Сохранено для Tesseract:      {prep_path}")
    print(f"Распознанный текст:           {full_text or '<пусто>'}")

    if args.speak and full_text:
        wav_bytes = request_tts_wav(
            args.server_url,
            full_text,
            speed=args.speed,
            speaker=args.speaker or None,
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
        "--crop",
        default=DEFAULT_CROP,
        help=f"Область реплики x1,y1,x2,y2 в долях экрана (по умолчанию {DEFAULT_CROP})",
    )
    parser.add_argument(
        "--speaker-crop",
        default="",
        help="Необязательная область имени персонажа x1,y1,x2,y2 (под --auto-speaker на сервере)",
    )
    parser.add_argument("--interval", type=float, default=0.7, help="Интервал опроса экрана в секундах (по умолчанию 0.7)")
    parser.add_argument(
        "--pixel-diff",
        type=float,
        default=0.008,
        help="Минимальное изменение кадра (0..1) для запуска OCR (по умолчанию 0.008)",
    )
    parser.add_argument(
        "--text-threshold",
        type=int,
        default=165,
        help="Порог яркости белого текста (0..255, всё темнее становится белым фоном; по умолчанию 165)",
    )
    parser.add_argument(
        "--light-bg",
        action="store_true",
        help="Отключить инверсию (использовать, если текст тёмный на светлом фоне)",
    )
    parser.add_argument("--lang", default="rus+eng", help="Языки Tesseract (по умолчанию rus+eng)")
    parser.add_argument("--psm", type=int, default=6, help="Режим сегментации Tesseract --psm (по умолчанию 6)")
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
    parser.add_argument("--speaker", default="", help="Принудительный голос Silero (пусто — голос сервера)")
    parser.add_argument("--speed", type=float, default=1.0, help="Множитель скорости речи (по умолчанию 1.0)")
    parser.add_argument("--rish-path", default="", help="Явный путь к бинарнику Shizuku rish")
    parser.add_argument("--player", default="", help="Явный консольный аудиоплеер (play-audio, mpv и т.д.)")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Снять 1 кадр, сохранить сырое и обработанное окна в --save-dir, вывести OCR и выйти",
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

    watcher = OCRWatcher(
        crop_box=crop_box,
        speaker_box=speaker_box,
        pixel_diff_threshold=args.pixel_diff,
        text_threshold=args.text_threshold,
        invert_light_text=not args.light_bg,
        min_chars=args.min_chars,
        dedup_similarity=args.dedup_similarity,
        lang=args.lang,
        psm=args.psm,
    )

    if args.calibrate:
        return _run_calibrate(args, watcher)

    rish_bin = find_rish_binary(args.rish_path or None)
    player_cmd = find_audio_player(args.player or None)
    worker = TTSAudioWorker(
        server_url=args.server_url,
        speed=args.speed,
        speaker=args.speaker or None,
        playback_mode=args.playback,
        max_queue=args.max_queue,
        player_cmd=player_cmd,
    )
    print(
        f"OCR-наблюдатель запущен (crop={args.crop}, playback={args.playback}, "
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
