"""Модульные тесты экранного OCR-наблюдателя (кроп, предобработка, дедупликация и TTSAudioWorker)."""

from __future__ import annotations

import math
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.text_processor import ArknightsTextProcessor  # noqa: E402
from tablet.ocr_watcher import (  # noqa: E402
    OCRWatcher,
    TTSAudioWorker,
    compute_change_score,
    crop_image,
    is_duplicate_text,
    main as ocr_watcher_main,
    parse_crop_box,
    preprocess_for_ocr,
)
from tablet.silero_tts import SileroOnnxTTS  # noqa: E402
from tablet.tts_server import TTSServiceState, make_handler  # noqa: E402


class _MockSileroEngine:
    speakers = ["aidar", "baya", "eugene", "kseniya", "xenia"]

    def synthesize(self, text: str, speaker: str = "xenia", ssml: bool = False):
        n = 1600
        audio = [0.2 * math.sin(10.0 * i / n) for i in range(n)]
        return audio, [1] * len(text)


def _make_dark_scene_with_white_box(
    bg_level: int = 30,
    box_level: int = 250,
    rect: tuple[int, int, int, int] = (40, 150, 260, 175),
    noise_seed: int = 1,
) -> Image.Image:
    rng = np.random.default_rng(noise_seed)
    arr = rng.integers(low=max(0, bg_level - 15), high=min(120, bg_level + 40), size=(200, 320), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(img)
    draw.rectangle(rect, fill=box_level)
    return img.convert("RGB")


class TestOCRWatcher(unittest.TestCase):
    def test_parse_crop_box_and_crop(self) -> None:
        box = parse_crop_box("0.1, 0.5, 0.9, 0.95")
        self.assertAlmostEqual(box.x1, 0.1)
        self.assertAlmostEqual(box.y2, 0.95)

        img = Image.new("RGB", (1000, 500), color=(0, 0, 0))
        cropped = crop_image(img, box)
        self.assertEqual(cropped.size, (800, 225))

        for bad in ("0.1,0.2,0.3", "0.5,0.2,0.5,0.9", "-0.1,0.2,0.8,0.9", "0.1,0.2,a,0.9"):
            with self.assertRaises(ValueError):
                parse_crop_box(bad)

    def test_preprocess_strips_dark_background_and_keeps_white_text(self) -> None:
        frame1 = _make_dark_scene_with_white_box(bg_level=35, box_level=252, rect=(40, 150, 260, 175), noise_seed=1)
        # Во втором кадре сильно меняем тёмный фон за текстом, но сам белый блок остаётся на месте.
        frame2 = _make_dark_scene_with_white_box(bg_level=75, box_level=252, rect=(40, 150, 260, 175), noise_seed=99)
        # В третьем кадре смещаем белый текст.
        frame3 = _make_dark_scene_with_white_box(bg_level=75, box_level=252, rect=(60, 145, 290, 172), noise_seed=99)

        box = parse_crop_box("0.0,0.6,1.0,1.0")
        prep1 = preprocess_for_ocr(crop_image(frame1, box), text_threshold=165, invert_light_text=True, min_height=200)
        prep2 = preprocess_for_ocr(crop_image(frame2, box), text_threshold=165, invert_light_text=True, min_height=200)
        prep3 = preprocess_for_ocr(crop_image(frame3, box), text_threshold=165, invert_light_text=True, min_height=200)

        arr1 = np.asarray(prep1)
        # Угловые пиксели фона очищены до чисто белого 255, а центр яркого блока стал тёмным (< 40).
        self.assertEqual(int(arr1[0, 0]), 255)
        self.assertLess(int(arr1[int(arr1.shape[0] * 0.55), int(arr1.shape[1] * 0.5)]), 40)

        self.assertEqual(compute_change_score(prep1, prep2), 0.0)
        self.assertGreater(compute_change_score(prep1, prep3), 0.02)

    def test_dedup_similarity(self) -> None:
        self.assertTrue(is_duplicate_text("Доктор, отправляемся на Родос Айленд!", "Доктор, отправляемся на Родос Айленд."))
        self.assertTrue(is_duplicate_text("Кальцит ждёт нас у выхода.", "Кальцит ждвт нас у выхода."))
        self.assertFalse(is_duplicate_text("Кальцит ждёт нас у выхода.", "Амия открыла дверь шлюза."))

    def test_watcher_step_gating_dedup_and_speaker_crop(self) -> None:
        ocr_calls = 0
        responses = [
            ("Доктор, начинаем вы-\nсадку.", "Кальцит:"),
            ("Доктор, начинаем высадку.", "Кальцит:"),  # чуть другой текст, но дубль по similarity
            ("Принято, все на борт!", "Амия"),
        ]
        idx_map = {"body": 0, "speaker": 0}

        def fake_ocr(img: Image.Image) -> str:
            nonlocal ocr_calls
            ocr_calls += 1
            # speaker_box меньше по высоте, поэтому различаем по ширине/высоте или порядку.
            # В OCRWatcher сначала всегда распознаётся body, затем (если body принят) speaker.
            if img.height <= 90:
                val = responses[idx_map["speaker"]][1]
                idx_map["speaker"] += 1
                return val
            val = responses[idx_map["body"]][0]
            idx_map["body"] += 1
            return val

        frame_a = _make_dark_scene_with_white_box(rect=(30, 150, 260, 180), noise_seed=1)
        frame_a_bg_noise = _make_dark_scene_with_white_box(bg_level=65, rect=(30, 150, 260, 180), noise_seed=5)
        frame_b = _make_dark_scene_with_white_box(rect=(80, 145, 290, 185), noise_seed=7)
        frame_c = _make_dark_scene_with_white_box(rect=(20, 140, 210, 170), noise_seed=11)

        watcher = OCRWatcher(
            crop_box=parse_crop_box("0.0,0.65,1.0,1.0"),
            speaker_box=parse_crop_box("0.0,0.50,0.5,0.65"),
            pixel_diff_threshold=0.008,
            ocr_fn=fake_ocr,
        )

        # Кадр 1: новая фраза + имя персонажа.
        out1 = watcher.step(frame_a)
        self.assertEqual(out1, "Кальцит: Доктор, начинаем высадку.")
        self.assertEqual(ocr_calls, 2)

        # Кадр 2: изменился только тёмный фон -> OCR не вызывается вообще.
        out_bg = watcher.step(frame_a_bg_noise)
        self.assertIsNone(out_bg)
        self.assertEqual(ocr_calls, 2)

        # Кадр 3: яркий пиксельный сдвиг есть, но OCR вернул почти ту же строку -> отсечено дедупликацией.
        idx_map["speaker"] = 2
        out_dup = watcher.step(frame_b)
        self.assertIsNone(out_dup)
        self.assertEqual(ocr_calls, 3)

        # Кадр 4: совершенно новая реплика от нового персонажа.
        out2 = watcher.step(frame_c)
        self.assertEqual(out2, "Амия: Принято, все на борт!")
        self.assertEqual(ocr_calls, 5)

    def test_calibrate_mode_with_image_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "screen.png"
            _make_dark_scene_with_white_box().save(src)

            from unittest.mock import patch

            with patch("tablet.ocr_watcher.run_tesseract_ocr", return_value="► Тест Кал’цит"):
                rc = ocr_watcher_main(
                    [
                        "--calibrate",
                        "--image-file",
                        str(src),
                        "--save-dir",
                        str(tmp_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((tmp_dir / "ocr_crop_raw.png").is_file())
            self.assertTrue((tmp_dir / "ocr_crop_preprocessed.png").is_file())

    def test_audio_worker_queue_and_interrupt_with_http_server(self) -> None:
        silero = SileroOnnxTTS(speaker="eugene", engine=_MockSileroEngine())
        proc = ArknightsTextProcessor(PROJECT_ROOT / "arknights_dict")
        state = TTSServiceState(tts=silero, processor=proc, cache_size=4)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        played_bytes: list[bytes] = []
        played_paths: list[Path] = []
        done_event = threading.Event()

        def fake_play(wav_path: Path) -> None:
            data = wav_path.read_bytes()
            played_bytes.append(data)
            played_paths.append(wav_path)
            if len(played_bytes) >= 2:
                done_event.set()

        worker_queue = TTSAudioWorker(
            server_url=f"http://127.0.0.1:{port}/tts",
            playback_mode="queue",
            max_queue=2,
            play_wav=fake_play,
        )
        try:
            worker_queue.submit("Первая фраза на Родос Айленд.")
            worker_queue.submit("Вторая фраза.")
            self.assertTrue(done_event.wait(timeout=5.0))
            self.assertEqual(len(played_bytes), 2)
            self.assertTrue(all(b.startswith(b"RIFF") for b in played_bytes))
            # Временные файлы должны удаляться сразу после проигрывания.
            time.sleep(0.05)
            self.assertTrue(all(not p.exists() for p in played_paths))
        finally:
            worker_queue.close()

        # Проверяем режим interrupt.
        int_done = threading.Event()
        int_played: list[bytes] = []

        def fake_play_interrupt(wav_path: Path) -> None:
            int_played.append(wav_path.read_bytes())
            int_done.set()

        worker_int = TTSAudioWorker(
            server_url=f"http://127.0.0.1:{port}/tts",
            playback_mode="interrupt",
            play_wav=fake_play_interrupt,
        )
        try:
            worker_int.submit("Срочная реплика!")
            self.assertTrue(int_done.wait(timeout=5.0))
            self.assertEqual(len(int_played), 1)
            self.assertTrue(int_played[0].startswith(b"RIFF"))
        finally:
            worker_int.close()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
