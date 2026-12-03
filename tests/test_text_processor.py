"""Модульные тесты словаря Arknights, OCR-очистки, движка Silero ONNX и локального HTTP-сервера."""

from __future__ import annotations

import io
import json
import math
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path
import urllib.error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.build_dict import build_stress_dictionary  # noqa: E402
from arknights_dict.character_genders import get_character_gender, infer_gender_from_speech  # noqa: E402
from arknights_dict.review_unknown import main as review_unknown_main  # noqa: E402
from arknights_dict.text_processor import (  # noqa: E402
    ArknightsTextProcessor,
    clean_ocr_text,
    repair_ocr_homoglyphs,
    transliterate_latin_word,
)
from tablet.ocr_watcher import OCRWatcher, parse_crop_box  # noqa: E402
from tablet.ppocr_onnx import OCRLine  # noqa: E402
from tablet.silero_tts import SileroOnnxTTS  # noqa: E402
from tablet.tts_server import TTSServiceState, make_handler  # noqa: E402


VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
COMMON_RU_HOMONYMS = {
    "ли", "он", "она", "мы", "вы", "ты", "не", "ни", "но", "да", "за", "на",
    "по", "от", "до", "из", "под", "над", "при", "без", "про", "для", "как",
    "так", "вот", "тут", "там", "уже", "ещё", "или", "что", "кто", "где",
    "если", "все", "это", "тот", "мой", "сам", "один", "мир", "день", "ночь",
    "год", "час", "дом", "путь", "свет", "тьма", "жизнь", "смерть", "сила",
    "кровь", "огонь", "вода", "земля", "небо", "город", "война", "враг",
    "друг", "бой", "меч", "щит", "царь", "король", "суд", "закон", "сон",
    "сами", "си", "шу", "лаб",
}


class _MockSileroEngine:
    speakers = ["aidar", "baya", "eugene", "kseniya", "xenia"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []

    def synthesize(self, text: str, speaker: str = "xenia", ssml: bool = False):
        self.calls.append((text, speaker, ssml))
        n = 2400 if ssml else 4800
        audio = [0.2 * math.sin(20.0 * i / n) for i in range(n)]
        return audio, [1] * len(text)


class TestArknightsSileroTTS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dict_dir = PROJECT_ROOT / "arknights_dict"

    def test_build_dict_generates_inflections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stress.json"
            built = build_stress_dictionary(self.dict_dir / "base_terms.json", out)
            self.assertGreater(len(built), 400)
            self.assertEqual(built["ориджиниума"], "оридж+иниума")
            self.assertEqual(built["сарказов"], "сарк+азов")
            self.assertEqual(built["кальцита"], "кальц+ита")
            self.assertEqual(built["айлэнда"], "+айлэнда")

    def test_dictionary_integrity_and_no_common_homonyms(self) -> None:
        stress_dict = json.loads((self.dict_dir / "arknights_stress_dict.json").read_text(encoding="utf-8"))
        repl = json.loads((self.dict_dir / "replacements.json").read_text(encoding="utf-8"))
        base = json.loads((self.dict_dir / "base_terms.json").read_text(encoding="utf-8"))

        self.assertEqual(set(stress_dict) & COMMON_RU_HOMONYMS, set())

        for source_name, mapping in (("stress_dict", stress_dict), ("replacements", repl)):
            for key, val in mapping.items():
                for i, ch in enumerate(val):
                    if ch == "+":
                        self.assertLess(i + 1, len(val), f"{source_name}: trailing '+' in {key}={val}")
                        self.assertIn(val[i + 1], VOWELS, f"{source_name}: '+' not before vowel in {key}={val}")

        for section in ("nouns", "indeclinable"):
            for key, val in base[section].items():
                for i, ch in enumerate(val):
                    if ch == "+":
                        self.assertLess(i + 1, len(val), f"base_terms.{section}: trailing '+' in {key}={val}")
                        self.assertIn(val[i + 1], VOWELS, f"base_terms.{section}: '+' not before vowel in {key}={val}")

    def test_layer1_and_layer2_replacements(self) -> None:
        proc = ArknightsTextProcessor(self.dict_dir)
        text = "Dr. Kal'tsit, Amiya и Nearl из Penguin Logistics покинули Rhodes Island ради L.G.D. и W."
        out = proc.process(text)
        self.assertIn("Д+октор", out)
        self.assertIn("Кальц+ит", out)
        self.assertIn("+Амия", out)
        self.assertIn("Н+ирл", out)
        self.assertIn("Пингв+ин Лог+истикс", out)
        self.assertIn("Р+одос +Айлэнд", out)
        self.assertIn("Эл Джи Ди", out)
        self.assertIn("Ви", out)

        inflected = proc.process("Опасность Ориджиниума и Орипатии для Сарказов, Амии, Нирла и Казделя.")
        self.assertIn("Оридж+иниума", inflected)
        self.assertIn("Орип+атии", inflected)
        self.assertIn("Сарк+азов", inflected)
        self.assertIn("+Амии", inflected)
        self.assertIn("Н+ирла", inflected)
        self.assertIn("Казд+еля", inflected)

        ru_rhodes = proc.process("Мы прибыли на Родос Айленд вчера.")
        self.assertIn("Р+одос +Айлэнд", ru_rhodes)

        # Короткие акронимы (RI, W) не должны срабатывать на строчные буквы.
        case_sensitive = proc.process("RI и ri, W и w.")
        self.assertIn("Эр +Ай", case_sensitive)
        self.assertIn("Ви", case_sensitive)
        self.assertNotIn("Эр +Ай и Эр +Ай", case_sensitive)

    def test_ocr_cleanup_and_unknown_latin_transliteration(self) -> None:
        cleaned = clean_ocr_text("► Мы при-\nбыли в го-\r\nрод! ■  |  Конец ")
        self.assertEqual(cleaned, "Мы прибыли в город! Конец")

        self.assertEqual(repair_ocr_homoglyphs("Cарказ и Рoдoс"), "Сарказ и Родос")
        # Чисто латинские слова и коды с цифрами не должны искажаться починкой омоглифов.
        self.assertEqual(repair_ocr_homoglyphs("Rhodes Mon3tr"), "Rhodes Mon3tr")

        self.assertEqual(transliterate_latin_word("Northel"), "Нортел")
        self.assertEqual(transliterate_latin_word("Shadow"), "Шадоу")

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "unknown.txt"
            proc = ArknightsTextProcessor(self.dict_dir, unknown_words_log=log_path)
            out = proc.process("► Мы при-\nбыли в Northel и Shadow с Kal’tsit и Northel! |")
            self.assertEqual(out, "Мы прибыли в Нортел и Шадоу с Кальц+ит и Нортел!")
            self.assertEqual(log_path.read_text(encoding="utf-8").splitlines(), ["Northel", "Shadow"])

        ocr_variants = proc.process("Cарказ, Ch’en и Рoдoс Айленд; Młynar, Höderer, Mon3tr и Мон3тра.")
        self.assertIn("Сарк+аз", ocr_variants)
        self.assertIn("Ч+энь", ocr_variants)
        self.assertIn("Р+одос +Айлэнд", ocr_variants)
        self.assertIn("Мл+ынар", ocr_variants)
        self.assertIn("Х+ёдерер", ocr_variants)
        self.assertIn("М+онстр", ocr_variants)
        self.assertIn("М+онстра", ocr_variants)

        adjectives = proc.process("Урсусский отряд, Викторианского и Сиракузская и Казимежские.")
        self.assertIn("+Урсусский", adjectives)
        self.assertIn("Виктори+анского", adjectives)
        self.assertIn("Сирак+узская", adjectives)
        self.assertIn("Каз+имежские", adjectives)

    def test_review_unknown_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dict_copy = tmp_dir / "dict"
            dict_copy.mkdir()
            shutil.copy2(self.dict_dir / "base_terms.json", dict_copy / "base_terms.json")
            shutil.copy2(self.dict_dir / "replacements.json", dict_copy / "replacements.json")

            unknown_log = tmp_dir / "unknown_words.txt"
            unknown_log.write_text("Талантий\nZaro\nЛишнее\n", encoding="utf-8")

            # Некорректный '+' перед согласной должен завершаться ошибкой.
            bad_rc = review_unknown_main(
                [
                    "--dict-dir",
                    str(dict_copy),
                    "--unknown-log",
                    str(unknown_log),
                    "--add-term",
                    "талан+тий",
                ]
            )
            self.assertEqual(bad_rc, 1)

            ok_rc = review_unknown_main(
                [
                    "--dict-dir",
                    str(dict_copy),
                    "--unknown-log",
                    str(unknown_log),
                    "--add-term",
                    "тал+антий",
                    "--add-repl",
                    "Zaro=З+аро",
                    "--ignore",
                    "Лишнее",
                ]
            )
            self.assertEqual(ok_rc, 0)

            rebuilt = json.loads((dict_copy / "arknights_stress_dict.json").read_text(encoding="utf-8"))
            self.assertEqual(rebuilt["талантия"], "тал+антия")
            repls = json.loads((dict_copy / "replacements.json").read_text(encoding="utf-8"))
            self.assertEqual(repls["Zaro"], "З+аро")
            self.assertEqual(unknown_log.read_text(encoding="utf-8").strip(), "")

    def test_unknown_capitalized_logging_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "unknown_words.txt"
            proc = ArknightsTextProcessor(
                self.dict_dir,
                unknown_words_log=log_path,
            )
            proc.process("Начало Ксеноморф и Кальцит. Второй Ксеноморф ушёл.")
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ["Ксеноморф"])

    def test_silero_tts_wrapper_and_ssml_rate(self) -> None:
        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        self.assertEqual(silero.sample_rate, 48000)
        self.assertIsNone(silero.allowed_chars)
        self.assertEqual(silero.resolve_speaker("aidar"), "aidar")
        self.assertEqual(silero.resolve_speaker("unknown"), "eugene")

        proc = ArknightsTextProcessor(self.dict_dir)
        prepared = proc.process("Родос Айленд & друзья.", allowed_chars=silero.allowed_chars)
        self.assertEqual(prepared, "Р+одос +Айлэнд & друзья.")

        wav_plain = silero.synthesize_wav_bytes(prepared, speed=1.0)
        wav_fast = silero.synthesize_wav_bytes(prepared, speed=1.3, speaker="aidar")

        self.assertEqual(mock_engine.calls[0], ("Р+одос +Айлэнд & друзья.", "eugene", False))
        self.assertEqual(
            mock_engine.calls[1],
            ('<speak><prosody rate="130%">Р+одос +Айлэнд &amp; друзья.</prosody></speak>', "aidar", True),
        )
        with wave.open(io.BytesIO(wav_plain), "rb") as wf:
            self.assertEqual(wf.getframerate(), 48000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertGreater(wf.getnframes(), 4000)
        self.assertLess(len(wav_fast), len(wav_plain))

    def test_http_server_health_cache_and_auto_speaker(self) -> None:
        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        proc = ArknightsTextProcessor(self.dict_dir)
        state = TTSServiceState(
            tts=silero,
            processor=proc,
            cache_size=4,
            auto_speaker=True,
            character_voices_path=self.dict_dir / "character_voices.json",
        )

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            root_info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8"))
            self.assertEqual(root_info["status"], "ok")
            self.assertEqual(root_info["engine"], "silero")
            self.assertTrue(root_info["auto_speaker"])

            req1 = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Кальцит: Родос Айленд.", "speed": 1.0}).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            wav1 = urllib.request.urlopen(req1).read()
            self.assertTrue(wav1.startswith(b"RIFF"))
            self.assertEqual(len(mock_engine.calls), 1)
            self.assertEqual(mock_engine.calls[0], ("Р+одос +Айлэнд.", "xenia", False))

            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Кальцит: Родос Айленд.", "speed": 1.0}).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            wav2 = urllib.request.urlopen(req2).read()
            self.assertEqual(wav1, wav2)
            self.assertEqual(len(mock_engine.calls), 1)

            req3 = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Доктор: Выдвигаемся.", "speed": 1.4}).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            _ = urllib.request.urlopen(req3).read()
            self.assertEqual(len(mock_engine.calls), 2)
            self.assertEqual(
                mock_engine.calls[1],
                ('<speak><prosody rate="140%">Выдвигаемся.</prosody></speak>', "eugene", True),
            )

            reload_req = urllib.request.Request(f"http://127.0.0.1:{port}/reload-dict", data=b"")
            reload_res = json.loads(urllib.request.urlopen(reload_req).read().decode("utf-8"))
            self.assertEqual(reload_res["status"], "reloaded")
            health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read().decode("utf-8"))
            self.assertEqual(health["cache_items"], 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_http_server_default_speed_multiplier(self) -> None:
        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        proc = ArknightsTextProcessor(self.dict_dir)
        state = TTSServiceState(
            tts=silero,
            processor=proc,
            cache_size=4,
            default_speed=1.2,
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read().decode("utf-8"))
            self.assertEqual(health["default_speed"], 1.2)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Проверка скорости.", "speed": 1.0}).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            _ = urllib.request.urlopen(req).read()
            self.assertEqual(
                mock_engine.calls[0],
                ('<speak><prosody rate="120%">Проверка скорости.</prosody></speak>', "eugene", True),
            )
        finally:
            server.shutdown()
            server.server_close()

    def test_character_genders_and_dynamic_male_female_voices(self) -> None:
        self.assertEqual(get_character_gender("Кальцит:"), "female")
        self.assertEqual(get_character_gender("Доктор"), "male")
        self.assertEqual(get_character_gender("  «Młynar» "), "male")
        self.assertEqual(get_character_gender("Нирл"), "female")
        self.assertEqual(get_character_gender("Солдат Урсуса"), "male")
        self.assertEqual(get_character_gender("Медсестра Родоса"), "female")
        self.assertIsNone(get_character_gender("НеизвестныйНПС"))

        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        proc = ArknightsTextProcessor(self.dict_dir)
        state = TTSServiceState(
            tts=silero,
            processor=proc,
            cache_size=4,
            auto_speaker=True,
            male_speaker="aidar",
            female_speaker="baya",
        )

        # Проверка переопределения male_speaker / female_speaker, W:, диакритики и ролей NPC.
        wav_female, spk_f = state.synthesize_cached_with_meta("Амия: Начинаем штурм.")
        self.assertEqual(spk_f, "baya")
        self.assertTrue(wav_female.startswith(b"RIFF"))

        _, spk_w = state.synthesize_cached_with_meta("W: Сюрприз!")
        self.assertEqual(spk_w, "baya")

        _, spk_mlynar = state.synthesize_cached_with_meta("Młynar: Идём дальше.")
        self.assertEqual(spk_mlynar, "aidar")

        _, spk_npc = state.synthesize_cached_with_meta("Солдат Урсуса: Стой!")
        self.assertEqual(spk_npc, "aidar")

        wav_male, spk_m = state.synthesize_cached_with_meta(
            "Млынар: Порядок превыше всего.",
            male_speaker="eugene",
        )
        self.assertEqual(spk_m, "eugene")
        self.assertTrue(wav_male.startswith(b"RIFF"))

    def test_http_server_ocr_tts_endpoint(self) -> None:
        from PIL import Image

        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        proc = ArknightsTextProcessor(self.dict_dir)

        calls = 0

        def fake_ppocr(img: Image.Image) -> list[OCRLine]:
            nonlocal calls
            calls += 1
            return [
                OCRLine("Кальцит", 0.99, (40, 200, 140, 230)),
                OCRLine("Мы выдвигаемся.", 0.97, (40, 240, 320, 270)),
            ]

        watcher = OCRWatcher(
            crop_box=parse_crop_box("0.0,0.05,1.0,1.0"),
            engine="ppocr",
            pixel_diff_threshold=0.005,
            known_speakers={"кальцит", "амия", "доктор"},
            ppocr_fn=fake_ppocr,
        )
        state = TTSServiceState(
            tts=silero,
            processor=proc,
            cache_size=8,
            auto_speaker=True,
            male_speaker="eugene",
            female_speaker="xenia",
            ocr_watcher=watcher,
        )

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            buf = io.BytesIO()
            Image.new("RGB", (320, 200), color=(20, 20, 30)).save(buf, format="JPEG")
            jpeg_bytes = buf.getvalue()

            # 1-й кадр с female_speaker=baya -> 200 OK WAV и заголовок X-OCR-Speaker=baya.
            req1 = urllib.request.Request(
                f"http://127.0.0.1:{port}/ocr-tts?speed=1.1&male_speaker=aidar&female_speaker=baya",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req1) as resp1:
                self.assertEqual(resp1.status, 200)
                self.assertEqual(resp1.headers.get("X-OCR-Speaker"), "baya")
                self.assertTrue(resp1.read().startswith(b"RIFF"))

            # Повторный такой же кадр -> 204 No Content.
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/ocr-tts?speed=1.1&male_speaker=aidar&female_speaker=baya",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req2) as resp2:
                self.assertEqual(resp2.status, 204)

            # После reset=1 тот же кадр озвучивается снова.
            req3 = urllib.request.Request(
                f"http://127.0.0.1:{port}/ocr-tts?speed=1.1&male_speaker=aidar&female_speaker=baya&reset=1",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req3) as resp3:
                self.assertEqual(resp3.status, 200)
                self.assertEqual(resp3.headers.get("X-OCR-Speaker"), "baya")
        finally:
            server.shutdown()
            server.server_close()

    def test_http_server_security_origin_token_and_limits(self) -> None:
        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        proc = ArknightsTextProcessor(self.dict_dir)
        state = TTSServiceState(
            tts=silero,
            processor=proc,
            cache_size=4,
            api_token="secret123",
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # Без токена -> 401.
            with self.assertRaises(urllib.error.HTTPError) as ctx401:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health")
            self.assertEqual(ctx401.exception.code, 401)

            # С посторонним Origin -> 403.
            bad_origin = urllib.request.Request(
                f"http://127.0.0.1:{port}/health",
                headers={"X-API-Token": "secret123", "Origin": "https://evil.example"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx403:
                urllib.request.urlopen(bad_origin)
            self.assertEqual(ctx403.exception.code, 403)

            # Длинный текст > 4000 символов -> 413.
            too_long = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "а" * 4500}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-API-Token": "secret123"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx413:
                urllib.request.urlopen(too_long)
            self.assertEqual(ctx413.exception.code, 413)

            # Корректный запрос с токеном -> 200.
            ok_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Проверка доступа."}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-API-Token": "secret123"},
                method="POST",
            )
            with urllib.request.urlopen(ok_req) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(resp.read().startswith(b"RIFF"))
        finally:
            server.shutdown()
            server.server_close()

    def test_fuzzy_character_matching_and_unknown_speaker_log(self) -> None:
        self.assertEqual(get_character_gender("Кальцнт"), "female")
        self.assertEqual(get_character_gender("Доктр"), "male")
        self.assertEqual(get_character_gender("Кальцит / Родос"), "female")
        self.assertIsNone(get_character_gender("сама"))

        with tempfile.TemporaryDirectory() as tmp:
            unknown_spk_log = Path(tmp) / "unknown_speakers.txt"
            mock_engine = _MockSileroEngine()
            silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
            proc = ArknightsTextProcessor(self.dict_dir)
            state = TTSServiceState(
                tts=silero,
                processor=proc,
                cache_size=4,
                auto_speaker=True,
                unknown_speakers_log=unknown_spk_log,
            )
            state.synthesize_cached_with_meta("НезнакомецТест: Привет!")
            state.synthesize_cached_with_meta("НезнакомецТест: Ещё раз!")
            self.assertEqual(unknown_spk_log.read_text(encoding="utf-8").splitlines(), ["НезнакомецТест"])

    def test_http_server_ocr_json_endpoint_and_implicit_gender_routing(self) -> None:
        from PIL import Image

        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        proc = ArknightsTextProcessor(self.dict_dir)

        def fake_ppocr(img: Image.Image) -> list[OCRLine]:
            return [
                OCRLine("Кальцит", 0.99, (40, 200, 140, 230)),
                OCRLine("Мы выдвигаемся. Держите строй!", 0.97, (40, 240, 420, 270)),
            ]

        watcher = OCRWatcher(
            crop_box=parse_crop_box("0.0,0.05,1.0,1.0"),
            engine="ppocr",
            pixel_diff_threshold=0.005,
            known_speakers={"кальцит", "амия", "доктор"},
            ppocr_fn=fake_ppocr,
        )
        # Специально auto_speaker=False: передача male_speaker/female_speaker в запросе всё равно должна включать выбор пола.
        state = TTSServiceState(
            tts=silero,
            processor=proc,
            cache_size=8,
            auto_speaker=False,
            ocr_watcher=watcher,
        )

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            buf = io.BytesIO()
            Image.new("RGB", (320, 200), color=(20, 20, 30)).save(buf, format="JPEG")
            jpeg_bytes = buf.getvalue()

            req1 = urllib.request.Request(
                f"http://127.0.0.1:{port}/ocr?speaker=eugene&male_speaker=aidar&female_speaker=baya",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req1) as resp1:
                self.assertEqual(resp1.status, 200)
                data = json.loads(resp1.read().decode("utf-8"))
                self.assertEqual(data["status"], "spoken")
                self.assertEqual(data["speaker"], "baya")
                self.assertEqual(data["character"], "Кальцит")
                self.assertEqual(data["gender"], "female")
                self.assertEqual(data["sentences"], ["Мы выдвигаемся.", "Держите строй!"])

            # Повторный кадр -> 204.
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/ocr?speaker=eugene&male_speaker=aidar&female_speaker=baya",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req2) as resp2:
                self.assertEqual(resp2.status, 204)

            # После reset=1 -> снова 200.
            req3 = urllib.request.Request(
                f"http://127.0.0.1:{port}/ocr?speaker=eugene&male_speaker=aidar&female_speaker=baya&reset=1",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req3) as resp3:
                self.assertEqual(resp3.status, 200)

            # POST /tts с auto_speaker=False, но с female_speaker в JSON -> xenia.
            tts_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps(
                    {
                        "text": "Амия: Начинаем проверку.",
                        "speaker": "eugene",
                        "male_speaker": "aidar",
                        "female_speaker": "xenia",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(tts_req) as tts_resp:
                self.assertEqual(tts_resp.status, 200)
                self.assertEqual(tts_resp.headers.get("X-TTS-Speaker"), "xenia")
                self.assertTrue(tts_resp.read().startswith(b"RIFF"))
        finally:
            server.shutdown()
            server.server_close()

    def test_extended_arknights_roster_roles_and_speech_gender(self) -> None:
        expected = {
            "Ято": "female",
            "Кеобе": "female",
            "Гавиал": "female",
            "Фумизуки": "female",
            "Крысиный Король": "male",
            "Эмперор": "male",
            "Айрин": "female",
            "Фиамметта": "female",
            "Эблаана": "female",
            "Тифон": "female",
            "Байсон": "male",
            "Чарни": "male",
            "Ванцин": "male",
            "Миша": "female",
            "Урсусский солдат": "male",
            "Боец Реюниона": "male",
            "Заражённая девушка": "female",
            "Раненая оперативница": "female",
            "Викторианская дворянка": "female",
            "Дженни": "female",
            "Дженни Смит": "female",
            "Мисс Браун": "female",
            "Мистер Грин": "male",
            "Том Браун": "male",
            "Билли": "male",
            "Эмили": "female",
        }
        for name, exp_gender in expected.items():
            self.assertEqual(get_character_gender(name), exp_gender, msg=f"name={name}")

        self.assertEqual(infer_gender_from_speech("Я пришла сюда ради правды."), "female")
        self.assertEqual(infer_gender_from_speech("Я готов выполнить приказ."), "male")
        self.assertIsNone(infer_gender_from_speech("Мы продолжаем движение."))

        with tempfile.TemporaryDirectory() as tmp:
            unknown_spk_log = Path(tmp) / "unknown_speakers.txt"
            mock_engine = _MockSileroEngine()
            silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
            proc = ArknightsTextProcessor(self.dict_dir)
            state = TTSServiceState(
                tts=silero,
                processor=proc,
                cache_size=4,
                auto_speaker=True,
                male_speaker="aidar",
                female_speaker="baya",
                unknown_speakers_log=unknown_spk_log,
            )
            _, spk1 = state.synthesize_cached_with_meta("НеизвестнаяГероиня: Я пришла помочь отряду.")
            self.assertEqual(spk1, "baya")
            # Следующая реплика без 1-го лица всё равно использует женский голос из кэша сессии.
            _, spk2 = state.synthesize_cached_with_meta("НеизвестнаяГероиня: Идём через северный сектор.")
            self.assertEqual(spk2, "baya")
            self.assertEqual(unknown_spk_log.read_text(encoding="utf-8").splitlines(), ["НеизвестнаяГероиня"])

    def test_v103_security_routing_dict_and_ssml_regressions(self) -> None:
        proc = ArknightsTextProcessor(self.dict_dir)
        # Проверка отсутствия омонимов, исправлений Мон3тра, Позёмки и Пилопсиса.
        self.assertEqual(proc.process("Мы сами всё видели."), "Мы сами всё видели.")
        self.assertIn("М+онстр", proc.process("Мон3тр готов к бою."))
        self.assertIn("Поз+ёмки", proc.process("Отряд Поземки выдвинулся."))
        self.assertIn("Птил+опсиса", proc.process("Отчёт Пилопсиса принят."))

        # Регулярные прилагательные не должны попадать в unknown_words.txt.
        with tempfile.TemporaryDirectory() as tmp:
            unk_log = Path(tmp) / "unknown_words.txt"
            proc_log = ArknightsTextProcessor(self.dict_dir, unknown_words_log=unk_log)
            proc_log.process("Начало Урсусский отряд и Викторианский флот.")
            self.assertFalse(unk_log.exists())

        # Исправленный пол женских персонажей.
        for female_name in ("lutonada", "spuria", "серфер", "мортис"):
            self.assertEqual(get_character_gender(female_name), "female", msg=female_name)

        # Очистка XML control chars в SSML и разбивка сверхдлинных слов без пробелов.
        mock_engine = _MockSileroEngine()
        silero = SileroOnnxTTS(speaker="eugene", engine=mock_engine)
        silero.synthesize_wav_bytes("Проверка\x00\x07\x1fтекста", speed=1.3)
        self.assertNotIn("\x00", mock_engine.calls[0][0])
        self.assertNotIn("\x07", mock_engine.calls[0][0])
        self.assertNotIn("\x1f", mock_engine.calls[0][0])
        long_word = "а" * 500
        silero.synthesize_wav_bytes(long_word, speed=1.0)
        self.assertTrue(all(len(c[0]) <= 240 for c in mock_engine.calls[1:]))

        # Приоритет character_voices.json и защита от двойного отрезания двоеточия.
        mock_http_engine = _MockSileroEngine()
        silero_http = SileroOnnxTTS(speaker="eugene", engine=mock_http_engine)
        state = TTSServiceState(
            tts=silero_http,
            processor=proc,
            cache_size=4,
            auto_speaker=True,
            character_voices_path=self.dict_dir / "character_voices.json",
            api_token="secret123",
        )
        _, spk_amiya = state.synthesize_cached_with_meta("Амия: Привет!")
        self.assertEqual(spk_amiya, "baya")
        _, spk_sa = state.synthesize_cached_with_meta("Сильверэш: Привет!")
        self.assertEqual(spk_sa, "aidar")
        _, spk_w = state.synthesize_cached_with_meta("W: Привет!")
        self.assertEqual(spk_w, "kseniya")
        # Явное переопределение male_speaker/female_speaker всё ещё имеет приоритет над character_voices.json.
        _, spk_override = state.synthesize_cached_with_meta("Амия: Привет!", female_speaker="xenia")
        self.assertEqual(spk_override, "xenia")

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state, server_host="127.0.0.1"))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # Sec-Fetch-Site: cross-site и подменённый Host -> 403.
            cross_site = urllib.request.Request(
                f"http://127.0.0.1:{port}/health",
                headers={"X-API-Token": "secret123", "Sec-Fetch-Site": "cross-site"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_cs:
                urllib.request.urlopen(cross_site)
            self.assertEqual(ctx_cs.exception.code, 403)

            bad_host = urllib.request.Request(
                f"http://127.0.0.1:{port}/health",
                headers={"X-API-Token": "secret123", "Host": "evil.example:5000"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_host:
                urllib.request.urlopen(bad_host)
            self.assertEqual(ctx_host.exception.code, 403)

            # Transfer-Encoding: chunked -> 411.
            chunked_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=b"5\r\nhello\r\n0\r\n\r\n",
                headers={"X-API-Token": "secret123", "Transfer-Encoding": "chunked"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_te:
                urllib.request.urlopen(chunked_req)
            self.assertEqual(ctx_te.exception.code, 411)

            # Невалидный тип JSON (список) или {"text": null} -> 400.
            for bad_json in (b"[]", b'{"text": null}'):
                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/tts",
                    data=bad_json,
                    headers={"Content-Type": "application/json", "X-API-Token": "secret123"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx_bad.exception.code, 400)

            # Фраза с двоеточием и auto_speaker=False не отрезает префикс и сохраняет голос.
            keep_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps(
                    {
                        "text": "Солдат: вот кем он был.",
                        "speaker": "baya",
                        "auto_speaker": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-API-Token": "secret123"},
                method="POST",
            )
            with urllib.request.urlopen(keep_req) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-TTS-Speaker"), "baya")
            self.assertEqual(mock_http_engine.calls[-1][0], "Солдат: вот кем он был.")

            # Прямой /tts даже с auto_speaker=True не применяет эвристику прилагательных на двоеточие.
            adj_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Главный вопрос: я сама справлюсь."}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-API-Token": "secret123"},
                method="POST",
            )
            with urllib.request.urlopen(adj_req) as resp_adj:
                self.assertEqual(resp_adj.status, 200)
                self.assertEqual(resp_adj.headers.get("X-TTS-Speaker"), "eugene")
            self.assertEqual(mock_http_engine.calls[-1][0], "Главный вопрос: я сама справлюсь.")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
