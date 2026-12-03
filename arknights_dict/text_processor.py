"""Предобработчик русского текста под Silero v5.6 ONNX: очистка OCR, замены Arknights, транслитерация и ударения."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


PLAIN_CYR_WORD_RE = re.compile(r"(?<![А-Яа-яЁё+])[А-Яа-яЁё]+(?![А-Яа-яЁё+])")
LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
OCR_HYPHEN_WRAP_RE = re.compile(r"([А-Яа-яЁёA-Za-z])-\s*[\r\n]+\s*([А-Яа-яЁёA-Za-z])")
OCR_GLYPH_RE = re.compile(r"[|¦▪■□►▶◀◄•●○★☆◆◇▼▲\u200b\ufeff]+")
MIXED_SCRIPT_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+")
_HAS_CYR_RE = re.compile(r"[А-Яа-яЁё]")
_HAS_LAT_RE = re.compile(r"[A-Za-z]")
APOSTROPHE_VARIANTS_RE = re.compile(r"[’‘ʼ`]")
SENTENCE_END_PUNCT = {".", "!", "?", "…"}

_OCR_LATIN_TO_CYR = str.maketrans(
    {
        "A": "А",
        "a": "а",
        "B": "В",
        "C": "С",
        "c": "с",
        "E": "Е",
        "e": "е",
        "H": "Н",
        "K": "К",
        "k": "к",
        "M": "М",
        "m": "м",
        "O": "О",
        "o": "о",
        "P": "Р",
        "p": "р",
        "T": "Т",
        "X": "Х",
        "x": "х",
        "y": "у",
    }
)

_LATIN_MULTI_RULES: list[tuple[str, str]] = [
    ("shch", "щ"),
    ("sch", "щ"),
    ("tch", "тч"),
    ("tion", "шн"),
    ("sion", "жн"),
    ("igh", "ай"),
    ("ch", "ч"),
    ("sh", "ш"),
    ("th", "т"),
    ("ph", "ф"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
    ("qu", "кв"),
    ("ck", "к"),
    ("ee", "и"),
    ("oo", "у"),
    ("ea", "и"),
    ("ou", "ау"),
    ("ow", "оу"),
    ("ai", "ай"),
    ("ay", "эй"),
    ("ey", "эй"),
    ("oi", "ой"),
    ("oy", "ой"),
    ("au", "ау"),
    ("ya", "я"),
    ("yu", "ю"),
    ("yo", "ё"),
    ("ye", "е"),
]

_LATIN_SINGLE_MAP: dict[str, str] = {
    "a": "а",
    "b": "б",
    "c": "к",
    "d": "д",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "x": "кс",
    "y": "и",
    "z": "з",
}


def repair_ocr_homoglyphs(text: str) -> str:
    """Исправляет латинские омоглифы на кириллицу внутри смешанных кирилло-латинских токенов."""
    def _replace_mixed(match: re.Match[str]) -> str:
        token = match.group(0)
        if _HAS_CYR_RE.search(token) and _HAS_LAT_RE.search(token):
            return token.translate(_OCR_LATIN_TO_CYR)
        return token

    return MIXED_SCRIPT_TOKEN_RE.sub(_replace_mixed, text)


def clean_ocr_text(text: str) -> str:
    """Убирает артефакты OCR-распознавания экрана: переносы со знаком '-', апострофы, омоглифы, спецсимволы UI и пробелы."""
    cleaned = OCR_HYPHEN_WRAP_RE.sub(r"\1\2", text)
    cleaned = cleaned.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    cleaned = OCR_GLYPH_RE.sub(" ", cleaned)
    cleaned = APOSTROPHE_VARIANTS_RE.sub("'", cleaned)
    cleaned = repair_ocr_homoglyphs(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def transliterate_latin_word(word: str) -> str:
    """Фонетическая транслитерация неизвестного латинского слова в кириллицу."""
    lower = word.lower()
    out: list[str] = []
    idx = 0
    length = len(lower)
    while idx < length:
        matched = False
        for token, cyr in _LATIN_MULTI_RULES:
            if lower.startswith(token, idx):
                out.append(cyr)
                idx += len(token)
                matched = True
                break
        if matched:
            continue

        ch = lower[idx]
        if ch == "c":
            next_ch = lower[idx + 1] if idx + 1 < length else ""
            out.append("с" if next_ch in {"e", "i", "y"} else "к")
        else:
            out.append(_LATIN_SINGLE_MAP.get(ch, ch))
        idx += 1

    res = "".join(out)
    if word and word[0].isupper() and res:
        res = res[0].upper() + res[1:]
    return res


class ArknightsTextProcessor:
    """Конвейер подготовки текста под Silero v5.6: OCR-очистка, замены, транслитерация и словарь ударений."""

    def __init__(
        self,
        dict_dir: str | Path,
        unknown_words_log: str | Path | None = None,
        transliterate_latin: bool = True,
    ) -> None:
        self.dict_dir = Path(dict_dir)
        self.unknown_words_log = Path(unknown_words_log) if unknown_words_log else None
        self.transliterate_latin = transliterate_latin

        self.replacements: list[tuple[re.Pattern[str], str]] = []
        self.regex_rules: list[tuple[re.Pattern[str], str]] = []
        self.stress_dict: dict[str, str] = {}
        self._logged_unknown: set[str] = set()

        self.reload()

    def reload(self) -> None:
        """Перезагружает JSON-файлы словаря без перезапуска процесса."""
        repl_path = self.dict_dir / "replacements.json"
        regex_path = self.dict_dir / "regex_rules.json"
        stress_path = self.dict_dir / "arknights_stress_dict.json"

        raw_replacements: dict[str, str] = {}
        if repl_path.exists():
            with repl_path.open("r", encoding="utf-8") as f:
                raw_replacements = json.load(f)

        # Более длинные ключи заменяются первыми, чтобы составные термины не разбивались.
        # Короткие аббревиатуры в верхнем регистре (<= 3 символов, например W, RI)
        # ищутся с учётом регистра, чтобы не задевать случайный строчный текст OCR.
        self.replacements = []
        for key in sorted(raw_replacements.keys(), key=len, reverse=True):
            flags = 0 if (len(key) == 1 or (key.isupper() and len(key) <= 3)) else re.IGNORECASE
            pattern = re.compile(rf"(?<!\w){re.escape(key)}(?!\w)", flags)
            self.replacements.append((pattern, raw_replacements[key]))

        self.regex_rules = []
        if regex_path.exists():
            with regex_path.open("r", encoding="utf-8") as f:
                raw_rules = json.load(f)
            for item in raw_rules:
                self.regex_rules.append((re.compile(item["pattern"]), item["replacement"]))

        self.stress_dict = {}
        if stress_path.exists():
            with stress_path.open("r", encoding="utf-8") as f:
                raw_stress = json.load(f)
            self.stress_dict = {k.lower(): v.lower() for k, v in raw_stress.items()}

    def _log_unknown_capitalized(self, text: str) -> None:
        if self.unknown_words_log is None:
            return

        if not self._logged_unknown and self.unknown_words_log.exists():
            self._logged_unknown.update(
                line.strip().lower()
                for line in self.unknown_words_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )

        if len(self._logged_unknown) >= 5000:
            return

        new_words: list[str] = []
        for match in re.finditer(r"(?<![А-Яа-яЁё+])[А-ЯЁ][а-яё]{2,}(?![А-Яа-яЁё+])", text):
            start = match.start()
            # Пропускаем первое слово в начале строки или сразу после конца предложения.
            prefix = text[:start].rstrip()
            if not prefix or prefix[-1] in SENTENCE_END_PUNCT:
                continue
            word = match.group(0)
            lower = word.lower()
            if lower not in self.stress_dict and lower not in self._logged_unknown:
                if any(p.search(word) for p, _ in self.regex_rules):
                    continue
                self._logged_unknown.add(lower)
                new_words.append(word)

        for match in LATIN_WORD_RE.finditer(text):
            word = match.group(0)
            lower = word.lower()
            if lower not in self._logged_unknown:
                self._logged_unknown.add(lower)
                new_words.append(word)

        if new_words:
            remaining = max(0, 5000 - (len(self._logged_unknown) - len(new_words)))
            to_write = new_words[:remaining]
            if to_write:
                self.unknown_words_log.parent.mkdir(parents=True, exist_ok=True)
                with self.unknown_words_log.open("a", encoding="utf-8") as f:
                    for word in to_write:
                        f.write(f"{word}\n")

    def _apply_replacements(self, text: str) -> str:
        for pattern, replacement in self.replacements:
            text = pattern.sub(replacement, text)
        return text

    @staticmethod
    def _transliterate_unknown_latin(text: str) -> str:
        return LATIN_WORD_RE.sub(lambda m: transliterate_latin_word(m.group(0)), text)

    def _apply_regex_rules(self, text: str) -> str:
        for pattern, replacement in self.regex_rules:
            def _sub(match: re.Match[str]) -> str:
                span_text = match.group(0)
                if "+" in span_text:
                    return span_text
                return match.expand(replacement)

            text = pattern.sub(_sub, text)
        return text

    def _apply_stress_dict(self, text: str) -> str:
        def _replace_word(match: re.Match[str]) -> str:
            word = match.group(0)
            stressed = self.stress_dict.get(word.lower())
            if not stressed:
                return word
            if word[0].isupper():
                # Сохраняем заглавную первую букву (или первую букву после '+').
                if stressed.startswith("+") and len(stressed) > 1:
                    return "+" + stressed[1].upper() + stressed[2:]
                return stressed[0].upper() + stressed[1:]
            return stressed

        return PLAIN_CYR_WORD_RE.sub(_replace_word, text)

    def process(self, text: str, allowed_chars: Iterable[str] | None = None) -> str:
        """Применяет OCR-очистку, замены, транслитерацию и словарь ударений Arknights."""
        if not text or not text.strip():
            return ""

        cleaned = clean_ocr_text(text)
        if not cleaned:
            return ""

        result = self._apply_replacements(cleaned)
        self._log_unknown_capitalized(result)
        if self.transliterate_latin:
            result = self._transliterate_unknown_latin(result)
        result = self._apply_regex_rules(result)
        result = self._apply_stress_dict(result)
        _ = allowed_chars  # Silero v5.6 поддерживает полный русский алфавит, пунктуацию и '+'.
        return result
