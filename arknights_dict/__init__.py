"""Словарь произношения Arknights и предобработка текста под Silero v5.6."""

from .character_genders import CHARACTER_GENDERS, all_known_character_names, get_character_gender
from .text_processor import (
    ArknightsTextProcessor,
    clean_ocr_text,
    repair_ocr_homoglyphs,
    transliterate_latin_word,
)

__all__ = [
    "ArknightsTextProcessor",
    "CHARACTER_GENDERS",
    "all_known_character_names",
    "clean_ocr_text",
    "get_character_gender",
    "repair_ocr_homoglyphs",
    "transliterate_latin_word",
]
