"""Словарь произношения Arknights и предобработка текста под Silero v5.6."""

from .text_processor import (
    ArknightsTextProcessor,
    clean_ocr_text,
    repair_ocr_homoglyphs,
    transliterate_latin_word,
)

__all__ = [
    "ArknightsTextProcessor",
    "clean_ocr_text",
    "repair_ocr_homoglyphs",
    "transliterate_latin_word",
]
