"""Генератор развёрнутого словаря ударений Arknights с падежными формами.

Запуск:
    python arknights_dict/build_dict.py
    python arknights_dict/build_dict.py --scrape-wiki
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import pymorphy3  # type: ignore
except ImportError:  # pragma: no cover - проверяется запасной путь
    pymorphy3 = None


VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
SIBILANTS_GUTTURALS = set("гкхжчшщ")
HISSING = set("жчшщ")


def _strip_plus(word: str) -> str:
    return word.replace("+", "")


def _project_stress(stressed_lemma: str, target_word: str) -> str | None:
    """Переносит знак '+' со словарной формы на падежную форму."""
    plus_idx = stressed_lemma.find("+")
    if plus_idx == -1:
        return None
    plain_lemma = _strip_plus(stressed_lemma)
    if plus_idx >= len(plain_lemma) or plain_lemma[plus_idx] not in VOWELS:
        return None

    # Убеждаемся, что основа до ударной гласной совпадает с целевой формой.
    prefix_needed = plain_lemma[: plus_idx + 1]
    if target_word.startswith(prefix_needed):
        return target_word[:plus_idx] + "+" + target_word[plus_idx:]
    return None


def _builtin_declensions(plain: str) -> set[str]:
    """Базовый генератор падежей для русских существительных и заимствований."""
    forms = {plain}
    if len(plain) < 3:
        return forms

    last = plain[-1]
    if last == "а":
        stem = plain[:-1]
        i_end = "и" if stem and stem[-1] in SIBILANTS_GUTTURALS else "ы"
        forms.update({stem + i_end, stem + "е", stem + "у", stem + "ой", stem + "ам", stem + "ами", stem + "ах"})
    elif last == "я":
        stem = plain[:-1]
        if plain.endswith("ия"):
            forms.update({stem + "и", stem + "ю", stem + "ей", stem + "ям", stem + "ями", stem + "ях"})
        else:
            forms.update({stem + "и", stem + "е", stem + "ю", stem + "ей", stem + "ям", stem + "ями", stem + "ях"})
    elif last == "ь":
        stem = plain[:-1]
        forms.update({stem + "я", stem + "ю", stem + "ем", stem + "е", stem + "и", stem + "ей", stem + "ям", stem + "ями", stem + "ях"})
    elif last == "й":
        stem = plain[:-1]
        forms.update({stem + "я", stem + "ю", stem + "ем", stem + "е", stem + "и", stem + "ев", stem + "ям", stem + "ями", stem + "ях"})
    elif last == "о":
        stem = plain[:-1]
        forms.update({stem + "а", stem + "у", stem + "ом", stem + "е", stem + "ам", stem + "ами", stem + "ах"})
    elif last not in VOWELS and last != "ы":
        pl = "и" if last in SIBILANTS_GUTTURALS else "ы"
        gen_pl = "ей" if last in HISSING else "ов"
        forms.update(
            {
                plain + "а",
                plain + "у",
                plain + "ом",
                plain + "е",
                plain + pl,
                plain + gen_pl,
                plain + "ам",
                plain + "ами",
                plain + "ах",
            }
        )
    return forms


def expand_term(stressed_lemma: str, morph: object | None = None) -> dict[str, str]:
    """Разворачивает один термин с '+' во все безопасные словоформы."""
    plain = _strip_plus(stressed_lemma).lower()
    stressed_lower = stressed_lemma.lower()
    result: dict[str, str] = {plain: stressed_lower}

    candidate_forms: set[str] = {plain}
    if morph is not None:
        parses = morph.parse(plain)  # type: ignore[attr-defined]
        if parses:
            for lex in parses[0].lexeme:
                candidate_forms.add(lex.word.lower())
    candidate_forms.update(_builtin_declensions(plain))

    for form in sorted(candidate_forms):
        projected = _project_stress(stressed_lower, form)
        if projected is not None:
            result[form] = projected
            if "ё" in form:
                result.setdefault(form.replace("ё", "е"), projected)
    return result


def build_stress_dictionary(base_terms_path: Path, output_path: Path) -> dict[str, str]:
    """Читает base_terms.json и сохраняет развёрнутый arknights_stress_dict.json."""
    with base_terms_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    morph = pymorphy3.MorphAnalyzer() if pymorphy3 is not None else None
    expanded: dict[str, str] = {}

    for key, stressed in data.get("nouns", {}).items():
        if "+" not in stressed:
            continue
        plain_key = key.lower().replace("+", "")
        expanded[plain_key] = stressed.lower()
        expanded.update(expand_term(stressed, morph=morph))

    for key, stressed in data.get("indeclinable", {}).items():
        if "+" not in stressed:
            continue
        expanded[key.lower().replace("+", "")] = stressed.lower()

    sorted_dict = dict(sorted(expanded.items(), key=lambda kv: kv[0]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(sorted_dict, f, ensure_ascii=False, indent=2)
    tmp_path.replace(output_path)
    return sorted_dict


def scrape_wiki_candidates(output_path: Path) -> int:
    """Выгружает русские названия оперативников, фракций и рас с arknights-ru.fandom.com."""
    import requests

    api_url = "https://arknights-ru.fandom.com/api.php"
    categories = ["Категория:Оперативники", "Категория:Фракции", "Категория:Расы"]
    titles: list[str] = []

    for category in categories:
        cmcontinue = None
        while True:
            params: dict[str, str | int] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": category,
                "cmlimit": 500,
                "format": "json",
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue
            resp = requests.get(api_url, params=params, timeout=20)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("query", {}).get("categorymembers", []):
                title = item.get("title", "").strip()
                if title and not title.startswith("Категория:"):
                    titles.append(title)
            cmcontinue = payload.get("continue", {}).get("cmcontinue")
            if not cmcontinue:
                break

    unique_titles = sorted(set(titles))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for title in unique_titles:
            f.write(f"{title}\n")
    tmp_path.replace(output_path)
    return len(unique_titles)


def main() -> int:
    parser = argparse.ArgumentParser(description="Сборка словаря ударений Arknights")
    parser.add_argument(
        "--dict-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Каталог словаря (по умолчанию arknights_dict)",
    )
    parser.add_argument(
        "--scrape-wiki",
        action="store_true",
        help="Выгрузить список имён/фракций/рас с arknights-ru.fandom.com в wiki_candidates.txt",
    )
    args = parser.parse_args()

    base_terms_path = args.dict_dir / "base_terms.json"
    output_path = args.dict_dir / "arknights_stress_dict.json"

    stress_dict = build_stress_dictionary(base_terms_path, output_path)
    backend = "pymorphy3 + встроенные окончания" if pymorphy3 is not None else "встроенные окончания"
    print(f"Собран словарь ударений: {len(stress_dict)} словоформ -> {output_path} ({backend})")

    if args.scrape_wiki:
        candidates_path = args.dict_dir / "wiki_candidates.txt"
        try:
            count = scrape_wiki_candidates(candidates_path)
            print(f"Выгружено {count} кандидатов с Fandom Wiki -> {candidates_path}")
        except Exception as exc:
            print(f"Не удалось загрузить данные с Fandom Wiki: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
