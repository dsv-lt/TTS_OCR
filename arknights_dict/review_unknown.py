"""Консольный помощник для разбора unknown_words.txt и пополнения словаря Arknights."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arknights_dict.build_dict import VOWELS, build_stress_dictionary  # noqa: E402


LATIN_TOKEN_RE = re.compile(r"[A-Za-z]")


def validate_stressed_value(value: str) -> None:
    """Проверяет, что каждый знак '+' стоит строго перед русской гласной."""
    if not value or not value.strip():
        raise ValueError("Пустое значение ударения недопустимо.")
    for idx, ch in enumerate(value):
        if ch == "+":
            if idx + 1 >= len(value) or value[idx + 1] not in VOWELS:
                raise ValueError(
                    f"Некорректный '+' в '{value}': знак ударения должен стоять перед русской гласной."
                )


def load_unknown_words(path: Path) -> list[str]:
    """Читает уникальные слова из unknown_words.txt в порядке появления."""
    if not path.exists():
        return []
    seen: set[str] = set()
    items: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        word = raw.strip()
        if not word:
            continue
        low = word.lower()
        if low not in seen:
            seen.add(low)
            items.append(word)
    return items


def save_unknown_words(path: Path, words: list[str]) -> None:
    """Перезаписывает unknown_words.txt оставшимися кандидатами."""
    if not words:
        if path.exists():
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            tmp_path.write_text("", encoding="utf-8")
            tmp_path.replace(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text("\n".join(words) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _parse_term_spec(spec: str) -> tuple[str, str]:
    if "=" in spec:
        raw_key, raw_val = spec.split("=", 1)
        key = raw_key.strip().lower().replace("+", "")
        val = raw_val.strip().lower()
    else:
        val = spec.strip().lower()
        key = val.replace("+", "")
    if not key or "+" not in val:
        raise ValueError(
            f"Для --add-term нужен знак '+' перед ударной гласной: '{spec}'."
        )
    validate_stressed_value(val)
    return key, val


def _parse_repl_spec(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"Формат --add-repl должен быть 'Исходник=Зам+ена': '{spec}'.")
    raw_key, raw_val = spec.split("=", 1)
    key = raw_key.strip()
    val = raw_val.strip()
    if not key or not val:
        raise ValueError(f"Пустой ключ или значение в --add-repl: '{spec}'.")
    validate_stressed_value(val)
    return key, val


def _read_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def apply_updates(
    dict_dir: Path,
    unknown_log: Path,
    add_terms: list[str] | None = None,
    add_repls: list[str] | None = None,
    ignores: list[str] | None = None,
    indeclinable: bool = False,
) -> dict[str, int]:
    """Применяет добавления в словарь и удаляет разобранные слова из unknown_words.txt."""
    base_terms_path = dict_dir / "base_terms.json"
    repl_path = dict_dir / "replacements.json"
    stress_path = dict_dir / "arknights_stress_dict.json"

    resolved_lower: set[str] = set()
    terms_added = 0
    repls_added = 0
    ignored_count = 0

    if add_terms:
        base_data = _read_json(base_terms_path, {"nouns": {}, "indeclinable": {}})
        section = "indeclinable" if indeclinable else "nouns"
        other_section = "nouns" if indeclinable else "indeclinable"
        target_map = base_data.setdefault(section, {})
        other_map = base_data.setdefault(other_section, {})
        for spec in add_terms:
            key, val = _parse_term_spec(spec)
            target_map[key] = val
            other_map.pop(key, None)
            resolved_lower.add(key)
            terms_added += 1
        _write_json(base_terms_path, base_data)

    if add_repls:
        repl_data = _read_json(repl_path, {})
        for spec in add_repls:
            key, val = _parse_repl_spec(spec)
            repl_data[key] = val
            resolved_lower.add(key.lower())
            repls_added += 1
        _write_json(repl_path, repl_data)

    if ignores:
        for item in ignores:
            cleaned = item.strip().lower()
            if cleaned:
                resolved_lower.add(cleaned)
                ignored_count += 1

    stress_forms = len(_read_json(stress_path, {}))
    if terms_added > 0 and base_terms_path.exists():
        built = build_stress_dictionary(base_terms_path, stress_path)
        stress_forms = len(built)

    existing_unknown = load_unknown_words(unknown_log)
    remaining = [w for w in existing_unknown if w.lower() not in resolved_lower]
    if existing_unknown or resolved_lower:
        save_unknown_words(unknown_log, remaining)

    return {
        "terms_added": terms_added,
        "repls_added": repls_added,
        "ignored": ignored_count,
        "stress_forms": stress_forms,
        "remaining_unknown": len(remaining),
    }


def reload_server_dict(server_url: str, api_token: str | None = None) -> dict[str, object]:
    """Отправляет POST /reload-dict запущенному локальному TTS-серверу."""
    url = server_url.rstrip("/") + "/reload-dict"
    headers = {"X-API-Token": api_token.strip()} if api_token and api_token.strip() else {}
    req = urllib.request.Request(url, data=b"", headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _print_candidates(unknown_log: Path) -> None:
    words = load_unknown_words(unknown_log)
    if not words:
        print(f"Список незнакомых слов пуст ({unknown_log}).")
        return

    cyrillic = [w for w in words if not LATIN_TOKEN_RE.search(w)]
    latin = [w for w in words if LATIN_TOKEN_RE.search(w)]

    print(f"Найдено кандидатов в {unknown_log}: {len(words)}")
    if cyrillic:
        print("\nКириллица (--add-term \"сл+ово\"):")
        for w in cyrillic:
            print(f"  - {w}")
    if latin:
        print("\nЛатиница / коды (--add-repl \"Original=Транскр+ипция\"):")
        for w in latin:
            print(f"  - {w}")
    print("\nПримеры:")
    print('  python3 arknights_dict/review_unknown.py --add-term "тер+езия" --reload')
    print('  python3 arknights_dict/review_unknown.py --add-repl "Mlynar=Млын+ар" --reload')
    print('  python3 arknights_dict/review_unknown.py --ignore "Второстепенное"')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Просмотр unknown_words.txt и добавление новых слов в словарь Arknights"
    )
    parser.add_argument(
        "--dict-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Каталог словаря (по умолчанию arknights_dict)",
    )
    parser.add_argument(
        "--unknown-log",
        type=Path,
        default=PROJECT_ROOT / "unknown_words.txt",
        help="Путь к unknown_words.txt",
    )
    parser.add_argument(
        "--add-term",
        action="append",
        default=[],
        help="Добавить русское слово с '+': 'сл+ово' или 'слово=сл+ово'",
    )
    parser.add_argument(
        "--indeclinable",
        action="store_true",
        help="Добавить термин из --add-term в раздел 'indeclinable' (без падежей)",
    )
    parser.add_argument(
        "--add-repl",
        action="append",
        default=[],
        help="Добавить замену в replacements.json: 'Латиница=Кир+иллица'",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="Удалить слово из unknown_words.txt без добавления в словарь",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Вызвать POST /reload-dict на работающем локальном TTS-сервере",
    )
    parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:5000",
        help="Базовый URL локального TTS-сервера (по умолчанию http://127.0.0.1:5000)",
    )
    parser.add_argument(
        "--api-token",
        default=os.environ.get("TTS_API_TOKEN", ""),
        help="Необязательный X-API-Token для защищённого сервера",
    )
    args = parser.parse_args(argv)

    has_changes = bool(args.add_term or args.add_repl or args.ignore)
    if not has_changes and not args.reload:
        _print_candidates(args.unknown_log)
        return 0

    if has_changes:
        try:
            summary = apply_updates(
                dict_dir=args.dict_dir,
                unknown_log=args.unknown_log,
                add_terms=args.add_term,
                add_repls=args.add_repl,
                ignores=args.ignore,
                indeclinable=args.indeclinable,
            )
        except ValueError as exc:
            print(f"Ошибка: {exc}", file=sys.stderr)
            return 1

        print(
            "Словарь обновлён: "
            f"+терминов={summary['terms_added']}, "
            f"+замен={summary['repls_added']}, "
            f"удалено={summary['ignored']}, "
            f"форм в словаре={summary['stress_forms']}, "
            f"осталось в журнале={summary['remaining_unknown']}."
        )

    if args.reload:
        try:
            res = reload_server_dict(args.server_url, api_token=args.api_token or None)
            print(f"Сервер обновил словарь: dict_entries={res.get('dict_entries')}")
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"Не удалось подключиться к {args.server_url}/reload-dict: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
