"""Встроенный в код справочник пола персонажей Arknights и типовых ролей NPC."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Literal


Gender = Literal["male", "female"]

_BRACKET_TAIL_RE = re.compile(r"\s*[\(\[].*?[\)\]]\s*$")
_TAIL_SPLIT_RE = re.compile(r"\s*(?:/|\||—|–|\s-\s)\s*")

_GENERIC_NPC_ROLES: dict[str, Gender] = {
    "солдат": "male",
    "охранник": "male",
    "гвардеец": "male",
    "офицер": "male",
    "командир": "male",
    "старик": "male",
    "мужчина": "male",
    "учёный": "male",
    "ученый": "male",
    "рыцарь": "male",
    "инквизитор": "male",
    "наёмник": "male",
    "наемник": "male",
    "стражник": "male",
    "священник": "male",
    "монах": "male",
    "курьер": "male",
    "горожанин": "male",
    "житель": "male",
    "девушка": "female",
    "девочка": "female",
    "женщина": "female",
    "медсестра": "female",
    "старуха": "female",
    "горожанка": "female",
    "жительница": "female",
    "оперативница": "female",
    "монахиня": "female",
    "ведьма": "female",
    "герцогиня": "female",
    "королева": "female",
    "принцесса": "female",
    "горничная": "female",
}


CHARACTER_GENDERS: dict[str, Gender] = {
    **_GENERIC_NPC_ROLES,
    # Мужские персонажи и роли
    "доктор": "male",
    "doctor": "male",
    "dr": "male",
    "dr.": "male",
    "рассказчик": "male",
    "диктор": "male",
    "сильверэш": "male",
    "silverash": "male",
    "сереброкрыл": "male",
    "млынар": "male",
    "mlynar": "male",
    "młynar": "male",
    "патриот": "male",
    "patriot": "male",
    "логос": "male",
    "logos": "male",
    "хёдерер": "male",
    "хедерер": "male",
    "hoederer": "male",
    "höderer": "male",
    "фауст": "male",
    "faust": "male",
    "мефисто": "male",
    "mephisto": "male",
    "ульпиан": "male",
    "ulpianus": "male",
    "федерико": "male",
    "federico": "male",
    "экзекутор": "male",
    "executor": "male",
    "чунъюэ": "male",
    "chongyue": "male",
    "вэй": "male",
    "wei": "male",
    "яньу": "male",
    "яньву": "male",
    "yenwu": "male",
    "wei yenwu": "male",
    "маунтин": "male",
    "mountain": "male",
    "торнс": "male",
    "thorns": "male",
    "эйс": "male",
    "ace": "male",
    "скаут": "male",
    "scout": "male",
    "люмен": "male",
    "lumen": "male",
    "флеймбрингер": "male",
    "flamebringer": "male",
    "хеллагур": "male",
    "hellagur": "male",
    "ли": "male",
    "lee": "male",
    "эбенхольц": "male",
    "ebenholz": "male",
    "гнозис": "male",
    "gnosis": "male",
    "фантом": "male",
    "phantom": "male",
    "пассажир": "male",
    "passenger": "male",
    "стэйнлесс": "male",
    "stainless": "male",
    "манфред": "male",
    "manfred": "male",
    "терасис": "male",
    "theresis": "male",
    "кощей": "male",
    "koschei": "male",
    "сент-кармен": "male",
    "кармен": "male",
    "carmen": "male",
    "миднайт": "male",
    "midnight": "male",
    "нуар корн": "male",
    "noir corne": "male",
    "ансел": "male",
    "ansel": "male",
    "элизиум": "male",
    "elysium": "male",
    "мизуки": "male",
    "mizuki": "male",
    "зоо": "male",
    "зуо ле": "male",
    "zuo le": "male",
    "алекс": "male",
    "alex": "male",
    "череполом": "male",
    "skullshatterer": "male",
    # Женские персонажи и роли
    "амия": "female",
    "amiya": "female",
    "кальцит": "female",
    "kal'tsit": "female",
    "kaltsit": "female",
    "чэнь": "female",
    "чень": "female",
    "чен": "female",
    "ch'en": "female",
    "chen": "female",
    "хошигума": "female",
    "хосигума": "female",
    "hoshiguma": "female",
    "эксусия": "female",
    "эксюсия": "female",
    "эксузи": "female",
    "exusiai": "female",
    "техас": "female",
    "texas": "female",
    "лаппланд": "female",
    "lappland": "female",
    "скади": "female",
    "skadi": "female",
    "суртур": "female",
    "суртр": "female",
    "surtr": "female",
    "нирл": "female",
    "ниарл": "female",
    "nearl": "female",
    "блемишайн": "female",
    "blemishine": "female",
    "мудрок": "female",
    "мадрок": "female",
    "mudrock": "female",
    "сария": "female",
    "saria": "female",
    "сайленс": "female",
    "silence": "female",
    "ифрита": "female",
    "ifrit": "female",
    "птилопсис": "female",
    "ptilopsis": "female",
    "анджелина": "female",
    "angelina": "female",
    "сузуран": "female",
    "судзуран": "female",
    "suzuran": "female",
    "багпайп": "female",
    "bagpipe": "female",
    "сага": "female",
    "saga": "female",
    "хорн": "female",
    "horn": "female",
    "инес": "female",
    "ines": "female",
    "гладиа": "female",
    "глейдия": "female",
    "gladiia": "female",
    "спектер": "female",
    "specter": "female",
    "пристесс": "female",
    "priestess": "female",
    "жрица": "female",
    "вишадель": "female",
    "вишадел": "female",
    "wiš'adel": "female",
    "wis'adel": "female",
    "w": "female",
    "ви": "female",
    "терезия": "female",
    "тереза": "female",
    "theresa": "female",
    "талула": "female",
    "таллула": "female",
    "talulah": "female",
    "фростнова": "female",
    "frostnova": "female",
    "варфарин": "female",
    "warfarin": "female",
    "кложур": "female",
    "closure": "female",
    "росмонтис": "female",
    "rosmontis": "female",
    "блейз": "female",
    "blaze": "female",
    "шварц": "female",
    "schwarz": "female",
    "цейлон": "female",
    "ceylon": "female",
    "мостима": "female",
    "mostima": "female",
    "эйяфьялла": "female",
    "eyjafjalla": "female",
    "аскалон": "female",
    "ascalon": "female",
    "виртуоза": "female",
    "virtuosa": "female",
    "артурия": "female",
    "arturia": "female",
    "позёмка": "female",
    "поземка": "female",
    "pozëmka": "female",
    "pozemka": "female",
    "муэльсис": "female",
    "muelsyse": "female",
    "краунслеер": "female",
    "кроунслеер": "female",
    "crownslayer": "female",
    "индиго": "female",
    "indigo": "female",
    "лин": "female",
    "линь": "female",
    "ling": "female",
    "нянь": "female",
    "nian": "female",
    "даск": "female",
    "dusk": "female",
    "шу": "female",
    "shu": "female",
    "си": "female",
    "xi": "female",
    "ауткаст": "female",
    "outcast": "female",
    "зима": "female",
    "zima": "female",
    "истина": "female",
    "istina": "female",
    "роса": "female",
    "rosa": "female",
    "сваейр": "female",
    "свайр": "female",
    "swire": "female",
    "сидж": "female",
    "siege": "female",
    "шайнинг": "female",
    "shining": "female",
    "найтингейл": "female",
    "nightingale": "female",
    "алина": "female",
    "alina": "female",
    "гертруда": "female",
    "gertrude": "female",
    "вивианна": "female",
    "viviana": "female",
    "дегенбрехер": "female",
    "degenbrecher": "female",
    "праманикс": "female",
    "pramanix": "female",
    "клиффхарт": "female",
    "cliffheart": "female",
    "рид": "female",
    "reed": "female",
    "голдэнглоу": "female",
    "goldenglow": "female",
    "терапия": "female",
    "миша": "female",
    "misha": "female",
    "франка": "female",
    "franka": "female",
    "лискарм": "female",
    "liskarm": "female",
    "джессика": "female",
    "jessica": "female",
    "доберман": "female",
    "доберманн": "female",
    "dobermann": "female",
    "кроос": "female",
    "kroos": "female",
    "фэнг": "female",
    "fang": "female",
    "бигл": "female",
    "beagle": "female",
    "хибискус": "female",
    "hibiscus": "female",
    "лава": "female",
    "lava": "female",
    "проджект ред": "female",
    "red": "female",
}


def _normalize_speaker_name(name: str) -> str:
    cleaned = name.strip().strip("\"'«»[]():;—–- ").replace("’", "'").replace("‘", "'").replace("`", "'")
    return re.sub(r"\s+", " ", cleaned).lower()


def match_character_name(
    name: str,
    *,
    fuzzy: bool = True,
    min_fuzzy_ratio: float = 0.82,
) -> tuple[str, Gender] | None:
    """Возвращает (нормализованное_имя, пол) для известного персонажа/роли, либо None."""
    norm = _normalize_speaker_name(name)
    if not norm:
        return None
    if norm in CHARACTER_GENDERS:
        return norm, CHARACTER_GENDERS[norm]

    base = _BRACKET_TAIL_RE.sub("", norm).strip()
    if base and base in CHARACTER_GENDERS:
        return base, CHARACTER_GENDERS[base]

    head = _TAIL_SPLIT_RE.split(base or norm, maxsplit=1)[0].strip()
    if head and head in CHARACTER_GENDERS:
        return head, CHARACTER_GENDERS[head]

    candidate = head or base or norm
    first_token = candidate.split(" ", 1)[0]
    if first_token in _GENERIC_NPC_ROLES:
        return first_token, _GENERIC_NPC_ROLES[first_token]

    if fuzzy and len(candidate) >= 5 and len(candidate.split()) <= 2:
        matches: list[tuple[float, str, Gender]] = []
        for key, gender in CHARACTER_GENDERS.items():
            if len(key) < 5 or abs(len(key) - len(candidate)) > 2:
                continue
            ratio = SequenceMatcher(None, candidate, key).ratio()
            if ratio >= min_fuzzy_ratio:
                matches.append((ratio, key, gender))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            best_ratio, best_key, best_gender = matches[0]
            near_genders = {g for r, _, g in matches if r >= best_ratio - 0.03}
            if len(near_genders) == 1:
                return best_key, best_gender
    return None


def get_character_gender(name: str, *, fuzzy: bool = True) -> Gender | None:
    """Возвращает 'male' или 'female' для известного персонажа/роли, либо None."""
    matched = match_character_name(name, fuzzy=fuzzy)
    return matched[1] if matched is not None else None


def all_known_character_names() -> set[str]:
    """Возвращает множество всех известных имён персонажей и ролей в нижнем регистре."""
    return set(CHARACTER_GENDERS.keys())
