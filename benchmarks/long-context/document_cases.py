"""Deterministic Russian document retrieval and multi-hop benchmark, standard library only."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, defaultdict
from datetime import date, timedelta


_CASES = {
    "98k": "98k", "98000": "98k", "98304": "98k",
    "462k": "462k", "462000": "462k",
    "500k": "500k", "500000": "500k",
    "1m": "1m", "1000k": "1m", "1000000": "1m", "1048576": "1m",
}
_TARGETS = {"98k": 32, "462k": 7, "500k": 7, "1m": 64}
_MASK = (1 << 32) - 1
_DEPOTS = (
    "Восточное", "Лесное", "Северное", "Нагорное", "Речное", "Озёрное",
    "Центральное", "Приморское", "Полевое", "Южное", "Заречное", "Степное",
)
_MATERIALS = (
    "полевые дневники", "листы промеров", "карты водосборов", "планы пристаней",
    "альбомы негативов", "учётные карточки", "копии чертежей", "журналы рейсов",
    "инвентарные описи", "схемы маршрутов", "переплётные образцы", "кальки фасадов",
)
_ACTIONS = (
    "укрепили уголки папки", "сверили пагинацию с описью", "заменили прокладочную бумагу",
    "проверили состояние корешка", "сняли временную обёртку", "сохранили старую нумерацию",
    "вложили лист контроля влажности", "пересчитали приложения", "уточнили подпись на обложке",
)
_MOTIVES = (
    "для сезонной сверки", "после планового осмотра", "по запросу читального зала",
    "после замены стеллажей", "для составления каталога", "по итогам экспедиции",
)
_REQUEST = r"REQ-[0-9A-F]{4}-[0-9A-F]{4}"
_CODE = r"REG-[0-9A-F]{4}-[0-9A-F]{4}"
_PAIR = re.compile(rf"({_REQUEST})\s*(?:=|:|->|→|\|)\s*({_CODE})", re.ASCII)
_REQUEST_RE = re.compile(_REQUEST, re.ASCII)
_BASE_DATE = date(2024, 1, 15)


def _permutation(value, salt):
    """Bijective 32-bit permutation; each ID in a field is unique."""
    value = (value + salt) & _MASK
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & _MASK
    value = ((value ^ (value >> 15)) * 0x846CA68B) & _MASK
    return value ^ (value >> 16)


def _identifier(field, serial, salts):
    digits = f"{_permutation(serial, salts[field]):08X}"
    return f"{field}-{digits[:4]}-{digits[4:]}"


def _ordered_records(count, targets, rng):
    """Place one target in the middle of each equal-depth band, with independent order per ledger."""
    anchors = [(2 * i + 1) * count // (2 * targets) for i in range(targets)]
    sought = list(range(targets))
    other = list(range(targets, count))
    rng.shuffle(sought)
    rng.shuffle(other)
    by_position = dict(zip(anchors, sought))
    remaining = iter(other)
    return [by_position[p] if p in by_position else next(remaining) for p in range(count)]


def build_document(case, rows, seed):
    """Return (complete prompt, {request_id: registration_code}).

    rows is the number of ledger entries, floored at seven for 462k/500k,
    96 for 98k and 192 for 1m. Changing rows preserves the target pairs.
    The caller controls the token count with the serving model's tokenizer.
    """
    case_key = str(case).strip().lower().replace("_", "")
    if case_key not in _CASES:
        raise ValueError(f"unknown document case: {case!r}")
    if not isinstance(rows, int) or isinstance(rows, bool) or not 0 <= rows <= _MASK:
        raise ValueError("rows must be a nonnegative 32-bit integer")
    if not isinstance(seed, (int, str)) or isinstance(seed, bool):
        raise TypeError("seed must be an integer or a string")
    case_key = _CASES[case_key]
    direct = case_key in {"462k", "500k"}
    targets = _TARGETS[case_key]
    sections = 1 if direct else 3
    rows = max(rows, sections * targets)
    key = hashlib.blake2s(f"dacan-doc-v1/{case_key}/{seed}".encode()).digest()
    salts = {
        field: int.from_bytes(hashlib.blake2s(field.encode(), key=key, digest_size=4).digest(), "big")
        for field in ("REQ", "WAY", "ACT", "REG")
    }
    order_rng = random.Random(int.from_bytes(key[:16], "big"))
    prose_rng = random.Random(int.from_bytes(key[16:], "big"))
    target_order = list(range(targets))
    order_rng.shuffle(target_order)
    expected = {_identifier("REQ", i, salts): _identifier("REG", i, salts) for i in target_order}
    lines = [
        "Межрайонный архив картографических экспедиций. Сводная книга движения фондов.",
        "Годовая сверка объединяет записи хранилищ и переплётных мастерских. "
        "Однотипные дела могут содержать одинаковые материалы. Учёт ведётся по идентификаторам.",
    ]
    if direct:
        headings = ["Книга закрытых заявок"]
    else:
        headings = ["Книга заявок и выданных накладных", "Журнал доставки и подписанных актов",
                    "Книга регистрации принятых актов"]
        lines.append("Цепочка учёта проходит от заявки через накладную и подписанный акт к коду регистрации.")
    for stage, heading in enumerate(headings):
        lines.extend(("", heading))
        count = rows // sections + (stage < rows % sections)
        order = _ordered_records(count, targets, order_rng)
        # Section offsets preserve chronology without encoding any link between entries.
        offset = stage * ((rows // sections + 31) // 32 + 2)
        for index, serial in enumerate(order):
            day = (_BASE_DATE + timedelta(days=offset + index // 32)).strftime("%d.%m.%Y")
            depot = prose_rng.choice(_DEPOTS)
            material = prose_rng.choice(_MATERIALS)
            action = prose_rng.choice(_ACTIONS)
            motive = prose_rng.choice(_MOTIVES)
            volume = prose_rng.randint(2, 27)
            shelf = prose_rng.randint(11, 94)
            request = _identifier("REQ", serial, salts)
            way = _identifier("WAY", serial, salts)
            act = _identifier("ACT", serial, salts)
            code = _identifier("REG", serial, salts)
            if direct:
                variants = (
                    f"Хранилище «{depot}» закрыло заявку {request} {motive}. Подборка «{material}», "
                    f"том {volume}, возвращена на полку {shelf}. Сотрудники {action}. Код регистрации — {code}.",
                    f"По заявке {request} в хранилище «{depot}» вернули {material}. На приёмке {action}; "
                    f"том {volume} поставили на полку {shelf}. Сверка завершена с кодом {code}.",
                    f"В журнале хранилища «{depot}» появилась запись {code}. Она закрывает заявку {request} "
                    f"на {material}, том {volume}. В мастерской {action}; место хранения — полка {shelf}.",
                )
            elif stage == 0:
                variants = (
                    f"Хранилище «{depot}» открыло заявку {request} {motive}. Для тома {volume} из подборки "
                    f"«{material}» выдана накладная {way}. На время передачи освободили полку {shelf}.",
                    f"Накладную {way} составили по заявке {request}. В хранилище «{depot}» подготовили "
                    f"{material}, том {volume}; перед отправкой {action}.",
                )
            elif stage == 1:
                variants = (
                    f"По накладной {way} в приёмном окне мастерской «{depot}» сверили доставку. "
                    f"Сотрудники {action}. Приёмку зафиксировали актом {act}; экземпляр лежит в папке {shelf}.",
                    f"Акт {act} подписан после разгрузки в мастерской «{depot}». Он относится к накладной "
                    f"{way}. При осмотре {action}, в журнал внесли номер места {shelf}.",
                )
            else:
                variants = (
                    f"Регистратор подразделения «{depot}» сверил акт {act} с подписью получателя. "
                    f"Окончательный код записи — {code}. Копия подшита в том {volume}, раздел {shelf}.",
                    f"Под кодом {code} в реестре подразделения «{depot}» проведён акт {act}. "
                    f"Подлинник помещён в том {volume}. Перед сдачей папки {action}.",
                )
            lines.append(day + ". " + prose_rng.choice(variants))
    lines.extend(("", "Запрос архивиста",
                  "Укажи окончательный код регистрации каждой из перечисленных заявок."
                  if direct else
                  "Для каждой перечисленной заявки найди её накладную, затем подписанный по ней акт, "
                  "затем окончательный код этого акта в книге регистрации.",
                  "Перечень заявок в порядке ответа", ", ".join(expected),
                  "Для каждой заявки выведи отдельную строку в формате ИДЕНТИФИКАТОР = КОД. "
                  "Сохрани все символы и ответь на весь перечень."))
    return "\n".join(lines), expected


def verify_document(answer, expected):
    """Grade unambiguous ID-to-code pairs. A repeated ID receives no credit."""
    if not isinstance(answer, str):
        raise TypeError("answer must be text")
    if not isinstance(expected, dict) or not expected:
        raise ValueError("expected must be a nonempty ID-to-code mapping")
    submitted = defaultdict(list)
    occurrences = Counter()
    malformed = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```") or line == "~~~":
            continue
        line = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line)
        line = line.strip("| ").replace("`", "").replace("**", "")
        ids = _REQUEST_RE.findall(line)
        occurrences.update(ids)
        match = _PAIR.fullmatch(line)
        if match:
            submitted[match[1]].append(match[2])
        else:
            malformed.append(raw_line[:240])
    matched = {k: wanted for k, wanted in expected.items()
               if submitted.get(k) == [wanted] and occurrences[k] == 1}
    missing = [k for k in expected if not occurrences[k]]
    wrong = {k: {"expected": wanted, "submitted": submitted.get(k, [])}
             for k, wanted in expected.items() if occurrences[k] and k not in matched}
    duplicates = {k: n for k, n in occurrences.items() if n > 1}
    unexpected = sorted(set(occurrences).difference(expected))
    passed = len(matched) == len(expected) and not unexpected and not malformed
    return {"score": len(matched) / len(expected), "pass": passed, "passed": passed,
            "correct": len(matched), "total": len(expected), "matched": matched, "missing": missing,
            "wrong": wrong, "duplicates": duplicates, "unexpected": unexpected, "malformed": malformed}
