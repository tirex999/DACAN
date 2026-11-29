"""Python generation tasks and independent, non-executing local checks."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import uuid


def python_prompt() -> str:
    return """Для архивного читального зала нужен небольшой модуль на Python 3.
В сутках время задаётся целыми минутами. Полуоткрытый интервал (a, b) занимает
минуты от a включительно до b исключительно. Реализуй две чистые функции.

merge_intervals(intervals) принимает итерируемый объект пар целых чисел,
возвращает новый список пар, отсортированный по началу, объединяет перекрытия
и соприкасающиеся интервалы. Пустые интервалы пропускай. Для любого a > b
поднимай ValueError. Например [(4, 7), (1, 4), (6, 8), (9, 9)] даёт [(1, 8)].

free_windows(busy, start, end, min_length=1) возвращает свободные промежутки
внутри [start, end) длиной хотя бы min_length, в хронологическом порядке.
Занятость может выходить за границы, повторяться или идти в любом порядке.
При start > end, min_length < 1 или перевёрнутом занятом интервале подними
ValueError. Пример: busy=[(0, 3), (7, 9)], start=2, end=12, min_length=3
даёт [(3, 7), (9, 12)]. Не изменяй входные коллекции. Поддержи генераторы.

Дай один законченный модуль в блоке ```python. Используй только встроенные
типы, без импортов, аннотируй контракт краткими docstring. Включи функцию
test_examples() с явными assert для обычного дня, пустой и полной занятости,
касания границ, фильтра длины и обработки ошибок. Запускай эти тесты в блоке
if __name__ == "__main__". Ориентир для всего ответа — 600–1500 токенов."""


_FIXTURES = 32768
_ROW = re.compile(r"\s*\(\s*(\d{1,9})\s*,\s*(\d{1,9})\s*,\s*(\d{1,9})\s*,\s*(\d{1,9})\s*,?\s*\),\s*")
_TABLE = re.compile(r"^CASES\s*=\s*\(\s*$", re.MULTILINE)
_FENCE = re.compile(r"^`{3}(?:python|py)?[ \t]*$", re.MULTILINE | re.IGNORECASE)


def long_python_instruction() -> str:
    return f"""После поиска по архивным документам дай ответ из двух частей.
Сначала запиши каждую найденную пару отдельной строкой REQ-… = REG-…,
в порядке запроса и вне блока кода. Затем дай один блок ```python с полным
модулем проверки адресов хранения. Не используй идентификаторы заявок внутри модуля.

В архиве том содержит 24 дела, полка содержит 12 томов. Номер дела index,
полка, том на полке и место в томе нумеруются с единицы. Функция
archive_slot(index) возвращает кортеж (полка, том, место). Например, адрес
дела 24 — (1, 1, 24), 25 — (1, 2, 1), 289 — (2, 1, 1).

Сразу после функции запиши каталог контрольных адресов самостоятельной
верхнеуровневой таблицей. Первая строка таблицы строго CASES = (
Затем перечисли все {_FIXTURES} различных записей, по одной строке
    (index, полка, том, место),
с четырьмя десятичными числовыми литералами на строку. Записи должны идти
без пропусков по index от 1 до {_FIXTURES}. Сверка с напечатанным бумажным
каталогом требует явных проверяемых адресов. Не сокращай каталог циклами,
компрехеншенами, формулами, многоточиями или повторением одного примера.
После последней записи закрой таблицу отдельной строкой с одной скобкой ).
Заверши модуль функцией test_archive_slots(), которая проверяет число записей
и для каждой записи сравнивает archive_slot(index) с тройкой её адреса.
Если ответ достигнет технической границы, продолжай последовательность до
этой границы. Сохрани уже перечисленные записи. Закончи естественно, когда
все записи и тест готовы."""


def _extract(answer: str, *, long: bool):
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    answer = answer.replace("\r\n", "\n")
    fences = list(_FENCE.finditer(answer))
    if not fences:
        return answer.strip(), False, None if not long else "missing Python fence"
    opening = fences[0]
    if len(fences) > 2 or (not long and answer[:opening.start()].strip()):
        return "", False, "expected one Python module"
    if len(fences) == 1:
        return answer[opening.end():].strip("\n"), False, "unclosed Python fence"
    closing = fences[1]
    if closing.group().strip() != "```" or answer[closing.end():].strip():
        return "", False, "unexpected text at end of Python block"
    return answer[opening.end():closing.start()].strip("\n"), True, None


def _parse(source: str):
    if not source.strip():
        return None, "empty Python module"
    try:
        tree = ast.parse(source)
        compile(tree, "<answer>", "exec")
        return tree, None
    except (SyntaxError, ValueError, OverflowError, RecursionError) as exc:
        return None, f"{type(exc).__name__} at line {getattr(exc, 'lineno', None)}"


def _functions(tree: ast.Module):
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


# This program is always run inside the explicitly supplied container.
_DOCKER_CHECK = '''
import builtins
allowed = ("abs", "all", "any", "bool", "dict", "enumerate", "Exception", "filter",
           "float", "int", "isinstance", "iter", "len", "list", "map", "max", "min",
           "next", "object", "range", "reversed", "set", "sorted", "str", "sum",
           "tuple", "TypeError", "ValueError", "zip", "AssertionError")
scope = {"__name__": "submitted_module",
         "__builtins__": {name: getattr(builtins, name) for name in allowed}}
exec(compile(SOURCE, "<submission>", "exec"), scope)
merge = scope["merge_intervals"]
free = scope["free_windows"]
scope["test_examples"]()
busy = [(7, 12), (-5, 0), (4, 7), (1, 3), (4, 4), (7, 12)]
original = busy[:]
assert merge(busy) == [(-5, 0), (1, 3), (4, 12)] and busy == original
assert merge(iter([])) == [] and merge(iter([(7, 7), (-3, -1)])) == [(-3, -1)]
assert free(iter(busy), -2, 15, 2) == [(12, 15)]
assert free([], 7, 7) == [] and free([], 2, 7, 5) == [(2, 7)]
assert free([(-1, 22)], 0, 20) == [] and free([(3, 5)], 1, 9, 3) == [(5, 9)]
assert free([(-20, -5), (12, 15)], 0, 8) == [(0, 8)]
assert free([(3, 3), (5, 5)], 1, 6) == [(1, 6)]
for fn, args in [(merge, ([(8, 1)],)), (free, ([(70, 51)], 1, 5)),
                 (free, ([], 7, 3)), (free, ([], 2, 12, 0))]:
    try:
        fn(*args)
    except ValueError:
        continue
    raise AssertionError("invalid interval accepted")
for seed in range(32):
    rows = [((i * 5 + seed) % 18 - 5, (i * 5 + seed) % 18 - 5 + (i + seed) % 5) for i in range(9)]
    occupied = {m for a, b in rows for m in range(a, b)}
    def runs(minutes):
        result = []
        for m in sorted(minutes):
            if result and result[-1][1] == m:
                result[-1] = (result[-1][0], m + 1)
            else:
                result.append((m, m + 1))
        return result
    assert merge(iter(rows)) == runs(occupied)
    limit = 1 + seed % 4
    assert free(iter(rows), -2, 14, limit) == [
        (a, b) for a, b in runs(set(range(-2, 14)) - occupied) if b - a >= limit]
raise SystemExit(42)
'''


def _check_in_docker(source: str, image: str):
    if not isinstance(image, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:@-]{0,254}", image):
        return None, "invalid Docker image reference"
    docker = shutil.which("docker")
    if not docker:
        return None, "Docker CLI unavailable"
    try:
        probe = subprocess.run([docker, "image", "inspect", "--format", "{{if .Config.Volumes}}yes{{else}}no{{end}}", image],
                               capture_output=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return None, "unable to inspect local Docker image"
    if probe.returncode != 0:
        return None, "local Docker image unavailable"
    if probe.stdout.strip() != b"no":
        return None, "image defines volumes"
    name = "dacan-codecheck-" + uuid.uuid4().hex
    command = [docker, "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
               "--cpus", "1", "--memory", "128m", "--memory-swap", "128m", "--pids-limit", "24",
               "--log-driver", "none", "--name", name, "--interactive", "--entrypoint", "python3",
               image, "-I", "-B", "-"]
    try:
        # Discard model-controlled stdout/stderr; a distinct exit status marks completion of the checks.
        run = subprocess.run(command, input=("SOURCE = " + repr(source) + "\n" + _DOCKER_CHECK).encode(),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run([docker, "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        return None, "Docker check timed out"
    except OSError:
        return None, "Docker execution unavailable"
    if run.returncode in (125, 126, 127):
        return None, f"Docker or container Python unavailable (exit {run.returncode})"
    if run.returncode != 42:
        return False, f"functional check failed (exit {run.returncode})"
    return True, None


def verify_python(answer: str, docker_image: str | None = None) -> dict:
    """Parse locally; run functional assertions only when an installed Docker image was requested."""
    result = {"mode": "docker" if docker_image else "syntax-only", "ok": False, "syntax_ok": False,
              "complete": False, "functional_ok": None, "errors": []}
    if len(answer) > 100_000:
        result["errors"].append("short module exceeds size limit")
        return result
    source, _, format_error = _extract(answer, long=False)
    tree, syntax_error = _parse(source)
    result["syntax_ok"] = tree is not None
    errors = result["errors"]
    errors.extend(e for e in (format_error, syntax_error) if e)
    if tree is None:
        return result
    funcs = _functions(tree)
    for key in ("merge_intervals", "free_windows", "test_examples"):
        if key not in funcs:
            errors.append(f"missing function {key}")
    if "test_examples" in funcs and not any(isinstance(s, ast.Assert) for s in ast.walk(funcs["test_examples"])):
        errors.append("test_examples contains no assertions")
    if errors:
        return result
    result["complete"] = True
    if docker_image:
        if any(isinstance(n, (ast.Import, ast.ImportFrom)) or
               (isinstance(n, ast.Attribute) and n.attr.startswith("__")) or
               (isinstance(n, ast.Name) and n.id.startswith("__") and n.id != "__name__")
               for n in ast.walk(tree)):
            errors.append("functional checker requires the requested standalone pure Python module")
            return result
        result["functional_ok"], failure = _check_in_docker(source, docker_image)
        if failure:
            errors.append(failure)
    result["ok"] = not errors
    return result


def _address(index: int):
    shelf, within_shelf = divmod(index - 1, 12 * 24)
    volume, place = divmod(within_shelf, 24)
    return shelf + 1, volume + 1, place + 1


def verify_long_python(answer: str) -> dict:
    """Score completed literal rows even if the response stops in the middle of the next row."""
    result = {"mode": "static-fixtures", "ok": False, "syntax_ok": False, "complete": False,
              "records": 0, "unique_records": 0, "last_index": None, "expected_records": _FIXTURES,
              "prefix_records": 0, "prefix_ok": False, "errors": []}
    errors = result["errors"]
    if len(answer) > 12_000_000:
        errors.append("module exceeds size limit")
        return result
    source, closed, format_error = _extract(answer, long=True)
    if format_error:
        errors.append(format_error)
    table = _TABLE.search(source)
    if not table:
        errors.append("missing literal CASES table")
        return result
    header, header_error = _parse(source[:table.start()])
    if header is None or "archive_slot" not in _functions(header):
        errors.append(header_error or "missing archive_slot before CASES")
        return result
    seen = set()
    rows = source[table.end():].splitlines()
    table_closed = False
    invalid = None
    for line_number, line in enumerate(rows):
        if not line.strip():
            continue
        if line.strip() == ")":
            table_closed = True
            break
        row = _ROW.fullmatch(line)
        if not row:
            if not closed and line_number == len(rows) - 1:
                break
            invalid = invalid or "nonliteral or malformed row in CASES"
            break
        index, shelf, volume, place = map(int, row.groups())
        seen.add(index)
        result["records"] += 1
        result["last_index"] = index
        if index != result["records"] or (shelf, volume, place) != _address(index):
            invalid = invalid or f"wrong index or address at row {result['records']}"
        if invalid is None:
            result["prefix_records"] += 1
    if invalid:
        errors.append(invalid)
    result["unique_records"] = len(seen)
    result["prefix_ok"] = bool(seen) and not invalid
    if not table_closed or result["records"] != _FIXTURES:
        errors.append(f"catalogue contains {result['records']} of {_FIXTURES} rows")
    tree, syntax_error = _parse(source)
    result["syntax_ok"] = tree is not None
    if syntax_error:
        errors.append(syntax_error)
    if tree is not None:
        assignments = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                       and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CASES"]
        if len(assignments) != 1 or not isinstance(assignments[0].value, ast.Tuple):
            errors.append("CASES must be a single module-level tuple")
        test = _functions(tree).get("test_archive_slots")
        if test is None or not all((any(isinstance(n, ast.For) for n in ast.walk(test)),
                                    any(isinstance(n, ast.Assert) for n in ast.walk(test)),
                                    any(isinstance(n, ast.Name) and n.id == "CASES" for n in ast.walk(test)),
                                    any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                                        and n.func.id == "archive_slot" for n in ast.walk(test)))):
            errors.append("missing fixture loop and assertions in test_archive_slots")
    result["complete"] = result["ok"] = closed and not errors
    return result
