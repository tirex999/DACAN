"""Send one of the published cold chat requests to an existing DACAN server."""
import argparse
import ast
import hashlib
import json
import re
import urllib.request
from pathlib import Path

REVISION = "a0dcdec39061a557e286e6c612c0373c29bc20ca"
REAL_HASHES = {
    "README.ru.md": "7f426560c99656f83666365c45cb0fa0f4bc4171144e8922dcdfd1ca2d4668d7",
    "hardware-profiles.json": "939995e0f6be005c0352850addd6706b922a2439ed8068ea6f4a7b08600dbcce",
    "engine-comparison.json": "eef0cf4aacdf3b15b39e72a94f4368edf8eae645369b599adf1b5923795e000d",
    "expert-residency.json": "181e966d445f1c553f84564ca794ddbc007e9be4ee1a53bb078562294e5b7fbb",
    "reproduce.py": "38fda9d9340212d5c517839d3af71501eb43a56e90bffe72028e5cb0858c6777"
}
CRLF_INPUTS = {"expert-residency.json","engine-comparison.json"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def fixtures(directory):
    source={}
    for name, expected in REAL_HASHES.items():
        if directory is None:
            url = f"https://raw.githubusercontent.com/tirex999/DACAN/{REVISION}/benchmarks/mixed-gpu/{name}"
            with urllib.request.urlopen(url,timeout=30) as response:
                raw=response.read()
        else:
            raw=(directory/name).read_bytes()
        text=raw.decode("utf-8").replace("\r\n","\n")
        if name in CRLF_INPUTS:
            text=text.replace("\n","\r\n")
        if sha(text.encode())!=expected:
            raise ValueError("Unexpected fixture checksum: "+name)
        source[name]={"text":text}
    return source


def messages(directory):
    source=fixtures(directory)
    py_task = """Подготовь пригодную для репозитория утилиту bench_report.py и тесты unittest.
Утилита должна читать приложенный настоящий hardware-profiles.json, разбирать штатный Python, Python без рассуждений и документ, сопоставлять их по профилям GPU и вести учёт попаданий в кеш. Изучи существующий reproduce.py. Покажи, как подключить утилиту к его результатам. Нужны CSV и Markdown, раздельные префилл и декод, явные единицы, сохранение неполных записей, проверка счётчиков, обработка ошибок и тесты на реальные поля и пограничные случаи. Используй стандартную библиотеку Python 3. Дай законченный модуль с публичными функциями load_report и main и отдельный файл тестов. Оформи оба файла в отдельных блоках Python, затем приведи команды запуска. Закончи, когда задача выполнена."""
    doc_task = """Подготовь развёрнутый инженерный отчёт для владельца смешанного GPU-стенда. Используй приложенную техническую документацию DACAN и первичные журналы измерений. Объясни на конкретных замерах выбор платы и раскладку слоёв и экспертов для программирования, работы с длинным документом и нескольких вариантов состава стенда. Сопоставь длительности, скорости и использование памяти, отметь условия, повторное чтение, сопоставимость режимов и ограничения данных. Покажи, какие выводы можно проверить из какого файла. Укажи, каких данных не хватает для решения о покупке. Приложи применимый к этому стенду план проверки рекомендаций. В конце дай машинно-читаемое приложение одним блоком JSON с ключами pair и six. Для каждой группы укажи expert_slots, document_prefill и document_decode по основному опубликованному профилю (ток/с, один десятичный знак). Закончи, когда отчёт готов."""
    cases = {}
    for key, task, files in [
        ("python", py_task, ["reproduce.py", "hardware-profiles.json"]),
        ("document", doc_task, ["README.ru.md", "hardware-profiles.json", "engine-comparison.json", "expert-residency.json"])]:
        sources = "\n\n".join(f"===== {name} =====\n{source[name]['text']}" for name in files)
        role = "Ты разработчик инструментов измерения производительности." if key == "python" else "Ты инженер, проверяющий показатели инференса."
        cases[key] = [{"role": "system", "content": role + " Используй содержимое приложенных файлов как исходные данные."},
                      {"role": "user", "content": task + "\n\n" + sources}]
    return cases


def check_answer(case, content):
    if case == "python":
        blocks = re.findall(r"```(?:python|py)[ \t]*\r?\n(.*?)```", content, re.S|re.I)
        trees = []
        for block in blocks:
            try:
                trees.append(ast.parse(block))
            except SyntaxError:
                pass
        functions = [{n.name for n in t.body if isinstance(n, ast.FunctionDef)} for t in trees]
        tests = any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for t in trees for n in ast.walk(t))
        return {"parsed_python_blocks":len(trees), "has_tests":tests,
                "static_checks_passed":len(trees)>=2 and any({"load_report","main"} <= f for f in functions) and tests}
    expected = {"pair": (22742, 5703.3, 118.7), "six": (24576, 4653.6, 132.5)}
    for block in reversed(re.findall(r"```json[ \t]*\r?\n(.*?)```", content, re.S|re.I)):
        try:
            obj = json.loads(block)
            checked = {k: all(abs(float(obj[k][j])-v) <= (0 if j=="expert_slots" else .050001)
                    for j,v in zip(("expert_slots","document_prefill","document_decode"),vs)) for k,vs in expected.items()}
            return {"numbers_match":checked,"numeric_checks_passed":all(checked.values())}
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return {"numeric_checks_passed":False,"numbers_match":{}}


def continuation_fixture():
    path = Path(__file__).resolve().with_name("python-continuation-input.json")
    fixture = json.loads(path.read_text(encoding="utf-8"))
    for field in ("module", "assistant_prefix"):
        if sha(fixture[field].encode()) != fixture[field + "_sha256"]:
            raise ValueError("Unexpected continuation fixture checksum: " + field)
    return fixture


def continuation_messages(directory, fixture):
    hardware = fixtures(directory)["hardware-profiles.json"]["text"]
    result = []
    for original in fixture["messages_template"]:
        content = original["content"].replace(fixture["module_placeholder"], fixture["module"])
        content = content.replace(fixture["hardware_placeholder"], hardware)
        result.append({"role": original["role"], "content": content})
    return result


def continuation_checks(answer):
    fixture = continuation_fixture()
    source = fixture["assistant_prefix"].split("\n", 1)[1] + answer.split(chr(96) * 3, 1)[0]
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"parsed": False, "test_methods": 0, "static_checks_passed": False}
    methods = [method for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
               for method in cls.body if isinstance(method, ast.FunctionDef) and method.name.startswith("test_")]
    return {"parsed": True, "test_methods": len(methods),
            "static_checks_passed": len(methods) >= 4 and "unittest.main(" in source}


def run_endpoint(url, model, case, prompt):
    payload={"model":model,"messages":prompt,"stream":True,"max_tokens":32768,
             "temperature":0,"top_k":1,"seed":7,"dacan_checkpoint":False,
             "chat_template_kwargs":{"enable_thinking":False}}
    call=urllib.request.Request(url.rstrip("/")+"/v1/chat/completions",
            data=encoded(payload),headers={"Content-Type":"application/json"})
    parts=[]
    usage={}
    timings={}
    finish=None
    ended=False
    with urllib.request.urlopen(call,timeout=1800) as stream:
        for raw in stream:
            line=raw.decode().strip()
            if not line.startswith("data:"):
                continue
            event=line[5:].strip()
            if event=="[DONE]":
                ended=True
                break
            data=json.loads(event)
            if "error" in data:
                raise RuntimeError(str(data["error"]))
            for choice in data.get("choices",[]):
                content=choice.get("delta",{}).get("content")
                if content:
                    parts.append(content)
                finish=choice.get("finish_reason") or finish
            usage=data.get("usage") or usage
            timings=data.get("timings") or timings
    if not ended or not usage or not timings or not finish:
        raise RuntimeError("Request ended without complete counters")
    answer="".join(parts)
    return {"finish_reason":finish,"usage":usage,"timings":timings,
            "visible_output_sha256":sha(answer.encode()),"answer_checks":continuation_checks(answer) if case=="continuation" else check_answer(case,answer)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=["python","document","continuation"],default="python")
    parser.add_argument("--fixture-dir",type=Path,help="directory containing the five files from the pinned revision")
    parser.add_argument("--url",help="base URL of the server, for example http://127.0.0.1:8080")
    parser.add_argument("--model",default="qwen3.8-flash-next-dacan-nvfp4-q8")
    parser.add_argument("--prefix-template",type=Path,help="print a tokenizer template with the fixed continuation prefix")
    args=parser.parse_args()
    if args.prefix_template:
        fixture=continuation_fixture()
        body=args.prefix_template.read_text(encoding="utf-8")
        print(body+"\n{%- if add_generation_prompt %}{{- "+json.dumps(fixture["assistant_prefix"])+" }}{%- endif %}",end="")
        return
    prompt=(continuation_messages(args.fixture_dir,continuation_fixture()) if args.case=="continuation" else messages(args.fixture_dir)[args.case])
    result={"case":args.case,"messages_sha256":sha(encoded(prompt)),"maximum_output_tokens":32768}
    if args.url:
        result.update(run_endpoint(args.url,args.model,args.case,prompt))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
