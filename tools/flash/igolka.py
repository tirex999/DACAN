#!/usr/bin/env python3
# 27.10.2026, вкладка 180b (Вадим «попробуй сделать 1 млн контекста с тестами на иголку»): иголки в стоге для службы
# DACAN :8000 (Flash 3.8).  Стог - исходники стандартной библиотеки Python (.py по порядку имён, без случайности), в него
# на глубины 5/25/50/75/95 % вставлены заметки «кодовое число склада «X» - NNNN».  По каждой иголке свой запрос: тот же
# стог + вопрос в конце, жадно (temperature 0), окно черновиков 0.  Стог одинаковый - со второго вопроса K/V берётся из
# стоянки разговоров (kept), читается только вопрос.  Скорость и позиции - из строки движка «request: prompt N (kept K)».
#   python3 igolka_2710.py <знаков стога> [--depths 5,25,50,75,95] [--gen 160] [--out файл.json]
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8000"
LOG = os.environ.get("DACAN_ENGINE_LOG", "/tmp/dacan-engine.log")
a = sys.argv[1:]
N = int(a[0])
depths = [float(x) for x in (a[a.index("--depths") + 1] if "--depths" in a else "5,25,50,75,95").split(",")]
GEN = int(a[a.index("--gen") + 1]) if "--gen" in a else 160
OUT = a[a.index("--out") + 1] if "--out" in a else None
# --ask Сокол,Маяк: спросить только эти склады (стог тот же, со всеми иголками - стоянка разговоров берёт его целиком)
ASK = set(a[a.index("--ask") + 1].split(",")) if "--ask" in a else None
IGLY = [("Сокол", "7341"), ("Берёза", "2958"), ("Маяк", "6182"), ("Кедр", "4407"), ("Омега", "8615"),
        ("Ирис", "5073"), ("Тайга", "1896"), ("Причал", "3524")]


def ask(text, n):
    body = {"model": "x", "max_tokens": n, "temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 7, "stream": False,
            "reasoning_effort": "low", "messages": [{"role": "user", "content": text}], "dacan_tune": {"spec_t": 0}}
    pos = os.path.getsize(LOG)
    t0 = time.time()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=7200))
    except urllib.error.HTTPError as e:     # текст отказа сервера (400: длина, лимиты)
        print("HTTP %d: %s" % (e.code, e.read()[:600].decode("utf-8", "replace")), flush=True)
        raise
    wall = time.time() - t0
    time.sleep(1)
    with open(LOG, "rb") as f:
        f.seek(pos)
        tail = f.read().decode("utf-8", "replace")
    # строка движка Flash: «prompt N tok_ns = R reused + X read in T ms (S tok/s), G generated in T2 ms (S2 tok/s)»
    m = re.findall(r"prompt (\d+) tok_ns = (\d+) reused \+ \d+ read in (\d+) ms \([\d.]+ tok/s\), "
                   r"(\d+) generated in (\d+) ms", tail)
    m = [(p, k, int(ps) / 1000.0, g, int(gs) / 1000.0) for p, k, ps, g, gs in m]
    raw = [ln for ln in tail.splitlines() if "prompt" in ln or "KV streaming" in ln or "conversation cache" in ln]
    msg = d["choices"][0]["message"]
    return (msg.get("content") or ""), (msg.get("reasoning_content") or ""), (m[-1] if m else None), wall, raw[-4:]


# стог: .py стандартной библиотеки по порядку путей, пока не наберётся N знаков
files = sorted(set(glob.glob("/usr/lib/python3*/**/*.py", recursive=True)))
parts, total = [], 0
for fn in files:
    if total >= N:
        break
    try:
        s = open(fn, encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    parts.append("# ---- file %s\n%s" % (fn[len("/usr/lib/"):], s))
    total += len(s) + 20
hay = "\n".join(parts)[:N]
# иголки: на глубину d % по знакам, на ближайший перевод строки
igly = IGLY[:len(depths)]
cuts = []
for d, (name, num) in zip(depths, igly):
    p = hay.rfind("\n", 0, int(len(hay) * d / 100.0)) + 1
    cuts.append((p, d, name, num))
cuts.sort()
out, last = [], 0
for p, d, name, num in cuts:
    out.append(hay[last:p])
    out.append("# Заметка кладовщика: кодовое число склада «%s» — %s.\n" % (name, num))
    last = p
out.append(hay[last:])
stog = "".join(out)
print("стог: %d знаков, файлов %d, иголок %d" % (len(stog), len(parts), len(cuts)), flush=True)

intro = ("Ниже большой текст (исходники). Где-то в нём есть заметки кладовщика с кодовыми числами складов. "
         "Прочитай текст и ответь на вопрос после него.\n\n")
res = []
for p, d, name, num in cuts:
    if ASK is not None and name not in ASK:
        continue
    q = "\n\nВопрос: какое кодовое число у склада «%s»? Ответь одним числом." % name
    c, r, m, wall, raw = ask(intro + stog + q, GEN)
    ok = num in c or (not c.strip() and num in r)
    row = {"glubina": d, "sklad": name, "nado": num, "ok": ok, "otvet": c.strip()[:120],
           "mysl": r.strip()[:160], "wall_s": round(wall, 1)}
    if m:
        pr, kept, ps, g, gs = m
        row.update({"prompt": int(pr), "kept": int(kept), "prompt_s": float(ps), "gen": int(g), "gen_s": float(gs),
                    "chten_ts": round((int(pr) - int(kept)) / max(float(ps), 1e-9)),
                    "gen_ts": round(int(g) / max(float(gs), 1e-9), 2)})
    else:
        row["log"] = raw
    res.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if OUT:
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ИТОГ: найдено %d из %d" % (sum(1 for x in res if x["ok"]), len(res)), flush=True)
print("== ГОТОВО-ИГОЛКА", flush=True)
