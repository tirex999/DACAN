#!/usr/bin/env python3
# 26.10.2026, вкладка 180b (Вадим «давай» на внимание на двух картах сразу): длинный промпт ПОСТОЯННЫЙ (исходники
# движка, N знаков, без случайной метки) - чтобы сравнить ответ до и после правки.  Сначала короткий чужой запрос (стоянка
# сбрасывается - длинный читается целиком, послойным путём), потом длинный, жадно (temperature 0), окно черновиков 0.
#   python3 dlinnyy_2610.py <N знаков> <токенов ответа> [--save имя] [--cmp имя] [--dbg N]
# Скорость чтения и генерации - из строки движка «request: prompt N (kept K) in X s, G generated in Y s».
import json
import os
import re
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000"
LOG = "/q/m31_engine.log"
a = sys.argv[1:]
N = int(a[0]) if a else 24000
GEN = int(a[1]) if len(a) > 1 else 48
save = a[a.index("--save") + 1] if "--save" in a else None
cmp = a[a.index("--cmp") + 1] if "--cmp" in a else None
dbg = int(a[a.index("--dbg") + 1]) if "--dbg" in a else 0   # 27.10: ключ dacan_tune dbg длинного запроса (32: K/V с минимума)


def ask(text, n):
    body = {"model": "x", "max_tokens": n, "temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 7, "stream": False,
            "reasoning_effort": "low", "messages": [{"role": "user", "content": text}], "dacan_tune": {"spec_t": 0, "dbg": dbg if n > 2 else 0}}
    pos = os.path.getsize(LOG)
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    time.sleep(1)
    with open(LOG, "rb") as f:
        f.seek(pos)
        tail = f.read().decode("utf-8", "replace")
    m = re.findall(r"request: prompt (\d+) \(kept (\d+)\) in ([\d.]+) s, (\d+) generated in ([\d.]+) s", tail)
    lm = re.findall(r"layer-major run (\d+) at \d+: ([\d.]+) s, (\d+) t/s", tail)
    msg = d["choices"][0]["message"]
    return (msg.get("content") or "") + "|" + (msg.get("reasoning_content") or ""), (m[-1] if m else None), lm


parts, total = [], 0
for root in ("/q/jammy/root/dacan_m3/docs", "/q/jammy/root/dacan_m3/include"):
    for dp, _, fs in sorted(os.walk(root)):
        for fn in sorted(fs):
            if fn.endswith((".md", ".hpp")):
                s = open(os.path.join(dp, fn), encoding="utf-8", errors="replace").read()
                parts.append("// file %s\n%s" % (fn, s))
                total += len(s)
doc = "\n".join(parts)[:N]
ask("Скажи одно слово: привет.", 2)
txt, r, lm = ask("Below are documents of an inference engine. Answer in three sentences: what do they describe?\n\n" + doc, GEN)
if r:
    p, k, ps, g, gs = r
    print("длинный: промпт %s (взято из стоянки %s) за %s с = %.0f т/с; ответ %s т за %s с = %.2f т/с; послойных прогонов %d" % (
        p, k, ps, (int(p) - int(k)) / max(float(ps), 1e-9), g, gs, int(g) / max(float(gs), 1e-9), len(lm)))
print("  ответ: %s" % txt[:300].replace("\n", " "))
if save:
    os.makedirs("/root/spec_out", exist_ok=True)
    open("/root/spec_out/%s.txt" % save, "w", encoding="utf-8").write(txt)
    print("  сохранён /root/spec_out/%s.txt (%d знаков)" % (save, len(txt)))
if cmp:
    old = open("/root/spec_out/%s.txt" % cmp, encoding="utf-8").read()
    if old == txt:
        print("  ОТВЕТ СОВПАЛ с %s (%d знаков)" % (cmp, len(txt)))
    else:
        i = next((j for j in range(min(len(old), len(txt))) if old[j] != txt[j]), min(len(old), len(txt)))
        print("  ОТВЕТ РАЗОШЁЛСЯ с %s на знаке %d из %d/%d" % (cmp, i, len(old), len(txt)))
