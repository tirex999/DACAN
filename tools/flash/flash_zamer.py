#!/usr/bin/env python3
# 27.10.2026, вкладка 180b: Flash 3.8 на едином движке dacan_odin - обычные запросы (без dacan_tune), 512 т, t 0.9 зерно 7:
# разговор по-русски и код; скорость из журнала службы (done: N tok in S s (X tok/s))
import json, subprocess, time, urllib.request
TEMY = {
    "chat_ru": "Привет! Посоветуй, как спланировать поездку на неделю по Золотому кольцу России осенью: маршрут по дням, что посмотреть, где поесть, на чём ехать. Пиши живо, по-русски.",
    "code_py": "Напиши на Python асинхронный загрузчик страниц на aiohttp с ограничением числа одновременных запросов, повторами при ошибках и сохранением результатов в SQLite. Объясни код по частям, по-русски.",
}
for tema in ("chat_ru", "chat_ru", "code_py", "code_py"):
    body = {"model": "x", "max_tokens": 512, "temperature": 0.9, "top_p": 0.95, "top_k": 20, "seed": 7,
            "reasoning_effort": "low", "messages": [{"role": "user", "content": TEMY[tema]}]}
    t0 = time.time()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    time.sleep(1)
    j = subprocess.run("journalctl -u dacan --since '-3 min' --no-pager | grep -E 'done:' | tail -1", shell=True, capture_output=True, text=True).stdout.strip()
    print("%s: %s | всего %.1f с" % (tema, j[j.find("done:"):][:90], time.time() - t0), flush=True)
