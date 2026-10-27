#!/usr/bin/env python3
# 26.10.2026, вкладка 180b: проверка черновиков (MTP / подбор по повторам) в службе MiniMax :8000.
#   python3 gen_spec.py <тема> <окно spec_t> [токенов=512] [--force] [--t 0.9] [--save имя] [--cmp имя] [--dbg 0..3]
# Окно 0 = без черновиков.  --save кладёт текст ответа в /root/spec_out/<имя>.txt, --cmp сравнивает с сохранённым
# (при том же зерне и тех же логитах текст обязан совпасть токен в токен).  Из журнала движка берутся строки request
# и drafts этого запроса.
import json
import os
import re
import sys
import time
import urllib.request

KOD = '''import json
import os
from datetime import datetime


class Inventory:
    def __init__(self, path):
        self.path = path
        self.items = {}
        if os.path.exists(path):
            self.load()

    def load(self):
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.items = {k: v for k, v in data.items()}

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.items, f, ensure_ascii=False, indent=2)

    def add(self, name, qty, price):
        if name in self.items:
            self.items[name]["qty"] += qty
            self.items[name]["price"] = price
        else:
            self.items[name] = {"qty": qty, "price": price, "added": datetime.now().isoformat()}
        self.save()

    def remove(self, name, qty):
        if name not in self.items:
            raise KeyError(name)
        if self.items[name]["qty"] < qty:
            raise ValueError("not enough " + name)
        self.items[name]["qty"] -= qty
        if self.items[name]["qty"] == 0:
            del self.items[name]
        self.save()

    def total_value(self):
        return sum(v["qty"] * v["price"] for v in self.items.values())

    def report(self):
        lines = []
        for name, v in sorted(self.items.items()):
            lines.append(f"{name}: {v['qty']} x {v['price']:.2f} = {v['qty'] * v['price']:.2f}")
        lines.append(f"total: {self.total_value():.2f}")
        return "\\n".join(lines)


def main():
    inv = Inventory("inventory.json")
    inv.add("apple", 10, 0.5)
    inv.add("pear", 5, 0.7)
    inv.remove("apple", 3)
    print(inv.report())


if __name__ == "__main__":
    main()
'''

TEMY = {
    "code_py": "Напиши на Python асинхронный загрузчик страниц на aiohttp с ограничением числа одновременных запросов, "
               "повторами при ошибках и сохранением результатов в SQLite. Объясни код по частям, по-русски.",
    "chat_ru": "Привет! Посоветуй, как спланировать поездку на неделю по Золотому кольцу России осенью: маршрут по дням, "
               "что посмотреть, где поесть, на чём ехать. Пиши живо, по-русски.",
    "tech_en": "Explain how a modern SSD works: NAND cells, the flash translation layer, wear levelling, garbage collection, "
               "TRIM and why write amplification matters. Be detailed and technical.",
    "edit_py": "Добавь в этот код аннотации типов и короткий docstring к каждому методу и функции. Больше ничего не меняй. "
               "Выведи весь код целиком одним блоком, без пояснений.\n\n```python\n" + KOD + "```",
}

a = sys.argv[1:]
tema, spec_t = a[0], int(a[1])
n = int(a[2]) if len(a) > 2 and a[2].isdigit() else 512
force = "--force" in a
src = int(a[a.index("--src") + 1]) if "--src" in a else 0   # 0: DSpark, если загружен; 1: подбор по повторам
temp = float(a[a.index("--t") + 1]) if "--t" in a else 0.9
save = a[a.index("--save") + 1] if "--save" in a else None
cmp = a[a.index("--cmp") + 1] if "--cmp" in a else None
dbg = int(a[a.index("--dbg") + 1]) if "--dbg" in a else 0   # 1: без очереди на слой вперёд, 2: блоки экспертов по 64 строки
re_ = a[a.index("--re") + 1] if "--re" in a else "low"   # 27.10: рассуждение; none = ключа нет (как у запросов Вадима)
body ={"model": "x", "max_tokens": n, "temperature": temp, "top_p": 0.95, "top_k": 20, "seed": 7,
        "messages": [{"role": "user", "content": TEMY[tema]}],
        "dacan_tune": {"spec_t": spec_t, "spec_force": 1 if force else 0, "spec_src": src, "dbg": dbg}}
if re_ != "none":
    body["reasoning_effort"] = re_
log = "/q/m31_engine.log"
pos = os.path.getsize(log)
t0 = time.time()
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                             headers={"Content-Type": "application/json"})
d = json.load(urllib.request.urlopen(req, timeout=3600))
wall = time.time() - t0
time.sleep(1)
with open(log, "rb") as f:
    f.seek(pos)
    tail = f.read().decode("utf-8", "replace")
m = d["choices"][0]["message"]
txt = (m.get("reasoning_content") or "") + "\n=====\n" + (m.get("content") or "")
r = re.findall(r"request: prompt (\d+) \(kept (\d+)\) in ([\d.]+) s, (\d+) generated in ([\d.]+) s", tail)
dr = re.findall(r"drafts \(.*", tail) + re.findall(r"DSpark: .*", tail)
if r:
    g, gs = int(r[-1][3]), float(r[-1][4])
    print("%s окно %d%s: %d токенов за %.1f с = %.2f т/с (запрос целиком %.1f с)" % (
        tema, spec_t, " принуд." if force else "", g, gs, g / max(gs, 1e-9), wall))
else:
    print("%s: строки request нет; всё за %.1f с" % (tema, wall))
for x in dr:
    print("  " + x[:900])
os.makedirs("/root/spec_out", exist_ok=True)
if save:
    open("/root/spec_out/%s.txt" % save, "w", encoding="utf-8").write(txt)
    print("  сохранён /root/spec_out/%s.txt (%d знаков)" % (save, len(txt)))
if cmp:
    old = open("/root/spec_out/%s.txt" % cmp, encoding="utf-8").read()
    if old == txt:
        print("  ТЕКСТ СОВПАЛ с %s (%d знаков)" % (cmp, len(txt)))
    else:
        i = next((k for k in range(min(len(old), len(txt))) if old[k] != txt[k]), min(len(old), len(txt)))
        print("  ТЕКСТ РАЗОШЁЛСЯ с %s на знаке %d из %d/%d: было %r, стало %r" % (
            cmp, i, len(old), len(txt), old[max(0, i - 40):i + 40], txt[max(0, i - 40):i + 40]))
