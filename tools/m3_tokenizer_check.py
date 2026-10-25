"""tools/m3_tokenizer_check.py - DACAN (25.10.2026): dacan_tokenizer against Hugging Face `tokenizers` for MiniMax-M3.

The folder from tools/gguf_tokenizer_dir.py (pre.txt = minimax-m3) and the model's own tokenizer.json encode the same
strings - English, Russian, code, numbers, emoji, combining marks, whitespace runs, and the chat template's own
rendering with its control tokens - and every id list must be equal, as must the round trip decode(encode(s)) == s.

    python3 tools/m3_tokenizer_check.py <tokenizer folder> <tokenizer.json>
"""
from __future__ import annotations

import json
import pathlib
import sys
import unicodedata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dacan_tokenizer as ST  # noqa: E402
from tokenizers import Tokenizer as HF  # noqa: E402

CASES = [
    "The capital of France is Paris.",
    "Столица Франции — Париж. Ёжик в тумане, 2026 год!",
    "def f(x):\n    return x**2  # квадрат\n\n\n\tprint(f(12345678))",
    "   leading spaces and trailing   ",
    "Numbers: 1 12 123 1234 12345 3.14159 -42 1e10",
    "Emoji 😀🚀 and CJK 中文字符 and mixed AbC dEF",
    "Combining: é ä (NFD forms) and é ä (NFC)",
    "can't won't I'm you'll they'd WE'RE",
    "URL https://example.com/path?a=1&b=2 and path/to/file.txt\r\nWindows line",
    "tabs\tand\nnewlines\n\n\nand  double  spaces",
    "<tool_call> literal text </mm:think> inside a message",
    "JSON {\"key\": [1, 2, {\"x\": null}], \"ok\": true}",
]


def main() -> int:
    folder, tj = pathlib.Path(sys.argv[1]), sys.argv[2]
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    pre = (folder / "pre.txt").read_text(encoding="utf-8").strip()
    ours = ST.Tokenizer(tokens, (folder / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((folder / "token_type.json").read_text()), pre=pre)
    hf = HF.from_file(tj)
    tpl = (folder / "chat_template.jinja")
    cases = list(CASES)
    if tpl.exists():   # the template's rendering: its control tokens and layout, as the server tokenizes a prompt
        import jinja2
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the capital of France? Answer with one word."},
                {"role": "assistant", "content": "Paris"},
                {"role": "user", "content": "А Германии?"}]
        cases.append(env.from_string(tpl.read_text(encoding="utf-8")).render(messages=msgs, add_generation_prompt=True))
    bad = 0
    for s in cases:
        special = s is cases[-1] and tpl.exists()
        a = ours.encode(s, parse_special=special)
        # message text: control tokens (special in tokenizer.json, CONTROL in the GGUF) are plain text, as in
        # llama.cpp and dacan_tokenizer without parse_special; a rendered prompt: they are tokens
        hf.encode_special_tokens = not special
        b = hf.encode(s, add_special_tokens=False).ids
        # the round trip gives the NORMALIZED text: an NFD input comes back NFC, in `tokenizers` as here
        rt = ours.decode(a) == (unicodedata.normalize("NFC", s) if pre in ST.PRE_NFC else s)
        ok = a == b and rt
        bad += not ok
        print("%s %4d токенов%s  %r" % ("ок " if ok else "РАЗНО", len(a), "" if rt else " (обратно не тот текст)", s[:60]))
        if a != b:
            k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            print("      наш %s\n      HF  %s" % (a[max(0, k - 3):k + 5], b[max(0, k - 3):k + 5]))
    print("== %s: %d из %d строк расходятся" % ("ГОТОВО-ТОКЕНИЗАТОР" if not bad else "СТОП", bad, len(cases)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
