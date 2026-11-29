"""Repeat the three cold HTTP workloads used in the mixed GPU profile table."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "long-context"))
from benchmark import count, get_json, make_body, request, stream_answer
from telemetry import lookup_native

LEDGER_SHA256 = "90debe570d0363d3e677426490d2e50c837f3e9e5a8d961176709589b460706e"
MARKER = "QUARTZ-7649-FERN"


def python_messages():
    prompt = "Review the Beta Python functions below. Write a Python test suite covering boundary cases.\n"
    prompt += "".join(
        f"def beta_{i}(value):\n    return (value * {1 + i % 17} + {4 + i % 13}) % 997\n\n"
        for i in range(375)
    )
    return [
        {"role": "system", "content": "You maintain the Beta package. Answer in Python."},
        {"role": "user", "content": prompt},
    ]


def make_ledger():
    vocabulary = (
        "oak river bench lane cloud hill field door sand chair trail stone hand gold light snow "
        "wood bird roof cart ship wall lake train horse book road rain lamp path moon desk sail rose steam bay dock elm farm arch"
    ).split()
    words = random.Random(20261129079317).choices(vocabulary, k=80000)
    text = (
        "Archive 20261129A. The ledger below contains a single calibration record among ordinary words.\n"
        + " ".join(words[:26364]) + "\nCALIBRATION RECORD code=" + MARKER + "\n"
        + " ".join(words[26364:79094]) + " oak" * 128
        + "\nCopy the unique calibration code verbatim on the first line. Then write a detailed 450-word"
          " explanation of how someone could independently check the integrity of a long ledger such as this."
    )
    if hashlib.sha256(text.encode()).hexdigest() != LEDGER_SHA256:
        raise RuntimeError("Ledger input checksum mismatch")
    return text


def retrieval_fixture():
    names = ["Aster", "Birch", "Coral", "Dune", "Elm", "Flint", "Grove"]
    positions = dict(zip((8, 88, 177, 296, 378, 484, 572), names))
    rng = random.Random(7216)
    codes = {k: "R" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8)) for k in names}
    lines = []
    for i in range(590):
        if i in positions:
            name = positions[i]
            lines.append(f"Signed release record for {name}: approval code {codes[name]}.")
        else:
            lines.append("Inventory row %04d. Assembly %s, bin %04d, serial %08d, audited on shift %d."
                         % (i, "ABCDEFGJKLMN"[i % 12], rng.randrange(1900), rng.randrange(99999999), i % 3))
    lines.append("List the seven signed release records for " + ", ".join(names)
                 + ", in that order. Give each name and its exact approval code. Use seven lines.")
    return [
        {"role": "system", "content": "Read the inventory ledger. Only signed release records contain approval codes."},
        {"role": "user", "content": "\n".join(lines)},
    ], codes


def chat(base, model, messages, limit, *, enable_thinking=None):
    body = {"model": model, "messages": messages, "temperature": 0, "top_k": 1, "seed": 7,
            "max_tokens": limit, "stream": False, "dacan_checkpoint": False}
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    with request(base, "/v1/chat/completions", body, timeout=1500) as response:
        return json.load(response)


def visible_python(base, model):
    response = chat(base, model, python_messages(), 128, enable_thinking=False)
    message = response["choices"][0]["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    stats = response["timings"]
    details = response["usage"].get("completion_tokens_details") or {}
    if not content or reasoning or details.get("reasoning_tokens", 0) or stats["cache_n"]:
        raise RuntimeError("Expected cold Python output with thinking disabled")
    code = re.search(r"(?m)^\s*(?:import |from \w+ import |def |class |assert |@\w+)|```python", content)
    return {"timings": stats, "has_python_syntax": bool(code), "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "content": content}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--output", type=Path, required=True, help="New directory for raw answers and counters")
    args = parser.parse_args()
    text = make_ledger()
    base = args.base_url.rstrip("/")
    model = get_json(base, "/v1/models")["data"][0]["id"]
    token_count = count(base, model, text, 384)
    if token_count != 79317:
        raise RuntimeError(f"This model and prompt template yielded {token_count} document tokens; expected 79317")
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"model": model, "document_sha256": LEDGER_SHA256}
    short = chat(base, model, python_messages(), 128)
    result["python"] = short["timings"]
    (args.output / "python.json").write_text(json.dumps(short, ensure_ascii=False), encoding="utf-8")
    visible = visible_python(base, model)
    (args.output / "python-visible.txt").write_text(visible.pop("content"), encoding="utf-8")
    result["python_without_thinking"] = visible
    messages, codes = retrieval_fixture()
    response = chat(base, model, messages, 650)
    answer = response["choices"][0]["message"].get("content") or ""
    checks = {name: bool(re.search(re.escape(name) + r"[^A-Za-z0-9\n]{0,20}" + re.escape(code), answer, re.I))
              for name, code in codes.items()}
    result["retrieval"] = {"timings": response["timings"], "per_record": checks, "hits": sum(checks.values())}
    (args.output / "retrieval.json").write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
    prior = {r.get("time") for r in get_json(base, "/metrics")["requests"]}
    body = make_body(model, text, 384)
    body["dacan_checkpoint"] = False
    stream = stream_answer(base, body, args.output, 1500)
    tokens = stream["usage"]["output_tokens"]
    native = lookup_native(base, prior, token_count, tokens)
    if native is None:
        raise RuntimeError("No unique native timing entry matched this document response")
    first = (args.output / "answer.txt").read_text(encoding="utf-8").splitlines()
    result["document"] = {"native": native, "output_tokens": tokens, "wall_s": stream["client_wall_s"],
                          "prefill_tok_s": native["prompt_read"] * 1000 / native["prompt_ms"],
                          "decode_tok_s": native["decode_tok_s"], "marker": bool(first and MARKER in first[0])}
    raw = json.dumps(result, ensure_ascii=False, indent=2)
    (args.output / "results.json").write_text(raw + "\n", encoding="utf-8")
    print(raw)
    ok = (short["timings"]["prompt_n"] == 10096 and short["timings"]["predicted_n"] == 128
          and short["timings"]["cache_n"] == 0 and response["timings"]["prompt_n"] == 21791
          and response["timings"]["cache_n"] == 0 and all(checks.values())
          and native["reused"] == 0 and native["prompt_read"] == 79317 and tokens == 384 and result["document"]["marker"])
    if not ok:
        raise SystemExit("Workload length, cold-cache or retrieval check failed. See results.json.")


if __name__ == "__main__":
    main()
