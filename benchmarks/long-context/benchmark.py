"""Time DACAN on actual tokenized chat requests. Python 3.9+ and its standard library."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from code_cases import long_python_instruction, python_prompt, verify_long_python, verify_python
from document_cases import build_document, verify_document
from telemetry import Telemetry, lookup_native


CASES = {"python": (None, 2048), "98k": (98000, 2048), "462k": (462000, 512),
         "500k": (500000, 100000), "1m": (1000000, 3072)}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def request(base, route, body=None, timeout=180):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = Request(base + route, data=data, headers={"Content-Type": "application/json"})
    try:
        return urlopen(req, timeout=timeout)
    except HTTPError as exc:
        detail = exc.read(600).decode("utf-8", "replace")
        raise RuntimeError(f"{route} returned HTTP {exc.code}: {detail}") from exc


def get_json(base, route, body=None):
    # Only reads and token counts come through this helper. Generation is submitted once.
    for attempt in range(3):
        try:
            with request(base, route, body) as resp:
                return json.load(resp)
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def idle(base, seconds):
    deadline = time.monotonic() + seconds
    while True:
        metrics = get_json(base, "/metrics")
        if metrics["live"].get("state") == "idle" and metrics["live"].get("queued") == 0:
            return metrics
        if time.monotonic() >= deadline:
            raise RuntimeError("The inference slot is busy. No request was submitted.")
        time.sleep(5)


def make_body(model, content, limit):
    return {"model": model, "messages": [{"role": "user", "content": content}],
            "thinking": {"type": "disabled"}, "temperature": 0, "max_tokens": limit, "stream": True}


def count(base, model, text, limit):
    return get_json(base, "/v1/messages/count_tokens", make_body(model, text, limit))["input_tokens"]


def fit_document(base, model, case, seed, limit):
    target = CASES[case][0]
    # Trust the tokenizer of the serving model; the initial sample only estimates rows.
    rows = 256
    header = f"Archive run {seed} / {case}.\n"
    tail = "\n" + long_python_instruction() if case == "500k" else ""
    for _ in range(9):
        doc, expected = build_document(case, rows, seed)
        content = header + doc + tail
        n = count(base, model, content, limit)
        diff = target - n
        if 0 <= diff <= 800:
            break
        estimate = max(1, round((target - 250) * rows / n))
        if estimate == rows:
            estimate = max(1, rows + (1 if diff > 800 else -1))
        rows = estimate
    else:
        raise ValueError(f"Could not size the document to {target} tokens; last count {n}.")
    pad = diff
    for _ in range(8):
        fitted = header + (" oak" * pad) + doc + tail
        seen = count(base, model, fitted, limit)
        if seen == target:
            return fitted, expected, seen, rows, pad
        pad += target - seen
        if not 0 <= pad <= 1600:
            break
    raise ValueError(f"Exact token count failed: requested {target}, observed {seen}.")


def stream_answer(base, body, outdir, timeout):
    start = time.monotonic()
    usage, reason, first, stop, msg_id, initial = {}, None, None, False, None, None
    with (outdir / "answer.txt").open("w", encoding="utf-8") as output:
        with request(base, "/v1/messages", body, timeout) as resp:
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                event = json.loads(line[5:])
                kind = event.get("type")
                if kind == "error":
                    raise RuntimeError(f"Server stream error: {event.get('error')}")
                if kind == "message_start":
                    msg_id = event["message"].get("id")
                    initial = event["message"]["usage"]["input_tokens"]
                elif kind == "content_block_delta":
                    delta = event["delta"]
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        if first is None:
                            first = time.monotonic() - start
                        output.write(delta["text"])
                        output.flush()
                elif kind == "message_delta":
                    usage.update(event.get("usage", {}))
                    reason = event.get("delta", {}).get("stop_reason") or reason
                elif kind == "message_stop":
                    stop = True
                    break
    if not stop or not reason or initial is None or not isinstance(usage.get("output_tokens"), int):
        raise RuntimeError("Incomplete stream: missing final usage, stop reason, or message_stop.")
    return {"id": msg_id, "rendered_prompt_tokens": initial, "usage": usage,
            "finish": reason, "client_ttft_s": first, "client_wall_s": time.monotonic() - start}


def run_case(args, case):
    base = args.base_url.rstrip("/")
    out = args.output / case
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise FileExistsError(f"{out} already contains a result. Choose another --output.")
    if (out / "submitted.json").exists():
        raise FileExistsError(f"{out} has a submitted request. Check its status before retrying.")
    ready = idle(base, args.wait_idle)
    engine = ready["engine"]
    model = args.model or engine["model"]
    if engine["model"] != model:
        raise ValueError(f"Expected {model}; loaded model is {engine['model']}.")
    target, limit = CASES[case]
    if case == "500k":
        limit = args.long_output
    seed = args.seed + ":" + case
    if case == "python":
        text = f"Run {seed}.\n" + python_prompt()
        expected, rows, pad = {}, None, 0
        actual = count(base, model, text, limit)
    else:
        text, expected, actual, rows, pad = fit_document(base, model, case, seed, limit)
    context = int(engine["max_context"])
    if actual + limit + 8 > context:
        raise ValueError(f"Input {actual} + output {limit} + 8 exceeds context {context}.")
    ready = idle(base, args.wait_idle)
    observed_engine = ready["engine"]
    if (observed_engine.get("model"), observed_engine.get("version"), observed_engine.get("max_context")) != (
            model, engine.get("version"), engine.get("max_context")):
        raise RuntimeError("Model, version or context changed during preparation.")
    before = {r.get("time") for r in ready.get("requests", [])}
    body = make_body(model, text, limit)
    info = {"case": case, "model": model, "engine_version": engine.get("version"), "seed": seed,
            "expected": expected, "target_prompt_tokens": target, "counted_prompt_tokens": actual,
            "requested_max_output": limit, "max_context": context, "rows": rows, "pad_words": pad,
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(), "submitted_at": utcnow()}
    # Exclusive marker prevents submitting the same long generation twice from concurrent clients.
    with (out / "submitted.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    tracker = Telemetry(base, out, actual, interval=args.sample_every)
    tracker.start()
    try:
        streamed = stream_answer(base, body, out, args.read_timeout)
    finally:
        tracker.stop()
    save(out / "stream.json", streamed)
    generated = streamed["usage"]["output_tokens"]
    answer = (out / "answer.txt").read_text(encoding="utf-8")
    if case == "500k":
        header = answer.partition("```")[0]
        quality = {"retrieval": verify_document(header, expected), "python": verify_long_python(answer)}
    elif case == "python":
        quality = verify_python(answer, docker_image=args.docker_image)
    else:
        quality = verify_document(answer, expected)
    native = lookup_native(base, before, actual, generated)
    uncached = streamed["usage"].get("input_tokens")
    cached = streamed["usage"].get("cache_read_input_tokens")
    check = (streamed["rendered_prompt_tokens"] == actual and uncached is not None
             and cached is not None and uncached + cached == actual)
    result = dict(info, response=streamed, native=native, verification=quality, token_count_verified=check,
                  completed_at=utcnow(), output_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                  telemetry=tracker.summary())
    save(out / "result.json", result)
    print(json.dumps({"case": case, "prompt_tokens": actual, "cached": cached, "output_tokens": generated,
                      "finish": streamed["finish"], "metrics": native, "verified_count": check},
                     ensure_ascii=False), flush=True)
    if not check:
        raise ValueError("The count endpoint, stream usage and admission count disagree.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="DACAN HTTP root, e.g. http://localhost:8000")
    parser.add_argument("--model", help="Require this exact loaded model")
    parser.add_argument("--cases", nargs="+", choices=list(CASES),
                        default=["python", "500k", "98k", "462k", "1m"])
    parser.add_argument("--output", type=Path, required=True, help="New results directory for this series")
    parser.add_argument("--seed", default=secrets.token_hex(12), help="Saved in the receipt; use a fresh seed for cold runs")
    parser.add_argument("--long-output", type=int, default=100000, help="Maximum output tokens for the 500k request")
    parser.add_argument("--read-timeout", type=int, default=7200, help="Maximum socket silence, seconds")
    parser.add_argument("--wait-idle", type=int, default=300, help="Wait for an idle inference slot before each request")
    parser.add_argument("--sample-every", type=int, default=10, help="Slot telemetry interval, seconds")
    parser.add_argument("--docker-image", help="Optional preinstalled local image to run short Python checks in isolation")
    args = parser.parse_args()
    if not 1 <= args.long_output <= 100000 or min(args.read_timeout, args.sample_every) < 1:
        parser.error("--long-output must be 1..100000; timeouts and sample intervals must be positive")
    for case in args.cases:
        try:
            run_case(args, case)
        except Exception as exc:
            directory = args.output / case
            directory.mkdir(parents=True, exist_ok=True)
            save(directory / "error.json", {"time": utcnow(), "type": type(exc).__name__, "detail": str(exc)})
            raise


if __name__ == "__main__":
    main()
