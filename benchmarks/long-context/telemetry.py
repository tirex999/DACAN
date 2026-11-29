"""Read-only DACAN request telemetry. Persist only whitelisted anonymous measurements."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import Counter
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


_ACTIVE = {"reading", "decoding", "generating"}
_COUNTERS = ("prompt_total", "prompt_read", "generated", "elapsed_s", "reused", "max_tokens")
_HISTORY = (
    "time", "duration_s", "prompt_tokens", "prompt_total", "prompt_read", "reused",
    "output_tokens", "engine_generated", "request_wall_s", "output_tok_s", "first_token_s",
    "prompt_ms", "decode_ms", "decode_tok_s", "slot_rotations", "drafts_offered", "drafts_accepted",
    "generation_tok_s_mean", "generation_elapsed_s", "generation_measured_tokens",
)
_NETWORK_ERRORS = (OSError, ValueError, HTTPException, URLError)
_BLOCK = 10_000


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _total(row):
    value = row.get("prompt_total")
    return value if _number(value) else row.get("prompt_tokens")


def _get(base_url, suffix, timeout=2):
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    request = Request(root + suffix, headers={"Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _matching(base_url, metrics, prompt_tokens):
    live = metrics.get("live")
    if not isinstance(live, dict):
        return [], "unavailable"
    slots = live.get("slots")
    if isinstance(slots, list) and slots:
        candidates = [s for s in slots if isinstance(s, dict) and s.get("state") in _ACTIVE]
        return [s for s in candidates if _total(s) == prompt_tokens], "slot"
    current = live.get("current_request")
    if isinstance(current, dict) and current.get("state") in _ACTIVE:
        if (live.get("running") or 0) > 1 or (live.get("reader_count") or 0) > 1:
            return [], "ambiguous"
        return ([current] if _total(current) == prompt_tokens else []), "current_request"
    if live.get("state") not in _ACTIVE or _total(live) != prompt_tokens:
        return [], "no_match"
    # Earlier solo wrappers publish server scalars. Attribute those only when /slots
    # independently confirms exactly one active slot with this prompt length.
    fallback = _get(base_url, "/slots")
    if not isinstance(fallback, list):
        return [], "unavailable"
    active = [s for s in fallback if isinstance(s, dict) and s.get("is_processing") is True]
    if len(active) != 1:
        return [], "ambiguous" if active else "no_match"
    if active[0].get("n_prompt_tokens") != prompt_tokens:
        return [], "no_match"
    return [{**live, "slot": active[0].get("id")}], "confirmed_solo"


def lookup_native(base_url, before_times, prompt_tokens, output_tokens):
    """Return the unique exact new history entry's counters, or None within six seconds."""
    if before_times is None or not all(_number(n) for n in (prompt_tokens, output_tokens)):
        return None
    previous = {n for n in before_times if _number(n)}
    # The default /metrics response retains only 12 entries. A requests=all read
    # may expose older, previously invisible requests with the same token counts.
    latest_before = max(previous, default=-1)
    deadline = time.monotonic() + 6
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            data = _get(base_url, "/metrics?requests=all", timeout=min(2, remaining))
            history = data.get("requests", []) if isinstance(data, dict) else []
            if not isinstance(history, list):
                history = []
            matched = [
                r for r in history if isinstance(r, dict) and _number(r.get("time"))
                and r["time"] > latest_before and _total(r) == prompt_tokens
                and r.get("output_tokens") == output_tokens
            ]
            if len(matched) > 1:
                return None
            if matched:
                row = matched[0]
                safe = {k: row[k] for k in _HISTORY if _number(row.get(k))}
                if isinstance(row.get("native_counters_partial"), bool):
                    safe["native_counters_partial"] = row["native_counters_partial"]
                if row.get("finish") in {"stop", "length", "cancelled", "canceled", "error", "tool_calls"}:
                    safe["finish"] = row["finish"]
                if row.get("timing_source") in {"native", "wall", "estimated", "partial"}:
                    safe["timing_source"] = row["timing_source"]
                if row.get("generation_timing_source") == "observed_token_ids":
                    safe["generation_timing_source"] = "observed_token_ids"
                return safe
        except _NETWORK_ERRORS:
            pass
        time.sleep(min(.3, max(0, deadline - time.monotonic())))
    return None


class Telemetry:
    def __init__(self, base_url, outdir: Path, prompt_tokens: int, interval=10):
        if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be a positive integer")
        if not _number(interval) or interval <= 0:
            raise ValueError("interval must be positive")
        self.base_url = base_url
        self.prompt_tokens = prompt_tokens
        self.interval = interval
        self.path = Path(outdir) / f"telemetry-{prompt_tokens}-{os.getpid()}-{time.time_ns()}.jsonl"
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._samples = []
        self._baseline = set()
        self._baseline_unfenced = False
        self._identity = None
        self._lost_unfenced = False
        self._last_elapsed = None
        self._io_error = None

    def _sample(self, phase):
        start = time.monotonic()
        row = {"phase": phase}
        try:
            metrics = _get(self.base_url, "/metrics")
            candidates, source = _matching(self.base_url, metrics, self.prompt_tokens) if isinstance(metrics, dict) else ([], "unavailable")
            if phase == "before":
                for c in candidates:
                    fence = c.get("request_started")
                    if _number(fence):
                        self._baseline.add(fence)
                    else:
                        self._baseline_unfenced = True
                self._baseline_unfenced |= source in {"ambiguous", "unavailable"}
                status = "baseline"
            elif len(candidates) > 1 or source == "ambiguous":
                status = "ambiguous"
            elif not candidates:
                status = "unavailable" if source == "unavailable" else "no_match"
                if status == "no_match":
                    self._baseline_unfenced = False
            else:
                candidate = candidates[0]
                fence = candidate.get("request_started")
                fence = fence if _number(fence) else None
                slot = candidate.get("slot")
                slot = slot if _number(slot) else None
                current = (slot, fence)
                elapsed = candidate.get("elapsed_s")
                if fence in self._baseline or self._baseline_unfenced:
                    status = "preexisting"
                elif self._identity is not None and self._identity != current:
                    status = "different_request"
                elif fence is None and (self._lost_unfenced or
                      (_number(elapsed) and self._last_elapsed is not None and elapsed < self._last_elapsed)):
                    status = "identity_lost"
                else:
                    self._identity = current
                    self._last_elapsed = elapsed if _number(elapsed) else None
                    status = "matched"
                    row.update(source=source, state=candidate["state"], prompt_total=self.prompt_tokens)
                    if slot is not None:
                        row["slot"] = slot
                    row.update({k: candidate[k] for k in _COUNTERS if _number(candidate.get(k))})
        except _NETWORK_ERRORS as exc:
            status = "unavailable"
            if phase == "before":
                self._baseline_unfenced = True
            if isinstance(exc, HTTPError):
                row["http_status"] = exc.code
        if status != "matched" and self._identity is not None and self._identity[1] is None:
            self._lost_unfenced = True
        end = time.monotonic()
        row.update(status=status, monotonic_s=(start + end) / 2, poll_duration_s=end - start)
        with self._lock:
            self._samples.append(row)
            try:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
            except OSError as exc:
                self._io_error = type(exc).__name__

    def start(self):
        if self._thread is not None:
            raise RuntimeError("Telemetry instance already started")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=False)
        self._sample("before")
        self._thread = threading.Thread(target=self._run, daemon=True, name="dacan-telemetry")
        self._thread.start()
        return self

    def _run(self):
        next_sample = time.monotonic() + self.interval
        while not self._event.wait(max(0, next_sample - time.monotonic())):
            self._sample("during")
            next_sample = max(next_sample + self.interval, time.monotonic() + min(.05, self.interval))

    def stop(self):
        if self._thread is not None and not self._event.is_set():
            self._event.set()
            self._thread.join()
            self._sample("after")

    def summary(self):
        with self._lock:
            samples = list(self._samples)
        result = _summarize(samples, self.interval)
        result.update(samples_path=str(self.path), sample_count=len(samples),
                      status_counts=dict(Counter(s["status"] for s in samples)), write_error=self._io_error)
        return result


def _window(a, b, key):
    elapsed = b["monotonic_s"] - a["monotonic_s"]
    count = b[key] - a[key]
    return {"start_tokens": a[key], "end_tokens": b[key], "delta_tokens": count,
            "start_monotonic_s": a["monotonic_s"], "end_monotonic_s": b["monotonic_s"],
            "elapsed_s": elapsed, "tokens_per_s": count / elapsed}


def _summarize(samples, interval):
    intervals, blocks, skipped = [], [], set()
    runs, run = [], []
    previous = None
    for sample in samples:
        active = sample["status"] == "matched"
        decoding = active and sample["state"] in {"generating", "decoding"} and _number(sample.get("generated"))
        adjacent = (active and previous is not None and previous["status"] == "matched"
                    and 0 < sample["monotonic_s"] - previous["monotonic_s"] <= 2.5 * interval)
        interval_key = None
        if adjacent:
            if decoding and previous["state"] in {"generating", "decoding"}:
                interval_key = "generated"
            elif previous["state"] == sample["state"] == "reading":
                interval_key = "prompt_read"
        valid = (interval_key is not None and _number(previous.get(interval_key))
                 and _number(sample.get(interval_key)) and sample[interval_key] >= previous[interval_key])
        if valid:
            intervals.append({"counter": interval_key, **_window(previous, sample, interval_key)})
        if not (valid and interval_key == "generated"):
            if run:
                runs.append(run)
            run = []
        if decoding:
            run.append(sample)
        previous = sample
    if run:
        runs.append(run)
    last_end = 0
    missing_ranges = []
    for run in runs:
        anchor = run[0]
        first = anchor["generated"]
        if first > last_end:
            missing_ranges.append({"start_tokens": last_end, "end_tokens": first})
            skipped.update(range((last_end // _BLOCK + 1)*_BLOCK, first+1, _BLOCK))
        for current in run[1:]:
            target = (anchor["generated"] // _BLOCK + 1) * _BLOCK
            if current["generated"] >= target:
                # A single actual interval may straddle several milestones. Never divide
                # it into synthetic blocks or assign the same observed rate to each one.
                covered = list(range(target, current["generated"] + 1, _BLOCK))
                skipped.update(covered[:-1])
                blocks.append({**_window(anchor, current, "generated"), "kind": "observed_boundary",
                               "crossed_boundaries": covered})
                anchor = current
        if run[-1] is not anchor:
            blocks.append({**_window(anchor, run[-1], "generated"), "kind": "observed_tail",
                           "crossed_boundaries": []})
        last_end = run[-1]["generated"]
    return {"intervals": intervals, "output_blocks": blocks, "block_target_tokens": _BLOCK,
            "unobserved_ranges": missing_ranges, "unresolved_boundaries": sorted(skipped),
            "last_observed_generated": last_end if runs else None, "tail_coverage": "unknown"}
