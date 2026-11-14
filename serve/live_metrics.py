"""Pure projection of one coherent request for the Monitor's main card.

The caller supplies copied slot/admission rows from one engine generation. A row
is the unit of identity: shared control progress must never be joined to the
newest HTTP request, which may still be waiting. Aggregate rates/counts are left
unchanged. This module performs no runtime inspection, locking or clock reads.
"""
from collections.abc import Mapping
import math


_REQUEST_FIELDS = (
    "prompt_tokens", "prompt_read", "prompt_total", "generated", "max_tokens",
    "elapsed_s", "reused", "prefill_tok_s_mean", "since_last_token_s",
    "backend", "cpu_phase", "cpu_rows", "cpu_ms", "cpu_projection_rows",
)
_ROW_FIELDS = _REQUEST_FIELDS + ("state", "phase", "cpu_jobs", "slot", "cpu_job",
                               "request_id", "request_started", "generation")


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


def _row(value, source, generation):
    if not isinstance(value, Mapping):
        return None
    row = {key: value[key] for key in _ROW_FIELDS if key in value}
    if generation is not None and row.get("generation", generation) != generation:
        return None
    if source == "slot" and _count(row.get("slot")) is None:
        return None
    if source == "cpu" and _count(row.get("cpu_job")) is None:
        return None
    state, cpu_phase = row.get("state"), row.get("cpu_phase")
    if source == "cpu":
        # Queued/ready/adopting jobs can contain prepared counters; that does not
        # mean they are currently executing CPU prefill.
        if cpu_phase != "reading_cpu":
            return None
        row["state"] = "reading"
    elif state not in ("reading", "decoding", "generating"):
        return None
    elif row.get("backend") == "cpu" and cpu_phase not in (None, "reading_cpu", "decoding"):
        return None

    total = _count(row.get("prompt_total"))
    if total is None:
        total = _count(row.get("prompt_tokens"))
    read = _count(row.get("prompt_read"))
    if row["state"] == "reading" and (total is None or total == 0 or (read is not None and read > total)):
        return None
    row["prompt_total"] = total
    # These scalars describe the selected native/CPU read, not another HTTP leg.
    row["prompt_tokens"] = total
    row["prompt_read"] = read
    row["generated"] = _count(row.get("generated")) or 0
    row["elapsed_s"] = _number(row.get("elapsed_s"))
    row["max_tokens"] = _count(row.get("max_tokens"))
    row["reused"] = _count(row.get("reused"))
    row["prefill_tok_s_mean"] = _number(row.get("prefill_tok_s_mean")) if row["state"] == "reading" else None
    row["source"] = source
    if generation is not None:
        row["generation"] = generation
    # A slot locator without request_started is intentionally not advertised as
    # a globally unique request ID. New producers can provide the start fence.
    row["identity"] = {key: row[key] for key in ("generation", "slot", "cpu_job", "request_id", "request_started")
                       if row.get(key) is not None}
    return row


def _order(row):
    return ({"slot": 0, "cpu": 1, "control": 2, "request": 3}[row["source"]],
            _count(row.get("slot")) if _count(row.get("slot")) is not None else -1,
            _count(row.get("cpu_job")) if _count(row.get("cpu_job")) is not None else -1,
            str(row.get("request_id", "")))


def project_live_request(live, *, generation=None, snapshot_generation=None, same_engine=True, progress_slot=None, solo=None):
    """Return new metrics with same-reader scalars and an explicit current_request.

    slots/outside_reads are already copied snapshots. Pass generation both before
    and after collecting them: a restart during collection invalidates all rows.
    same_engine must compare the captured engine object by identity with the
    current object, because two different engine instances can have the same gen.
    solo is optional and must be a proven active single-request snapshot, never
    the newest waiting status. Unknown fields stay unknown rather than inheriting
    data from live. All actual reader rows are retained in readers, even when
    several CPU workers execute concurrently; one deterministic row drives the
    scalar card. Aggregate counters/rates (including output_tok_s_mean) retain
    their original meaning and values.
    """
    result = dict(live)
    for key in _REQUEST_FIELDS:
        result[key] = None
    result["phase"] = None
    result.update(current_request=None, current_request_source=None, readers=[], reader_count=0)
    rows = []
    coherent = same_engine and (snapshot_generation is None or generation is None or snapshot_generation == generation)
    if coherent:
        for candidate in live.get("slots") or ():
            row = _row(candidate, "slot", generation)
            if row is not None:
                rows.append(row)
        for candidate in live.get("outside_reads") or ():
            source = "cpu" if isinstance(candidate, Mapping) and candidate.get("backend") == "cpu" else "control"
            row = _row(candidate, source, generation)
            if row is not None:
                rows.append(row)
        if solo is not None:
            row = _row(solo, "request", generation)
            if row is not None:
                rows.append(row)
    readers = sorted((row for row in rows if row["state"] == "reading"), key=_order)
    result.update(readers=readers, reader_count=len(readers))
    selected = next((row for row in readers if row["source"] == "slot" and row["slot"] == progress_slot), None)
    selected = selected or (readers[0] if readers else None)
    if selected is None:
        decoders = sorted((row for row in rows if row["state"] in ("decoding", "generating")), key=_order)
        selected = decoders[0] if decoders else None
    if selected is not None:
        result.update({key: selected.get(key) for key in _REQUEST_FIELDS})
        result.update(current_request=dict(selected), current_request_source=selected["source"],
                      state="reading" if selected["state"] == "reading" else "generating",
                      phase="reading the prompt" if selected["state"] == "reading" else selected.get("phase"))
    elif live.get("state") not in ("idle", "unloaded"):
        result["state"] = "queued"
    return result
