"""Observed real-token generation clocks, separate from full API/request clocks."""
import math

MIN_GENERATION_SPAN_S = 0.25


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def generation_summary(state, now=None, *, final=False):
    """Post-first token count / elapsed since first ID. Live time includes stalls.

    Final time stops at the last observed ID, excluding cleanup. Never interpret
    SSE chunks as tokens or assign elapsed time to the first observed ID/bulk.
    """
    first = _number(state.get("first_token"))
    end = _number(state.get("generation_last_token_at") if final else now)
    count = _number(state.get("generated"))
    first_count = _number(state.get("generation_first_count"))
    elapsed = end - first if first is not None and end is not None and end >= first else None
    measured = count - first_count if count is not None and first_count is not None and count >= first_count >= 0 else None
    valid = elapsed is not None and elapsed >= MIN_GENERATION_SPAN_S and measured is not None and measured > 0
    return {"generation_tok_s_mean": round(measured / elapsed, 2) if valid else None,
            "generation_elapsed_s": round(elapsed, 6) if elapsed is not None else None,
            "generation_measured_tokens": int(measured) if measured is not None else None,
            "generation_timing_source": "observed_token_ids"}


def generation_means(states, now):
    rates = [generation_summary(s, now)["generation_tok_s_mean"] for s in states if s.get("busy")]
    measured = [value for value in rates if value is not None]
    return {"generation_tok_s_mean": round(sum(measured), 2) if measured else None,
            "generation_mean_requests": len(measured)}


def project_generation_rates(live, states, now):
    """Join only the same HTTP request clock; a slot readmission may reset its clock."""
    result = dict(live, **generation_means(states, now))
    by_started = {}
    for state in states:
        started = _number(state.get("request_started"))
        if state.get("busy") and started is not None:
            by_started[started] = state if started not in by_started else None
    for key in ("slots", "outside_reads"):
        if key not in live:
            continue
        result[key] = []
        for row in live[key]:
            state = by_started.get(_number(row.get("request_started"))) if row.get("state") != "idle" else None
            result[key].append(dict(row, **generation_summary(state or {}, now)))
    return result
