"""Observed batch clocks when an early consumer close hands native completion to a background releaser."""
def partial_native_counters(last):
    result = dict(last, native_counters_partial=True)
    for name in ("hits", "lookups", "offloaded", "drafts_offered", "drafts_accepted", "ram_blobs", "file_blobs", "file_mb"):
        result.pop(name, None)
    return result

def request_means(states, now):
    """Sum whole-request rates of active clients, including their read/wait time, using each client's own clock."""
    active = [s for s in states if s.get("busy")]
    return {"generated_total": sum(s.get("generated") or 0 for s in active),
            "max_tokens_total": sum(s.get("max_tokens") or 0 for s in active),
            "output_tok_s_mean": round(sum((s.get("generated") or 0) /
                max(0.001, now - (s.get("request_started") or s.get("started") or now)) for s in active), 2),
            "reading_count": sum(not bool(s.get("first_token")) for s in active),
            "decoding_count": sum(bool(s.get("first_token")) for s in active)}

def complete_observed(last, emitted, first_at, last_at):
    if not isinstance(last, dict) or not emitted or first_at is None or last_at is None:
        return last
    pending = last.get("batch_completion_pending", False)
    rotated = bool(last.get("slot_rotations"))
    if not pending and not rotated and int(last.get("generated") or 0) >= emitted:
        return last
    # The first token is timed by the admission's native GEN1. Subsequent elapsed time includes scheduling
    # pauses and backpressure, and is explicitly labelled rather than presented as a GPU kernel clock.
    admission_ms = float(last.get("decode_ms") or 0) if pending and not rotated else 0.0
    duration = max(0.0, last_at - first_at) * 1000 + max(0.0, admission_ms)
    result = dict(last, generated=emitted, decode_ms=duration, timing_source="observed_batch",
                  native_counters_partial=True)
    result.pop("batch_completion_pending", None)
    return partial_native_counters(result)
