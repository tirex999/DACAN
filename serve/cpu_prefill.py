"""Generation-fenced native CPU preparation events. Prompt contents are never kept by this router."""
from dataclasses import dataclass, field
import math
import queue
import threading
import time

from serve.batch_timings import partial_native_counters

CPU_TAGS = frozenset({"CPQUEUED", "CPPROG", "CPREADY", "CPADOPTING", "CPADMITTED", "CPDONE", "CPCACHE"})
_INTEGERS = frozenset({"generation", "prompt", "read", "total", "expert_rows", "projection_rows", "slot", "reused"})
_FLOATS = frozenset({"cpu_ms", "prompt_ms"})


@dataclass
class CpuJobChannel:
    request: int
    generation: int
    prompt_tokens: int
    events: queue.Queue = field(default_factory=queue.Queue)
    state: str = "queued"
    prepared: int = 0
    cpu_ms: float = 0.0
    expert_rows: int = 0
    projection_rows: int = 0
    started: float = field(default_factory=time.time)
    slot: int | None = None
    terminal: bool = False


class CpuJobRouter:
    def __init__(self, generation):
        self.generation = int(generation)
        self.lock = threading.Lock()
        self.jobs = {}
        self.serial = 0
        self.ended = False

    def register(self, prompt_tokens):
        with self.lock:
            if self.ended:
                raise RuntimeError("CPU preparation engine ended")
            if self.serial >= (1 << 63) - 1:
                raise RuntimeError("CPU preparation request counter exhausted")
            self.serial += 1
            channel = CpuJobChannel(self.serial, self.generation, int(prompt_tokens))
            self.jobs[channel.request] = channel
            return channel

    def unregister(self, channel):
        with self.lock:
            if self.jobs.get(channel.request) is channel:
                del self.jobs[channel.request]

    def update(self, channel, **values):
        with self.lock:
            if self.jobs.get(channel.request) is channel:
                for name, value in values.items():
                    setattr(channel, name, value)

    def route(self, line):
        fields = line.split()
        if not fields or fields[0] not in CPU_TAGS:
            return False
        # Recognized stale/unknown CPU events never enter another request's legacy control queue.
        try:
            request = int(fields[1])
            values = dict(part.split("=", 1) for part in fields[2:])
            generation = int(values["generation"])
        except (IndexError, KeyError, TypeError, ValueError):
            return True
        with self.lock:
            channel = self.jobs.get(request)
            if self.ended or channel is None or channel.terminal or generation != self.generation or generation != channel.generation:
                return True
            try:
                for key in values.keys() & _INTEGERS:
                    values[key] = int(values[key])
                    if values[key] < 0 and not (key == "slot" and values[key] == -1 and fields[0] == "CPCACHE"):
                        raise ValueError("negative native CPU counter")
                for key in values.keys() & _FLOATS:
                    values[key] = float(values[key])
                    if not math.isfinite(values[key]) or values[key] < 0:
                        raise ValueError("invalid native CPU duration")
                if "error_hex" in values:
                    encoded = values["error_hex"]
                    if len(encoded) > 16384:
                        raise ValueError("native CPU error is too large")
                    values["error"] = bytes.fromhex(encoded).decode("utf-8", "replace")
                tag = fields[0]
                was_cancelling = channel.state == "cancelling"
                read = values.get("read", channel.prepared)
                if read > channel.prompt_tokens or (tag == "CPPROG" and read < channel.prepared):
                    raise ValueError("native CPU progress is not monotonic/in range")
                if values.get("total", channel.prompt_tokens) != channel.prompt_tokens:
                    raise ValueError("native CPU prompt extent changed")
                if values.get("prompt", channel.prompt_tokens) != channel.prompt_tokens:
                    raise ValueError("native CPU admitted prompt extent changed")
                for name in ("cpu_ms", "expert_rows", "projection_rows"):
                    old = getattr(channel, name)
                    if name in values and values[name] < old:
                        raise ValueError("native CPU work counter decreased")
                if values.get("reused", 0) > channel.prompt_tokens:
                    raise ValueError("native CPU cache extent is out of range")
                if tag == "CPREADY" and read != max(0, channel.prompt_tokens - 1):
                    raise ValueError("native CPU ready prefix is incomplete")
                if tag == "CPQUEUED":
                    channel.state = "queued"
                elif tag == "CPPROG":
                    channel.prepared = read
                    channel.cpu_ms = values.get("cpu_ms", channel.cpu_ms)
                    channel.expert_rows = values.get("expert_rows", channel.expert_rows)
                    channel.projection_rows = values.get("projection_rows", channel.projection_rows)
                    channel.state = "reading_cpu"
                elif tag == "CPREADY":
                    channel.prepared = read
                    channel.state = "waiting_slot"
                elif tag == "CPADOPTING":
                    channel.slot = values.get("slot")
                    channel.state = "adopting"
                elif tag == "CPADMITTED":
                    channel.slot = values.get("slot")
                    channel.state = "decoding"
                elif tag == "CPDONE":
                    channel.state = values.get("outcome", "failed")
                    channel.terminal = True
                if was_cancelling and tag not in ("CPADMITTED", "CPDONE"):
                    channel.state = "cancelling"
                channel.events.put((tag, values))
            except (TypeError, ValueError) as error:
                channel.events.put(("PROTOCOL_ERROR", {"error": str(error)}))
        return True

    def end(self):
        with self.lock:
            self.ended = True
            for channel in self.jobs.values():
                channel.events.put(None)

    def views(self):
        with self.lock:
            return [{"state": "reading" if ch.state == "reading_cpu" else "waiting_cpu",
                     "backend": "cpu", "cpu_phase": ch.state, "cpu_job": ch.request,
                     "prompt_read": ch.prepared, "prompt_total": ch.prompt_tokens,
                     "prefill_tok_s_mean": round(ch.prepared / max(.001, ch.cpu_ms / 1000), 2) if ch.cpu_ms else None,
                     "cpu_rows": ch.expert_rows, "cpu_projection_rows": ch.projection_rows, "cpu_ms": ch.cpu_ms,
                     "elapsed_s": round(time.time() - ch.started, 1)}
                    for ch in self.jobs.values() if not ch.terminal and ch.state not in ("decoding", "adopting")]


class _Cancelled(Exception):
    pass


class CpuPrefillClient:
    """One text request. All pipes and slot ownership below belong to one native process.

    Preparation never takes engine.ctl. Cancellation transfers ownership to a background
    reader; Python releases a reserved slot only at CPDONE or BDONE, never at a sent STOP.
    """
    POLL_S = .1
    HEARTBEAT_S = 10.0
    CLEANUP_S = 600.0
    HOT_SUFFIX_MAX = 256

    def __init__(self, engine):
        self.engine = engine
        self.router = engine._cpu_router
        self.generation = engine.gen
        self.proc, self.wlock = engine.proc, engine.wlock
        self.cache_import = engine._cpu_cache_import()  # immutable capability of the captured native generation
        self.busy, self.claims = engine.slot_busy, engine.slot_claims
        self.releasing, self.held = engine.slot_releasing, engine.slot_held
        self.live, self.used, self.queues = engine.slot_live, engine.slot_used, engine.slot_q
        self.channel = None
        self.slot = None
        self.slot_live = None
        self.preparing = self.admitted = self.native_done = False
        self.out = []
        self.last_beat = time.monotonic()

    def _current(self):
        e = self.engine
        return (e.gen == self.generation and e.proc is self.proc and e.wlock is self.wlock and
                e._cpu_router is self.router and e.slot_busy is self.busy)

    def _died(self):
        from serve.server import EngineDied
        return EngineDied("the CPU preparation engine stopped or restarted")

    def _send(self, text):
        # The captured write lock serializes the validation and this process's pipe write.
        # A late cancel must never be redirected to job 1 of a successor process.
        with self.wlock:
            if not self._current() or not self.engine.alive():
                raise self._died()
            try:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
            except (OSError, AttributeError, ValueError):
                raise self._died() from None

    def _command(self, name, tail=""):
        self._send(f"{name} {self.channel.request} generation={self.generation}{tail}")

    def _get(self, q, cancel):
        while True:
            if cancel.is_set():
                raise _Cancelled()
            if not self._current() or not self.engine.alive():
                raise self._died()
            try:
                event = q.get(timeout=self.POLL_S)
                if event is None:
                    raise self._died()
                return event
            except queue.Empty:
                if time.monotonic() - self.last_beat >= self.HEARTBEAT_S:
                    self.last_beat = time.monotonic()
                    return None, {}

    def _wait(self, wanted, cancel):
        while True:
            tag, values = self._get(self.channel.events, cancel)
            if tag is None:
                yield None
            elif tag == "PROTOCOL_ERROR":
                raise ValueError(values["error"])
            elif tag == "CPDONE":
                self.native_done = True
                if values.get("outcome") == "cancelled" and cancel.is_set():
                    raise _Cancelled()
                raise ValueError(values.get("error") or "native CPU preparation failed")
            elif tag in wanted:
                return values

    def _free(self, ids, keep=False):
        if self.slot is None:
            return
        e, b = self.engine, self.slot
        with e.slot_cv:
            # Captured arrays, including the claim set, are essential across restart.
            self.held[b] = list(ids) + self.out[:-1] if keep and self.out else []
            self.live[b] = None
            self.used[b] = time.time()
            self.claims.discard(b)
            self.releasing.discard(b)
            self.busy[b] = False
            e.slot_cv.notify_all()

    def _cleanup(self, ids):
        """Called after an early close; do not block the HTTP consumer on a native lease."""
        e = self.engine
        if self.slot is not None:
            with e.slot_cv:
                self.claims.discard(self.slot)
                self.releasing.add(self.slot)
                if self.slot_live is not None:
                    self.slot_live["state"] = "releasing"
        self.router.update(self.channel, state="cancelling")
        def send_cancel():
            from serve.server import EngineDied
            try:
                if self.admitted:
                    self._send(f"BSTOP {self.slot}")
                else:
                    self._command("CPCANCEL")
            except EngineDied:
                # EOF on the captured router/queue is the fence when this process has died.
                pass
        send_cancel()

        def drain():
            deadline = time.monotonic() + self.CLEANUP_S
            confirmed = False
            while time.monotonic() < deadline:
                # The foreground reader may already have consumed its EOF sentinel.
                if self.router.ended:
                    confirmed = True
                    break
                try:
                    if self.admitted:
                        line = self.queues[self.slot].get(timeout=self.POLL_S)
                        if line is None:
                            confirmed = True
                            break
                        if line.startswith("BT "):
                            self.out.append(int(line.split()[2]))
                        elif line.startswith("BDONE "):
                            confirmed = True
                            break
                    else:
                        event = self.channel.events.get(timeout=self.POLL_S)
                        if event is None:
                            confirmed = True
                            break
                        tag, values = event
                        if tag == "CPADMITTED":
                            # Admission won the cancellation race. It owns a real BSlot now.
                            self.admitted = True
                            send_cancel()
                        elif tag == "CPDONE":
                            confirmed = True
                            break
                except queue.Empty:
                    continue
            if confirmed:
                self._free(ids, keep=self.admitted and not self.router.ended)
                self.router.unregister(self.channel)
            else:
                print(f"[dacan] CPU job {self.channel.request} has no native release fence; keeping its lease", flush=True)
        threading.Thread(target=drain, name=f"cpu-cleanup-{self.channel.request}", daemon=True).start()

    def generate(self, ids, max_new, sampling, cancel):
        e = self.engine
        prompt = list(ids)
        keys = e.sampling_keys(sampling or {})
        self.channel = self.router.register(len(prompt))
        self.router.update(self.channel, state="probing")
        e.last = partial_native_counters({"prompt_tokens": len(prompt), "prompt_read": 0, "generated": 0,
                                         "prompt_ms": 0.0, "decode_ms": 0.0, "reused": 0})
        finished = False
        ticket = None
        waiting = False
        try:
            if cancel.is_set():
                return
            tokens = ",".join(str(int(t)) for t in prompt)
            self._command("CACHEPROBE", keys + " " + tokens)
            probe = yield from self._wait({"CPCACHE"}, cancel)
            reused = probe.get("reused", 0)
            if (not self.cache_import and reused and len(prompt) - reused <= self.HOT_SUFFIX_MAX and
                    probe.get("source") in ("slot", "parked", "live")):
                # Advisory probe only; BGEN revalidates the full token prefix natively.
                # F4 CPREP owns native source leases/parking/import even for a short suffix.
                self.router.unregister(self.channel)
                finished = True
                yield from e._generate_legacy_batched_impl(prompt, max_new, sampling, cancel)
                return
            self.preparing = True  # Even a broken write may have reached the native process.
            self._command("CPREP", keys + " " + tokens)
            del tokens
            yield from self._wait({"CPREADY"}, cancel)
            with e.slot_cv:
                e.admitting += 1
                waiting = True
                if getattr(e, "_slot_quantum_tokens", 0):
                    ticket = e._slot_turns.enter(0, time.monotonic())
            while self.slot is None:
                if cancel.is_set():
                    raise _Cancelled()
                if not self._current() or not e.alive():
                    raise self._died()
                if self.channel.terminal:
                    yield from self._wait(set(), cancel)
                with e.slot_cv:
                    b = e._slot_for_turn(prompt, ticket)
                    if b is not None:
                        self.slot = b
                        self.busy[b] = True
                        self.claims.add(b)
                        if ticket is not None:
                            e._slot_turns.leave(ticket)
                            ticket = None
                        e.admitting = max(0, e.admitting - 1)
                        waiting = False
                        break
                    e.slot_cv.wait(timeout=self.POLL_S)
                if time.monotonic() - self.last_beat >= self.HEARTBEAT_S:
                    self.last_beat = time.monotonic()
                    yield None
            b = self.slot
            while True:
                try:
                    self.queues[b].get_nowait()
                except queue.Empty:
                    break
            started = getattr(getattr(e, "_tl", None), "request_started", None) or self.channel.started
            self.slot_live = {"slot": b, "state": "adopting", "backend": "cpu", "cpu_phase": "adopting",
                              "prompt_tokens": len(prompt), "prompt_total": len(prompt), "prompt_read": self.channel.prepared,
                              "generated": 0, "started": started, "admitted_at": time.time(), "first_token": None,
                              "max_tokens": int(max_new), "cpu_rows": self.channel.expert_rows,
                              "cpu_projection_rows": self.channel.projection_rows, "cpu_ms": self.channel.cpu_ms,
                              "prefill_tok_s_mean": self.channel.prepared / max(.001, self.channel.cpu_ms / 1000) if self.channel.cpu_ms else None}
            self.live[b] = self.slot_live
            self.held[b] = []
            self.router.update(self.channel, state="adopting", slot=b)
            self._send(f"CADOPT {self.channel.request} {b} {int(max_new)} generation={self.generation}{keys}")
            admitted = yield from self._wait({"CPADMITTED"}, cancel)
            if admitted.get("slot") != b:
                raise ValueError("CPU admission acknowledged a different slot")
            self.admitted = True
            e.last = partial_native_counters({**e.last, "reused": admitted.get("reused", 0),
                        "prompt_ms": admitted.get("prompt_ms", self.channel.cpu_ms),
                        "prompt_read": len(prompt) - admitted.get("reused", 0),
                        "cpu_rows": self.channel.expert_rows, "cpu_ms": self.channel.cpu_ms})
            self.slot_live.update(state="decoding", cpu_phase="decoding", prompt_read=len(prompt), reused=e.last["reused"])
            stopped = False
            draining = threading.Event()
            while True:
                if cancel.is_set() and not stopped:
                    self._send(f"BSTOP {b}")
                    stopped = True
                # Continue draining on explicit cancellation; consumer close uses background cleanup.
                try:
                    line = self._get(self.queues[b], draining if stopped else cancel)
                except _Cancelled:
                    continue
                if isinstance(line, tuple):
                    yield None
                    continue
                if line.startswith("BT "):
                    token = int(line.split()[2])
                    self.out.append(token)
                    self.slot_live["generated"] = len(self.out)
                    if self.slot_live["first_token"] is None:
                        self.slot_live["first_token"] = time.time()
                    self.slot_live["native_last_token"] = time.time()
                    if not cancel.is_set():
                        yield token
                elif line.startswith("BDONE "):
                    f = line.split()
                    e.last = partial_native_counters({**e.last, "generated": int(f[2]), "finish": f[3],
                                                       "decode_ms": float(f[4]), "timing_source": "native"})
                    self.native_done = finished = True
                    return
        except _Cancelled:
            e.last = {**e.last, "finish": "cancel"}
        finally:
            if not self.admitted:
                e.last = {**e.last, "prompt_read": self.channel.prepared, "prompt_ms": self.channel.cpu_ms,
                          "cpu_rows": self.channel.expert_rows, "cpu_ms": self.channel.cpu_ms}
            with e.slot_cv:
                if ticket is not None:
                    e._slot_turns.leave(ticket)
                if waiting:
                    e.admitting = max(0, e.admitting - 1)
                e.slot_cv.notify_all()
            if self.native_done or finished or not self.preparing:
                self._free(prompt, keep=self.admitted and self.native_done)
                self.router.unregister(self.channel)
            else:
                if self.admitted:
                    e.last = partial_native_counters({**e.last, "generated": len(self.out), "batch_completion_pending": True})
                self._cleanup(prompt)
