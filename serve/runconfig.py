"""serve/runconfig.py - #564: the web page's Settings view of the run config (dacan-<model>.json).

A short list of documented keys can be read and changed from DACAN's own page (GET / POST /config).  Everything
else in the file - the keys setup writes, the network and security keys (host, api_key, cors_origins,
trusted_origins, allowed_hosts), the MCP servers and before_load (which run programs), sampling keys not listed
here - is kept as it is: a change touches only the keys it names (as setup run again keeps the user's keys, #629).
The earlier file is kept as dacan-<model>.json.bak.  The server reads the config when it starts, so a change is
used from the next start on.
"""
from __future__ import annotations

import json
import mmap
import os
import shutil
import sys
from pathlib import Path

# (key, kind, help).  kind: "bool", "int>=0", "num>=0", ("enum", values), "names", or ("sampling", check) for a key
# of the "sampling" block, ("arg", flag) for an engine option kept in "args", ("ctx", flag) / ("kv", flag) for the
# engine's context size / KV cache storage kept there too (a change restarts the model, as cpu_threads).
API_RATE_KEYS = ("uncached_input_usd_per_million", "output_usd_per_million")

EDITABLE = [
    (API_RATE_KEYS[0], "rate", "USD per million uncached input tokens"),
    (API_RATE_KEYS[1], "rate", "USD per million output tokens"),
    ("sampling.temperature", ("sampling", "num>=0"),
     "Default temperature for requests that send none (0 = greedy, the default without a sampling block)"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "1..64"), "Default top_k for requests that send none (1-64)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", "int>=0", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", "bool", "Shorten a max_tokens that does not fit the context instead of answering 400"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]),
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]),
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("aliases", "names", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("lazy_load", "bool", "Start without loading the model; the first request loads it (text only)"),
    ("engine_silence_s", "num>=0", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", "bool", "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("open_browser", "bool", "Open the chat page in the browser when the model is ready"),
    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"),
     "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
    # DACAN 19.10.2026: the web page's CPU threads slider; a change starts the engine again (server.py)
    ("cpu_threads", ("threads", None),
     "CPU threads (logical processors) of the engine's expert pool, its own loop counted - up to every logical "
     "thread of the CPU; empty: the engine's own count; a change restarts the model"),
    # DACAN 21.10.2026 (Vadim: the context size and the KV cache's quant right in the web page): the engine's
    # --max-context and --kv; a change starts the engine again (server.py restart_engine), as the threads slider
    ("single_slot_pipeline", "bool", "Overlap MTP verification across the two GPUs in single-slot mode; applies at model start"),
    ("kv_resident", ("residency", "--kv-resident"),
     "GPU-resident KV tokens per attention layer (0: the full context in VRAM); applies at model start"),
    ("max_context", ("ctx", "--max-context"),
     "Context size in tokens - how many the model holds (prompt, thinking and answer); a change restarts the model"),
    ("kv_cache", ("kv", "--kv"),
     "How the KV cache is stored: fp16 (full precision), int8 (half the memory), q4_0 (a quarter, 4-bit after a "
     "rotation, slightly less precise), k8v4 (int8 K + 4-bit V); a change restarts the model"),
    # DACAN 05.11.2026 (Vadim: the memory/speed balance right in the web page): the engine's parked cache and
    # prompt chunk; a change starts the engine again (server.py restart_engine)
    ("conversation_cache_mib", ("parking", "--conversation-cache-mib"),
     "Host RAM budget per engine for parked conversations, MiB (0: off); used on the next server start"),
    ("conversation_cache_slots", ("parking", "--conversation-cache-slots"),
     "Parked conversations per engine, separate from active generation slots (0: off); next server start"),
    ("conversation_cache_expire_min", ("parking", "--conversation-cache-expire-min"),
     "Expire idle parked conversations after this many minutes (0: no expiry by age); next server start"),
    ("prefill_chunk", ("arg", "--prefill"),
     "Prompt chunk in tokens: a smaller chunk keeps the other slots decoding while a prompt is read; a change "
     "restarts the model"),
    # DACAN 05.11.2026 (Vadim: 1, 2, 3 or 4 users at once right in the web page): the engine's --batch N opens
    # N slot sessions; a change starts the engine again (server.py restart_engine), as the threads slider
    ("slots", ("slots", "--batch"),
     "Simultaneous users: slot sessions the engine serves at once (1-4); a change restarts the model"),
    # 12.12.2026 (Vadim: pick the cards right in the web page): the config's "gpu"; a change restarts the model
    ("gpu", "gpus",
     "GPUs the model may use: check the cards (all when none is chosen); a change restarts the model"),
]
SPEC = {k: kind for k, kind, _ in EDITABLE}
RESTART_KEYS = ("cpu_threads", "max_context", "kv_cache", "slots", "kv_resident",
                "prefill_chunk", "gpu")   # server.py starts the engine again when one changes
PARKING_KEYS = {key for key, kind in SPEC.items() if isinstance(kind, tuple) and kind[0] == "parking"}
PARKING_MIN_FREE_MIB = 20 * 1024
PARKING_LIMITS = {"conversation_cache_mib": (2**63 - 1) // 2**20, "conversation_cache_slots": 2**31 - 1,
                  "conversation_cache_expire_min": (2**63 - 1) // 60_000_000_000}


CTX_CHOICES = [32768, 65536, 131072, 262144, 524288, 1048576]       # the page's list (any whole number CTX_MIN..CTX_MAX is taken)
CTX_MIN, CTX_MAX = 4096, 1048576                            # 1M is validated on the deployed Flash YaRN profile
KV_ALL = ("fp16", "int8", "q4_0", "k8v4")                  # the engine's --kv storages (its usage text)
SLOT_CHOICES = [1, 2, 3, 4]                               # the page's list of simultaneous users
SLOT_MIN, SLOT_MAX = 1, 4
_KNOWS: dict = {}


def slots_limit(cfg: dict) -> int:
    """An optional deployment ceiling; absent keeps the existing public choices unchanged."""
    value = cfg.get("slots_limit")
    if value is None:
        return SLOT_MAX
    if type(value) is not int or not SLOT_MIN <= value <= SLOT_MAX:
        raise ValueError(f"slots_limit: expected an integer {SLOT_MIN}..{SLOT_MAX}")
    return value


def validate_slots_limit(cfg: dict, args: list[str]) -> None:
    """Validate the effective native command only for a deployment with an explicit ceiling."""
    if cfg.get("slots_limit") is None:
        return
    limit = slots_limit(cfg)
    for i, item in enumerate(args):
        if item in ("--batch", "--slots"):
            if i + 1 >= len(args) or not str(args[i + 1]).isdigit():
                raise ValueError(f"{item}: expected a slot count")
            if int(args[i + 1]) > limit:
                raise ValueError(f"{item}: this deployment permits at most {limit} slots")
        elif item.startswith(("--batch=", "--slots=")):
            value = item.split("=", 1)[1]
            if not value.isdigit() or int(value) > limit:
                raise ValueError(f"{item}: this deployment permits at most {limit} slots")


def engine_knows(exe, option: bytes) -> bool:
    """Whether the engine file names `option` (its usage text holds every option it takes); read once per file."""
    try:
        st = os.stat(exe)
    except (OSError, TypeError):
        return False
    key = (str(exe), st.st_size, st.st_mtime_ns, option)
    if key not in _KNOWS:
        try:
            with open(exe, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                _KNOWS[key] = m.find(option) >= 0
        except (OSError, ValueError, TypeError):
            _KNOWS[key] = False
    return _KNOWS[key]


def kv_choices(cfg: dict) -> list:
    """The KV cache storages this engine file names in its usage text ("--kv fp16|int8", "--kv q4_0", "--kv k8v4");
    none when the engine has no --kv (the key is then not offered: an option it does not know would stop it)."""
    exe = cfg.get("exe") or ""
    if not engine_knows(exe, b"--kv "):
        return []
    return [x for x in KV_ALL if engine_knows(exe, x.encode())]


def threads_flag(cfg: dict) -> str:
    """DACAN: the engine's option for cpu_threads - --threads N (all the pool's threads, the engine's loop counted;
    with --numa spread over the sockets) when the engine has it, else --pool-workers N-1 (the workers only: an
    engine 0.1.42 as released).  An option the engine does not know would stop it at the start."""
    return "--threads" if engine_knows(cfg.get("exe") or "", b"--threads-smt") else "--pool-workers"


def physical_cores() -> int:
    """The physical cores this process may run on, one per core: a core's second hardware thread made the engine
    slower, not faster (31 / 25 tok/s against 82 on 2 x 32 cores, 19.10.2026)."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:                            # Windows
        cpus = []
    if cpus:
        seen = set()
        for c in cpus:
            base = f"/sys/devices/system/cpu/cpu{c}/topology/"
            try:
                with open(base + "physical_package_id") as a, open(base + "core_id") as b:
                    seen.add((a.read().strip(), b.read().strip()))
            except OSError:
                return len(cpus)
        return len(seen) or len(cpus)
    try:                                              # GetLogicalProcessorInformationEx, RelationProcessorCore (0)
        import ctypes
        k32 = ctypes.windll.kernel32
        n = ctypes.c_uint32(0)
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
        buf = (ctypes.c_byte * n.value)()
        count = 0
        if n.value and k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
            at = 0
            while at + 8 <= n.value:
                size = ctypes.c_uint32.from_buffer(buf, at + 4).value
                if size == 0:
                    break
                count += 1
                at += size
        if count:
            return count
    except (AttributeError, OSError, ValueError):
        pass
    return os.cpu_count() or 1


def cpu_threads_total() -> int:
    """Every CPU thread the engine may run on, SMT threads too (19.10.2026, Vadim: the slider's maximum is how many
    threads the CPU has): a PC's all, a container's or a CPU set's own."""
    try:
        return len(os.sched_getaffinity(0)) or (os.cpu_count() or 1)
    except AttributeError:                            # Windows: every processor group
        try:
            import ctypes
            n = ctypes.windll.kernel32.GetActiveProcessorCount(0xFFFF)
            if n > 0:
                return int(n)
        except (AttributeError, OSError):
            pass
        return os.cpu_count() or 1


def cpu_threads_machine() -> int:
    """The machine's own CPU threads (a container may be given fewer: cpu_threads_total)."""
    try:
        n = len([d for d in os.listdir("/sys/devices/system/cpu") if d[3:].isdigit() and d.startswith("cpu")])
    except OSError:
        n = 0
    return max(n, cpu_threads_total())


def _arg(cfg: dict, flag: str):
    a = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    if flag in a[:-1]:
        v = str(a[a.index(flag) + 1])
        return int(v) if v.isdigit() else v
    return None


def _parking_exe(cfg):
    return Path(cfg.get("cwd") or ".") / (cfg.get("exe") or "")


def parking_supported(cfg, key):
    exe = _parking_exe(cfg)
    return (engine_knows(exe, b"--conversation-cache-min-free-mib") and
            engine_knows(exe, SPEC[key][1].encode("ascii")))


def parking_default(cfg, key):
    if key == "conversation_cache_expire_min":
        raw = str((cfg.get("env") or {}).get("DACAN_CONV_CACHE_EXPIRE_MIN",
                                             os.environ.get("DACAN_CONV_CACHE_EXPIRE_MIN", "")))
        if raw.isascii() and raw.isdigit() and len(raw) <= 19:
            return int(raw)
        return 480
    return 4 if key == "conversation_cache_slots" else 0


def _last_arg(args, flag):
    # The native parser takes the last occurrence, including replica overrides.
    for i in range(len(args) - 2, -1, -1):
        if args[i] == flag:
            return args[i + 1]
    return None


def _set_arg(args, flag, value):
    out = list(args)
    while flag in out:
        i = out.index(flag)
        del out[i:i + 2]
    if value is not None:
        out.extend((flag, str(value)))
    return out


def _kv_slot_key(args):
    slots = 1
    for flag, value in zip(args, args[1:]):
        if flag in ("--batch", "--slots"):
            slots = max(1, int(value))
    return str(slots)


def kv_residency_args(cfg, args):
    """Apply an optional hardware-tested per-slot-count override, without altering the saved fallback."""
    overrides = cfg.get("kv_resident_by_slots")
    if not isinstance(overrides, dict):
        return args
    value = overrides.get(_kv_slot_key(args))
    if value is None:
        return args
    return _set_arg(args, "--kv-resident", check("kv_resident", value, cfg))


def rubber_context_args(cfg, args):
    """DACAN 11.12.2026 (Vadim: «резиновый контекст»): a slot session's KV is sized by --max-context, and with
    several slot sessions the slots stop fitting in VRAM (the engine then refuses to start).  Shrink the context
    for that slot count instead: config key "max_context_by_slots": {"2": 131072, ...}.  The saved fallback in
    --max-context is left alone; the override is applied at launch only, like kv_resident_by_slots."""
    overrides = cfg.get("max_context_by_slots")
    if not isinstance(overrides, dict):
        return args
    slot = _kv_slot_key(args)
    value = overrides.get(slot)
    if value is None:
        return args
    value = int(value)
    if not 4096 <= value <= 1048576:
        print(f"[dacan] max_context_by_slots: {value} out of range, ignored", flush=True)
        return args
    # With KV streaming the VRAM does not grow with the context: the resident ring is
    # kv_resident_by_slots and the tail lives in pinned RAM, so a longer context costs RAM, not VRAM —
    # shrinking it here would only cap the context (12.12.2026, the stand never got past 131,072 at two slots).
    kv_ov = cfg.get("kv_resident_by_slots")
    kv = kv_ov.get(slot) if isinstance(kv_ov, dict) else None
    if kv is not None and int(kv) < value:
        return args
    return _set_arg(args, "--max-context", value)


def single_slot_pipeline_args(cfg, args):
    if cfg.get("single_slot_pipeline") is not True or _kv_slot_key(args) != "1":
        return args
    if "--mtp" not in args or "--layer-split" not in args or not engine_knows(_parking_exe(cfg), b"--pipeline-windows"):
        return args
    # The native overlapping verifier needs non-batched serve; both choices are one client.
    args = _set_arg(args, "--slots", None)
    args = _set_arg(args, "--batch", 0)
    return _set_arg(args, "--pipeline-windows", 2)


def solo_batch_args(args):
    """11.12.2026 (Vadim: «чтобы нельзя было сломать в веб-морде»): the engine's --batch 1 is neither parallel nor
    the solo path it names — measured 85 tok/s against 128.8–129.2 with --batch 0 — so the page's one-user choice
    must always reach the engine as 0.  The saved config keeps 1 (that is the value the page shows); only the start
    command is normalized, like the other launch-only overrides, and the flag keeps its place so a restart is
    "unchanged" unless something else really changed."""
    if "--batch" in args[:-1]:
        i = args.index("--batch")
        if str(args[i + 1]) != "1":
            return args
        out = list(args)
        out[i + 1] = "0"
        return out
    if "--slots" in args[:-1]:
        i = args.index("--slots")
        if str(args[i + 1]) != "1":
            return args
        return [item for j, item in enumerate(args) if j not in (i, i + 1)] + ["--batch", "0"]
    for i, item in enumerate(args):
        if item == "--batch=1":
            out = list(args)
            out[i] = "--batch=0"
            return out
    return args


def parking_launch_args(cfg, args, *, parking=True):
    """Use one physical RAM reserve, not another reserve inside the configured cache budget."""
    exe = _parking_exe(cfg)
    physical = "--conversation-cache-min-free-mib"
    reserve = "--conversation-cache-reserve-mib"
    if not parking or not engine_knows(exe, physical.encode()):
        # MiniMax shares an executable with Qwen but has no such serve options. An
        # older engine without RAM admission must not park at a lower floor either.
        flags = {v for v in args if isinstance(v, str) and v.startswith("--conversation-cache-")}
        if flags:
            print("[dacan] parking disabled: this model/engine cannot enforce its 20 GiB RAM floor", flush=True)
            for flag in flags:
                args = _set_arg(args, flag, None)
        return args
    args = _set_arg(args, physical, PARKING_MIN_FREE_MIB)
    if engine_knows(exe, reserve.encode()):
        args = _set_arg(args, reserve, 0)
    elif reserve in args:
        args = _set_arg(args, reserve, None)
    # Forward only accepted parking options when opening a profile from a newer release.
    for key in PARKING_KEYS:
        flag = SPEC[key][1]
        if flag in args and not engine_knows(exe, flag.encode()):
            print(f"[dacan] ignoring unsupported parking option {flag} on this engine", flush=True)
            args = _set_arg(args, flag, None)
    return args


_GPU_INVENTORY = None


def gpu_inventory(cfg: dict) -> list:
    """The cards this machine has, as the page's checkboxes: [{"index", "name", "memory_mib"?}].  Asks the driver
    once (nvidia-smi); a machine without it falls back to a single card."""
    global _GPU_INVENTORY
    if _GPU_INVENTORY is not None:
        return _GPU_INVENTORY
    out = []
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            for line in r.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit():
                    item = {"index": int(parts[0]), "name": parts[1]}
                    if len(parts) > 2 and parts[2].isdigit():
                        item["memory_mib"] = int(parts[2])
                    out.append(item)
    except (OSError, ValueError, subprocess.SubprocessError):
        out = []
    if not out:
        out = [{"index": 0, "name": "GPU 0"}]
    _GPU_INVENTORY = out
    return out


def _gpu_values(v):
    """The config's "gpu" (a number, "0,2" or [0, 2]) as a sorted list of card numbers, or None."""
    if v is None or v == "":
        return None
    items = v if isinstance(v, (list, tuple)) else str(v).split(",")
    val = sorted({int(str(x).strip()) for x in items if str(x).strip() != ""})
    return val or None


def value_of(cfg: dict, key: str):
    kind = SPEC[key]
    if kind == "gpus":
        return _gpu_values(cfg.get("gpu"))
    if isinstance(kind, tuple) and kind[0] == "sampling":
        s = cfg.get("sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    if key == "kv_resident" and isinstance(cfg.get("kv_resident_by_slots"), dict):
        overrides = cfg["kv_resident_by_slots"]
        slot = _kv_slot_key(cfg.get("args") or [])
        if slot in overrides:
            return overrides[slot]
    if key == "max_context" and isinstance(cfg.get("max_context_by_slots"), dict):
        # the launch override applies only without KV streaming (see rubber_context_args)
        overrides = cfg["max_context_by_slots"]
        slot = _kv_slot_key(cfg.get("args") or [])
        value = overrides.get(slot)
        if value is not None:
            kv_ov = cfg.get("kv_resident_by_slots")
            kv = kv_ov.get(slot) if isinstance(kv_ov, dict) else None
            if kv is None or int(kv) >= int(value):
                return int(value)
    if isinstance(kind, tuple) and kind[0] in ("parking", "residency"):
        v = _last_arg(cfg.get("args") or [], kind[1])
        return int(v) if v is not None and str(v).isdecimal() else v
    if isinstance(kind, tuple) and kind[0] in ("arg", "ctx", "kv"):
        return _arg(cfg, kind[1])
    if isinstance(kind, tuple) and kind[0] == "slots":
        v = _arg(cfg, "--batch")
        return v if isinstance(v, int) else _arg(cfg, "--slots")
    if isinstance(kind, tuple) and kind[0] == "threads":   # the engine's option, as threads in all
        flag = threads_flag(cfg)
        v = _arg(cfg, flag)
        if isinstance(v, int):
            return v + 1 if flag == "--pool-workers" else v
        env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
        e = str(env.get("DACAN_THREADS", "")) if flag == "--threads" else ""   # a service may set it there
        return int(e) if e.isdigit() and int(e) > 0 else None
    return cfg.get(key)


def view(cfg: dict, path: str | Path, *, parking=True) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    out = []
    for key, kind, help_ in EDITABLE:
        k = kind[0] if isinstance(kind, tuple) else kind
        extra = {}
        if key == "single_slot_pipeline" and not engine_knows(_parking_exe(cfg), b"--pipeline-windows"):
            continue
        if k == "parking":
            if not parking or not parking_supported(cfg, key):
                continue
            extra = {"min": 0, "max": PARKING_LIMITS[key], "default": parking_default(cfg, key)}
        elif k == "enum":
            extra = {"choices": kind[1]}
        elif k == "threads":
            extra = {"min": 2, "max": cpu_threads_machine(), "usable": cpu_threads_total(), "restart": True}
        elif k == "residency":
            if not engine_knows(_parking_exe(cfg), b"--kv-resident "):
                continue
            extra = {"min": 0, "max": CTX_MAX, "default": 0}
        elif k == "ctx":
            extra = {"choices": CTX_CHOICES, "min": CTX_MIN, "max": CTX_MAX, "restart": True}
        elif k == "kv":
            extra = {"choices": kv_choices(cfg), "restart": True}
        elif k == "gpus":
            extra = {"choices": gpu_inventory(cfg), "restart": True}
        elif k == "slots":
            limit = slots_limit(cfg)
            extra = {"choices": [n for n in SLOT_CHOICES if n <= limit], "min": SLOT_MIN, "max": limit, "restart": True}
            if cfg.get("slots_limit") is not None:
                extra["deployment_limit"] = limit
        out.append({"key": key, "value": value_of(cfg, key), "help": help_,
                    "kind": "number" if k in ("rate", "sampling", "arg", "parking", "int>=0", "num>=0", "threads", "ctx", "residency") else
                            "enum" if k in ("kv", "slots") else k, **extra})
    return {"file": Path(path).name, "keys": out, "parking_min_free_mib": PARKING_MIN_FREE_MIB,
            "parking_supported": any(item["key"] in PARKING_KEYS for item in out),
            "parking_applies": "next_server_start",
            "note": "Saved to the run config. API rates apply immediately. Model startup settings apply on restart."}


def _number(key, v, whole=False, lo=0.0, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or \
            (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        rng = f"{'more than' if lo_open else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi is not None else "")
        raise ValueError(f"{key}: expected a {'whole ' if whole else ''}number, {rng}, not {v!r}")
    return int(v) if whole else v


def check(key: str, v, cfg: dict, *, parking=True):
    """The value to store for `key`, or a ValueError naming what is expected.  None removes the key (its default)."""
    if key not in SPEC:
        raise ValueError(f"{key!r} cannot be changed here (only the keys the Settings view lists)")
    if key == "single_slot_pipeline" and not engine_knows(_parking_exe(cfg), b"--pipeline-windows"):
        raise ValueError("this engine has no --pipeline-windows option")
    if key == "kv_resident":
        if not engine_knows(_parking_exe(cfg), b"--kv-resident "):
            raise ValueError("this engine has no --kv-resident option")
        if v is None:
            return None
        n = _number(key, v, whole=True, hi=CTX_MAX)
        if 0 < n < 20480:
            raise ValueError("kv_resident must be 0 (full VRAM) or at least 20480 tokens")
        return n
    if key in PARKING_KEYS:
        if not parking or not parking_supported(cfg, key):
            raise ValueError(f"{key}: parking option not supported by this model/engine")
        if v is not None and (type(v) is not int or not 0 <= v <= PARKING_LIMITS[key]):
            raise ValueError(f"{key}: expected a whole number between 0 and {PARKING_LIMITS[key]}")
        return v
    if v is None:
        return None
    kind = SPEC[key]
    k = kind[0] if isinstance(kind, tuple) else kind
    if k == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{key}: expected true or false, not {v!r}")
        if key == "lazy_load" and v and cfg.get("vision"):
            raise ValueError("lazy_load: lazy loading is text-only, and this model reads images (\"vision\")")
        return v
    if k == "enum":
        if v not in kind[1]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[1])}, not {v!r}")
        return v
    if k == "names":
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and len(x) <= 128 for x in v):
            raise ValueError(f"{key}: expected a list of model names, not {v!r}")
        return v or None
    if k == "rate":
        if type(v) not in (int, float) or not 0 <= v <= sys.float_info.max:
            raise ValueError(f"{key}: expected a finite nonnegative USD rate")
        return v
    if k == "int>=0":
        return _number(key, v, whole=True)
    if k == "num>=0":
        return _number(key, v)
    if k == "arg":
        return _number(key, v, whole=True)
    if k == "ctx":
        return _number(key, v, whole=True, lo=CTX_MIN, hi=CTX_MAX)
    if k == "kv":
        choices = kv_choices(cfg)
        if v not in choices:
            raise ValueError(f"{key}: expected one of {', '.join(choices) or '(none: this engine has no --kv)'}, "
                             f"not {v!r}")
        return v
    if k == "slots":
        n = v.strip() if isinstance(v, str) else v
        return int(_number(key, int(n) if isinstance(n, str) and n.lstrip("+-").isdigit() else n,
                           whole=True, lo=SLOT_MIN, hi=slots_limit(cfg)))
    if k == "threads":
        return _number(key, v, whole=True, lo=2, hi=cpu_threads_machine())
    if k == "gpus":
        items = v if isinstance(v, (list, tuple)) else str(v).split(",") if isinstance(v, str) else None
        if not items:
            raise ValueError(f"{key}: choose at least one card")
        try:
            nums = sorted({int(str(x).strip()) for x in items if str(x).strip() != ""})
        except ValueError:
            raise ValueError(f"{key}: expected card numbers, not {v!r}")
        if not nums or nums[0] < 0:
            raise ValueError(f"{key}: choose at least one card")
        have = {c["index"] for c in gpu_inventory(cfg)}
        if not set(nums) <= have:
            raise ValueError(f"{key}: this machine has cards {sorted(have)}")
        return nums
    rule = kind[1]                                     # a sampling key: the server's own rules
    if rule == "num>=0":
        return float(_number(key, v))
    if rule == "0<x<=1":
        return float(_number(key, v, hi=1, lo_open=True))
    if rule == "0<=x<=1":
        return float(_number(key, v, hi=1))
    return _number(key, v, whole=True, lo=1, hi=64)


def api_rates(cfg: dict) -> dict:
    return {key: check(key, cfg.get(key), cfg) or 0 for key in API_RATE_KEYS}


def apply(cfg: dict, changes: dict, *, parking=True) -> tuple[dict, list[str]]:
    """The config with `changes` ({key: value or None}) made, and the keys that changed.  Every value is checked
    first, so a request with one bad value changes nothing (ValueError)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<key>": <value or null>, ...}}')
    checked = {k: check(k, v, cfg, parking=parking) for k, v in changes.items()}
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        kind = SPEC[key]
        if key in PARKING_KEYS:
            flag = kind[1]
            replicas = new.get("replicas")
            overrides = []
            if isinstance(replicas, list):
                overrides = [entry for entry in replicas if isinstance(entry, dict)
                             and flag in (entry.get("args") or [])]
            if value_of(new, key) != v or overrides:
                new["args"] = _set_arg(new.get("args") or [], flag, v)
                for entry in overrides:
                    entry["args"] = _set_arg(entry["args"], flag, None)
                changed.append(key)
            continue
        if key == "kv_resident" and isinstance(new.get("kv_resident_by_slots"), dict):
            slot = str(max(1, int(checked.get("slots") or 1))) if "slots" in checked else _kv_slot_key(cfg.get("args") or [])
            overrides = new["kv_resident_by_slots"]
            if v is None and slot in overrides:
                del overrides[slot]
                changed.append(key)
            elif v is not None:
                fallback = _last_arg(new.get("args") or [], "--kv-resident")
                current = overrides.get(slot, int(fallback) if fallback is not None else None)
                if v != current:
                    overrides[slot] = v
                    changed.append(key)
            continue
        if value_of(new, key) == v:
            continue
        if key == "kv_resident":
            new["args"] = _set_arg(new.get("args") or [], kind[1], v)
        elif isinstance(kind, tuple) and kind[0] == "sampling":
            s = dict(new.get("sampling") or {}) if isinstance(new.get("sampling"), dict) else {}
            sub = key.split(".", 1)[1]
            if v is None:
                s.pop(sub, None)
            else:
                s[sub] = v
            if s:
                new["sampling"] = s
            else:
                new.pop("sampling", None)
        elif isinstance(kind, tuple) and kind[0] in ("arg", "ctx", "kv", "slots"):
            a = list(new.get("args") or [])
            flag = kind[1]
            if kind[0] == "slots" and "--slots" in a[:-1]:   # the engine's other name for --batch
                flag = "--slots"
            if flag in a[:-1]:
                i = a.index(flag)
                if v is None:
                    del a[i:i + 2]
                else:
                    a[i + 1] = str(v)
            elif v is not None:
                a += [flag, str(v)]
            new["args"] = a
        elif isinstance(kind, tuple) and kind[0] == "threads":   # one thread option in "args", the engine's own
            old, a, i = list(new.get("args") or []), [], 0
            while i < len(old):
                if old[i] in ("--threads", "--pool-workers") and i + 1 < len(old):
                    i += 2
                    continue
                if old[i] != "--threads-smt":
                    a.append(old[i])
                i += 1
            if v is not None:
                flag = threads_flag(new)
                a += [flag, str(v - 1 if flag == "--pool-workers" else v)]
                if flag == "--threads" and v > physical_cores():   # past the cores: their second threads too
                    a.append("--threads-smt")
            new["args"] = a
        elif v is None:
            new.pop(key, None)
        else:
            new[key] = v
        changed.append(key)
    return new, changed


def save(path: str | Path, cfg: dict) -> Path:
    """The config written whole (a temporary file moved over the old one), the earlier one kept as <name>.bak."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    shutil.copyfile(path, bak)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg
