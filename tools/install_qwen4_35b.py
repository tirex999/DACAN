#!/usr/bin/env python3
"""Install or update Qwen4-35B-A3B-DACAN on Linux x64.

Picks the engine build for this CPU: the AVX2 portable engine on a CPU with AVX2, and the
SSE4.2-baseline engine (it still uses the AVX2/AVX-512 kernels at run time when the CPU has
them) on a CPU without AVX2.  Downloads the pinned release asset, verifies its SHA-256,
downloads the weights from Hugging Face, runs tools/prepare_qwen4_35b.py and prints the
server command.

Run it again to update: an engine that already matches its SHA-256 is kept, a missing or
different one is downloaded again; weight files that are already present are kept.

    python3 tools/install_qwen4_35b.py --dir qwen4
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

RELEASE_URL = "https://github.com/tirex999/DACAN/releases/download/v0.53.3/"
WEIGHTS_REPO = "tirex999/Qwen4-35B-A3B-DACAN"
SHARD1 = "Qwen4-35B-A3B-NVFP4-Q8_0-00001-of-00002.gguf"
SHARD2 = "Qwen4-35B-A3B-NVFP4-Q8_0-00002-of-00002.gguf"

ENGINES = {
    "avx2": {
        "name": "dacan-qwen4-35b-linux-x64-portable.bin",
        "sha256": "1723eedf0512e0915e5f2547f2e47a804c35c0c458e53bb587fb1cab7321509d",
        "cpu": "AVX2 baseline",
        "mib": 375,
    },
    "sse42": {
        "name": "dacan-qwen4-35b-linux-x64-portable-sse42.bin",
        "sha256": "d3f0427fd38e436bf18ef8bc9e2508749c3215b39ad9697de39dba69eb0ed8e4",
        "cpu": "SSE4.2 baseline, AVX/AVX2/AVX-512 kernels at run time",
        "mib": 375,
    },
}


def say(msg: str) -> None:
    print(msg, flush=True)


def cpu_has_avx2() -> bool:
    """True if this CPU has AVX2.  DACAN_CPU_AVX2=1|0 overrides the probe (testing)."""
    forced = os.environ.get("DACAN_CPU_AVX2", "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        if line.startswith("flags"):
            return "avx2" in line.split(":", 1)[1].split()
    return False


def pick_engine(avx2: bool, force_sse42: bool = False) -> dict:
    """The engine for this CPU: the SSE4.2-baseline build without AVX2 or when forced, the AVX2 build otherwise."""
    return ENGINES["sse42"] if force_sse42 or not avx2 else ENGINES["avx2"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, label: str) -> None:
    """Download url to dest (kept as dest.part while unfinished; a partial file is resumed with Range)."""
    part = dest.with_name(dest.name + ".part")
    pos = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url)
    if pos:
        req.add_header("Range", f"bytes={pos}-")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and pos:            # the part file is already the whole file
            part.replace(dest)
            return
        raise
    with_resume = pos > 0 and getattr(resp, "status", None) == 206
    if pos and not with_resume:
        pos = 0
    length = resp.headers.get("Content-Length") if resp.headers else None
    total = int(length) + pos if length is not None else None
    done = pos
    next_report = 64 << 20
    with open(part, "ab" if with_resume else "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done >= next_report:
                pct = f" ({100 * done / total:.0f}%)" if total else ""
                say(f"  {label}: {done / (1 << 20):.0f} MiB{pct}")
                next_report += 64 << 20
    if total is not None and done != total:
        raise SystemExit(f"{label}: download stopped at {done} of {total} bytes - run the command again to resume")
    part.replace(dest)


def ensure_engine(engine_dir: Path, eng: dict, local_engine: Path | None = None) -> Path:
    """Put the selected engine at engine_dir/dacan with the release SHA-256.  Returns its path."""
    engine_dir.mkdir(parents=True, exist_ok=True)
    exe = engine_dir / "dacan"
    if local_engine is not None:
        src = Path(local_engine)
        if not src.is_file():
            raise SystemExit(f"local engine not found: {src}")
        if not exe.is_file() or sha256_file(exe) != sha256_file(src):
            shutil.copy2(src, exe)
        say(f"engine: {exe} (copy of {src})")
    elif exe.is_file() and sha256_file(exe) == eng["sha256"]:
        say(f"engine up to date: {exe} ({eng['cpu']})")
    else:
        if exe.exists():
            say(f"engine: {exe} does not match the release SHA-256 - downloading it again")
        url = RELEASE_URL + eng["name"]
        say(f"engine: {eng['name']} ({eng['cpu']}, {eng['mib']} MiB)")
        tmp = engine_dir / "dacan.download"
        try:
            _download(url, tmp, "engine")
        except urllib.error.URLError as e:
            raise SystemExit(f"engine: cannot download {url}: {e}")
        got = sha256_file(tmp)
        if got != eng["sha256"]:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"engine: SHA-256 mismatch for {eng['name']}: got {got}, expected {eng['sha256']}")
        tmp.replace(exe)
        say("engine: SHA-256 ok")
    os.chmod(exe, 0o755)
    return exe


def check_engine_runs(exe: Path) -> None:
    """Run `dacan --version` (and `--cpu-isa`): the engine must start on this CPU."""
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=60)
    except OSError as e:
        raise SystemExit(f"engine: cannot run {exe}: {e}")
    if r.returncode != 0:
        raise SystemExit(f"engine: {exe} --version failed ({r.returncode}): {(r.stderr or r.stdout).strip()}")
    say(f"engine version: {r.stdout.strip()}")
    try:
        c = subprocess.run([str(exe), "--cpu-isa"], capture_output=True, text=True, timeout=60)
        if c.returncode == 0 and c.stdout.strip():
            say("cpu-isa: " + " ".join(c.stdout.split()))
    except (OSError, subprocess.SubprocessError):
        pass


def required_weights(need_mtp: bool) -> list[str]:
    files = [SHARD1, SHARD2,
             "pack/index.txt", "pack/dense.bin", "pack/native_experts.txt"]
    if need_mtp:
        files += ["mtp-q8-small/dense.bin", "mtp-q8-small/dense.txt",
                  "mtp-q8-small/experts.bin", "mtp-q8-small/experts.fmt", "mtp-draft-vocab.bin"]
    return files


def missing_weights(weights_dir: Path, need_mtp: bool) -> list[str]:
    return [f for f in required_weights(need_mtp) if not (weights_dir / f).is_file()]


def download_weights(weights_dir: Path, force: bool = False) -> None:
    weights_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        hf = shutil.which("hf")
        if not hf:
            raise SystemExit("weights: install huggingface_hub (python -m pip install huggingface_hub) or the hf CLI")
        subprocess.run([hf, "download", WEIGHTS_REPO, "--local-dir", str(weights_dir)], check=True)
        return
    say(f"weights: downloading {WEIGHTS_REPO} into {weights_dir} (about 43 GB, resumes after an interruption)")
    if force:
        try:
            snapshot_download(repo_id=WEIGHTS_REPO, local_dir=str(weights_dir), force_download=True)
            return
        except TypeError:                    # an older huggingface_hub without force_download
            pass
    snapshot_download(repo_id=WEIGHTS_REPO, local_dir=str(weights_dir))


def verify_weights(weights_dir: Path) -> None:
    """Check the weight files against the repository's SHA256SUMS lists (reads all of them: slow)."""
    sums = weights_dir / "SHA256SUMS"
    if not sums.is_file():
        say("weights: no SHA256SUMS in the weights folder - checksum check skipped")
        return
    say("weights: checking SHA-256 (reads all weight files, a few minutes)")
    cmd = "grep -E '  (Qwen4-.*\\.gguf|pack/.*)$' SHA256SUMS | sha256sum -c -"
    subprocess.run(["bash", "-c", cmd], cwd=str(weights_dir), check=True)
    mtp = weights_dir / "mtp-q8-small" / "SHA256SUMS"
    if mtp.is_file():
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(mtp.parent), check=True)


def prepare_config(weights_dir: Path, exe: Path, run_dir: Path, no_mtp: bool, force: bool = False) -> Path:
    """Run tools/prepare_qwen4_35b.py.  An existing run/qwen4.json is kept unless force is set."""
    config = run_dir / "qwen4.json"
    if config.is_file() and not force:
        say(f"config already prepared: {config} (pass --force-prepare to rebuild it)")
        return config
    helper = Path(__file__).resolve().with_name("prepare_qwen4_35b.py")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [sys.executable, str(helper), str(weights_dir), str(exe), str(run_dir)]
    if no_mtp:
        cmd.append("--no-mtp")
    subprocess.run(cmd, check=True)
    return config


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("qwen4"),
                   help="working folder for engine/, weights/ and run/ (default: qwen4)")
    p.add_argument("--update", action="store_true",
                   help="update mode: re-check the installed engine and weights and download what is missing or "
                        "different (install already does this; the flag is for clarity)")
    p.add_argument("--force-sse42", action="store_true", help="use the SSE4.2-baseline engine even on a CPU with AVX2")
    p.add_argument("--no-mtp", action="store_true", help="prepare a config without the draft head (baseline)")
    p.add_argument("--engine-only", action="store_true", help="only install or update the engine")
    p.add_argument("--weights-only", action="store_true", help="only download and check the weights")
    p.add_argument("--local-engine", type=Path, help="copy this dacan executable instead of downloading it")
    p.add_argument("--force-weights", action="store_true", help="download the weights again even if they are present")
    p.add_argument("--verify-weights", action="store_true",
                   help="check the weight files against SHA256SUMS (reads all weights, slow)")
    p.add_argument("--force-prepare", action="store_true", help="rebuild the run/ config folder")
    a = p.parse_args(argv)

    work = a.dir.resolve()
    engine_dir, weights_dir, run_dir = work / "engine", work / "weights", work / "run"

    if a.weights_only:
        if a.force_weights or missing_weights(weights_dir, not a.no_mtp):
            download_weights(weights_dir, a.force_weights)
        left = missing_weights(weights_dir, not a.no_mtp)
        if left:
            raise SystemExit("weights: still missing after download: " + ", ".join(left))
        say(f"weights ready: {weights_dir}")
        if a.verify_weights:
            verify_weights(weights_dir)
        return 0

    if sys.platform != "linux" and a.local_engine is None:
        raise SystemExit("Qwen4-35B-A3B-DACAN runs on Linux x64 only (Ubuntu 24.04+, glibc 2.38+; RTX 20-50)")
    avx2 = cpu_has_avx2()
    eng = pick_engine(avx2, a.force_sse42)
    say(f"CPU: {'AVX2' if avx2 else 'no AVX2'} -> {eng['name']} ({eng['cpu']})")
    exe = ensure_engine(engine_dir, eng, a.local_engine)
    if a.engine_only:
        check_engine_runs(exe)
        return 0
    check_engine_runs(exe)

    if a.force_weights or missing_weights(weights_dir, not a.no_mtp):
        download_weights(weights_dir, a.force_weights)
    left = missing_weights(weights_dir, not a.no_mtp)
    if left:
        raise SystemExit("weights: still missing after download: " + ", ".join(left))
    say(f"weights ready: {weights_dir}")
    if a.verify_weights:
        verify_weights(weights_dir)

    config = prepare_config(weights_dir, exe, run_dir, a.no_mtp, a.force_prepare)
    say("")
    say("Installed. Start the server from the DACAN checkout:")
    say(f"  python serve/server.py --engine dacan --host 127.0.0.1 --port 8000 --config {config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
