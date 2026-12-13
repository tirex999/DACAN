"""Create a local, single-client Qwen4 35B text server configuration for a pair of SM75 GPUs."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys


def profile():
    """Rank all (layer, expert) pairs, then index ranks in layer-major order."""
    layers, experts = 40, 256
    count = layers * experts
    pairs = [(e << 16) | l for e in range(experts) for l in range(layers)]
    inverse = [e * layers + l for l in range(layers) for e in range(experts)]
    return struct.pack(f"<4s5I{2 * count}I", b"STRP", 1, layers, experts, count, count, *pairs, *inverse)


def require(path):
    if not path.is_file():
        raise SystemExit(f"Missing file: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("engine", type=Path, help="Path to the extracted Linux dacan executable")
    parser.add_argument("output", type=Path, help="A new folder for the config, profile and tokenizer")
    parser.add_argument("--no-mtp", action="store_true", help="Disable the draft head for comparison")
    opts = parser.parse_args()
    weights, exe, out = opts.weights.resolve(), require(opts.engine.resolve()), opts.output.resolve()
    name = "Qwen4-35B-A3B-NVFP4-Q8_0-00001-of-00002.gguf"
    first = require(weights / name)
    second = require(weights / name.replace("00001-of", "00002-of"))
    pack = weights / "pack"
    for filename in ("index.txt", "dense.bin", "native_experts.txt"):
        require(pack / filename)
    # Some earlier indexes reference the original Swift name of the second shard.
    alias = second.name.replace("-NVFP4", "-Swift-NVFP4")
    index = (pack / "native_experts.txt").read_text(encoding="utf-8")
    if alias in index.split():
        link = weights / alias
        if not link.is_symlink() and not link.exists():
            link.symlink_to(second.name)
        if not link.exists() or not link.samefile(second):
            raise SystemExit(f"Conflicting shard path: {link}")
    elif second.name not in index.split():
        raise SystemExit("Unrecognized shard reference in pack/native_experts.txt")
    args = ["--numa", "--pack", str(pack), "--native", str(first), "--ple-gguf", str(first),
            "--ple-io", "ram", "--expert-profile", str(out / "all.strp"), "--expert-cache", "auto",
            "--adapt-every", "0", "--max-context", "1048576", "--kv", "int8", "--vram-reserve-mib", "1024",
            "--pcie-frac", "0", "--suffix-draft", "0", "--rope-scaling", "none",
            "--spec", "2", "--prefill", "8192", "--batch", "0"]
    if not opts.no_mtp:
        draft = weights / "mtp-q8-small"
        for filename in ("dense.bin", "dense.txt", "experts.bin", "experts.fmt"):
            require(draft / filename)
        args.extend(["--mtp", str(draft), "--mtp-draft-vocab", str(require(weights / "mtp-draft-vocab.bin")),
                     "--spec-min-p", "0.7", "--mtp-max-t", "2"])
    out.mkdir(parents=True, exist_ok=False)
    tok = out / "tokenizer"
    subprocess.run([sys.executable, str(Path(__file__).with_name("gguf_tokenizer_dir.py")),
                    str(first), str(tok)], check=True)
    require(tok / "chat_template.jinja")
    if (tok / "pre.txt").read_text().strip() != "qwen4":
        raise SystemExit("This package requires the qwen4 tokenizer")
    (out / "all.strp").write_bytes(profile())
    config = dict(exe=str(exe), args=args, cwd=str(out), tokenizer=str(tok), model_name="qwen4-35b-a3b-dacan",
                  host="127.0.0.1", port=8000, gpu=[0, 1], layer_split=22, parallel=0, slots_limit=1,
                  single_slot_pipeline=not opts.no_mtp, kv_resident_by_slots={"1": 131072},
                  env={"DACAN_QFUSE": "0", "DACAN_QWEN4_TP_MOE": "0", "DACAN_QWEN4_TP_HEAD": "0"},
                  log=str(out / "engine.log"))
    dest = out / "qwen4.json"
    dest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
