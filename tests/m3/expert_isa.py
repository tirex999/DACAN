"""Run a tiny, nonzero MiniMax MoE through the real CLI on either CPU tier."""
import argparse
import math
import os
from pathlib import Path
import random
import re
import shlex
import struct
import subprocess
import tempfile


WIDTH, HIDDEN, EXPERTS, VOCAB = 128, 64, 3, 16


def gguf_string(value):
    encoded = value.encode("ascii")
    return struct.pack("<Q", len(encoded)) + encoded


def align32(data):
    return data + bytes(-len(data) % 32)


def write_model(path, mute_experts=False):
    """One routed layer; the control differs only in the expert down scales."""
    dims = {"block_count": 1, "embedding_length": WIDTH, "attention.head_count": 2,
            "attention.head_count_kv": 1, "attention.key_length": 64, "rope.dimension_count": 64,
            "feed_forward_length": HIDDEN, "expert_feed_forward_length": HIDDEN,
            "expert_shared_feed_forward_length": HIDDEN, "leading_dense_block_count": 0,
            "expert_count": EXPERTS, "expert_used_count": 2, "expert_gating_func": 2,
            "attention.indexer.block_size": 128, "attention.indexer.top_k_blocks": 1,
            "attention.indexer.local_blocks": 1}
    floats = {"attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 10000.,
              "expert_weights_scale": 1., "swiglu_alpha": 1.702, "swiglu_limit": 7.}
    meta = gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("minimax_m3")
    for field, value in dims.items():
        meta += gguf_string("minimax_m3." + field) + struct.pack("<II", 4, value)
    for field, value in floats.items():
        meta += gguf_string("minimax_m3." + field) + struct.pack("<If", 6, value)
    # Types are GGUF F32, Q8_0 and NVFP4. Random bytes are bounded Q8 codes
    # or pairs of FP4 nibbles; the block scales are finite and nonzero.
    rng = random.Random(7731)
    tensors = []
    data = bytearray()

    def tensor(name, shape, dtype, weights=None):
        size = math.prod(shape)
        if dtype == 0:
            raw = struct.pack(f"<{size}f", *weights)
        elif dtype == 8:
            raw = b"".join(struct.pack("<e32b", 1/32, *(rng.randint(-3, 3) for _ in range(32)))
                           for _ in range(size // 32))
        else:
            raw = b"".join(bytes([32, 33, 34, 35]) + bytes(rng.randrange(256) for _ in range(32))
                           for _ in range(size // 64))
        tensors.append(gguf_string(name) + struct.pack("<I", len(shape)) +
                       struct.pack(f"<{len(shape)}QIQ", *shape, dtype, len(data)))
        data.extend(align32(raw))

    for name in ("token_embd.weight", "output.weight"):
        tensor(name, (WIDTH, VOCAB), 8)
    tensor("output_norm.weight", (WIDTH,), 0, [1.] * WIDTH)
    for name, size in (("attn_norm", WIDTH), ("ffn_norm", WIDTH), ("attn_q_norm", 64), ("attn_k_norm", 64)):
        tensor(f"blk.0.{name}.weight", (size,), 0, [1.] * size)
    for name, cols, rows in (("attn_q", WIDTH, WIDTH), ("attn_k", WIDTH, 64), ("attn_v", WIDTH, 64),
                             ("attn_output", WIDTH, WIDTH), ("ffn_gate_shexp", WIDTH, HIDDEN),
                             ("ffn_up_shexp", WIDTH, HIDDEN), ("ffn_down_shexp", HIDDEN, WIDTH)):
        tensor(f"blk.0.{name}.weight", (cols, rows), 8)
    tensor("blk.0.ffn_gate_inp.weight", (WIDTH, EXPERTS), 0,
           [rng.uniform(-0.15, 0.15) for _ in range(WIDTH * EXPERTS)])
    tensor("blk.0.exp_probs_b.bias", (EXPERTS,), 0, [0.] * EXPERTS)
    for name, cols, rows in (("gate", WIDTH, HIDDEN), ("up", WIDTH, HIDDEN), ("down", HIDDEN, WIDTH)):
        tensor(f"blk.0.ffn_{name}_exps.weight", (cols, rows, EXPERTS), 40)
        scales = [0.] * EXPERTS if name == "down" and mute_experts else [.25, .375, .5]
        tensor(f"blk.0.ffn_{name}_exps.scale", (EXPERTS,), 0, scales)

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 1 + len(dims) + len(floats))
    path.write_bytes(align32(header + meta + b"".join(tensors)) + data)


def run(command, model, mode):
    dump = model.with_suffix(".dump")
    dump.unlink(missing_ok=True)
    env = dict(os.environ, DACAN_NVFP4_G="0")  # compare the wide non-grouped dot to its GGML reference
    args = [*command, "--native", str(model), "--cpu", "--threads", "1", "--avx512", mode,
            "--ctx", "64", "--ids", "1,2,9,8,2,5,11,0,4,12,10,5,5,7,3,14,9",
            "--chunk", "32", "--ignore-eos", "--n", "3", "--top", "2", "--dump", str(dump)]
    process = subprocess.run(args, capture_output=True, text=True, timeout=90, env=env)
    if process.returncode:
        raise RuntimeError(f"dacan exited {process.returncode}: {process.stderr}")
    backend = re.search(r"CPU experts nvfp4=(ggml|avx512-vnni)", process.stderr)
    tokens = re.search(r"^T( \d+){3}$", process.stdout, re.MULTILINE)
    if not backend or not tokens or (mode == "off" and backend[1] != "ggml"):
        raise AssertionError((process.stdout, process.stderr))
    values = struct.unpack(f"<{WIDTH + VOCAB}f", dump.read_bytes())
    if not all(map(math.isfinite, values)):
        raise AssertionError("nonfinite hidden state or logits")
    return backend[1], tokens[0], values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--runner", default="", help="Optional CPU emulator and arguments")
    opt = parser.parse_args()
    command = [*shlex.split(opt.runner), str(opt.binary.resolve())]
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "mini-m3.gguf"
        write_model(model)
        # A diagnostic must remain terminal, even alongside --serve and a recognized M3 GGUF.
        for switches in (["--native", str(model), "--serve", "--avx512", "off", "--cpu-isa"],
                         ["--cpu-isa", "--avx512", "off", "--native", str(model), "--serve"]):
            diag = subprocess.run([*command, *switches], input="", capture_output=True, text=True, timeout=30)
            if diag.returncode or "nvfp4=ggml" not in diag.stdout or "READY" in diag.stdout or "CPU experts" in diag.stderr:
                raise AssertionError((diag.returncode, diag.stdout, diag.stderr))
        wide_or_auto, tokens_a, auto = run(command, model, "auto")
        _, tokens_b, off = run(command, model, "off")
        # Greedy sequence from the original 0.49 wide implementation on this fixture.
        if tokens_a != "T 12 15 0" or tokens_a != tokens_b or not all(math.isclose(a, b, rel_tol=3e-5, abs_tol=3e-5)
                                            for a, b in zip(auto, off)):
            raise AssertionError("auto/off token, hidden state or logit mismatch")
        write_model(model, mute_experts=True)
        _, _, muted = run(command, model, "off")
        routed_effect = max(abs(a - b) for a, b in zip(off[:WIDTH], muted[:WIDTH]))
        if routed_effect < .001:
            raise AssertionError("muting the routed experts did not affect the hidden state")
        print(f"M3 OK: auto={wide_or_auto} off=ggml, {tokens_b}, "
              f"max_abs={max(abs(a - b) for a, b in zip(auto, off)):.6g}, routed_delta={routed_effect:.6g}")


if __name__ == "__main__":
    main()
