"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <DACAN>/mtp-bf16/mtp-q2_0.gguf --out <DACAN>/mtp-bf16/rt

Writes
  experts.bin   512 routed experts in the engine's blob layout (`include/dacan/kernels/cpu/expert.hpp`): gate/up
                rows interleaved (2r = gate r, 2r+1 = up r), then down rows; the Q2_0 codes in one plane and the fp16
                scales in another.  A lossless relayout of the GGUF's Q2_0 blocks (same bytes, `cpu_expert_fixture.py`).
  dense.bin     every other tensor: the large projections quantized to Q8_0 (ggml's reference rounding) so the
                engine's multi-column MMVQ can run them; the hyper-connection and router weights kept BF16; the
                RMSNorm weights as F32 with the Gemma "+1" applied (vLLM GemmaRMSNorm scales by 1 + w).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of_q8(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """Interleave a Q8_0 gate/up pair and separate code and scale planes: [gu codes | dn codes | gu d | dn d].

    A Q8_0 block is 34 bytes (fp16 d + 32 int8), so the blob is 3*H*FF code bytes plus H*FF*17/16 scale bytes -
    the engine's q8 MTP path (`moe_grouped_s2_q8`) reads exactly this layout.
    """
    hidden = dn.shape[0]
    ff = gu.shape[0] // 2
    if hidden % 32 or ff % 32 or gu.shape != (2 * ff, hidden // 32 * 34) or dn.shape != (hidden, ff // 32 * 34):
        raise ValueError(f"inconsistent Q8_0 expert rows: {gu.shape} and {dn.shape}")
    gub = gu.reshape(2 * ff, hidden // 32, 34)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(hidden, ff // 32, 34)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == gu.nbytes + dn.nbytes, len(out)
    return out


def blob_of(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """Interleave a Q2_0 gate/up pair and separate code and scale planes."""
    hidden = dn.shape[0]
    ff = gu.shape[0] // 2
    if hidden % 64 or ff % 64 or gu.shape != (2 * ff, hidden // 64 * 18) or dn.shape != (hidden, ff // 64 * 18):
        raise ValueError(f"inconsistent Q2_0 expert rows: {gu.shape} and {dn.shape}")
    gub = gu.reshape(2 * ff, hidden // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(hidden, ff // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == gu.nbytes + dn.nbytes, len(out)
    return out


def main() -> int:
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    gu_t = tens["mtp.layers.0.mlp.experts.gate_up_proj"]
    gu = np.asarray(gu_t.data)
    dn = np.asarray(tens["mtp.layers.0.mlp.experts.down_proj"].data)
    if gu.ndim != 3 or dn.ndim != 3 or gu.shape[0] != dn.shape[0]:
        raise ValueError(f"inconsistent expert counts: {gu.shape} and {dn.shape}")
    fmt = "q8_0" if int(gu_t.tensor_type) == 8 else "q2_0"   # ggml: GGML_TYPE_Q8_0 == 8
    blob = blob_of_q8 if fmt == "q8_0" else blob_of
    with open(out / "experts.bin", "wb") as f:
        for e in range(gu.shape[0]):
            f.write(blob(gu[e], dn[e]))
    (out / "experts.fmt").write_text(fmt + "\n", encoding="utf-8")
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in tens.items():
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            if int(t.tensor_type) == 0:        # F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                arr = (data.astype(np.float32) + 1.0)
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:                              # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {gu.nbytes + dn.nbytes} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
