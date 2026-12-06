"""Extract a fixed, verifiable sample of native Qwen4 Swift experts; never modify the GGUF."""
import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path


def routed_experts(replay: Path) -> list[int]:
    row = struct.Struct("<qi8i8f2048f")
    selected = set()
    with replay.open("rb") as source:
        if source.read(16) != struct.pack("<4s3I", b"MRT1", 2048, 8, 0):
            raise ValueError("not a layer-0 Qwen4 replay")
        while data := source.read(row.size):
            pos, token, *values = row.unpack(data)
            ids, scales, hidden = values[:8], values[8:16], values[16:]
            if not (pos >= 0 and token >= 0 and len(set(ids)) == 8 and all(0 <= i < 256 for i in ids)):
                raise ValueError("invalid committed route")
            if not all(math.isfinite(x) and x >= 0 for x in scales) or not any(scales):
                raise ValueError("invalid routing weights")
            if not all(math.isfinite(x) for x in hidden) or not any(hidden):
                raise ValueError("invalid FFN input")
            selected.update(ids)
    if not selected:
        raise ValueError("no committed rows")
    return sorted(selected)


def extract(shard: Path, output: Path, replay: Path | None = None) -> dict:
    hidden, intermediate, experts, layer = 2048, 512, 256, 0
    matrix_bytes = hidden * intermediate // 64 * 36
    selected = routed_experts(replay) if replay is not None else [(13 + 37 * i) % experts for i in range(24)]
    expected_header = "d3ecf8eef5e5c85e074207be996decbc6e07208660dd3d315da0d87165c20e0a"
    if output.exists():
        raise FileExistsError(output)
    with shard.open("rb") as source:
        header = source.read(15904)
        if hashlib.sha256(header).hexdigest() != expected_header:
            raise ValueError("not the audited Qwen4 Swift expert shard")
        data = len(header) + layer * experts * (3 * matrix_bytes + 12)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as dest:
            tmp = Path(dest.name)
            try:
                dest.write(struct.pack("<4s4I", b"TPM2" if replay is not None else b"TPM1", hidden, intermediate, len(selected), layer))
                for expert in selected:
                    dest.write(struct.pack("<I", expert))
                    scales = []
                    for projection in range(3):
                        source.seek(data + (projection * experts + expert) * matrix_bytes)
                        weight = source.read(matrix_bytes)
                        if len(weight) != matrix_bytes:
                            raise ValueError("truncated expert tensor")
                        dest.write(weight)
                        source.seek(data + 3 * experts * matrix_bytes + (projection * experts + expert) * 4)
                        value, = struct.unpack("<f", source.read(4))
                        if not 0 < value < float("inf"):
                            raise ValueError("invalid expert scale")
                        scales.append(value)
                    dest.write(struct.pack("<4f", *scales, 0))
                dest.flush()
                os.fsync(dest.fileno())
            except BaseException:
                dest.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            os.link(tmp, output)  # Publish only a complete file and do not replace a concurrent writer.
        finally:
            tmp.unlink(missing_ok=True)
    return {"layer": layer, "experts": selected, "bytes": output.stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--routes", type=Path, help="extract exactly the experts used by this MRT1 replay")
    options = parser.parse_args()
    print(json.dumps(extract(options.shard, options.output, options.routes)))
