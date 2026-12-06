"""Build DACAN's native MTP runtime from the target's local BF16 safetensors.

Unlike the main NVFP4 experts, the small draft block uses DACAN's canonical Q2_0
layout. Proposals from this block are always verified by the unchanged target.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np
from mtp_pack import EXPERT_TENSORS, q2_0
from mtp_rt import Q8, blob_of, q8_0


def load_views(checkpoint):
    index = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    shards = {}
    weights = {}
    for name, shard in index.items():
        if not name.startswith('mtp.'):
            continue
        path = (checkpoint / shard).resolve()
        if path.parent != checkpoint.resolve():
            raise ValueError(f'invalid shard name for {name}')
        if path not in shards:
            with path.open('rb') as source:
                header_size, = struct.unpack('<Q', source.read(8))
                if header_size > path.stat().st_size - 8:
                    raise ValueError(f'truncated safetensors header: {path.name}')
                shards[path] = json.loads(source.read(header_size)), 8 + header_size
        header, start = shards[path]
        entry = header[name]
        lo, hi = entry['data_offsets']
        shape = tuple(entry['shape'])
        if entry['dtype'] != 'BF16' or not (0 <= lo < hi <= path.stat().st_size - start) or hi - lo != math.prod(shape) * 2:
            raise ValueError(f'unexpected or incomplete BF16 tensor: {name}')
        weights[name] = np.memmap(path, dtype='<u2', mode='r', shape=shape, offset=start + lo)
    return weights


def f32(bf16):
    return (bf16.astype(np.uint32) << 16).view(np.float32)


def write_runtime(checkpoint, out):
    weights = load_views(checkpoint)
    gu, dn = (weights[name] for name in EXPERT_TENSORS)
    ne, hidden, ff = dn.shape
    if gu.shape != (ne, 2 * ff, hidden) or ff % 64 or hidden % 64:
        raise ValueError('incompatible MTP expert geometry')
    with (out / 'experts.bin').open('wb') as file:
        for i in range(ne):
            gate_up = q2_0(f32(gu[i])).reshape(2 * ff, hidden // 64 * 18)
            down = q2_0(f32(dn[i])).reshape(hidden, ff // 64 * 18)
            file.write(blob_of(gate_up, down))
            if (i + 1) % 32 == 0:
                print(f'{i + 1}/{ne} draft experts', flush=True)
    lines = []
    with (out / 'dense.bin').open('wb') as file:
        for name, data in sorted(weights.items()):
            if name in EXPERT_TENSORS:
                continue
            local = name.removeprefix('mtp.').removeprefix('layers.0.')
            if data.ndim == 1:
                raw, kind = (f32(data) + 1).astype('<f4').tobytes(), 'f32'
                rows, cols = 1, data.size
            elif data.ndim == 2:
                rows, cols = data.shape
                if local in Q8:
                    raw, kind = q8_0(f32(data)), 'q8_0'
                else:
                    raw, kind = data.tobytes(), 'bf16'
            else:
                raise ValueError(f'unhandled dense tensor: {name}, {data.shape}')
            file.write(b'\0' * (-file.tell() % 256))
            lines.append(f'{local} {kind} {rows} {cols} {file.tell()} {len(raw)}')
            file.write(raw)
    (out / 'dense.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    digests = {}
    for name in ('dense.bin', 'dense.txt', 'experts.bin'):
        with (out / name).open('rb') as file:
            digest = hashlib.sha256()
            for block in iter(lambda: file.read(4 << 20), b''):
                digest.update(block)
            digests[name] = digest.hexdigest()
    (out / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in digests.items()), encoding='ascii')
    print(f'{len(weights)} tensors, hidden={hidden}, ff={ff}, experts={ne}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path, help='new runtime directory')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output directory already exists')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix='.mtp-') as tmp:
        stage = Path(tmp) / 'runtime'
        stage.mkdir()
        write_runtime(args.checkpoint, stage)
        stage.rename(args.out)


if __name__ == '__main__':
    main()
