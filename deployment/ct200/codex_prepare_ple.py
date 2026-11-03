#!/usr/bin/env python3
"""Stage the active model's volatile PLE table before DACAN starts."""
import json
import os
from pathlib import Path
import shutil
import sys

config = json.loads(Path('/root/dacan2s/dacan2_flash_odin.json').read_text())
args = config.get('args', [])
if '--ple-gguf' not in args:
    sys.exit(0)
target = Path(args[args.index('--ple-gguf') + 1])
if target.parent != Path('/dev/shm'):
    sys.exit(0)
source = Path('/cloude/arhiv_q_1110') / target.name
expected = 54411206784
if target.is_file() and target.stat().st_size == expected:
    print('PLE already staged:', target, flush=True)
    sys.exit(0)
if not source.is_file() or source.stat().st_size != expected:
    raise RuntimeError('Missing or unexpected archived PLE: ' + str(source))
with source.open('rb') as f:
    if f.read(4) != b'GGUF':
        raise RuntimeError('Archived PLE is not GGUF')
if shutil.disk_usage(target.parent).free < expected + 1073741824:
    raise RuntimeError('Insufficient tmpfs space for PLE')
partial = target.with_name(target.name + '.codex-staging')
try:
    print('Staging PLE:', source, '->', target, flush=True)
    with source.open('rb') as src, partial.open('wb') as dst:
        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())
    if partial.stat().st_size != expected:
        raise RuntimeError('Incomplete PLE copy')
    os.replace(partial, target)
    print('PLE ready:', expected, 'bytes', flush=True)
finally:
    if partial.exists():
        partial.unlink()
