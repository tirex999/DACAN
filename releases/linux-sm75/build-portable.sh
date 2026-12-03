#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash build-portable.sh <build-directory> <pinned-llama.cpp-directory>" >&2
    exit 2
fi
source_dir=$(cd "$(dirname "$0")/../.." && pwd)
build_dir=$1
ggml_dir=$2
cuda_compiler=$(command -v nvcc)
export LC_ALL=C

cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_C_COMPILER="${CC:-gcc-12}" -DCMAKE_CXX_COMPILER="${CXX:-g++-12}" \
    -DCMAKE_CUDA_HOST_COMPILER="${CXX:-g++-12}" -DCMAKE_CUDA_COMPILER="$cuda_compiler" \
    '-DCMAKE_C_FLAGS=-march=haswell -mtune=haswell' \
    '-DCMAKE_CXX_FLAGS=-march=haswell -mtune=haswell' \
    '-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc' \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DDACAN_ENABLE_CUDA=ON -DDACAN_PORTABLE=ON \
    -DDACAN_SM75_NVFP4_PREFILL=ON -DDACAN_SM75_QSA_PREFILL=ON \
    -DDACAN_NATIVE_EXPERTS=ON -DDACAN_GGML_DIR="$ggml_dir" \
    -DDACAN_PREFILL_MMQ=OFF -DDACAN_MMQ_KQUANTS=OFF -DDACAN_Q6K_EXPERTS=OFF \
    -DDACAN_BUILD_TESTS=OFF -DDACAN_BUILD_CONVERSATION_TESTS=OFF
cmake --build "$build_dir" --target dacan --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

for archive in ggml/src/libggml-base.a ggml/src/libggml-cpu.a libdacan_kernels_cpu.a; do
    python3 "$source_dir/tools/check_isa_guard.py" "$build_dir/$archive"
done
python3 - "$build_dir/dacan" <<'PY'
import mmap
import re
import subprocess
import sys

with open(sys.argv[1], "rb") as binary, mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as image:
    for feature in (b"DACAN_SM75_NVFP4_PREFILL", b"DACAN_SM75_QSA_PREFILL"):
        if image.find(feature) == -1:
            raise SystemExit(f"SM75 release is missing {feature.decode()} support")

versions = subprocess.check_output(["readelf", "-W", "-V", sys.argv[1]], text=True)
required = {tuple(map(int, v.split("."))) for v in re.findall(r"\bGLIBC_([0-9]+(?:\.[0-9]+)+)", versions)}
if not required or max(required) > (2, 35):
    raise SystemExit("Linux SM75 release requires a glibc 2.35 or older build environment")
PY
"$build_dir/dacan" --version
