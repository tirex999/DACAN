# DACAN on an RTX 4090, RTX 5080 and four CMP 90HX cards

[Русский](README.ru.md)

29 November 2026. For an 8,192-token Python input and a 192-token output budget, **4090 → 5080, K=36** had the shortest estimated request time among the three placements tested on the two RTX cards.

On that prompt, K=36 produced 2,853.5 tokens/s prefill and 185.0 tokens/s decode. Automatic K=33 produced 2,822.8 and 184.8 tokens/s. The estimated whole-request time differed by about 0.8% in this single comparison. With three 2,048-token prompts, placing the 5080 first gave the highest medians, 1,699.0 and 181.1 tokens/s.

Two Xeon E5-2680 v4 CPUs provided 28 physical cores, 56 threads and AVX2. Linux reported 251.6 GiB of usable system RAM. The RTX 4090 had 48 GiB, the RTX 5080 had 24 GiB, and each CMP had 10 GiB. Both RTX cards ran at PCIe 3.0 ×16. Pinned host-to-device copies reached 12.21 GB/s on the 5080, 1.58–1.59 GB/s on the three Gen1 ×8 CMP cards and 3.07 GB/s on the Gen1 ×16 CMP. With NVIDIA driver 610.43.03, CUDA reported peer access unavailable in all 30 GPU-to-GPU directions.

The test used Qwen3.8-Flash-Next with NVFP4 experts, Q8_0 dense weights, FP8/Q8_0 PLE and MTP. The 0.43.5 Linux binary was built from the release source for these GPUs. It contained native SM86, SM89 and SM120 CUDA images and selected AVX2. The first row used the existing 0.1.42 binary. The JSON records the hashes of both executables.

| Layer placement | Prefill at 2,048 | Decode at 2,048 | Prefill at 8,192 | Decode at 8,192 | Tokens out at 8,192 |
|---|---:|---:|---:|---:|---:|
| RTX 4090 (0.1.42) | 694.7 | 151.2 | 2376.1 | 186.4 | 114 |
| RTX 4090 | 692.9 | 157.4 | 2370.2 | 144.5 | 192 |
| RTX 5080 | 445.4 | 104.5 | 1370.7 | 125.1 | 192 |
| 4090 → 5080, auto | 1644.6 | 176.1 | 2822.8 | 184.8 | 192 |
| 4090 → 5080, K=36 | 1667.5 | 148.8 | 2853.5 | 185.0 | 192 |
| 5080 → 4090, auto | 1699.0 | 181.1 | 2462.1 | 168.1 | 192 |
| 4090 → 5080 → CMP ×1 | 760.8 | 107.9 | 718.5 | 105.1 | 192 |
| 4090 → 5080 → CMP ×4 | 236.3 | 60.8 | 287.4 | 57.3 | 192 |

Rates are in tokens/s using separate engine counters for a single active request. Each placement had one warm-up. The 2,048-token columns give medians across three distinct Python prompts. The 8,192-token columns give one identical prompt on each configuration. Every measured request reused zero prefix tokens. On the 8,192-token input the automatic RTX pair and the configurations with one and four additional CMP cards generated the same 192 tokens. The placement selection criterion on the two RTX cards was 8,192 / prefill + 192 / decode.

The short series used a 32,768-token capacity, int8 KV, RAM-backed PLE, automatic expert caching, automatic prefill and speculative depth 4. Multi-GPU runs used `--trim-stage-weights`. With the 4090 first and 5080 second, auto placement assigned layers 0–32 to the 4090 and 33–47 to the 5080. Explicit `--layer-split 36` moves three additional layers to the first GPU.

**98,000-token document.** With a 131,072-token capacity and zero prefix reuse, the selected pair read the document in 24.7 s (3968.3 tokens/s) and generated 24 tokens at 115.4 tokens/s. The entries for three identifiers began at positions 9,500, 45,800 and 81,750. The response returned all three identifiers in the requested order in this single run.

[Per-request measurements and SHA-256 hashes](measurements.json)
