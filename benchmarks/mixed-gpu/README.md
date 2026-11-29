# DACAN on an RTX 4090, RTX 5080 and four CMP 90HX cards

[Русский](README.ru.md)

## After the CMP compute update

The November 29, 2026 runs use two Xeon E5-2680 v4 processors, 251.6 GiB of registered DDR4, one RTX 4090 (48 GiB), one RTX 5080 (24 GiB), and four CMP 90HX cards (10 GiB each). All before and after measurements in this section were taken after the same reboot. The model uses NVFP4 experts, Q8_0 dense weights and FP8/Q8 PLE. The configured context was 32,768 tokens.

The measured CPU-to-GPU transfers reached 1.6–3.1 GB/s on the CMP cards and 10.4–12.4 GB/s on the RTX cards. The planner now prices the transfer needed when prompt buffers displace resident experts. It can also fund those buffers from free VRAM on individual stages. On the six-card benchmark the selected layer boundaries were 28,31,36,40,43 before and 33,34,35,36,37 after. With the new placement and the earlier all-loan sizing rule the prompt block was 1,024 tokens. Accounting for free stage memory brought it to 8192 tokens.

### Native Python code prompts

Each row is one run with a cold conversation prefix, greedy decoding and a 192-token generation limit. The hash in the run data identifies the exact generated token sequence. The production build includes a subsequent log formatting fix. Both binary hashes are in the run data.

| Placement | Input | Output | Prefill, tok/s | Decode, tok/s |
|---|---:|---:|---:|---:|
| Six GPUs before | 2048 | 192 | 445.2 | 131.5 |
| Six GPUs after | 2048 | 192 | 1173.6 | 176.9 |
| RTX pair before | 2048 | 192 | 1533.0 | 155.0 |
| RTX pair, two verification windows | 2048 | 192 | 1519.2 | 176.5 |
| Six GPUs before | 8192 | 192 | 554.4 | 141.8 |
| Six GPUs after | 8192 | 158 | 1859.0 | 189.5 |
| RTX pair before | 8192 | 114 | 2861.6 | 183.6 |
| RTX pair, two verification windows | 8192 | 114 | 2863.7 | 190.0 |

For the six-card 2,048-token test the two engines returned exactly the same 192 tokens. On the 8,192-token input the updated engine reached its end-of-sequence token earlier. The four chat API records below have the same answer length; their token sequences can differ.

### Production chat API

The background TokenForge worker was paused for these four measurements and restarted afterwards. The same Python prompt was submitted with a cold prefix and a 128-token answer limit on each profile. Prefill and decode are reported by the server. Wall time includes the entire client request.

| Mode | Input | Output | Prefill, tok/s | Decode, tok/s | Wall time, s |
|---|---:|---:|---:|---:|---:|
| Six GPUs before | 10096 | 128 | 582.5 | 136.6 | 18.16 |
| Six GPUs after | 10096 | 128 | 1749.0 | 154.0 | 6.55 |
| RTX pair before | 10096 | 128 | 2214.5 | 170.0 | 5.24 |
| RTX pair after | 10096 | 128 | 2260.2 | 161.3 | 5.19 |

Three distinct follow-ups per profile reused at least 10,000 prompt tokens each. Median client latency on six GPUs was 2.41 s before and 1.81 s after. On the RTX pair the corresponding medians were 1.22 s and 1.75 s. The original measurements with the background worker active are included in the run data.

Document retrieval used an inventory with seven signed release records interspersed among 590 entries. Each test used exactly the same prompt. End-to-end times include each model answer up to its natural stopping point.

| Ledger run | Exact records | Answer tokens | Wall time, s |
|---|---:|---:|---:|
| Six GPUs before | 7/7 | 275 | 22.48 |
| Six GPUs after | 7/7 | 267 | 14.72 |
| RTX pair before | 7/7 | 273 | 8.11 |
| RTX pair after | 7/7 | 257 | 7.42 |

The final RTX pair uses 2 verification window(s). On the same new engine, three cached follow-ups took a median of 1.75 s with one window and 1.75 s with two. Both settings recovered all seven document codes.

On a separate 21,791-token document, the updated six-card profile recovered 7/7 exact name–code pairs and the RTX pair recovered 7/7. The final production service uses the RTX pair. Changing back to an earlier conversation restored 5361 tokens from RAM. The service passed the document check again after restart. The timings above are single runs per prompt and configuration.

[All run records, token hashes and binary hashes](post-reboot.json)

## Before the CMP update

On the 8,192-token input the original and updated six-GPU modes produced the same 192 output tokens. With a two-card limit the engine selected the RTX 4090 and RTX 5080. The pair stopped at 114 tokens on this input.

| Placement | Prefill, tok/s | Decode, tok/s | Output tokens |
|---|---:|---:|---:|
| All six GPUs, previous placement | 288.3 | 57.3 | 192 |
| All six GPUs, updated placement | 941.3 | 138.6 | 192 |
| Two RTX GPUs, updated placement | 2859.1 | 183.6 | 114 |

The production service uses the RTX pair. The cold chat API requests below use identical text and a 128-token output limit. The two throughput columns use the API timing fields. Wall time is measured by the client.

| Service | Input tokens | Output tokens | Prefill, tok/s | Decode, tok/s | Wall time, s |
|---|---:|---:|---:|---:|---:|
| 4090 · 0.1.42 | 5366 | 128 | 1333.8 | 118.1 | 4.99 |
| 2 RTX · updated | 5366 | 128 | 1920.3 | 166.0 | 3.48 |
| 6 GPU · updated | 5366 | 128 | 847.7 | 120.8 | 7.26 |
| 4090 · 0.1.42 | 10096 | 128 | 1480.9 | 123.4 | 7.73 |
| 2 RTX · updated | 10096 | 128 | 2211.0 | 170.4 | 5.24 |
| 6 GPU · updated | 10096 | 128 | 876.6 | 120.2 | 12.49 |

Conversation parking has an 8 GiB budget and eight slots. The earlier 20 GiB reserve consumed this entire budget. The updated default reserves one eighth of the budget, capped at 20 GiB. This server reserves 1 GiB and has 7 GiB for snapshots. The engine log timed the 5361-token snapshot restore at 47.2 ms. For the full warm-prefix request and its 96-token answer, the client measured 1.22 s before the update and 1.68 s after.

On the production profile a follow-up reused 10091 tokens. Returning to another conversation reused 5361 tokens. After restarting the service we verified the exact code retrieved from a document. The configured context was 32,768 tokens. [Run data and hashes](engine-comparison.json)

## Original measurements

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
