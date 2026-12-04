# DACAN on an RTX 4090, RTX 5080 and four CMP 90HX cards

[Русский](README.ru.md) · [All benchmarks](../README.md)

[Long-context NVFP4 tests on RTX 5080 and RTX 4090 + 5080. Prefill, decode and answer checks](blackwell-sm120/README.md)

## Five GPU and RAM profiles

One DACAN Linux binary serves all five configurations. The rig has two Xeon E5-2680 v4 CPUs with AVX2 and 251.6 GiB of DDR4. The RTX 4090 has 48 GiB, the RTX 5080 has 24 GiB and each CMP 90HX has 10 GiB. The model uses NVFP4 experts, Q8_0 dense weights and an INT8 active KV cache.

| GPU + RAM | Expert pairs in VRAM / 24,576 | Python thinking off, prefill / decode | Python default, prefill / decode | Document prefill / decode | Retrieval |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 | 14,995 | 1,519.2 / 124.8 | 760.8 / 149.8 | 2,503.2 / 100.5 | 7/7 |
| RTX 5080 | 5,750 | 1,032.1 / 84.4 | 517.8 / 85.8 | 1,670.1 / 66.7 | 7/7 |
| RTX 4090 + RTX 5080 | 22,742 | 2,950.8 / 234.5 | 1,481.9 / 170.8 | 5,703.3 / 118.7 | 7/7 |
| RTX 4090 + RTX 5080 + 4 × CMP 90HX | 24,576 | 2,465.5 / 143.1 | 1,223.1 / 177.6 | 4,653.6 / 132.5 | 7/7 |
| 4 × CMP 90HX | 8,336 | 206.0 / 88.3 | 103.4 / 96.7 | 507.1 / 62.1 | 7/7 |

Rates are tokens per second with one client. Each row reports a Python check after tuning and one document run. Expert slots were counted after loading. Partial cache contents can change during a request. The first Python column uses the same request text with thinking disabled in the chat template, 10,060 input tokens and up to 128 output tokens. The client checks visible output and counters. The default Python request counts thinking tokens in the 128 API output tokens and the service may read the prompt again when it reaches its thinking budget. The default Python workload uses the same 10,096 input and 128 output tokens. The document workload uses 79,317 input and 384 output tokens. Every row has zero reused prefix tokens and returns the correct record key. The independent seven-record test uses 21,791 input tokens. With identical inputs the five profiles yielded 4 distinct visible-code SHA-256 hashes and 5 distinct document-answer hashes. All five profiles were also started through the normal service and checked with the Python request. The engine context window was 98,304 tokens throughout this series. After the requests the six-GPU process had 122.2 GiB of resident system memory. RSS includes resident file-backed model pages. Establishing a minimum RAM capacity requires a separate memory-capped run.

During the four-CMP run, 135 PCIe readings per board showed 01:00.0 Gen1 ×8, 02:00.0 Gen1 ×8, 03:00.0 Gen1 ×16, 81:00.0 Gen1 ×8. The JSON includes the number of non-idle observations and peak observed utilization of each board.

### Layers on RTX and CMP

| GPU | PCI | Layers | QSA | GDN | Expert slots | Process, MiB | Board free, MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CMP 90HX | 03:00.0 | 0–2 | 0 | 3 | 1,536 | 7,064 | 2,673 |
| RTX 5080 | 82:00.0 | 3–15 | 4 | 9 | 6,656 | 22,136 | 1,747 |
| CMP 90HX | 01:00.0 | 16–16 | 0 | 1 | 512 | 4,146 | 5,591 |
| CMP 90HX | 02:00.0 | 17–17 | 0 | 1 | 512 | 4,146 | 5,591 |
| CMP 90HX | 81:00.0 | 18–18 | 0 | 1 | 512 | 4,146 | 5,591 |
| RTX 4090 | 83:00.0 | 19–47 | 8 | 21 | 14,848 | 47,428 | 969 |

Layer numbers start at zero. The RTX cards run all **12 full-attention QSA layers** and the output head. The four CMP boards run 6 of the 36 recurrent GDN layers. This is the maximum with one contiguous range per GPU and all full attention on RTX. Up to three consecutive GDN layers fit before the first RTX range and three between the RTX ranges. All experts for the 36 GDN layers alone need 47.47 GiB. The four CMPs together have 40 GiB before buffers. All 48 layers are evaluated for every token. All 24,576 layer–expert pairs reside in GPU memory. Board memory was captured from the live service after the document request. A separate trace on the same ledger recorded a sum of 24,576 minimum resident pairs across the six boards and 0 bytes of expert weight transfers during prefill. KV and activations are outside these counters.

| First layer on each subsequent GPU | First GPU | Full attention on RTX | Output head | Prefill | Decode | Request wall time, s |
| --- | --- | --- | --- | --- | --- | --- |
| 2, 16, 17, 18, 19 | CMP 90HX | 12/12 | RTX 4090 | 3,738.6 | 133.4 | 24.21 |
| 28, 29, 30, 33, 36 (auto/fastest) | RTX 4090 | 10/12 | RTX 5080 | 4,815.7 | 127.1 | 19.61 |
| 2, 32, 33, 34, 35 | CMP 90HX | 12/12 | RTX 5080 | 3,291.8 | 129.7 | 27.15 |
| 3, 32, 33, 34, 35 | CMP 90HX | 12/12 | RTX 5080 | 3,178.3 | 117.0 | 28.35 |
| 28, 29, 30, 33, 35 | RTX 4090 | 11/12 | RTX 5080 | 3,372.2 | 123.8 | 26.74 |
| 29, 30, 31, 32, 35 (decode) | RTX 4090 | 11/12 | RTX 5080 | 3,380.4 | 135.0 | 26.41 |
| 3, 16, 17, 18, 19 (active) | CMP 90HX | 12/12 | RTX 4090 | 4,653.6 | 132.5 | 20.06 |

The `--spec 4` setting caps MTP at four tokens. With suffix lookup enabled the engine can verify a window of up to six tokens. The live engine reports `mtp_max=4` and `spec=6`.

Swapping the RTX boards in the pipeline also changed their layer boundaries. The layout with the head on the 5080 reached 3,178.3 / 117.0 tok/s, and the layout with the head on the 4090 reached 4,653.6 / 132.5. Both kept all 12 QSA layers on RTX and six GDN layers on the four CMPs.

In a separate CUDA-timed run on the RTX 4090 after the same prompt, QSA scoring, top-k and attention took 0.093 ms per layer per decode window. GDN convolution and recurrent update on the same card took 0.009 ms. These component averages span 366 windows. The primary throughput measurements ran with the timers disabled.

Request wall time is measured at the client. An additional request to the normal service with its standard checkpoint writes reached **4,534.5 tok/s prefill and 130.6 tok/s decode** on the same 79,317 + 384 tokens.

On the configured rig, `~/.local/bin/dacan-profile` accepts `4090`, `5080`, `pair`, `six` or `cmp4`. `dacan-profile --status` reports the process, devices, window and expert slots. `dacan-profile six --layout throughput` selects the six-card layout with the shortest measured full-request time in this series. `dacan-profile six --layout decode` selects the layout with the highest measured generation speed. The service repeat reached 134.8 tok/s for 384 output tokens. `dacan-profile six` puts all full attention back on RTX. Each profile loads the same engine binary and model.

[Five profiles, individual runs, MTP thresholds, RAM and per-board readings](hardware-profiles.json)

To repeat the measurements from the repository root, run `python3 benchmarks/mixed-gpu/reproduce.py --base-url http://127.0.0.1:18081 --output run-01`. The client creates a new output directory, saves answers, and verifies the input document SHA-256, token counts, zero prefix reuse and all seven records. [Python client](reproduce.py)

## Earlier full-residency measurements

The live DACAN service holds all **24,576 layer–expert pairs** of Qwen3.8-Flash-Next in VRAM on two Xeon E5-2680 v4 CPUs with 251.6 GiB DDR4. The model has 48 layers with 512 NVFP4 experts each, Q8_0 dense weights, FP8/Q8 PLE and INT8 KV. The previous six-GPU placement held 23,527 pairs. The separate two-RTX profile held 23,119. Measurements were taken on November 29, 2026.

| GPU | PCI | Board VRAM, MiB | Experts before | Layers after | Experts after | Expert weights, GiB | DACAN process, MiB | Free, MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RTX 4090 | 83:00.0 | 49,140 | 15,847 | 0–27 | 14,336 | 36.92 | 46,650 | 1,745 |
| RTX 5080 | 82:00.0 | 24,463 | 5,632 | 36–47 | 6,144 | 15.82 | 22,678 | 1,203 |
| CMP 90HX | 81:00.0 | 10,240 | 512 | 33–35 | 1,536 | 3.96 | 7,514 | 2,221 |
| CMP 90HX | 03:00.0 | 10,240 | 512 | 28–28 | 512 | 1.32 | 4,610 | 5,125 |
| CMP 90HX | 02:00.0 | 10,240 | 512 | 30–32 | 1,536 | 3.96 | 7,514 | 2,221 |
| CMP 90HX | 01:00.0 | 10,240 | 512 | 29–29 | 512 | 1.32 | 4,610 | 5,125 |

The before column uses the 32,768-token profile. The remaining columns are live readings for the accepted 98,304-token profile. Layer numbers are zero-based and inclusive. Expert weight sizes include device alignment. The process column also includes dense weights, buffers, model state and CUDA allocations. Free memory covers the entire board. The planner times each board at startup, so a later load may distribute the same layers differently across otherwise identical CMP boards. Before the update the RTX 4090 held **40.8 GiB of expert weights alone**. The engine reads available CUDA memory separately on each device.

The previous planner estimated cache coverage from routing frequency. On the RTX 4090 temporary prefill buffers also displaced part of the expert cache. The updated planner searches for layer boundaries that leave room for every assigned expert and private prompt buffers on each card. The allocator now accounts for the per-expert difference between the file payload (2,764,816 bytes) and its aligned device footprint (2,765,056 bytes). For a manual 28-layer assignment this recovered the last two slots on the input GPU.

### Expert transfers while reading the prompt

| Prompt tokens | Previous prefill, tok/s | New prefill, tok/s | Expert H2D before, GiB | After, GiB |
| --- | --- | --- | --- | --- |
| 8,192 | 1,856.7 | 2,391.4 | 6.06 | 0.00 |
| 16,384 | 2,698.0 | 2,881.4 | 12.12 | 0.00 |

The native A/B used the same instrumented binary with the full-placement policy disabled and enabled. In the earlier profile all the measured expert payloads went to the RTX 4090. With full placement each board recorded zero expert payload bytes from host RAM on both prompts. This counter covers prefill after model loading. KV, activations, initial weight upload and cache refill after prefill have separate lifetimes. The 8,192-token input generated 192 tokens before and 33 after the change. The fixed-output API comparison below measures decoding at the same output length.

### Python via the live API at a 32,768-token window

| Profile | Prompt | Generated | Cached | Prefill, tok/s | Decode, tok/s |
| --- | --- | --- | --- | --- | --- |
| Previous | 10,096 | 128 | 0 | 1,740.9 | 153.2 |
| New | 10,096 | 128 | 0 | 1,992.9 | 162.2 |

The previous and installed binaries each served one client with a cold prefix and the same input bytes. On a separate 21,791-token document the live profile returned **7/7** exact name–code pairs. A follow-up reused 10,091 tokens.

### Same document as the two RTX 2080 Ti reference

| System and profile | Prompt tokens read | Generated tokens | Prefill, tok/s | Decode, tok/s | Wall time, s | Code on first line |
| --- | --- | --- | --- | --- | --- | --- |
| LGA4189, 2 × RTX 2080 Ti | 79,317 | 384 | 2,127.5 | 59.2 | 43.86 | Yes |
| Six GPUs, previous placement | 79,317 | 384 | 4,461.8 | 105.7 | 21.53 | Yes |
| Six GPUs, full-placement policy | 79,317 | 384 | 4,472.7 | 94.2 | 21.93 | Yes |

The source text and chat template matched, with 79,317 fresh tokens, a 384-token output limit and temperature zero. The calibration marker appeared one third of the way through the document. A separate instance on the mixed rig used a 98,304-token window for this test, holding 23,296 pairs before and 24,576 after. There is one request per configuration. The two RTX 2080 Ti reference ran DACAN 0.43.3.

### Use of the remaining GPU memory

The 98,304-token context allocates active KV on the GPUs. All 24,576 experts stayed on the boards throughout the 79,317-token read. Across 22 prefill samples, the lowest observed free memory was 1,845 MiB on the RTX 4090 and 1,225 MiB on the RTX 5080. On the four CMP boards in PCI order the sampled minima were 5,129, 5,129, 2,233, 2,233 MiB. The GGUF file containing the PLE table is 50.67 GiB and is read from host RAM.

| Chunk, tokens | Prefill on 8,192, tok/s | Prefill on 16,384, tok/s | Resident during prefill |
| --- | --- | --- | --- |
| 4,096 | 2,281.1 | 2,672.1 | 24,576 |
| 8,192 | 1,873.7 | 2,833.8 | 24,576 |
| 8,192 | 1,830.9 | 2,847.5 | 24,576 |

These three runs used the same binary, GPUs, weights and layer boundaries (27/3/3/3/3/9 layers). Only the prefill chunk setting changed. Each run received the same fresh prompts, once per cell. With a 98,304-token window the live API measured 2,070.6 tok/s prefill and 163.4 tok/s decode on 10,096 + 128 tokens, with 7/7 document retrieval. The service now has a **98,304-token** working window.

### Decode at long context

The six-GPU profile at this stage used `--spec 4 --pipeline-windows 2 --spec-min-p 0.85`. On the 79,317-token document the first full-placement configuration accepted 198 of 559 draft tokens, versus 220 of 492 with the earlier partial placement. The confidence sweep then varied only the threshold at which MTP continues a draft on the same fixed GPU layout.

| MTP threshold | Runs | Median decode, tok/s | Accepted/offered | Answer SHA-256 |
| --- | --- | --- | --- | --- |
| 0.00 | 2 | 103.5 | 207/529, 207/532 | match |
| 0.30 | 1 | 110.9 | 203/459 | match |
| 0.50 | 1 | 118.1 | 189/341 | match |
| 0.70 | 2 | 123.7 | 169/252, 169/252 | match |

| Live API | Median prefill, tok/s | Median decode, tok/s | Holdout decode, tok/s |
| --- | --- | --- | --- |
| Before | 4,699.0 | 104.0 | 108.8 |
| After | 4,673.0 | 120.1 | 128.2 |

The medians cover two cold requests per profile, each generating 384 tokens. The holdout changed the document text and the retrieval code. Every request returned the required code on the first line. The normal request with standard checkpoints reached **4,674.0 tok/s prefill and 119.4 tok/s decode**. In the first sweep the 0.7 threshold reduced proposed tokens from 529 to 252 with the same output SHA-256. The background worker was paused for these measurements. On the 10,096 + 128 Python request the live service measured 2,368.2 and 152.1 tok/s. The seven-record retrieval test again scored 7/7. The JSON includes individual timings and output hashes.

[Per-board measurements, byte counts and SHA-256 hashes](expert-residency.json) · [Original two-RTX 2080 Ti control](../long-context/ice-lake-2026-11-29-controls.csv)

## Earlier series after the CMP compute update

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

On a separate 21,791-token document, the updated six-card profile recovered 7/7 exact name–code pairs and the RTX pair recovered 7/7. At the end of that series the service used the RTX pair. Changing back to an earlier conversation restored 5361 tokens from RAM. The service passed the document check again after restart. The timings above are single runs per prompt and configuration.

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
