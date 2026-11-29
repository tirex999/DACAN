# DACAN (Дацан)

**English** · [Русский](README.ru.md) · [Published releases](https://github.com/tirex999/DACAN/releases) · [LGA4189 results](#lga4189-and-two-rtx-2080-ti-gpus) · [X99 results](#x99-performance-with-original-qwen38-flash-next) · [Support the project](#support-the-project)

DACAN runs Qwen3.8-Flash-Next and compatible fine-tunes such as Swift 1.5 on consumer NVIDIA GPUs with system RAM. The main model has 125B parameters and activates 6B per token. Its n-gram embedding table adds 51B parameters and its multi-token prediction layer adds 4B. DACAN includes a web chat, vision, a live monitor, and OpenAI- and Anthropic-compatible APIs. [Original model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Swift 1.5 by UkisAI](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next)

## Which build to use

| Package | Availability and hardware |
|---|---|
| Installer for Windows x64 and Linux x86-64 | Setup downloads the platform engine, image encoder and build metadata from **v0.1.42-build6**. The server and web UI come from the project checkout. The portable CUDA 13 engines include code for SM75, 80, 86, 89 and 120. [Build 6 and downloads](https://github.com/tirex999/DACAN/releases/tag/v0.1.42-build6) · [Package manifest](RELEASE.json) |
| Separate Linux SM75 engine for RTX 2080 Ti | **v0.43.3**, published 26 November 2026, fixes conversation-cache eviction by subagents. On a dual Xeon E5-2678 v3 (AVX2), a user reported that the model loaded and passed its health check, then crashed on its first inference request with an illegal AVX-512 instruction. Forcing AVX2 also crashed. The reporter confirmed build 6 worked on the same machine. [SM75 release](https://github.com/tirex999/DACAN/releases/tag/v0.43.3) · [Manifest](RELEASE.sm75.json) · [Issue #4](https://github.com/tirex999/DACAN/issues/4) |
| Linux SM75 **v0.43.5 candidate** | Prepared and tested as of 29 November 2026. The published releases page still lists v0.43.3 as the latest SM75 download. [Published releases](https://github.com/tirex999/DACAN/releases) |

The **v0.43.5 candidate** uses one Linux x86-64 executable. It selects AVX2 on Haswell and specialized AVX-512 kernels when the CPU and operating system support them. On physical Ice Lake the same executable reported `nvfp4=avx512-vnni-vbmi` and `iq_multi=avx512` in automatic mode, then `nvfp4=ggml` and `iq_multi=avx2` with `DACAN_FORCE_ISA=avx2`. Haswell under QEMU selected the AVX2 path. In the numerical tests, 128 Q8_0 rows matched the reference byte for byte, and the emulated Haswell and forced physical AVX2 runs produced byte-identical NVFP4 expert outputs. For this candidate the runtime requirements are glibc 2.35+, CUDA Runtime 13 and cuBLAS 13. Once installed, these commands show the choice without loading weights.

```sh
./dacan --version
./dacan --cpu-isa
DACAN_FORCE_ISA=avx2 ./dacan --cpu-isa
```

## LGA4189 and two RTX 2080 Ti GPUs

On 27 November 2026, DACAN **0.43.3** ran Qwen3.8-Flash-Next NVFP4 + Q8 on two 32-core Xeon Ice Lake-SP CPUs and two RTX 2080 Ti GPUs. The engine serviced one request at a time, with 48 CPU workers and speculative decoding. The sample contains 128 requests that generated 128 to 11,509 tokens each. Eight prompts were read in full. The other 120 reused part of their prompt.

Three requests in the sample read their entire input from scratch. Prefill measures newly read input tokens per second. Decode measures generated tokens per second during the generation phase.

| Input tokens | Cached | Output tokens | Prefill, tok/s | Decode, tok/s |
|---:|---:|---:|---:|---:|
| 79,317 | 0 | 651 | 1,706.3 | 67.0 |
| 423,394 | 0 | 916 | 1,702.7 | 60.9 |
| 471,018 | 0 | 3,685 | 1,628.9 | 49.7 |

Across all 128 requests, the engine generated **226,453 tokens in 3,745.062 seconds of decode (60.47 tok/s)**. Weighted decode rates by total prompt length, including cached tokens, were **67.69 tok/s** for up to 32,767 tokens (41 requests), **62.60** for 32,768–131,071 (44), **61.63** for 131,072–399,999 (3) and **54.00** for 400,000 or more (40). Each rate divides the group’s total generated tokens by its total decode time. [All 128 requests and native counters](benchmarks/long-context/ice-lake-2026-11-27.csv)

## X99 performance with original Qwen3.8-Flash-Next

The first four requests were measured on **29 November 2026 with DACAN 0.43.4**. The X99 machine used a Xeon E5-2698B v3 (Haswell, AVX2), two RTX 2080 Ti 22 GB cards and 24 engine CPU threads. The service had 121.1 GiB of system RAM available, a 1,048,576-token context window and int8 KV. The original model used NVFP4 routed experts and Q8_0 shared weights. One client submitted fresh synthetic English prompts to an already loaded model with an empty queue. All four answers returned the correct code from the first third of the prompt. The final two rows come from earlier logs on the same X99.

| Input tokens | Cached | Output tokens | Prefill, tok/s | Decode, tok/s |
|---:|---:|---:|---:|---:|
| 31,974 | 0 | 320 | 877.8 | 48.2 |
| 79,968 | 0 | 320 | 1,136.7 | 48.0 |
| 127,973 | 0 | 256 | 1,580.5 | 48.5 |
| 31,974 (fresh text after 128K) | 0 | 256 | 1,064.9 | 50.8 |
| 590,058 (archived) | 114,688 | Unrecorded | 765 | Unrecorded |
| 1,010,058 (archived) | 0 | Unrecorded | Unrecorded | Unrecorded |

**Server time to first token** for the first four rows was 36.456, 70.393, 81.023 and 30.056 seconds, respectively. The archived 590,058-token request took **633 s** in total and read 475,370 new tokens. The archived 1,010,058-token request took **1,575 s** including queueing and returned an answer. [Four measured requests, phase timings, client time to first text and prompt hashes](benchmarks/long-context/reference-results.csv)

Zusya’s archive identifies the served model as `qwen3.8-flash-next-nvfp4-q8-dacan` and omits weight-file hashes. During the million-token read, Zusya observed 850–1,090 tok/s. Dividing total input by whole-request time gives 641.3 input tokens/s. The archive has no final prefill or decode timer, output length or answer-quality score for that request. [Archived X99 observations, in Russian](docs/X99-NVFP4.ru.md)

### Reproduce a long-context test

The benchmark sizes prompts with the loaded model's tokenizer. It records cache reuse, actual output length, stop reason, speed and task-specific checks. The supplied cases cover a Python exercise, a 98,000-token document, seven identifiers in 462,000 tokens, a 500,000-token input with up to 100,000 output tokens, and a 1,000,000-token document. Results for these specific X99 tasks await completed runs. A 100,000-token request limit is an upper bound on a single answer. With this gateway's eight-token reserve and 1,048,576-token window, a 500,000-token prompt leaves 548,568 positions for output.

```sh
cd benchmarks/long-context
python3 benchmark.py --base-url http://localhost:8080 --cases 500k --long-output 100000 --output ./results-01
```

The four measured decodes above used two GPUs and had 256–320 output tokens. A sustained 100,000-token decode, 40 tok/s on one GPU with a pre-AVX2 CPU, and minimum system RAM of 48–64 GB or 128 GB each require measurements on the relevant hardware, weights and settings. [Benchmark instructions, in Russian](benchmarks/long-context/README.ru.md) · [Benchmark client](benchmarks/long-context/benchmark.py)

## Independent RTX 4090 benchmark

On 20 November, dshein-alt submitted a full strata-bench run on **one 24 GB RTX 4090**, a Core Ultra 9 285K and 128 GB DDR5. Swift 1.5 NVFP4 + Q8 on DACAN 0.1.42 reached median prefill and decode rates of **2,775.2 and 115.8 tok/s** at 14,619 input tokens, and **2,713.5 and 112.4 tok/s** at 28,831 input tokens. Each median covers three requests with zero prompt tokens reused and 256 tokens generated. [Contributor’s report](https://github.com/tirex999/DACAN/issues/2) · [Accepted benchmark and per-request counters](https://github.com/brenoperucchi/strata-bench/blob/1733b4d1db20b49391501aead47ed4f1bfd8fb20/results/2026-11-20-swift-nvfp4-4090-full-213e10f2.result.json)

## Install

**Windows 10/11 x64.** Clone the repository or download and extract the project ZIP. Run `START-HERE.bat`, choose the model, context and vision settings, then open the local address printed by setup. It installs Python if needed. For another model or a different configuration, run `SETUP.bat`. [Project ZIP](https://github.com/tirex999/DACAN/archive/refs/heads/main.zip)

**Linux x86-64.** Install an NVIDIA driver compatible with CUDA 13 (version 580 or newer). The portable build 6 Linux package targets glibc 2.35+. The installer uses Python and a local `.venv` for the CUDA libraries. Later runs of `./setup.sh` start the installed model.

```sh
git clone https://github.com/tirex999/DACAN
cd DACAN
./setup.sh
```

The published CUDA packages cover RTX 20, 30, 40 and 50 series GPUs and their workstation equivalents. Setup also recognizes Turing CMP 30HX/40HX/50HX and Ampere CMP 70HX/90HX/170HX. Check the package's GPU and CPU targets when choosing a download. For a split across two GPUs, use `--gpus 0,1`. [Multi-GPU setup](docs/MULTI_GPU.md) · [Second GPU options](docs/SECOND_GPU.md) · [Release manifest](RELEASE.json)

**To update** run `UPDATE.bat` on Windows or `./update.sh` on Linux, then start DACAN as usual. The updater follows the installer’s pinned release, preserves existing model paths and settings, and checks the engine package. For a manual installation, select an explicit tag from Releases, download the asset for your platform, and verify it using the digest published for that asset. A tagged Linux SM75 engine and the installer’s multi-architecture package have different assets. [Published downloads](https://github.com/tirex999/DACAN/releases) · [Installer pin](setup.py)

## Choose weights and memory settings

| Weights | What runs in DACAN |
|---|---|
| **Original Qwen3.8-Flash-Next, NVFP4 + Q8 (DACAN)** | The routed experts come from NVIDIA's NVFP4 checkpoint. Large shared matrices and the n-gram table use Q8_0. Small sensitive tensors retain higher precision. The expert file is 68 GB in NVFP4 or 128 GB in the separate Q8_0 variant. [Original DACAN weights](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN) |
| **Swift 1.5, NVFP4 + Q8 (DACAN)** | The routed experts were quantized from UkisAI's fine-tuned BF16 weights with the NVFP4 recipe. The shared weights use the same mixed-precision layout as the original pack. This is the pack installed by `--dacan-nvfp4`. [Swift DACAN weights](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN) |
| **Unsloth UD-Q4_K_XL** | This four-file GGUF of the original Qwen has 1,224 tensors. Its experts use Q4_K, Q5_K, Q5_1 and Q8_0, its n-gram table uses IQ4_NL, and the count of NVFP4 tensors is zero. [Pinned Unsloth files](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL) · [Running UD-Q4_K_XL](docs/UNSLOTH_Q4.md) |
| **GSQ-RCO, 2–3.5 bit** | Lighter weight options include Q2_0, IQ2_XS, IQ3_XXS and IQ3_S. Setup lists supported combinations by model family and memory budget. [Qwen weights by ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [Swift weights by UkisAI](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) |

Basalt evaluated two packs of the original Qwen on the same 100 WikiText-2 passages of 512 tokens each. It measured perplexity of **3.322 for UD-Q4_K_XL** and **3.308 for NVFP4**. Their most likely next token agreed with a Q8_0 reference at **92.16%** and **91.46%** of positions, respectively. Basalt uses Q6_K dense projections in its NVFP4 pack. DACAN uses Q8_0 for those projections. A direct quality comparison on code or long documents requires testing the DACAN pack on matched tasks. [Basalt's evaluation and pack composition](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/390876c31d906bb3f467767cb3da600b914ddc5e/README.md#quality)

For the Swift DACAN pack, use `START-HERE.bat --dacan-nvfp4` or `./setup.sh --dacan-nvfp4`. This installer option requires AVX2 and at least 80 GiB of total system RAM reported by the OS. It defaults to 131,072 context tokens and int8 KV. The download estimate is about 132 GB. If you already have the pack, use `--from-dir` with the folder containing the two model files and `pack-nvfp4`. Setup verifies the files in place. Its budgets for the listed 2–3.5 bit options range from 48 to 62 GiB. Actual RAM use depends on GPU residency, context length, KV format, n-gram table and parked conversations. [Installer settings](setup.py) · [Tensor inventory and X99 hardware, in Russian](docs/X99-NVFP4.ru.md)

### Single-GPU VRAM measurements

On 11 October 2026, DACAN 0.1.42 ran on one Linux RTX 2080 Ti 22 GB with the available VRAM limited to the amounts shown. Swift 1.5 used a 32K context, int8 KV and the default Cyrillic draft vocabulary. Once the shared weights and session buffers were allocated, the engine used remaining GPU memory for expert caching.

| Free VRAM at start | Swift IQ3_XXS | Swift NVFP4 + Q8 |
|---|---|---|
| 5.59 GiB | Did not start | Did not start |
| 7.59 GiB | 831 experts cached | Did not start |
| 11.34 GiB | 3,140 experts cached | 1,445 experts cached |
| 15.09 GiB | No measurement | 2,902 experts cached |

With the draft layer active, the initial allocation before expert caching was 5.43 GiB for IQ3_XXS and 6.78 GiB for NVFP4 + Q8. In a separate run with the draft layer disabled, IQ3_XXS started at 5.59 GiB free and NVFP4 + Q8 at 7.59 GiB free. A card driving the desktop has less free VRAM than its nameplate capacity. A shorter context or smaller draft vocabulary can free additional memory.

## Runtime settings

**Context and cache.** Build 6 exposes context size, KV format and CPU threads in the web UI. The maximum context setting is 1,048,576 tokens (1024K). The generic GSQ-RCO and Unsloth setup path sets YaRN ×4 at that size. A longer context uses more memory. Engine-setting changes wait for the current request before restarting the model. [Build 6 controls](docs/RELEASE_BUILD6.md)

**Sampling.** The installer’s chat profile uses `temperature=0.9`, `seed=7`, `top_p=0.95` and `top_k=20` with repetition, presence and frequency penalties off. Users can change these under chat settings, set defaults for other apps, pass sampling fields in an individual request, or set the `sampling` block in `dacan-<model>.json`. Existing configs can retain earlier defaults. A temperature of zero selects the most likely token. In a 135-run Swift 1.5 drawing test with two RTX 2080 Ti GPUs, 43 of 45 temperature/seed combinations gave three byte-identical answers. A restart or the first long request after startup accounted for the other two combinations. [Sampling study](https://tirex999.github.io/DACAN/temperature/pelikan-zerno/)

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Write a haiku about the sea"}],
  "temperature": 0.9, "seed": 7}'
```

**Languages.** Setup normally filters the CJK token list when using a Russian or Western-language draft vocabulary. It leaves the filter off for the CJK choice. Set `"DACAN_BAN_TOKENS": ""` in the model config’s `env` block and restart the model to disable this filter. The draft-vocabulary choices include Cyrillic, English and French.

**CPU threads.** The web UI’s CPU threads slider changes the engine pool. In a model config, `--pool-workers 31` means 31 workers plus the engine thread. Run `START-HERE.bat --calibrate` or `./setup.sh --calibrate` to measure the setting on your machine. In a two-socket 2 × 32-core test with two RTX 2080 Ti cards, NVFP4 + Q8 and 1,024 output tokens, 40–64 threads gave 73–88 tok/s across runs. At 96 and 128 threads the same setup measured 31 and 25 tok/s. [Engine options](docs/DETAILS.md)

**Several users.** The web chat’s **Users** control sets the number of concurrent slots (1–4). Each slot uses memory that would otherwise hold experts. In the 8 November 2026 build 6 test, two Xeon 8358 CPUs and two RTX 2080 Ti 22 GB GPUs generated an aggregate 90.9 and 96.2 tok/s across four clients sending short Russian prompts with 512 output tokens each (about 23–25 tok/s per client). The configured context limit was 1M. [Workload, settings and two runs](docs/MULTIUSER_BUILD6.md) · [Batching](docs/BATCHING.md)

**Model settings.** `prefill_chunk` controls the prompt chunk size, `kv_resident` controls how many KV cells remain in VRAM, and `ple_io` controls how the n-gram table is read (`direct`, `mmap` or `ram`). Parked conversations consume host RAM. Set `conversation_cache_mib` to cap their memory or zero to turn parking off. `--conversation-cache-expire-min` controls expiry, with 120 minutes in the v0.43.3 SM75 profile. A rising `skipped_parks` count indicates that the engine could not keep a snapshot within its memory constraints. [Release details](https://github.com/tirex999/DACAN/releases/tag/v0.43.3) · [Engine options](docs/DETAILS.md)

## Other measured hardware and builds

**Two RTX 2080 Ti 22 GB and two 32-core Ice Lake-SP engineering samples.** The 13 October 2026 Swift 1.5 NVFP4 + Q8 test used build 4, a two-card layer split, vision and a 524,288-token context. A Windows VM was also active. Fresh-input prefill reached 629–646 tok/s at 3,111 tokens, 1,016–1,025 at 11,156, 1,429–1,436 at 22,232, and 1,560 at 39,056. A live conversation with 289,985 new tokens reached 1,398 tok/s.

For three 1,024-token, temperature-zero responses, decode reached 77.8–78.5 tok/s for code, 66.5–67.6 for Russian and 64.5–66.4 for English. In a separate 12 October test of **Swift Q8_0** on that hardware, forcing `--pcie-frac 0` gave 72.4, 58.6 and 54.9 tok/s respectively. Build 4 with automatic selection gave 59.3–65.6, 56.7–58.5 and 53.9–56.0. [Multi-GPU configuration](docs/MULTI_GPU.md)

**CMP 170HX 64 GB.** On 25 October 2026 a contributor's unlocked GA100 card ran Swift 1.5 NVFP4 + Q8 with two Xeon E5-2686 v4 CPUs, PCIe 2.0 ×4, int8 KV and 524K context. The same prompt generated 400 tokens at temperature zero. Its 250 W power limit gave 77 tok/s with 1.9 s to the first token. At 300 W it gave 89 tok/s and 0.1 s. That particular card supported `sudo nvidia-smi -pl 300` and `sudo nvidia-smi -pm 1`. In a separate run with the clock locked, decode fell to 81 tok/s and the first token took 9 s. Use `sudo nvidia-smi -rgc` to restore automatic clocks.

## Something went wrong

If an AVX2-only Xeon loads the model and then stops on its first request, check the engine version. The Linux SM75 v0.43.3 report identifies an AVX-512 instruction on the Haswell path. For memory errors, record the model, quant, context, available VRAM and first error line reported by the server. [AVX2 report and hardware details](https://github.com/tirex999/DACAN/issues/4) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## Project, documentation and licenses

DACAN started from Strata in September 2026 and has developed independently since then. The releases distribute DACAN’s compiled engine, with the installer and server under the MIT license. The engine and image encoder incorporate llama.cpp / ggml. The license retains the copyright of Niko1221 and the Strata contributors. The model cards describe the Qwen Community License 1.0, NVIDIA Open Model License and Swift Open License v1.0 as applicable to the weights. [DACAN license and attribution](LICENSE) · [Strata](https://github.com/Niko1221/Strata) · [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)

Setup and operations guides cover the API, images, multiple GPUs, MCP integration and diagnostics. The release manifests above identify the binaries that the project publishes. [Installation](docs/INSTALL.md) · [Engine and API](docs/DETAILS.md) · [Two cards](docs/SECOND_GPU.md) · [MCP server](docs/MCP_SERVER.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Issue tracker](https://github.com/tirex999/DACAN/issues)

## Support the project

Everything here — the engine, the quants, the measurements — is made and published for free. If it helped you run a
model on your own hardware, you can say thanks with a donation.

| | address | QR |
|---|---|---|
| **YooMoney** (roubles: a YooMoney wallet or any bank card) | `4100119356331418` · [send](https://yoomoney.ru/to/4100119356331418) | <img src="docs/donate/yoomoney.svg" width="130" alt="QR YooMoney"> |
| **USDT** (TRC-20, Tron network) | `TBvoJHi7uyonSpvdH9Y6RAAXGWYVR2jeqw` | <img src="docs/donate/usdt-trc20.svg" width="130" alt="QR USDT TRC-20"> |
| **Ethereum** (ETH and Ethereum-network tokens, ERC-20) | `0x66CA7c683fbaF030b2300c918A3751209eA30dEa` | <img src="docs/donate/eth.svg" width="130" alt="QR Ethereum"> |

> ⚠️ **The network matters.** Send only Tron-network assets (USDT TRC-20, TRX) to the Tron address and only
> Ethereum-network assets to the Ethereum address. Anything sent over the wrong network is lost.

Thank you! 🙏
