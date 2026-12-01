# DACAN (Дацан)

**English** · [Русский](README.ru.md) · [Published releases](https://github.com/tirex999/DACAN/releases) · [LGA4189 results](#lga4189-and-two-rtx-2080-ti-gpus) · [X99 benchmarks on DDR3!](#x99-benchmarks-on-ddr3) · [Support the project](#support-the-project)

**[DACAN 0.46](https://github.com/tirex999/DACAN/releases/tag/v0.46)** selects native NVFP4 for prefill on the RTX 5080. This release adds expert placement based on available VRAM, concurrent chat tabs, search with provider fallback and token accounting. In one pre-release Linux run on RTX 4090 + RTX 5080, `auto` read 101,128 uncached tokens at **4,436.7 tok/s** and generated 2,766 tokens at **105.3 tok/s**. [All changes and RTX 5080 comparisons](docs/RELEASE_046.md)

> [!IMPORTANT]
> **ON TWO GPUS ALWAYS SET `"parallel": 0`. ONLY EXPERIMENT WITH REQUEST BATCHING ON SYSTEMS WITH FOUR OR MORE GPUS. WE HAVE NOT TESTED REQUEST BATCHING ON FOUR OR MORE GPUS.**
>
> With `--layer-split auto` both cards still process one request together. The next client waits in the queue. [500K and 1M context, KV in RAM and launch parameters](#engine-options)

**DACAN quantized weights on Hugging Face (NVFP4 + Q8)**

- [Qwen3.8-Flash-Next](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN) · [All Qwen files](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN/tree/main) · [Qwen NVFP4 experts](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN/blob/main/Qwen3.8-Flash-Next-NVFP4-experts.bin) — the original model used for the LGA4189 and X99 DDR3 benchmarks.
- [Swift 1.5](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN) · [All Swift files](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN/tree/main) · [Swift NVFP4 experts](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN/blob/main/Swift-1.5-Qwen3.8-Flash-Next-NVFP4-experts.bin) — the fine-tune installed by `--dacan-nvfp4`.

DACAN runs Qwen3.8-Flash-Next and compatible fine-tunes such as Swift 1.5 on consumer NVIDIA GPUs with system RAM. The main model has 125B parameters and activates 6B per token. Its n-gram embedding table adds 51B parameters and its multi-token prediction layer adds 4B. DACAN includes a web chat, vision, a live monitor, and OpenAI- and Anthropic-compatible APIs. [Original model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Swift 1.5 by UkisAI](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next)

DACAN grows out of the Strata project and distributes its engine as a compiled executable. The installer and server use the MIT license. [Project history and credits](#project-documentation-and-licenses)

On dual-socket **LGA4189 with two RTX 2080 Ti GPUs**, DACAN read **79,317 uncached tokens at 2,127.5 tok/s** on 29 November. Two separate 512-token Python responses decoded at **81.6 and 83.5 tok/s**. On the **DDR3-based X99 system** with an Intel Xeon E5-2698B v3 and two GeForce RTX 2080 Ti GPUs with 22 GiB each, DACAN read a 127,973-token input at **1,580.5 tok/s** and generated a 256-token answer at **48.5 tok/s**. Both systems ran original Qwen3.8-Flash-Next **NVFP4 + Q8**. [LGA4189 results](#lga4189-and-two-rtx-2080-ti-gpus) · [X99 benchmarks on DDR3!](#x99-benchmarks-on-ddr3)

> [!TIP]
> **For agent workloads with multiple long conversations, we recommend 256 GB of system RAM.** One inference slot serves one request at a time. While an agent waits for a tool or its next turn, DACAN can park its conversation state in RAM. When the agent resumes, the engine restores the shared prefix and processes only new tokens. More RAM allows a larger cache budget and more conversations ready to resume. Capacity depends on history lengths, the configured budget and free memory. One slot can use many CPU threads.
>
> On the LGA4189 system on 29 November, DACAN restored **174,453 tokens in 267.5 ms**, then read 1,361 new tokens. Time to first output token was **4.365 s**. Another conversation restored **13,646 tokens in 40.5 ms**. At the time of observation, 15 parked conversations occupied **49.5 GiB** of a 90 GiB budget. [Phase counters for the two switches](benchmarks/long-context/ice-lake-conversation-cache.csv)

Use the bottom navigation to switch between the chat, telemetry, request journal and system settings. The web chat includes a model status indicator and a live performance monitor. [Desktop preview](docs/ui/chat-desktop.webp) · [Mobile preview](docs/ui/chat-mobile.webp)

Open `/#monitor` for prefill and decode traces, device inventory, context and cache. The request journal at `/#requests` shows durations and token counts from server metrics. The optional `/api-monitor` also shows captured request bodies when enabled. The previews use sample data. [Engine telemetry](docs/ui/engine-monitor.webp) · [Request journal](docs/ui/request-journal.webp)

**Multiple chats.** New chat opens a tab. Submit work in another tab while an answer is streaming. Each tab keeps its own history, draft, Stop button and tool permissions. A single-slot engine serves the submitted requests in queue order.

**API usage.** In **Monitor → Context and cache → Conversation cache**, the server shows uncached input tokens, output tokens and their estimated cost since startup. Open **API rates** to set shared USD prices per million tokens. Both default to zero, and changes immediately reprice that period. [Usage accounting](docs/DETAILS.md#api-usage-estimate)

**Setup and tools.** Choose **Set up DACAN** in a new chat for recommendations based on the installation's hardware and supported settings. Review the current and proposed values before saving. **Internet search** tries DuckDuckGo first, switches to Exa if web results are unavailable, opens public HTTPS links in your message and can look up current city weather through Open-Meteo. **SSH** enables diagnostics on the owner's selected host profile. Both checkboxes start off in every new chat. [Configure chat access](docs/DETAILS.md#web-chat-access)

## Which build to use

| Build | Status on 1 December 2026 |
|---|---|
| **`v0.46`** | Recommended portable engine and image encoder. CUDA 13, SM75/80/86/89/120 and dedicated SM120a Blackwell kernels. [Download](https://github.com/tirex999/DACAN/releases/tag/v0.46) · [Manifest](RELEASE.json) · [Changes](docs/RELEASE_046.md) |
| `v0.1.42-build6` | **Previous portable Windows and Linux packages.** Setup downloads the engine, image encoder and build metadata for the platform. The server and web UI come from the checkout. The portable CUDA 13 engines include SM75, 80, 86, 89 and 120. [Published build 6](https://github.com/tirex999/DACAN/releases/tag/v0.1.42-build6) · [Package manifest](https://github.com/tirex999/DACAN/blob/d9ea9807baf986fdcb83d312fbd82f03995e25b3/RELEASE.json) |
| `v0.43.3` | **Previous Linux SM75 release**, published 26 November, with a fix for subagents evicting their parent’s conversation cache. A user with dual AVX2-only Xeon E5-2678 v3 CPUs reported a successful model load and health check, followed by an illegal AVX-512 instruction (SIGILL) on the first request. The crash also occurred with forced AVX2. Build 6 worked on that machine. [Release](https://github.com/tirex999/DACAN/releases/tag/v0.43.3) · [Manifest](https://github.com/tirex999/DACAN/blob/6a15846848ab1298b648d7c8e8ad9d6c3b92d6d2/RELEASE.sm75.json) · [Issue #4](https://github.com/tirex999/DACAN/issues/4) |
| `0.43.4` | **Unpublished build measured on physical X99.** The four 29 November model runs used an AVX2 Xeon E5-2698B v3 and two RTX 2080 Ti cards. [X99 benchmarks on DDR3!](#x99-benchmarks-on-ddr3) |
| `v0.43.5` | **Previous dedicated Linux SM75 release.** One executable selected AVX-512 on physical Ice Lake, ran in forced AVX2 mode on that same CPU, and selected AVX2 automatically under QEMU Haswell. On 30 November, two physical Xeon E5-2678 v3 CPUs with DDR3 ran Swift 1.5 on this release. [X99 workload and results](#swift-15-on-x99-with-two-rtx-2080-ti-gpus) [Download v0.43.5 and verify its checksum](https://github.com/tirex999/DACAN/releases/tag/v0.43.5) |

The **v0.43.5 release** uses one Linux x86-64 executable. It selects AVX2 on Haswell and specialized AVX-512 kernels when the CPU and operating system support them. On physical Ice Lake the same executable reported `nvfp4=avx512-vnni-vbmi` and `iq_multi=avx512` in automatic mode, then `nvfp4=ggml` and `iq_multi=avx2` with `DACAN_FORCE_ISA=avx2`. Haswell under QEMU selected the AVX2 path. In the numerical tests, 128 Q8_0 rows matched the reference byte for byte, and the emulated Haswell and forced physical AVX2 runs produced byte-identical NVFP4 expert outputs. For this release the runtime requirements are glibc 2.35+, CUDA Runtime 13 and cuBLAS 13. Once installed, these commands show the choice without loading weights.

```sh
./dacan --version
./dacan --cpu-isa
DACAN_FORCE_ISA=avx2 ./dacan --cpu-isa
```

## LGA4189 and two RTX 2080 Ti GPUs

This system has two 32-core Xeon Ice Lake-SP CPUs and two RTX 2080 Ti GPUs. On 27 and 29 November it ran original Qwen3.8-Flash-Next NVFP4 + Q8 on DACAN **0.43.3**, executable SHA-256 prefix `b287b2d8`. The public 0.43.3 executable has prefix `f98eda5a`. On 29 November the engine reported a 1,048,576-token window, int8 KV, one slot and 47 CPU workers plus the main engine thread. [Public 0.43.3 manifest](https://github.com/tirex999/DACAN/blob/6a15846848ab1298b648d7c8e8ad9d6c3b92d6d2/RELEASE.sm75.json)

| Date and workload | Input tokens | Cached | Output tokens | Prefill, tok/s | Decode, tok/s |
|---|---:|---:|---:|---:|---:|
| 29 November · document with one marker | 79,317 | 0 | 384 | **2,127.5** | **59.2** |
| 29 November · seven-needle document | 462,000 | 0 | 152 | **1,735.2** | **59.1** |
| 29 November · Python, first request | 452 | 0 | 512 | 255.1 | **81.6** |
| 29 November · Python, second request | 452 | 0 | 512 | 174.2 | **83.5** |
| 29 November · repeat of the 3 November Python task | 91 | 0 | 512 | 90.6 | 74.3 |
| 27 November · production request | 79,317 | 0 | 651 | 1,706.3 | 67.0 |
| 27 November · production request | 423,394 | 0 | 916 | 1,702.7 | 60.9 |
| 27 November · production request | 471,018 | 0 | 3,685 | 1,628.9 | 49.7 |

**29 November controls.** One client submitted five requests in sequence, each to an idle slot. The 79,317-token document took **37.281 s** to read, and the answer correctly returned the marker from the first third. The 462,000-token document took **266.249 s** to read. The answer ended naturally and returned all seven identifiers with **5 of 7** codes matched correctly. An earlier CT200 build retrieved **7 of 7** from a different 461,866-token document on 5 October. All three November Python responses reached their 512-token cap. The runs measured decode throughput and did not include functional tests of the programs. [Five requests, first-token timings and prompt hashes](benchmarks/long-context/ice-lake-2026-11-29-controls.csv)

**29 November production traffic.** For **492** completed requests starting between 11:46 and 14:59 Moscow time, server counters matched the native engine log. The engine processed **4,295,876 new input tokens** and generated **430,863 output tokens**, with weighted rates of **1,061.2 tok/s prefill** and **61.46 tok/s decode**. Of those requests, 487 reused part of their input. Each rate uses time spent in its own phase. [All 492 requests and cache counts](benchmarks/long-context/ice-lake-2026-11-29-traffic.csv)

**Earlier controlled runs.** The engine read **79,395 new tokens at 1,971.9 tok/s** on 3 November and **79,401 at 2,022.8 tok/s** on 10 November. Both returned the correct marker. A Python task asking for an aiohttp downloader with retries and SQLite reached **84.1 and 84.4 tok/s** on 3 November. A separate 10 November run reached **98.5 tok/s**, generating 512 tokens in 5.1995 s of decode (**71.1 tok/s** over the whole HTTP request). These runs used earlier 0.1.42 executables. [Historical phase counters and executable hashes](benchmarks/long-context/ice-lake-november-reference.csv)

On 27 November, eight of 128 requests read the whole prompt and 120 reused part of it. The sample generated **226,453 tokens in 3,745.062 s of decode (60.47 tok/s)**. Weighted decode by total input length was **67.69 tok/s** up to 32,767 tokens (41 requests), **62.60** for 32,768–131,071 (44), **61.63** for 131,072–399,999 (3) and **54.00** for 400,000 or more (40). In a separate 8 November build 6 test, two Xeon 8358 CPUs and two 22 GiB RTX 2080 Ti GPUs served four short Russian prompts with 512 output tokens per client. Two runs delivered **90.9 and 96.2 tok/s in aggregate** including request admission, about 23–25 tok/s per client. [27 November CSV](benchmarks/long-context/ice-lake-2026-11-27.csv) · [Four-client test](docs/MULTIUSER_BUILD6.md)

<a name="x99-performance-with-original-qwen38-flash-next"></a>

## X99 benchmarks on DDR3!

The first four requests were measured on **29 November 2026 with DACAN 0.43.4**, a 1,048,576-token context window and int8 KV. The original model used NVFP4 routed experts and Q8_0 shared weights. One client submitted fresh synthetic English prompts to an already loaded model with an empty queue. All four answers returned the correct code from the first third of the prompt. The final two rows come from earlier logs on the same X99.

The **X99 test rig has 128 GB of DDR3 RAM** and an Intel Xeon E5-2698B v3 (Haswell, AVX2). The container reported 121.1 GiB of system RAM, 16 CPU cores and 24 logical CPUs. The engine was configured for 24 CPU threads. The two NVIDIA GeForce RTX 2080 Ti GPUs had 22 GiB of VRAM each and were connected by NVLink.

| Input tokens | Cached | Output tokens | Prefill, tok/s | Decode, tok/s |
|---:|---:|---:|---:|---:|
| 31,974 | 0 | 320 | 877.8 | 48.2 |
| 79,968 | 0 | 320 | 1,136.7 | 48.0 |
| 127,973 | 0 | 256 | 1,580.5 | 48.5 |
| 31,974 (fresh text after 128K) | 0 | 256 | 1,064.9 | 50.8 |
| 590,058 (archived) | 114,688 | Unrecorded | 765 | Unrecorded |
| 1,010,058 (archived) | 0 | Unrecorded | 850–1,090 during reading | Unrecorded |

**Server time to first token** for the first four rows was 36.456, 70.393, 81.023 and 30.056 seconds, respectively. The archived 590,058-token request took **633 s** in total and read 475,370 new tokens. The archived 1,010,058-token request took **1,575 s** including queueing and returned an answer. [Four measured requests, phase timings, client time to first text and prompt hashes](benchmarks/long-context/reference-results.csv)

Zusya’s archive identifies the served model as `qwen3.8-flash-next-nvfp4-q8-dacan` and omits weight-file hashes. For the million-token request, 850–1,090 tok/s is the observed range during reading. The final mean prefill rate is unknown. Dividing total input by whole-request time gives 641.3 input tokens/s. The archive has no final prefill or decode timer, output length or answer-quality score for that request. [Archived X99 observations, in Russian](docs/X99-NVFP4.ru.md)

### Swift 1.5 on X99 with two RTX 2080 Ti GPUs

On 30 November 2026 a second X99 system with **two Xeon E5-2678 v3 CPUs, DDR3-1333 and two 22 GiB RTX 2080 Ti GPUs** ran DACAN 0.43.5 and Swift 1.5 NVFP4 + Q8. One client issued one request at a time. Python used 10,060 input and 128 output tokens, and the document used 79,317 input and 384 output tokens. Every run had `cache_n=0`. Both GPUs operated at PCIe Gen3 ×16 under load.

| Context and setting | Python prefill / decode, tok/s | Document prefill / decode, tok/s |
|---|---:|---:|
| 131,072, `parallel=2`, first control | 950.5 / 25.8 | 1,458.6 / 27.3 |
| 131,072, `parallel=0` | 967.2 / 39.4 | 1,581.5 / 49.1 |
| 131,072, `parallel=2`, repeat control | 949.5 / 22.9 | 1,079.2 / 26.4 |
| 1,048,576, `parallel=0`, YaRN ×4, int8 KV in RAM | 909.0 / 30.9 | 1,473.8 / 46.5 |

At a 131,072-token context, serving requests sequentially increased single-request decode by 53% on Python and 80% on the document relative to the first control. Decode returned to the original range in the repeat control. The document marker was retrieved in all four runs. [Per-request measurements](benchmarks/long-context/x99-ddr3-swift-2026-11-30.csv)

### Reproduce a long-context test

The benchmark sizes prompts with the loaded model's tokenizer. It records cache reuse, actual output length, stop reason, speed and task-specific checks. The supplied cases cover a Python exercise, a 98,000-token document, seven identifiers in 462,000 tokens, a 500,000-token input with up to 100,000 output tokens, and a 1,000,000-token document. Results for these specific X99 tasks await completed runs. A 100,000-token request limit is an upper bound on a single answer. With this gateway's eight-token reserve and 1,048,576-token window, a 500,000-token prompt leaves 548,568 positions for output.

```sh
cd benchmarks/long-context
python3 benchmark.py --base-url http://localhost:8080 --cases 500k --long-output 100000 --output ./results-01
```

The four measured decodes above used two GPUs and had 256–320 output tokens. A sustained 100,000-token decode, 40 tok/s on one GPU with a pre-AVX2 CPU, and minimum system RAM of 48–64 GB or 128 GB each require measurements on the relevant hardware, weights and settings. [Benchmark instructions, in Russian](benchmarks/long-context/README.ru.md) · [Benchmark client](benchmarks/long-context/benchmark.py)

With all six GPUs, the updated build raised prefill from 288.3 to 941.3 tok/s and decode from 57.3 to 138.6 tok/s on 8,192 input tokens and the same 192 output tokens. The production service uses the RTX pair.

On the mixed rig we tested **five configurations** with a 48 GiB RTX 4090, 24 GiB RTX 5080 and four CMP 90HX boards. The active profile places all 12 full-attention layers on RTX and all 24,576 expert pairs in VRAM. The normal service reached **4,534.5 tok/s prefill and 130.6 tok/s decode** on a cold 79,317 + 384-token request. [Five profiles, Python, seven-record retrieval and per-board results](benchmarks/mixed-gpu/README.md)

[Long-context NVFP4 tests on RTX 5080 and RTX 4090 + 5080. Prefill, decode and answer checks](benchmarks/mixed-gpu/blackwell-sm120/README.md)

## Independent RTX 4090 benchmark

On 20 November, dshein-alt submitted a full strata-bench run on **one 24 GB RTX 4090**, a Core Ultra 9 285K and 128 GB DDR5. Swift 1.5 NVFP4 + Q8 on DACAN 0.1.42 reached median prefill and decode rates of **2,775.2 and 115.8 tok/s** at 14,619 input tokens, and **2,713.5 and 112.4 tok/s** at 28,831 input tokens. Each median covers three requests with zero prompt tokens reused and 256 tokens generated. The report identifies the engine as `DACAN 0.1.42` and omits its build number and executable hash. [Contributor’s report](https://github.com/tirex999/DACAN/issues/2) · [Accepted benchmark and per-request counters](https://github.com/brenoperucchi/strata-bench/blob/1733b4d1db20b49391501aead47ed4f1bfd8fb20/results/2026-11-20-swift-nvfp4-4090-full-213e10f2.result.json)

## Install

The portable packages require an x86-64 CPU with AVX2 and a compatible NVIDIA card. Supported Turing cards include the RTX 2060, 2070, 2080 and 2080 Ti, Titan RTX and Quadro RTX. The current package also supports RTX 30, 40 and 50 series workstation and consumer cards. CMP mining cards have narrower PCIe links, which can increase model load and expert transfer times. A single card or a pair of supported cards can run the model.


**Windows 10/11 x64.** Clone the repository or download and extract the project ZIP. Run `START-HERE.bat`, choose the model, context and vision settings, then open the local address printed by setup. It installs Python if needed. For another model or a different configuration, run `SETUP.bat`. [Project ZIP](https://github.com/tirex999/DACAN/archive/refs/heads/main.zip)

**Linux x86-64.** Install an NVIDIA driver compatible with CUDA 13 (version 580 or newer). The portable build 6 Linux package targets glibc 2.35+, as provided by Ubuntu 22.04 or later, Debian 12 and Fedora 36 or later. The installer uses Python and a local `.venv` for the CUDA libraries. Later runs of `./setup.sh` start the installed model.

```sh
git clone https://github.com/tirex999/DACAN
cd DACAN
./setup.sh
```

The published CUDA packages cover RTX 20, 30, 40 and 50 series GPUs and their workstation equivalents. Setup also recognizes Turing CMP 30HX/40HX/50HX and Ampere CMP 70HX/90HX/170HX. Check the package's GPU and CPU targets when choosing a download. For a split across two GPUs, use `--gpus 0,1`. [Multi-GPU setup](docs/MULTI_GPU.md) · [Second GPU options](docs/SECOND_GPU.md) · [Release manifest](RELEASE.json)

The Linux installer checks for Python 3.10+ with `venv` and, when needed, asks to install it through apt, dnf or pacman with sudo. The CUDA 13 libraries are installed into the project’s `.venv`. For a local Swift pack, for example, run `START-HERE.bat --from-dir D:\models\DACAN` on Windows or `./setup.sh --from-dir ~/models/DACAN` on Linux. Setup checks the files by SHA-256 once in their existing directory. Choosing the model and pressing Enter at the folder prompt downloads it from Hugging Face.

### Update an existing installation

**To update** run `UPDATE.bat` on Windows or `./update.sh` on Linux, then start DACAN as usual. The updater follows the installer’s pinned release, preserves existing model paths and settings, and checks the engine package. For a manual installation, select an explicit tag from Releases, download the asset for your platform, and verify it using the digest published for that asset. A tagged Linux SM75 engine and the installer’s multi-architecture package have different assets. [Published downloads](https://github.com/tirex999/DACAN/releases) · [Installer pin](setup.py)

A Git checkout updates through `git pull`. A ZIP installation uses the repository archive. Setup preserves the downloaded weights, model paths, and existing settings as it updates the engine. It migrates old model directories to `DACAN-data` and old configuration names to `dacan-<model>.json`. If the update scripts are missing, or your ZIP predates 19 October 2026, update the checkout with `git pull` or unpack the current project ZIP over the existing installation once. You can then use the normal updater.

## Choose weights and memory settings

| Weights | What runs in DACAN |
|---|---|
| **Original Qwen3.8-Flash-Next, NVFP4 + Q8 (DACAN)** | The routed experts come from NVIDIA's NVFP4 checkpoint. Each group of 16 E2M1 weights shares an FP8 scale. Large shared matrices and the n-gram table use Q8_0. Small sensitive tensors retain higher precision. The expert file is 68 GB in NVFP4 or 128 GB in the separate Q8_0 variant. [Original DACAN weights](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN) |
| **Swift 1.5, NVFP4 + Q8 (DACAN)** | The routed experts were quantized from UkisAI's fine-tuned BF16 weights with the NVFP4 recipe. The shared weights use the same mixed-precision layout as the original pack. This is the pack installed by `--dacan-nvfp4`. The same repository also offers Q8_0 experts. [Swift DACAN weights](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN) |
| **Unsloth UD-Q4_K_XL** | This four-file GGUF of the original Qwen has 1,224 tensors. The experts’ gate and up projections use Q4_K or Q5_K, their down projections use Q5_1 or Q8_0, and the n-gram table uses IQ4_NL. The count of NVFP4 tensors is zero. [Pinned Unsloth files](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL) · [Running UD-Q4_K_XL](docs/UNSLOTH_Q4.md) |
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

For IQ3_XXS with the draft layer enabled, the initial allocation included 3.17 GiB for dense weights, 0.82 GiB for the draft layer and 0.56 GiB for the 32K session and KV cache, plus CUDA buffers. At 5.59 GiB free, the failed IQ3_XXS run was short by 803 MiB. At 7.59 GiB free, the failed NVFP4 + Q8 run was short by 211 MiB. At 7.59 and 11.34 GiB free, the successful IQ3_XXS expert caches used 1.37 and 5.12 GiB. The two successful NVFP4 + Q8 caches used 3.72 and 7.47 GiB.

With drafting disabled, initial allocation fell to 4.61 GiB (IQ3_XXS) and 5.95 GiB (NVFP4 + Q8), leaving room for 327 and 369 experts in the 5.59 and 7.59 GiB cases respectively. The desktop may use 0.3–1 GB on a display GPU. With IQ3_S, `--draft-vocab en` saves about 60 MiB relative to the Cyrillic vocabulary. If the log reports `the draft head does not fit` or `no VRAM is left for the expert cache`, a shorter context also reduces the KV allocation. The October test covered IQ3_XXS and NVFP4 + Q8. It measured free VRAM by reserving the remainder of one physical card with a second process.

## Engine options

### How to enable 500K and 1M context

Qwen3.8-Flash-Next and Swift 1.5 have an original context of 262,144 tokens. For a longer window, set the context limit and YaRN position scale. Enable KV streaming with `--kv-resident 32768` to hold the active request’s full attention keys and values in pinned system RAM. The GPU retains a working window of up to 32,768 cells per layer for attention. The unit is KV cells per layer.

| Combined input and output window | Native engine arguments |
|---|---|
| 524,288 tokens | `--max-context 524288 --rope-scaling yarn --rope-scale 2 --kv int8 --kv-resident 32768` |
| 1,048,576 tokens | `--max-context 1048576 --rope-scaling yarn --rope-scale 4 --kv int8 --kv-resident 32768` |

**Make the setting persistent.** Set top-level `"parallel": 0` in the model JSON that your service starts. In its existing `args` array, replace the values for the options in the chosen row. Each flag and value is a separate array element, for example `"--kv-resident", "32768"`. Keep the other model arguments and restart the service. Verify `loaded=true` and `max_context` at `/health`, `engine.kv_resident=32768` at `/metrics`, and both RoPE arguments on the running engine process.

With exactly 1,000,000 input tokens, the 1,048,576-token window leaves 48,568 tokens for output after eight reserved positions. For agents that rotate through several long conversations, we recommend 256 GB of system RAM. The budget available to park idle conversations depends on the model weights, active KV and free memory. The `--conversation-cache-*` settings control that separate budget. [Reproducible long-document benchmark](benchmarks/long-context/README.ru.md)

**Operator or agent check.** Confirm the service reads the saved JSON. On two GPUs verify both GPU indices, `"parallel": 0` and the absence of `--batch` on the engine command line. Send one fresh document and record `prompt_n`, `cache_n`, `predicted_n`, `prompt_per_second` and `predicted_per_second` from the API response. Repeat the checks after a normal service restart.

### Two-GPU launch parameters

The left column gives example values from a two-GPU launch. File paths, CPU workers and memory budgets depend on the installation.

| Parameter | Effect |
|---|---|
| `--serve` | Starts the native engine in server mode. The installed HTTP gateway starts this process and accepts client requests. |
| `--pack DIR` · `--native FILE` · `--ple-gguf FILE` | Model pack directory, dense GGUF weights and the separate PLE n-gram table. Use matching files for the selected model and quantization. |
| `--gpu 0,1` · `--layer-split auto` | The first selects visible GPUs by index. The second assigns model layers across them. Both GPUs can work on one request with `"parallel": 0`. |
| `"parallel": 0` · `--batch N` | `parallel` is a top-level field in `dacan-<model>.json`. At zero, the gateway serves one request at a time and starts the engine without `--batch`. Other clients wait in the queue. |
| `--pipeline-windows 2` | Overlaps work on one conversation across two layer-split GPUs. `0` disables overlap, `1` applies it to short prompt reads, and `2` also applies it during decode. |
| `--prefill auto` | Chooses the prompt chunk size to fit the available buffers. The engine reads a long document in successive chunks. |
| `--expert-profile FILE` · `--expert-cache auto` | The profile supplies the initial expert priorities. `auto` sizes the expert weight cache to fit available VRAM. |
| `--adapt-every 1` · `--adapt-swaps 80` · `--adapt-decay 0.97` | Check for updates each round and allow up to 80 replacements per update. A decay of 0.97 retains 97% of prior usage counts at each update. `--adapt-every 0` keeps placement fixed. |
| `--expert-profile-save FILE` | Saves the learned profile to a writable file. To reuse it at startup, pass that file to `--expert-profile`. |
| `--mtp DIR` · `--spec 6` · `--spec-min-p 0.70` | Load the MTP draft layer, set its verification window and set the confidence required to extend a proposal. Speed depends on how many draft tokens the main model accepts. |
| `--lookup-chain 2` · `--lookup-chain-min 3` | Allow up to two tokens from a matching context passage to extend an MTP proposal. The second option sets the shortest match. Version 0.43.5 clamps a minimum of `2` up to `3`. |
| `--mtp-draft-vocab FILE` | Selects a vocabulary subset for the draft layer, such as a Cyrillic profile. The main model still verifies the proposals. |
| `--max-context N` · `--rope-scaling yarn` · `--rope-scale F` | Set the combined input and output token limit and extend positions beyond this model’s original 262,144 tokens. Use `F=2` for 524,288 and `F=4` for 1,048,576. |
| `--kv int8` · `--kv-resident 32768` | The first sets the precision of attention keys and values. The second keeps the full KV in pinned system RAM with a GPU working window measured in cells per layer. `--kv-resident 0` keeps the active KV entirely in VRAM. |
| `--conversation-cache-mib 20480` · `--conversation-cache-slots 8` · `--conversation-cache-min-tokens 16384` | For paused conversations these set a 20 GiB RAM budget, up to eight saved states and a minimum conversation length of 16,384 tokens. A later request with a shared prefix can resume from saved state. `parallel` controls how many clients generate simultaneously. |
| `--pcie-frac 0.00` | Sets the fraction of expert-cache misses served by transferring weights from the host to a GPU. At zero the CPU handles these misses. Layer-split GPUs still exchange data. |
| `--numa` · `--pool-workers 21` | Enables NUMA-aware operation on supported Linux hosts and selects 21 CPU expert workers. Size the pool for the available physical cores and memory placement. |
| `--vision` | Enables image input in server mode with the `dacan-vision` component installed. Text documents can be processed without it. |

## Runtime settings

**Context and cache.** Build 6 exposes context size, KV format and CPU threads in the web UI. The maximum context setting is 1,048,576 tokens (1024K). The generic GSQ-RCO and Unsloth setup path sets YaRN ×4 at that size. A longer context uses more memory. Engine-setting changes wait for the current request before restarting the model. [Build 6 controls](docs/RELEASE_BUILD6.md)

### Sampling, seed and language

The default profile introduced on 19 October 2026 uses `temperature=0.9`, `seed=7`, `top_p=0.95` and `top_k=20`. Repetition, presence and frequency penalties are off. Temperature 0 chooses the most likely token and makes the seed immaterial. For sampling, a lower temperature such as 0.1–0.4 concentrates probability on likely tokens. A higher one such as 1.0–1.5 produces more varied answers. `top_p` limits the cumulative probability mass and `top_k` limits the number of candidate tokens (1–64). Sampling can reduce speculative draft acceptance and slow generation.

To repeat a trial, keep the model, prompt, temperature, seed, `top_p`, `top_k`, reasoning effort and `max_tokens` fixed. The 135-run SVG pelican study used Swift NVFP4 + Q8 on two RTX 2080 Ti GPUs, temperatures 0.1 through 1.5, seeds 7, 8 and 9, and three repeats per combination. In 43 of 45 combinations, all three answers were byte-identical. In one of the other two combinations the engine restarted between repeats. In the other, the first long answer after startup differed from the next two. [Sampling study and generated images](https://tirex999.github.io/DACAN/temperature/pelikan-zerno/)

- In the browser, use **Settings → Temperature** and **Seed**. Clearing the seed requests a fresh random start. **Reset** restores 0.9 and 7. **Use for other apps too** applies these values to API clients immediately. A request can override them.
- Both `/v1/chat/completions` and `/v1/messages` accept `temperature` and `seed` in the request. For example, an OpenAI-compatible client can call the first endpoint as follows.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Write a haiku about the sea"}],
  "temperature": 0.9, "seed": 7}'
```

- To change defaults in `dacan-<model>.json`, edit the `sampling` block and restart the model. Earlier configs may retain temperature 0.6 and an unset seed. An explicit request has precedence over a UI default, which in turn has precedence over the config.

```json
"sampling": {"temperature": 0.9, "top_p": 0.95, "top_k": 20, "seed": 7}
```

The installer normally enables the CJK token filter for a Cyrillic or Western-language draft vocabulary. The list in `data/ban_cjk.bin` covers 66,541 of 248,320 tokens. Selecting a CJK draft vocabulary leaves the filter off. To allow CJK text in an existing config, set `"DACAN_BAN_TOKENS": ""` in its `env` block and restart the model. The default draft vocabulary is Cyrillic. `--draft-vocab en` selects English and `--draft-vocab fr` selects French.

### CPU threads

Setup uses physical cores for the pool on conventional CPUs. Above 48 physical cores, it caps the default at 48 threads including the engine loop (47 workers). In a 2 × 32-core test with two RTX 2080 Ti cards, NVFP4 + Q8 and 1,024 output tokens, 40–64 threads gave 73–88 tok/s across runs. Repeats at the same setting varied by up to 14 tok/s. Using 96 or 128 threads, including the second hardware thread on each core, gave 31 or 25 tok/s. A pool of 48 left 16 physical cores available on that machine.

The **CPU threads** slider shows the threads available to the process, including container and CPU-set limits. Changing it restarts the model. To set it in `dacan-<model>.json`, add `"--pool-workers", "31"` to the `args` list for a 32-thread pool, then restart. Removing that override returns worker selection to the engine. `START-HERE.bat --calibrate` or `./setup.sh --calibrate` measures the setting on your machine and saves it. Setup accounts for hybrid performance/efficiency cores and suggests trying one socket on a dual-socket system. [Engine options](docs/DETAILS.md)

### Concurrent users and conversation caching

**Historical build 6 measurement.** On two RTX 2080 Ti GPUs, four clients sending short Russian prompts generated an aggregate 90.9 and 96.2 tok/s across two runs, about 23–25 tok/s per client. The configured window was 1M. Keep `"parallel": 0` on current two-GPU installations. [Build 6 test conditions and results](docs/MULTIUSER_BUILD6.md)

| Setting | Meaning |
|---|---|
| `conversation_cache_mib` / `--conversation-cache-mib` | Host memory budget for parked conversations. Set zero to disable parking. |
| `prefill_chunk` / `--prefill` | Prompt chunk size. A small second-card cache can reduce the effective chunk from 16,384 to 8,192. In the recorded setup, dropping below 4,096 roughly halved prompt reading speed. |
| `ple_io` / `--ple-io direct\|mmap\|ram` | How the n-gram table is read. `ram` pins the table in host memory (about 50 GB for this model). The `mmap` profile read 3–4 GB/s from disk on long prompts. |
| `kv_resident` / `--kv-resident` | Number of KV cells per layer kept in VRAM. Lowering it from 32,768 to 20,480 in the measured profile raised expert cache hits from 50% to 78% and reduced PCIe expert transfers from 14% to 6%. |

The engine evicts the least recently used parked conversations to make room for a new snapshot. The monitor increments `skipped_parks` when eviction cannot free enough RAM. `--conversation-cache-min-free-mib` sets a floor for available system RAM (16,384 MiB in the example configuration). The example reserves 20,480 MiB with `--conversation-cache-reserve-mib`. The minute-by-minute guard can also evict entries when host free RAM falls below the floor. Set the cache budget below the host’s available memory to leave room for the OS and avoid swapping.

`--conversation-cache-expire-min` controls expiry. The v0.43.3 Linux SM75 profile uses 120 minutes. At each sweep the engine drops entries idle longer than the configured interval. Restoring a conversation removes its parked copy. Monitor log entries such as `conversation cache: expired N parked conversations` report expirations. The token-history prefix and, when available, the client’s `session_id` or `thread_id` identify a conversation. In v0.43.3 subagents can share their parent’s session ID without evicting its parked history. A client omitting the session ID uses token history alone. Refresh the web UI with **Ctrl+F5** after updating it. [Release notes](https://github.com/tirex999/DACAN/releases/tag/v0.43.3) · [Engine options](docs/DETAILS.md)

## Archive of earlier builds and hardware measurements

The 19 November 2026 SM75 package retained completed prompt work after interruption. A retry with 71,461 input tokens reused 71,454 and read seven new tokens. The 18 November release includes measurements of the previous SM75 engine. [19 November cache measurements](https://github.com/tirex999/DACAN/releases/tag/v0.1.42-sm75.20261119) · [18 November release](https://github.com/tirex999/DACAN/releases/tag/v0.1.42-sm75.20261118)

### Swift on two Ice Lake CPUs and two GPUs

**Two RTX 2080 Ti 22 GB and two 32-core Ice Lake-SP engineering samples.** The 13 October 2026 Swift 1.5 NVFP4 + Q8 test used build 4, a two-card layer split, vision and a 524,288-token context (`--max-context 524288`). A Windows VM was also active. Fresh-input prefill reached 629–646 tok/s at 3,111 tokens, 1,016–1,025 at 11,156, 1,429–1,436 at 22,232, and 1,560 at 39,056. A live conversation with 289,985 new tokens reached 1,398 tok/s.

For three 1,024-token, temperature-zero responses, decode reached 77.8–78.5 tok/s for code, 66.5–67.6 for Russian and 64.5–66.4 for English. In a separate 12 October test of **Swift Q8_0** on that hardware, forcing `--pcie-frac 0` gave 72.4, 58.6 and 54.9 tok/s respectively. Build 4 with automatic selection gave 59.3/65.6, 56.7/58.5 and 53.9/56.0 for the first/second requests. Using `--peer-device 1` gave 21.3, 20.8 and 19.6 tok/s for the same code, Russian and English prompts. A separate default two-card split generated 25,132 code tokens at 26.3 tok/s with temperature 0.6. The other quants used default settings.

Build 4 introduced automatic PCIe allocation on 12 October for Linux and 13 October for Windows. To reproduce the older manual configuration, add `"--pcie-frac", "0"` to the model config’s `args` and restart the model. The standard update scripts now install **0.46**. During the 13 October NVFP4 test, assigning the container 72 or 128 logical CPU threads gave the same decode rates. The web **Monitor** tab reports progress while reading a prompt, for example `Reading prompt · 58% · 1,448 tok/s`. [Multi-GPU configuration](docs/MULTI_GPU.md)

### CMP 170HX 64 GB

On 25 October 2026 a contributor's unlocked GA100 card ran Swift 1.5 NVFP4 + Q8 with two Xeon E5-2686 v4 CPUs, PCIe 2.0 ×4, int8 KV and 524K context. The same prompt generated 400 tokens at temperature zero. Its 250 W power limit gave 77 tok/s with 1.9 s to the first token. At 300 W it gave 89 tok/s and 0.1 s. That particular card supported `sudo nvidia-smi -pl 300` and `sudo nvidia-smi -pm 1`. In a separate run with the clock locked, decode fell to 81 tok/s and the first token took 9 s. The change from 250 W to 300 W raised decode by about 15% on this card, which throttled at 250 W. Its own clock ceiling was about 1,470 MHz. Use `sudo nvidia-smi -rgc` to restore automatic clocks. On that setup the power-limit and persistence commands went into a startup script to reapply them after reboot.

## Something went wrong

If an AVX2-only Xeon loads the model and then stops on its first request, check the engine version. The Linux SM75 v0.43.3 report identifies an AVX-512 instruction on the Haswell path. For memory errors, record the model, quant, context, available VRAM and first error line reported by the server. [AVX2 report and hardware details](https://github.com/tirex999/DACAN/issues/4) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## Project, documentation and licenses

DACAN started from Strata in September 2026 and has developed independently since then. The releases distribute DACAN’s compiled engine, as binary packages. DACAN maintains the engine source privately and publishes the installer and server under the MIT license. The engine and image encoder incorporate llama.cpp / ggml. The license retains the copyright of Niko1221 and the Strata contributors. The model cards describe the Qwen Community License 1.0, NVIDIA Open Model License and Swift Open License v1.0 as applicable to the weights. [DACAN license and attribution](LICENSE) · [Strata](https://github.com/Niko1221/Strata) · [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)

Setup and operations guides cover the API, images, multiple GPUs, MCP integration and diagnostics. The release manifests above identify the binaries that the project publishes. [Installation](docs/INSTALL.md) · [Engine and API](docs/DETAILS.md) · [Two cards](docs/SECOND_GPU.md) · [MCP server](docs/MCP_SERVER.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Issue tracker](https://github.com/tirex999/DACAN/issues)

## Download and verify release files

For a manual Linux x86-64 installation, download the 0.46 archive and verify its SHA-256.

```sh
tag=v0.46
asset=dacan-linux-x64.zip
base="https://github.com/tirex999/DACAN/releases/download/$tag"
curl -fL -C - -O "$base/$asset"
curl -fL -o SHA256SUMS.txt "$base/SHA256SUMS.txt"
sha256sum --check --ignore-missing SHA256SUMS.txt
```

The 0.46 checksums use the `sha256sum` format. A successful check prints `dacan-linux-x64.zip: OK`. [0.46 manifest](RELEASE.json)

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
