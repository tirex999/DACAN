# DACAN 0.46

[Русский](RELEASE_046.ru.md) · [Download 0.46 and its SHA-256 checksums](https://github.com/tirex999/DACAN/releases/tag/v0.46)

DACAN now chooses NVFP4 kernels independently for each GPU. The web interface adds concurrent chat tabs, a redesigned monitor and shared usage accounting for chat and API requests.

## RTX 5080 and Blackwell

The native path requires NVFP4 experts and compute capability 12.0. With the default `--blackwell auto`, eligible experts use hardware SM120a operations on the RTX 5080 during prefill. Decode uses the standard implementation. The RTX 4090 uses the standard path in both phases. Reversing the device order preserves the selection. Inspect the paths before loading model weights.

```sh
dacan --version
dacan --cpu-isa
dacan --blackwell-info
dacan --gpu 0,1 --blackwell prefill --blackwell-info
```

| Mode | Phases eligible for hardware NVFP4 on a supported GPU |
|---|---|
| `auto` | Engine policy. In 0.46 the RTX 5080 uses native prefill |
| `off` | Standard kernels in both phases, suitable for a control run |
| `prefill` | Prompt processing only |
| `decode` | Generation only |
| `on` | Both prompt processing and generation |

An explicit `--blackwell` takes precedence over `DACAN_SM120_NVFP4`. Existing weight packs work with the switch. The measurements used DACAN NVFP4 experts, Q8_0 dense weights, FP8/Q8 PLE and INT8 KV. [Qwen weights on Hugging Face](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN) · [Swift 1.5 weights](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN)

## Why native decode is opt-in

These measurements used the Linux release candidate on two Xeon E5-2680 v4 CPUs with 251.6 GiB DDR4, an RTX 5080 24 GiB and an RTX 4090 48 GiB. Every request read the full 101,128-token document with an empty prefix cache. Each OFF/ON row reports the median of two requests.

| GPUs | Mode | Prefill, tok/s | Decode, tok/s |
|---|---|---:|---:|
| RTX 5080 | off | 1,635.8 | 59.5 |
| RTX 5080 | on | 1,640.5 | 55.8 |
| RTX 4090 + RTX 5080 | off | 4,342.5 | 95.2 |
| RTX 4090 + RTX 5080 | on | 4,414.7 | 92.8 |
| RTX 4090 + RTX 5080 | auto, one request | **4,436.7** | **105.3** |

In the last run the model returned all six reference values and stopped naturally after **2,766 output tokens**. A separate Python file-continuation test generated 32,768 tokens in each mode on each configuration. Switching from `off` to `on` reduced decode throughput by 4.8% on the 5080 and 7.5% on the pair. The generated continuations failed the code check. [Workloads, counters and reproduction](../benchmarks/mixed-gpu/blackwell-sm120/README.md)

## Expert placement and CPU dispatch

The engine accounts for each GPU’s available VRAM and work buffers when placing experts and splitting layers. It also reports expert-weight transfers. The published profiles use system RAM with an RTX 4090, an RTX 5080, both RTX cards, both plus four CMP 90HX cards, or the four CMP cards alone. In the measured six-card layout all 24,576 layer–expert pairs fit in VRAM. All 12 full-attention layers ran on RTX, and the engine recorded zero bytes of expert-weight transfers during the measured prefill. In a separate two-RTX run the expert cache occupied 39.77 GiB on the 48 GiB RTX 4090 and 18.06 GiB on the 24 GiB RTX 5080. [Per-card placement and measurements](../benchmarks/mixed-gpu/README.md)

The shipping Linux x86-64 binary selected `nvfp4=avx512-vnni-vbmi` and `iq_multi=avx512` on physical Ice Lake. The same file selected `nvfp4=ggml` and `iq_multi=avx2` with `DACAN_FORCE_ISA=avx2`, and selected AVX2 automatically on an emulated Haswell. On two physical RTX 2080 Ti cards, `--blackwell-info` identified SM75 and selected standard kernels for both phases. The executable requires glibc 2.35+, CUDA Runtime 13 and cuBLAS 13. The main guide lists full-model measurements on LGA4189 and X99 DDR3 separately. [Hardware tables and launch options](../README.md)

The Windows x64 package also reports `dacan 0.46`. On the test system it selected AVX-512 automatically and AVX2 when capped. Both packages contain SM75, SM80, SM86, SM89, SM120 and a dedicated SM120a kernel. The throughput measurements above were taken on Linux.

## Mixed PCIe links and conversation cache in RAM

- Automatic placement uses measured accelerator throughput and accounts for separate prefill buffers on each stage. On setups with five or more stages, automatic prefill and native experts, the planner accounts for the cost of reloading experts when the fastest link has at least three times the bandwidth of the slowest.
- Set `DACAN_SPLIT_LINK_RESIDENCY=0` to compare against the earlier placement rule. The optional `DACAN_PREFILL_STAGE_ROWS=auto` splits a prompt into smaller transfers so successive GPU stages can work on different parts concurrently. Default chunking remains available by leaving the variable unset.
- The default reserve inside `--conversation-cache-mib` is one eighth of the budget, capped at 20 GiB. An 8 GiB budget leaves 7 GiB for parked conversations. Restoring a 5,361-token snapshot took 47.2 ms on the measured rig according to the engine timer. The free host-memory floor also applies when saving a snapshot. [Cache and PCIe measurements](../benchmarks/mixed-gpu/README.md)

## Chat, monitoring and network access

- The day theme uses a white background and the night theme uses black. The redesigned workspace includes device panels, separate prefill and decode traces and a request journal. In a new chat, **Set up DACAN** shows detected hardware and proposed settings for review before saving.
- **New chat** opens another tab. Each tab has its own messages, draft, Stop control and permissions. A single-slot engine queues requests from multiple tabs. A chat control toggles the display of reasoning.
- The monitor shows prefill and decode rates, device telemetry, context, cache and request history. The context-fill widget shows tokens, experts in VRAM and system RAM. GPU temperature is visible with device telemetry.
- **Internet search** starts with DuckDuckGo, tries Exa when web results are unavailable and can fall back to a DuckDuckGo Instant Answer. The chat can read public links included in a message. Open-Meteo supplies location-based forecasts. The server needs outbound HTTPS. [Chat access](DETAILS.md#web-chat-access)
- **SSH** enables predefined diagnostics on a host profile configured by the operator. New tabs start with search and SSH disabled. [Host profiles](DETAILS.md#web-chat-access)
- **Context and cache → Conversation cache** shows uncached input tokens and generated tokens across API and chat requests since startup. Server-wide prices are USD per million tokens, with both rates initially zero. Changing a rate updates the estimate for the current period. [Usage accounting](DETAILS.md#api-usage-estimate)

Run `./update.sh` on Linux or `UPDATE.bat` on Windows. For a manual install, download the archive for your platform and `SHA256SUMS.txt` from the release. Each archive contains the new engine, the image encoder from build 6 and a `BUILD.json` with individual checksums for both binaries. [0.46 downloads](https://github.com/tirex999/DACAN/releases/tag/v0.46)
