# DACAN (Дацан)

**English** · [Русский](README.ru.md) · [Download](https://github.com/tirex999/DACAN/releases) · [Install](#install) · [Measured performance](#measured-performance)

Run **Qwen3.8-Flash-Next** or its **Swift 1.5** fine-tune locally on NVIDIA GPUs with system RAM. The whole mixture-of-experts model does not have to fit in VRAM. One installation serves a browser chat, an OpenAI-compatible API and an Anthropic-compatible Messages API. Text and image input are supported; images use the separate vision encoder.

## DACAN 0.49: what changed, and what you can download

**The corrected 0.49 runs on the project's Linux reference server. The latest downloadable GitHub release is [v0.46](https://github.com/tirex999/DACAN/releases/tag/v0.46).** These are different builds. As of 4 December 2026 there is no public v0.49 release archive; the [installer](setup.py) still selects v0.46. Updating a public checkout does not install 0.49.

**Reference-server result.** On two Xeon 8358 CPUs and two 22 GiB RTX 2080 Ti cards, the engine read 500,000 uncached tokens at **1730.5 tok/s** with a nearly saturated VM. On a separate 8,210-input / 95-output request, it decoded at **92.1 tok/s**. [Test conditions](#measured-performance) · [Per-request data](benchmarks/ice-lake-0.49/coexistence-2026-12-04.csv).

- **RTX 20 series:** the corrected build restores the Turing prompt-processing paths missing from the first 0.49 build. On two 22 GiB RTX 2080 Ti cards, the original build read a cold 500K prompt at **1171 tok/s**; the corrected build reached **1725 tok/s** on the same profile. That recovers the 0.43.3 result; it is not evidence that every workload got faster.
- **CPU experts:** 0.49 detects usable AVX-512 at startup and falls back when it is unavailable. With a 0.49 executable, run `dacan --avx512 auto --cpu-isa` to see what the processor **and** OS permit. For comparison, `dacan --avx512 off --cpu-isa` shows the fallback. The portable x86-64 CPU baseline is AVX2; an AVX-512 processor is **not** required.
- **Pausing long conversations:** the 0.49 web settings let you choose a RAM budget, a number of parked conversations and an idle lifetime. A fixed **20 GiB of available system RAM** is kept outside the parking budget. This is separate from the number of users generating at once. [Examples below](#conversation-parking).

A larger experimental prefill block (“superchunk”) is **not enabled** in the reference build. On the same two 2080 Ti cards it reduced expert-weight transfers by 28.8% on 258,048 new tokens, but did not consistently improve end-to-end prefill. It is not a download option or a decode speed claim.

## Install

| | What to use |
|---|---|
| System | Windows 10/11 x64, or Linux x86-64 with glibc 2.35+; an x86-64 CPU with AVX2. |
| GPU | The public CUDA 13 package targets NVIDIA Turing, Ampere, Ada and Blackwell (SM75/80/86/89/120). Use an NVIDIA driver compatible with CUDA 13 (580 series or newer). One or two supported cards can share a model. |
| Memory | Size **host RAM** for the selected weights, active context and any parked conversations. Setup checks for 80 GiB of system RAM for the Swift NVFP4 + Q8 preset; that is an installer check, not a guarantee of room for 1M context. For several long agent conversations the project recommends 256 GB. |

**Windows:** [download and extract the project ZIP](https://github.com/tirex999/DACAN/archive/refs/heads/main.zip) or clone the repo. Run `START-HERE.bat`, select the model and context, then open the address printed by setup. Use `SETUP.bat` to change models or settings.

**Linux:**

```sh
git clone https://github.com/tirex999/DACAN.git
cd DACAN
bash setup.sh
```

Setup prepares a Python environment, fetches the engine and matching model files, and prints the local address (port 8080 on a new installation). Run `bash setup.sh` again to start an installed model. With an existing Swift DACAN pack, use `bash setup.sh --from-dir /path/to/weights` or `START-HERE.bat --from-dir D:\models\DACAN`. To update the public installation without starting the model: **`bash update.sh`** or **`UPDATE.bat`**. The updater preserves model files and uses the pinned release. For manual downloads, verify the platform ZIP against `SHA256SUMS.txt` on the [release page](https://github.com/tirex999/DACAN/releases/tag/v0.46).

### Choose weights

Keep the experts, dense weights, n-gram table and optional draft/vision components from a compatible pack. Two useful starting points:

| Pack | Use it for |
|---|---|
| [Original Qwen3.8-Flash-Next, DACAN NVFP4 + Q8](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN) | The original Qwen model used for the 0.49 measurements below. |
| [Swift 1.5, DACAN NVFP4 + Q8](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN) | The UkisAI fine-tune selected by `--dacan-nvfp4`. The name of this preset does not mean original Qwen. |
| Smaller packs | Use a supported GSQ-RCO quantization when RAM or free VRAM is tight; options depend on the model. [Qwen packs](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [Swift packs](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [Unsloth UD-Q4_K_XL setup](docs/UNSLOTH_Q4.md) |

## Chat and API

Open the address printed by setup. Each conversation opens a tab inside the chat with its own history, draft and Stop button. The monitor (`/#monitor`) separates prompt reading from generation; the request journal (`/#requests`) shows token counts and timings. Search and SSH tools are optional, not needed to chat. [Chat preview](docs/ui/chat-desktop.webp) · [Monitor preview](docs/ui/engine-monitor.webp) · [API, images and tools](docs/DETAILS.md)

OpenAI clients use the base URL `http://127.0.0.1:8080/v1` and the model ID returned by `GET /v1/models`. Anthropic-compatible clients use `POST /v1/messages`. A minimal local smoke test (adjust the port if setup printed another):

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with only 42."}],"temperature":0,"max_tokens":24}'
```

If the gateway has an API key, supply it as configured by your client. A listening port alone does not mean the model is ready: check `loaded` at `/health` and submit a real request. `/metrics` reports the loaded engine version and context.

## Engine options

**Two GPUs, one request.** Start setup with `--gpus 0,1` and keep top-level `"parallel": 0` in the model profile for the recommended two-card configuration. Layer splitting lets both cards process **one** request; other requests wait. It does not create two independent servers. Enabling request batching is not how you turn on the second card. In the corrected line, `--layer-split auto` can choose an asymmetric split on supported mixed pairs. For example, a 5080 + 4090 test assigned 12 and 36 layers, respectively; this is a measured placement, not a value to hard-code on other systems. [Multi-GPU guide](docs/MULTI_GPU.md)

**Long context.** The configured window includes **input and output**. Original Qwen/Swift context is 262,144 tokens. To extend it, keep the rest of the model's existing `args` and change the matching arguments:

| Total window | Engine arguments |
|---:|---|
| 524,288 | `--max-context 524288 --rope-scaling yarn --rope-scale 2 --kv int8 --kv-resident 32768` |
| 1,048,576 | `--max-context 1048576 --rope-scaling yarn --rope-scale 4 --kv int8 --kv-resident 32768` |

`--kv-resident` is a GPU working window in **KV cells per layer**, not a host-RAM budget in MiB. Streaming the rest of the active KV to host RAM leaves more VRAM for experts but needs sufficient system memory. A 1M setting is a capacity, not a guarantee of retrieval quality or speed. On a dual-socket machine, start by comparing physical-core counts; using every SMT thread is not automatically faster.

### Conversation parking

Open **System settings → Conversation parking in RAM**. For example, 16,384 MiB, 8 parking slots and 480 minutes means at most eight parked conversations sharing 16 GiB on that engine, with idle entries expiring after eight hours. They can still be evicted sooner.

A parked conversation is an **idle prefix saved in RAM**. It is different from the active KV window above, a browser tab, or a generation slot. If a later request still matches the prefix, DACAN can restore it instead of reading it again.

| 0.49 setting | Unit and effect |
|---|---|
| RAM budget | MiB per engine instance, e.g. `16384` = 16 GiB. Zero disables parking. |
| Parking slots | Maximum number of saved conversations per instance, not simultaneous requests. Zero disables parking. |
| Idle lifetime | Minutes since last use. Zero disables age-based expiry; it does **not** disable eviction under memory or slot pressure. |

The fixed 20 GiB reserve is not another cache allocation. Changing these limits in the 0.49 interface saves them for the next server start; saving alone does not restart the engine or flush live conversations. A longer lifetime cannot protect a sleeping parent agent when delegates fill the budget. There is no published per-request parking priority.

## Measured performance

[Benchmark directory by hardware and workload](benchmarks/README.md) · [All 71 build-comparison requests](benchmarks/ice-lake-0.49/builds-2026-12-03.csv) · [14 VM-load requests](benchmarks/ice-lake-0.49/coexistence-2026-12-04.csv)

**Controlled 0.49 comparison:** original Qwen NVFP4 + Q8, Linux, two Xeon Platinum 8358 CPUs (64 physical cores in total), two modified RTX 2080 Ti cards with **22 GiB each**. Same profile and cold input for each version, no competing VM in this series. Prefill counts only new prompt tokens. The decode column is a **separate** 8,210-input / 95-output-token request, not the short answer at the end of 500K.

| Build / CPU selection | 8,192 new tokens, prefill tok/s | 500,000 new tokens, prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| 0.43.3 reference | 1190.75 | 1720.8 | 104.1 |
| First 0.49 build | 1124.85 | 1171.4 | 103.4 |
| **Corrected 0.49, automatic CPU selection** | **1187.0** | **1724.7** | **103.3** |
| Corrected build, forced AVX2 | 1183.25 | 1728.9 | 88.7 |

8K is the median of two cold requests; 500K is one full request per configuration. Differences of a few tokens/s are not evidence of a speedup. For your own measurements, record `cache_n`, `prompt_n`, `prompt_per_second`, `predicted_n` and `predicted_per_second`. A restored prompt or a brief peak in the monitor is not a cold-prompt result.

**Running alongside a VM (4 December, installed 0.49).** A 60-vCPU VM originally used SMT siblings of the engine’s cores. After that comparison, we gave the VM both threads of 30 physical cores and the inference container the other 34, split evenly across the two sockets. The executable and request bodies were unchanged; each run read fresh input and returned the expected identifier.

| Layout | Prefill, 8,192 tokens | Prefill, 500,000 tokens | Time to read 500K |
|---|---:|---:|---:|
| VM running, shared physical cores | 708.1 tok/s | 1378.7 tok/s | 362.7 s |
| VM stopped, 64 cores for inference | 1195.7 tok/s | 1742.2 tok/s | 287.0 s |
| VM running, light load, separate cores | 945.5 tok/s | 1728.6 tok/s | 289.3 s |
| **VM running, 59.1 / 60 logical CPUs busy, separate cores** | 1146.6 tok/s | 1730.5 tok/s | 288.9 s |

For the two separate-core rows, the running engine, settings and input were unchanged. On the 500K test, the light VM used 2.46 of 60 logical CPUs over the HTTP request; the busy VM used 59.13 during prompt reading. Single runs at 1728.6 and 1730.5 tok/s do not establish a speedup. The first 8K request in the shared-core layout followed startup.

**Decode on separate cores** was tested independently, not inferred from the last few tokens after 500K:

| VM load | Input | Output | Decode, tok/s |
|---|---:|---:|---:|
| Light (5.07/60 over the whole request) | 8,210 | 95 | 97.3 |
| Full (59.99/60 during generation) | 8,210 | 95 | **92.1** |
| Full (59.96/60 during generation), different long answer | 8,211 | 900 | **85.0** |

On the matched 8,210 → 95 request, the difference was −5.3%. The 900-token answer is a different task; it has no matched light-load control.

**Other hardware** (different versions and workloads; not a card ranking):

| System and model | Workload | Prefill / decode, tok/s |
|---|---|---:|
| X99 DDR3, Xeon E5-2698B v3, 2 × 22 GiB RTX 2080 Ti; original Qwen | 127,973 uncached input + 256 output, 0.43.4 | [1580.5 / 48.5](benchmarks/long-context/reference-results.csv) |
| One 24 GB RTX 4090; Swift 1.5 | 14,619 uncached input + 256 output, median of three, 0.1.42; reported by dshein-alt | [2775.2 / 115.8](https://github.com/tirex999/DACAN/issues/2) |
| 48 GiB RTX 4090 + 24 GiB RTX 5080; NVFP4 + Q8 | 101,128 uncached input + 2,766 output, one 0.46 pre-release run | [4436.7 / 105.3](benchmarks/mixed-gpu/blackwell-sm120/README.md) |

[Run the long-context benchmark](benchmarks/long-context/README.ru.md) · [Mixed-GPU measurements](benchmarks/mixed-gpu/README.md) · [Earlier builds and complete historical tables](https://github.com/tirex999/DACAN/blob/e0258fc26063b0bf6a1ed9a8e2c24977981a508b/README.md)

## Something went wrong

- **No model or unexpected version:** check `/health`, `/metrics` and `dacan --version` for the executable the gateway actually launches. Compare against the [public package manifest](RELEASE.json), not a screenshot or the name of a checkout.
- **Out of memory:** check **free** VRAM per GPU as well as available host RAM. Try a shorter context, a smaller pack, or less RAM parking. Reducing the parking budget does not shrink the active KV window.
- **Slow on two cards:** check one fresh request with `"parallel": 0`, verify the selected cards and compare prefill and decode separately. A short prompt followed by long generation measures something different from a cold 500K read.

[Installation guide](docs/INSTALL.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [MCP integration](docs/MCP_SERVER.md) · [Report an issue](https://github.com/tirex999/DACAN/issues)

## Credits and licenses

DACAN grew out of [Strata](https://github.com/Niko1221/Strata). This repo publishes the installer and HTTP server under the [MIT license](LICENSE), with attribution to Niko1221 and the Strata contributors. The native engine is distributed as binaries; the engine and image encoder use [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). Model weights have their own terms: see the [original Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [Swift](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) and linked weight-pack model cards.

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
