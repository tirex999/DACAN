# DACAN (Дацан)

**DACAN 0.54** · Server 0.54 fixes the server start with `--batch` and a `sampling` block (the 0.53.1 bug) and ships the complete web interface. Engine 0.53.3 runs Qwen4-35B-A3B on Linux x64, CUDA 13, SM 8.0–12.0a (Ubuntu 24.04+) — [install and test 35B](docs/QWEN4-35B.md).

🇬🇧 **English** | 🇷🇺 [Русский](README.ru.md) · [❤️ Support the project](#support-the-project)
> ⚠️ **The public engine 0.53.3 is built without sm_75: SM 8.0–12.0a only (RTX 30–50, A100/H100).** The sm_75 kernels (RTX 20 series, Turing) were cut from the public builds; the sm_75 builds (engine 0.46, Flash/Swift 125B, older releases) were moved to the separate private repository `tirex999/DACAN-sm75` — access only by token (GitHub fine-grained PAT).

**DACAN** is an inference engine for **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (35B mixture of
experts, 3B active) — and for **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (125B) and
fine-tunes of that shape such as
[Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) — on ordinary hardware: one or two consumer
NVIDIA cards and the PC's RAM. It comes with an installer, a server with OpenAI- and Anthropic-compatible APIs, and a
web chat.

## Choose a package

| Model | Platform | Engine and setup |
|---|---|---|
| Qwen4-35B-A3B | Linux x64 (**Ubuntu 24.04+**, glibc 2.38+), CUDA 13, SM 8.0–12.0a (RTX 30–50, A100/H100) | [Engine 0.53.3](https://github.com/tirex999/DACAN/releases/download/v0.53.3/dacan-qwen4-35b-linux-x64-portable.bin) · [35B guide](docs/QWEN4-35B.md) |
| Qwen3.8-Flash-Next and Swift 1.5, 125B | Linux and Windows x64, NVIDIA | Engine 0.46 is not in this repository (its build includes sm_75): separate private repository `tirex999/DACAN-sm75`, access only by token |

The public engine 0.53.3 has kernels for SM 8.0–12.0a only (RTX 30–50, A100/H100). Engines with sm_75 (RTX 20 series, Turing) kernels are not published here: they are in the separate private repository `tirex999/DACAN-sm75`, and access to it is only by token (a GitHub fine-grained PAT).

This release ships server **0.54**. Run `dacan --version` to identify the engine.
The public tree contains the [MIT-licensed](LICENSE) installer and server. Engines ship as binaries.
## Our quant: Qwen4-35B-A3B-DACAN

The 35B model as **NVFP4 experts + Q8 dense**, our own quant of the official
**[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**
(revision `849378c8db0d4537b7c6731738147378729d8920`).

- **How it is made:** from the BF16 weights, not from a ready-made GGUF; the graphics cards take no part in making
  the weights. Routed experts are NVFP4 with one FP32 scale per matrix (40 layers × 256 experts); the PLE table and
  the dense projections are Q8_0; sensitive tensors stay BF16/F16/F32 by the [type map](https://huggingface.co/tirex999/Qwen4-35B-A3B-DACAN/blob/main/quant-types.json).
- **Where to get it:** **[tirex999/Qwen4-35B-A3B-DACAN](https://huggingface.co/tirex999/Qwen4-35B-A3B-DACAN)**, two
  GGUF shards, `Qwen4-35B-A3B-NVFP4-Q8_0-00001-of-00002.gguf` and `...-00002-of-00002.gguf`
  (25,154,743,264 and 18,119,532,064 bytes); check with `sha256sum -c SHA256SUMS`. The MTP draft head for the
  speculative decode is in `mtp-q8-small/` there, its vocabulary is `mtp-draft-vocab.bin`; `mtp-q2/` is the same head
  in the smaller original Q2_0 format.
- **Russian-Fix variant:** **[tirex999/Qwen4-35B-A3B-DACAN-RU](https://huggingface.co/tirex999/Qwen4-35B-A3B-DACAN-RU)** —
  the same quant with the [Russian-Fix-LoRA](https://huggingface.co/0xHgageface/Qwen4-35B-A3B-Russian-Fix-LoRA)
  (rank 1) merged into `output.weight` (lm_head): head + B×A in FP32, then Q8_0 as usual; all other tensors are
  byte-identical. The adapter is already inside — do not attach it again.
- **Running 35B.** See the [separate instructions](docs/QWEN4-35B.md). The public engine 0.53.3 runs on RTX 30–50 (SM 8.0–12.0a). Our reference pair — two 22 GiB RTX 2080 Ti cards (sm_75) — needs the sm_75 engine from the separate private repository `tirex999/DACAN-sm75` (token access only). A 12 GiB card has yet to be tested. `python3 tools/install_qwen4_35b.py --dir qwen4` installs or updates the engine, weights and config in one command and picks the build for the CPU (AVX2 or SSE4.2).
- **MTP.** Greedy 4K/128 runs with Q8 and Q2 gave overlapping ranges (111–124 and 118–124 tok/s). Draft acceptance was 81–100% and 71–77% respectively. These runs show no clear advantage from swapping the head. For a plain decode baseline, omit the MTP weights and vocabulary as described in the guide.

## What you need

- **An NVIDIA card from the RTX 30 series up** (Ampere, Ada, Blackwell), **driver 580 or newer**:
  - RTX 30, RTX 40, RTX 50 and the workstation cards of those generations (SM 8.0–12.0a);
  - the Ampere mining cards **CMP 70HX / 90HX** — accepted by the installer like the cards above; we have not run them
    ourselves. Their PCIe link is cut down, so loading the model and moving experts to the card take longer.

  RTX 20 (Turing, sm_75: RTX 2060 / 2070 / 2080 / 2080 Ti, Titan RTX, Quadro RTX, CMP 30HX / 40HX / 50HX) is not
  covered by the public engine: sm_75 builds are in the separate private repository `tirex999/DACAN-sm75` (token access only).
  Older cards (GTX 10, Volta), AMD and Intel are not supported.
- **Windows 10/11 x64** or **Linux x64 with glibc 2.35 or newer** (Ubuntu 22.04 and newer, Debian 12, Fedora 36 and
  newer, ...).
- **A CPU with AVX2** for the Qwen3.8-Flash-Next / Swift 1.5 installer ([older CPUs](docs/INSTALL.md#older-cpus-experimental)). The Qwen4-35B portable engine also runs on CPUs without AVX2 — SSE4.2 (Intel Nehalem, 2008) or AVX is enough; see the [35B guide](docs/QWEN4-35B.md). RAM depends on the model: the installer says what fits and offers only that.

## How much VRAM

What a card needs depends on the model's quant. DACAN first places the model's always-used part on the card;
whatever VRAM is left becomes the **expert cache** (the experts kept on the card; the rest are read from the PC's
RAM).

**Honest scope of the numbers:** the table below was measured (11.10.2026) on **Swift 1.5** alone — a 125B model.
For **Qwen4-35B-A3B** (35B, 3B active; our quant is 43 GB against Swift's 60-100 GB) we have **no card-size table
yet**: every run so far was on two 22 GB cards (`--layer-split 22`), so a 12 GB card "must fit by the weights" is an
estimate, not a measurement. The numbers are for **one card** with the draft layer on, context 32K and an 8-bit KV
cache.

| Free VRAM on the card | Swift 1.5 **IQ3_XXS** (GSQ-RCO, 3 bit) | Swift 1.5 **NVFP4 + Q8** (DACAN) |
|---|---|---|
| needed before the expert cache | **5.43 GiB** | **6.78 GiB** |
| 6 GB card | does not start (803 MiB short) | does not fit |
| 8 GB card | starts: 831 experts on the card (1.37 GiB) | does not start (211 MiB short) |
| 12 GB card | 3,140 experts on the card (5.12 GiB) | 1,445 experts on the card (3.72 GiB) |
| 16 GB card | not measured (more than at 12 GB) | 2,902 experts on the card (7.47 GiB) |

**The minimum:** IQ3_XXS from an **8 GB** card, NVFP4 + Q8 from a **12 GB** card.

- Of IQ3_XXS's 5.43 GiB: the dense weights 3.17 GiB, the draft layer 0.82 GiB, a 32K session with its KV cache
  0.56 GiB, the rest CUDA's own buffers.
- These are **free** gigabytes. A card that also drives the monitor gives 0.3-1 GB to the desktop: count without
  that, or plug the monitor into another card / the integrated graphics.
- Without the draft layer the engine needs about 0.8 GiB less (IQ3_XXS 4.61 GiB, NVFP4 + Q8 5.95 GiB): then IQ3_XXS
  started on a 6 GB card (327 experts on the card) and NVFP4 + Q8 on an 8 GB card (369). The installer always sets
  the draft layer up, so these two are for reference.
- If the start stops with "the draft head does not fit" or "no VRAM is left for the expert cache", the installer's
  tips may help: `--draft-vocab en` (a smaller draft head, ~60 MiB less) and a shorter context (a smaller KV
  cache).
- The 2-bit quants (Q2_0, IQ2_XS) and IQ3_S have not been measured yet.
- RAM is a separate matter: the experts that are not on the card are in RAM; the installer checks it.

**The KV cache in RAM (from a 64K context).** A long context can keep its KV cache in RAM instead of VRAM — only
the attention window stays on the card. Setup does that from 64K up when the RAM allows; it costs about 13.7 KB per
context token. `--kv-ram-gib N` caps how much RAM the cache may take (default **32 GiB**, `0` = no cap): over the
cap setup shortens the context so the cache stays inside it — the pinned K/V cannot be paged out to the SSD.

How it was measured (11.10.2026): one RTX 2080 Ti 22 GB (sm_75) on Linux, the engine of that week's release (engine 0.1.42 —
an engine number, see [Versions](#versions-two-numbers-and-what-each-means); today's releases ship a newer engine) with
its server; the rest of the card was held by another process so that 5.59 / 7.59 / 11.34 / 15.09 GiB stayed free, as
on 6 / 8 / 12 / 16 GB cards without a monitor. "Does not start" means the engine stopped with an out-of-memory error at
the start; the number of experts on the card is what the engine reported after the start.

## Measured

Same model, same day, both rigs — numbers from our machines (CUDA 13, driver 620.70.10); a different card balances
differently. All numbers below were measured with sm_75 builds on RTX 2080 Ti cards — those builds are in the
separate private repository `tirex999/DACAN-sm75` (token access only); the public 0.53.3 engine (RTX 30–50) has no public measurements yet.

**Qwen4-35B-A3B DACAN quant, 2 × 2080 Ti 22 GB (13.12.2026, release 0.52.3).** Greedy, 4,096-token prompt, 128
tokens: **129.7–134.4 tok/s**, four runs, 46 of 63 drafts accepted. With 48–70K-token conversations in the same
minutes: **106–135 tok/s** (agent traffic, one user). Response start on a cached 60K prompt: 2–7 s. Config:
`--spec 2 --spec-min-p 0.7`, q8 draft head, tensor parallel **off** on sm75 (with `DACAN_QWEN4_TP_MOE=reduce` the
same test measured 87–103 tok/s).

**Two cards (2 × 2080 Ti 22 GB, Qwen3.8-Flash-Next).** One user: decode 127.6-128.8 tok/s, prefill 3,610-3,871 tok/s.
Two users (`--batch 2`): answers arrive at the same time, but the aggregate is 13-105 tok/s — not faster than a
queue, and it fluctuates. Context with two slots: 131,072 is the working point (decode 68-86); 262,144 fits at the
price of speed. 1M × 2 slots through RAM (`--kv-resident 131072`): the engine starts and answers (~100 tok/s in one
slot) at the cost of 34 GB of pinned RAM and a ~289 s start. The fused decode (`DACAN_QFUSE`) is off by default
since 0.52: with it, long answers fell into a repeat after ~500 words; without it the same prompts answer cleanly.

**One card (2080 Ti 22 GB, Debian 13, `--threads 32`).** Decode of 256 tokens, VRAM at 21.5 of 22.5 GB in every row:

| Context | Decode, tok/s | Engine RSS, GB |
|---|---|---|
| 128k | 82.6 | 38.7 |
| 256k | 77.9 | 42.3 |
| 512k | 83.3 | 45.2 |
| 1M | 78.8 | 50.9 |

Decode keeps ~6-13 cores busy with spikes over the whole pool; 1M leaves 4 GB of RAM free, so 512k is the working
point on a busy 235 GB box. The 1M×2 and the one-card rows were taken on a short prompt (23-42 tokens): the loading,
retention and decode profile, not long-prompt reading speed.

## Install

These steps install Flash and Swift 125B. For [Qwen4-35B use the separate guide](docs/QWEN4-35B.md).
The Flash/Swift engine 0.46 is in the separate private repository `tirex999/DACAN-sm75` (token access only): its build includes sm_75, so the public
installer cannot download it until a public build without sm_75 is published.

**Windows**

1. Get the folder: `git clone https://github.com/tirex999/DACAN` or the
   [ZIP](https://github.com/tirex999/DACAN/archive/refs/heads/main.zip) (unpack it anywhere).
2. Run **`START-HERE.bat`**. It asks for the model, its size, the context and images, downloads everything (the DACAN
   engine from the release, the models from Hugging Face) and starts the server. Python is installed when missing.

**Linux**

```sh
git clone https://github.com/tirex999/DACAN
cd DACAN
./setup.sh
```

The same questions as on Windows; the engine `dacan-linux-x64.zip` comes from the release. Only the NVIDIA driver is
needed beforehand: Python 3.10+ with venv is installed through apt / dnf / pacman when missing (it asks for sudo), the
CUDA 13 libraries come as pip packages into the folder's own `.venv`. Later runs of `./setup.sh` just start the model.

## Update

**`UPDATE.bat`** (Windows) or **`./update.sh`** (Linux): the newest files (`git pull`), a new DACAN engine when one is
out, the models' settings. The models are not downloaded again. Then start as usual (`START-HERE.bat` / `./setup.sh`).

An installation of an earlier DACAN is moved over by the update itself: the folder with the downloaded models is
renamed to `DACAN-data`, the models' configs to `dacan-<model>.json`, the old engine is replaced.

If your copy has no `UPDATE.bat` / `update.sh` yet, run `git pull` in its folder once (or unpack the ZIP over it), then
the update.

## Sampling settings

How the next word is chosen. The defaults are the model's recommended settings, and they are what DACAN uses:

| setting | default | what it does |
|---|---|---|
| `temperature` | **0.6** | how freely words are picked: 0 = always the most likely word (the same question gives the same answer), higher = more varied |
| `top_p` | **0.95** | only the most likely words that together make up 95 % of the probability are considered |
| `top_k` | **20** | at most this many of the most likely words are considered (DACAN takes 1 to 64) |
| `presence_penalty`, `repetition_penalty`, `frequency_penalty` | **off** | push the model away from words it already used; turn on only if answers repeat themselves |

- **The web chat** sends these by default (the ⚙ settings: Temperature, Top-p, Top-k). "Use for other apps too" makes
  the web chat's settings the defaults for every API client.
- **API clients** (Open WebUI, Claude Code, your own scripts) get the defaults for every field they do not send
  themselves: they are in the `"sampling"` block of the model's config `dacan-<model>.json` next to `setup.py`, and
  you can change them there (restart the model afterwards). A request's own fields always win.
- **Speed.** `temperature` 0 is the fastest: the engine guesses several tokens ahead and checks them in one step, and
  with the most likely word every time more of the guesses are kept. Sampling (temperature above 0) keeps fewer of
  them.

## Language leaks (small LoRA fixes)

The base Qwen4 sometimes leaks another script into the answer — a stray CJK character, Cyrillic glued to Latin. Two
tiny community adapters to `Qwen/Qwen4-35B-A3B` repair that without touching code or English:
[Russian-Fix-LoRA](https://huggingface.co/0xHgageface/Qwen4-35B-A3B-Russian-Fix-LoRA) (490 KiB, rank 1) and
[Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (17.7 MiB, rank 37,
60+ languages). They are GGUF LoRAs for external tools; the engine does not read adapters yet.

## Blackwell mode for NVFP4 experts

This build checks the architecture of each selected GPU at startup. With an RTX 4090 and RTX 5080, the default `auto` mode keeps the RTX 4090 on the standard kernels and enables native prefill on the RTX 5080. Both GPUs use standard decode. On this pair, a 57,569-token prompt with a 32,768-token response decoded at 262.7 tok/s on the standard path and 242.9 tok/s with both native paths enabled on the RTX 5080. [Benchmark conditions and results](https://github.com/tirex999/DACAN/blob/38e0bd522969b1073c44ba61108f5c28326a4049/benchmarks/mixed-gpu/blackwell-sm120/README.md)

```sh
dacan --blackwell-info
dacan --gpu 0,1 --blackwell on --blackwell-info
```

| `--blackwell` setting | SM120 prefill | SM120 decode |
|---|---|---|
| `auto` (default), `prefill` | Native | Standard |
| `off` | Standard | Standard |
| `decode` | Standard | Native |
| `on` | Native | Native |

Pass the option to the usual generation command or to `dacan --serve`. Server JSON profiles accept it in the `args` array. The existing `DACAN_SM120_NVFP4` variable accepts `0` for `off` and `1` for `on`. An explicit CLI setting takes precedence. Eligible NVFP4 expert blocks can use the native path on CUDA compute capability 12.0 when the binary contains the SM120a kernel. Other devices and formats use their standard kernels. Reordering GPUs preserves the per-device selection.

## Images (vision)

**Out of the box the model does not see images.** Qwen4-35B-A3B is a text model; to make it read images, a separate
encoder `dacan-vision` and an `mmproj` projector file (Q8_0, 614,194,208 bytes) are installed beside the engine. Our
`dacan-vision` ships inside the 0.46 engine archive (private repository `tirex999/DACAN-sm75`, token access only); the
`mmproj` file is in the weights repository:
**[tirex999/Qwen4-35B-A3B-DACAN](https://huggingface.co/tirex999/Qwen4-35B-A3B-DACAN)**, folder `mmproj/`.

The server already accepts images in requests; it needs to be told what to look with. A `vision` block goes into the
model config:

```json
"vision": {
  "exe": "<path>/dacan-vision",
  "mmproj": "<path>/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
  "model": "<the same first shard the server runs>",
  "gpu": false,
  "threads": 16,
  "max_tokens": 512
}
```

The encoder runs on the CPU by default (`"gpu": false`) so it does not take VRAM from the model; pick `threads` for
your CPU. `max_tokens` limits the image description. With the block set, attach an image to a request as usual — in
the web chat or through the API. We have not published vision speed measurements yet.

## Weights

- **[tirex999/Qwen4-35B-A3B-DACAN](https://huggingface.co/tirex999/Qwen4-35B-A3B-DACAN)**: Qwen4-35B-A3B as
  **NVFP4 experts + Q8** (DACAN), the MTP draft head (`mtp-q8-small/`, `mtp-q2/`), its vocabulary
  (`mtp-draft-vocab.bin`) and the `mmproj/` vision file — see [Our quant](#our-quant-qwen4-35b-a3b-dacan) above.
- **[tirex999/Qwen4-35B-A3B-DACAN-RU](https://huggingface.co/tirex999/Qwen4-35B-A3B-DACAN-RU)**: the same NVFP4 +
  Q8 quant with the Russian-Fix-LoRA merged into the output matrix (lm_head).
- **[tirex999/Swift-1.5-Qwen3.8-Flash-Next-DACAN](https://huggingface.co/tirex999/Swift-1.5-Qwen3.8-Flash-Next-DACAN)**:
  Swift 1.5 as **NVFP4 + Q8 (DACAN)** and 8-bit (Q8_0).
- **[tirex999/Qwen3.8-Flash-Next-DACAN](https://huggingface.co/tirex999/Qwen3.8-Flash-Next-DACAN)**: the original model
  in the same formats.
- GSQ-RCO quants (2-3.5 bits) by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) and
  [UkisAI](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) are installed by the installer.

The draft vocabulary (the words the engine guesses ahead) is chosen by the installer: Cyrillic by default for
Russian-language chat; English and French are offered too.

## A 1M-token context and the reasoning-loop guard

Qwen3.8-Flash-Next holds a **1,048,576-token context** with YaRN×4. The needle test at 939,536 tokens: 5 of 5 (4 of 5
without YaRN). A million tokens are read in 21 minutes, the next question on the same text in ~25 s. The price of YaRN:
chat 90.6 → 76 tok/s, because the draft head was trained without the stretch. Details:
[docs/FLASH_1M.md](docs/FLASH_1M.md).

## Documents

[docs/](docs/): [QWEN4-35B](docs/QWEN4-35B.md) (the Qwen4 quant: build, timings, trade-offs),
[FLASH_1M](docs/FLASH_1M.md) (a 1M context, needles, YaRN, the loop guard),
[DETAILS](docs/DETAILS.md) (flags, API, images, how the engine works),
[MULTI_GPU](docs/MULTI_GPU.md) and [SECOND_GPU](docs/SECOND_GPU.md) (two cards), [BATCHING](docs/BATCHING.md)
(several requests at once), [UNSLOTH_Q4](docs/UNSLOTH_Q4.md), [MCP_SERVER](docs/MCP_SERVER.md) (DACAN as a tool for AI
assistants), [TROUBLESHOOTING](docs/TROUBLESHOOTING.md). Questions and problems:
[issues](https://github.com/tirex999/DACAN/issues).

## Licenses

The installer and the server: MIT ([LICENSE](LICENSE)). [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)
(MIT) inside the engine and the image encoder. The weights have their own licenses: Apache 2.0 for Qwen4-35B-A3B and
our quant of it, Qwen Community License 1.0 for Qwen3.8-Flash-Next, NVIDIA Open Model License for NVIDIA's NVFP4
experts, Swift Open License v1.0 for Swift 1.5.

---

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
