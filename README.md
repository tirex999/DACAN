# DACAN (Дацан)

[DACAN 0.43.2 for Linux x86-64 and RTX 2080 Ti](https://github.com/tirex999/DACAN/releases/tag/v0.43.2). The conversation cache expires after 120 minutes by default (`--conversation-cache-expire-min`, configurable). The release includes the engine binary and its checksum.

🇬🇧 **English** | 🇷🇺 [Русский](README.ru.md) · [❤️ Support the project](#support-the-project)

**DACAN** is an inference engine for **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (125B
parameters, mixture of experts) and fine-tunes of the same shape such as
[Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next), on ordinary hardware: one or two consumer
NVIDIA cards and the PC's RAM. It comes with an installer, a server with OpenAI- and Anthropic-compatible APIs, and a
web chat.

**The engine is published ready-made** (`dacan` / `dacan.exe` in the [releases](https://github.com/tirex999/DACAN/releases),
for Windows x64 and Linux x64). Its source is not published; the installer and the server are open (MIT,
[LICENSE](LICENSE)).

## Our own engine

DACAN is our own engine. It started in September 2026 on the base of [Strata](https://github.com/Niko1221/Strata) (MIT)
and has been developed separately since then, with its own kernels: NVFP4 + Q8 on RTX 20 (Turing) cards, one or two
cards, one or two CPU sockets, a context up to 1M (1,048,576 tokens), vision and a live monitor. Strata's copyright notice is kept in
[LICENSE](LICENSE), as MIT requires.

## Optional Linux build for RTX 2080 Ti

The 19 November engine preserves completed prompt work when a request is interrupted. In a 71,461-token retry, it reused 71,454 tokens and read the remaining seven. [Download the Linux SM75 engine and installation instructions](https://github.com/tirex999/DACAN/releases/tag/v0.1.42-sm75.20261119)

Throughput measurements for the preceding build are available in the [18 November release](https://github.com/tirex999/DACAN/releases/tag/v0.1.42-sm75.20261118).

## Current release: build 6

**Build 6 (8 November 2026):** updated engine, concurrent-request handling and the matching server/UI.
On our two RTX 2080 Ti 22 GB cards and two Xeon 8358 CPUs, four Russian requests of 512 output tokens
reached **90.9 and 96.2 tokens/s in total** (about 23–25 per client), including request admission.
The measured profile keeps a **1M context limit** and **120-minute conversation-cache retention**.
Hardware, workload, settings and limits: [multi-user measurements](docs/MULTIUSER_BUILD6.md).
Update with `UPDATE.bat` / `./update.sh`; existing model settings are preserved.


Build 6 includes the compiled DACAN engine and its matching server and web interface.
The chat settings include context (up to **1M = 1,048,576 tokens = 1024K**), KV cache format and CPU threads.
Changing an engine setting waits for the current request before restarting the model. Applying unchanged settings
keeps the selected context. The installer and MCP server also offer 1M; setup uses **YaRN ×4** at that size.
The recommendation still depends on your hardware: a longer context needs more RAM and VRAM. Existing installs
keep their chosen context when updated. Historical measurements above retain their original context and build.

## What you need

- **An NVIDIA card from the RTX 20 series up** (Turing, Ampere, Ada, Blackwell), **driver 580 or newer**:
  - RTX 20 (Turing): RTX 2060 / 2070 / 2080 / 2080 Ti (including the 22 GB 2080 Ti), Titan RTX, Quadro RTX;
  - the Turing and Ampere mining cards **CMP 30HX / 40HX / 50HX** (Turing), **CMP 70HX / 90HX** (Ampere) and
    **CMP 170HX** (Ampere, GA100: the engine has its code since 25.10.2026) — accepted
    by the installer like the cards above. Their PCIe link is cut down, so loading the
    model and moving experts to the card take longer. We have run the **CMP 170HX unlocked to 64 GB**
    ourselves — the numbers and the setup are below, under "The CMP 170HX: numbers and setup";
  - RTX 30, RTX 40, RTX 50 and the workstation cards of those generations.

  Older cards (GTX 10, Volta), AMD and Intel are not supported.
- **Windows 10/11 x64** or **Linux x64 with glibc 2.35 or newer** (Ubuntu 22.04 and newer, Debian 12, Fedora 36 and
  newer, ...).
- **A CPU with AVX2.** RAM depends on the model: the installer says what fits and offers only that.

## How much VRAM

What a card needs depends on the model's quant. The numbers below are for **one card** with the draft layer
on (the installer's default Cyrillic subset), context 32K and an 8-bit KV cache. DACAN first places the model's always-used part
on the card; whatever VRAM is left becomes the **expert cache** (the experts kept on the card; the rest are read from
the PC's RAM).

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

How it was measured (11.10.2026): one RTX 2080 Ti 22 GB on Linux, the DACAN 0.1.42 engine from the release with its
server; the rest of the card was held by another process so that 5.59 / 7.59 / 11.34 / 15.09 GiB stayed free, as on
6 / 8 / 12 / 16 GB cards without a monitor. "Does not start" means the engine stopped with an out-of-memory error at
the start; the number of experts on the card is what the engine reported after the start.

## Install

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

**Our own model: Swift 1.5 NVFP4 + Q8 (DACAN)**

[tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN):
NVIDIA RTX 20 or newer, ~80 GB of RAM. It is the last entry of the first question, "Which model?". Setup then asks
whether you already downloaded it: type that folder (the one with the two model files and `pack-nvfp4`) and the files
are used where they are - checked once (SHA-256, a few minutes), nothing is copied; press Enter and setup downloads
them (~132 GB). The same without questions:

```
START-HERE.bat --from-dir D:\models\DACAN        (Linux: ./setup.sh --from-dir ~/models/DACAN)
START-HERE.bat --dacan-nvfp4                      (download the files)
```

Our NVFP4 + Q8 packs store routed experts in NVFP4 and the attention projections, output head and large
embedding table in Q8_0. Unsloth's UD-Q4_K_XL for the same base model uses Q4_K, Q5_K, Q5_1 and Q8_0
for its experts. [Tensor inventory, quality measurements and X99 results (in Russian)](docs/X99-NVFP4.ru.md)

## Update

**`UPDATE.bat`** (Windows) or **`./update.sh`** (Linux): the newest files (`git pull` in a git clone; a copy unzipped
from GitHub gets them as the repository's ZIP, written over its folder), a new DACAN engine when one is out, the
models' settings. The models, the engine you have and your settings are not downloaded or overwritten again. Then
start as usual (`START-HERE.bat` / `./setup.sh`).

An installation of an earlier DACAN is moved over by the update itself: the folder with the downloaded models is
renamed to `DACAN-data`, the models' configs to `dacan-<model>.json`, the old engine is replaced.

If your copy has no `UPDATE.bat` / `update.sh` yet, or was unzipped before 19.10.2026 (its update cannot fetch the ZIP
yet), run `git pull` in its folder once (or unpack the newest ZIP over it), then the update keeps it current.

## Sampling settings: temperature and seed

How the next word is chosen. The defaults (since 19.10.2026): **temperature 0.9 and seed 7**, picked after our
temperature × seed test; `top_p` and `top_k` are the model's recommended settings.

| setting | default | what it does |
|---|---|---|
| `temperature` | **0.9** | how freely words are picked: 0 = always the most likely word, higher = more varied |
| `seed` | **7** | the starting number of the random choice: the same question with the same temperature and the same seed gives the same answer, another seed gives another answer; no seed (or 0) = a new random start on every request |
| `top_p` | **0.95** | only the most likely words that together make up 95 % of the probability are considered |
| `top_k` | **20** | at most this many of the most likely words are considered (DACAN takes 1 to 64) |
| `presence_penalty`, `repetition_penalty`, `frequency_penalty` | **off** | push the model away from words it already used; turn on only if answers repeat themselves |

### What the seed does (measured)

One prompt (an SVG pelican riding a bicycle) on DACAN — Swift 1.5 NVFP4 + Q8, two RTX 2080 Ti — at every temperature
from 0.1 to 1.5 with seeds 7, 8 and 9, three identical requests each (135 runs). In **43 of the 45 cells all three
answers were the same, byte for byte.** The other two: in one the engine was restarted between the repeats, in the other
the first long answer right after the engine started differed from the next two (which matched each other). Every
answer and its picture: [the test page](https://tirex999.github.io/DACAN/temperature/pelikan-zerno/).

So, with the same prompt, temperature, seed and the same other settings (`top_p`, `top_k`, reasoning effort,
`max_tokens`):

- **within one run of the engine you get the same answer** — keep a seed whose answers you like and they come back;
- **after the engine restarts an answer may differ** even with the same seed (the engine sets itself up anew at every
  start), and the very first long answer after a start can differ from the following ones;
- at `temperature` 0 the seed does nothing: the most likely word is always taken.

### Set them yourself

- **The web chat:** ⚙ settings → **Temperature** and **Seed** (an empty Seed = a random start every time). "Reset"
  puts 0.9 and 7 back into the fields. "Use for other apps too" makes the web chat's settings the defaults for every API client at once,
  without a restart (they win over the config below).
- **One request** — put them in its body, for both APIs:

  ```bash
  curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
    "messages": [{"role": "user", "content": "Write a haiku about the sea"}],
    "temperature": 0.9, "seed": 7}'
  ```

  The Anthropic API (`/v1/messages`, e.g. Claude Code) takes the same `"temperature"` and `"seed"` fields. A request's
  own fields always win.
- **The defaults for every client** that does not send them (Open WebUI, Claude Code, your own scripts): the
  `"sampling"` block of the model's config `dacan-<model>.json` next to `setup.py`:

  ```json
  "sampling": {"temperature": 0.9, "top_p": 0.95, "top_k": 20, "seed": 7}
  ```

  Restart the model after changing it. A config written by an earlier setup keeps its own block (temperature 0.6, no
  seed): change it there, or use the web chat's "Use for other apps too". A browser whose web chat settings were the
  old defaults untouched takes the new ones by itself; settings you changed stay yours.
- **Choosing.** Lower temperature (0.1 – 0.4): steadier answers, close to the most likely one. Higher (1.0 – 1.5): more
  varied. To keep an answer you liked, ask again with the same seed and temperature; to get a different one, change
  the seed. Try a few seeds at your temperature and keep the one whose answers suit you.
- **Speed.** `temperature` 0 is the fastest: the engine guesses several tokens ahead and checks them in one step, and
  with the most likely word every time more of the guesses are kept. Sampling (temperature above 0) keeps fewer of
  them.

## Chinese, Japanese and Korean: banned by default

The model can slip a Chinese word into a Russian or English answer («скрипт写完»). DACAN's engine never samples the
vocabulary's Chinese, Japanese and Korean tokens (66,541 of 248,320, the list in `data/ban_cjk.bin`); setup turns
this on in every config it writes - except when you choose the draft layer with Chinese, Japanese and Korean. To
turn it off, give it an empty value in the config's `"env"` block and restart the model (setup run again keeps
your choice):

```json
"env": {"DACAN_BAN_TOKENS": ""}
```

## CPU threads

The engine does part of the work on the processor, in a pool of CPU threads. A CPU has logical threads, usually two
per physical core; by default the engine puts one pool thread on each physical core and leaves the cores' second
threads free. On a PC with more than 48 physical cores setup limits the pool to **48 threads in all** (47 workers +
the engine's own loop). Measured on a 2 × 32-core server (128 logical threads) with two RTX 2080 Ti, the NVFP4 + Q8 model, 1024 generated
tokens: 40 to 64 threads, one per core, gave 73–88 tok/s - one band (repeats of the same setting differ by up to
14 tok/s; the cards are the limit there), and 48 leaves 16 cores free. With the cores' second threads too - 96
and 128 threads - it dropped to 31 and 25 tok/s.

**In the web chat:** ⚙ → **CPU threads** - a slider up to every thread of the CPU, found on its own (a container or a CPU set gets its share: the note under the slider says how many of the CPU's threads the engine may use). The model restarts with the new count by itself, in about a minute; past the physical cores the pool runs on the cores' second threads too.

Or set the count in the `"args"` list of the model's config `dacan-<model>.json` next to `setup.py`:

```json
"args": ["...", "--pool-workers", "31"]
```

`--pool-workers N` is the number of workers; the engine's loop is one more thread (31 → 32 threads). Remove the two
entries and the engine takes every physical core. Restart the model after changing it. `START-HERE.bat --calibrate`
(Linux: `./setup.sh --calibrate`) measures the best count on your PC and writes it into the config. On a hybrid CPU
(performance + efficiency cores) setup writes the count measured for such CPUs; on a PC with two CPU sockets it
prints a tip to try one socket's cores.

## Several users at once

The engine serves several conversations at once - slot sessions (`--batch N`). In the web chat this is the
**Users** switch in the header (1-4); the same key `slots` sits in the gear -> **Model settings**. A change
restarts the model (about two minutes): the restart waits for the request running now, and the queue is lost at
that moment.

Measured on 2 x RTX 2080 Ti, NVFP4 + Q8, 4 slots: four requests run at the same time, the second does not wait
for the first, and `queued` in the monitor stays 0. The price is VRAM for the expert cache: about 16 GB at four
slots against 26 GB at one, so under shared load the prompt read and the generation are slower than for a single
user. For the fastest single user, keep 1 slot.

Two more settings in the gear -> **Model settings**:

- `conversation_cache_mib` (`--conversation-cache-mib`) - the host RAM the engine keeps for parked conversations
  (0 turns it off);
- `prefill_chunk` (`--prefill`) - the prompt chunk in tokens. The engine shrinks it itself when the second card's
  cache is small: the log says `WARNING: prompt chunk 8192 tokens, not 16384...`. Do not go below 4096 - the
  prompt read becomes about twice as slow.
- `ple_io` (`--ple-io direct|mmap|ram`) - how the n-gram table is read. `ram` locks the whole table in RAM (about
  50 GB for this model), so no SSD read sits on the prompt or token path; `mmap` reads it from disk - on long
  prompts that showed 3-4 GB/s of disk reads.
- `kv_resident` (`--kv-resident`) - how many KV cells of each layer stay in VRAM (the rest streams from RAM).
  Lowering it (32768 -> 20480) frees VRAM for the expert cache: measured expert hit 50% -> 78% and PCIe expert
  transfers 14% -> 6%.

The monitor shows **`skipped_parks`**: how many times the host had too little RAM to park a conversation. If it
grows, lower `conversation_cache_mib` or close programs on the machine.
Before refusing, the engine evicts the least recently used parked conversations (oldest first) to admit the new
snapshot; `skipped_parks` counts only refusals that eviction could not prevent. The system floor it keeps free is
`--conversation-cache-min-free-mib` (16384 MiB in the example config).
The budget keeps its own reserve: `--conversation-cache-reserve-mib` (20480 MiB by default) - the oldest
parked conversation is evicted while that much of the budget is still free, not when the budget is already
full; a per-minute guard also evicts the least recently used conversations when host free RAM drops below
the floor (log: `evicted N parked conversations to keep X MiB free`).

A parked conversation that goes unused is dropped on its own: `--conversation-cache-expire-min` (120 minutes in
the example configs) sweeps the cache once per that interval and removes the entries parked longer ago than the
interval, so the RAM comes back without a restart. The log line `conversation cache: expired N parked
conversations` shows each sweep; entries restored by a request leave the cache by themselves. The budget above
the machine's free RAM does not make the cache bigger - the engine simply refuses further parks
(`skipped_parks`) and the host starts swapping, which slows decoding down, so keep the budget a few GB under the
machine's available memory.

A later turn of the same conversation replaces its parked copy instead of parking another one: the engine matches
the entry by the start of the token history, and the conversation's session id (Codex sends `session_id`/`thread_id`)
keeps two chats apart whose prompts share a long system prefix. A session id alone is not the identity: Claude Code's
subagents carry the same `session_id` as their parent yet a different conversation, so since 0.43.3 they no longer
evict the parent's parked copy. Without a session id (a plain OpenAI client) the token history alone decides.

After updating the page press **Ctrl+F5**: the browser keeps the old script in its cache.

## Two cards and 8-bit models

With an 8-bit model (Q8_0) on **two cards**: the DACAN engine of build 4 (Linux 12.10.2026, Windows 13.10.2026;
`./update.sh` or `UPDATE.bat` installs it) sets this by itself. With an older engine add `"--pcie-frac", "0"` to the
`"args"` of the model's config `dacan-<model>.json` next to `setup.py`, then restart the model.

Measured on 12.10.2026: 2x RTX 2080 Ti 22 GB, 2x Xeon Ice Lake-SP with 32 cores each (engineering samples), the DACAN 0.1.42 engine, Swift 1.5 Q8_0.

| | code | Russian | English |
|---|---|---|---|
| `--pcie-frac 0` | **72.4 tok/s** | **58.6 tok/s** | **54.9 tok/s** |
| build 4, no flag (first / second request) | 59.3 / 65.6 tok/s | 56.7 / 58.5 tok/s | 53.9 / 56.0 tok/s |
| without it, `--peer-device 1` | 21.3 tok/s | 20.8 tok/s | 19.6 tok/s |
| without it, the default two-card split | 26.3 tok/s on a 25,132-token code answer (temperature 0.6) | | |

The first three rows: the same three requests, temperature 0, 1,024-token answers.

The other quants were measured with the defaults.

## Two cards: reading and answering with the NVFP4 + Q8 model

Measured on 13.10.2026: 2x RTX 2080 Ti 22 GB, 2x Xeon Ice Lake-SP with 32 cores each (engineering samples), the DACAN
engine of build 4 on both cards (layer split), Swift 1.5 in NVFP4 + Q8 (DACAN), `--max-context 524288`, vision on.
A Windows VM was working on the same machine at the time.

| prompt, new tokens | read, tok/s |
|---|---|
| 3,111 | 629 – 646 |
| 11,156 | 1,016 – 1,025 |
| 22,232 | 1,429 – 1,436 |
| 39,056 | 1,560 |
| 289,985 (a live conversation) | 1,398 |

The answer (the same three requests as above, temperature 0, 1,024-token answers): code 77.8 – 78.5 tok/s,
Russian 66.5 – 67.6 tok/s, English 64.5 – 66.4 tok/s. The engine's container with 72 of the machine's 128 CPU threads
gives the same figures as with all 128.

The Monitor tab shows the read speed while a prompt is read: `Reading prompt · 58% · 1,448 tok/s`.

## The CMP 170HX: numbers and setup

We ran the mining **CMP 170HX unlocked to 64 GB** (GA100) on 2026-10-25 on a user's machine:
Swift 1.5 Qwen3.8-Flash-Next (NVFP4 + Q8), a 524K context, 8-bit KV, two Xeon E5-2686 v4 CPUs,
a PCIe 2.0 x4 link. The same request each time, temperature 0, a 400-token answer.

| The card's power limit | First token | Generation |
|---|---|---|
| 250 W (as it ships) | 1.9 s | 77 tok/s |
| 300 W (the card's ceiling) | 0.1 s | **89 tok/s** |

Two commands worth running on this card:

```
sudo nvidia-smi -pl 300    # the card's ceiling is 300 W, it ships at 250
sudo nvidia-smi -pm 1      # the card stays awake between requests
```

Raising the limit gave **+15%**: at 250 W the card hit the power ceiling and dropped its clock.
Put both commands in a startup script so the setting survives a reboot.

**Do not lock the clock.** On this card `nvidia-smi -lgc` does not push the clock past its own
ceiling (about 1470 MHz), and it slows the answer down: in our run 89 -> 81 tok/s, with the first
token going from 0.1 s to 9 s. If you have already locked it: `sudo nvidia-smi -rgc`.

## Weights

- **[tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN](https://huggingface.co/tirex2001/Swift-1.5-Qwen3.8-Flash-Next-DACAN)**:
  Swift 1.5 as **NVFP4 + Q8 (DACAN)** and 8-bit (Q8_0).
- **[tirex2001/Qwen3.8-Flash-Next-DACAN](https://huggingface.co/tirex2001/Qwen3.8-Flash-Next-DACAN)**: the original model
  in the same formats.
- GSQ-RCO quants (2-3.5 bits) by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) and
  [UkisAI](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) are installed by the installer.

On X99 with a Xeon E5-2698B v3 and two RTX 2080 Ti GPUs, the original Qwen3.8-Flash-Next NVFP4 + Q8
processed a fresh 127,973-token prompt at 1,580.5 tok/s and generated 256 tokens at 48.5 tok/s.
[X99 measurements, including a 1,010,058-token request (in Russian)](docs/X99-NVFP4.ru.md#замеры-на-x99)

The draft vocabulary (the words the engine guesses ahead) is chosen by the installer: Cyrillic by default for
Russian-language chat; English and French are offered too.

## Documents

[docs/](docs/): [DETAILS](docs/DETAILS.md) (flags, API, images, how the engine works),
[MULTI_GPU](docs/MULTI_GPU.md) and [SECOND_GPU](docs/SECOND_GPU.md) (two cards), [BATCHING](docs/BATCHING.md)
(several requests at once), [UNSLOTH_Q4](docs/UNSLOTH_Q4.md), [MCP_SERVER](docs/MCP_SERVER.md) (DACAN as a tool for AI
assistants), [TROUBLESHOOTING](docs/TROUBLESHOOTING.md). Questions and problems:
[issues](https://github.com/tirex999/DACAN/issues).

## Licenses

The installer and the server: MIT ([LICENSE](LICENSE)). [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)
(MIT) inside the engine and the image encoder. The weights have their own licenses: Qwen Community License 1.0 for
Qwen3.8-Flash-Next, NVIDIA Open Model License for NVIDIA's NVFP4 experts, Swift Open License v1.0 for Swift 1.5.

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


## Download rules (agents and humans)
- Always take the newest published build by its **explicit tag URL**: `https://github.com/tirex999/DACAN/releases/download/<TAG>/<asset>` (e.g. `v0.1.42-build6`), with `curl -L -C -` so interrupted downloads resume.
- Do **not** resolve "latest" by semantic version sorting: suffixed tags like `-build6` are semver pre-releases, and semver sorting will silently pick the older plain `v0.1.42` package that carries the same filenames.
- Verify with `SHA256SUMS.txt` attached to every release before unpacking.
