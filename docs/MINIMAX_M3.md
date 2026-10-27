# MiniMax-M3.1-Flash in DACAN: one engine for every model

🇬🇧 **English** | 🇷🇺 [Русский](MINIMAX_M3.ru.md)

The private branch `minimax-m3` (Gitea `Tirex/DACAN-polnaya-istoriya`). The public repository does not get it.

## One engine, the model picked by the file

There is one `dacan` for every model. At the start it reads `general.architecture` from the GGUF and takes the path
itself:

| architecture in the GGUF | path in the engine | models |
|---|---|---|
| `minimax_m3` | `src/m3/minimax_m3.cpp`, `src/m3/minimax_m3_gpu.cu` | MiniMax-M3.1-Flash |
| the others (`qwen4exp`, ...) | the usual DACAN path | Qwen3.8-Flash-Next, Swift 1.5 |

Switching the model means switching the config; the engine file stays the same. The server (`serve/server.py`)
handles both models' formats. For MiniMax that is the reasoning in `<think>`, the tools and the model's chat template.

The service on the .105 node (CT 200, port 8000) runs the engine `/root/dacan2s/build/dacan_odin`:

| config | model | runs |
|---|---|---|
| `/root/dacan2s/dacan2_flash_odin.json` | Qwen3.8-Flash-Next NVFP4 + Q8, context 1048576 with YaRN×4 ([FLASH_1M](FLASH_1M.md)) | **the default since 27.10** |
| `/root/dacan2s/dacan_m31.json` | MiniMax-M3.1-Flash, context 262144 | on request |

The `--config` line in `/etc/systemd/system/dacan.service.d/dacan2.conf` picks the config. After an edit:
`systemctl daemon-reload && systemctl restart dacan`. Flash's n-gram table lives in `/dev/shm`. After the node reboots it
is copied there again from `/q/nvfp4/` (~8 minutes).

Flash 3.8 on this same engine, 27.10.2026, 512 tokens, t 0.9, seed 7: chat **90.9 tok/s**, code **89.6-89.8 tok/s**.
That is no worse than the former separate `dacan_threads` engine.

## The model

MiniMax-M3.1-Flash:
- 60 layers: 3 dense and 57 with a mixture of experts;
- hidden size 6144;
- 128 experts, 4 picked, expert width 3072, plus a shared expert;
- attention with 64 query heads and 4 K/V heads of 128;
- sparse MSA attention: an index over blocks of 128, the own block and the 15 best;
- its own DSpark draft head: 5 layers, a block of 7.

The experts are in NVFP4. That is MiniMax's own format; no more precise weights exist. The rest is Q8_0 (the indexer:
BF16 → Q8_0). A token reads 12.9 billion expert parameters, 7.25 GB.

**No quant below 4 bits** (checked 26-27.10). 3.5 bits can only be had by re-quantizing the already 4-bit experts. The
error of an expert's output against NVFP4 on 9 experts of layers 3/30/59:

| scheme | error |
|---|---|
| plain 3 bits | 40% |
| Hadamard rotation + 3 bits | 24% |
| the same with the worst quarter of the blocks in 4 bits | 18% |

Someone else's 3.5-bit EXL3 of this model loses 11% of the first-token agreement on chat and 12% on Russian. The gain
would be +8-15% speed, not worth it.

## The rig

The .105 node:
- 2× RTX 2080 Ti 22 GB with an NVLink bridge, both on PCIe x16 (~13 GB/s to the host);
- 2× Xeon Ice Lake-SP ES with 32 cores each, AVX-512 VNNI;
- 384 GB RAM in 16 channels at 2933 (8 sticks of 16 GB and 32 GB per socket): STREAM 273 GB/s, the sockets 103 and
  132 GB/s.

## A decode step

On each of the 57 mixture-of-experts layers:

1. **Attention and the shared expert on both cards at once** (`DACAN_M3_TP=1`).
   - Each card has half the query and K/V heads and half the shared expert.
   - The halves are added over NVLink (`gpu_add_parts` after `cudaStreamWaitEvent`).
   - x lives on the card with the faster host link, found by a probe at the start.
2. **The router on the card** (`gpu_router_rows`, a warp per expert). The picks and weights go to the CPU through
   pinned memory together with x.
3. **The experts.**
   - Those cached on the cards run there in a batch: 5 launches a layer instead of 3 + 6 an expert.
   - The CPU runs the rest. The expert arena (232 GB) is in RAM with half the rows on each NUMA node.
   - The CPU kernel is AVX-512 VNNI for NVFP4.
4. **A queue a layer ahead.**
   - The card hands x to the host through pinned memory and counters (`gpu_flag_out` / `gpu_flag_wait`).
   - A separate launcher thread (`Launcher`) on a physical core of its own queues the next layer's work while the CPU
     runs the experts.

**The cards' expert cache follows the answer** (`cache_follow`).
- Every decode pick adds a point to its expert; the points decay by half in about 140 steps.
- Before each step up to 2 slots a card switch to the best uncached experts: the copy from the pinned arena runs on a
  separate copy stream.

**K/V on the cards grows with the context** (`kv_resize`).
- 32768 positions at the start, then doubled when needed up to the limit (262144). At a new short request K/V shrinks
  back.
- The expert cache pool is kept in chunks of 16 experts: the chunks are given to K/V and taken back.
- So with a context of 262144 the cards hold 764 experts instead of 280.

**DSpark drafts**: MiniMax's own draft head.
- A window of up to 8 tokens is checked in one forward (`Engine::verify`); the answer is bit-for-bit the same as without
  drafts.
- The head's passes run only while the rounds with them are faster than a plain token. The decision is taken after 6
  passes with 5% slack and re-checked at least once every 64 rounds.
- The drafts work on code edits (+13-17%) and switch themselves off on chat.

**Prompt reading**: layer-major runs on the cards.
- The experts come over PCIe from the pinned arena, split between the cards by the speed of their links.
- A 6161-token prompt is read at **378-382 tok/s**.

## MiniMax-M3.1-Flash speed

768 tokens, t 0.9, seed 7, the service as it runs (drafts on):

| request | evening 26.10 (d3abf3a5) | 27.10 (de878a7a) |
|---|---|---|
| chat in Russian | 21.5 tok/s | **24.4-25.4 tok/s** (+15%) |
| English technical text | 17.5 tok/s | **22.1-23.3 tok/s** (+29%) |
| code | ~21 tok/s | **22.1-23.7 tok/s** |
| code edit (drafts working) | 21.7-22.5 tok/s | **22-26 tok/s** |
| reading a 6161-token prompt | 373 tok/s | **378-382 tok/s** |

How decode grew on 26-27.10:

| step | speed |
|---|---|
| morning of 26.10, everything from NVMe | 5.4 tok/s |
| the NUMA arena, experts on the cards | 15-16 tok/s |
| RAM sticks rearranged (STREAM 171 → 273 GB/s) | 19.5 tok/s |
| both cards per layer | 22.9 tok/s |
| the night of 27.10 | 24.4-25.4 tok/s |

What each step of the night was worth (A/B in one process, the `dbg` keys):

| change | measured |
|---|---|
| the draft gate by measured rates | on chat the drafts no longer eat ~9.5 s of 57 (an 840-token request was at 17.1 tok/s) |
| the cards' expert cache at all | chat 21.9 with the cache against 17.7 tok/s without (+24%) |
| K/V growing with the context (cache 280 → 764 experts) | chat 21.9-22.1 → 25.4 tok/s (+15%) |
| the cache following the answer | technical text 19.4 → 22.0 tok/s (+13%), share on the cards 25% → 52% |
| the launcher thread | +2-3% |
| the cached experts in a batch | +2-6%, the same numbers bit for bit |
| the router on the card | even (CPU −2.3 ms, cards +1.5-2 ms) |
| the DSpark commit without waiting for the host | +1% |

How it was measured (`tools/m3/`, run on the node with the service):
- `gen_spec.py <topic> <window> [tokens] [--t 0.9] [--save|--cmp name] [--dbg N] [--re]`: generation on the topics
  chat_ru / tech_en / code / edit, the speed and the drafts from the engine's log;
- `dlinnyy.py <chars> <tokens> [--dbg N]`: a long fixed prompt, the prompt reading and the answer check;
- `polosa_ozu.py <seconds>`: the live RAM bandwidth per socket (uncore_imc counters), the CPU load per NUMA node and the
  cards' load.

Bit-for-bit checks:
- K/V growth with the positions copied — a prompt under 2048 tokens, experts on the CPU, `dbg` 4 against 36: the
  answer matched, 1357 characters;
- the batch against one expert at a time — `dbg` 24 against 152: the answer matched, 1486 characters.

## Where the limit is now

A step takes 39-46 ms per token:

| part | ms per token |
|---|---|
| waiting for the cards, total | 16-20 |
| of that, the master card's attention | 13.3 (q/k/v 4.4, keys 1.7, attention 2.5, out 4.7) |
| the experts on the CPU | 14-22 |

The one-token Q8_0 matrix-vector product reaches ~58% of the 2080 Ti's bandwidth. The RAM bus is ~38% busy during
decode (105 of 273 GB/s): the step is sequential — attention on the cards, then the experts on the CPU, then the next
layer.

Next:
- a faster one-token Q8_0 MMVQ kernel (about +6%);
- the cached experts split over both cards.

## Memory

| what | MiniMax | Flash 3.8, context 512K |
|---|---|---|
| RAM | ~240 GiB (expert arena 232 GB + pinned buffers) | **~150 GiB**: the engine 66 (experts 63.3; the whole 512K K/V is 2.58 GiB of pinned memory, the card keeps a ring of 32768 positions), the table in /dev/shm 59, parked conversations up to 24 |

Since 27.10 CT 200 has **180 GiB** for Flash 512K; VM 105 (S5) has 185680 MB. MiniMax does not fit in that container.
To run it, first give the memory back: `pct set 200 -memory 280000`, `qm set 105 -memory 90000` (with S5 shut down).

## Switches

Environment variables (the config's `env`):

| variable | meaning |
|---|---|
| `DACAN_M3_TP=1` | a layer on both cards |
| `DACAN_M3_SPEC_T=8` | the default draft window |
| `DACAN_M3_KV_LAZY=0` | all of K/V at the start |
| `DACAN_M3_KV_START` | K/V at the start (32768) |
| `DACAN_M3_CACHE_FOLLOW=0` | the cache does not follow the answer |
| `DACAN_M3_LAUNCHER=0` / `DACAN_M3_LAUNCHER_CORE=0` | no launcher / the launcher on a core's second thread |
| `DACAN_M3_ROUTER_GPU=0` | the router on the CPU |
| `DACAN_M3_DS_SYNC=1` | the DSpark commit waits |
| `DACAN_M3_CACHE_PROFILE`, `DACAN_M3_ROUTES_DECODE` | the pick profile for the cache |
| `DACAN_M3_LM=1` | layer-major prompt reading on the cards |

`dacan_tune` `"dbg"`: an A/B in one process, the bits add up, `server.py` takes 0..511:

| bit | meaning |
|---|---|
| 1 | forward_gpu instead of the queue |
| 2 | the old draft gate (0.5) |
| 4 | no cache on the cards |
| 8 | the cache does not follow the answer |
| 16 | the cache back to its start |
| 32 | K/V from the least |
| 64 | the pool's thread 0 queues the cards' work |
| 128 | the cached experts one at a time |
| 256 | the router on the CPU |

`"spec_t"`: the draft window for a request (0 = none).

## Branches

- `minimax-m3`: the service snapshot of 24.10 (`a4ac43c3`) + the m3 path:
  - `04c51a40` — one engine;
  - `6e01b10b` — m3 on the cards;
  - `61fa2839` — prompt reading on the cards, the arena, the cache;
  - `caf05a54` — the night of 27.10.
- `dacan2-0.1.43` (the public line, on upstream 0.1.45) has no common ancestor with `minimax-m3`. The m3 path moves
  there separately, together with fitting it to the new kernels.

## The night's errors of 27.10 (fixed, the service was rolled back)

- One CUDA event pool shared by both cards: `event: invalid resource handle`, two engine restarts at 01:48-01:52 MSK.
  Each card now has its own pool.
- The launcher thread inherited the main thread's pin to CPU 0: decode at 2.9 tok/s for about 10 minutes at 02:3x. It
  is now pinned to a core of its own.
