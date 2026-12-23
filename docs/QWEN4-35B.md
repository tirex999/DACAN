# Qwen4-35B-A3B on DACAN

## Linux x64 and two 22 GiB RTX 2080 Ti cards

Use the [portable 35B CUDA 13 engine](https://github.com/tirex999/DACAN/releases/download/v0.53.2/dacan-qwen4-35b-linux-x64-portable.bin) and the
[DACAN NVFP4 + Q8 weights](https://huggingface.co/tirex999/Qwen4-35B-A3B-DACAN). The 125B installer downloads a different executable.
The reference configuration uses one active request, a 22/18 layer split, INT8 KV,
131,072 resident tokens and a logical context of 1,048,576 tokens. Long contexts
and the PLE table need substantial system RAM. This example starts a text server
bound to localhost. It does not configure image input.

**Requirements of the ready-made engine.** The portable engine (v0.53.2) is built against **glibc 2.38**
and carries kernels for **SM 7.5 / 8.0 / 8.6 / 8.9 / 9.0 / 12.0a**: it runs on **Ubuntu 24.04 or newer**
and RTX 20/30/40/50 series with a current NVIDIA driver and CUDA 13 libraries. **CPU:** the
`dacan-qwen4-35b-linux-x64-portable.bin` file is built for an AVX2 baseline. On a CPU without AVX2 (AVX only or
SSE4.2: Xeon E5 v1/v2, Nehalem/Westmere) use `dacan-qwen4-35b-linux-x64-portable-sse42.bin` from the same
release instead: it is built with an SSE4.2 CPU baseline, still picks the AVX-512 / AVX2 kernels at run time
when the CPU has them (`dacan --cpu-isa` reports the selection), and falls back to AVX or SSE4.2 kernels
otherwise. Only experts computed on the CPU are slower; a model whose experts fit in VRAM decodes at the
same speed. Check before downloading:
`ldd --version` (2.38 or newer) and `nvidia-smi --query-gpu=name,compute_cap --format=csv`. The older
[v0.53 archive](https://github.com/tirex999/DACAN/releases/download/v0.53/dacan-qwen4-35b-linux-x64-sm75.zip)
is kept for Ubuntu 26.04 (glibc 2.43+) systems with Turing (SM 7.5) cards: on Ubuntu 24.04 it stops with
`libm.so.6: version GLIBC_2.43 not found`, on RTX 30/40/50 with a *no kernel image* error.

## Quick install and update

From the root of the public [DACAN checkout](https://github.com/tirex999/DACAN) on the Linux x64 machine that
will run the model:

```bash
python3 -m venv .venv-35b
source .venv-35b/bin/activate
python -m pip install -r requirements.txt huggingface_hub
python tools/install_qwen4_35b.py --dir qwen4
```

The installer checks the CPU: on a CPU with AVX2 it takes `dacan-qwen4-35b-linux-x64-portable.bin`; on a CPU
without AVX2 it takes `dacan-qwen4-35b-linux-x64-portable-sse42.bin` from the same release, so nothing has to
be chosen by hand. It verifies the engine's SHA-256, downloads the weights into `qwen4/weights`, runs
`tools/prepare_qwen4_35b.py` (creating `qwen4/run/qwen4.json`) and prints the server command. Run the same
command again to update: an engine that already matches the release SHA-256 is kept, a missing or different
one is downloaded again, and existing weight files and the prepared config are kept. Useful options:
`--engine-only`, `--weights-only`, `--no-mtp`, `--verify-weights` (reads all weights against `SHA256SUMS`),
`--force-sse42`, `--force-prepare`, `--help`.

Then start the server and check it:

```bash
python serve/server.py --engine dacan --host 127.0.0.1 --port 8000 --config qwen4/run/qwen4.json
```

## Manual install

From the root of the public [DACAN checkout](https://github.com/tirex999/DACAN), use Python 3.10+ and a
CUDA 13 installation with `libcudart.so.13` and `libcublas.so.13`. Install the Hugging
Face CLI if `hf` is unavailable. Use a new working directory for this model.

```bash
python3 -m venv .venv-35b
source .venv-35b/bin/activate
python -m pip install -r requirements.txt huggingface_hub
mkdir -p qwen4/engine
curl -fL 'https://github.com/tirex999/DACAN/releases/download/v0.53.2/dacan-qwen4-35b-linux-x64-portable.bin' -o qwen4/engine/dacan
echo '941aac7b616e203efcef16992d1c780045ae6bcbe34db50eb4afffd1a3d8d60e  qwen4/engine/dacan' | sha256sum -c -
chmod +x qwen4/engine/dacan
qwen4/engine/dacan --version
hf download tirex999/Qwen4-35B-A3B-DACAN --local-dir qwen4/weights
(cd qwen4/weights && grep -E '  (Qwen4-.*\.gguf|pack/.*)$' SHA256SUMS | sha256sum -c -)
(cd qwen4/weights/mtp-q8-small && sha256sum -c SHA256SUMS)
python tools/prepare_qwen4_35b.py qwen4/weights qwen4/engine/dacan qwen4/run
python serve/server.py --engine dacan --host 127.0.0.1 --port 8000 --config qwen4/run/qwen4.json
```

On a CPU without AVX2, download the `sse42` file instead of the first `curl` line:

```bash
curl -fL 'https://github.com/tirex999/DACAN/releases/download/v0.53.2/dacan-qwen4-35b-linux-x64-portable-sse42.bin' -o qwen4/engine/dacan
echo '0fba55d6ded1290ed98782a69aaae6c5ffcbe62f316703ac5f9be5bc8c7eb9bb  qwen4/engine/dacan' | sha256sum -c -
chmod +x qwen4/engine/dacan
```

Confirm engine **0.53** before loading the model (`qwen4/engine/dacan --version`) and that the checkout is server 0.54 or newer (the 0.53.1 server failed to start when a config had `--batch` and a `sampling` block). The first load can take several minutes.
Check `curl -fsS http://127.0.0.1:8000/health` for `loaded: true`, then send a request.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-dacan","messages":[{"role":"user","content":"197 + 211 = ?"}],"temperature":0,"max_tokens":64}'
```

The helper extracts the tokenizer from the first GGUF, builds the full 40 × 256
expert profile, and writes a new configuration directory. If the expert index uses
the earlier `-Swift-` spelling, it creates a relative symlink for shard 2 without
overwriting any file. Keep both downloaded shards, `pack/`, `mtp-q8-small/` and
`mtp-draft-vocab.bin` together. The tokenizer uses the GGUF chat template.

## What changed in 0.53

For the default 35B profile the MTP drafter now computes up to three predictions
for each fresh pair of windows. One can extend the first window. Two can supply
the first token and the draft of the second window. The verifier still decides
which tokens to emit. Larger draft windows retain their original capacity.

The CUDA kernel for the 512-channel NVFP4 down projection processes two rows per
warp and keeps the original addition order. Set `DACAN_QWEN4_DOWN16=0` before
starting the engine to compare with the previous kernel. The expert dispatch
code also distinguishes the number of expert groups from the number of routed
rows. Use the default `DACAN_QWEN4_TP_MOE=0` for this profile. The experimental
`reduce` path can change the output tokens.

Use `DACAN_DECODE_TIMING=1` to print the number of fresh chains, the draft
budget and the time spent waiting for MTP at the end of each window. Measure
throughput again with timing disabled for normal use.

## Comparing the MTP draft head

The default configuration uses Q8 drafts, `--mtp-max-t 2`, `--spec 2`,
`--spec-min-p 0.7` and two pipeline windows. Run the helper again with a fresh
output folder and `--no-mtp` to prepare a plain baseline. Stop the first server
before starting the second. The server protocol still requires `--spec 2`.
With the draft weights absent and `--suffix-draft 0`, no guesses are offered.
Compare identical prompts and sampling, separate prefill from decode, and record
draft counts along with the actual number of output tokens.

## Historical implementation notes and measurements

The following sections describe earlier experiments with engine 0.49. Their private build
options, machine paths and changing service settings are historical.

The target is 40 layers, 2,048 hidden units, 256 experts, top 8, routed width 512. The 35B checkpoint stores its PLE projections on zero-based layer 1. The native prefill router must write eight IDs and weights per token, including on its specialized 256-expert path. A ten-wide stride corrupts a batched prompt even when short requests give correct answers.

Use both target GGUF shards from the same Swift build, the matching native pack and STRP expert profile, and the tokenizer and chat template extracted from the first shard. Do not mix the 125B expert profile, draft head or vision adapter into this profile. For the scope of this measurement, the two target shards total **43,274,275,328 bytes** (40.30 GiB): routed experts NVFP4, PLE and dense projections predominantly Q8_0. The independent model-specific Qwen4 tokenizer matched 1,396/1,396 source IDs in the archived fixture; the native server renders the template’s generation span directly.

### SM75: Qwen4 expert unpack and actual parallelism (7 December)

The 0.49 TP40/MTP4 baseline reported fused NVFP4 prefill on both GPUs, but the
unpacker itself accepted only 2,560 columns and assumed 10 groups of 256 per row.
Qwen4-35B has **2,048 columns**, so it always used a gate/up launch and a separate
down launch. The old 2,048-column parity case could not catch this: it compared
the generic path with itself.

The candidate specializes eight groups per row for Qwen4, retains ten for
2,560 columns, and keeps the generic implementation for other widths or
unsuitable alignment. The log now reflects the implementation actually
selected. A fused launch unpacks three matrices; it does **not** fuse the
multiplications or remove the FP16 scratch.

| Physical GPU | Generic unpack, µs | Fused unpack, µs |
| --- | ---: | ---: |
| RTX 2080 Ti at 4B:00.0 | 47.81 | 32.74 |
| RTX 2080 Ti at 98:00.0 | 54.97 | 28.08 |

Each entry is the median of eight alternating-order measurements on the same
resident synthetic expert (512 × 2,048 per matrix), 16 repetitions per
measurement. The CUDA test also requires the expected dispatch and bit-identical
output on both physical cards: 3,145,728 FP16 values for the Qwen4 shape. A separate
host layout check used real checkpoint weights (layer 0, expert 13).

**Full-model check, 7 December, CT200.** On the same two 22 GiB RTX 2080 Ti (PCIe ×16 each),
the stock and candidate native executables loaded the same local Qwen4 weights. Tests used
one client, 34 CPU threads, 20+20 layer stages, TP40/MTP4, confidence floor 0.7,
2,048-token prefill chunks and 131,072 resident KV positions in a 1,048,576-token
logical context. VM108 started at 16:51 before the 17:00 test window and was running
throughout all arms; its CPU utilization was not measured. Each process was warmed first; every measured
request then read its entire prompt with **zero reused tokens**. These are native phase
timings, not HTTP end-to-end latencies or cold weight-load times.

| Input / output tokens | Stock prefill | Candidate prefill | Change | Stock decode | Candidate decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 / 128 | 2,132 | 2,342 | +9.85% | 98.38 | 98.33 |
| 8,192 / 128 | 2,414 | 2,643 | +9.49% | 99.66 | 99.58 |
| 32,768 / 512 | 2,540 | 2,780 | +9.44% | 99.79 | 99.26 |

Rates are tokens/s, median of three requests per build and size, in stock → candidate
→ stock order with rotated input ordering. All nine paired prefill times improved;
all 2,304 paired output IDs matched. A 32K retrieval and arithmetic control returned
the same correct answers on both builds. At 32K/512, median native prompt+decode time
fell from 18.05 to 16.95 s. **The measured gain is in prefill, not decode.**
The archived full-engine test
includes individual timings, input/output hashes, runtime SHA-256 values, and the per-GPU
dispatch markers.

To reproduce with the SM75 build, run
`sm75_nvfp4_unpack_parity 0 --time-unpack` and
`sm75_nvfp4_unpack_parity 1 --time-unpack` with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
Omit `--time-unpack` for the dispatch and numerical checks only.

**Precision.** Quantized expert weights become FP16 for the two prefill GEMMs,
which have FP16 operands and FP32 accumulation/output. The gate/up result is
written in FP32, SwiGLU produces FP16 for down, and the per-route down outputs
are combined in FP32. That is not FP32 SGEMM on fully expanded FP32 weights.
For one active expert the weight scratch is 6 MiB. At 2,048 tokens with eight
routes, the logical gate/up and down result arrays contain respectively 64
and 128 MiB of FP32 data per layer on this path. These are layout sizes, not
measured DRAM transfers. Fusing the gate/up epilogue or reducing outputs in
route order can avoid traffic without sacrificing the FP32 accumulation.

**Service snapshot, 7 December 2026.** The 0.49 build `bf31d03ccd33` was the
persistent CT200 executable. The previous two-active-slot startup exhausted VRAM
allocating peer expert weights, despite the TP setting already being present.
This run used one active request (`--batch 0`), TP push on 20 local
layers per stage, and MTP4. Parking limits, local weights and the logical context
were not reduced. Two synthetic HTTP requests on the registered worker produced
positive GPU counters for all 40 routed layers: 1,840 layer-windows on each
rank. The counters were read on graceful model unload; the same binary and
profile were then reloaded and verified by HTTP again.
This activation is not a new speedup measurement.

**The two cards do not divide the whole model 50/50 in time.** Normal prefill
pipelines *different chunks* through the 20+20 layer stages. The real T4 decode
TP path divides each routed FFN's 512 intermediate channels and 2,048 down
output rows in half. Rank-local device counters recorded 2,520 layer-windows
on each rank across the matched suite. That path does not cover T1–T3, attention,
the model head or MTP. In one passive 19-second production decode sample, the
two physical cards showed 83.4% and 70.0% NVML utilization; neither utilization
nor equal counter totals establishes equal end-to-end execution time.

For a **prefill TP** prototype the useful test is the same token chunk on
both ranks, not results from different pipeline stages. Send input activations
once per token, exchange intermediate channel halves, and reduce the top-eight
routed outputs in the original order before returning the helper's half.
For 2,048 tokens this would return 8 MiB instead of 64 MiB from the helper
(excludes the other transfers). Compare against the existing chunk pipeline
on identical cold 8K/32K inputs; this schedule is **not** enabled by this fix.

### Earlier runs: two 22 GiB RTX 2080 Ti, one text request

Measured on 6 December 2026 on CT200, with VM108 running. CUDA devices are connected by one active NVLink. DACAN splits layers 0–19 and 20–39 between the GPUs; this is **layer parallelism, not TP2**. The context limit is 1,048,576 (native RoPE). That is not a successful million-token benchmark. KV is int8, 20,480 resident KV tokens, with RAM parking **90 GiB / 64 entries / 48 h**, preserving a 20 GiB reserve.

| Configuration and input | Prefill tok/s | Decode tok/s | Output |
|---|---:|---:|---:|
| Initial page-on-demand 8,192-token request, ordinary prose | 1,661.5 | 12.3 | 128 |
| Page-on-demand after partial warmup, 4,096 tokens | 1,749.6 | 34.5 | 128 |
| PLE resident, 4,096 tokens, no draft | 1,933.0 | 74.8 | 128 |
| PLE resident, 8,192 tokens, no draft | 2,502.1 | 71.4 | 128 |
| PLE resident, 32,768 tokens, no draft | 3,217.9 | 72.2 | 128 |
| MTP window 6 (old dense draft), PLE resident, 8,192 tokens | 2,440.2 | 45.3 | 128; 47 of 405 draft tokens accepted |

These are native stage timings, not throughput including queuing, and exclude cached prompt tokens in the long rows. Fresh nonce prefixes avoid cross-request KV reuse; the generated passages are not identical between every row. The 4K run suffered 377 major faults and 33,767,424 bytes of storage reads between the first and last streamed tokens before the table was fully resident; both counters were zero after warmup. The PLE table itself is **21,760,487,424 bytes (20.27 GiB)**. With sufficient physical memory, the native option `--ple-io ram` locks that range; it does not move the weight files off the LLM disk. On this host the older page-on-demand profile is not the recommended default.

Both independent 8K key-retrieval runs returned their randomly generated keys; HTTP health, model listing and a fresh arithmetic response were also checked from another machine on port 8000. This scope does not validate multimodal input, a single 22 GiB card, performance on arbitrary prose, or the full 1M limit.

### Paired results, corrected native engine (6 December 2026)

One client, two physical RTX 2080 Ti 22 GiB, layer split 20+20, PLE in RAM, int8 KV, 34 CPU threads (33 workers plus the host thread), greedy top-k 1, seed 19. Warm model, **zero reused input tokens**. Prefill chunk = 2,048 unless noted. Every 8K row below used the same 8,192 input IDs and emitted 128 tokens. Accepted/proposed counts all guesses, not just the first guess in a chain. Total is native prompt + decode time, excluding queueing, startup and HTTP.

**PCIe condition for these numbers:** The kernel reported physical GPU 0 at **PCIe 3.0 ×2** at boot (the card supports ×16). The benchmarks did not sample both host links per request. NVLink between the GPUs was active, but that does not make these dual-×16 results. The table compares decoding modes on that boot; it does not measure the effect of PCIe width. Boot enumeration at 16:27 MSK identified the downgraded endpoint as slot 2 (4b:00.0), root port 4a:02.0. In this profile CUDA devices are ordered 1,0, so that physical card runs the second half of the model. The six-wide acceptance figures are not a host-link bandwidth test.

| Method | Prefill tok/s | Decode tok/s | Accepted/proposed | Total s |
|---|---:|---:|---:|---:|
| AR, no draft | 2,791.2 | 73.7 | 0/0 | 4.671 |
| MTP, 1 guess | 2,417.3 | 92.8 | 45/83 | 4.768 |
| MTP, 1 guess; full vocabulary | 2,432.9 | 88.5 | 45/83 | 4.814 |
| MTP, 2 guesses | 2,484.2 | 81.9 | 49/158 | 4.860 |
| MTP, 3 guesses | 2,548.5 | 71.7 | 51/231 | 5.000 |
| MTP, 5 guesses | 2,546.3 | 54.1 | 51/385 | 5.584 |
| MTP, 7 guesses | 2,589.2 | 42.8 | 51/539 | 6.153 |
| MTP, up to 3 with confidence floor 0.5 | 2,545.8 | 85.5 | 43/83 | 4.715 |
| MTP, up to 1 with confidence floor 0.5 | 2,412.0 | 91.0 | 40/62 | 4.803 |
| MTP, 1 guess; two-stage overlap enabled | 2,587.3 | 95.2 | 45/83 | 4.511 |
| AR, DFlash2-enabled binary, draft off | 2,800.9 | 73.6 | 0/0 | 4.664 |
| DFlash2 FP32 prototype, up to 7 guesses | 2,776.9 | 44.0 | 57/479 | 5.859 |

The one-guess run repeated at 92.79 tok/s with the same 45/83 accepted. Without MTP, the two runs were 73.74 and 73.75 tok/s. All output token IDs matched for these serial profiles at the same chunk size. For the six-wide MTP window, the chain counts were **43/77, 6/43, 2/6 and 0/2**: later guesses cost compute even when an earlier rejection makes them unusable. In a separate run, overlapping the two GPU stages with one guess improved this particular 8K request to **95.2 decode tok/s and 4.511 s total**; the main serial one-guess settings took 4.753–4.768 s. The overlap path reports aggregate acceptance (45/83) but does not instrument the by-depth counters, so those cells are blank in the CSV. Expanding the draft vocabulary did not change which 45 first guesses were accepted on this prompt. At chunk 1,024 both no-MTP and gated MTP produced a different fifth output token from chunk 2,048, but all 128 IDs matched **within** the 1,024 pair.

| Context, 128 generated | AR decode | MTP, 1 guess | AR total | MTP total |
|---|---:|---:|---:|---:|
| 4,096 | 74.1 | 89.8 | 3.423 s | 3.332 s |
| 8,192 | 73.6 | 92.8 | 4.664 s | 4.753 s |
| 32,768 | 71.2 | 86.9 | 13.005 s | 14.664 s |

The table uses the additional no-draft control from the executable with optional DFlash2 support disabled at runtime. The input and all 128 output IDs matched MTP at every length. A fast decode does not remove extra MTP prefill time on a long uncached prompt. With the production parking settings enabled, a second 8K test requested up to 512 tokens and emitted 512 (AR) / 512 (MTP); AR took 10.053 s and MTP took 8.842 s, including prompt processing. Output IDs matched: True.

[Per-request numbers and input/output SHA-256](../benchmarks/qwen4-35b-0.49/rtx2080ti-2026-12-06.csv) · [Exact input IDs](../benchmarks/qwen4-35b-0.49/prompts.json.gz). Hashes are over little-endian uint32 token IDs. The long-output repeat uses the same IDs as speed8192; only the cap changes from 128 to 512. The 8K and 32K key-retrieval and warm-up answers are not used to calculate prose throughput.

### What was wrong in the earlier MTP graph

The pre-fix 8K/128 runs took 1,792.8 ms to decode without MTP and 2,826.6 ms with it. Both read 8,192 new prompt tokens. They used the same prose task with different nonce prefixes, not identical token IDs. The six-wide verifier received 405 guesses and accepted 47 (11.6%). The loaded draft head was a subset (58,963 IDs). Re-encoding each archived 128-token reply produced 128 IDs and the same visible text; 15 IDs in the no-MTP reply and four in the MTP reply were outside that subset. This is coverage of canonical tokenizations, not a record of the rejected guesses. For an isolated comparison of the head, use `DACAN_MTP_FULL_HEAD=1` on the same input. A failed first guess discards the rest of that window. This ratio is **not** first-token accuracy, and the old log has no per-depth breakdown.

Two different attention errors are fixed in this branch:

- **Target (10 QSA layers):** rank 512 complete blocks of four tokens and then append only the actual incomplete tail. At 8,192 cells the old width was 2,051 instead of 2,048; the following three positions use 2,049, 2,050 and 2,051. Buffer capacity remains 2,051. The other 30 layers are GDN. The 20+20 GPU boundary is between QSA layer 19 and GDN layer 20; the second GPU's first QSA is layer 23 (indices start at zero).
- **MTP:** the old port loaded the checkpoint’s index weights but attended densely. The draft now projects its own index Q and K during decode, and its own index K during both forms of prefill. The full prompt is visible by default; an explicit window restricts candidate blocks to that window. With a window of 2,048 or smaller no ranking is needed. A rejected suffix can be overwritten by position. The three raw keys in an incomplete group and each completed pooled key survive a prefix save or restore. Index history costs 512 bytes per configured context cell per indexed draft instance (512 MiB at 1M); target-only mode does not allocate it. Old Qwen4 disk snapshots cannot supply corrected target state; the Flash profile's fingerprint and draft mode are unchanged.

The first draft pairs the target's four-stream residual at position *i* with the embedding of the known token at *i+1* and proposes *i+2*. Subsequent guesses use the preceding draft's four-stream residual and token, not its final single-stream logits input. Native verification of every emitted token is unchanged. For Qwen4 serial MTP requests the engine logs **accepted/tested by depth**; later-depth denominators count only windows that reached that depth.

The [Qwen4 reference mask](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) and [MTP implementation](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/mtp.py) are references for the contract, not the serving backend. The independent CPU check used all three real packed index tensors and synthetic hidden states: 14 context lengths through 8,195 and eight prefix rewrites/restores. Where PyTorch's unstable top-k chose other tied groups, the cutoff scores were exactly equal; stable-reference IDs matched. This does **not** establish top-1 draft acceptance or GPU decode speed.

To reproduce the index check, pass the target-specific pack and the official Transformers source file to [the oracle](../tools/mtp_qwen4_index_check.py). To test the actual kernels on CUDA, build and run `mtp_qwen4_parity`; `--geometry` only checks the layer schedule and causal widths on the host. For the throughput comparison, keep the same target build, exact prompt IDs, seed, PLE placement, cache state and output length. Compare MTP off and verifier widths of 2, 4 and 6 tokens (including the anchor). Record accepted/tested at each depth, native prefill and decode time, and compare the emitted greedy token IDs. DFlash2 is a separate comparison.

### Drafts and comparison

`tools/mtp_checkpoint.py --checkpoint <local-BF16-directory> --out <new-mtp-directory>` packs the 31 target-specific MTP weights directly from the sharded safetensors checkpoint. Only the draft’s routed layer is Q2_0; the target model remains Swift NVFP4/Q8. Native verification of proposed tokens is retained. The first fixed six-wide setting was slower than warm autoregression and was not selected.

The [weicj benchmark](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/README.md#qwen4-35b-a3b) reports 417 and 328 decode tok/s for one user at 4K/128 and 32K/128. Its [dual-card profile](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/profiles/2x2080Ti/README.md) uses tensor parallelism and the separate five-layer DFlash2 checkpoint, with up to seven proposals. Draft acceptance depends on the text; the reported multi-request rates are not single-user throughput. The DACAN numbers above do not establish parity with those results.
