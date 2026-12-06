# Qwen4-35B-A3B: native DACAN 0.49 / Turing

This branch ports the native Qwen text pipeline to Qwen4-35B-A3B. It does not launch another inference engine. The default CMake build still targets the 125B Flash geometry. Build a separate SM75 executable for the 35B geometry with the same pinned CUDA SDK and GGML primitives as the existing 0.49 build:

```sh
cmake -S . -B build-qwen4 -DDACAN_ENABLE_CUDA=ON -DDACAN_QWEN4_35B=ON -DDACAN_PORTABLE=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75-real -DDACAN_BUILD_SM120_FP4=OFF \
  -DDACAN_SM120_FP4_PARITY=OFF -DDACAN_SM75_NVFP4_PREFILL=ON -DDACAN_SM75_QSA_PREFILL=ON
cmake --build build-qwen4 --target dacan --parallel
```

The target is 40 layers, 2,048 hidden units, 256 experts, top 8, routed width 512. The 35B checkpoint stores its PLE projections on zero-based layer 1. The native prefill router must write eight IDs and weights per token, including on its specialized 256-expert path. A ten-wide stride corrupts a batched prompt even when short requests give correct answers.

Use both target GGUF shards from the same Swift build, the matching native pack and STRP expert profile, and the tokenizer and chat template extracted from the first shard. Do not mix the 125B expert profile, draft head or vision adapter into this profile. For the scope of this measurement, the two target shards total **43,274,275,328 bytes** (40.30 GiB): routed experts NVFP4, PLE and dense projections predominantly Q8_0. The independent model-specific Qwen4 tokenizer matched 1,396/1,396 source IDs in the archived fixture; the native server renders the template’s generation span directly.

### Two 22 GiB RTX 2080 Ti, one text request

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

### Qwen4 MTP correction (0.49 candidate, not a measured speedup)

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
