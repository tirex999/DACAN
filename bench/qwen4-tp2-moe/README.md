# Native tensor-parallel MoE operator probe (SM75)

This operator is **not a TP2 mode of the model server**. It compares DACAN's own grouped NVFP4 routed FFN against sharding each selected expert across two GPUs. Weights remain resident; there is no timed disk or CPU weight transfer. Attention, GDN, shared experts, routing logits, MTP and parking are not included.

The original TPM1 fixture reads the original quantized blocks and per-expert scales for 24 actual experts of layer 0. The hidden width is 2,048 and intermediate width is 512. Routing coefficients and input activations are deterministic test data, not a captured request. Each position uses eight experts; windows of one, two and four positions exercise 8, 11 and 17 distinct experts.

Both ranks keep half the intermediate channels (256 each). Gate/up split by output rows; down splits by the matching input columns **inside every output row**. Both use the native Q8_1 activation/grouped expert kernels. Each rank combines its own expert outputs with the routing weights. A peer read adds the two FP32 partial vectors; the result is available on both GPUs. This is different from giving each GPU half the *experts*, or half the *layers*.

## Committed-route replay (Qwen4-35B, MTP-4 investigation)

A dedicated non-batched AR worker captured layer 0 **after the real router**, before the experts. Its only inputs were controlled 4K, 8K and 32K prompts. For 56 committed rows the positions and token IDs were checked against the AR references. They cover 128 experts and 50 distinct ordered top-eight routes. The Swift GGUF, input hidden vector, router IDs and probabilities are the same in all arms. No user prompts, captured activations or weights are published here.

Two alternatives are measured against the original single-graph TP2 and both unsharded cards: **routed pull** reads all eight partial rows from the peer during the final sum; **reduced push** writes only the weighted vector into the peer's inbox before the local final add. Graph outputs on both devices are checked against the event implementation twice, after poisoning the buffers and changing the hidden input. Worst relative L2 against the full FFN is below 1e-7.

| Positions | Best unsharded, µs | TP2 original | TP2 routed pull | TP2 reduced push |
|---:|---:|---:|---:|---:|
| 1 | 58.69 | 67.09 | 66.83 | 66.52 |
| 2 | 94.79 | 97.28 | 100.85 | 95.53 |
| 4 | 164.66 | 150.52 | 158.00 | 143.76 |

Each figure is the median across four different windows of each window's nine 100-call means, with replicated inputs; timings include completion on both GPUs. Reduced push beat the best single GPU on all four T=4 windows, one of four T=2 windows, and none at T=1. These are **operator microseconds, not model tokens/s**. See [measurements and individual samples](sm75-real-routes.json).

To repeat, use a dedicated worker with no other requests: set `DACAN_QWEN4_MOE_REPLAY` to a new file path before starting it in serial AR mode. The writer refuses to overwrite a file and stops after 64 committed rows. Choose offsets entirely within a single request; the probe rejects windows that cross a position discontinuity.

```sh
python3 bench/qwen4-tp2-moe/extract_fixture.py "$EXPERT_SHARD" actual.tpm --routes layer0.mrt
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 ./tp2_moe actual.tpm layer0.mrt 3 14 34 50
```

## Reproduce

Use the CUDA toolkit and the built SM75 Qwen4 kernel library from the [native engine build](../../docs/QWEN4-35B.md). From the repository root, with the build directory in `BUILD`:

```sh
python3 bench/qwen4-tp2-moe/extract_fixture.py /path/to/experts-00002-of-00002.gguf layer0.tpm
nvcc -O3 -std=c++17 -ccbin g++-12 -gencode arch=compute_75,code=sm_75 \
  -DDACAN_QWEN4_35B=1 -Iinclude bench/qwen4-tp2-moe/tp2_moe.cu \
  "$BUILD/libdacan_kernels.a" -lcudart_static -lrt -ldl -lpthread -o tp2_moe
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 ./tp2_moe layer0.tpm
```

The unsharded answer has to match bit-for-bit on both cards. Both reduced outputs have to match each other, stay finite and meet the FP32 error bound against the full FFN. The same dual-device graph is rechecked after changing the input and poisoning both intermediate and output buffers. Dropping rank 1 is a negative control. The steady-state mode starts with replicated activations, as in tensor parallelism between sharded layers. A separate input-broadcast variant includes the cost when only rank 0 initially owns the activations.

## Result on two 22 GiB RTX 2080 Ti

Microseconds per **completed operator window**, not tokens/s. Each cell below is the median of nine rotated runs of 100 windows, with an explicit host wait before the next dependent step. Independent local shards without an exchange are **not a completed result**. The multi-device graph includes the two local subgraphs, both cross-rank dependencies and both peer-sum kernels. No clock or power limit was changed.

| Positions | Full on GPU 0 | Full on GPU 1 | Shards only | TP2 with events | TP2, one graph |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.10 | 69.89 | 50.97 | 70.28 | 67.52 |
| 2 | 82.23 | 87.50 | 68.89 | 90.88 | 81.97 |
| 4 | 133.97 | 142.01 | 103.12 | 121.22 | 123.15 |


The best single GPU still wins at one position. At two positions the graph is effectively tied with that GPU; at four positions TP2 wins for this operator. All three original inputs and the changed-input controls stayed below 8e-8 relative L2. This does not justify replacing the one-token path on all 40 layers. The next comparison is to fuse the local expert accumulation with the inter-rank handoff (same numerical controls), and measure it with actual routing and the surrounding block before a serving integration. A wider speculative window only makes sense if the target accepts its extra proposals.

[Raw sample series, control errors and artifact hashes](./sm75-result.json)

## Native model integration, not just replay

The Qwen4 native verifier can run a routed FFN on both SM75 GPUs inside the serving graph. The original owner keeps attention, KV, residual and shared-expert math. This is **MoE tensor parallelism**, not tensor parallelism of every attention or dense layer.

A first version split the down dot itself: it ran on both cards, but changed greedy tokens on 8K and 32K. In the exact-row version the cards split gate/up, exchange the quantized intermediate, and each card evaluates complete 512-column down dots for disjoint output rows. Both the one-layer run and the eight-layer run reproduced the paired greedy outputs. The eight-layer MTP-4 result also matched an independent full-KV autoregressive worker on all four prompts (651 token IDs). A historical 32K worker had a different KV profile: it is not the reference for this A/B.

| Native MTP-4 mode | 8,192 in / 512 out, decode tok/s | 32,768 in / 128 out, decode tok/s |
|---|---:|---:|
| Unchanged path (eight-layer trial control) | 81.94 | 74.69 |
| Full-dot TP across eight real MoE layers | 79.71 | 72.83 |
| Same eight layers plus fused scales | 81.01 | 73.78 |
| Autoregressive, same full KV, no MTP | 78.09 | 76.61 |

On eight selected layers (four/stage) both GPUs executed 3,004 paired layer-windows. The immutable remote half of each selected expert layer uses 216 MiB on its peer, shared between both pipeline verifiers; the owning GPU reads the original cache. Noneligible shapes and batches keep the existing path. MTP-4 means one current row plus up to three draft rows, not four extra tokens. These results do not support enabling the eight-layer mode by default just to increase utilization. The positive scale-fusion result (~2%) also occurs without TP; keep it separate. The [native measurements](sm75-native-serve.json) include output hashes, both counters, PCIe width and peak CPU temperatures.

### Fully resident tables and all 40 routed blocks (7 December)

Use the Qwen4 build with `CUDA_DEVICE_ORDER=PCI_BUS_ID`. `DACAN_QWEN4_TP_MOE=rows` (or `1`) gathers half-width Q8 intermediate blocks; `push` mirrors the same quantized blocks as they are produced. Both run **the original complete down dots and the original combine**. The different experimental path which sent final reduced vectors did not keep token parity and has been removed. `DACAN_QWEN4_TP_LAYERS=N` selects up to N eligible resident layers **per stage**. Unset/0 TP stays off. Each verifier keeps its own scratch and events; even/odd verifiers reuse immutable peer weights. Only four-position, non-batched verifier windows use TP. Other windows, the prefill, attention, KV, GDN and shared expert are not claimed as TP.

On CT200 the main cache initially held 5,119 of 5,120 stage-0 experts. With the existing `DACAN_SPLIT_FULL_RESIDENT=1` the logged count was 5,120 on **each** stage with the unchanged 1M GPU KV; MTP4, confidence 0.7, scaled SwiGLU, no TP went from 102.87/97.01 to 106.90/100.95 decode tok/s (8K/512 and 32K/128). Eight TP layers with full GPU KV measured 106.92/100.98. Do not assign the table-residency or confidence gains to tensor parallelism.

For the whole routed stack, use two 22 GiB cards, stage split 20, `DACAN_QWEN4_TP_MOE=push DACAN_QWEN4_TP_LAYERS=20 DACAN_SPLIT_FULL_RESIDENT=1 DACAN_QWEN4_FUSED_SCALES=1`, MTP `--spec 4 --mtp-max-t 4 --spec-min-p 0.7`, `--pipeline-windows 2 --batch 0`, `--max-context 1048576 --kv-resident 131072`. Actual startup VRAM was 21,223/19,705 MiB. Keep an unmodified launch profile as control. This KV arrangement backs the rest of the logical context in RAM; it is **not** a measured million-token request.

| Same KV placement, one client | 8K/512 decode | 32K/128 decode |
|---|---:|---:|
| Autoregressive control, no MTP | 82.47 | 80.38 |
| MTP4, no TP | 105.78 | 98.98 |
| MTP4, all routed blocks eligible for TP2 | 105.78 | 99.03 |

The last run recorded 2,520 matching rank executions per GPU across 40 distinct layers; all four requests (651 greedy IDs total) matched both controls. At temperature 0.9 the first 192 IDs for seeds 7, 8, 7 matched the paired MTP and AR controls too. The two samples of seed 7 agreed and seed 8 differed. In the middle of the 8K/512 decode the NVIDIA utilization readings averaged 83.8% / 58.5% for this configuration; these driver utilization samples are not SM issue occupancy or proof of a bandwidth ceiling. No 100% dual-GPU claim. See [full measurements and limitations](sm75-native-serve.json).
