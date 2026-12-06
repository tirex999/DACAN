# Native tensor-parallel MoE operator probe (SM75)

This operator is **not a TP2 mode of the model server**. It compares DACAN's own grouped NVFP4 routed FFN against sharding each selected expert across two GPUs. Weights remain resident; there is no timed disk or CPU weight transfer. Attention, GDN, shared experts, routing logits, MTP and parking are not included.

The fixture reads the original quantized blocks and per-expert scales for 24 actual experts of layer 0. The hidden width is 2,048 and intermediate width is 512. Routing coefficients and input activations are deterministic test data, not a captured request. Each position uses eight experts; windows of one, two and four positions exercise 8, 11 and 17 distinct experts.

Both ranks keep half the intermediate channels (256 each). Gate/up split by output rows; down splits by the matching input columns **inside every output row**. Both use the native Q8_1 activation/grouped expert kernels. Each rank combines its own expert outputs with the routing weights. A peer read adds the two FP32 partial vectors; the result is available on both GPUs. This is different from giving each GPU half the *experts*, or half the *layers*.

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
