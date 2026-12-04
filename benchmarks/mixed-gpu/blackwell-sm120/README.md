# DACAN on Blackwell. Prefill and decode

[Русский](README.ru.md) · [All benchmarks](../../README.md)

The rig has two Xeon E5-2680 v4 CPUs with AVX2, 251.6 GiB of DDR4, an RTX 5080 24 GB and an RTX 4090 48 GB. The tests ran on the 5080 by itself and on the 4090 and 5080 together.

All runs used the same DACAN binary and Qwen3.8-Flash-Next weights, with NVFP4 experts, Q8_0 dense weights, FP8/Q8 PLE and INT8 KV. DACAN_SM120_NVFP4=0 selects the reference implementation. Setting it to 1 enables hardware NVFP4 for prefill and decode on the RTX 5080. The engine log confirms both phases.

## 101,128-token document

Rates are medians over complete requests, in tokens per second. Each request read the entire document with an empty prefix cache. The answer check requires all three reference numbers from each of two profiles.

| GPUs | SM120 | Trials | Prefill | Decode | Output lengths | All numbers correct |
|---|---|---:|---:|---:|---|---:|
| RTX 5080 | OFF | 2 | 1635.8 | 59.5 | 2937, 2660 | 2/2 |
| RTX 5080 | ON | 2 | 1640.5 | 55.8 | 3029, 3953 | 2/2 |
| RTX 4090 + RTX 5080 | OFF | 2 | 4342.5 | 95.2 | 1877, 1899 | 1/2 |
| RTX 4090 + RTX 5080 | ON | 2 | 4414.7 | 92.8 | 2514, 2822 | 2/2 |

## Effect of the runtime change

- RTX 5080 — OFF → ON on the document changed median prefill by +0.3%, and decode by -6.4%.
- RTX 4090 + RTX 5080 — OFF → ON on the document changed median prefill by +1.7%, and decode by -2.6%.

In the dual-GPU layout the RTX 5080 handled layers 33–47 and held 7,015 expert slots in 18.06 GiB of VRAM. The RTX 4090 held 15,443 slots in 39.77 GiB. The 5080 alone held 5,472 slots in 14.09 GiB. Other model components and working buffers also consume VRAM. Enabling the switch changes expert computation on the 5080. End-to-end decode time also covers the remaining layers, expert access and speculative verification.

## Python code

The utility task asks for a module and its tests from two supplied files. In the continuation task the model completes a test file for a supplied module from a fixed assistant prefix. Only generated tokens count toward the output length.

| GPUs | Task | Trial | SM120 | Input | Output | Prefill | Decode | Finish | Code check |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| RTX 5080 | Utility | 1 | OFF | 42160 | 32768 | 1449.4 | 102.2 | length | fail |
| RTX 5080 | Utility | 1 | ON | 42160 | 100 | 1458.8 | 47.6 | tool_calls | fail |
| RTX 5080 | Utility | 2 | OFF | 42160 | 13578 | 1453.8 | 95.7 | stop | pass |
| RTX 5080 | Utility | 2 | ON | 42160 | 89 | 1466.6 | 33.9 | tool_calls | fail |
| RTX 5080 | Continuation | 1 | OFF | 57569 | 32768 | 1647.9 | 102.7 | length | fail |
| RTX 5080 | Continuation | 1 | ON | 57569 | 32768 | 1656.7 | 97.8 | length | fail |
| RTX 4090 + RTX 5080 | Utility | 1 | OFF | 42160 | 89 | 3899.7 | 89.6 | tool_calls | fail |
| RTX 4090 + RTX 5080 | Utility | 1 | ON | 42160 | 40 | 3947.0 | 28.8 | tool_calls | fail |
| RTX 4090 + RTX 5080 | Utility | 2 | OFF | 42160 | 89 | 3956.3 | 55.5 | tool_calls | fail |
| RTX 4090 + RTX 5080 | Utility | 2 | ON | 42160 | 40 | 3962.8 | 39.8 | tool_calls | fail |
| RTX 4090 + RTX 5080 | Continuation | 1 | OFF | 57569 | 32768 | 4130.3 | 262.7 | length | fail |
| RTX 4090 + RTX 5080 | Continuation | 1 | ON | 57569 | 32768 | 4131.9 | 242.9 | length | fail |

RTX 5080 generated 32,768 tokens in each mode. Across that completion, enabling SM120 changed end-to-end decode by -4.8%.

RTX 4090 + RTX 5080 generated 32,768 tokens in each mode. Across that completion, enabling SM120 changed end-to-end decode by -7.5%.

The code check parses the answer with the Python AST and looks for the requested functions and tests. It does not execute the generated test suite.

The model ended naturally on stop, reached the cap on length, and requested a tool on tool_calls. Short tool requests measure only the start of decode. The JSON also contains observed ranges from the output-token counter and the content checks.

## Reproduction

The context was 147,456 tokens and the output cap was 32,768. Each request ran in a fresh process with one client, an empty prefix cache, thinking disabled, temperature=0, top_k=1 and seed=7. NVML hardware sensor polling was disabled in the test HTTP server. DACAN supplied the prompt and decode timers.

Run the commands below against a server started with the selected DACAN_SM120_NVFP4 setting. The client reads pinned files, checks their SHA-256 digests and prints the response counters. Omitting --url prints the message checksum.

```sh
python reproduce.py --case python --url http://127.0.0.1:8080
python reproduce.py --case document --url http://127.0.0.1:8080
```

For file continuation, use a separate tokenizer directory. The following command prints the template with the same fixed Python prefix. Save it as chat_template.jinja in the copy and select that tokenizer directory in the test configuration.

```sh
python reproduce.py --prefix-template /path/to/original/chat_template.jinja
python reproduce.py --case continuation --url http://127.0.0.1:8080
```

Against the kernel reference on a physical 5080, relative L2 error was 1.12849 × 10⁻⁷ for prefill and 6.936601 × 10⁻⁸ for grouped decode.

[Per-request measurements](measurements.json) · [Client](reproduce.py) · [File continuation fixture](python-continuation-input.json)

## Automatic kernel selection per GPU

Linux candidate `2683f15` defaults to `--blackwell auto`. Eligible NVFP4 experts on the RTX 5080 (compute capability 12.0, SM120a) use native prefill and standard decode. The RTX 4090 (compute capability 8.9) uses the standard path for both phases. DACAN checks each GPU independently. Reversing the device order preserved both assignments.

```sh
dacan --blackwell-info
dacan --gpu 0,1 --blackwell on --blackwell-info
```

`--blackwell off` selects the standard kernels. The `prefill`, `decode` and `on` settings permit native SM120a kernels for prompt processing, generation or both phases, respectively. An explicit option takes precedence over `DACAN_SM120_NVFP4`. Use `--blackwell-info` to see the selection before loading weights.

One complete `auto` run on the RTX 4090 + RTX 5080 processed **101,128 uncached input tokens at 4,436.7 tok/s** and generated **2,766 tokens at 105.3 tok/s** before a natural stop. The output cap was 32,768 tokens. The answer reproduced all six reference values. The native prefill launch on the RTX 5080 was recorded in the engine log. [Engine counters and mode checks](runtime-mode.json)
