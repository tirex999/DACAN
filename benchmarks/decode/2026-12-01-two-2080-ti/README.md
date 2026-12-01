# One hour of decode on two RTX 2080 Ti cards

**Measurements on X99 with DDR3.** SMBIOS identifies a HUANANZHI X99-8D3 and DDR3 configured at 1,333 MT/s. Linux reports 251.6 GiB, all on NUMA node 0. The firmware lists two populated 64 GB slots. The Linux total is the memory figure used here.

DACAN 0.43.5 and Swift 1.5 NVFP4 ran for 3,600.1 seconds on the issue reporter’s server, from 22:06:59 UTC on 30 November to 23:06:59 UTC on 30 November 2026. The same service process served the full run. 6 long programming requests and 3 fixed controls completed, producing 108,883 tokens in total. The kernel journal contained 0 NVIDIA Xid events during the observation.

![Per-request native decode and within-response rates](decode-hour.png)

[Russian report](README.ru.md) · [Per-request measurements](requests.csv) · [Within-response measurements](decode-20s.csv) · [Ten-minute summary](decode-10min.csv)

## What slowed down this X99 system

One of the two active DDR3 channels on the first Xeon was throttling. On the two slow controls, Intel's counter measured 56.9% and 58.4% throttled cycles on `uncore_imc_5` (socket 0, memory controller 1, channel 1). The other active channel, `uncore_imc_4`, recorded 0%. Verification slowed while the model was computing experts from host memory.

The same DACAN process ran the same Python LRU request with 42 input and 600 output tokens. The model remained loaded across the five-minute idle interval, with an empty queue.

| State when the control started | Decode tokens/s | DDR3 channel cycles throttled | VRAM expert hit rate | Verify ms/window | CPU expert work ms/window | Draft ms/window |
|---|---:|---:|---:|---:|---:|---:|
| After a long response with a tool call | 17.3 | 56.9% | 87.2% | 176.50 | 151.14 | 2.37 |
| After the next long Python response | 17.7 | 58.4% | 88.7% | 174.01 | 148.22 | 2.40 |
| Repeat before idle | 42.0 | 38.2% | 96.6% | 69.85 | 41.33 | 2.40 |
| After five minutes idle | 73.9 | 0% | 97.0% | 39.77 | 11.64 | 2.33 |
| Immediate repeat | 69.7 | 0% | 96.9% | 40.58 | 12.35 | 2.36 |

The expert cache was warm in both the 42.0 and 73.9 tokens/s runs. Separately, two completed Python CSV tasks with the same 12,633 input tokens produced 55.7 and 30.0 tokens/s at 94.3% and 94.5% expert-cache hits. CPU expert work went from 18.54 to 53.67 ms/window, while drafting took 2.73 and 2.75 ms/window. Output lengths differed. Repeated inputs and sampling settings can produce different text on this stand. Expert work overlaps verification; these timing columns are not additive.

**Thermal and power readings.** Overnight GPU core temperatures during generation peaked at 63 and 80 °C. The driver reports a 91 °C hardware slowdown threshold on both cards. Across 1189 driver samples per card in the follow-up, neither card reported software or hardware thermal slowdown. The second card occasionally reported software power capping. Linux core and package thermal event counters stayed at zero on both Xeons. CPU package temperature peaked at 52 °C during the 17.3 and 17.7 tokens/s controls.

Intel's rank throttle event includes both thermal memory limits and limits from the Power Control Unit. Individual DIMM, graphics memory and board VRM temperatures were unavailable. A directed-airflow comparison over the affected DIMMs, holding the BIOS settings, engine and test input fixed, would help distinguish these triggers. [Intel Haswell Server uncore events](https://perfmon-events.intel.com/platforms/haswellx/uncore-events/uncore/)

With the engine idle, six CPU threads read memory at 6.0 GB/s for 180 s. The measured channel throttle fraction stayed below 0.1% throughout. The next decode control ran at 71.7 tokens/s. A short sequential read of the same buffers immediately before and after the idle interval gave medians of 12.79 and 12.56 GB/s. This access pattern did not reproduce the model's throughput change.

Throttle percentage is the all-rank `UNC_M_POWER_THROTTLE_CYCLES` event divided by channel clock ticks. Both counters are scaled by PMU enabled/running time. Every control in the table has full decode-interval coverage. Linux EDAC lists four 64 GiB DDR3 modules, two on each active channel of socket 0, memory controller 1. Physical slot labels require the board's own markings. [stage-timing.csv](stage-timing.csv) · [12-second hardware windows](ddr3-windows.csv)

## Native decode, tokens/s

| Request type | Completed | First | Last | Min–max | Median |
|---|---:|---:|---:|---:|---:|
| Python, tools disabled | 3 | 56.1 | 23.7 | 23.7–67.3 | 56.1 |
| Python, automatic tool selection | 3 | 24.9 | 38.1 | 24.2–38.1 | 24.9 |
| Fixed LRU question, 71,580 input tokens | 2 | 12.9 | 14.3 | 12.9–14.3 | 13.6 |
| Fixed LRU question, short input | 1 | 12.6 | 12.6 | 12.6–12.6 | 12.6 |

## What changed during the hour

The first four long requests averaged 56.1 → 24.9 → 24.2 → 67.3 tokens/s. The run returned to the fast range without a service restart. Two successive 12,883-token requests decoded at 24.9 and 24.2 tokens/s. One read the full prompt and the other reused 12,878 tokens. The first of those two emitted ordinary answer text, the second emitted a function call.

The same tools-off prompt reached final text at 56.1 and 23.7 tokens/s, a 2.37× difference. Draft acceptance was 85.22% and 84.73%. Expert-cache hits were 94.6% and 94.5%. Decode milliseconds divided by (generated tokens minus accepted draft tokens) rose from 52.1 to 120.0. This derived measure locates the difference in time spent per effective step. The follow-up above measures those stages.

During each request’s answer-text phase, the medians of the engine’s live rate samples were 53.6 and 25.4 tokens/s. This isolates what a streaming user saw after reasoning.

All 32,768 generated tokens of the 67.3-token/s request were reasoning tokens. That request reached its output limit. The earlier 56.1-token/s request included a final text answer. The CSV identifies text answers, tool arguments, and reasoning-only output separately.

Inside that same reasoning-only response, 4 slow windows (at most 30 tokens/s) had a median of 16.4. The 16 fast windows (at least 50 tokens/s) had a median of 92.9. The fast windows occurred later. These subset medians describe one response.

Both of the first two requests were cold. Prefill changed from 1,002.1 to 428.7 tokens/s. The input differed by 250 tool-schema tokens. The pair's median GPU0/GPU1 SM clocks were 1875/1890 and 1875/1890 MHz. Expert cache hit rates were 94.6% and 93.9%. These aggregates cannot identify the stage responsible for the slower steps.

The independent control used the reporter's fixed 71,580-token prompt and a 600-token response. Its completed decode rates, in time order, were 12.9, 14.3 tokens/s. The original issue recorded 26.7 and 63.0 tokens/s on this same input. Actual outputs can differ at temperature zero. [Original measurements and script](https://github.com/tirex999/DACAN/issues/7)

The short form used only 42 input tokens and generated 600 tokens at 12.6 tokens/s during the same hour. The low rate occurred even with a short active context.

## Setup and measurement

- Two Xeon E5-2678 v3 CPUs and two RTX 2080 Ti cards, each with 22 GiB. Both cards used PCIe 3.0 ×16 and NVLink NV2. The native context limit was 1,048,576, resident KV was 32,768 and the conversation cache budget was 120 GiB over 16 slots. Parallelism was set to 0.
- One service restart after an empty queue, before the clock started. The long workloads used an identical 800-row CSV and requested a Python aggregation module with tests. The four-request pattern was tools off, auto, auto, off. Temperature 0, seed 7, high reasoning, output ceiling 32,768 tokens. The tool schema accepted generated source as data. No generated code was executed.
- The separate control used the reporter’s Python LRU question, temperature 0, seed 1, reasoning disabled and an output limit of 600 tokens. For the long control, 280,000 characters of the server’s Python 3.10 standard library preceded the question. Native decode excludes queueing, prompt reads, and API delivery time.
- The live collector sampled every two seconds (1,800 snapshots). The lower plot shows non-overlapping 20-second bins with at least 12 seconds of valid samples, from token count differences within a single response. The final partial response contributes eligible time windows only. Whole-response averages in the table require a completed request.
- 2 initial control attempts hit their client timeout while waiting or reading the prompt. They have no completed decode rate. The retry allowed a longer wait. The service and main workload continued.
- GPU PCIe receive telemetry samples host-facing traffic. The GPU indices follow the driver. This counter does not measure NVLink traffic or the bandwidth ceiling of the link. The KV hit and byte counters in the CSV come from the native log and can span requests.

The installed binary contains both `DACAN_DECODE_TIMING` and `DACAN_SPLIT_TIMING`. Both were off during this run. The first provides request-level verify, commit and draft timing. The second reports host-side time per stage and is cumulative across verification windows. Consecutive snapshots and window counts are needed to compare individual requests.

Both 32,768-token requests used the entire limit for reasoning (67.3 and 38.1 tokens/s). At the end of the hour the server counted 9,690 output tokens in one additional, disconnected response. The 108,883-token total counts the nine completed requests. The hardware sampler recorded 1,677 generating snapshots, 122 reading snapshots and one idle snapshot. The service returned to idle with an empty queue.
