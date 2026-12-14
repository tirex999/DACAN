**The answer guard no longer cuts healthy code.** All three false cuts of 14.12 hit replies with ``` fences: the diversity share counted punctuation as tokens (a camera-matrix answer: 0.10 mixed against 0.49 on words alone). The share is not counted inside an open fence now, and outside code the guard needs three poor checks in a row (mixed < 0.12 and word share < 0.20). A field answer of C code ran past 50,000 tokens after the fix. The share values are printed in the cut message.

**The monitor counts the container's CPUs, not the host's.** The page said "64 cores · 68 threads" (psutil returned the whole host's cores while the container's cpuset allowed 68 threads). Cores, threads and the per-NUMA-node CPU lists now come from the process affinity: 34 cores, 68 threads.

**`system_prompt` from the config.** The server puts it in front of a request that carries no system message of its own.
