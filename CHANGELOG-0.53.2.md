# 0.53.2 — portable Qwen4-35B engine

- **The 35B engine is now a portable binary**: built against glibc 2.38 with CUDA architectures
  7.5 / 8.0 / 8.6 / 8.9 / 9.0 / 12.0a. It runs on Ubuntu 24.04+ and RTX 20/30/40/50 cards; the v0.53
  archive was Turing-only and needed glibc 2.43 (Ubuntu 26.04) and failed on everything else
  (`libm.so.6: version GLIBC_2.43 not found`, *no kernel image* on RTX 30/40/50).
- The engine is published as a single file `dacan-qwen4-35b-linux-x64-portable.bin` (download it as
  `qwen4/engine/dacan`, check SHA256, `chmod +x`); `docs/QWEN4-35B.md` updated with the requirements.
- README, `docs/INSTALL.md` and `docs/AI_SETUP.md` now name Ubuntu 24.04+ / glibc 2.38+ / RTX 20–50.
- **CPU without AVX2:** the release adds `dacan-qwen4-35b-linux-x64-portable-sse42.bin` — the same engine
  built with an SSE4.2 CPU baseline (`DACAN_ISA_FLOOR=none`): AVX-512 / AVX2 kernels are still chosen at run
  time when the CPU has them, and an AVX or SSE4.2 kernel is used otherwise. `docs/QWEN4-35B.md` updated.
