# 0.53.2 — переносимый движок Qwen4-35B

- **Движок 35B теперь переносимый бинарник**: собран под glibc 2.38 с архитектурами CUDA
  7.5 / 8.0 / 8.6 / 8.9 / 9.0 / 12.0a. Работает на Ubuntu 24.04+ и картах RTX 20/30/40/50; архив v0.53
  был только для Turing и требовал glibc 2.43 (Ubuntu 26.04), на остальном падал
  (`libm.so.6: version GLIBC_2.43 not found`, *no kernel image* на RTX 30/40/50).
- Движок выложен одним файлом `dacan-qwen4-35b-linux-x64-portable.bin` (скачивать сразу как
  `qwen4/engine/dacan`, сверить SHA256, `chmod +x`); `docs/QWEN4-35B.md` дополнен требованиями.
- README, `docs/INSTALL.md` и `docs/AI_SETUP.md` теперь называют Ubuntu 24.04+ / glibc 2.38+ / RTX 20–50.
- **Процессор без AVX2:** в релиз добавлен `dacan-qwen4-35b-linux-x64-portable-sse42.bin` — тот же движок,
  собранный с базой SSE4.2 (`DACAN_ISA_FLOOR=none`): ядра AVX-512 / AVX2 по-прежнему выбираются на лету,
  если процессор их умеет, иначе используются ядра AVX или SSE4.2. `docs/QWEN4-35B.md` дополнен.
