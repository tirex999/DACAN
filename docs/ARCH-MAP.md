# Карта архитектур DACAN: какой путь ядер где работает

Составлена 08.12.2026 на ветке `zusya/mmq-nvfp4-sm75`. Источник каждого утверждения — код дерева
(`file:line`) или замер на CT200; ничего не по памяти.

## Архитектуры стенда

| семейство | чипы | идентификация |
|---|---|---|
| CUDA cc 7.0–7.5 (Volta/Turing) | RTX 2080 Ti 22G (CT200 — прод), V100 | `cc < 800` |
| CUDA cc 8.0–8.9 (Ampere/Ada) | A100, RTX 3090/4090 | `cc >= 800` |
| CUDA cc 9.0 (Hopper) | H100 | `cc >= 900` |
| CUDA cc 12.x (Blackwell) | RTX 5070 | `DACAN_BUILD_SM120_FP4`, `DACAN_SM120_*` |
| HIP gfx906 (Vega20) | MI50/MI60 | `__HIPCC__`, `DACAN_HIP_GFX906` |
| HIP gfx11 (RDNA3) | Aurora | `__HIPCC__`, w11-ядра |
| HIP gfx12 (RDNA4) | — | `__HIPCC__`, `d.w12` |

## Пути ядер × архитектуры

### 1. MMQ prompt-эксперты (llama.cpp mmq.cuh) — покрытие 22/22 форматов

| cc 7.0–7.5 | cc 8–9 | cc 12 | HIP gfx906/gfx11 | gfx12 |
|---|---|---|---|---|
| ✓ | ✓ | ✓ | ✓ (HIP-ветка moe_mmq.cu) | ✓ |

- Инстансы типов: `CMakeLists.txt` `_dacan_mmq_cuda_types` + `list(APPEND … nvfp4 q4_0 q4_1 q2_k q3_k iq1_s mxfp4 q1_0 q5_0)`, K-кванты под `DACAN_MMQ_KQUANTS`.
- Замер 08.12: бинарь sm75 `nm | c++filt | sort -u` — ровно 22 типа `mul_mat_q_case<…>` (Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,IQ2_XXS/XS/S,IQ3_XXS/S,IQ1_S,IQ4_NL/XS,MXFP4,NVFP4,Q1_0,Q2_0).
- NVFP4 через MMQ на SM75: замер A/B — 32K-префилл 3176.8 vs 2965.9 tok/s (+7.1%), ответ бит-в-бит; гейт `DACAN_MMQ_NVFP4=1` (`moe_mmq.cu:170`), глобальные шкалы — `nvfp4_group_scales`/`swiglu_nvfp4`/`scale_down_nvfp4` (`prefill.cpp:3825,3862,3885-3900`).
- Native-FP4 MMA llama.cpp берёт только на Blackwell — общий dp4a-путь на остальных.

### 2. Fused int8 Q2_0 (`moe_fused.cu`, паки Q2_0, `DACAN_PF_FUSED=1`)

| cc 7.0–7.5 | cc 8–9 | cc 12 | HIP gfx906/gfx11 | gfx12 |
|---|---|---|---|---|
| ✗ | ✓ | ✓ | ✓ (expert_w11_kernel) | ✗ (не портировано) |

- sm80-only: `mma.sync.aligned.m16n8k32` (s8 IMMA), `cp.async` — `moe_fused.cu` (available() = cc >= 80).
- На sm75 недоступно → тот же слой идёт через MMQ.

### 3. Fused i-кванты (`moe_fused_iq.cu`, native GGUF паки)

| cc 7.0–7.5 | cc 8–9 | cc 12 | HIP gfx906/gfx11 | gfx12 |
|---|---|---|---|---|
| ✗ | ✓ | ✓ | ✓ (w11; K-кванты по `DACAN_PF_FUSED_KQ`) | ✗ |

- Гейты: `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` (moe_fused_iq.cu:137,434), HIP-ветка `native_w11_kernel` (:720+); gfx12 — `native_supported` false (:1124).

### 4. Fused NVFP4 (добавлено 08.12.2026, M3)

| cc 7.0–7.5 | cc 8–9 | cc 12 | HIP gfx906/gfx11 | gfx12 |
|---|---|---|---|---|
| ✗ | ✓ | ✓ | ✗ (не портирован) | ✗ |

- `T_NVFP4` в `moe_fused_iq.cu`: load_unit (36-байтный блок: d[4] UE4M3 + qs[32]), convert (kvalues_fp4 через table16, ue4m3_to_f32), per16 (m16n8k16 ×2), глобальные шкалы из хвоста блоба (`NativeGeom::scale_off`: s_gate/s_up до silu, s_down до routed-sum).

### 5. NVFP4-предфилл на SM75 (прод CT200 сегодня)

| cc 7.0–7.5 | cc 8–9 | cc 12 |
|---|---|---|
| ✓ (unpack→FP16→2×cuBLAS; `DACAN_SM75_NVFP4_PREFILL`, `prefill.cpp:3933-3951`) | ✓ (FP16 generic) | ✓ (FP16 generic) |

### 6. Native FP4 (Blackwell, sm120)

| cc 7.0–7.5 | cc 8–9 | cc 12 |
|---|---|---|
| ✗ | ✗ | ✓ (`src/kernels/cuda/sm120_nvfp4.cu`, `prefill.cpp:3904-3926`) |

### 7. FP16-фолбэк (`iq_dequant_*_f16`, все GPU)

| cc 7.x | cc 8–9 | cc 12 | HIP |
|---|---|---|---|
| ✓ | ✓ | ✓ | ✓ |

Дыры декодеров проверены ДВУМЯ способами по `src/kernels/cuda/iq_kernels.cu`:
(1) grep по определениям — положительные контроли найдены в том же файле: `dq_q4_0:1932`, `dq_q4_1:1944`,
`dq_q3_k:1806`, `dq_iq4_nl:1793`, `dq_nvfp4:2011`, `dq_iq1_m` (case 29); ни одного определения
`dq_q2_k`, `dq_iq1_s`, `dq_mxfp4`, `dq_tq1_0`, `dq_tq2_0` нет;
(2) switch-диспетчер `dq_dispatch` (:2063-2091): cases 2,3,6,7,8,11,12,13,14(под `DACAN_Q6K_EXPERTS`),
16,17,18,20,21,22,23,29,30,40,42 — типов 10 (Q2_K), 24 (IQ1_S), 34/35 (TQ), 39 (MXFP4) в нём нет.
Вывод: эти типы без MMQ не запускаются (FP16-фолбэку нечем декодировать).

### 8. Декод (mmvq / matrix-vector)

| cc 7.x | cc 8–9 | cc 12 | HIP |
|---|---|---|---|
| ✓ (замер: 92–101 tok/s на 2080 Ti) | ✓ | ✓ | ✓ |

Дыры: Q4_1/NVFP4 без плотного dispatch в `native_mmvq.cu`; Q6_K не в `DACAN_MMVQ_FMTS`; down-роль
экспертов без X(12) Q4_K / X(13) Q5_K / X(16..22); декодеры MXFP4/Q2_K/IQ1_S/TQ1_0/TQ2_0 отсутствуют
(два способа проверки — в п.7; отчёт инвентаризации M1 от 08.12).

### 9. Dense-проекции (внимание/PLE, `Gemm::native_mmq`)

| cc 7.x | cc 8–9 | CUDA вообще | HIP |
|---|---|---|---|
| — | — | q8_0 MMQ (E-9 draft) или FP16+cuBLAS | ✓ `DACAN_DENSE_MMQ` |

## Итог

- **SM75 (CT200)**: единственный полный путь — MMQ (теперь 22/22) + спецпредфилл NVFP4 (unpack+cuBLAS) + декод mmvq.
- **SM80+**: работают и fused-ядра (Q2_0, i-quants, NVFP4 после M3).
- **HIP gfx906/gfx11**: fused w11 есть (Q2_0 + i-quants), gfx12 — нет.
- **Blackwell sm120**: свой нативный FP4-путь.
