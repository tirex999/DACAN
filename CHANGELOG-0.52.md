# DACAN 0.52 — fused decode off by default: answers fell into a repeat loop

0.52 follows 0.51 and fixes one root: a repeated answer chunk on the live stand with a **single** slot.
Verified by A/B on the stand, numbers below.

## Fixed

- **A repeated phrase chunk or special tag in the answer.** Vadim on 13.12 ("бред сыпит", garbage): the chat
  answered `<tool_call>`×256 on a 34,881-token prompt (dump `/tmp/dacan_degen_1797115914.json`). Reproduced
  compactly: 35 tools + thinking, one slot, 2,180-token prompt — both runs fell into a "是被"×N loop (916
  tokens, `length`); with `DACAN_QFUSE=0` the same two runs were clean, full answers (845 tokens, `stop`,
  proper ending, reproduced 2/2 after the change). One-slot speed with the fused decode off did not drop but
  rose: 115–119 against 97–115 tok/s. On 12.12 the same root was closed for `--batch ≥ 2` only and QFUSE was
  kept for one slot as "~30% faster" — wrong for this quant.
  **Done:** `child_env()` always sets `DACAN_QFUSE=0` unless the config itself carries the key; the fast mode
  is still switched on by `"DACAN_QFUSE": "1"` in the config `env`. Journal line:
  `--batch 0: DACAN_QFUSE=0 by default`.

## Also

- The three degeneration dumps (`/tmp/dacan_degen_*.json`) share a trait: tools + thinking. A request with a
  single tool still returns textual `<tool_call> read_file>…` markup and `tool_calls: null` — a separate
  parser matter, not touched here.

## Caveats

- Measurements: stand CT200 (2×2080 Ti 22 GB, sm75), one slot, short prompt; the CJK-ban price from 0.51
  (~24% in silence) was not re-measured and still stands.
