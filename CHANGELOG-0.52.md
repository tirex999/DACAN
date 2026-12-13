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

## The garbage investigated through the log (Vadim: "read the model logs")

32 degeneration dumps in one day (00:51–08:56): **32/32 have thinking on and tools attached**; prompt length
does not matter (2,180…494,443 tokens), nor history (1…1,125 messages). The loops are almost all in the
reasoning (the server's recovery cuts them at 512–4,096 tokens), twice in the answer. No loops without
tools. The trigger is the "tools + thinking" mode, not context.

**Mitigation measured on 5 prone questions:** `reasoning_budget_tokens: 4096` (thinking gets cut, the
answer always has room) + `repeat_stop_tokens: 64` (a one-token loop is cut four times earlier than the
former 256). 5/5 readable answers, 4 clean endings, 1 repeat cut, 0 dumps. presence_penalty 0.5 was tried
separately — worse (2/5 loops, "…." tic), removed.

## Also

- **Recovery for the model's own call format.** The model writes calls as its own soup —
  `<tool_call>​read_file><tool_call><path><tool_call>/etc/hostname><tool_call></path><tool_call></read_file>`
  (a tag before every line, no `<function=`, a zero-width space in the name) — and such a call went out as
  text with `tool_calls: null`. Under `tool_call_recovery` the `OutputParser` now recognises the form: a
  declared tool's name right after `<tool_call>` opens it, either `</tool_call>` or the reply's end closes it,
  and the body lines become the arguments. 3 new unit tests, the whole file 6/6 green; a live request returned
  a real `tool_calls` with `read_file` and its argument. The no-thinking variant with an even shorter home-made
  form (`</think>command`bash`output…`) is still text.

## Caveats

- Measurements: stand CT200 (2×2080 Ti 22 GB, sm75), one slot, short prompt; the CJK-ban price from 0.51
  (~24% in silence) was not re-measured and still stands.
