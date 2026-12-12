# DACAN 0.51 — degeneration with two slots, GPU selection, Settings layout

0.51 follows 0.50.2 and touches only the service and the web UI: the engine is not rebuilt, `ENGINE_VERSION`
is bumped to 0.1.43 for the installer, but the kernels, quants and engine flags are unchanged from 0.50.
Each item below: what was wrong, what was done and by which measurement it was checked.

## Fixed

- **Answer degeneration with two simultaneous users (`--batch 2`).** Root cause found by A/B isolation of the
  `DACAN_*` variables: the fused decode `DACAN_QFUSE=1` — under slot load a single request fell into a
  one-token loop after ~500 words ("ladoga" ×1123, "the" ×235), the same input decoded cleanly with
  `QFUSE=0`. Reproduced three ways: through the service, the engine directly with the server's env set and
  the server GEN string; all six batch flags (decode_share, yield, pipe_prefill, parallel_solo and others)
  turned out to be unrelated. **Done:** `child_env()` looks at the effective `--batch` (honoring `--slots` and
  `parallel`) and sets `DACAN_QFUSE=0` at values ≥2 with a journal line; a single slot keeps QFUSE (decode
  ~113 tok/s against ~86 without it). **A bug found on the way is also fixed:** an engine restart from the
  web UI rebuilt the arguments but not the environment, so after a 2→1 slot switch `QFUSE=0` stayed in the
  process. `restart_engine` now builds the env from the effective args (`child_env(cfg, args)`); the full
  1→2→1 cycle is verified by measurement (1: `--batch 0, QFUSE=1`; 2: `--batch 2, ctx 131072, QFUSE=0`, a
  long request without a loop; 1: `--batch 0, QFUSE=1` again).

- **One-slot degeneration analysis.** A separate case: on 12.12 at 13:11 a 46,106-token prompt without
  thinking, the answer corrupted at 1024 tokens (the 0.50.1 guard cut it off); this case's cause is not yet
  proven and is not passed off as QFUSE. **Done:** when any degeneration guard fires the server writes
  `/tmp/dacan_degen_<ts>.json` with the exact prompt ids, sampling settings and generated tokens — the next
  case can be replayed in the engine and A/B'd.

- **The chat layout broke after the release deploy.** The tree's `app.css` lagged `index.html` (the index already
  had the rail layout, the CSS was old) — the stand ran the correct 139 KB sheet, and the deployed copy
  replaced it and the chat slid. **Done:** the stand's sheet (with the Settings grid fix and the GPU card
  styles) is back in the tree; `index.html` and `app.js` already matched it. Checked with chat screenshots at
  1280×800.

- **The "Waiting for admission" pill.** Reworded: "Waiting for a free slot" when the queue is non-empty,
  plain "Waiting" otherwise — the flag also showed on an empty queue and read as invented.

- **System → Settings layout.** The configuration form drifted on the desktop when the resolution changed
  (columns overlapped, the heading broke), and at mobile width the card slid over the right edge. **Done:**
  two-column `minmax(0,1fr) minmax(220px,360px)` grid with fields and labels pinned to their columns; one
  column with stretched fields at ≤1000 px; `overflow-x:hidden`, navigation wrapping, `box-sizing:border-box`
  and card width limits at ≤640 px. Checked with headless Edge screenshots at 1920×1080, 1366×768, 1024×768
  and 390×844.

- **The 131k context cap with two slots (found by Vadim: "I don't see the context above 131k in the web
  UI").** The stand config shrank the context at two slots with `max_context_by_slots["2"] = 131072`, while
  `kv_resident_by_slots["2"] = 1004000` was larger than that context — so streaming never turned on, the
  whole KV sat in VRAM and the page could not go above 131k. **Done:** `rubber_context_args()` no longer
  shrinks the context when that slot count has its KV in pinned RAM (`kv_resident_by_slots` below the
  context): then only RAM grows with the context, while the VRAM resident ring keeps its fixed length;
  `value_of()` shows the honest per-slot value in the page. Found on the way: the batched serve with
  streaming requires `--prefill CHUNK` (with the 131k context in VRAM no chunk was needed) — the stand
  config got `--prefill 8192`. Checked with a unit test of three branches (streaming — not shrunk, 1M
  shown; no streaming — shrunk to 131,072; no KV override — old behavior) and a live start (see
  "Measurements").

## Added

- **The CJK ban by default.** The leaks live in the weights and the engine does not read the LoRA fixes, so
  the config gained `sampling.logit_bias`: 59,943 CJK-script token ids (built from the model's own
  vocabulary) at -100 for every request; a client's own `logit_bias` replaces it. Measured on the stand (one
  slot, 30 × 120-token prompts): 30/30 answers without a single CJK character with the ban; the no-ban
  control was also clean on this sample (the leaks are rare), so the ban is the guarantee, not a speedup.
  The engine takes biases only without `--batch`; with 2 slots the server warns at start.
- **The release version in About.** The engine reports its own number (`INFO engine=`) and the build manifest
  stays the fallback — so the service release number was visible nowhere. The About page got a "Release"
  row with the `SERVICE_VERSION` constant (also in `/health`); the engine still shows its own number on a
  separate row.
- **GPU selection in the web UI.** A "GPUs" card in Settings with checkboxes for the detected cards (name and
  size from `nvidia-smi`) and a save button (config key `gpu`, a change restarts the model). The layer split
  is reconciled with the number of selected cards: one card drops `--layer-split` and
  `--split-skip-if-fits`, two restore the value. The server includes a `choices` list of the cards in the
  response and validates the selection. Live smoke: `[0]` → `CUDA_VISIBLE_DEVICES=0` without a split;
  `[1,0]` → `CUDA_VISIBLE_DEVICES=0,1` and `--layer-split 22`; `gpu: [0,1]` in the file.
- **Links to the LoRA language-leak fixes** (see the README section "Language leaks"): both are tiny
  adapters to the base Qwen4-35B-A3B repairing foreign scripts in answers; applied by an external tool, the
  engine does not read LoRAs yet.

## Measurements

### One card: llm3, RTX 2080 Ti 22 GB, Debian 13, `--threads 32`, `--kv-resident 131072`

Decode of 256 tokens on an empty history, MTP spec 2; VRAM hits 21.5 of 22.5 GB in every mode.

| Context | Decode, tok/s | Engine RSS, GB | Threads |
|---|---|---|---|
| 128k | 82.6 | 38.7 | 42 |
| 256k | 77.9 | 42.3 | 42 |
| 512k | 83.3 | 45.2 | 42 |
| 1M | 78.8 | 50.9 | 42 |

Decode keeps ~6–13 cores busy, peaks over the whole pool; the node's 144 threads are not needed. At 1M 4 GB
of RAM stay free — the working point of a node with 180 GB taken by a neighbor VM is 512k.

### Two cards, stand 2×2080 Ti 22 GB (sm75)

- One user: decode 127.6–128.8 tok/s, prefill 3,610–3,871 tok/s.
- Two users (`--batch 2`): simultaneous, aggregate 13–105 tok/s — not faster than a queue, the rate is unstable.
- Context with two slots: 131,072 is the working point (decode 68–86); 262,144 fits at the price of speed.
- 1M × 2 slots through RAM (`--kv-resident 131072`): the engine starts and answers (measured: ~100 tok/s in
  one slot), the price is 34 GB of pinned RAM and a ~289 s start; on the stand with 99 GB of RAM ~26 GB stay
  free after the start.
- Context above 131k at two slots after the fix (evening of 12.12, the service already at 0.51): `/health`
  returns `max_context: 1048576`, the engine args carry `--batch 2 --kv-resident 131072 --max-context
  1048576 --prefill 8192`; two simultaneous 402-token requests — both slots decode in parallel
  (`parallel=2` in `/metrics`), the first token in 0.01 s, 33.8 and 49.1 tok/s, no loop.

### Caveats

The 1M×2 and the one-card profile were taken on 12.12.2026 on a short prompt (23–42 tokens) — the loading,
retention and decode profile, not long-prompt reading speed. The numbers are from our machines, CUDA 13,
driver 620.70.10; other cards balance differently.

## Compatibility

- The service config does not change schema: the new keys (`gpu`, `parallel`) are optional.
- The 0.50 engine works without a rebuild; the 0.51 installer downloads the v0.51 release binary.
- The QFUSE fix also applies to an old config with `slots: 2` — no separate config edit is needed.
