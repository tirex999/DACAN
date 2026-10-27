# Qwen3.8-Flash-Next at a 1M context: needles, speed, the price of YaRN

🇬🇧 **English** | 🇷🇺 [Русский](FLASH_1M.ru.md)

Measured on 27.10.2026 on the DACAN service of the .105 node (CT 200). The engine is `dacan_odin` (branch `minimax-m3`).
The model is Qwen3.8-Flash-Next NVFP4 + Q8 on 2× RTX 2080 Ti 22 GB (NVLink), 2× Xeon Ice Lake-SP ES, 384 GB RAM.

## How the service holds 1M

```
--max-context 1048576 --kv int8 --kv-resident 32768 --rope-scaling yarn --rope-scale 4
--conversation-cache-mib 24576 --conversation-cache-slots 16 --vram-reserve-mib 1024
```

- The model was trained on 262,144 positions (rope base 1e7). YaRN with a factor of 4 (1048576 / 262144) stretches the
  positions past that. At the start the engine says: `rope scaling yarn, factor 4 (freq_scale 0.25, base 1e+07,
  mscale 1.138629), --max-context 1048576 against a trained context of 262144`.
- **The whole K/V is in pinned RAM (5.16 GiB).** The cards hold a ring of the last 32,768 positions per QSA layer. At
  a 1M depth, 84-89% of the K/V block reads come from VRAM.
- The cards' expert cache: 5185 slots (13.35 GiB); at 512K it was 5364. 806 MiB of VRAM stay free.
- The container's RAM: 130 GiB after the start, up to 153 GiB with a 1M conversation parked (a 940K-token snapshot is
  16.2 GB). The container has 180 GiB.

## The needle test

`tools/flash/igolka.py`.
- **The haystack:** the Python standard library's sources (.py in name order, nothing random), 3,480,294 characters
  = **939,536 tokens**.
- **The needles:** notes "the code number of warehouse «X» is NNNN" at the depths 5/25/50/75/95%.
- **The questions:** one request per needle, greedy (temperature 0), draft window 0. The haystack is the same, so from
  the second question on its K/V comes from the conversation cache and only the question is read.

| warehouse | depth | position, K tokens | no YaRN | YaRN×4 |
|---|---|---|---|---|
| Сокол | 5% | ~47 | **missed** (twice 6182, the number of «Маяк») | 7341 ✓ |
| Берёза | 25% | ~235 | 2958 ✓ | 2958 ✓ |
| Маяк | 50% | ~470 | 6182 ✓ | 6182 ✓ |
| Кедр | 75% | ~705 | 4407 ✓ | 4407 ✓ |
| Омега | 95% | ~893 | 8615 ✓ | 8615 ✓ |
| **total** | | | **4 of 5** | **5 of 5** |

Without YaRN the model fails on the needle ~890K tokens before the question. Distances up to ~700K it handles without
the stretch. On 05.10 the same kind of test without YaRN at 462K gave 7 of 7.

The calibration at 300K characters (79,525 tokens): 5 of 5, the prompt read at 1712 tok/s.

## Speed at a 1M depth

| what | no YaRN | YaRN×4 |
|---|---|---|
| reading 939,536 tokens from scratch | 1269 s (~740 tok/s) | 1256 s (**748 tok/s**) |
| the next question: 933,888 tokens from the cache + ~5.6K new | ~25 s | ~25 s |
| generating the answer at a 940K depth | 55-65 tok/s | 48-59 tok/s |

## The price of YaRN on short requests

YaRN changes the angles of every position, not only the far ones: on a short request it is a slightly different model.
The draft head (the model's own MTP layer, `--mtp`) was trained on the plain angles. With YaRN it guesses Russian
speech worse.

`tools/flash/flash_zamer.py`: 512 tokens, t 0.9, top_p 0.95, top_k 20, seed 7.

| request | 512K, no YaRN | 1M, YaRN×4 |
|---|---|---|
| chat in Russian | 90.6 tok/s, 325 of 444 drafts accepted (73%) | 75.4-76.1 tok/s, 283 of 475 (60%) |
| Python code | 89.3-89.5 tok/s, 327 of 454 (72%) | 87.0-87.5 tok/s, 326 of 460 (71%) |

The head gets the same stretched angles as the model (`src/core/mtp.cpp`, `rope_scaling()`), so this is not a bug in
the code: the head was simply trained on other angles.

**A probe on 27.10: the plain angles for the head under the model's YaRN did not help.** The engine had a switch that is
not on this branch: the head computed its angles without YaRN and without the 1.1386 attention factor, the model with
them. The engine confirmed the switch was on.

| request | YaRN, the head on YaRN angles | YaRN, the head on plain angles |
|---|---|---|
| chat | 283/475 drafts (60%) | 283/482 and 274/486 (56-59%) |
| code | 326/460 (71%) | 320/443 (72%) |

So the acceptance does not drop because of the head's own angles but because YaRN changes the model states the head
takes as input. Chat speed can only come back by training the head under YaRN (self-distillation). That was not done:
the service stays at 1M with YaRN×4, chat ~76 tok/s.

## The service's configs

| file | what |
|---|---|
| `/root/dacan2s/dacan2_flash_odin.json` | **now**: 1M + YaRN×4 + the loop guard (md5 c06c939d) |
| `dacan2_flash_odin.json.bak_pered_1m_2710` | 512K without YaRN + the loop guard (95ef46d2) |
| `dacan2_flash_odin.json.bak_pered_petli_2710` | 512K without YaRN, no guard (the morning of 27.10) |

1M without YaRN is the same line without `--rope-scaling yarn --rope-scale 4`.

## The reasoning-loop guard

A request with a 34,768-token prompt at effort high fell into a loop. In 1131 s the model wrote 108K tokens of the same
passage: "Also \`const _tmp\` fine. Also \`const _q\` fine…". The config had no `reasoning_loop_recovery`, and the
`recover` mode (#728) did nothing without the xhigh sentence in the system message.

Now (`serve/server.py`, config `"reasoning_loop_recovery": "recover"`):
- a loop is seen by the share of 12-word passages repeated three times: ≥ 0.25 of the last 2000 words, checked every
  512 tokens;
- the thinking is closed the way the budget closes it, and the model answers at temperature ≥ 1.0 and presence penalty
  ≥ 1.5 (the client's top_p and top_k are not touched).

Tests: `serve/test_reasoning_loop_recovery.py` 18, `serve/test_server.py` 291.
