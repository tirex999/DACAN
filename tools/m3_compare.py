# tools/m3_compare.py - DACAN (25.10.2026): the minimax_m3 path's dump against the reference's.
#
# The reference (tools/m31_etalon.py --dump, torch float32 from the original safetensors) saves a dict:
#   ids, h = [the last prompt token's hidden state after every layer], logits.
# dacan-m3 --dump writes n_layer x n_embd f32 (the same states) and then n_vocab f32 logits.
# Per layer: cosine and relative error of the hidden state; then both top-8 next tokens.
#   python3 tools/m3_compare.py <reference.pt> <dacan-m3 dump> [n_layer] [n_embd]
import sys

import numpy as np
import torch


def main():
    ref = torch.load(sys.argv[1], map_location="cpu")
    n_layer = int(sys.argv[3]) if len(sys.argv) > 3 else len(ref["h"])
    n_embd = int(sys.argv[4]) if len(sys.argv) > 4 else ref["h"][0].numel()
    d = np.fromfile(sys.argv[2], dtype=np.float32)
    h = d[: n_layer * n_embd].reshape(n_layer, n_embd)
    logits = d[n_layer * n_embd:]
    worst = 1.0
    for l in range(n_layer):
        r = ref["h"][l].float().numpy()
        cos = float(np.dot(r, h[l]) / (np.linalg.norm(r) * np.linalg.norm(h[l]) + 1e-30))
        rel = float(np.linalg.norm(r - h[l]) / (np.linalg.norm(r) + 1e-30))
        worst = min(worst, cos)
        print("слой %2d: cos %.6f, отн. ошибка %.4f, |h| эталон %.4g / dacan %.4g" % (l, cos, rel, np.linalg.norm(r), np.linalg.norm(h[l])))
    rl = ref["logits"].float().numpy()
    print("logits: cos %.6f" % (np.dot(rl, logits) / (np.linalg.norm(rl) * np.linalg.norm(logits))))
    for name, lg in (("эталон", rl), ("dacan ", logits)):
        p = np.exp(lg - lg.max())
        p /= p.sum()
        top = np.argsort(-lg)[:8]
        print(name, " ".join("%d:%.4f" % (i, p[i]) for i in top))
    print("== худший cos по слоям %.6f" % worst)


if __name__ == "__main__":
    main()
