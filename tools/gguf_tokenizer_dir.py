"""tools/gguf_tokenizer_dir.py - DACAN (25.10.2026): a model's tokenizer folder, taken from its GGUF.

serve/server.py reads the tokenizer from a folder (the config's "tokenizer"): vocab.json, merges.txt,
token_type.json and chat_template.jinja.  For a model packed by DACAN's own tools the pack writes it; for a GGUF that
carries its tokenizer in metadata (MiniMax-M3.1: tools/m31_convert.py) this writes the same files from
tokenizer.ggml.tokens / merges / token_type / tokenizer.chat_template, plus pre.txt (tokenizer.ggml.pre - the
pre-tokenizer dacan_tokenizer.Tokenizer then uses) and special.json (bos / eos ids).

    python3 tools/gguf_tokenizer_dir.py <GGUF, the first shard of a split model> <folder>
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    g = GGUFFile(pathlib.Path(sys.argv[1]))
    out = pathlib.Path(sys.argv[2])
    md = g.metadata
    if md.get("tokenizer.ggml.model") != "gpt2":
        raise SystemExit("tokenizer.ggml.model is %r: only byte-level BPE (gpt2) folders are written" % md.get("tokenizer.ggml.model"))
    tokens, merges, types = md["tokenizer.ggml.tokens"], md["tokenizer.ggml.merges"], md["tokenizer.ggml.token_type"]
    if len(types) != len(tokens):
        raise SystemExit("token_type has %d entries for %d tokens" % (len(types), len(tokens)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types))
    if "tokenizer.chat_template" in md:
        (out / "chat_template.jinja").write_text(md["tokenizer.chat_template"], encoding="utf-8")
    (out / "pre.txt").write_text(md.get("tokenizer.ggml.pre", "qwen35"), encoding="utf-8")
    special = {k: md[f"tokenizer.ggml.{k}_token_id"] for k in ("bos", "eos") if f"tokenizer.ggml.{k}_token_id" in md}
    (out / "special.json").write_text(json.dumps(special))
    print("%s: %d tokens, %d merges, pre %s, special %s, template %s" % (out, len(tokens), len(merges),
          md.get("tokenizer.ggml.pre"), special, "yes" if "tokenizer.chat_template" in md else "no"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
