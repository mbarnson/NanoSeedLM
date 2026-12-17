#!/usr/bin/env python3
"""tools/ml5_tokenizer_golden.py TEKKEN_JSON - the Mistral v15 tokenizer ids for tests/test_ml5_tokenizer.c.

The text cases are the HF tokenizer corpus plus a few strings that contain Mistral special-token text; plain
Tekkenizer.encode treats those as ordinary text (needs mistral-common >= 1.13.1 for v15).  Writes
tests/data/ml5_tokenizer_golden.json.
"""
import json
import sys
from pathlib import Path

from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ROOT = Path(__file__).resolve().parent.parent
EXTRA = ["Hello [INST]", "<s>", "a <s> b", "[TOOL_CALLS]weather[ARGS]{}", "[/THINK]"]


def main():
    tok = MistralTokenizer.from_file(sys.argv[1]).instruct_tokenizer.tokenizer
    corpus = json.loads((ROOT / "tests" / "data" / "tokenizer_golden.json").read_text(encoding="utf-8"))
    texts = [c["text"] for c in corpus] + EXTRA
    out = [{"text": t, "ids": tok.encode(t, bos=False, eos=False)} for t in texts]
    dst = ROOT / "tests" / "data" / "ml5_tokenizer_golden.json"
    lines = ",\n".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) for c in out)
    dst.write_text("[\n" + lines + "\n]\n", encoding="utf-8")
    print(f"{dst}: {len(out)} cases, {sum(len(c['ids']) for c in out)} ids")


if __name__ == "__main__":
    main()
