"""W2s2: generate the coded world's codebook once (no model weights; the OLMo-2-0425-1B tokenizer only) and print it
as the literal committed in wf/research/w2s2/coding.py.

    python scripts/research/W2s2_codebook.py --words <English word list>

Rules (design notes/research/W2s2_design.md, section 4; tightened after the methods review, finding S1):
1. Names: W2's OBJECTS and TARGETS (wf.research.w2.lines) plus every other entity type that occurs as "word k" in A's P
   pool or items (coding.EXTRA_TYPES, found by a full scan on 2026-12-13): 96 names.
2. A code is a consonant-vowel-consonant-vowel-consonant word from W2's alphabet. It is accepted only if:
   - with a leading space it is exactly TWO tokens, and its first token is not the first token of any accepted code
     (so no two types share a prefix token);
   - it is not an English word, and neither of its two pieces (without the space) is an English word of three or more
     letters;
   - it does not equal, contain or lie inside any entity name, and is not a word of the fixed text (FRAME_WORDS);
   - it tokenizes identically in every context of coding.CONTEXTS (it is its own pre-token).
3. W2's code (lines.CODEBOOK) is tried first for each name, in sorted name order; then codes are drawn from a fixed seed.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.w2 import lines as L  # noqa: E402
from wf.research.w2s2.coding import CONTEXTS, EXTRA_TYPES, FRAME_WORDS  # noqa: E402

SEED = "W2s2-codebook-2026-12-13-r2"


def main() -> int:
    from transformers import AutoTokenizer

    from wf.research.w2 import config as K

    ap = argparse.ArgumentParser()
    ap.add_argument("--words", required=True)
    a = ap.parse_args()
    b = K.BACKBONES["olmo2-1b"]
    tok = AutoTokenizer.from_pretrained(b["repo"], revision=b["revision"])
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    english = {w.strip().lower() for w in Path(a.words).read_text().splitlines()}
    names = sorted(set(L.OBJECTS) | set(L.TARGETS) | set(EXTRA_TYPES))
    used, firsts, out = set(), set(), {}

    def ok(c: str) -> bool:
        if c in used or c in english or c in FRAME_WORDS or any(c in x or x in c for x in names):
            return False
        t = ids(" " + c)
        if len(t) != 2 or t[0] in firsts:
            return False
        if any(len(p) >= 3 and p in english for p in (tok.decode([t[0]]).strip(), tok.decode([t[1]]).strip())):
            return False
        return all(ids(pre + " " + c + post) == ids(pre) + t + ids(post) for pre, post in CONTEXTS)

    rng = random.Random(int(hashlib.sha256(SEED.encode()).hexdigest()[:16], 16))
    kept = []
    for n in names:
        c = L.CODEBOOK.get(n)
        if c is None or not ok(c):
            while True:
                c = "".join(rng.choice(L._CONS if k % 2 == 0 else L._VOW) for k in range(5))
                if ok(c):
                    break
        else:
            kept.append(n)
        used.add(c)
        firsts.add(ids(" " + c)[0])
        out[n] = c
    print(f"# word list sha256 {hashlib.sha256(Path(a.words).read_bytes()).hexdigest()}; seed {SEED}; "
          f"W2 codes kept for {len(kept)} names")
    print("CODEBOOK2 = {")
    for n in names:
        print(f"    {n!r}: {out[n]!r},  # {'+'.join(repr(tok.decode([x])) for x in ids(' ' + out[n]))}")
    print("}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
