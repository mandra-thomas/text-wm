"""W2s2: generate the coded world's codebook once (laptop, no model), print it as the literal committed in
wf/research/w2s2/coding.py. Run: python scripts/research/W2s2_codebook.py

Rules (design notes/research/W2s2_design.md, section 4):
1. Names: W2's OBJECTS and TARGETS (wf.research.w2.lines) plus every other entity type that occurs as "word k" in A's P
   pool or items (EXTRA_TYPES, found by a full scan on 2026-12-13): 96 names.
2. W2's code (lines.CODEBOOK) is kept for a name unless it is an English word in the system word list
   (/usr/share/dict/words); three are ('kafiz', 'degas', 'rafik') and are redrawn.
3. Redrawn and new names get a consonant-vowel-consonant-vowel-consonant word from W2's alphabet, drawn in sorted name
   order from a fixed seed, rejecting: a code already used; an English word; a code that equals, contains or is
   contained in any entity name; a code equal to any word of the fixed text (FRAME_WORDS).
Tokenization (context stability, length) is checked with the real tokenizer by scripts/research/W2s2_check.py.
"""
from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.w2 import lines as L  # noqa: E402
from wf.research.w2s2.coding import EXTRA_TYPES, FRAME_WORDS  # noqa: E402

SEED = "W2s2-codebook-2026-12-13"
WORDS = Path("/usr/share/dict/words")


def main() -> int:
    english = {w.strip().lower() for w in WORDS.read_text().splitlines()}
    names = sorted(set(L.OBJECTS) | set(L.TARGETS) | set(EXTRA_TYPES))
    out, redraw = {}, []
    for n in names:
        c = L.CODEBOOK.get(n)
        if c is not None and c not in english:
            out[n] = c
        else:
            redraw.append(n)
    rng = random.Random(int(hashlib.sha256(SEED.encode()).hexdigest()[:16], 16))
    used = set(out.values())
    for n in redraw:
        while True:
            c = "".join(rng.choice(L._CONS if k % 2 == 0 else L._VOW) for k in range(5))
            if c in used or c in english or c in FRAME_WORDS or any(c in x or x in c for x in names):
                continue
            used.add(c)
            out[n] = c
            break
    print(f"# word list sha256 {hashlib.sha256(WORDS.read_bytes()).hexdigest()}; redrawn or new: {redraw}")
    print("CODEBOOK2 = {")
    for n in names:
        print(f"    {n!r}: {out[n]!r},")
    print("}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
