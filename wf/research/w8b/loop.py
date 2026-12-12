"""W8b closed loop: W8's frozen language-model loop (wf.research.w8.lm_loop), on W8b's fresh episode sets.

    python -m wf.research.w8b.loop [the arguments of wf.research.w8.lm_loop]

The only change is the episode seed: lm_loop draws training seed k's episodes from CRN_SEED + k, a module-level name,
which is set here to W8b's CRN_B before the loop runs. Everything else (prompts, scorer, scoring check, resume, output
layout) is W8's.
"""
from __future__ import annotations

from wf.research.w8 import lm_loop as LM
from wf.research.w8b.prep import CRN_B


def main(argv=None):
    LM.CRN_SEED = CRN_B
    LM.main(argv)


if __name__ == "__main__":
    main()
