"""W8LMb GPU stages: W8LM's smoke and main stages (wf.research.w8lm.run, unchanged) with the rules-free system message.

    python -m wf.research.w8lmb.run smoke|main [W8LM's arguments]
"""
from __future__ import annotations

from wf.research.w8lmb import prompts as PB


def main(argv=None):
    PB.apply()
    from wf.research.w8lm import run as RUN
    RUN.main(argv)


if __name__ == "__main__":
    main()
