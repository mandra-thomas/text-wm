"""SI2c support levels (SI2c design, section 3). The SI2 logging policy (`wf.research.si2.logging_policy`, frozen at
`research-SI2-design-frozen-2026-12-11`) reads four module constants at call time; a level sets them, and nothing else
changes. L2 is SI2's own setting; L0 switches off both ways of checking before a take, leaving the lock-check family the
support it gets from random actions alone (about 200 settled steps per 20,000 episodes, as in the SI pilot); L1 is set
so that its count is near the geometric midpoint of L0's and L2's (about 800). Levels were chosen on training-data
counts only (seed 30, 3,000 episodes), never on a model's output.
"""
from __future__ import annotations

from wf.research.si2 import logging_policy as LP

#            CT_SHARE  CHECK_P  PERSIST_P  CT_CHECK_P
LEVELS = {"L0": (0.0, 0.0, 0.5, 0.5),
          "L1": (0.1, 0.1, 0.5, 0.5),
          "L2": (0.6, 0.5, 0.5, 0.5)}
NAMES = ("CT_SHARE", "CHECK_P", "PERSIST_P", "CT_CHECK_P")


def set_level(level: str) -> dict:
    """Set the logging policy's constants for this process; returns them."""
    vals = dict(zip(NAMES, LEVELS[level]))
    for k, v in vals.items():
        setattr(LP, k, v)
    return vals


def current() -> dict:
    return {k: getattr(LP, k) for k in NAMES}
