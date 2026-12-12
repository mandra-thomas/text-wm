"""W8LMb: W8LM's prompt with the rules statement removed (notes/research/W8LMb_design.md, section 2).

The ONLY change from W8LM is the system message: it keeps W8LM's first two sentences (the role) and drops "Rules of the
house:" and its seven rule lines. The user turn (history, action, X2's yes/no question), the readout, the chat
template and everything else are W8LM's. `apply()` installs the rules-free system message into W8LM's frozen prompt
module, whose `messages` reads the module-level SYSTEM at call time, so every W8LM function then renders rules-free
prompts.
"""
from __future__ import annotations

import difflib

from wf.research.w8lm import prompts as PR

RULES_STATED = PR.SYSTEM
_ROLE, _RULES = RULES_STATED.split("\nRules of the house:\n")
SYSTEM_RULES_FREE = _ROLE


def apply() -> None:
    PR.SYSTEM = SYSTEM_RULES_FREE


def prompt_diff() -> str:
    """The unified diff of the system message, W8LM (rules stated) to W8LMb (rules free)."""
    return "\n".join(difflib.unified_diff(RULES_STATED.splitlines(), SYSTEM_RULES_FREE.splitlines(),
                                          "W8LM system message (rules stated)", "W8LMb system message (rules free)",
                                          lineterm=""))
