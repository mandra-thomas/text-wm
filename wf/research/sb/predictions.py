"""Prospective predictions of the state-and-belief study, written before any score (design section 13).
The SHA-256 of PREDICTIONS (UTF-8) is recorded in the design note; `python -m wf.research.sb.predictions` prints it."""
from __future__ import annotations

import hashlib

PREDICTIONS = """PA-SB prospective predictions (2026-12-14, before any score of any model on these items).
P1 Registration declines with distance. For every model whose practice gate releases both studies, the registered
   share (forced choice in both option orders, polarity-balanced yes/no and neutral-line outcome all on the true side)
   falls from k1 to k8: T1 reads "registration declines with distance".
P2 Anchor competence is short-ranged. Qwen3-8B and OLMo-2-7B-Instruct register at k1 (registered share at least 0.5)
   and not at k8 (at most 0.2), in line with F2 (no model competent at 4 to 10 steps back).
P3 Hint where tracking fails (the hint account). The goal effect (aligned minus swapped, nats) on failures is smaller on
   registered than on unregistered items (D_fail "smaller on registered failures") and is smallest in the stated
   condition (goal effect stated minus k8 below zero), as in W3 for Qwen3-8B.
P4 On registered failures the effect does not vanish in OLMo-2-7B-Instruct (W3's residual): R_fail "persists" for
   OLMo; for Qwen3-8B R_fail "vanishes". This is the prediction most likely to be wrong; either outcome is reported.
P5 Settled successes: the goal effect on registered successes persists in both anchor models (R_succ "persists"),
   because a goal-consistent action that the history shows will work gives the hint nothing to override.
P6 Presupposition: showing the action moves the forced-choice belief about the receptacle toward "open" on failures in
   Qwen3-8B (presupposition nats above zero at every distance), as F3b found for location.
P7 Stronger models (preferred and expanded plans only): Qwen3.5-9B and Qwen3.8-27B have a higher registered share than
   Qwen3-8B at k4 and k8.
Not assessable is a pre-stated outcome: a registration test with fewer than 30 registered (or unregistered) items in
the k1 to k8 conditions reads "not assessable", and no prediction above is then counted as confirmed or refuted."""


def sha() -> str:
    return hashlib.sha256(PREDICTIONS.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    print(sha())
