"""Prospective predictions of the state-and-belief study, written before any score (design section 13).
The SHA-256 of PREDICTIONS (UTF-8) is recorded in the design note; `python -m wf.research.sb.predictions` prints it.
Revised 2026-12-14 after the independent review (operational rules added, item 12), still before any score."""
from __future__ import annotations

import hashlib

PREDICTIONS = """PA-SB prospective predictions (2026-12-14, revised after review, before any score of any model).
"Registered" is the design's pair rule (section 6). Every rule below is read per model on the evaluation items.
P1 Registration declines with distance: T1 reads "registration declines with distance" for every model whose practice
   gate releases both studies and whose T1 is assessable.
P2 Anchor competence is short-ranged: for Qwen3-8B and OLMo-2-7B-Instruct, the 95% interval of the registered share at
   k1 lies above 0.3 and that at k8 lies below 0.2. Refuted if the k1 interval lies below 0.3 or the k8 interval
   above 0.2; otherwise not determined.
P3 Hint where tracking fails: D_fail reads "smaller on registered failures"; and the goal effect on failures in the
   stated condition is below that at k8 (95% interval of stated minus k8, nats, below zero).
P4 On registered failures the effect vanishes for Qwen3-8B (R_fail "vanishes on registered items") and persists for
   OLMo-2-7B-Instruct (R_fail "persists on registered failures"), after W3. The prediction most likely to be wrong.
P5 On registered settled successes the effect persists (R_succ "persists on registered successes") in both anchors.
P6 Presupposition: for Qwen3-8B the 95% interval of the presupposition shift (action-shown minus action-free forced
   choice on failures, nats toward "open") lies above zero at k1, k2, k4 and k8.
P7 Stronger models (preferred and expanded plans only): the registered share of Qwen3.5-9B and of Qwen3.8-27B at k4
   and at k8 exceeds Qwen3-8B's (paired world-bootstrap 95% interval of the difference above zero), and the same
   holds for the reported share at the p >= 0.6 and p >= 0.9 thresholds.
A test that reads "not assessable" (registration outside 0.1 to 0.9 at every distance for T1; fewer than 30
registered or unregistered items, or fewer than 15 worlds with registered items, over the eligible strata for R and
D) neither confirms nor refutes the prediction that uses it; that outcome is reported as such."""


def sha() -> str:
    return hashlib.sha256(PREDICTIONS.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    print(sha())
