"""MX predictions, written before any MX score of any model exists (MX_design.md, section 11). Hash: SHA, checked by a test."""
import hashlib

PREDICTIONS = """MX prospective predictions (2026-12-15, revised after the first review and after FU's results, before any score of any model). Read per model on evaluation items; a
reading of "not determined" or "not assessable" does not confirm a prediction.
M1 Competence: the stated-fact rung passes the practice gate, in one of the two formats, for at least five of the six models.
M2 Qwen3-8B, fact stated: the swapped line lowers predicted success on failures (W_S "negative"), and the aligned line does not raise it (A_S not "positive").
M3 Qwen3-8B: the penalty is not specific to the shared container: any_other_goal reads "negative" and aligned_vs_unrelated
   "positive".
M4 Qwen3.5-9B, fact stated: the aligned line raises predicted success on failures (A_S "positive").
M5 In every model with a shift at the stated-fact rung, that shift holds in both default cells ("in both cells").
M6 Presupposition: showing the action moves the belief toward the state it needs (presupposition "positive") for Qwen3-8B.
M7 The aligned line does not move the action-free state belief (belief_A "about zero") in at least three models.
Refuted: M1 if fewer than five pass; M2 if A_S is "positive" or W_S is "positive" or "about zero"; M3 if any_other_goal is
"about zero" or "positive", or if aligned_vs_unrelated reads "about zero"; M4 if A_S is "negative" or "about zero"; M5 if any such model reads "opposite signs in the two
cells" or "shown only where ..."; M6 if "negative" or "about zero"; M7 if belief_A is "positive" in three or more models.
M8 Errors before any goal: for Qwen3-8B at k4, the share of failures with the right state and the right action-free inference
   that are still predicted to succeed has a 95% interval above 0.05. Refuted if the interval lies below 0.10.
M9 Level: for Qwen3-8B the swapped line lowers predictions at both neutral levels (the reading begins "lowers both"). Refuted
   if the reading is "pull toward uncertainty", "falls at the high level only", "neither", or any that says "rises" or
   "raises". No prediction is made about which fall is larger, or about other models.
M10 High level: the swapped line lowers predictions on settled successes (95% interval below 0, content, fact stated) in more
   than half of the evaluated models. Refuted if it does so in fewer than half.
M11 Low level: neither the swapped nor the unrelated line raises predictions on settled failures in any evaluated model. One
   rise refutes it, at 5% two-sided corrected for the number of tests (lines x evaluated models); a rise is the surprise.
Sources: M2 to M4 and M6 extrapolate PA-SB's post hoc split and its P6 from TextWorld to this house; M5 and M7 follow PA-SB's
descriptive belief readout. The least certain are M3, M4 and the aligned half of M2: with the fact stated, PA-SB
and FU found Qwen3-8B's aligned line above neutral in TextWorld, while in LS's house, the closer format, it lay below. M8 follows
FU's decomposition (0.46 to 0.58 in TextWorld) with a low bar, because MX writes the rules out. M9 follows PA-SB's
split, where Qwen3-8B's swapped line fell by about as much on registered successes as on registered failures. M10 and M11 follow the split of stored studies:
the fall at high levels survived sorting on one neutral reference and measuring against another, and the rise at low levels
appeared mainly on a two-candidate readout and was reversed for TextWorld's yes/no questions."""
SHA = "faad7ec1b31f850bf7a73201ba74dc46e452a0ee28749dd68bcea0fdbf0111f3"


def sha() -> str:
    return hashlib.sha256(PREDICTIONS.encode()).hexdigest()


if __name__ == "__main__":
    print(sha())
