"""MX predictions, written before any MX score of any model exists (MX_design.md, section 11). Hash: SHA, checked by a test."""
import hashlib

PREDICTIONS = """MX prospective predictions (2026-12-15, revised after the first review, before any score of any model). Read per model on evaluation items; a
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
Sources: M2 to M4 and M6 extrapolate PA-SB's post hoc split and its P6 from TextWorld to this house; M5 and M7 follow PA-SB's
descriptive belief readout. The least certain are M3 and M4."""
SHA = "68a1656e3bbf4d09c73bb4a0b282e018f4defe29d374ed25fa01611ff703e92b"


def sha() -> str:
    return hashlib.sha256(PREDICTIONS.encode()).hexdigest()


if __name__ == "__main__":
    print(sha())
