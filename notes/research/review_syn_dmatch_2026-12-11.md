# Independent review of the confidence-matching fix in SYN version 3 (tag commit 0fce787), 2026-12-11, verbatim

Reviewer: a fresh agent given the code and the design text.

---

**The fix is NOT fully confirmed.** It closes the reported case (one family absent), and its test is real. A mixture mismatch remains when both families clear the minimum. I rate that BLOCKING for the main run's budget and uncertainty verdicts; the pilot and its gate are unaffected.

**Evidence limit.** My main-size sweep did not finish (heavily loaded machine), so M1 rests on the code and arithmetic. One main-size run finished, with balanced matching. I have no planted wrong-verdict rate for unequal matching.

## M1, BLOCKING (main only): D and D|b weight families and models differently

D weights families equally. D|b sums raw overlap weights, so the family with more matched failures dominates. A bin's weight lies between half its matched count and that count.

Suppose the effect grows by a ratio r under arbitrary rules only, confidence explains none of it, and baselines are equal. Then D = 1 + 0.5(r − 1), but D|b = 1 + a(r − 1), where a is arbitrary's weight share. At 200 familiar and 30 arbitrary matched failures (both pass), a is 7–23%:

| r | D | D\|b | D\|b with equal weights |
|---|---|---|---|
| 1.6 | 1.30 | 1.04–1.14 | 1.30 |
| 1.8 | 1.40 | 1.06–1.18 | 1.40 |

If the intervals are tight enough, D reads "above" and D|b "equal": uncertainty supported and budget contradicted, both wrong. At 188/204 and 218/205 matched (r = 2.2) there was no problem: D 1.68, D|b 1.72.

Models have the same flaw: both can clear 60 with very different weights. The heterogeneity guard misses a flat model whose interval covers 1.

**Fix:** in `confidence_matched`, accumulate each stratum separately, divide its numerator and denominator by the stratum's summed weight (per draw, over bins kept), then add strata. Families and models then count equally, as in D. I ran this patch on the balanced case: 1.717 against 1.722. Add an unequal-overlap test and update the D|b formula in 3.4.

**Release caution:** `syn_gpu.sbatch` requires `gate.json` to carry the job's own tag commit. Retagging makes main jobs do no work. Scoring at the existing tag and analysing at a later, logged commit avoids this; `analysis.py` would then report "scored at another commit".

## SHOULD-FIX

**Holm family shrinks when D|b is absent.** `assign_labels` skips a missing contrast, so F and D face four superiority and two equivalence tests; section 3.8 says six and three. Fix: count a missing contrast as p = 1.

## MINOR

- Reliability pools both families, so a between-family difference can inflate the correlation; matching is within family. Compute it per family.
- The report omits `Db_models`, `D_on_Db_models` and matched counts, so the D shown may not be the D behind the verdict.
- Section 3.4 does not say F|b also needs 30 per depth.

## Checked and correct

By reading: `info` keys do not collide; missing and zero-bin strata count as 0 and fail; failing models' NaNs never enter pooling; with no qualifying model, both accounts read "untested"; entry is per model; F|b uses depths as strata.

**Test:** passes as committed. With the per-stratum minimum set to 0 on its planted truth, matching reads "ok" (64 and 60 familiar, 0 arbitrary) and uncertainty "consistent", so its assertions would fail.

**Design text:** matches the code for D|b's minimum, but "never reads one family" does not ensure equal mixtures.

Sweep script: `/private/tmp/claude-501/s/713173697456/scratchpad/review_syn3_mb1/sweep2.py`.

---

# Response (2026-12-11; no score of this study existed)

Every point is fixed under deviation D-SYN1 (design section 11). M1: the reviewer's normalization, with a test in which the arbitrary family matches far fewer failures. Holm: a missing contrast counts as p = 1. Minor points: reliability within family, the report's D and matched counts, and section 3.4's text. Release caution: the main job now accepts the pilot's gate record from the original tag when no scoring file has changed, so scoring and analysis both run at the new tag.

---

# The same reviewer's check of the fix (2026-12-11), verbatim

**CONFIRMED by reading, apart from one wording error in D-SYN1 to correct before tagging. Nothing blocking.**

- **Normalization:** correct. Numerator and denominator share each draw's weight sum, and a draw with no usable bin becomes NaN and counts against the label.
- **Same mixture:** yes. Families and models count equally in both D and D|b. F|b matches F likewise.
- **Holm:** correct; six and three tests always.
- **Section 3.4 formula:** matches the code. Reliability and report changes are correct.
- **Gate rule:** it cannot accept a failed gate, different items, a non-freeze or non-ancestor commit, or changed scoring code. `score.py` does not import `analysis.py`.

**SHOULD-FIX: one gap.** `gate.py` imports `analysis.py`, which holds the competence thresholds, `gate_cell` and `pilot_gate`. The rule would therefore accept an old gate after those changed. This diff leaves them untouched, so accepting the pilot's record is valid now. But D-SYN1's "gate and everything they import are then identical" is false. Say instead that `analysis.py` changed, but none of its competence-gate code did; recheck by hand at any later tag.

My partial sweep supports the fix. At 202/103 matched (effect 2.2 times, arbitrary only), D is 1.56; D|b was 1.42 before and 1.57 after. Old code gave no wrong verdict there (20 runs).

---

Response: the sentence in D-SYN1 is corrected, with the list of what changed in `analysis.py`.
