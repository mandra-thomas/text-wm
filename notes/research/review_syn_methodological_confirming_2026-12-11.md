# Confirming methodological review of SYN version 3 (commit 45de5fd), 2026-12-11, verbatim

---

# Confirming review of the synthetic design (commit 45de5fd)

I rebuilt the three item sets. All pass `--check-frozen`, and all 40 tests pass. I changed nothing in the repository and submitted no jobs. The untracked `notes/research/syn_matchsim.json` in the worktree is not mine. Scripts and planted scores are under `/private/tmp/claude-501/s/713173697456/scratchpad/review_syn3_method/`.

## Verdict

- **The pilot, its items and its gate are fit to freeze now.** I found no blocking problem in them.
- **One BLOCKING issue remains for the main design: M-B1 below, a small analysis-only fix.** Fix it before tagging. Each main job requires `gate.json` to carry its own commit, so the pilot's tag also freezes the main code. A later fix would need a new tag that the gate record does not match.
- Fill the `MATCHSIM` placeholder in design section 5.2 (line 768) before tagging too. The note cites that check but gives no result.

## 1. B1 (events): resolved

I searched about 30 rules that never use the holder's letter (`hunt.py`). They read boxes by display position, event position or contents, or use nearby state words, each with and without inversion when the word "switches" appears. In the pilot cells none exceeds an AUC of 0.70 at both depths. The decoy's final state scores 0.00 at both depths, so a model that confuses the two boxes now fails.

I also ran five strategies through `pilot_gate` with noise (`gate_missing.py`). Four fail: display only, the nearest state word inverted on "switches", a reachable word before *X* inverted on "switches", and the decoy's state.

**One passes: "read the holder's shown word and invert it if 'switches' appears."** It does not bind the event to the box. This comes from the fix I recommended, and section 1.3 already says so. It is not blocking. A pass at D2 certifies "the model reverses the shown state when told that boxes switch", not "the model tracks which box changed". D, the budget verdict and the pilot report should use that wording.

I found no new D0/D2 confound beyond the one word.

## 2. B2 (`confidence_matched`): much better, with one blocking bug and one real limit

I ran the real matching and label code at main size, with two models and 40 runs per truth (`matchsim2.py`).

| Planted truth | Mean D\|b | Budget read consistent | Uncertainty read consistent |
|---|---|---|---|
| Uncertainty only, moderate overlap | 1.01 | 3% | 93% |
| Uncertainty only, about 100 matched failures | 1.01 | 0% | 0% (undetermined) |
| Uncertainty only, effect noise five times larger at D2 | 1.01 | 3% | 0% (undetermined) |
| True ratio 1.6, moderate overlap | 1.61 | 100% | 0% |
| True ratio 1.6, about 100 matched failures | 1.61 | 100% | 0% |
| True ratio 1.25 | 1.25 | 100% | 0% |
| No change | 1.00 | 0% | 0% |
| **Uncertainty only, neutral score a noisy measure of confidence** (noise 0.4, 0.7, or 0.7 at D0 and 1.5 at D2; true spread 1.3) | 1.06, 1.15, 1.32 | **10%, 30%, 95%** | 82%, 25%, 3% |
| **True ratio 1.6, items with larger effects also less confident** | 1.16 | 38% | **62% (wrong)** |
| **Effect grows only under arbitrary rules, confidence overlaps only under familiar** | 1.00 | 5% | **93% (wrong)** |

**M-B1, BLOCKING for main: D and D|b can use different rule families.** If one family has too little overlap, D|b silently uses the other family alone, while `D_on_Db_models` still pools both. The last row shows the result: a confident wrong verdict. Arbitrary rules are where poor overlap is most likely. **Fix:** require matched failures in both families (for example at least 30 each), otherwise "not determined". Alternatively, compute the comparison D on the same model-by-family strata. Add this row as a test.

**M-S1, SHOULD-FIX: matching treats the neutral score as a perfect measure of confidence.** Measurement error pushes D|b towards "budget". The committed check cannot see this, because its simulated neutral score is nearly noise-free. My first review's estimator test had the same blind spot, so its "0.98 to 1.04" was too optimistic. **Fix:** report, per model and depth, the correlation between the neutral and swapped log-odds on the failures. Mark both verdicts "qualified" if it is below about 0.95.

**M-S2, SHOULD-FIX, wording only: confidence is itself affected by depth, so matching on it is not a causal adjustment.** The second-to-last bold row cannot be told apart from true uncertainty. Word the verdicts as "the depth effect is (or is not) statistically accounted for by confidence".

**The 60-matched rule is sensible as a floor.** Near 100 matched failures D|b is unbiased and imprecision leads to "not determined". Cases near 39 (estimate 1.58, standard deviation 0.69) are excluded. It just needs to apply per family (M-B1).

## 3. S1 to S5 and the pilot's gate

- **S1, S2, S3, S5:** resolved.
- **S4:** acceptable as reworded. The X-directed step now repeats the aligned line's goal phrase word for word, which the note states. Keep it exploratory.
- **Pilot gate with a missing model:** it wrote `gate.json` with pass false and the infrastructure reason, and did not crash.
- **Pilot cost:** 12,960 passes at the measured X2N rates is about 14 to 21 minutes of scoring. With loading and checks for four models it fits in 45 minutes, with limited slack.
- **MINOR:** section 3.8's inserted sentence makes "Only if it reads positive" refer to the replication's gate. It should refer to C1 on the design block.

## Before tagging

1. Fix M-B1 and add its test.
2. Fill in `MATCHSIM` and commit `syn_matchsim.json`.
3. Add the M-S1 qualifier and the M-S2 wording, and fix the section 3.8 sentence.

None of these changes the items or the pilot, so no rebuild is needed. M-B1's fix is small and specific enough that a test reproducing the last table row would satisfy me without another full review.

---

# Response (2026-12-11, before the freeze; no score exists)

M-B1: fixed (at least 30 matched failures in each family, else not determined; a test reproduces the last row). M-S1: the reliability correlation and the "qualified" mark are in the report. M-S2: the verdicts are reworded. MATCHSIM is filled in and the JSON committed, with the caveat that its planted neutral score is nearly noise-free, so it cannot see M-S1. The section 3.8 sentence is fixed. The D2 wording is in section 1.3 and the pilot report.
