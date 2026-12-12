**Verdict: no.** None of the bugs justifies cancelling the queued jobs. The training jobs and the data are sound. The one real bug is in the analysis code, which you can fix and rerun after the runs finish (re-tag rule: log the deviation; no scores exist yet).

**Planted checks**
I built these on the real A items, W2's real backbone scores, and W2's six real absent-arm runs (olmo2-1b_X_s1–s6) used as the sham runs, spread over seeds 7–15 with noise added within each seed and each item. Then I ran the frozen `analyse` and `report` functions on them.

- **Population sizes:** the primary has 414 take failures (308 away from the receptacle, 106 never moved). The non-take test has 418 (move 214, clean 91, cool 61, heat 52).
- **Backbone baseline:** −0.0164 nats on the 414 takes and +0.0191 on the 418 non-takes. Each population and each scale uses its own baseline. W2's absent arm above the backbone on the 414 gives 1.16, which matches the design.
- **Pure take-specific shortcut** (the effect falls back to the backbone's own level on take items only): r = 0.003 (−0.012 to 0.018), read as "removed: mostly the shortcut". The non-take test gives 0.98 (0.76 to 1.31), read as "kept". The standardized effect (d_z), the probability shift and the net flips all read "removed".
- **Non-shortcut** (the effect stays everywhere): r = 0.90 (0.79 to 1.00), "kept". The non-take test gives 0.90, "kept". All other scales read "kept".
- **Shortcut that generalizes across verbs:** both tests read "removed" (non-take r = −0.01).
- **For contrast**, the old population of 613 away-from-receptacle failures under a take-only shortcut gives r = 0.53, "less than two thirds removed". So the F1 fix is real.
- The frozen `--planted` self-test passes all 8 cases.

**BUGS**

1. **The "all finished runs govern" rule is applied only partly.** In `scripts/research/W2s_analysis.py`, lines 134–136 replace only `reading` and `interval` with the all-runs result. The fields `seeds`, `num`, `den` and `den_gain` keep the competent-pair values. Lines 137–139 (the other scales and the non-take test) still pass `incl=incl`.
   - **Consequence:** when competence exclusions differ by version:
     - the report's "Seeds" column (line 220) and the per-seed lists (lines 232–234) describe a different set of runs than the r and interval shown;
     - the non-take test and the other scales use a different set of runs from the primary.
   - **Evidence:** I failed competence on broken seeds 7–10 only. The primary was read from 9 runs, but the report showed "Seeds 5". The non-take test, d_z, probability shift and net flips all came out "not interpretable". With seeds 7–9 excluded, the report showed "Seeds 6" and six per-seed values next to an r computed from 9 runs.
   - **Fix:** when the rule triggers, take the whole primary result from the all-runs computation (keep the competent-pair one as a sub-entry). Pass `incl=None` to the other-scale and non-take ratios in that case.

**MINOR**
- **S2 is only partly done:** the effect-over-gap co-reading was not added. The report prints only the raw success–failure gap.
- **Net flips are a weak scale here.** The backbone's net flip is 0.000, and in one planted case it read "no effect to remove". Expect that scale to be uninformative.
- **The report and the design label the non-take test differently.** The report calls it a "pre-specified separate test"; the design (section 5) labels it exploratory. Align the wording.
- **The broken-version invariant in `W2s_check.py` (line 81) is weaker than the review asked.** It accepts any type the trajectory takes successfully, not just the selected take's type. The construction is correct anyway (below), so this does not matter for the queued data.
- **The residual line says "takes moved".** It should say "takes selected".
- **The report repeats a column when the rule triggers.** The bolded reading and "Reading with every finished run" are then identical.

**Verified**
- **S1:** both position reasons are included, b = −0.016, and the 1.163 nats / 0.442 SD inputs reproduce.
- **S3:** `scale` is passed through both the baseline and the per-seed values.
- **S4:** `acted_types` adds every "word number" instance to the object-type matches. On seed 7, rebuilding the versions gives:
  - 6,180 sham removals: 0 of an acted type, 0 of the goal type, 0 of a task-line word;
  - all 6,180 broken removals are of a type taken successfully later.
- **The check could not wave a violation through:** a sham removal of an acted type fails line 79. A broken removal of a type the trajectory never takes fails line 81.
- **The check passed at the frozen commit:** `data/check.json` records commit 2d12fbe, pass, with equal removal counts and the cue broken (about 0.85 against 0.85) for seeds 7–15.
- **S5:** the exclusion rule works when only one version is excluded and when both are excluded alike (my planted tests and the frozen self-test).
- **Minor fixes:** the residuals print (`sample.json` does contain `tokens`), the "kept" wording is changed, the seed-noise caveat is added, and the `select` docstring is fixed.
- **Jobs:** 7702518 (W2s-runs) is running and 7702519 (W2s-analysis) is pending on it.

I deleted my temporary directory `review2_tmp`, and the frozen checkout is clean. A separate `review_tmp` directory in the W2s tree was already there; it is not mine, and I left it alone.
