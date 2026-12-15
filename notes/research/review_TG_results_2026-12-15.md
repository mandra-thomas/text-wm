# Independent review of TG_results.md

I recomputed the Qwen results from the raw score files with my own script, and the from-scratch tests from the per-run metrics.

**Result:** no blocking findings, 7 major, 9 minor, 5 nits. The frozen part (sections 2 to 5) is numerically correct and its labels are applied and quoted correctly. One sentence about P2's direction is wrong, and one pre-specified secondary was never produced. The post hoc numbers are all correct, but several sentences in section 6 and the Short version say more than those numbers support. One says something the project's own output file contradicts.

Abbreviations: N = naive, W = weighted, U = uncoupled, S = naive uniformly scaled. Intervals are 95%, 16 seeds.

## Major

**1. Section 6.4, "Carried objects" bullet: "This is the only clear evidence that the weighting does more than scale." This is false, and unfavourable contrasts are left out.**
- `TG_posthoc.json`, contrast W-S, has four settled kinds whose intervals exclude zero, not one:

| Settled kind | W minus S, nats | 95% interval | Seeds positive |
|---|---|---|---|
| Carried | +1.626 | +1.244 to +2.007 | 16 |
| Failed retry | +0.623 | +0.349 to +0.896 | 14 |
| Locked box | +0.252 | +0.140 to +0.365 | 14 |
| Seen elsewhere | +0.132 | +0.018 to +0.247 | 11 |

- On failed retries and locked boxes the correct effect is zero, and the weighted model has more goal effect than plain scaling leaves (0.799 against 0.176, and 0.419 against 0.167). Weighting is worse than the rival there.
- On locked boxes the weighted model also gives more false success probability than the naive one. Aligned line: 0.033 against 0.019, N minus W −0.013 (−0.020 to −0.007), 14 of 16 seeds. Other line: 0.021 against 0.008, 16 of 16 seeds.
- Fix: add a W-minus-S column to the 6.4 table. State that weighting beats scaling on carried objects and objects seen elsewhere, loses on failed retries and locked boxes, and is undetermined on certain successes. Revise 6.5 to match.

**2. Short version, third bullet: accuracy "improves about tenfold". This holds for only one score on one task line.**
- Excess log loss on the aligned line falls from 0.192 to 0.020, about 9.7 times.
- Section 6.3's own headline table, averaged over both lines, shows 0.106 to 0.020 (5.3 times) and Brier 0.0380 to 0.0054 (7 times). Total expected log loss falls only 20% (0.430 to 0.344).
- Fix: "excess log loss falls about fivefold (about tenfold on the line naming the object)".

**3. Section 6.2 "Preserved ... keeps 86% of the exact effect", 6.5 "The legitimate effect is kept", and the Short version's "the legitimate part ... survives". These are over-claims.**
- The frozen reading says legitimate and inappropriate dependence are not separated. The post hoc split does not fix that, because the weighted model also shows 0.249 nats where the task line carries no information. A similar residue may sit inside the 0.616.
- Net of that residue, the between-group difference is 0.367 of 0.715, or 51% of the exact value (28% to 75%). The uncoupled model reaches 53%. The table prints this row but the text never comments on it.
- Within the informative group, the weighted model's effect barely follows the exact one from probe to probe (mean correlation 0.05, though the exact effect varies little there, SD 0.076).
- Fix: say the average in the informative group is 86% of exact, but only about half of the informative-minus-uninformative contrast is reproduced, as in the uncoupled model.

**4. Section 6.5: the explanation of why selectivity could not be shown is not supported, and the decisive calibration is missing.**
- "One factor happens to fit both groups" is true only relative to the weighted model. Against the exact target, scaling leaves 0.221 nats (0.168 to 0.274) where 0.003 is correct.
- A truly selective model would therefore have been about 0.22 below the scaled rival, and the W-minus-S half-width is 0.108. These probes could have shown real selectivity. The weighted model did not show it because it keeps 0.249.
- The sentence also mixes quantities. The naive *effect* in the uninformative group is 0.35 of the other group's, but its *excess*, which is what the sentence is about, is 0.49 (0.891 against 1.827).
- Missing comparison: the uncoupled model itself. Against the naive model scaled to U's mean, U is −0.023 (−0.092 to +0.046) in the uninformative group. Its per-probe error is larger than the scaled rival's by 0.200 (0.168 to 0.232), 16 of 16 seeds. So even training on unbiased data does not beat this rival, and the rival's lower per-probe error is not evidence of better correction.
- Fix: replace the explanation with this calibration. Rewrite section 7's "What would change the conclusion" accordingly, since a new probe set alone may not help if the unbiased model fails the same test.

**5. Section 6.5: "No group above shows a clear difference in goal effect between them" and "behaves like a model trained on uncoupled data". This is an equality claim without a margin, and other intervals contradict it.**
- Over all 900 uncertain probes the W-minus-U goal effect is P2 itself, +0.079 (+0.007 to +0.152).
- In the uninformative group the weighted model's per-probe goal-effect error is larger than U's by 0.102 (0.021 to 0.184), 12 of 16 seeds. This is in `TG_posthoc.json` and is not reported.
- Fix: "close on average, within the P2 margin overall; slightly more goal effect and slightly lower accuracy; not determined within groups".

**6. Section 3, under the first table: both intervals exclude zero "on the side of the weighted model being slightly worse". This is wrong for P2.**
- The weighted model's mean excess is +0.013 (−0.054 to +0.081). The uncoupled model's is −0.066 (−0.119 to −0.013). Zero is correct, so on average the weighted model is nearer the exact value. P2 is positive because U undershoots.
- Fix: say "worse" only for Q3. For P2 say "more task dependence than the uncoupled model, whose own average falls below the exact value".

**7. Sections 2 and 5: a pre-specified secondary was not produced, and this is not disclosed.**
- Design section 7 promises "the excess by history length beside the weights' effective-sample profile". The frozen `lr9_metrics` and `lr1_metrics` drop the per-length fields, so `TG_metrics.json` does not contain them. The note says only "No code or design change after the freeze".
- It bears on P2. I computed W minus U by history length from the raw scores:

| History length | W minus U, nats | 95% interval |
|---|---|---|
| 0 | +0.014 | −0.075 to +0.103 |
| 1 | +0.053 | −0.053 to +0.159 |
| 2 | +0.093 | +0.001 to +0.185 |
| 3 | +0.101 | +0.026 to +0.177 |
| 4 | +0.081 | +0.005 to +0.157 |
| 5 | +0.104 | +0.022 to +0.185 |

- The gap is small at short histories and about 0.1 from length 2 on. That is compatible with the weights' effective sample falling from 0.90 to 0.56 of the episodes, but does not prove it.
- Fix: list the omission as a deviation, and report these values as computed afterwards.

## Minor

**8. Section 6.6: "The sign survives, the size roughly halves, and 12 of 16 seeds are negative either way."** This sentence follows the probability-scale result, where only 10 of 16 seeds are negative (6 positive). The size does not halve there either: −0.016 of 0.197 is −0.080 of the exact excess, the same as the frozen −0.079. Halving and 12 of 16 apply only to the log-odds version without the baseline. Without the baseline on the probability scale it is −0.018 (−0.067 to +0.030), so the sign is not established there. State each variant separately.

**9. Section 6.6: the softer reading of Q1.** "Best read as no sign of an advantage for the named object" is a post hoc softening of a frozen "difference (negative)". Say so, and say the frozen label stands. Also disclose that this check was added after the first post hoc output had been read. The script's docstring says this; the note does not.

**10. Q3 and the Short version's "gives the same accuracy ... within the margin".** The margin (0.02) is larger than the uncoupled model's whole error (0.0127). The weighted model's error is 0.0198, which is 56% higher. Give both error levels and write "no worse than the margin allows" instead of "same".

**11. Section 6.2: the two W-minus-S rows are one test shown twice.** The scaling factor forces the 900-probe means to match, so the informative-group difference is exactly −0.5 times the uninformative one (both p = 0.599). Say so.

**12. Sections 6.1 and 6.3: "does as well" and "reaches the same accuracy".** These equality statements have no margin. The W-minus-S log-loss interval (−0.004 to +0.005) is well inside 0.02, so cite that, noting that the margin was fixed for the aligned line and a different contrast.

**13. Section 3: the quantities are not fully defined.**
- The Q3, Q3a and Q3b errors use the aligned line only.
- "Share learned" is measured relative to the uncoupled arm of the same seed, which a reader learns only in 6.6.
- The exact excesses (1.588 nats in LR1, 1.814 in LR9) are never given, so a reader cannot place the naive model's 1.515.
- The prefix "seeds disagree in sign" is triggered by a single dissenting seed. Explain it.

**14. Sections 1 and 7: what the weighting needs.** The weights need each episode's *hidden layout* as well as the player's rule. Section 7 (2) mentions only the rule. Also mention the effective sample size (0.90 falling to 0.56) and the per-batch normalisation, so "the weights are exact" is not read as "the estimator is exact".

**15. Section 6.4: "every model gives these takes a success probability below 0.001" and "all models put success below 0.005".** These are averages over seeds and probes. The worst seed's mean is 0.0067 on failed retries (naive) and 0.009 on objects seen elsewhere. Single probes reach 0.50 (naive, failed retry) and 0.73 (uncoupled, seen elsewhere). Add "on average".

**16. Quantities in the metrics file that the note omits.**
- Probability-scale excess, which the design says to report beside every nats quantity: naive 0.224 of an exact 0.241, weighted 0.010, uncoupled 0.006. W minus U is +0.004 (−0.004 to +0.013), which supports P2.
- The naive model's two regression coefficients, 2.05 and 0.84. Section 5 gives only the other two models'.
- Section 5 should also say the correct number of predicted-outcome flips is zero. A perfect learner of the naive data would flip 28.6% of probes.

## Nits

**17.** The heading and first sentence of the Short version say "0.89 of the exact effect". It should be "exact excess", relative to the uncoupled model.

**18.** The learned share for the named object (0.813) comes from the post hoc file, not the frozen output, yet it sits in section 4 under "exactly as it was computed on the cluster". Mark it.

**19.** DR and DR3 are never introduced as earlier studies. Nats, KL divergence, Brier score, LoRA and Holm are undefined.

**20.** The supervised weight ratio of 0.972 is from the 2,000-episode smoke run. In the 16 full runs it is 0.953 to 0.965.

**21.** `TG_posthoc.json` has no checksum in the analysis folder. Section 8 says "copied-off run folders" without naming the archive. A TG copy exists in `text-wm-runs-archive/research_2026-12/TG`.

## Verdict

Accept after revision. The frozen conclusions stand:
- The other-object coupling is learned to a somewhat larger fraction.
- Weighted training matches uncoupled training on average dependence, and on uninformed-actor accuracy, within the fixed margins.

The central post hoc conclusion, that selective correction is not shown, is also right. Findings 1 to 6 need correcting before section 6 or the Short version is cited. Finding 7 needs disclosing.

## What I verified

- **Primary tests and Qwen checks, from raw scores:** Q1, P2, Q3, MC1, MC2, Q3a and Q3b, with intervals, p-values and seed counts. All match. I checked the Holm values by reading the code and the report.
- **Section 5:** every quoted value matches.
- **Section 6:** every table and interval in 6.1 to 6.4 matches. In 6.6 the estimates and intervals match, but not the seed-count sentence (finding 8). Rerunning the authors' post hoc script gives a byte-identical file.
- **Probe groups:** the 600/300 split is clean, with nothing between 0.041 and 0.647 nats.
- **Labels and readings:** the reading rule was applied as frozen, and the four joint readings are quoted verbatim.
- **Files:** the design copy is identical to the tag, the analysis checksums match, and all 48 reused Qwen score files and the probe file match their recorded hashes. N and W have equal token counts and different data hashes at all 16 seeds.
- **Cluster logs:** job IDs, states, run times, GPU time, smoke gate, platform gate and run counts match the note. The first prepare job failed at the missing-tags unit test, and no training job was submitted before the second prepare finished. The code clone is clean at dd65cc0.

## What I could not verify

- The from-scratch results from raw scores. I recomputed S-Q1, S-MC1 and the retry contrast from the per-run metrics only, and they match.
- The weights themselves, and the claim that the arms share tasks and layouts. I read the code and design but did not regenerate episodes.
- The bit-identical anchor, beyond the recorded value.
- That the probe groups were defined before any model output was split by them. This rests on the authors' statement.

My scratch scripts are `/private/tmp/claude-501/s/817369473670/scratchpad/review_tg/r.py`, `/private/tmp/claude-501/s/817369473670/scratchpad/review_tg/r2.py` and `/private/tmp/claude-501/s/817369473670/scratchpad/review_tg/r3.py`. I changed nothing in the repository or on the cluster.
