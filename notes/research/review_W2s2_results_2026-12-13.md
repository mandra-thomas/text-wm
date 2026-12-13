# Independent review of the W2s2 results draft (notes/research/W2s2_results.md) and the run-record append (2026-12-13)

## What I did

I read the frozen design in full at tag `research-W2s2-design-frozen-2026-12-13` (commit 15bd472). The working-tree design is unchanged since the tag. I also read the draft, the appended "Jobs of record" section of `W2s2_runs.md`, the analysis code (`scripts/research/W2s2_analysis.py`, the `fieller` function in `wf/research/w2/analysis.py`, and `reading` and `ratio` in `W2s_analysis.py`), the outputs of record, and the archive: gates, status, logs, `jobs.txt`, every run's `run_time.jsonl`, the backbone's `DONE.json` and `run_meta.json`, and the ledger.

I recomputed every inferential quantity independently with numpy and scipy, using my own code rather than the project's functions. That covers:
- the existence interval;
- the Fieller interval for the coded kept fraction, both from the closed-form quadratic and by scanning the paired t test over candidate ratios;
- the gap-normalized Fieller interval;
- the manipulation check and its kept fraction;
- the secondary delta-method interval with Welch degrees of freedom;
- the per-seed values and their signs;
- the other-scale ratios;
- the coded-minus-natural Welch comparison;
- the per-goal-type extremes;
- the observed SDs and correlation;
- the compute arithmetic.

I also checked the quoted power-table cells against `W2s2_power.json` and the natural values against `W2s_metrics.json` and `W2s_followup.md`. Both SHA256SUMS files verify, the two analysis copies are byte-identical, and the hash of W2s's metrics equals the one recorded in the metrics file (a44e4c47…). I edited nothing and ran no jobs.

**Overall.** Every pre-specified number in the draft is correct, and every pre-specified reading and the row (R5) are derived correctly. All required readings are reported. The interpretation is mostly disciplined. My findings concern:
- wording in the interpretation that goes beyond R5 ("lowers", "sits near");
- a next-steps option that would reopen the plan (pooling);
- two exploratory overstatements;
- one trivially wrong number;
- several unlabelled post hoc or provenance issues.

---

## BLOCKING findings

### B1. The interpretation section draws a "some removal" conclusion and a similarity to the natural world that R5 and the secondary test do not license

Draft, section 8:

> "Breaking the take–listing contingency lowers that effect at all six seeds, and the point estimate of the kept fraction (0.56) sits near the natural 0.49, but the 95% interval (0.33 to 1.00) runs from …"

There are two problems.

**(a) "Lowers" is a causal, conclusive verb resting on the per-seed direction count.** The design prints that count; it does not read it (section 7.1: "The report also states for how many seeds the broken effect is below the sham effect"). The frozen row is R5: "Nothing concluded about the kept fraction". Saying that breaking the contingency lowers the effect is a conclusion that the kept fraction is below 1. The draft's own post hoc paragraph on whether the Fieller interval excludes 1 reinforces this reading.

The same tendency appears in section 3.2, "it does not say how much is removed", which presupposes that something is removed. It also appears in section 9, where "at all six seeds, the broken version's goal effect is below the sham's" is listed under "It shows" with no note that it is a printed count and not a reading.

For calibration on how much weight the count can bear: six of six has a two-sided sign-test p of 0.031, and the post hoc paired test of broken minus sham has an upper bound of −0.0006, chosen after seeing that the interval ended near 1.

**(b) "Sits near the natural 0.49" is similarity language from two point estimates.** The pre-specified cross-world test is "not determined", with an interval of −0.24 to 0.39. The design's default rules (section 7.4) forbid reading even a "within a third" result as the worlds behaving the same. Here the margin reading was not even reached.

**Suggested wording:** "The coded broken effect is below the coded sham effect at all six seeds (a count the design prints but does not read). The kept fraction is 0.56, with a 95% interval of 0.33 to 1.00, which runs from 'about two thirds removed' to 'almost nothing removed'. Under the frozen thresholds it is not determined, and the outcome is row R5. The secondary comparison with W2s's natural 0.49 is also not determined." In section 9, move the six-of-six line to a "Printed, not read" sub-item, or append "(a printed count, not a reading)".

### B2. The next-steps section leaves open pooling a follow-up with these six pairs, which would reopen the frozen plan after scores exist

Draft, section 10:

> "Any further coded runs are a **new study**. Because it would be decided with this result in view, it should be frozen separately, with its own seeds and a pre-stated rule for whether it is read alone or pooled with these six pairs."

Design section 10 says "No seed outside `RUN_ORDER` is ever added". Design section 5 says the plan is "never changed after any coded score exists". The whole retry design exists so that "the decision to complete the planned seeds is therefore never made with a result in view".

A pooled reading of these six pairs plus new pairs, run only because this result was not determined, is a two-stage design with an outcome-dependent continuation. Its nominal 95% coverage and threshold error rates do not hold. In substance it is the forbidden addition of seeds, relabelled as a new study.

The draft is right that a new study must be frozen separately. It should not offer pooling as an equal option. **Suggested wording:** "A new study would be read on its own fresh pairs. W2s2's R5 stands regardless. Any combined estimate would have to be pre-specified as a two-stage design whose error rates are computed with the first stage's inconclusive outcome taken into account, and it would never replace W2s2's reading."

### B3. An exploratory overstatement: "keep about all of their effect"

Draft, section 7:

> "As in W2s, the non-take position failures, where the contingency was left intact, keep about all of their effect."

The coded value is 1.02 with a 95% interval of 0.55 to 2.17. The analysis's own label is "less than two thirds removed, size not determined": the interval allows close to half of the effect to be removed. W2s's interval (0.76 to 1.88) lay entirely above two thirds and read "kept"; the coded one does not. So the claim fails on both counts: "about all" is not supported, and "as in W2s" asserts a cross-world similarity nobody tested. The design lists this item as exploratory with "no claims".

**Suggested wording:** "On the non-take position failures, where the contingency was left intact, the point estimate is 1.02, but the interval (0.55 to 2.17) does not exclude a substantial reduction. In W2s the interval lay entirely above two thirds."

### B4. Equivalence language without a margin, and an untested cross-world difference, in the composition paragraph

Draft, section 7:

> "Unlike the natural world, the goal-minus-mention remainder is about the same in the two coded versions (0.23 and 0.24) rather than larger in the broken one."

The phrase "about the same" is equivalence language with no margin and no paired test. The two intervals are 0.14 to 0.32 and 0.09 to 0.39, and they say nothing about equivalence. "Unlike the natural world" asserts a cross-world difference that was never tested.

**Suggested wording:** "The goal-minus-mention remainder is 0.23 (0.14 to 0.32) in the coded broken version and 0.24 (0.09 to 0.39) in the coded sham version. In W2s it was 0.30 (0.22 to 0.39) and 0.16 (0.06 to 0.27). No test compares versions or worlds on this quantity."

### B5. A wrong number in the per-goal-type range

Draft, section 7:

> "by 0.09 nats (pan) to 0.83 nats (soapbar)"

The pan difference is 0.083, so it should read **0.08**. The 0.09 comes from subtracting the report's rounded values (0.73 − 0.64). Soapbar's 0.833, i.e. 0.83, is correct, as are "all 27" and "5 to 50 items". The fix is trivial, but it is a wrong number.

---

## NON-BLOCKING findings

### N1. A near-miss counterfactual that leans towards R3 and uses the manipulation check counterfactually (review item 3)

Section 3.2:

> "Had the lower end been above one third, the reading would have been 'less than two thirds removed, size not determined' and, with the manipulation check present, row R3. The rule draws no reading from that closeness, and neither does this note."

The arithmetic is right: the lower end is 0.3281, 0.005 below one third. But the sentence builds a one-sided "almost R3" story. It appears in the results section, beside three other-scale labels that all say "less than two thirds removed", so the reader sees an R3 narrative even though the note disclaims it. The symmetric version in section 10 (R3 if the lower end rises, R2 if the upper end falls) is fine. I recommend deleting this sentence from section 3.2 and keeping only the factual distance.

### N2. The co-readings are used beyond their design role (review item 3)

Section 8:

> "The manipulation check passed and the decisiveness condition was met, so the result is not 'not determined' because the coded model failed to learn the mention cue or stopped deciding the items."

In the design, the manipulation check only decides between R3 and R3x, and between R6 and R6x. The decisiveness condition only qualifies the primary reading and blocks interpretation of R1 and R2. Neither enters R5. The logic is also off. A model that had not learned the mention cue would be expected to show a kept fraction near 1 (R3x), not a wide interval. A model that had stopped deciding the items would affect R1 and R2, not the width of the interval.

**Suggested wording:** "Both co-readings are reported as they came out (the manipulation check present, the decisiveness condition met). Under R5 neither changes the interpretation."

### N3. The stated reason why R5 is "interpreted" is misderived

Section 3.2:

> "The decisiveness condition is met (section 4), so the row is interpreted."

Under design sections 7.2(3) and 7.4, the condition only governs whether R1 and R2 are interpreted; R5 is interpreted whatever it reads. **Suggested wording:** "The decisiveness condition is met, so the primary carries no qualifier. In any case the condition governs only rows R1 and R2."

### N4. The post hoc paragraph on the Fieller bound versus 1 needs tighter wording

The paragraph is correctly labelled "Post hoc description, not a reading", and its numbers are right:
- the paired broken-minus-sham difference is −0.4496, with a 95% interval of −0.8987 to −0.00057;
- the equivalence with the Fieller upper end excluding 1 holds, because the interval is bounded.

Two problems remain:
- It closes with "it does not say how much is removed", which presupposes removal (see B1).
- It does not say "computed here", although the note's opening promises that label for anything not taken from the metrics file.

The test was chosen after the interval's end was seen to lie near 1, and its p is just under 0.05. **Suggested closing:** "This is not a reading, and nothing about removal is concluded from it."

### N5. The power section picks a simulation cell to match the observed estimates without a post hoc label, and two phrases overstate

Section 6 chooses the cell "because" the observed sham effect (1.03) and kept fraction (0.56) are close to the 0.93 and 0.5 settings. The cells themselves are design-time and quoted correctly:

| Plan and variance setting | Not determined | Reduced by at least a third | Less than two thirds removed | Partly the shortcut |
|---|---|---|---|---|
| 6 pairs, W2s's SDs | 0.415 | 0.267 | 0.254 | 0.064 |
| 6 pairs, 1.5 times W2s's SDs (600 simulated studies) | 0.668 | 0.158 | 0.158 | 0.007 |
| 9 pairs, W2s's SDs | 0.155 | 0.334 | 0.352 | 0.159 |
| 12 pairs, W2s's SDs | 0.036 | 0.304 | 0.286 | 0.373 |
| 12 pairs, 1.5 times W2s's SDs | 0.342 | 0.302 | 0.308 | 0.048 |

The secondary cell (0.484 against 0.469) is also correct. But choosing a cell by the observed estimates is a post hoc ("observed power") use of the simulation, and it should be labelled post hoc. Two phrases also overstate:
- "remained likely under the full plan (0.16)": 0.155 is the least likely of the four readings under nine pairs. Say "still occurred in 16% of studies".
- "certain to be detected at this size (probability 1.00)": say "present in all 2,000 simulated studies at this setting".

### N6. The observed-variance paragraph omits how uncertain six-seed estimates are, and next steps would plug those estimates into a new power simulation

The numbers are right:
- the coded sham effect's SD is 0.3217, 1.63 times W2s's 0.198;
- the coded broken effect's SD is 0.160, against W2s's 0.231;
- the within-seed correlation is −0.527, against W2s's +0.466;
- a negative correlation does widen the interval.

What is missing is that, with five degrees of freedom, the 95% interval for the coded sham SD is 0.20 to 0.79 nats, roughly 1.0 to 4.0 times W2s's value. The correlation's interval is about −0.94 to +0.50. The difference from W2s's +0.47 is not distinguishable (Fisher z, p ≈ 0.12), so "where W2s's correlated at +0.47" implies a contrast the data do not establish.

Section 10 then proposes simulating a follow-up "using the observed SDs and the negative within-seed correlation". **Recommendation:** state the uncertainty, and simulate any follow-up over a range of SDs and correlations that includes W2s's values.

### N7. Provenance: the backbone's A's-rule values are not in the metrics file

Section 7 says:

> "The coded backbone fails A's rule on the coded items (area 0.638, median mass 0.844)"

The values are correct (0.6384 and 0.8444), but they come from the main job's log and `runs/olmo2-1b_base_coded/DONE.json`, not from `W2s2_metrics.json`. This contradicts the opening statement that every number comes from the metrics file unless marked "computed here". It also sits awkwardly with the section 2 table's C1 backbone cell, "not computed by the gate". The fix is to cite the source and either fill that cell ("0.638, mass 0.844, fails; from the main job's backbone record") or point to section 7.

### N8. A natural interval exists but is reported as missing

Section 7 gives "mention lines, all failures | … | 0.52 (no interval in W2s's note)". `W2s_metrics.json` holds the interval: 0.52 (0.36 to 0.70). Give it.

### N9. An explanation from W2s's natural data is carried over to the coded world without a check

Section 3.2:

> "As in W2s, the bounded and standardized scales remove less than nats; W2s's follow-up traced this to the spread of item effects shrinking with the mean, and to failures sitting so deep…"

The follow-up did trace this, but on natural data. Add "(in the natural world; not re-examined on coded data)", since these other-scale values are printed, not read.

### N10. The C2′ statement overreaches slightly

Section 2:

> "passing it shows the coded models use the position rule."

These are the two calibration models, trained on the unmodified coded sample, not the main runs, and C2′ rests on 30 failures (design section 6 states this limitation). Suggest: "passing it shows the two calibration models separate these items, which among the cues considered only the position rule does; C2′ rests on 30 failures."

### N11. Imprecise subjects and an unflagged cross-world comparison in sections 8 and 9

In section 8, "the absent arm learns a goal effect … of about 1 nat" should say "the coded sham version". In the same sentence, "not distinguishable from the natural world's 0.93 nats" rests on the pre-specified but exploratory comparison of coded and natural sham effects, 0.11 (−0.24 to 0.45). Design section 2.1(3) calls that comparison confounded by tokenization, length and decisiveness. Add "(exploratory; confounded, design section 2.1)".

In section 9, "the coded model responds to a mention of a code" should be "the coded sham models".

### N12. Compute details

**Backbone scoring.** The draft gives "about 40 s (13:59:14 to the first run's start at 13:59:53)". 13:59:14 is when the backbone's `run_meta.json` was written. The job's script started at 13:58:42, and the first run began 109 s after the Slurm start (13:58:02). The design's 180 s estimate included loading. Suggested: "about 70 s from the start of the job's work to the first run (about 40 s after the backbone's metadata was written)".

**Cost of a twelve-pair follow-up.** "About 3.0 GPU-h" uses the H200 run time of about 447 s; the mean of the 12 runs is 446.5 s. The design reserves on the H100 basis of 510 s, about 3.4 GPU-h for 24 runs before margins, and node pace has varied before (W8d). State the reservation basis.

**Checked and correct:**
- the calibration job's 770 s, which is 0.214 GPU-h;
- the main job's 5,520 s, which is 1.533 GPU-h;
- the total of 1.747 GPU-h, with 0.673 of the reservation unused;
- run times of 444.1 to 449.6 s;
- calibration runs of 335.8 s and 271.6 s;
- a smoke of about 2 minutes (its run metadata at 13:56:07, its DONE file at 13:57:49);
- "about 12% faster" (447/510 = 0.876).

### N13. Per-seed counts that the design did not ask for should be labelled descriptive

Three counts are not pre-specified:
- "On this scale the broken effect is below the sham effect at five of six seeds (seed 17 is the exception: 0.040 against 0.037)" (correct: 0.0401 against 0.0375);
- "positive at all six seeds" for the manipulation check;
- "the broken mention effect is below the sham one at all six seeds".

The design asks for the per-seed direction count only for the primary. Mark these as descriptive.

### N14. The learning-curve table needs a caption

The values are raw, not above the backbone, and are measured on the learning-curve subset of the take-position items. That is why "end" reads 0.83, against 0.86 on all 414 items. Say so in the caption.

### N15. Record lists are incomplete

The archive also holds `W2s2.bundle` and `hp_1b.json`, which neither the run record nor the note's section 12 lists, and section 12 omits `smoke/` and `data/check.json`. Also, `W2s2_runs.md` still says in its "Freeze and submission" heading section "Not frozen, not submitted." Next to the "(superseded)" note this is acceptable, but a one-line pointer to the tag would be clearer.

### N16. An optional context line

Section 4 prints the coded mention kept fraction, 0.45 (0.23 to 0.78), without the natural counterpart, 0.18 (0.03 to 0.30). Design section 3 has L predicting that the coded mention effect is "largely removed" in the broken version. Putting the natural value beside the coded one, labelled "printed, not read; not a cross-world test", would help a first-principles reader. This is optional.

---

## Answers to the eight review questions

1. **Numbers.** All pre-specified quantities are correct; the one wrong number is pan's 0.08 (B5). Provenance gaps are in N7 and N8.
2. **Pre-specified readings.** All are reported and correctly derived: primary step 1 and step 2, all three co-readings, the secondary test, the other-scale ratios, the per-seed direction count, and row R5. The frozen wording is reproduced faithfully: the step 1 rule, the reading table, the R5 text, and the secondary readings. One reason is misstated (N3).
3. **Manipulation check.** It is applied correctly to the row: R5 does not depend on it. The note leans on it beyond its design role in section 3.2 (N1) and section 8 (N2).
4. **Post hoc material.** The Fieller-versus-1 paragraph, the raw-ratio paragraph and the observed-variance paragraph are labelled. Unlabelled: the choice of power cell (N5), the per-seed counts (N13), and the "computed here" mark in N4.
5. **Equivalence language.** "Sits near" (B1) and "about the same" (B4) need fixing. "Not distinguished … not a 'same size' claim" and the secondary-test text are handled correctly.
6. **Overclaiming.** The "does not show" list in section 9 is faithful to design sections 2, 3, 7.4 and 11: no claims about name-free sufficiency, the natural route, L against F, P against T, or scale. The overclaims are "lowers" (B1) and "keep about all" (B3).
7. **Next steps.** The rule against adding seeds is stated correctly, but the pooling option undercuts it (B2), and the power-simulation basis is outcome-informed (N6).
8. **Run record and other details.** The run-record append is accurate (verified below); the minor items are N12 and N15.

---

## Verified correct

**Primary reading.**
- The existence result: 1.0335 nats, 95% interval 0.6959 to 1.3711, "present".
- The gap-normalized sham effect: 0.0635 (0.0431 to 0.0840), against a relative margin of 0.27 × 0.0598 = 0.0161.
- The pinned natural value 0.0598, which the data gate recomputed as 0.05977.

**Kept fraction.**
- The coded kept fraction: 0.5649, with a 95% Fieller interval of 0.3281 to 0.9992, read "not determined". The t quantile is 2.5706 on 5 degrees of freedom. A brute-force scan of the paired t test gives the same interval.
- Six of six seeds have the broken effect below the sham effect.
- Row R5, quoted with its frozen wording.

**Per-seed values.**
- Broken effects above the backbone: 0.60, 0.61, 0.58, 0.85, 0.49 and 0.37.
- Sham effects above the backbone: 0.91, 0.68, 1.06, 1.01, 0.91 and 1.63.
- Per-seed ratios: 0.66, 0.90, 0.55, 0.84, 0.55 and 0.22.
- Mention effects above the backbone: broken 0.33, 0.49, 0.33, 0.61, 0.16 and 0.25 (mean 0.36); sham 0.66, 0.53, 0.91, 0.90, 0.60 and 1.14 (mean 0.79).

**Co-readings.**
- The manipulation check: 0.7928 (0.5493 to 1.0364), "present".
- Its kept fraction: 0.4545 (0.2262 to 0.7796).
- The gap-normalized kept fraction: 0.7132 (0.4410 to 1.1539), "less than two thirds removed, size not determined".
- The gap is defined over 236 successes and 1,500 failures.
- The decisiveness condition: the broken version's mean C2′ is 0.99967 (per seed 0.9985 to 1.000), its mean C3 is 17.26 (16.27 to 20.36), and the sham means are 1.000 and 19.37, so the condition is met.

**Other scales.**
- The standardized effect: 0.894 (0.648 to 1.226).
- The probability shift: 0.810 (0.461 to 1.508).
- The net share of decisions changed: 0.933 (0.199 to 3.031).
- Each carries the right label.

**Secondary test.**
- The difference is 0.0734 (−0.2420 to 0.3888), with Welch df 8.816.
- The coded kept fraction is 0.5649 and the natural one 0.4916, over W2s's seeds 7 to 15.
- The standard errors are 0.118 and 0.074.
- The reading "not determined" is correct.

**Backbone and exploratory values.**
- The coded backbone's goal effect is −0.1776 and its mention effect −0.1806, against −0.016 and 0.000 in the natural world.
- The coded-minus-natural sham comparison is 0.107 (−0.235 to 0.450).
- The raw ratio is 0.4063 / 0.8559 = 0.475.
- All rows of the exploratory failure-set table match, coded and natural (natural values from W2s's metrics and notes).
- The composition table matches, coded and natural, including the goal-minus-mention intervals.
- The competence table matches, as do the learning-curve values and W2s's competence areas (0.929 broken, 0.992 sham).

**Power table and observed variance.**
- Every quoted cell matches `W2s2_power.json`, including the counts of simulated studies (2,000 and 600).
- The observed SDs and correlation are as stated (but see N6 on their uncertainty).

**Gates.**
- The data gate: 31 unit tests and 115 checks passed in 497.1 s.
- The cue table at every main seed: broken 0.846 to 0.858 in both columns; sham 0.928 to 0.933 against 0.001 to 0.003.
- Broken and sham token totals are identical within each seed.
- The calibration criteria per run, and the backbone's C2 0.561, C2′ 0.610 and C3 0.19.
- The timing gate: slowdown 0.941 and 0.894 against an allowed 1.088, on H200s.
- The smoke gate passed.
- `runs_end.json`: 12 of 12 runs complete, none missing, diverged or failed, no stop-rule stop, backbone scored.
- All main runs pass A's rule.

**Jobs and run record.**
- 7725688: 13:35:48 to 13:44:38.
- 7725880: 13:45:00 to 13:57:50, wall time 12:50, one H200, a limit of 0:25:00.
- 7725881: 13:58:02 to 15:30:02, wall time 1:32:00, a limit of 2:00:00, dependent on 7725880 (afterany).
- 7725882: 2:48 elapsed; the script ran 15:33:13 to 15:33:27.
- Every log header shows `dirty=0`, the tag and commit 15bd472, and `plan=minimal`.
- `jobs.txt` shows a single chain, so no resubmission was made.
- Design section 13 still reads "Deviations: none".

**Ledger and funding.**
- The ledger shows the W2s2 allocation at 13:34:32 (2.42 reserved) and actuals of 0.214 + 1.533 = 1.747.
- The pool residual of 2.68 follows from 6 − 2.746 (DR3p) − 0.570 (ESp).

**Frozen wording.**
- The draft reproduces faithfully: the existence rule, the reading table, the label caveat, the secondary readings, the default-rule wording ("within about 0.16 to 0.82"), and section 9's list of interpretive limits.
