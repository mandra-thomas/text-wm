# Independent review of the DR3p results note (draft of 2026-12-13)

## What was reviewed and how

I read the frozen design in full (`notes/research/DR3p_design.md` at tag `research-DR3p-design-frozen-2026-12-13`, which resolves to c4983ef). The working tree differs from the tag only in `DR3p_runs.md` and the untracked draft. I also read the frozen analysis code (`wf/research/dr3p/analysis.py`, `config.py`, `policy.py`) and the relevant parts of `scripts/research/DR3p_power.py`. Then I checked the draft `DR3p_results.md` line by line against these sources:

- the archived `DR3p_metrics.json` and `DR3p_report.md`, whose SHA-256 sums match `SHA256SUMS` (55f3a256…, e57e39b9…);
- the 80 `run_meta.json` files, `gate.json` and `job_meta_7722214.json`;
- the three job logs and the DR3p lines of `ledger.tsv`;
- the context notes for DR3, W8c, W8d and W8e, and DR3x's design.

In one local Python process (well under two minutes) I recomputed the following from the stored per-model values:

- H1 to H4: estimates, 95% and 90% intervals, $t$-test $p$-values and the Holm adjustment;
- G1 to G4: slopes and 90% intervals;
- the per-seed sign counts;
- the per-arm and per-seed T\* counts.

Everything reproduces exactly.

**What holds up.** Every confirmatory number in sections 3 and 4 matches the metrics file. The readings match the frozen code and the frozen rules of design section 7.3. The predictions are scored as the code scores them. The outcome-table row named in the draft is the correct first applicable row. The attribution and regret conditions are applied correctly and are not over-applied to tests that are not differences. The compute figures agree with the logs and the ledger to within rounding.

**What needs fixing** is mostly in the interpretive sections (6, 8, 10 and 11) and in how the shape readings are framed. Findings are ranked most severe first.

## Findings

### 1. Major: pre-specified isolated-hybrid take-first shifts are omitted, and the one reported is zero by construction

**What the design requires.** Section 12 asks for the two *isolated hybrids*. Each uses exact predictions everywhere except the model's own predictions on one class of goal takes: *certain* takes (exact success 1) or *uncertain* takes (exact success strictly between 0 and 1). The design says each hybrid's take-first shift in T\* and in L "is reported beside the model's own".

**What the draft reports.** Section 7 gives only the certain-take hybrid's T\* shift, 0.000 in every arm. It reads this as evidence that "the certain-take route by itself does not move this planner's first decision".

**Why that zero carries no information.** In `policy.Isolated` the certain hybrid replaces the exact value 1 with a model prediction, which can be at most 1. In T\* the oracle takes first only because of a tie, and that tie is broken toward a take. Lowering a certain take can only lower the value of gathering first (for example, check the box and then take it). So this hybrid can never produce a deferral in T\*. The zero is guaranteed by the code, not found in the data. The design's own expectation, that this hybrid "carries the deferral route", was mistaken for the same reason.

**What the omitted hybrid shows** (`decomposition` → `voi|<arm>` → `hybrid_d`). The uncertain-take hybrid's T\* shifts are:

- rm1: −0.137;
- rmh: −0.135;
- r0: −0.031;
- rp1: +0.023.

Its L shift for rp1 is +0.361. So rm1's distortion on uncertain takes alone would produce about twice the model's own deferral (−0.070). That points to the model's certain-take distortion working against the deferral route. This bears directly on why H2 is not determined, and it is not reported.

**Fix.**
- Report both isolated hybrids' T\* and L take-first shifts for every arm, beside the model's own shifts, as the design requires.
- State that the certain-take hybrid cannot defer by construction.
- Describe the uncertain-only versus full-model contrast descriptively.

### 2. Major: the explanation of the H2 null overclaims and conflicts with the draft's own numbers

**What the draft claims.** Section 6 ends: "At the planner's own queries the profile is about a sixth of that. This is why the large rm1 deferral the learners showed did not appear." Section 7 says the trained anti-informed models "are far from their perfect learners in T".

**What the stored values show.**
- *With the line,* rm1's planner defers in 86.3% of T\* (`per_arm.voi.rm1.deferred_T*_with`). The perfect rm1 learner defers in almost all of T\*. It takes first in 0.145 of T, which is 116 of 800 episodes, and T minus T\* is exactly 116 episodes, which is consistent with it taking first only in the non-decision episodes (reviewer's inference).
- *Without the line,* rm1's planner already defers in 79.2% of T\*. The exact (neutral) predictor, whose take-first share is the baseline in the learners' shift, defers in none.

So the trained models' line-on behaviour is close to the learner's. Most of the missing *shift* comes from the line-off baseline: about 0.79 of a shortfall of roughly 0.93. Only a small part can be laid on the T profile.

The draft does give this baseline account, labelled post hoc, in section 10. But section 6's "This is why" assigns the outcome to the T profile alone, as a cause. The phrase "the large rm1 deferral the learners showed did not appear" is also misleading, because the line-on deferral did appear. What did not appear is the line-induced *change*.

**Fix.** Replace "This is why" with descriptive wording ("consistent with"). Present the two accounts side by side:
- the small line-induced T profile (pre-specified);
- the low take-first baseline without the line (post hoc).

Quote the line-on and line-off shares next to the learner's. In section 7, say that the anti-informed models differ from their learners mainly in the line-off baseline, not in their line-on behaviour.

### 3. Major: the headline answer in section 10 is worded at the level of the distortion, not the arm

**What the draft says.** "The direction of the distortion decides *whether* this planner pays: here only optimism costs. Its magnitude decides *how much*, and most of the cost appears between the mild and the strong informed arm."

**Why that goes beyond the design.** Design sections 1 and 14 restrict conclusions to the level of the arm ("the coupling changes..."). The middle link of the chain, the distortion itself, is measured only as a manipulation check and explicitly "not an identification". The sentence makes three further claims the data do not support as stated.

- *"Only optimism costs."* H4 reads "no difference" only against a ±1.0-point margin. That margin is 40% of the H3 effect.
- *"Magnitude decides how much."* On the pessimistic side, G4 shows magnitude does not move the line cost within ±0.5 points per nat. On the informed side the evidence is a linear slope over three arms whose shape the frozen rule left "not determined".
- *"Most of the cost appears between the mild and the strong arm."* This is a descriptive shape claim, not a reading.

**Fix.** Reword at the arm level. For example: "the strongly informed coupling causes the line to produce premature commitments and regret; the strongly anti-informed coupling's line costs no more than r0's within ±1.0 point; the informed slopes are positive". Move the "between rph and rp1" description out of the answer and out of section 11's "What it shows" list. Keep it only as the labelled descriptive paragraph in section 4.

### 4. Major: the shape readings — the design text and the frozen code disagree, and the draft mishandles this

**The disagreement.** Design section 7.2 defines *graded* (a dose response that rises in both steps) as "both [adjacent contrasts] are differences of the predicted sign". Section 7.3 makes "difference, within the margin: negligible" a kind of difference. On the design text, G1 and G3 therefore read *graded*. The frozen `analysis.shape` compares readings as exact strings, so a negligible difference matches no branch and the reading is "not determined". The draft discloses this and draws no shape claim, which is right. Four problems remain.

- **(a) The stated justification is unsupported.** The draft says the frozen code is "what the design says computes the readings". The design says this only of the predictions (section 8, "scored mechanically by `analysis.score_predictions`"), not of the shapes. A justification that does hold: the design's section 11 shape probabilities ("graded 0.85", "step 0.005", and so on) were produced by `DR3p_power.py`, which calls `A.dose_family` and therefore this same rule. The section 13 tests also define the shapes through this code. So the code's rule is the one whose operating characteristics were pre-registered. Cite that instead.
- **(b) "Deviations: none" without a log entry.** The status block says this, yet a design–code discrepancy that changes two confirmatory readings was found after the data were read. Nothing was changed, so this is not a deviation. It should still be recorded as a discrepancy, in `DR3p_deviations.md` or a dedicated status bullet, with both readings given.
- **(c) The line-cost margin for shapes comes from `config.py`, not the design text.** The draft states "the margins are 0.05 for take-first shifts and 1.0 point for line costs" as part of the frozen rule. The 1.0 is `config.MARGIN_COST`, the per-arm cost margin; design 7.2 names no margin for the adjacent contrasts. The G3 shape depends on this choice. rph minus r0 is +0.55 points, 90% interval +0.37 to +0.74. Under 1.0 that is negligible. Under G3's own 0.5 points per nat at rph's dose (0.44 points) it would be a non-negligible difference, and the code itself would read "graded".
- **(d) The shape table drops the sign-disagreement prefix.** It is missing for the G3 rph minus r0 contrast (2 of 16 seeds negative) and for the G2 and G4 contrasts. Design 7.3 says the reading must say so first. The code's `core()` strips it.

**Fix.**
- Give both readings in a single table: design text gives graded and graded; frozen code gives not determined and not determined.
- Cite the power simulation as the reason the code's rule governs.
- Record the discrepancy and say where the shape margins come from.
- Restore the sign-disagreement prefixes.

### 5. Minor: a factual error in section 8 — "few decisions change"

**What the draft says.** "For rm1 they move almost equally, so few decisions change and none costs."

**What the data show.** rm1's line changes the first action in 66.5% of natural-weighted episodes (`first_action_change`) and some decision in 82.6% (`decision_change`). Section 7 of the draft itself says "66% to 87% … in every arm". What barely changes is the choice between taking and gathering: rm1's take-first shift is −0.001 in L and −0.070 in T\*.

**Fix.** Say "few take-or-gather decisions change", and give the margin for "none costs".

### 6. Minor: "no effect" claims stated without a margin

These statements claim no effect without the pre-specified margin:

- Section 5: "That deferral costs nothing measurable."
- Section 6: "The line costs regret only on the informed side." This contradicts the next bullet: r0's line cost is +0.13, 95% interval +0.04 to +0.21.
- Section 10: "costs nothing beyond the uncoupled arm's line."
- Section 11: under the threshold planner, "no arm's line costs anything measurable". This is wrong. rm1's threshold line cost is +0.15 (+0.05 to +0.26) and r0's is +0.12 (+0.04 to +0.19); both read "difference, within the margin: negligible" (unadjusted).

**Fix.** Use the frozen wording ("no difference within ±1.0 point" or "negligible against the 1-point margin") everywhere.

### 7. Minor: sign disagreement left out of several unadjusted readings

Design 7.3 says that when seeds disagree in sign, the reading says so first. The draft omits this in these places:

- r0's line cost (+0.13): 12 seeds positive, 4 negative. The automatic report says "seeds disagree in sign; difference (positive, within the margin: negligible)".
- rm1's own take-first shift in T\* (−0.070): 12 negative, 2 positive, 2 zero. The draft states as fact that rm1's line "does make its planner defer more often".
- H2's without-line contrast (−0.128): 14 negative, 2 positive. The draft states "rm1 already defers more before any line is shown" as fact. It is an unadjusted reading with sign disagreement.
- W8c's D+ in the section 8 table: 29 of 30 seeds positive in W8c, so its reading also carries "seeds disagree".

**Fix.** Add the prefixes and the sign counts.

### 8. Minor: section 11 conflates attribution with seed consistency

**What the draft says.** "Both are attributable to the line, in all 16 seeds."

**Why that is wrong.** Attribution is a single seed-level test on the line-off contrast, not a property of each seed. For H3 that line-off contrast is itself nonzero (−0.20 points, $p = 0.003$) and the seeds disagree in sign. What holds in all 16 seeds is that the line-on contrast is positive.

**Fix.** "Positive in all 16 seeds; attributable by the frozen rule (the without-line contrast lies inside the margin, although rp1's regret without the line is 0.20 points lower than r0's)."

### 9. Minor: the "about a sixth" arithmetic in section 6 rests on a choice and compares unlike quantities

**What the draft did.** It takes the certain-take shift as about −1.10 nats, computed from DR3's mean probabilities (0.77 to 0.53). The resulting design-arithmetic profile is about −0.8 nats.

**The alternative from DR3 itself.** DR3's certain-success table (`DR3_results.md`, "Certain-success probes") reports rm1's goal effect directly as −1.31 nats (−1.46 to −1.16). With that value the profile is about −0.55, and the query profile (−0.13) is about a quarter of it, not a sixth.

**Where the gap actually lies.** At the planner's queries the certain take moves −1.23 nats, close to DR3's −1.31. The gap is almost entirely on the seen box: −1.36 at the queries against the −1.86 used in the design. That −1.86 is also a different quantity: an *excess* averaged over open probes (learned minus exact), not an aligned-minus-neutral shift on a seen box.

**Fix.** Give both versions of the ratio. Locate the gap in the seen-box shift. Note that the two quantities differ.

### 10. Minor: DR3x's qualification is cited without its post hoc label

Section 8 cites "DR3x's qualification of the anti-informed retry pattern" as if it were a finding. Its source is the coordinator's addition to `DR3_results.md`, marked "Post hoc qualification … DR3x's analyses are post hoc, with about fifteen contrasts examined and uncorrected p-values". DR3x has no results note of its own.

**Fix.** Label it post hoc and exploratory, and cite `DR3_results.md`.

### 11. Minor: the precision comparison with the design's "about six" is not like for like

Section 7 says the exact-value interval is 4.7 times narrower than the path interval, "the design expected about six".

- The 4.7 is the ratio of *across-seed* 95% interval widths. The arithmetic is right: 2.84 against 0.60.
- The design's "about six" (section 2) refers to *per-seed* precision of the regret.
- The across-seed interval includes between-seed variance, which exact values do not reduce.

**Fix.** Drop the comparison, or state that the two ratios measure different things.

### 12. Minor: comparisons with W8c and W8d need their basis stated

- **"Similar size".** The optimistic side's line cost is +2.50 (+2.21 to +2.79) in DR3p against +2.0 (+1.7 to +2.3) in W8c. The intervals barely overlap, and the per-arm rp1 line costs are 2.63 against 1.8. Say "same sign, comparable magnitude, not formally compared".
- **Non-replication on the pessimistic side.** This is well supported, but the draft does not say why. H4's 95% upper limit (+0.03) excludes W8c's D− interval (+0.6 to +1.2). State that.
- **W8d's +4.5.** This is S1, measured under the *threshold* planner in W8's configuration, not under the value-of-information planner in the paired configuration. Name the planner.

### 13. Minor: other pre-specified secondaries are omitted or only partly reported

- The signed composite $S$ per arm (for example rp1 +0.185, rm1 −0.033) appears only inside the bridge correlations.
- W8c's four hybrids are reported only for rp1. The design says "computed for every arm, descriptively". rm1's pattern hybrid has a T\* shift of +0.433, a large move toward taking that is worth a sentence.
- The threshold planner's per-arm block is reported only in part.
- Design section 12 asks for "every primary and secondary quantity beside W8c's values". The section 8 table has seven rows.

**Fix.** Add a short per-arm table or point to the automatic report explicitly for these.

### 14. Nit: the fragility inference is about all first decisions, not only the premature ones

The *fragility* diagnostic is the share of first decisions whose take-or-gather margin is smaller than a 0.25-nat shift of the best take would move. It covers 92% of rp1's first decisions with the line, while only 38% are premature. The draft's "the premature commitments therefore happen at near-ties" is plausible, but it was not measured on the premature subset.

**Fix.** Say "likely" or "consistent with".

### 15. Nit: rounding and wording

- **Smoke GPU-hours.** Smoke time is given as 0.1235 GPU-h. The elapsed times (3:45 + 3:39) give 0.1233. The ledger records 0.123 as actual but 2.746 as the cap. State one value.
- **Per-line scoring time.** The draft says "54.3 to 60.1 s per line"; the minimum in the 80 `run_meta.json` files is 54.0 s.
- **Percentages versus points.** "57.2% more of T\*" in sections 5 and 8 means 57.2 percentage points.
- **The power simulation's baseline.** Section 6 says the power simulation "did not model this baseline", while section 10 correctly says it assumed 0.90 (SD 0.05), as `DR3p_power.py` does. Make them consistent.
- **Unmarked derived figures.** Some figures derived for the note are not marked "computed for this note": the per-seed sign counts and the 0.90 power-simulation baseline.

## Overall verdict

The confirmatory core is correct. Every number in sections 2 to 4 reproduces from the frozen outputs. The readings and conditions follow the frozen code and design 7.3 and 7.4. The predictions (P1, P3 and P4 confirmed; P2 undecided) are scored as frozen. The outcome-table row ("H1 positive | H2 not determined / no difference | H3 positive | H4 any") is the correct first applicable row. The compute account is accurate to rounding.

The draft should not be finalised until the four major findings are fixed:

1. Report the omitted isolated-hybrid shifts, and say that the certain-take result is zero by construction.
2. Replace the causal "This is why" account of the H2 null with the two-account description the data support.
3. Restate the section 10 answer at the arm level, with margins, and without a shape claim.
4. Record the design–code shape discrepancy, give both readings with the correct justification, and say where the shape margins come from.

The minor findings are corrections of wording, sourcing and completeness. None of them changes a confirmatory reading.
