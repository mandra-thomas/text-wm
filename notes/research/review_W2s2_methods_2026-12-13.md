# Methodological review of W2s2 (design draft at commit 2870851)

**Reviewer stance.** I was asked to look for threats to validity, not to approve. I read the design (`notes/research/W2s2_design.md`), the proposal, W2s's frozen design, results, follow-up and follow-up plan, and the code under `wf/research/w2s2/` and `scripts/research/W2s2_*.py` together with the frozen W2 and W2s code it reuses. I also read the stored data: the W2s metrics, `W2s2_power.json`, the design-time measurement file, the archived W2s run directories and logs, and A's evaluation items. I edited nothing and submitted nothing. The independent numbers below come from short read-only Python runs over the archived files, using W2's own `analysis.competence` where that applies.

**Bottom line.** The core idea is sound and worth running: train the broken and sham versions at the same seed in a world where entity names are replaced by codes, and read the within-world ratio. The engineering claims I could check (the 1.112 scaling, per-run timings, the reference numbers for calibration, the variance parameters used in the power simulation, the power tables) are accurate.

Three things must change before the design is frozen:

- The outcome table attributes outcomes to accounts more strongly than the design can support.
- The competence gate can be passed by the very surface cue the project's rules warn about, so it does not show what section 2.1 says it shows.
- The data gate, tests and job scripts that many of the validity claims rely on do not exist at this commit.

Several further problems are serious: the tokenization confound, the error rates of the secondary test, and whether the main runs (as opposed to the calibration runs) decide the primary items. Each is fixable cheaply, and most only need text.

Notation used in prose: $\mu_c$ is the coded sham version's goal effect above the coded backbone, $r_c$ is the coded kept fraction (broken over sham, each above the backbone), and $r_n = 0.49$ is W2s's natural kept fraction.

---

## FATAL (must fix before freezing)

### F1. The outcome table assigns outcomes to accounts that the design cannot tell apart

**What is wrong.** Section 7.4 maps each outcome to an account. Three of the mappings do not follow from the evidence the study would produce.

*(a) "Removed" does not show that a learned shortcut produced the effect.* Row 1 reads "the contingency alone produces and carries a coded effect: L". W2s's own limit was that a low ratio cannot tell a learned shortcut from a pretrained link that the broken data's counter-evidence overrides. Coding removes only the name-specific form of that alternative. A **frame-level** pretrained prior survives coding: roughly, "a noun named in an English sentence is present or available", which applies to any noun, codes included. Section 2 itself says the frame survives. Such a prior could be made usable by outcome training and then overridden by the broken data, exactly as account P supposes for names. It predicts the same pattern as L: $\mu_c$ present and $r_c$ low.

So "removed" shows that the coded effect depends on the take–listing contingency in the coded training data, and that no name-specific knowledge is needed for that dependence. It does not show that the transcripts **produced** the effect. The definition at the end of section 2 is consistent with this ("learned" means "does not require name-specific pretrained knowledge"). The table and the account labels then drift back to the stronger meaning.

*(b) Rows 1 and 2 turn a sufficiency result into a claim about the natural world.* A coded-world "removed" shows that a name-independent mechanism **can** produce an effect that the contingency carries. It does not show that the natural world's removable part **did not use** names. With names available, a model may use the pretrained route even though a name-free route exists. Row 2's sentence "the removable part does not need name-specific knowledge. L suffices; P is not needed for it" is acceptable only if "for it" means the coded effect. Row 1's "the natural world's kept part plausibly needed names" is a conjecture and should be labelled as one.

Separately, "no difference beyond a third" is an equivalence statement within ±1/3. With $r_n = 0.49$ that admits coded kept fractions from about 0.16 to 0.82. So "the coded world behaves like the natural one" is stronger than the reading allows.

*(c) "Kept" and "absent within the margin" have explanations other than P and name-specific dynamics.* Rows 4 and 7 attribute these outcomes to "name-specific pretrained knowledge: P, or name-specific dynamics knowledge". Two further explanations predict the same outcomes and are not listed:

1. **A learned shortcut that relies on lexicalized entity representations.** Natural names are mostly single, pretrained tokens: 1.42 tokens on average for the goal objects of the 414 primary items. Codes are compositional strings of 2.58 tokens on the same items, built from arbitrary sub-pieces, and 14 first tokens are shared by 35 of the 96 types (S1). The shortcut has to carry over from "tazod 1" in lists to a bare "tazod" in a test line the absent arm never saw in training. It may need a stable type representation that codes do not get within 189 LoRA steps. That would be L, failing for reasons of tokenization or learnability rather than because a name–success link exists.
2. **No check that the coded sham model learned the contingency at all.** L predicts a sham effect only if the cue was learned. Calibration checks competence (and, see F2, not even competence specific to position). It never checks that the coded sham model relies on the listing cue. Without such a check, "absent" or "kept" may simply mean that the coded model never picked the cue up as a mention-level rule. That is a negative result about the coded world, not evidence for P.

Section 2.1 item 3 also says W2s2 "separates" name-specific knowledge from learning from the contingency and from general decisiveness. That is a disentanglement claim drawn from a behavioural intervention, which the project's rules caution against. The design should say what the intervention licenses, and no more.

**Why it matters.** The outcome table is the part that gets frozen. As written, each informative outcome has a pre-committed interpretation that over-claims in the direction of one account. After the freeze, the team would either have to report those interpretations or log a deviation after seeing results.

**Fix.**
1. Rewrite rows 1 and 2. "Removed" should read: "In the coded world the effect depends on the take–listing contingency; no name-specific knowledge is needed for this. It does not separate a learned shortcut from a name-independent (frame-level) prior that the counter-evidence overrides. It shows that a name-free route is sufficient, not that the natural effect used it."
2. Add the lexicalization/learnability alternative to rows 4 and 7, beside P and name-specific dynamics.
3. Add a pre-specified **manipulation check** that uses no goal contrast, and make the P-leaning readings of rows 4 and 7 conditional on it. Two candidates:
   - the coded sham version's mention effect on the primary items is present (95% lower bound above 0). This shows that a mention of a code moves the prediction at all;
   - a neutral-line cue-reliance measure. One option: the sham run's neutral-line log-odds on take failures whose object was listed earlier, minus those whose object was not, compared with the broken run's.

   If the check fails, rows 4 and 7 should read "the coded model did not learn a mention-level cue; nothing about P". Note that the mention effect is currently only exploratory (section 7.3), while L's prediction in section 3 depends on it. Promote it to a pre-specified co-reading that conditions interpretation, without adding it to the primary family.
4. Replace "separates" in section 2.1 item 3 with "is designed to remove the name-specific route; it does not separate …".

### F2. The calibration gate's take-decidability criteria can be passed by the "object already named" cue, so they do not show the position rule was learned

**What is wrong.** Section 2.1 item 2 says that C2 and C3 ensure "the primary effect is measured on failures the coded model treats as settled" by the position rule, "a string match between the action's receptacle and the agent's last arrival". I computed simple cues on exactly C2's population: the 133 take successes whose reply opens "You", against the 414 take failures decided by position.

| Cue (no model) | Share of the 414 failures with the cue | Share of the 133 successes with the cue | AUC |
|---|---|---|---|
| The action's object instance named earlier in the history | 0.043 | 1.00 | 0.978 |
| The action's object type named earlier in the history | 0.072 | 1.00 | 0.964 |
| The instance named in the last observation | 0.039 | 0.82 | 0.89 |
| The agent's last arrival matches the receptacle (the position rule) | 0.00 | 1.00 | 1.00 |

Only 30 of the 414 primary failures have their object named earlier, by W2's own `named_in_history`. For the other 384, "never listed" already predicts failure. A model that learned only the listing cue, which is the cue the broken version removes, would pass C2's 0.90 threshold. It would also very likely clear C3's 5 nats, since cue-driven separations are large.

This is the project's known surface-cue trap, on the gate's own population. Second, the gate runs on the **unmodified** coded sample, where the cue is intact. It is never applied to the main versions (S4).

**Why it matters.** The gate is the project-mandated competence calibration. It is also the design's only defence of the claim that coding does not touch the deciding rule of the primary items. As built, it cannot tell "learned the position rule" from "learned the listing cue". If a coded model passed C2 on the cue alone, the broken version (cue removed) could leave the primary items undecided. The broken-against-sham ratio would then partly measure lost decisiveness rather than lost shortcut use.

**Fix (cheap, and calibrated from references only).** Add a criterion C2′: the AUC of the 133 take successes against the **30 primary failures whose object is named earlier**. On these items the listing cue points the wrong way (towards success), so only the position rule separates them. The references, computed here from stored scores with no treatment contrast:

| Model | C2′ |
|---|---|
| W2's trained absent arm, seeds 1 to 6 | 0.996 to 1.000 |
| W2s's sham runs | 0.997 to 1.000 |
| W2s's broken runs | 0.996 to 1.000 |
| Untrained backbone | 0.694 |

A threshold of 0.90 sits between them, just as C2's does. Because the population is small, also state the counts (30 failures, 133 successes) and keep C2 as it is. Change section 2.1 item 2 to cite C2′, not C2.

### F3. The data gate, unit tests and job scripts that the validity claims rely on do not exist at this commit

**What is wrong.** At 2870851, `git ls-files` contains none of `scripts/research/W2s2_check.py`, `tests/test_w2s2.py` or `pace/W2s2_*`. The design cites all three.

The data gate carries many of the design's validity claims. Each is currently backed by a CPU measurement at two seeds (16 and 31), or not at all:

- coding commutes with W2s's construction "at every seed";
- decoding recovers every original string, and no entity name remains;
- the cue tables are identical in the natural and coded worlds;
- context stability and the format of every code occurrence;
- the coded items keep their identifiers, populations, the "named" set and the "You" set;
- the hash check of the learning-rate file.

The stopping rule (2.3 times the longest run), "exits without work unless both gates pass", and the dependency chain exist only as text.

**Why it matters.** A frozen design whose gates are not implemented cannot be reviewed for implementation. The project requires an implementation review before freezing. The planted-test coverage of the data gate is also unknown.

**Fix.** Implement and commit `W2s2_check.py`, the tests and the job scripts. Run the gate on a development tree for all eleven seeds (16 to 24, 31 and 32). Put the result through the separate implementation review before freezing. This is a process blocker, not a design flaw.

---

## SERIOUS (should fix or explicitly justify)

### S1. Tokenization changes more than the names: shared sub-tokens, longer entity strings, and more loss on entity tokens

**What is wrong.** From the design-time measurement (`W2s2_measure_2026-12-13.jsonl`), computed here:

- **Shared first tokens.** 14 first tokens are shared across 35 of the 96 types. Examples: " n" is the first piece of five codes (bed, book, egg, handtowel, saltshaker); " m", " z" and " v" each begin four; " tab" begins both fridge and dishsponge; " dom" begins both laptop and safe.
- **Shared first two tokens.** Two pairs share them: knife and pot (" b"+"av"), pen and towel (" z"+"ot").
- **Effect on the primary items.** In 49 of the 414 primary items, the action's object shares its first token with another type named earlier in the history. In 5 items, the aligned and swapped objects share their first token.
- **Length.** Goal-object codes on the primary items average 2.58 tokens, against 1.42 for the names.
- **Loss mass.** The loss is weighted next-token NLL per observation token, with weights by cell (verb × determination status), not by text. Longer codes therefore move a larger share of the training loss onto predicting entity-string sub-pieces, as do the extra 11% tokens.

Copy-style matching on shared prefixes can make a learned "listed earlier" rule fire partly on the wrong type. A heavier objective on entity strings could strengthen exactly the copying circuits that L relies on. Natural names also share prefixes (soap-, toilet-, desk-, sink-, towel-), but those are meaningful. So this is a difference between the worlds, not a pure defect.

**Why it matters.** It is the main alternative to P for "kept" or "absent" (F1c). It also confounds the cross-world comparison in a direction the design does not state. The design lists only "longer sequences" and "English fragments" as limits.

**Fix.** In order of preference:
1. Redraw the codebook (it is generated, and nothing has been run) with two added constraints: every code has a **unique first token**, and every code is exactly 2 tokens (or, if feasible, single-token non-word vocabulary entries). Check context stability again.
2. If the codebook is kept, add to the exploratory list the primary effect split by whether the action's object shares a first token with another listed type. Name tokenization and lexicalization as an explicit alternative in rows 4 and 7 and in section 11.
3. State the shift in loss mass in section 11.

### S2. Section 2.1 item 1 over-claims that the ratio "absorbs" the loss of dynamics help, and section 2 over-claims what coding removes

**What is wrong.**

*(i) The composition of the sham effect can change.* It is true that losing pretrained dynamics help, equally in both versions, cannot by itself create a broken-against-sham difference. But it can change the **composition** of the sham effect, and $r_c$ is a composition measure: the share of the sham effect that the contingency carries. Without name-based dynamics knowledge, the coded model may lean more heavily on the listing cue, one of the few remaining predictors. That raises the cue's share of the sham effect and lowers $r_c$ for reasons unrelated to a name–success link. The ratio absorbs a common rescaling of both versions; it does not absorb a change in what the effect is made of.

*(ii) Coding does not fully remove dynamics help.* The kept verb frames restore function in context:

- "heat tazod 1 with vuruk 1" (vuruk heats);
- "cool … with taban 1";
- "clean … with fibig 1";
- "open vesuk 1" (vesuk opens);
- "use likas 1" and "You turn on the likas 1" (a lamp);
- the test task template "look at X under the Y" (Y is a lamp).

So item (b) is reduced rather than removed. That helps the design, but the text is inaccurate.

**Fix.** Rewrite item 1. Losing dynamics help can shift $r_c$ through composition, and this is one more reason why the cross-world difference, and the M-versus-L distinction in the table, is not identified. Rewrite section 2: coding removes name-specific knowledge, while functional information carried by verbs and templates stays available in context.

### S3. The secondary cross-world test is anti-conservative, its stated error rate is computed against the wrong reference, and the outcome table depends on it despite the "outside the family" label

**What is wrong.** The secondary test is a percentile bootstrap of the difference in kept fractions,

$$\Delta = r_c - r_n,$$

with 6 or 9 coded seeds against 9 natural seeds, resampled independently within each world. That independent resampling is the right way to handle unpaired seed groups from different worlds. But percentile intervals for a ratio at these sample sizes under-cover.

I simulated **both** worlds from W2s's variance model: seed SDs 0.198 and 0.231, within-seed correlation 0.466, a true kept fraction of 0.5 in both, 1,500 studies and 2,000 resamples each.

| Setting (true difference zero) | "Coded keeps more" | "Coded keeps less" | Total false difference |
|---|---|---|---|
| 9 against 9 pairs, coded sham effect 0.93 | 0.042 | 0.037 | 0.079 |
| 9 against 9, coded sham effect 0.6 | 0.039 | 0.039 | 0.078 |
| 9 against 9, coded sham effect 0.4 | 0.047 | 0.043 | 0.090 |
| 6 against 9, coded sham effect 0.6 | 0.059 | 0.059 | 0.118 |

The nominal two-sided rate is 0.05. At a true difference of exactly +1/3, the equivalence reading "no difference beyond a third" still came out in 0.033 to 0.045 of studies. A 95% interval used as two one-sided tests should give at most 0.025.

The design's "false difference 0.017" holds the observed natural values fixed, so it ignores sampling error in the natural world. Its power for "no difference beyond a third" (0.90) is quoted only at a coded sham effect of 0.93. In my runs it fell to 0.43 at 0.6 and 0.11 at 0.4. The power file's cross-world cells also used only 300 studies × 400 resamples, which the text does not say.

Finally, the outcome table uses this test to separate L (no difference) from M (coded keeps more). So in practice it is co-primary for attributing accounts, yet it is uncorrected and confounded (section 2.1, plus S1 and S2).

**Why it matters.** An M attribution could rest on a test with roughly 1.6 to 2.4 times its nominal error rate, in a comparison the design itself calls confounded.

**Fix.**
1. Replace the percentile bootstrap with an interval whose coverage is checked in a simulation of both worlds. Options: a studentized or BCa bootstrap, or a delta-method or Fieller-type interval for a difference of independent ratios with Welch degrees of freedom. Report its simulated error rates in section 8.
2. Either put the cross-world test in a two-test family with the primary (Holm), or make the account wording in the table independent of it. For example: "coded keeps more is consistent with M **or** with world differences in tokenization, decisiveness or the composition of the effect".
3. Report the secondary's power at coded sham effects of 0.6 and 0.4.

### S4. Main-run decisiveness on the primary items is neither checked nor used to qualify the reading

**What is wrong.** The gate runs only on unmodified calibration runs. The main broken version removes the cue. Under F2, C2 can be met through that cue, and the design itself expects the broken version to be less decisive (section 6). In the natural world this happened not to matter. Computed here, W2s's broken runs still decided the primary items almost perfectly: C2 0.998 to 1.000, C3 15.2 to 18.9 nats, C2′ 0.996 to 1.000. Nothing guarantees that in the coded world.

The design reports C2 and C3 per run only as exploratory, and rightly refuses to exclude runs on them. But it gives no rule for the case where the coded broken models do not decide the primary items. In that case a low $r_c$ partly measures lost decisiveness.

**Fix.** Pre-specify a **study-level** condition for interpretation, not a run exclusion. If the broken version's mean C2′ on the neutral line is below 0.90, or its mean C3 is below 5 nats, the primary is reported with the qualifier "the broken coded models do not treat the primary items as settled; a low ratio is not read as removal of the shortcut". Also make the gap-normalized $r_c$ a pre-specified co-reading printed next to the primary (it already exists as exploratory). The neutral-line quantities involve no goal contrast, so using them this way does not unblind anything.

### S5. The absent-within-margin reading uses an absolute 0.25-nat margin and an interpretation that is too strong

**What is wrong.** The margin is 0.25 nats on the existence of $\mu_c$. The thresholds for C2 and C3 deliberately admit coded models far less decisive than natural ones (C3 at 5 nats against natural 16.9 to 22.2). A coded model with a third of the natural gap and the same relative effect would show a sham effect of about 0.3 nats, close to the margin.

Small but real effects are also plausible, for example a goal-specific remainder like W2s's 0.16 nats in the sham version. At a true effect of 0.1 nats, my simulation (9 pairs, W2s's SDs) gives "absent within the margin" in 45% of studies. Yet row 7 reads "the natural effect needs name-specific knowledge **to arise at all**".

**Fix.**
1. Reword row 7: "a coded effect, if any, is below 0.25 nats, at most about a quarter of the natural sham effect".
2. Pre-specify that "absent within the margin" also requires the gap-normalized upper bound to be below the natural gap-normalized sham effect times 0.27, which keeps the same relative margin. Otherwise read "not determined".
3. Condition the P-leaning interpretation on the manipulation check in F1.

### S6. The main-run code path is never exercised before the main job, and the retry rules do not cover a code failure

**What is wrong.**

- **No smoke of the main path.** The calibration runs skip checkpoint scoring, adapter saves and the full final plan (aligned, swapped and mention lines on coded failures, the legit set). The coded backbone scoring at the start of the main job covers only the final plan. W2s ran a 3-step smoke of each path; W2s2 runs none. A run would probably finish, but retries are allowed only for "infrastructure failure", so a code fault in the main path would end the study with no retry.
- **The dependency on a failed gate is wrong.** Job 2 depends on job 1 with `afterok`. If the calibration job exits non-zero on a failed gate, Slurm leaves job 2 pending (dependency never satisfied) rather than letting it "exit without work". Job 3 (`afterany:2`) then waits indefinitely.
- **No rule for the calibration job itself.** Nothing says what happens if the calibration job fails for infrastructure reasons.

**Fix.**
1. Inside the calibration job, add a 3-step smoke of one main run (broken, seed 16, under `smoke/`, with checkpoint scoring and the final plan), as W2s did. It costs about 2 GPU-minutes.
2. Make the calibration job exit 0 after writing the gate file, and have job 2 read the gate. Alternatively use `afterany` and the gate check together.
3. Allow one infrastructure resubmission of the calibration job, with the same seeds.

---

## MINOR

**M1. Outcome-table combinations without a row.** Two combinations have no row:

- primary "kept" or "less than two thirds removed" together with cross-world "no difference beyond a third". This is possible when the coded kept fraction is between 0.67 and 0.82;
- primary "partly" or "reduced by at least a third" together with "coded keeps less".

Add rows, or state the default.

**M2. Provenance of the power numbers.** I checked every cell of the two section-8 reading tables (W2s SDs) against `W2s2_power.json`, and they match after rounding. The existence-clause table is **not** in the JSON, which records only the combined "no effect to remove" reading. My own simulation reproduces it: "absent within the margin" 0.90, 0.60 and 0.68, and "present" 0.91, 0.60 and 0.70 for the three columns. Write the existence breakdown to the JSON.

Two further points for section 8:

- The "scaled" setting makes power invariant to the coded sham effect, so it is an optimistic bound.
- With 8 degrees of freedom, the W2s seed SDs are themselves uncertain (95% range about 0.68 to 1.92 times). The 1.5× setting is not a worst case.

**M3. Runtime text.** I checked the per-run claims against the archived `run_time.jsonl`, `train_metrics.jsonl`, `DONE.json` and `sample.json` of all 18 W2s absent-arm runs:

| Measured quantity | Range over the 18 runs |
|---|---|
| Total time in Python | 466.1 to 471.2 s |
| Wall clock between consecutive starts | about 471 to 472 s |
| Training (sum of step times) | 252.6 to 256.9 s, 169 to 171 steps |
| Checkpoint scoring | 132.1 to 133.2 s |
| Final scoring | 62.6 to 63.0 s |
| Loading | 14.2 to 14.7 s |
| GPU | H100, all runs |

All match the design. The ratios match the measurement file: 1.1121 for tokens, 1.1118 for optimizer steps (189 against 170) and 1.1123 for evaluation tokens. The arithmetic for the main-run cost, the calibration cost, the `-t` limits and the reservations (2.42 and 3.42 GPU-h) is correct.

Two corrections:

- The proposal's 0.155 GPU-h was W2's per-run figure, not "the mean over W2s's absent-arm and natural-arm runs". That mean is about 0.136 GPU-h.
- No H200 run was measured, so "no slower" is an assumption.

Storage (76 MB per run, 1.9 GB in total) is confirmed.

**M4. The plan choice.** Fix it (minimal or full) in the design now. Section 8 recommends the full plan, and there is no reason to defer the choice to submission time. Also, the analysis job's report of missing runs reads the plan from the `W2S2_PLAN` environment variable and defaults to "full". Set that variable in the analysis job.

**M5. Per-unit heterogeneity.** The primary is a ratio of seed means. Pre-specify that the report shows, for each seed, whether the broken effect is below the sham effect. Also show per-goal-type broken and sham effects for the 27 goal types, because the codes are fixed per type. This is the project's pooled-mean trap.

**M6. Gaps in the context-stability check.** `W2s2_measure.py` does not test codes after "The" at the start of a sentence, or before " is" ("The taban 1 is open."). Add both to the gate. I checked one possible leak: ALFWorld uses "a" before every item (no " an " occurs in the items), so the article does not reveal vowel-initial names.

**M7. Learning curves across worlds.** The fractional checkpoints (3/7, 5/7) and the learning-rate schedule stretch over 189 steps instead of 170. The early checkpoints are at fixed step numbers. Any comparison of curves across worlds should align on the fraction of training, and say so.

**M8. Per-run inclusion.** A's rule is close to vacuous: the untrained backbone passes it on natural items. Keep it for comparability, but the report should not call included runs "competent" without that qualifier.

**M9. Margin provenance.** The 0.25-nat margin is described as the threshold of "the shared dissociation definition", which I could not find in this worktree's notes. Cite its source, or justify the margin directly as about a quarter of W2s's natural sham effect, which is the justification the design already gives.

---

## What I checked and found correct

- **Calibration reference values**, from stored scores with no treatment contrast:
  - W2's trained absent arm: C1 AUC 0.981 to 0.995 with mass 1.00, C2 1.000, C3 16.9 to 22.2 nats;
  - untrained backbone: 0.721, mass 0.854, 0.668 and 0.79 nats.

  The thresholds were set from these, not from any coded score.
- **Blinding of the gate.** The calibration plan scores only the neutral line, and the gate refuses any other condition.
- **Variance model.** The power model's parameters match W2s's stored primary values: sham mean 0.926, SD 0.198; broken SD 0.231; within-seed correlation 0.466.
- **Coding and the construction.** Coding before construction commutes with coding after it, and the cue tables are equal, at seeds 16 and 31 (measurement file). The patch of `modify.OBJ_SET` is looked up at call time and restored in a `finally` block. The item fields that the scoring reads are all coded, and `final_plan("X")` and `ckpt_plan("X")` never call `symbolic()`, which would fail on coded lines.
- **Primary analysis.** Its machinery (the existence clause with its margin, the Fieller interval, W2s's reading function with "increased" checked before "kept", and the W2s-D1 all-runs rule) matches the design and has planted tests for each branch.
- **Seeds.** Seeds 16 to 24, 31 and 32 are fresh.
