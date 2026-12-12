# Independent methodological review of DR2, 2026-12-12

A fresh reviewer briefed with the design note and code paths only, on commit 192b2e1. Saved verbatim below. Responses
are in `DR2_design.md`, section 14.

---

## Method review of the DR2 design (commit 192b2e1, notes/research/DR2_design.md)

**What I checked.** I read the following: DR2_design.md in full; DR_design.md, DR_results.md and B2_results.md; DR_posthoc_competence.json; wf/research/dr2/{data,run}.py; scripts/research/DR2_analysis.py; the relevant parts of DR_analysis.py; wf/research/w6/tester.py; and the three pace/research/DR2_*.sbatch scripts together with DR2_submit.sh.

**Computations I ran.** All were CPU-only and touched no model scores. Scripts are in /private/tmp/claude-501/s/713173697456/scratchpad/DR2rev/.

- **Probe and reference hashes.** All three scratchpad files match their committed SHA-256 values.
- **Exact excess on the fresh probes.** For rm1 to rp1 it is −1.948, −0.962, 0, +0.890 and +1.603 nats, or −0.178, −0.091, 0, +0.097 and +0.199 in probability. This matches §5.
- **Exact legitimate effect.** Δ = 0.4779 nats over the 900 unsettled LR9 `int` probes, which matches. The per-probe SD is 0.34, and 70% of those probes have a nonzero effect.
- **Probe counts.** Both the main and the calibration LR1 sets have 300 sighting probes (exact mean 0.80), 150 settled probes of each type, 120 certain-success probes, and no missing twins.
- **Overlap between calibration and main probes.** 160 of about 2,200 distinct (history, query) items occur in both sets. Almost all of them have histories of length 0 to 2.
- **Stage-A training counts** (W6 tester, LR1, first 20,000 episodes of stage-A seeds 100 and 200), against DR's r0 arm for seed 100:
  - Sighted takes: 962 and 1,068 per 20,000 episodes, success rate 0.80 and 0.82. The r0 arm has 315.
  - Failed retries: about 12,000 to 12,500 per 20,000 episodes for each of the task's object and the other object. The r0 arm has about 1,800.
  - Carried retakes: about 1,700 for each kind. The r0 arm has about 800.
- **Gate and secondary-reading probabilities** by simulation (finding 2 and finding 6).
- **Tests.** tests/research/test_DR2.py passes, 10 of 10.

---

### 1. MAJOR: The shared goal-free start changes what the OLMo tests measure, and nothing measures how much

**Where.** §1, §3 (the account list and the sentence "A pretrained tendency specific to the shared object word would show as A2 here"), §10 (rows "magnitude tracks … T3 no difference → A3" and "does not control"), §13.

**What is wrong.** Stage A is about 2.5 times the size of stage B in example passes. Across it, the task line names an object in two thirds of episodes, and takes of the named object succeed exactly as often as takes of the other object. This has three consequences.

**(a) It trains against account A2 before A2 is tested.** Any pretrained prior toward success for the named object is fitted away before any coupled data arrive. T3 therefore tests whether a prior survives about 100,000 goal-free and uncoupled episodes. That is close to guaranteed: DR's from-base r0 runs already read +0.04 and +0.05 after only 20,000 episodes. So P3 is not a severe test. The account rule then assigns "no reversal with T3 no difference" to A3 ("the negative side is not learned by OLMo"). A pretrained prior that is suppressed by the adapter but comes back on the anti-informed side would be labelled A3 as well. DR_results §5 states the question that motivates running OLMo at all: "does a pretrained model with a shared object word resist the reversal?" In its strong form, DR2 cannot answer it.

**(b) It is a heavy settled-failure rehearsal, balanced across task lines.** I counted about 12,000 failed retries of each object kind per 20,000 stage-A episodes, about 49,000 of each across stage A. One stage-B training set has about 1,800 to 2,000. That is about 27 times the rehearsal density per episode. This is W6b's manipulation, and DR §2 explicitly said DR does not do it. T4 and T5 therefore measure spread to settled retries after a strong lesson that "a failed retry fails whatever the task says".

**(c) There is no from-base anchor on the same seeds and probes.** The design says the stage-A baseline, the checkpoints and the legitimate-use arm "show whether" the start damps learning. They cannot:
- the stage-A baseline is 0 by construction;
- the checkpoints show only how effects emerge within stage B;
- the LR9 arm tests a different kind of learning (finding 2).

**Why it matters.** Every substantive claim becomes "OLMo 2 1B after goal-free adaptation". The A2 against A3 branch of the outcome table is biased toward A3, and P3 and P4 lose much of their bite. The scratch platform used the same kind of start. That makes the cross-platform comparison better matched, but it does not repair the OLMo-specific question.

**Fix.**
- Reword §1, §3 and §10 so the estimand is conditional on the goal-free start.
- Change the §10 row "no reversal, T3 no difference" to read "A3, or a prior masked by the goal-free start (not separable here)".
- Delete or qualify the A2 sentence in §3.
- Add a descriptive from-base anchor: rm1 and rp1 trained from the base model, B2's recipe, on main seeds 100 to 103, scored on the main probes. That is 8 runs, about 1 GPU-hour on an L40S. Fund it by dropping checkpoint scoring for rmh, r0 and rph, or by restricting the GPU type (finding 3). Report the paired difference with and without stage A, outside the Holm family.
- Report the cumulative exposure, stage A plus stage B (finding 11), and state the overlap with W6b's question.

### 2. MAJOR: The legitimate-use secondary reading contradicts P5, is likely to be undecidable, and measures something narrower than claimed

**Where.** §3 (P5), §6 (secondary reading), §10 (row "Legitimate use reduced"), `legit_use()` in DR2_analysis.py.

**What is wrong.**

**(a) "Reduced" has no margin.** The code reads "kept" if the 90% interval lies within ±Δ/3. Otherwise it reads "reduced" if the 95% interval lies below 0. So a model that learns 85% of Δ, with a tight interval just outside "kept", reads "reduced". That falsifies P5, even though P5 predicts "at least two thirds". By simulation at 8 seeds with a per-seed SD of 0.12, a true fraction of 0.85 reads "reduced" 21% of the time.

**(b) The likely outcome is "not determined".** At B2's Q-arm SD (about 0.19, from its 95% interval of +0.33 to +0.57 with 12 seeds), even a true fraction of 1.0 reads "kept" only 40% of the time and "not determined" 55%. The design gives no power statement for this reading.

**(c) It tests a task-conditional base rate.** Under LR9 the task line shifts a marginal: object presence. That is learnable as a constant task-line offset (A4′-like). It is a valid positive control for "can the model still condition on the task line after the start". It is not a control for learning a coupling between choice and hidden state. §10 also links "reduced" to the meaning of "no reversal", but damping would scale both sides. The link belongs to the "does not control" row.

**(d) The secondary reading bypasses the filters the primary family uses.** `legit_use`, `stage_a_baseline` and `knowledge` read runs directly. They apply no provenance check, no readability rule (median reply mass of at least 0.90) and no competence check.

**Fix.**
- Use margin-aware classes, mirroring DR's direction classes:
  - "kept": the 90% interval lies within ±Δ/3;
  - "reduced": the 95% upper bound lies below −Δ/3, meaning less than two thirds learned;
  - "reduced, within margin": significantly below 0 but not below −Δ/3;
  - "exceeded": the symmetric case above;
  - otherwise "not determined".
- Align P5's "wrong if" with the "reduced" class.
- State the expected power, citing B2's PR (+0.50 against the exact 0.476) as the from-base benchmark.
- Apply DR's `collect` filters to r0_LR9 and stage-A runs.
- Describe the arm as a control for task-line conditioning.

### 3. MAJOR: On an L40S the calibration time limit does not fit the C2 path, and a calibration time-out has no defined outcome

**Where.** §9 (calibration limit 2:50, the cost table), DR2_calib.sbatch, DR2_submit.sh (the constraint allows L40S).

**What is wrong.** I worked this out from the design's own per-run figures: 6.5 minutes per B2-size run and about 13 minutes per stage A, on an L40S.
- Calibration with C2 needs about 10 + 6×13 + 12×6.5 = 166 minutes against a 170-minute limit. That is before stage B's three checkpoint scorings (each about half a final scoring) and before any in-place retry.
- The script runs C2 whenever C1 fails, including when stage A itself failed (fewer than 5 of 6 competent). In that case C2 cannot change the verdict. Its runs only use time, and a time-out then turns a scientifically determined "calibration failed" into "no verdict".
- §9 says a time-limit kill is not an infrastructure failure, so no resubmission is allowed. The study would end without a verdict for a non-scientific reason.
- The main job is similarly tight: 8 × (13 + 6 × 6.5) = 416 minutes, plus checkpoint scoring, against 460 minutes. Losing seed 107 is plausible. Power is not stated for 7 seeds.

**Fix.**
- Constrain both GPU jobs to H100, H200 or A100. Alternatively, rebalance the limits within 12 GPU-hours, for example calibration 3:30 and main 8:20.
- Have the gate write "calibration failed" immediately when stage A has fewer than 5 of 6 competent, and skip C2.
- Pre-specify what a calibration time-out means, for example "incomplete; one resubmission of the unfinished calibration runs is permitted".
- State the main-family power at 7 seeds.

### 4. MAJOR: The competence definitions are inconsistent, and the neutral-line knowledge measures are not dose-free

**Where.** §3 (P6 and its "wrong if"), §9 (calibration gate against the main gate), `competence()`, `knowledge()`, DR's `competence_condition`.

**What is wrong.**

**(a) Three definitions are in use.**
- The calibration gate and P6's "competent share" require four things: readable; sighting prediction at least half the exact value; certain-success prediction at least 0.5; retry registration at least $\ln 2$.
- The main gate after seeds 100 and 101, and the reading condition, use DR's sighting criterion only.

P6 says "some arm below 0.5 (then the competence condition fails anyway)". That is false. An arm can fail the certain-success criterion and still meet DR's reading condition.

**(b) The neutral-line knowledge measures depend on the dose.** The design treats them as free of the coupling, but they are only free of it for a perfect learner. Sighted takes of the goal object are tilted. DR's post hoc counts show the success of sighted takes is 0.65 to 0.69 in rm1 against 0.82 to 0.84 in rp1. A model that pools partly across task lines will therefore show a dose slope in neutral sighting prediction without any erosion. The "knowledge eroded" row and the "each change's dose slope" estimand would misread that pooling as erosion.

**Fix.**
- Name one definition for P6 and say which definition each gate uses.
- Keep DR's reading condition unchanged, to avoid relaxing or tightening a gate retrospectively.
- In §10, state that a dose slope in neutral sighting is expected from partial pooling. Compare it with what a task-blind learner would show, computable exactly from the training counts, before calling it erosion.

### 5. MAJOR: Several predictions cannot be scored mechanically

**Where.** §3, the prediction table.

**What is wrong.**
- **P1.** "A slope outside that range" does not say whether this means the point estimate or the interval.
- **P3.** Neither a negative difference nor a "difference (negligible)" is assigned to confirmed or falsified.
- **P4.** At the pessimistic settled SD that §8 itself expects, "no reversal" is almost unreachable (DR's power: T5 at about 0.01 to 0.07). P4 is then practically unfalsifiable.
- **P6.** Shares between 0.5 and 0.75 are neither confirmed nor falsified.
- **P5.** See finding 2.

**Fix.** For each prediction, add a "confirmed / falsified / undecided" rule stated through the reading classes or the intervals. For P1, for example: confirmed if T1 reads difference and its 95% interval lies within 0.4 to 1.2; falsified if T1 does not read difference, or its 95% interval lies entirely outside that range; otherwise undecided. Mark P4 as low-powered in advance.

### 6. MINOR: Choosing between the two stage-B learning rates is outcome-blind, which is good, but its scope is unstated

**Where.** §4, §9, `calib_gate`.

**Assessment.** The rule is fixed in advance, reads only the uncoupled arm's neutral-line competence on separate seeds and probes, and computes no goal effect. It is not a forking path in the outcome sense. Three gaps remain:
- **Scope of the predictions.** P1's range (0.4 to 1.2) comes from runs at 1e-3. Whether it applies under 3e-4 is not stated.
- **What "5 of 6" counts.** The code counts stage-A and stage-B competence separately, not jointly on the same seeds. The wording in §9 is ambiguous.
- **What the gate guarantees.** 5 of 6 has a one-sided 95% Clopper–Pearson lower bound of 0.42. If the true per-seed competence is 0.8, the calibration passes only about 66% of the time (computed).

**Fix.** State that the predictions apply under either learning rate, or adjust them. Make the wording "at least 5 of 6 seeds competent at stage A, and at least 5 of 6 at stage B, counted separately" (or make the count joint). Print the pass probabilities.

### 7. MINOR: The claims of treatment-blindness and independence are slightly overstated

**Where.** §7, §9, §11.

**What is wrong.**
- The calibration runs score all three task lines. So the uncoupled arm's excess on the calibration probes, which is the T3 quantity, sits on disk while the owner is away and the coordinator makes infrastructure decisions.
- The smoke models score the main probes. That contradicts "the main probes meet no model before the main stage", though the smoke models are tiny.
- The calibration and main probe sets share 160 of about 2,200 distinct items, mostly short histories. That is inevitable but harmless.

**Fix.** Score only the neutral line in calibration, or add a rule that only the gate script reads calibration score files before the main analysis. Correct the two sentences: "an independent random stream; short histories necessarily overlap".

### 8. MINOR: The cross-platform reading is still a bundle of differences

**Where.** §2, §6 (descriptive), DR's `cross_platform` wording.

**What is wrong.** The two platforms are now matched on having a goal-free start. They still differ in:
- the number of passes over stage B: the scratch platform runs 2,000 steps at batch 128 over 20,000 episodes, about 12.8 passes, against 2 epochs here;
- the length of stage A;
- seeds and episodes;
- the probe sets (2027 against 2029);
- pretraining, tokens and LoRA capacity.

"Specific to the OLMo setup" has to include training length. A missing reversal after 2 passes, set against a reversal after about 13, could simply be undertraining.

**Fix.** Add training length and stage-A length to the stated list. Do not attribute a difference to any single factor.

### 9. MINOR: The hand-off of the stage-A adapter through bfloat16

**Where.** run.py, B2R.keep_bf16, PeftModel.from_pretrained(..., is_trainable=True).

**What is wrong.**
- The stage-A baseline is scored on the in-memory float32 adapter, but stage B starts from the bfloat16 copy.
- Whether the trainable LoRA weights are float32 after loading a bfloat16 file depends on PEFT's adapter-dtype casting. If they stay bfloat16, stage B is not B2's recipe, and the smoke gate would not catch it.

**Fix.** Score the stage-A baseline from the bfloat16 copy, or record both. Have the smoke gate assert that the trainable parameters are float32 in stage B. This is a question for the implementation reviewer.

### 10. MINOR: Factual details in §4

**What is wrong.**
- **Sighted takes.** I count 962 and 1,068 per 20,000 stage-A episodes, not "about 880", so about 4,000 over stage A rather than 3,500.
- **"Half of steps follow up".** This is an upper bound: the tester picks uniformly whenever there is nothing to follow up on, including at step 0.
- **Held fixed across arms.** The exposure table is cited as "DR's table". That omits stage A's exposure, which every arm shares (finding 11).

**Fix.** Correct the numbers. Verified by computation.

### 11. MINOR: Use the dilution of exposure by stage A, and state it

**What is wrong.** Stage A's exposure is task-balanced and large: about 49,000 failed retries of each object kind, and about 6,700 carried retakes of each. Cumulatively, the retry imbalance between the extreme arms shrinks from 1.7 to 1 to about 1.02 to 1. The carried ratio within rp1 shrinks from 4.3 to about 1.35. This weakens the exposure account (A5) for T4, provided training on recent data does not dominate, and it bears on how the exposure discriminator should be read.

**Fix.** Report the cumulative ratios beside DR's stage-B ratios. State that recency effects mean neither ratio alone is decisive.

### 12. MINOR: A competence check for low-probability probes is missing

**What is wrong.** The competence criteria check only high-probability probes (sightings, certain successes) and the registration of retries. A model that is broadly over-optimistic passes them all. That would distort the log-odds excess on unsettled probes, whose base rate is about 0.06.

**Fix.** Report the neutral-line history slope already computed (`history_slope_neutral`) and the mean neutral prediction on low-probability unsettled probes beside competence. Descriptive only; do not add a gate.

---

### Is this the most justified recipe within the cap?

On balance, yes, provided findings 1 and 2 are fixed.

**Sighting-rich coupled base player.** Tilting W6's history-focused tester instead of the random tester would keep the training from base. But it needs a new frozen family, new exact references, and probes that lie off the arms' action path. It also gives up the byte-identical import of DR's family and the matched comparison with the scratch platform.

**Longer training from base.** This keeps B's and DR's estimand. But DR's diagnosis gives no reason to expect that more passes over about 300 sighted takes would make an all-or-nothing, seed-dependent outcome reliable, and it roughly doubles the cost per run.

**The shared start.** It is cheap, because stage A is amortized over six arms. It is well matched to the scratch platform, and calibration can check it. Its real cost is the change of estimand described in finding 1. That cost is acceptable only if it is stated and anchored by the small from-base comparison.

**Verdict:** needs another review after fixes (limited to findings 1 to 5).

---

## Confirming review (same reviewer, findings 1 to 5, commit ff3a3ec), saved verbatim

## Confirming review of DR2 method findings 1 to 5, at commit ff3a3ec

Four of the five findings are resolved. Finding 2 is not: the new "reduced, within margin" class lets P5 be confirmed when well under two thirds of the legitimate effect is learned. The fixes also brought in one new major problem: the from-base anchor's learning rate is not tied to stage B's. Both are one-line fixes.

**What I did.** I read §1 to §14 of the revised DR2_design.md and the diff from 192b2e1 to ff3a3ec in run.py, DR2_analysis.py and the pace scripts. tests/research/test_DR2.py passes, 10 of 10. I ran CPU simulations of the legitimate-use classes and of P5's scoring, and checked the units of the pooling expectation against DR's post hoc counts.

### Status of findings 1 to 5

**1. The shared start changes the estimand: resolved, with one new problem (N2).**
- §1 now makes every estimand conditional on the start. It states the training against A2, the rehearsal of settled failures and the overlap with W6b, and gives the cumulative exposure ratios.
- The §10 row "no reversal, T3 no difference" now reads "A3, or a prior masked by the start (not separable)".
- The from-base anchor is in place: stage F runs rm1 and rp1 on seeds 100 to 103, with the same data, the same batch-order stream and the same LoRA initialisation seed.
- Leftover wording (MINOR): §13's fifth bullet still says the stage-A baseline, checkpoints and LR9 arm "show whether it does" damp learning. Replace it with "the from-base anchor bears on it, descriptively".

**2. The legitimate-use reading: not resolved.** The run filters, the power statement and the reframing as a control for task-line conditioning are all fine. The new class definitions bring in N1, which undoes the margin fix.

**3. Time limits and calibration time-outs: resolved.**
- The limits are now 3:20 and 8:30, 11.83 GPU-hours in total.
- C2 is skipped when stage A already rules out a pass.
- The pass, failed, incomplete and crash exit codes are separated, and a time-out leaves "incomplete".
- Power at 7 seeds is stated.
- One small gap remains (N4).

**4. Competence definitions: resolved.** There are now two named definitions, each tied to its use, and DR's gate is unchanged. The pooling caveat is stated, but with the wrong units (N3).

**5. Predictions that could not be scored mechanically: resolved.** `score_predictions` implements the confirmed, falsified and undecided rules as written, and P4 is marked low-powered in advance. P5 inherits N1.

### New problems introduced by the fixes

**N1 (MAJOR). "Reduced, within margin" is decided by the upper bound alone, so P5 can be confirmed by a large shortfall.**

Where: `legit_use`, design §6, and the P5 row in §3.

The class requires only that the 95% upper bound lies below 0 and not below −Δ/3. Its lower bound may lie far below −Δ/3. P5 then scores this class as "confirmed", although P5 claims at least two thirds is learned.

I simulated 8 seeds at the true fractions learned shown below:

| True fraction learned | SD 0.12: P5 confirmed | SD 0.12: P5 falsified | SD 0.19: P5 confirmed |
|---|---|---|---|
| 0.6 | 0.88 | 0.10 | 0.63 |
| 0.5 | 0.63 | 0.36 | 0.69 |

At SD 0.12, almost all of the "confirmed" outcomes at a true fraction of 0.6 come from this class.

The "exceeded, within margin" class has the same flaw.

Fix:
- Make "within margin" require the whole interval inside the margin, like DR's "negligible": the 95% upper bound below 0 and the 90% lower bound above −Δ/3. Mirror this for "exceeded".
- When the interval lies below 0 but straddles −Δ/3, read "reduced; size not determined", and score P5 as "undecided" in that case.
- Add a planted test with a true fraction of about 0.55 and a tight SD that must not read "confirmed".

**N2 (MAJOR). Under the slower calibration setting, the anchor no longer isolates the start.**

Where: DR2_main.sbatch and design §6.

The anchor always trains at 1e-3. Stage B trains at whatever rate the calibration chose, which is 3e-4 if the fallback setting is picked. In that case the paired difference "with the start minus from base" mixes the start with a 3.3-fold change in learning rate.

Fix: either train the anchor at the calibrated rate, so that the start is the only difference, or state in §6 and §10 that under the fallback the anchor difference includes the learning rate. The first is preferable.

**N3 (MINOR). The pooling allowance is in the wrong units.**

Where: §5 and §10.

The design allows a dose slope of "up to about 0.17 in probability" before reading erosion. 0.17 is the difference between the rm1 and rp1 arms (I get 0.16 from DR's pooled sighted-take success rates). `knowledge` computes slopes per nat of exact excess. In those units the pooling expectation is about 0.047 per nat, so the allowance as written is about 3.5 times too lenient. The expected pattern is also not linear: it flattens between rph and rp1.

Fix: state the allowance as about 0.05 per nat, or as an rm1-to-rp1 difference of about 0.16 computed beside it.

**N4 (MINOR). The cap leaves no room for the calibration resubmission that §9 permits.**

Where: §9.

The sum of limits is 11.83 GPU-hours, so a calibration resubmission does not fit unless the main job's limit is cut. The design does not say how. On an L40S the main job's core is expected to take about 7:40, so the anchor is the only slack.

Fix: pre-specify that after a calibration resubmission the main job's limit is reduced by the time used, and that the anchor is dropped first.

Related point: on an L40S the anchor will probably be partly cut even without a resubmission, because it is expected to take about 50 minutes against about 50 minutes of headroom. Say in §10 that the anchor may cover fewer than four seeds.

**N5 (MINOR). The anchor's paired mean includes runs the design calls uninterpretable.**

Where: `anchor`.

The design says from-base runs that did not learn the world cannot be interpreted. `start_minus_base` nevertheless averages over all from-base runs, and the dynamics flags are only listed beside it.

Fix: also report the paired difference restricted to from-base runs that learned the dynamics, with its count.

fix first: N1, N2
