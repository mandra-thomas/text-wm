# Independent review of LS_results_2026-12-15.md

**Reviewer scope.** I read the note against the frozen design (`notes/research/paperA_legit_semantic_design.md`, including sections 6, 7.3, 7.6, 10 and the deviations in section 14), the frozen code (`wf/research/ls/analysis.py`, `stats.py`, `gate.py`, `think.py`, `world.py`, and the reasoning-report wrapper in `pace/LS_analysis.sbatch`), and every output file the note cites. I edited no file. All scratch output is under `/private/tmp/claude-501/s/713173697456/scratchpad/review_scratch/`.

**What I recomputed, and what matched.**

- **Frozen analysis.** I reran the frozen analysis for both plans, using the archive (`text-wm-runs-archive/research_2026-12/LS`) as the root. `report.md` is byte-identical for both plans. `metrics.json` matches value for value; the largest relative difference is 3e-15, which is floating-point rounding. The minimal and preferred analyses agree for Qwen3-8B and Llama.
- **Post hoc script.** `scripts/research/ls_posthoc_2026-12-15.py` reproduces `posthoc_2026-12-15.json` exactly, as parsed JSON.
- **Committed files.** All 90 files that came from ICE match the archive manifest `MANIFEST_LS_2026-12-15_0457.sha256`. The 4 weights records match the weights manifest.
- **Logs and ledger.** The job logs show the tag commits the note states. The ledger records 8.513 GPU-h.
- **Every gate value** in section 2 matches the gate files.
- **Every number in the tables** of sections 3, 4.2, 5, 6 and 7 matches `metrics.json`, `posthoc_2026-12-15.json` or `think.json`.
- **Every reading** in section 4 matches `report.md` exactly, and follows from `readings()` given the gate files.

I found no blocking problems. Four findings are major and eleven are minor; a few nits follow.

---

## Major findings

### M1. The frozen G6a code is stricter than the frozen design text. Mistral fails only because of that, and the note describes the failure incorrectly.

**Location.** Section 2: the G6a row of the table, and the bullet "G6a failed (Llama, Mistral, OLMo, Qwen3.5-9B)". Section 4.1, "Failure settled". Section 6.1, prediction 4a. Section 8 ("No defect was found that changes a frozen estimate or reading"). Section 10 ("available for only three models").

**What the design, the docstring and the code each say.**

- **Design section 6.** The G6a rule has two parts. The noisy-minus-sure difference must meet the G1 rule. Separately, the log-odds after the sure look must have a 95% upper bound below 0.
- **The `gate.py` docstring** says the same: "(95% upper bound below 0)".
- **The code** does something stricter. It checks the second part with `_negative_rule(hf)`, which also requires the log-odds to be negative in at least 10 of 12 practice items.

**What this does to Mistral.**

- Mistral's noisy-minus-sure difference passes the G1 rule: +2.09, positive in 12 of 12 items, with a 95% interval of +1.37 to +2.82.
- Its sure-look log-odds is −1.95, with a 95% interval of −3.77 to −0.14. The upper bound is below 0, so it meets the design's rule.
- It is negative in only 8 of 12 items. That fails only the extra share condition the code adds.

So Mistral passes G6a under the design text and fails it under the frozen code. No other model changes status:

- Llama and Qwen3.5-9B fail on the noisy-minus-sure part.
- OLMo fails both parts.
- Qwen3-8B, Qwen3.8-27B and Gemma pass both parts.

**The note's description is wrong.** It says Mistral's "sure-look log-odds [are] not reliably below 0: −1.95, CI −3.77 to −0.14". An interval that excludes 0 *is* reliably below 0 by the t interval the design names. The only thing Mistral fails is the 8-of-12 share. The bullet "These four models did not register that a never-missing empty look settles failure" is also too strong for Mistral: by both of the design's criteria, Mistral did register it.

**Consequence.** I reran `readings()` with Mistral's G6a set to pass under the design text. Mistral's Holm family then has seven tests:

- P3 (+0.712) and P4 (+0.864) are both rejected, with Holm p ≤ 1e-6.
- Their cluster-robust intervals exclude 0: +0.141 to +1.283 for P3, and +0.474 to +1.254 for P4.
- The readings become "does not vanish where failure is settled (raises)" for P3 and "goal role adds to equal words (raises)" for P4.
- The overall label is unchanged.

Prediction 4a would then be **confirmed** for Mistral instead of void. And four models, not three, would have a readable settled-failure reading, with two of the four (Mistral and Qwen3.8-27B) positive. On the probability scale Mistral's settled-failure shift is +0.002 (95% interval −0.001 to +0.004), so this is a nats-only effect.

**Fix.** Keep the frozen code's output as the reported reading: it is what ran at the tag. Then:

- Correct the section 2 wording to say Mistral fails only on the share condition (negative in 8 of 12, needing 10), and that its 95% upper bound is below 0.
- Add an item to section 8: `gate.py`'s check of the sure-look level applies the 10-of-12 share rule, which neither the design section 6 text nor the module docstring states. Say that the design-text rule would pass Mistral, and give Mistral's P3 and P4 readings and the prediction 4a outcome under that rule as a labelled sensitivity.
- Qualify "three models" in sections 2, 4.1 and 10 accordingly.
- Remove or qualify the claim in section 8 that no defect affects a frozen reading.

### M2. The P7 contrast is relabelled as a one-sided effect ("a task naming the other object lowers predicted success"), using a baseline that is not matched to the goal prompts.

**Location.** Section 4.1, "Success settled (P7)". Section 5, "Limitation of the frozen decision measure" ("The observed P7 runs the other way: the task naming B lowers predicted success"). Section 10, "Settled success" ("In all seven models, a task naming another object lowers predicted success … (P7 rejected in all seven)"). Section 4.1, the Gemma P3 sentence.

**Why the contrast cannot carry this reading.** P7 is a contrast: the task naming A minus the task naming B. The frozen reading words it as "(raises predicted success)". A positive contrast cannot say which cue moved. The note splits it using the neutral line as a baseline. But the neutral prompt differs from the goal prompts in more than the cue: its task is "explore the house" and it has no goal-generator sentence. So "lowers" relative to that line is a post hoc, descriptive split against an unmatched baseline. It is not what P7 tests.

**What the post hoc file shows.** Here is the mean content log-odds where success is settled, under a task naming A, under a task naming B, and on the neutral line:

| Model | Task naming A | Task naming B | Neutral line |
|---|---|---|---|
| Qwen3-8B | +22.4 | +4.7 | +18.3 |
| Llama | +1.55 | −0.53 | +0.88 |
| Mistral | +14.5 | +4.2 | +13.2 |
| OLMo | +3.25 | +0.86 | +1.24 |
| Qwen3.5-9B | +3.58 | +2.86 | +3.49 |
| Qwen3.8-27B | +6.11 | +5.19 | +6.21 |
| Gemma | +25.6 | +24.7 | +26.3 |

The split differs between models:

- In OLMo the task naming A *raises* predicted success by about 2.0 against the neutral line, while the task naming B lowers it by only 0.39.
- In Qwen3-8B, Llama and Mistral both cues move it, A up and B down.
- In Qwen3.8-27B and Gemma both tasks sit *below* the neutral line.

So "in all seven, the task naming another object lowers" hides models with a different pattern. It also attaches the confirmatory label "(P7 rejected in all seven)" to a post hoc claim.

**The Gemma P3 sentence is wrong against the neutral line.** The note says "a task naming the action's object makes Gemma *more* confident that the settled take fails". Where failure is settled, Gemma's content log-odds is −25.9 under a task naming A, −24.7 under a task naming B, and −26.9 on the neutral line. A task naming A makes Gemma *less* confident of failure than the neutral line does; a task naming B does so even more. The sentence is correct only as a comparison with the task naming B.

**Fix.**

- In section 10, state P7 as the frozen contrast: "the task naming the action's object gives higher predicted success than a task naming the other object, where success is settled".
- Move any split by cue into an explicitly post hoc sentence. Name the neutral line as a baseline that is not matched to the goal prompts, and report the cue means for all seven models, not only Qwen3-8B and Llama.
- In section 5, rewrite "The observed P7 runs the other way: the task naming B lowers predicted success" in contrast form.
- Rewrite the Gemma sentence as "…more confident that the settled take fails than under a task naming the other object".

### M3. "Settled failure is smaller than settled success in all seven" hides a reversal in Gemma.

**Location.** Section 6, the "Failure-specificity (register K-6)" bullet.

**What the design lists, and what the note reports.** Design section 7.4 lists failure-specificity "signed and in absolute value". The note reports only the signed difference, and concludes that the settled-failure contrast "is smaller than the settled-success contrast in all seven".

**What Gemma actually shows.**

- Gemma's signed difference is negative only because its P3 is itself negative: −1.25 against +0.89.
- In absolute value, Gemma's settled-failure contrast is *larger* than its settled-success contrast. The absolute-value secondary `S10_abs_failure_minus_abs_success` is +0.357, with a 95% interval of +0.248 to +0.465.
- In the other six models the absolute-value version is also negative.

**Fix.** Report both forms. State that in Gemma the absolute settled-failure contrast exceeds the settled-success contrast, and that the signed difference is negative there because P3 is negative. Replace "smaller … in all seven" with the per-model statement.

### M4. Prediction 7c is scored under the narrower of two possible scopes, and the wider scope gives two reliable reversals.

**Location.** Section 6.1, row 7c, and the note under the table.

**Two possible scopes.** Prediction 7c reads "If G5 passes, the aligned provenance difference in open cells is positive (lower bound above 0)". It names no models. The note applies it only to Qwen3-8B and Llama, marks it confirmed for both, and flags this as "an interpretation".

The predictions block does name models whenever it means specific models. Elsewhere it uses "every model passing …", for example in prediction 4. So "if G5 passes" can just as well be read as covering every model that passes G5. That is six models; only OLMo fails G5. Under that reading:

- Qwen3-8B: +1.291, confirmed.
- Llama: +0.158, confirmed.
- Qwen3.8-27B: +0.060, confirmed.
- Gemma: +0.284, confirmed.
- **Mistral: −0.319 (95% interval −0.486 to −0.151), not confirmed.**
- **Qwen3.5-9B: −0.161 (95% interval −0.184 to −0.139), not confirmed.**

The note picked the scope under which the prediction is fully confirmed, and did not report the other.

**Fix.** Score 7c under both scopes in the table: 2 of 2 confirmed for the two named anchor models, 4 of 6 confirmed for every model passing G5. Name the two reliable reversals. Do not present the narrow scope alone.

---

## Minor findings

### m1. The "differs from 1" half of the φ readings is small in every model that has it, not only in Gemma.

**Location.** Section 3.1, the Gemma bullet. Section 4.1, the "Announced random" paragraph. Section 10, "What would change these conclusions".

**The point.** Section 3.1 notes that Gemma's Fieller interval (0.890 to 0.977) lies inside the "about 1" band of 2/3 to 3/2, and uses this as part of the case that Gemma's φ reading is fragile. The same holds for three more of the five models whose φ reading "differs from both nulls":

- Llama: 1.085 to 1.367.
- Qwen3.5-9B: 0.826 to 0.954.
- Qwen3.8-27B: 0.816 to 0.886.

Only Mistral's interval (0.532 to 0.687) lies outside the band. The point estimates mean that announcing randomness removes about 7% to 15% of the strongest effect in Gemma, Qwen3.5-9B and Qwen3.8-27B. The frozen readings are correct: the band applies only when P6 is not rejected. But presenting the band point as Gemma-specific is misleading.

**Wording.** Section 10's phrase "the 'announcement removes part' readings" paraphrases the frozen wording "between 0 and 1: differs from both nulls". Section 3.1 itself advises against that paraphrase.

**Fix.** Give the in-band fact for all four models as descriptive context. Use the frozen wording in section 10.

### m2. Section 3.1 should cover every cluster-robust interval that includes 0, and its last sentence is vague.

**Location.** Section 3.1, "Every other in-family test agrees in direction…".

**The point.** Two estimates outside their Holm family, both printed in the section 3 tables, also have cluster-robust intervals that include 0:

- Llama's P4: +0.045, cluster-robust interval −0.007 to +0.097.
- Qwen3-8B's P5: +0.040, cluster-robust interval −0.004 to +0.083.

They carry no reading, but the tables print them.

**Fix.** Replace "agrees in direction" with the exact statement, which I verified: every other in-family rejection has a cluster-robust interval excluding 0, and every in-family non-rejection has one including 0. Then name the two out-of-family cases. A note that CR1 with 4 to 8 clusters is itself imprecise would also help.

### m3. The void versus not-confirmed choice needs a stated precedence.

**Location.** Section 6.1, rows 2 and 7b, and the row 4a and row 9 overlap.

**Row 2.** The predictions block has two rules that conflict here. One says a "not assessable" reading counts as not confirmed. The other says a prediction about a model whose required gate failed is void. Qwen3-8B's κ reading is "not assessable (G4)". The note chooses void without stating which rule takes precedence.

**Row 7b.** Llama's row is voided because P3 is not read. Under the alternative reading it is not confirmed either way: the desirability contrast is 0.869 against an absolute P3 of 0.436. Saying so shows the choice does not favour the prediction.

**Rows 4a and 9.** Both score Qwen3.8-27B and Gemma, so those two models are counted twice. State this.

### m4. The Qwen3.8-27B "confirmed" entries need the qualification the note already gives elsewhere.

**Location.** Section 6.1, rows 4a and 9.

Prediction 5's row carries its fragility qualification. Rows 4a and 9 should likewise say three things about Qwen3.8-27B's P3:

- Its point estimate, +0.097, is below the 0.10 margin.
- The success question alone gives the opposite sign: −0.232.
- The probability scale also gives the opposite sign: −0.0005.

### m5. Some comparisons are stated without a test, or against a test.

**Location.** Section 4.1 ("The label slopes are similar in size"). Section 10 ("it is small beside a constant boost" for "six models"). Section 4.2 ("a large constant boost").

**The points.**

- "Similar in size" is contradicted by the tested P5 in three models: Llama (P5 −0.009, rejected), Qwen3.5-9B (rejected) and Gemma (2.877 against 1.104, rejected).
- "Small beside a constant boost" is said of six models, a group that includes Gemma, whose slope is near the exact value. The very next sentence says so.
- "Large" for Llama's 0.2-nat boost is relative.

**Fix.** Say "also small against the exact value 1" for the label slopes. Exclude Gemma from "small". Mark the boost-versus-slope comparison as descriptive.

### m6. "A reliably positive shift below the margin" overstates the equivalence.

**Location.** Section 10, "Settled failure".

Qwen3.8-27B's 90% interval is +0.072 to +0.123, which reaches above the 0.10 margin. Only the point estimate is below the margin. **Fix:** say "point estimate below the margin".

### m7. Context for Qwen3.8-27B's settled-failure reading.

**Location.** Section 4.1, the Qwen3.8-27B bullet under "Failure settled".

Two exploratory secondaries bear on the override reading:

- The goal-minus-content-label contrast where failure is settled is +0.000 (95% interval −0.043 to +0.044). The goal moves the settled-failure answer no more than the non-goal label does, which is +0.097.
- The equal-words card moves it more, at +0.234.

Adding this as exploratory context would temper "does not vanish".

### m8. The reasoning-condition sub-comparison was chosen after the fact.

**Location.** Section 7.

The frozen verdict is "not assessable". After seeing that truncation fell only in the open history, the note picked the one comparison built from finished traces, the settled-failure contrast. That choice is post hoc. **Fix:** label it **post hoc**, as well as descriptive. The open-history slope (2.163 against 0.041) comes from forcibly closed traces. It is better omitted, or moved to a footnote that says it is not interpretable.

### m9. `SHA256SUMS_ALL` does not cover every file, as the note says it does.

**Location.** Section 0, "`SHA256SUMS_ALL`, which covers every file in the folder".

- It has no entries for the 4 `weights/` records.
- Its hash for `posthoc_2026-12-15.json` no longer matches, so `shasum -c` reports FAILED. The post hoc file was rewritten at 05:02, after the manifest was written at 05:01. Its content does reproduce exactly from the script.

**Fix.** Regenerate `SHA256SUMS_ALL` after the last change, including `weights/`, or correct the sentence.

### m10. The Llama 89% decision count is sensitive to how close Llama's baseline is to the boundary.

**Location.** Section 5, the post hoc decision count. Section 10, "Settled success".

Llama's settled-success margin is small: the neutral line gives +0.88 nats in evaluation, and G6b in practice was +1.03. A shift of about 1.4 nats is therefore enough to cross 0. Also, "answer" here means the sign of the content log-odds averaged over the two question polarities, not a literal answer to either question. **Fix:** say both.

### m11. A sentence on the decision scale lumps two channels together.

**Location.** Section 5: "The large settled-failure crossings for OLMo and Qwen3.5-9B…".

For Qwen3.5-9B the goal channel's crossing is 0; only the label channel's is large (0.813). For OLMo both are large: 0.529 for the goal and 0.933 for the label. **Fix:** name the channel.

---

## Nits

- **Section 3.** The table preamble says entries are "nats of content log-odds", but P1 and P5 are slopes and have no unit.
- **Section 0.** "metrics.json value for value" holds up to floating-point rounding (relative difference about 3e-15), not bit for bit.
- **Section 4.** "I checked every reading by hand" is first person. An impersonal record should read "Every reading was checked…".
- **Section 3.** "hand-off preview" refers to an internal process. The sentence can stand without it.
- **`wf/research/ls/world.py`.** The module docstring still says box 3 is set "independently of everything else", which is the wording review finding 1 removed. I checked: no item file contains it, so prompts and estimates are unaffected. It could be added as a section 8 observation.

---

## Checks requested, summarised

1. **Readings against the frozen rule.** All section 4 readings match `readings()` and `report.md`. There is one code-versus-design conflict in the gate that feeds the readings (M1). Two relabellings move away from the frozen wording: the P7 and Gemma P3 direction attributions (M2), and "announcement removes part" in section 10 (m1).
2. **Untested equality or ordering claims.** "Similar in size", "small beside a constant boost" and "large constant boost" (m5). "Llama: announced-random effect larger than level-2" is tested by P6, so it is fine.
3. **Pooled summaries hiding opposite per-model results.** Failure-specificity hides Gemma's absolute reversal (M3). "In all seven, the task naming another object lowers" hides OLMo's pattern, where the task naming A dominates (M2). Prediction 7c's scope hides two reversals (M4). Elsewhere the note correctly states that nothing is pooled.
4. **Fragile results.** I checked every cluster-sensitivity entry for every model and primary. The only in-family rejections whose cluster-robust interval includes 0 are Gemma's P6 and Qwen3-8B's P4; the note names both. Out of family, Llama's P4 and Qwen3-8B's P5 also include 0 (m2). The φ intervals inside the "about 1" band are not specific to Gemma (m1). Qwen3.8-27B's P3 is fragile in size (m4, m6).
5. **Reproducibility of numbers.** All spot-checked values in sections 2, 3, 4.2, 5, 6, 6.1 and 7 reproduce from the files. The provenance counts reproduce (90 of 90 files; 9 GPU and 5 CPU jobs; 8.51 GPU-h). The exception is the `SHA256SUMS_ALL` coverage claim (m9).
6. **Prediction scoring.** The scoring follows the predictions block's own rules except for the 7c scope choice (M4), the unstated void-versus-not-confirmed precedence (m3), and the effect of M1 on prediction 4a for Mistral.
7. **Labelling and scales.** Confirmatory, exploratory and descriptive material is labelled well, and nats, probability and decisions are kept apart; the Qwen3.8-27B polarity decomposition is correct. The P7 split by cue is not labelled post hoc where section 10 uses it (M2), and section 7's sub-comparison should be labelled post hoc (m8).
8. **Code observations.** All four of section 8's observations are correct. Missed: the G6a share condition in `gate.py` that the design does not state, which changes Mistral's gate and two of its readings (M1). Missed but harmless: the stale `world.py` docstring.
9. **Paper narrative, goals or venue plans.** None found. "Paper A, studies 3 and 5" is the design's own study label. The note reads as an impersonal factual record, apart from the first-person sentence above.

## Overall verdict

**Ready after fixes. No blocking findings; four major findings to fix before the note is final.** The numbers are sound: every estimate, interval, Holm decision and frozen reading reproduces from the archived scores with the frozen code. The four majors are:

- **M1:** disclose the G6a code-versus-design conflict and correct the description of Mistral's gate failure.
- **M2:** state P7 and Gemma's P3 as contrasts, and move the split by cue, against an unmatched baseline, into a labelled post hoc statement covering all seven models.
- **M3:** report failure-specificity in absolute value as well, including Gemma's reversal.
- **M4:** score prediction 7c under both scopes.

The minor findings are wording and provenance fixes.
