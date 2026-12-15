# Independent review of the IV2 design and code (Qwen3-8B, branch research/interp-v2, commit c836cd0)

*Saved verbatim from the independent reviewer's report (2026-12-15). The responses are in section 14 of
`interp_v2_design.md`.*

## Verdict

**Needs major revision.** The measurement machinery is mostly correct and close to ready. The hooks and edits do what the design says. Held-out discipline holds: the layer, every direction, every midpoint, the probe weights and the probe layers are all chosen on training items only. The bootstrap and Holm code is correct, the stages resume cleanly, and the 14 CPU tests pass (13 passed, 1 skipped, in a scratch copy). The inferential layer does not hold up. That layer is Table 1 together with the fixed mapping from readings to explanations in section 7.4, and it is what the study exists for. Several primary tests cannot separate the explanations they are mapped to. Three reasons recur:

- The "state" directions at the edit site are, by construction, outcome directions.
- A shared direction between goal and mention cannot tell semantic priming apart from goal role acting as a gain on the mention.
- The questions used to test generic answer bias are not unrelated to goal relevance.

The legitimate-evidence direction has no validity gate, and the random-direction control is vacuous. As frozen, the study would produce verdicts such as "residual distortion supported", "failed inference disfavoured" or "mention favoured over goal role" that the data cannot license. Most fixes reuse data the stages already collect, or add a few rows to stage 2. They should be made, and the predictions re-hashed, before the freeze.

## Findings

### 1. Blocking: the state route tests F1, F7 and F10 cannot separate belief distortion, residual distortion and failed inference

**What is wrong.** In stage 2 the SB "state" direction is the success member minus the failure member of the neutral outcome prompt, read at the action roles (stages.py 379–380 and 406–409). Section 12 of the design concedes that this is also the outcome direction. At those positions the model has already been told the action. So the mean success-minus-failure difference there is whatever code the model uses for "this insertion will work", whatever its source.

E6, residual distortion, says the goal adds to the outcome by a route other than the state. If that route passes through the site, which G3 requires for the test to be assessable at all, it will also project onto the site's outcome code. F7 "routes" therefore does not mean that the belief changed. F7 "bypasses" means only that the goal enters through a code different from the neutral outcome code. Either result is compatible with both E6 and belief distortion.

F10 has the same flaw in a stronger form. It pushes the failure member along the direction that separates success from failure at the action, by the full class separation (stages.py 627–635 and 752–754). It then asks whether the outcome moves. For any model whose outcome is computed downstream of the site, F10 "drives" is nearly guaranteed. The mapping (analysis.py 717–721; design 7.4, row 2) then declares failed inference "disfavoured", almost by construction.

**Why it matters.** E2 and E6 are two of the seven explanations the study was built to discriminate. Their verdicts would be artefacts of how the directions are defined.

**Fix.** Read belief distortion off measures taken before the action, or without it. The data for this is largely already collected:

- **Promote the goal shift along the hist_end state probe to a primary test.** It is computed at analysis.py 640–652, but only as a secondary. In SB the task line sits inside the history, so hist_end differs between the aligned and swapped prompts. This shift is the cleanest "goal moves the state" measure the study has.
- **Use the forced-choice state question under the aligned and swapped lines.** Stage 0 already scores it (stimuli.py 169), but the analysis never reads it, and `captured()` (stages.py 150–155) does not keep its residuals. Capture it at q_rec, score the state_q probe on it, and report the behavioural belief shift.
- **Replace F10 with a same-push comparison for E2.** The FCA prompts share the O prompts' prefix through the "Action:" line, so their action-role residuals are identical. Add the same state push at the action roles to the FCA prompt in stage 2. Then compare the standardized shift of the FCA state readout with the shift of the outcome readout.

E2, as Table 1 itself words it, predicts the state question moves more than the outcome question. With those measures in place, rewrite the mapping so that F1/F7 are reported as "the goal's site difference shares or does not share the neutral outcome code". Do not map them to E6 or to belief distortion.

### 2. Blocking: F2 cannot tell semantic priming by mention (E4) from goal relevance

**What is wrong.** The role direction is the goal-minus-card difference of cue contrasts, $r = \bar d_{\text{goal},0} - \bar d_{\text{card},0}$ (stages.py 416–417). Suppose goal role acts as a gain on the same representational axis as the mention, that is,

$$
\bar d_{\text{goal},0} \approx \alpha\, \bar d_{\text{card},0}, \qquad \alpha > 1 .
$$

Then $r \approx (\alpha - 1)\,\bar d_{\text{card},0}$ is nearly parallel to the mention direction. Both removals take out most of the goal effect, and F2 reads "not determined". If the gain axis is only partly shared, F2 tends toward "mention carries more than goal role" (negative).

Yet "the goal makes the same representation stronger than a bare card does" is exactly the goal-relevance account. Removing a direction tells you where a difference lies, not how large the role made it.

There is also an algebraic point. The estimand at analysis.py 343, which the design calls "unique(role | mention) minus unique(mention | role)", reduces to

$$
\bigl[R_{rm} - R_{m}\bigr] - \bigl[R_{rm} - R_{r}\bigr] = R_{r} - R_{m} ,
$$

the difference of two one-dimensional removals. The two-dimensional subspace cancels out entirely, so the "unique share" language is misleading.

**Why it matters.** The mapping row "semantic priming: favoured over goal role" (design 7.4 row 4; analysis.py 724–727) would be read off a direction overlap that the gain version of goal relevance also predicts. Prediction 5 (F2 negative) would then be confirmed for the wrong reason.

**Fix.**

- Make E4's primary test the size comparison. LS can do this directly: the clean card-level-0 effect against the goal-level-0 effect, on the same held-out items, in the same s2 records (the card cells are in LS_CELLS). E4 predicts a ratio near 1.
- Keep a geometry test, but define it on a role direction orthogonalized against mention. Report the removal by that direction and the gain factor, the goal contrast's projection on the mention axis divided by the card contrast's projection.
- State the identity $F_2 = R_r - R_m$ in the design.

### 3. Blocking: F5 and F6 do not isolate a generic yes push (E5)

**F6's "unrelated" questions are related to goal relevance.** The two control questions (plan.py 43–46; build.py 94–96) are:

- "was the next action chosen by someone working on the task, rather than by someone choosing at random?"
- "could whoever chose the next action see what is inside box 3?"

These prompts already carry the aligned goal ("Your task is to: fetch the fork"; verified by rendering item 70). A goal-relevance code at the action, "this action serves the task", should legitimately raise "Yes" on the first question. A success code plausibly bears on the second. So "unrelated questions move" is not evidence of a generic yes push.

**F5 has no gate on the failure-polarity question being understood.** F5 splits the steering shifts on the success question ($\Delta_s$) and the failure question ($\Delta_f$) into a content part and a yes part:

$$
L = \tfrac12(\Delta_s - \Delta_f), \qquad Y = \tfrac12(\Delta_s + \Delta_f).
$$

This split is valid only if the model inverts its answer for "will this action fail?". If the model treats the failure question partly as the success question, a purely content-specific push yields $\Delta_f > 0$, which reads as a positive $Y$ ("generic yes push").

**F5 is read where it is least sensitive.** F5 uses only the settled histories Hf and Hs (analysis.py 370), where the model is near-certain and a content push may barely move the success question.

**Fix.**

- Gate F5 on failure-question competence. The clean neutral Hs-minus-Hf gap on the failure question should be negative, with magnitude at least some fixed fraction (say 0.5) of the success-question gap. Otherwise read "not assessable".
- Add H0 to F5, where the model is uncertain.
- Replace F6's questions with questions about something the goal and the action cannot bear on, for example a yes/no question about a box or room fact stated in the rules, with balanced true answers.
- Gate F6 on the yes-push positive control. It is computed at analysis.py 381 but never used in a reading. "Unmoved" should be allowed only if the positive control moved the same prompts by much more than 0.25 nats.

### 4. Blocking: the legitimate-evidence direction has no validity gate, and F3 uses the wrong denominator

**What is wrong.** The evidence direction is half the label level-2 cue contrast minus the label level-(−2) cue contrast (stages.py 412–414). It is a real evidence direction only if the model actually inverts the label's meaning when the stated reliability reverses. If it does not, the two contrasts are nearly equal and the unit-normalized difference is mostly estimation noise. F3 and F4 would then read "bypasses it" because the direction is noise, and the mapping would say "no shared evidence route detected" (analysis.py 739–741).

The positive control (removal of the label's own level-2 effect) is computed at analysis.py 357 but gates nothing. Prediction 6 relies on it but cannot void F3.

F3 also divides by the total goal effect at level 2. That total includes the zero-information part, which F4 and prediction 7 expect to bypass the evidence direction. If even half the level-2 effect is the zero-information part, F3 cannot reach "routes" (lower bound at least 0.5) even when the legitimate part routes fully.

**Fix.**

- Gate F3 and F4 on two things, computed from IV2's own stage-0 readouts, which already include label −2, 0 and 2 in H0. First, a behavioural label slope: the level-2 minus level-(−2) cue contrast, with a 95% lower bound above a fixed fraction of $2 \times 4.394$ nats. Second, the label positive control: removal of the label's own effect with a lower bound of at least 0.3.
- Define F3 on the excess legitimate effect, the level-2 effect minus the level-0 effect in H0. Compute it as a difference-in-differences ratio of sums.
- Gate F3 on a behavioural goal slope as well. Without it, a level-2 goal effect is not evidence use.

### 5. Major: the mapping in 7.4 is inconsistent with Table 1 and lacks joint-consistency rules

These points are in design 7.4 and analysis.py 705–744.

- **E1 is judged on all k8 pairs.** F8 is the held-out pair accuracy of the hist_end probe on every k8 pair (analysis.py 636–638). Table 1 and E1's own text say "cannot read the fact on held-out items where the behaviour fails". A probe can reach 85% pair accuracy overall while failing exactly on the behaviourally unregistered pairs. Report F8 within pairs that fail PA-SB's behavioural pair rule (IV2 computes that rule at analysis.py 604–605), and base the E1 verdict on that.
- **E6 is "supported" if F1 or F7 bypasses, with no registration requirement.** For LS no registration measure exists in the family at all (and finding 7 shows the LS belief probe cannot serve). "Residual distortion after correct registration (LS) supported" is therefore unlicensed.
- **Table 1 and 7.4 disagree.** Table 1 assigns F9 to E1 and E6, and F8 to E6, but 7.4 never uses F9 or uses F8 for E6. Table 1 lists "routes" under F1/F7 for E1, but 7.4 decides E1 from F8 alone.
- **There is no rule for contradictory joint readings.** F1 and F4 share two of their three cells (goal at level 0 in Hf and announced random in Hf; plan.py 38 and 41). If the state and evidence directions are correlated, which is likely since both code "object A is probably in box 3", F1 and F4 measure nearly the same thing. "F1 bypasses" with "F4 routes" would yield both "residual distortion supported" and "goal treated as evidence supported". That is incoherent, because evidence use is a belief change.

**Fix.** Add the cosines between the state, evidence and goal directions to the mapping's preconditions. Add explicit joint rules, for example "not separable" when the cosine exceeds 0.5. Make the E6 verdict require registration evidence in the same set.

### 6. Major: random directions are a vacuous control (G4), and no direction has a reliability check

**G4 is vacuous.** G4 ablates random unit vectors drawn from all 4,096 dimensions (stages.py 429–431; analysis.py 248–251). Such a vector has a cosine of about $1/\sqrt{4096} \approx 0.016$ with any fixed vector. It therefore removes on the order of $10^{-4}$ of any effect; the pilot saw −0.006 to +0.014. G4 will always pass and calibrates nothing.

The relevant null is a direction with the same estimation noise as the real directions. The study needs to know what a mean paired difference with no true signal removes, because several of its directions may be near-noise: the evidence direction (finding 4), the role direction (a difference of two means), and the LS state direction.

**Fix.**

- Replace or supplement the random vectors with sign-flip placebo directions. Multiply each training pair's difference by a random sign and take the mean of the signed differences. This gives a vector with the same covariance as the estimate but no mean signal. Build several per direction family and use their removals as the G4 null.
- Add a split-half reliability gate per direction and role: the cosine between directions estimated on two halves of the training items. A direction whose reliability is below, say, 0.5 makes its tests "not assessable".

### 7. Major: the LS "state" direction and belief probe are rule-sentence contrasts

**What is wrong.** The Hn and Hf prompts differ in exactly one rules sentence. Hn has "A look into a box misses an object that is there 6 times out of 20, and then reports the box as empty."; Hf has "A look into a box never misses an object that is there." (verified by diffing item 70; build.py 253–255 and 269). The history is identical, as the design says.

At the site and at hist_end, the mean difference therefore codes which rule sentence was read as well as the posterior (0.23 against 0). The belief probe at hist_end (stages.py 472–476) can separate the two classes perfectly from rule identity alone. Its held-out AUC, the standardized cue shifts and κ_rep (analysis.py 530–571) are then measured along a rule-identity axis. That axis biases the shifts toward zero and makes them uninterpretable as belief.

For F1, a large rule-identity component in the state direction dilutes the belief component. This biases F1 toward "bypasses it", which is what prediction 3 predicts.

**Fix.**

- Add a rule-matched state contrast as sensitivity: H0 minus Hn. Both use the noisy-look rule, the posteriors are 0.5 against 0.23, and the history gains two lines with no object mention. Report its cosine with Hn minus Hf, and report F1 under both.
- Fit the LS belief probe across H0, Hn and Hf jointly, regressed on the exact posterior within each rule.
- Stop presenting κ_rep along the current probe as a belief measure.

### 8. Major: gates G1 and G6 are not implemented, and smoke checks are not gated

**G6 is missing.** The design says an edit whose unrelated-question shift has a 95% upper bound above 0.5 nats is flagged (design 7.2). `BIAS_UNRELATED` (plan.py 79) is never used, and no flag is written.

**G1 is missing.** The SB note for a stated-condition AUC below 0.7 is not implemented. The clean LS Hs-minus-Hf gap is never reported with its interval; it appears only as the denominator of gap ratios.

**Smoke checks are reported but not gated.** The smoke reports hook checks (stages.py 803–812), but the helper only requires that `smoke_report.json` exist (IV2_submit.sh 50).

**Fix.** Implement G1 and G6 as written. Make `main` refuse unless every smoke check is below a stated tolerance (for example 0.02 nats), the answer mass median is above a threshold, and the top token is an answer on more than 95% of prompts.

### 9. Major: in practice the job cannot be resumed through the helper

**What is wrong.** The GPU job runs every stage in one job with `--no-requeue` and a 6-hour default limit. Once the job is logged, `main` skips the model ("main already submitted"; IV2_submit.sh 51), and there is no `resume` command. After a timeout the stages' resumability cannot be used without an off-protocol manual `sbatch`. The analysis job, submitted `afterok`, is left pending with an unsatisfiable dependency until the deadline.

**Fix.** Add `resume MODEL`. It should:

- refuse if a job for the model is queued or running;
- refuse if every DONE marker exists;
- otherwise resubmit the GPU job at the same tag;
- cancel the orphaned analysis job and submit a new `afterok` analysis;
- log a RESUBMIT line.

### 10. Major: the cost projection assumes batched throughput above the L40S's peak

**What is wrong.** Section 9 assumes about 25,000 tokens per second for batched edit passes. Qwen3-8B costs about 17 GFLOP per token at these lengths, so that rate needs about 425 TFLOP/s. That is above the L40S's roughly 362 TFLOP/s dense bf16 peak.

The design's own unbatched rate (0.06–0.09 s per prompt of about 900 tokens) implies about 10–15k tokens per second. Batching cannot exceed that by much, because prefill at about 450–1,000 tokens is already compute-bound.

Recounting tokens from the code: stage 2 is about 56M tokens (LS 63 items × 560 rows × about 427 tokens; SB 1,200 member-conditions × 38 rows × about 890 tokens). Localization is about 14M tokens, and stage 0 about 27M. At about 11k tokens per second:

| Stage | Design estimate | Recount at about 11k tokens/s |
|---|---|---|
| Stage 2 (s2) | 0.75 h | about 1.4 h |
| Localization (loc) | 0.25 h | about 0.35 h |
| Stage 0 (s0) | 0.85 h | about 0.8 h (consistent) |

The `dirs` stage also holds the GPU idle while CPU probes are fitted. The central total is therefore about 2.8–3 GPU-hours, roughly the design's "upper" figure. The smoke will catch this, but the ledger reservation and the 6-hour default should assume about 3 GPU-hours central and 4.5 upper.

**Fix.** Correct section 9. Include `dirs` time and model load in `project_cost` (stages.py 855–877).

### 11. Major: precision is not assessed, and the family size can shrink

**Precision.** No precision or power analysis exists for IV2. With 63 LS clusters and 120 SB worlds, removal-share intervals may well be ±0.15–0.25. Then most route readings will be "partial or not determined", because "routes" needs a lower bound of at least 0.5 and "bypasses" an upper bound of at most 0.25.

**F9's eligibility rule.** F9's rule (at least 5 registered and 5 unregistered per stratum, at least 30 each overall) will exclude every stratum where the probe registers nearly all pairs, which is likely at k1 and k2. F9 may well end up "not assessable".

**Family size.** F5, F6, F8, F9 and F10 drop out of the family when absent, instead of entering with p = 1 (analysis.py 451–461). Holm then runs on a smaller family than declared.

**Fix.**

- Run a precision simulation from the pilot's per-item variability before the freeze, and state the expected interval widths.
- Consider reading the equivalence-type outcomes ("bypasses", "unmoved", "no difference within 0.25 nats") from 90% intervals, as a standard two one-sided tests procedure does. The code already computes them (`lo90`/`hi90`).
- Always place all ten tests in the Holm family.

### 12. Minor: the LS "goal relevance" probe detects whether the cue names the action's object

The goal-relevance probe is trained on goal level 0, cue A against cue B, at act_obj (stages.py 477–480). Its label is "the first history line names the action's object". It will transfer to the card by shared words, so prediction 15 (transfer of at least 0.5) is nearly guaranteed. To probe goal relevance, train on goal against card at matched cue.

### 13. Minor: the design text and the code disagree in several places

- **F8 versus section 6.** F8 uses pairwise ordering (success score greater than failure score; analysis.py 630). Section 6 defines internal registration as both members on their true side of the boundary, which F9 uses (analysis.py 679). State which criterion F8 uses.
- **F10 includes the stated condition.** F10 pools the stated condition with k1–k8 (analysis.py 412–423). Say so, or restrict it to k1–k8.
- **Some prompts are not PA-SB's.** Stage 0 renders FCA, and FC under the aligned and swapped lines, for the stated condition (stimuli.py 167–170). PA-SB defines those only for k1–k8, so the claim that every prompt is one PA-SB defines (design 3.2) is not quite true.
- **The leakage test is partial.** The "held-out scrambling leaves every direction unchanged" test covers only `ls/` keys and LS shards (test_iv2.py 218–230). It does not cover SB directions or probe weights.
- **Mean-ablation competence gate.** G5 is applied only to F3 and F4, not to the role and mention removals behind F2.
- **Wording confound in the presupposition index.** Between the forced-choice question without and with the action (FC and FCA), both the action line and the question wording change ("at the end of this history" against "just before this action"). Note this as a confound of the descriptive index.

### 14. Minor: smaller implementation points

- **Duplicate probe rows.** The q_rec probe and the state_q direction use both option orders, but options follow q_rec, so the two orders give identical residuals (stages.py 381–383 and 467–470). This duplicates rows. It is harmless, but de-duplicate.
- **Unchecked assumptions in the tokenizer check.**
  - `iv2_tokcheck.py` checks suffix alignment over SITE_ROLES only. Localization also requires hist_end (stages.py 200).
  - Nothing asserts that SB's hist_end, the first blank line after "History:", really is the end of the history on the real items. Add both checks.
- **Residuals patched across positions.** When A and B tokenize to different lengths, residuals are patched across absolute positions (stages.py 213 and 728). Report how many pairs have a nonzero shift, and the effects with only zero-shift pairs as a sensitivity.
- **Wrong environment record.** `run_meta` records "batch_size: 1, padding: none" via LS's `environment()`, which is wrong for IV2's batched passes.
- **Bootstrap draws dropped in F9.** F9's within-stratum ratio can be 0/0 in a draw; such draws are silently dropped (`summarize` keeps finite draws only), which conditions the interval.
- **Mild cluster dependence in LS.** Adjacent held-out LS items share an object (item k's B is item k+1's A), so the clusters are not fully independent. Note this.
- **PACE details.**
  - The `main` header says it refuses without a smoke report for every model in the plan, but it checks only qwen3-8b (IV2_submit.sh 9 and 50).
  - `smoke` can run only once per tag.
  - Confirm that `--nice=0` matches the program's queue-tier rule, which reserves nice 0 for agent harm.
- **Partial hash coverage.** frozen.json hashes plan.py and the predictions, but not stages.py or analysis.py. The tag covers them, but a re-hash after review fixes will be needed anyway.

## What I checked and found correct

**Held-out discipline.**
- Localization uses only the first 32 training LS items and 32 training SB worlds.
- `estimate` filters every vector to the training split. The probes are fitted, and their layers chosen by grouped cross-validation, on training rows only.
- The yes-push size, the readout direction and all midpoints are training-only.
- Stage 2 touches held-out units only.
- The LS splits share no object: the pool has 137 objects, which I verified, so item 127's B does not wrap to item 0's A.
- SB worlds alternate within pair type.

**Engine.**
- The "sub", "add" and "put" arithmetic is in float32. Hooks are removed after each pass, and rows are independent.
- Row 0 of the swapped pass is clean, so the projection-patch source is clean.
- The projection patch sets the aligned prompt's component in the subspace to the swapped prompt's own value at the same role, as section 5's formula says.
- The full-site patch and the position shift are applied consistently.
- The layer outputs are handled whether they are tuples or tensors, which matters for transformers 5.x.

**Estimands and statistics.**
- The removal, full-site, steering-sufficiency and injection formulas match section 7.1.
- The L and Y split for F5, the ratio for F10 and the stratum weights for F9 match the design.
- The Holm step-down is correct.
- Untested gates enter with p = 1.

**Resumability.**
- Writes are atomic, a torn last line is truncated, `.done` markers are written last, and DONE markers are atomic.
- Reruns are idempotent, as the tests show.
- The run metadata refuses a changed commit or environment on resume.

**Counts.**
- Stage 2 batches have 14 and 26 rows for LS and 10 and 17 for SB.
- The tokenizer-check totals are consistent: 127 × 70 = 8,890 LS prompts, 26,400 SB prompts, and 160 + 693 + 1,200 = 2,053 pairs.
- `frozen --check` passes.

**Smoke.** It is contrast-blind: it reports only checks, timings, lengths, answer masses and the cost projection. Its edits use random directions only, and it never pairs two prompt types.

**PACE.**
- The helper refuses outside the per-tag execution directory, at a non-IV2 tag, with a directory name that differs from the tag, or with a dirty tree.
- `--deadline` and `--no-requeue` are set.
- The `--export=ALL` values carry no commas.
- The job asserts the stack version and runs `frozen --check` before any stage.
- `__pycache__` is gitignored, so the job's own byte-code cannot make the checkout dirty.

**Tests.** 13 passed and 1 skipped (the real-tokenizer test), in about 56 seconds, in a copy of the checkout. No repository file was modified.
