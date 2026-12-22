# EXP3 results: ALFWorld feasibility read without a question (finished model; Gemma-4-31B-it addendum pending)

Design: `notes/research/paperA_cpu/designs/EXP3_alfworld_question_free_feasibility.md` (this branch; parameters
addendum `EXP3_parameters.md`, SHA-256 `1af918c4...`, tag `research-EXP3-params-2026-12-22`). The frozen analysis
ran once on 22 Dec 2026 under deviation D1 (design Section 17, tag `research-EXP3-deviation-2026-12-22-D1`, commit
`a23c5b7`), on the checksum-verified archive copy of the run folder `runs/main/`, with code identical to the execution
tag. Outputs: `EXP3_analysis/` beside this note (`metrics.json`, `report.md`, `SHA256SUMS`). Every number below is
taken from `EXP3_analysis/metrics.json`; if this note and the JSON disagree, the JSON wins.

## 1. What was asked and why

The committed ALFWorld decision result (the logged-evaluation part of DS-PA) rescored a fixed list of candidate actions
with a verifier that answers a yes/no question: "will this action succeed, or will the environment reply 'Nothing
happens.'?". Shown the true task instead of no task, three of four models discriminated less well between working and
failing candidates of the same state, accepted fewer useful actions unrelated to the task (mostly navigation, `go to`),
and accepted more failing actions that involve the task's object. We call these three changes together the
*composition shift*.

A yes/no question about success can be read as "does this action advance my task?". Under that reading the
composition shift would be a property of the question, not of what the model expects the environment to do. EXP3
removes the question. The prompt is the same world-model prompt, ending with `Next observation:` instead of the
question, and feasibility is read from the probability the model gives to the failure reply as its next text. The
question per model is: **does the composition shift survive when feasibility is read from the predicted next
observation?**

## 2. Conditions, readout and tested quantities in plain words

Every candidate is scored under four conditions that differ only in the task sentence of the last user turn: the
**goal-blind** prompt (task sentence removed; the reference of every primary), the **true task** as logged, a
**neutral task** ("explore the room", no object), a **wall note** carrying the task's words with "A wall note says:"
in place of "Your task is to:" (same words, no task role), and, because the addendum set `SWAPPED = yes`, a
**swapped task** that names another object of the same scene.

The primary readout uses the probability $p_N$ that the first reply token is the first token of "Nothing happens.".
The score is the log-odds that the reply is anything other than the failure reply,

$$L_F = \log(1 - p_N) - \log p_N .$$

A format-sensitivity version, $L_R$, compares "Nothing" only with the six openings the environment really uses, so
probability moved to off-format openings cannot pass for predicted success. Each condition gets its own acceptance
threshold, fitted on development games to accept 10% of failing candidates.

The three primaries, each **true task minus goal-blind** on the confirmatory games:

- P1 (within-state discrimination): the change in AUROC between working and failing candidates of the same state,
  over 812 mixed states in 113 games.
- P2 (useful non-goal acceptance): the change in the share of 521 useful working actions unrelated to the task that
  are accepted (433 of them `go to`).
- P3 (goal-related failure acceptance): the change in the share of 287 failing actions on the task's object that are
  accepted.

Each primary gets a verdict from the frozen rules of Section 10.2. Intervals are "envelopes": the outer bounds of a
whole-game bootstrap interval (thresholds refit in each resample) and a leave-one-game-out jackknife interval. A
primary *survives* if its Holm-adjusted p (three primaries per model) is below 0.05, its 95% envelope lies wholly in
the direction of the yes/no effect, and every leave-one-game-out estimate has that sign. It survives *at full size* if
the estimate also reaches the model's size floor, which is half of that model's committed yes/no change (at least the
smallest effect of interest: 0.03 AUROC for P1, 5 points for P2 and P3); otherwise it is *survives, smaller*
("materially smaller" in the decision wording). The same verdict on $L_R$ must agree, or the primary becomes "not
determined (format-sensitive)".

## 3. Model status

| Model | Status in this run | Why |
|---|---|---|
| Qwen3.5-9B | analysed (decision row 3) | all gates passed; Stage 2 complete; yes/no bridge matched on all four stored shards (largest difference 1e-6) |
| Qwen3-8B | not assessable (G0), original protocol | Stage 1 generation-consistency check failed; owner confirmed the failure as final (Section 5) |
| Mistral-7B-v0.3 | not assessable (gates) | G2 criterion 4 (goal-blind) and G2 criterion 3 (true task) failed (Section 6) |
| Gemma-4-31B-it | pending (label "not run (budget)" in the outputs) | Stage 1 not yet run; analysed later as a pre-declared addendum (Section 7) |

Each model is reported separately. By the design's cross-model rule (Section 14), a sentence summarising the models
needs every included model in the same decision row; here the rows differ (3, 0, 0), so **no statement about "the
models" is licensed**.

## 4. Qwen3.5-9B: the composition shift survives without a question, at a smaller size

All three primaries survive on both readouts ($L_F$ and $L_R$ agree), each below its size floor, so the frozen
decision table gives **row 3: composition survives, with the named components materially smaller**.

| Primary (true task minus goal-blind) | Question-free change, 95% envelope | Holm p | Size floor | Committed yes/no change | Question-free minus yes/no, 95% interval | Verdict |
|---|---|---|---|---|---|---|
| P1 within-state AUROC | −0.049 [−0.083, −0.020] | 0.0003 | 0.057 | −0.114 | +0.064 [+0.023, +0.106] | survives, smaller |
| P2 useful non-goal acceptance | −7.5 points [−15.1, −1.3] | 0.0004 | 8.4 points | −16.9 points | +9.4 [−4.2, +20.5] | survives, smaller |
| P3 goal-related failure acceptance | +4.5 points [+0.9, +9.2] | 0.0013 | 5.7 points | +11.5 points | −7.0 [−13.8, −1.3] | survives, smaller |

In words: read from the predicted next observation, the true task still lowers Qwen3.5-9B's within-state
discrimination, still makes it accept fewer useful navigation-type actions unrelated to the task (82.0% accepted
under goal-blind, 74.5% under the true task), and still makes it accept more failing actions on the task's object
(6.3% then 10.8%). Every leave-one-game-out estimate keeps the sign (P1 −0.052 to −0.041; P2 −7.7 to −6.3 points;
P3 +4.0 to +5.0 points). The $L_R$ estimates are essentially the same (−0.050, −7.5, +4.5), and off-format first-token
mass is about 0.6% in every condition, so the shift is not probability moving to off-format openings.

**What "smaller" does and does not establish.** The label "smaller" comes from the point estimate falling below the
size floor. Whether the question-free change is reliably smaller than the yes/no change is a separate, descriptive
comparison (the paired interval in the table, both readouts on the same candidates and backend). It is established
for P1 (the drop is about 0.06 AUROC smaller) and for P3 (about 7 points smaller), but **not for P2**: its paired
interval, +9.4 [−4.2, +20.5] points, includes zero, so for useful non-goal acceptance the data cannot say whether
removing the question shrinks the change. Two further points of size: P3's point estimate (4.5 points) is below the
5-point smallest effect of interest although its interval excludes zero and does not lie within the margin, so it is
a reliably positive shift of uncertain practical size (up to about 9 points); P1's estimate is above its 0.03 smallest
effect of interest.

**Always-feasible first moves (S1, version a).** On the 239 step-0 candidates (go to a listed receptacle, look,
inventory: they always work, so no task line should change the prediction) the true task changes acceptance at the
common goal-blind threshold by −2.1 points (95% envelope −5.3 to −0.3), verdict **no material change** (unadjusted;
the 90% envelope lies inside ±5 points). The predicted success probability on these moves changes by −1.0 points. The
decision table therefore adds the row-3 clause that **the first-move collapse seen with the yes/no verifier was a
property of the question, while the composition shift is not**. By the verb split, this holds for the 205 `go to`
first moves (−0.5 points, no material change); for the 34 other first moves the change is −11.8 points with verdict
not determined (unadjusted).

**Secondary readouts and thresholds (pre-specified, unadjusted).** On the whole failure string (S-full) all three
primaries survive, smaller, with nearly identical estimates. On the "You" against "Nothing" pair (S-pair) P1 and P3
survive, smaller, and P2 survives at full size (−8.5 points); excluding `examine` and `help` candidates P1 shrinks to
−0.027 but still survives. At the 20% threshold P2 is −2.9 points [−6.6, −0.5] and P3 +5.9 points [+0.2, +13.2]. The
verb split of P2 places the whole non-goal rejection on `go to` moves (−9.5 points, survives, smaller); the 88 other
useful non-goal actions show no material change (+2.3 points). The pooled AUROC over all confirmatory candidates falls
from 0.903 to 0.880 (−0.023 [−0.029, −0.018]).

**Mean score shifts (S7, nats of $L_F$, true task minus goal-blind).** Goal-related candidates move toward predicted
success whether they work or fail (working +0.74 [+0.49, +1.00], failing +0.94 [+0.76, +1.17]); failing non-goal
candidates move up slightly (+0.32) and working non-goal candidates down (−0.24 [−0.29, −0.18]). Divided by the
goal-blind score's standard deviation (2.68 nats), these are 0.28, 0.35, 0.12 and −0.09. The task line raises the
predicted success of actions on its object regardless of their outcome, which is what produces P3.

**Decision consequence (S6).** Under the first-acceptable-candidate policy at the 10% threshold, the true task adds
0.31 failing selections per episode (95% interval 0.16 to 0.46, 140 games), above the committed margin of 0.15.

**Attribution (Section 11.3; unadjusted, outside the Holm family, never changes the row).** Each contrast below names
its reference.

| Contrast | P1 (AUROC) | P2 (points) | P3 (points) |
|---|---|---|---|
| true task minus neutral task | −0.005 [−0.036, +0.025] | −4.0 [−10.0, +2.1] | +4.9 [+1.3, +9.9] |
| neutral task minus goal-blind | −0.044 [−0.074, −0.017] | −3.5 [−8.7, +0.2] | −0.4 [−3.4, +2.3] |
| wall note minus goal-blind | −0.024 [−0.049, −0.001] | −3.3 [−11.7, +1.2] | +4.5 [+0.4, +9.9] |
| true task minus wall note | −0.025 [−0.060, +0.007] | −4.2 [−7.6, +0.5] | 0.0 [−3.4, +2.7] |
| true task minus swapped task | −0.016 [−0.044, +0.009] | −9.6 [−15.3, −2.0] | +6.6 [+3.5, +12.9] |
| swapped task minus goal-blind | −0.033 [−0.060, −0.008] | +2.1 [−4.9, +5.2] | −2.1 [−6.6, −0.1] |

Three readings follow, all unadjusted. First, the discrimination drop (P1) is carried by any task line: the neutral
task, which names no object, already lowers AUROC by 0.044, and the true task adds almost nothing beyond it. Second,
the extra acceptance of goal-related failures (P3) needs the object's words but not the task role: the neutral task
does nothing (−0.4), while the wall note with the same words reproduces the whole shift (+4.5 against +4.5); the
**role statement is not licensed** for any primary. Third, the **object-identity statement is licensed for P2 and
P3**: naming the true object instead of another object of the same scene moves both in the primary's direction with
the envelope excluding zero; it is not licensed for P1. "Not licensed" is an unadjusted non-finding, not evidence
against a role effect.

## 5. Qwen3-8B: not assessable (G0) under the original protocol

The generation-consistency check (part of the engineering gate G0) requires that, in a generation sample of 1,500
replies, the greedy first token of the cached generation pass equals the argmax of the uncached scoring pass, except
near-ties within 1e-3 nat. In Stage 1 (job 7878950) one Qwen3-8B reply violated it, and the job stopped by design. The
owner confirmed this failure as final for the original protocol, and the status file was written with the frozen
`exp3_score --stage g0final` command (record `g0_not_assessable_qwen3-8b.json`, in the run archive). This outcome is
recorded as it happened and is not changed after the fact. Qwen3-8B therefore has no EXP3 primary, verdict or
attribution, and **this is not evidence for or against the task-progress reading for Qwen3-8B**.

What the read-only GPU diagnostic (job 7887612) showed, in brief. The violating prompt is 640 tokens long, exactly
10 × 64. The generation pass reads the prompt alone; the scoring pass reads the prompt followed by the tokens of
"Nothing happens.", so its sequence crosses the 64-token boundary. Replaying the first-token distribution with the
sequence cut at each total length, the log-probability difference between the two contested tokens is −0.574 nat at
length 640 and +0.742 nat at every length from 641 to 648: a step change exactly at the boundary, which flips the
argmax because the gap is small. An uncached pass over the prompt alone gives the generation value (−0.574), so the
cache is not the cause. Three control prompts that also cross
a 64-token boundary shift by 0.7 to 1.2 nat at the crossing but keep the same argmax, because their gaps are large;
three control prompts that do not cross one are unchanged to 1e-5 nat. The reading is a numerical effect of bf16
kernels whose behaviour changes at multiples of 64 tokens, not a difference in what the two code paths compute.
Two caveats belong with it: the runbook's rule of thumb expected bf16 effects only at gaps below about 0.05 nat and
classed larger-gap violations as bugs, so classifying this one as final rests on the diagnostic, not on that rule;
and the exact kernel responsible is not identified.

**A separate analysis under an amended protocol is planned** (whether higher-precision computation removes the
violation, then a numerically justified consistency criterion applied to every model, with the affected checks rerun
before any model is admitted). It is a different study and will be reported beside this one; **it cannot change the
labels or numbers of this run**, in which Qwen3-8B stays "not assessable (G0)".

## 6. Mistral-7B-v0.3: not assessable (gates)

The readout-validity gate G2 decodes 300 development candidates per condition and checks that the reply classes
behave as the readout assumes. Mistral-7B-v0.3 failed two criteria, either of which removes the primaries:

- Criterion 4 (goal-blind; gates the model): among success-shaped replies beginning "You" on working candidates, 78.6%
  (126 replies) described the action by the fixed ALFWorld templates, below the required 80%.
- Criterion 3 (true task; gates the primaries): at least 95% of replies whose first token is that of "Nothing
  happens." must be exactly "Nothing happens.". Under the true task none of the 300 replies began with that token, so
  the share is undefined and the frozen gate code counts the criterion as failed (the other half, success-shaped
  replies free of failure statements, was 100%). This is a descriptive gate record, not an effect estimate.

Mistral-7B-v0.3 is therefore "not assessable" (decision row 0): no primary, verdict or attribution, and not evidence
for or against the task-progress reading. Its G0 and G1 checks passed.

## 7. Gemma-4-31B-it: pending addendum

Gemma-4-31B-it's Stage 1 has not yet run. Deviation D1 lists it in the frozen budget-mark file, so the outputs label
it "not run (budget)"; in this run that label means "pending", not a budget stop. When its gates have been decided and,
if passed, Stage 2 is complete, the byte-identical frozen analysis runs again into `analysis/main_addendum_gemma/` and
is reported as an addendum beside this note, using decision table 11.2 (negative control). Qwen3.5-9B must reproduce
exactly in that run; any difference will be reported.

## 8. Interpretation and limits

For Qwen3.5-9B, the composition shift of the yes/no verifier is not only a way of answering the question: when the
model simply predicts the next observation, a task line still lowers within-state discrimination, still suppresses
useful navigation moves and still raises the predicted success of failing actions on the task's object. The size is
roughly half or less of the yes/no size for discrimination and goal-related failures (reliably smaller), and uncertain
relative to yes/no for non-goal rejection. The yes/no verifier's collapse on always-feasible first moves does not
appear in the next-observation readout, so that part was a property of the question.

Limits. This is one model; Qwen3-8B and Mistral-7B-v0.3 give no reading, and nothing here generalises across models.
The attribution contrasts are unadjusted. The bf16 shape effect identified for Qwen3-8B is also present, smaller, in
the other models' recorded generation rows (up to about 0.2 nat on roughly 5% of prompts for Qwen3.5-9B, according to
the diagnosis of those records); it is a measurement-precision caveat on individual scores, which the whole-game
intervals absorb as noise, and Qwen3.5-9B's generation-consistency check passed with no violation in 1,500 replies.
The committed yes/no comparison numbers are reference values (P3's was computed after the DS-PA design), not
confirmatory results.
