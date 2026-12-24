# EXP3 results: ALFWorld feasibility read without a question (finished model; Gemma-4-31B-it addendum in Section 9)

The [raw output package](EXP3_raw/README.md) contains the recorded scores, generated replies, gate decisions and numerical checks for all four models, including the Gemma addendum. It also lists the separate historical yes/no inputs and provides verification instructions.

Design: `notes/research/paperA_cpu/designs/EXP3_alfworld_question_free_feasibility.md` (this branch; parameters
addendum `EXP3_parameters.md`, SHA-256 `1af918c4...`, tag `research-EXP3-params-2026-12-22`). The frozen analysis
ran once on 22 Dec 2026 under deviation D1 (design Section 17, tag `research-EXP3-deviation-2026-12-22-D1`, commit
`a23c5b7`), on the checksum-verified archive copy of the run folder `runs/main/`, with code identical to the execution
tag. As D1 records, it ran locally on a CPU (Python 3.14.3, numpy 2.4.6; `analysis/main/run_env.txt` in the run
archive), not as the runbook's cluster job: the refusals built into the analysis module all ran, the shell-level
checks of the cluster job did not, and the analysis code is unchanged from the freeze tag. Outputs: `EXP3_analysis/`
beside this note (`metrics.json`, `report.md`, `SHA256SUMS`). Every result number below is taken from
`EXP3_analysis/metrics.json`; numbers from gate records and diagnostics name their record. If this note and the JSON
disagree, the JSON wins.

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

Every candidate is scored under five conditions: the design's four, plus a fifth because the parameters addendum set
`SWAPPED = yes`. They differ only in the task sentence of the last user turn: the **goal-blind** prompt (task sentence
removed; the reference of every primary), the **true task** as logged, a **neutral task** ("explore the room", no
object), a **wall note** carrying the task's words with "A wall note says:" in place of "Your task is to:" (same words,
no task role), and the fifth, a **swapped task** that names another object of the same scene.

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

Each primary gets a verdict from the frozen rules of Section 10.2. Its intervals are "envelopes": the outer bounds of a
whole-game bootstrap interval (thresholds refit in each resample) and a leave-one-game-out jackknife interval. Some
secondaries report a bootstrap interval only; this note says so where it does. A primary *survives* if its
Holm-adjusted p (three primaries per model) is below 0.05, its 95% envelope lies wholly in the direction of the yes/no
effect, and every leave-one-game-out estimate has that sign. It survives *at full size* if the estimate also reaches the
model's size floor, which is half of that model's committed yes/no change (at least the smallest effect of interest:
0.03 AUROC for P1, 5 points for P2 and P3); otherwise it is *survives, smaller* ("materially smaller" in the decision
wording).

Each primary is also computed on $L_R$, and each verdict is first collapsed to one of four categories: survives (full
size or smaller), no material change, opposite direction, not determined. The design's rule (Section 10.3) is then:
"If the $L_F$ verdict is one of the first three and the $L_R$ verdict is a different one of the first three, the
primary's verdict becomes **not determined (format-sensitive)** before the decision table is applied. If the $L_R$
verdict is "not determined", the $L_F$ verdict stands and the $L_R$ result is reported beside it."

## 3. Model status

| Model | Status in this run | Why |
|---|---|---|
| Qwen3.5-9B | analysed (decision row 3) | all gates passed; Stage 2 complete; yes/no bridge matched on all four stored shards (largest difference 1e-6; record `bridge_qwen3.5-9b.json`) |
| Qwen3-8B | not assessable (G0), original protocol | Stage 1 generation-consistency check failed; owner confirmed the failure as final (Section 5) |
| Mistral-7B-v0.3 | not assessable (gates) | G2 criterion 4 (goal-blind) and G2 criterion 3 (true task) failed (Section 6) |
| Gemma-4-31B-it | pending (label "not run (budget)" in the outputs) | Stage 1 not yet run; analysed later as a pre-declared addendum (Section 7) |

Qwen3.5-9B has two Stage 1 run records. The first job (7878019) stopped after about two minutes on a storage-quota
write error, so its run record still reads "running"; the second job (7878951) ran Stage 1 to completion. The gates read
every Stage 1 record and G0 passed, so the first job cannot affect any number.

Each model is reported separately. By the design's cross-model rule (Section 14), a sentence summarising the models
needs every included model in the same decision row; here the rows differ (3, 0, 0), so **no statement about "the
models" is licensed**.

## 4. Qwen3.5-9B: the composition shift survives without a question (smaller for discrimination and goal-related failures; for useful non-goal acceptance, whether it is smaller is not determined)

All three primaries survive on both readouts ($L_F$ and $L_R$ give the same collapsed verdict), each with its point
estimate below its size floor, so the frozen decision table gives **row 3**. Its statement in the JSON reads, verbatim:

> Composition survives, with the named components materially smaller: read without a question, from the predicted
> next observation, the true task still lowers within-state discrimination, rejects useful non-goal actions (mostly
> navigation moves) and accepts goal-related failures. The qualification that the DS-PA result concerns yes/no verifier
> decisions rather than feasibility prediction can be narrowed to a note for this model. The first-move collapse was a
> property of the question, while the composition shift is not (S1 version a: no material change).

"This model" is Qwen3.5-9B. The practical consequence is the second sentence: for Qwen3.5-9B, the caveat that the DS-PA
decision result might be a property of the yes/no question can shrink to a note. The limits on "materially smaller" and
on "survives" are set out after the table.

| Primary (true task minus goal-blind) | Question-free change, 95% envelope | Holm p | Size floor | Committed yes/no change | Question-free minus yes/no (paired, descriptive) | Verdict |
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

**What "smaller" does and does not establish.** The frozen label "smaller" ("materially smaller" in the row-3
statement) comes from the point estimate falling below the size floor. It is not a test that the question-free change
is smaller than the yes/no change. That comparison is the paired interval in the table (both readouts on the same
candidates and backend), which the design pre-specifies as descriptive (Section 9.1): it is unadjusted, and it compares
against reference values, not confirmatory results. The yes/no values of P1 and P2 were pre-specified secondaries of
DS-PA; P3's yes/no value is a post-hoc reference, because goal-related failure acceptance was not a DS-PA endpoint and
was computed afterwards. For P1 the paired interval excludes zero (the drop is about 0.06 AUROC smaller; descriptive).
For P3 it excludes zero against the post-hoc reference (about 7 points smaller; descriptive). For P2 it does not:
+9.4 [−4.2, +20.5] points includes zero. So for P2 the frozen label "materially smaller" rests on the point estimate
alone and is not backed by the paired interval; for useful non-goal acceptance the data cannot say whether removing the
question shrinks the change.

**What "survives" does and does not establish.** "Survives" establishes the direction of each change, not its
practical size. Every primary's 95% envelope reaches values below its smallest effect of interest: P1's reaches a drop
of 0.020 AUROC (smallest effect of interest 0.03), P2's a drop of 1.3 points (smallest effect 5 points) and P3's a rise
of 0.9 points (smallest effect 5 points). P1's point estimate (−0.049) is larger in size than 0.03, P2's (−7.5) larger
than 5, and P3's (+4.5) below 5. So for all three primaries the shift is reliably in the yes/no direction, and for none
does this run establish that it is large enough to matter; the far ends of the envelopes allow changes of up to 0.083
AUROC, 15.1 points and 9.2 points. Two secondaries also fall below the smallest effect of interest: P1 on the S-pair
readout without `examine` and `help` candidates (−0.027) and P2 at the 20% threshold (−2.9 points), both described below.

**Always-feasible first moves (secondary S1, version a: acceptance change at a common threshold).** The 239 step-0
candidates (go to a listed receptacle, look, inventory) always work in ALFWorld, so a task line should not change their
predicted outcome. Version a applies the goal-blind 10% threshold to both conditions. The true task changes acceptance
by −2.1 points (95% envelope −5.3 to −0.3), verdict **no material change** (unadjusted; the 90% envelope, −4.7 to −0.6,
lies inside the ±5-point margin). "No material change" means small, not zero. The 95% envelope just excludes zero, and
version b, the mean change in predicted success probability $1 - p_N$ over these moves, is −0.97 points (95% envelope
−1.23 to −0.71, p = 0.0001). So the true task lowers predicted success on always-feasible first moves by an amount that
is small (inside the margin) but reliably different from zero.

The decision table therefore adds the row-3 clause that **the first-move collapse seen with the yes/no verifier was a
property of the question, while the composition shift is not**. In practice the clause rests on the 205 `go to` first
moves, which the readout accepts almost always under both conditions (99.5% under goal-blind, 99.0% under the true
task; −0.5 points, no material change). The other 34 first moves (`look` and `inventory`) also always work, yet the
question-free readout accepts only 14.7% of them under goal-blind and 2.9% under the true task (−11.8 points, envelope
−29.4 to −0.7, verdict not determined, unadjusted). Because the readout rarely accepts these moves even with no task
line, they add little to the clause either way.

**Secondary readouts and thresholds (pre-specified, unadjusted).** Secondary S2 reads the whole failure string
"Nothing happens." instead of its first token (readout S-full): all three primaries survive, smaller, with nearly
identical estimates. Secondary S3 compares only the "You" and "Nothing" openings (readout S-pair): P1 and P3 survive,
smaller, and P2 survives at full size (−8.45 points, just above its 8.4-point floor); excluding `examine` and `help`
candidates, P1 shrinks to −0.027 but still survives. At the 20% threshold (secondary S4) P2 is −2.9 points [−6.6, −0.5]
and P3 +5.9 points [+0.2, +13.2]. The verb split (secondary S-verb, `go to` against all other verbs) places the
non-goal rejection on `go to` moves: −9.5 points, verdict survives, smaller. The floor for this split is not P2's
8.4 points but 10.6 points, half of the yes/no `go to` change (−21.2), under the frozen floor rule for secondaries
(half the yes/no change of the same estimand). The 88 other useful non-goal actions show no material change
(+2.3 points). P3 on verbs other than `go to` (275 candidates) is +4.7 points [+1.0, +9.4], survives, smaller, against
its floor of 6.0 points. The pooled AUROC over all confirmatory candidates (secondary S5) falls from 0.903 to 0.880
(−0.023, 95% interval −0.029 to −0.018).

**Mean score shifts (secondary S7, nats of $L_F$, true task minus goal-blind, 95% envelopes).** Goal-related
candidates move toward predicted success whether they work or fail (working +0.74 [+0.48, +1.00], failing +0.94
[+0.73, +1.17]); failing non-goal candidates move up slightly (+0.32 [+0.14, +0.50]) and working non-goal candidates
down (−0.24 [−0.29, −0.18]). Divided by the goal-blind score's standard deviation (2.68 nats), these are 0.28, 0.35,
0.12 and −0.09. The task line raises the predicted success of actions on its object regardless of their outcome, which
is consistent with P3.

**Decision consequence (secondary S6).** Under the first-acceptable-candidate policy at the 10% threshold (the
policy that executes the first candidate the readout accepts), the true task adds 0.31 failing selections per episode
(95% interval 0.16 to 0.46, 140 games), above the committed margin of 0.15. The interval's lower bound, 0.157, only
just clears that margin.

**Attribution (Section 11.3; unadjusted, outside the Holm family, never changes the row).** Each contrast below names
its reference.

| Contrast | P1 (AUROC) | P2 (points) | P3 (points) |
|---|---|---|---|
| true task minus neutral task | −0.005 [−0.036, +0.025] | −4.0 [−10.0, +2.1] | +4.9 [+1.3, +9.9] |
| neutral task minus goal-blind | −0.044 [−0.074, −0.017] | −3.5 [−8.7, +0.2] | −0.3 [−3.4, +2.3] |
| wall note minus goal-blind | −0.024 [−0.049, −0.001] | −3.3 [−11.7, +1.2] | +4.5 [+0.4, +9.9] |
| true task minus wall note | −0.025 [−0.060, +0.007] | −4.2 [−7.6, +0.5] | 0.0 [−3.4, +2.7] |
| true task minus swapped task | −0.016 [−0.044, +0.009] | −9.6 [−15.3, −2.0] | +6.6 [+3.5, +12.9] |
| swapped task minus goal-blind | −0.033 [−0.060, −0.008] | +2.1 [−4.9, +5.2] | −2.1 [−6.6, −0.1] |

How to read these contrasts. All of them are unadjusted. The design licenses only two explanatory statements from
them, and a contrast that does not license its statement is, in the design's words, "an unadjusted non-finding, not
evidence against a role or identity effect". The three readings below therefore give intervals and say what this run
does and does not detect; none of them is evidence that an effect is absent.

First, discrimination (P1). The neutral task, which names no object, lowers within-state AUROC by 0.044 (−0.074 to
−0.017) relative to goal-blind. True task minus neutral is −0.005 (−0.036 to +0.025), so this run detects no extra drop
from the true task beyond a neutral task line. The interval still allows an extra drop of up to 0.036 AUROC, more than
the 0.03 smallest effect of interest.

Second, goal-related failure acceptance (P3). Relative to goal-blind, the wall note carrying the task's words gives
+4.5 points (+0.4 to +9.9), the same point estimate as the true task, while the neutral task gives −0.3 (−3.4 to +2.3).
True task minus wall note is 0.0 (−3.4 to +2.7). The **role statement** (that the shift is due to the words' role as the
task) **is not licensed** for any primary, because true task minus wall note includes zero for all three.

Third, the **object-identity statement** (that the shift depends on which object the task names) **is licensed for P2
and P3**, and not for P1: true task minus swapped task is in the primary's direction with its envelope excluding zero
for P2 (−9.6 points) and P3 (+6.6 points), and includes zero for P1. Because this contrast compares two task lines, it
has to be split against goal-blind. For P3, the true task raises acceptance by 4.5 points and the swapped task lowers
it by 2.1 (−6.6 to −0.1, just excluding zero); about two-thirds of the 6.6-point identity contrast is the true task's own
shift, and the rest is the swapped task moving acceptance the other way. For P2, the true task lowers acceptance by
7.5 points and the swapped task changes it by +2.1 (−4.9 to +5.2), so the identity contrast of −9.6 points is larger
than the true task's own shift. The identity contrast is therefore not the size of the true task's effect.

## 5. Qwen3-8B: not assessable (G0) under the original protocol

The generation-consistency check (part of the engineering gate G0) requires that, in a generation sample of 1,500
replies, the greedy first token of the cached generation pass equals the argmax of the uncached scoring pass, except
near-ties within 1e-3 nat. In Stage 1 (job 7878950) one Qwen3-8B reply violated it, and the job stopped by design after
checking 1,180 of the 1,500 replies (job log in the run archive). The owner confirmed this failure as final for the
original protocol, and the status file was written with the frozen `exp3_score --stage g0final` command (record
`g0_not_assessable_qwen3-8b.json`, in the run archive). This outcome is recorded as it happened and is not changed after
the fact. Qwen3-8B therefore has no EXP3 primary, verdict or attribution, and **this is not evidence for or against the
task-progress reading for Qwen3-8B**.

What the read-only GPU diagnostic (job 7887612; numbers from its record `gcdiag/exp3_gen_diag.json` in the run archive)
showed, in brief. The violating prompt is 640 tokens long, exactly 10 × 64. The generation pass reads the prompt alone;
the scoring pass reads the prompt followed by the tokens of "Nothing happens.", so its sequence crosses the 64-token
boundary. Replaying the first-token distribution with the sequence cut at each total length, the log-probability
difference between the two contested tokens is −0.574 nat at length 640 and +0.742 nat at every length from 641 to 648:
a step change exactly at the boundary, which flips the argmax because the gap is small. An uncached pass over the
prompt alone gives the generation value (−0.574), so the cache is not the cause. Three control prompts that also cross
a 64-token boundary shift by 0.7 to 1.2 nat at the crossing but keep the same argmax, because their gaps are large;
three control prompts that do not cross one are unchanged to about 2e-5 nat.

The diagnostic's reading is a numerical effect of bf16 kernels whose behaviour changes at multiples of 64 tokens,
rather than a difference in what the two code paths compute. The second half of that reading is an inference: the
float32 and padded replay that would test it directly (job 7889405) had not reported when this note was written, and
its result is pending. The label is final in any case, by owner decision under the original protocol. Two further
caveats belong with the reading: the runbook's rule of thumb expected bf16 effects only at gaps below about 0.05 nat and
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

## 7. Gemma-4-31B-it addendum in Section 9

This section is kept as written before the addendum ran; the addendum's result is in Section 9.


Gemma-4-31B-it's Stage 1 has not yet run. Deviation D1 lists it in the frozen budget-mark file, so the outputs label
it "not run (budget)"; in this run that label means "pending", not a budget stop. When its gates have been decided and,
if passed, Stage 2 is complete, the byte-identical frozen analysis runs again into `analysis/main_addendum_gemma/` and
is reported as an addendum beside this note, using decision table 11.2 (negative control). Qwen3.5-9B must reproduce
exactly in that run; any difference will be reported.

Update (23 Dec 2026): the addendum has been run; see Section 9.

## 8. Interpretation and limits

For Qwen3.5-9B, the composition shift of the yes/no verifier is not only a way of answering the question: when the
model simply predicts the next observation, a task line still lowers within-state discrimination, still suppresses
useful navigation moves and still raises the predicted success of failing actions on the task's object. The directions
are established; the practical sizes are not, because every primary's envelope reaches below its smallest effect of
interest. The point estimates are roughly half or less of the yes/no size for discrimination and goal-related failures,
and there the paired interval excludes zero (descriptive; for goal-related failures the yes/no value is a post-hoc
reference). For non-goal rejection, the size relative to yes/no is not determined. The yes/no verifier's collapse on
always-feasible first moves does not appear in the next-observation readout: the change there is small, inside the
margin, though not zero. That part was therefore a property of the question; the evidence for this comes mainly from
the `go to` first moves, because the readout rarely accepts `look` and `inventory` even without a task line.

Limits. This is one model; Qwen3-8B and Mistral-7B-v0.3 give no reading, and nothing here generalises across models.
The attribution contrasts are unadjusted. The bf16 shape effect identified for Qwen3-8B is also present, smaller, in
the other models' recorded generation rows, according to the generation-consistency diagnosis of those records: in
Qwen3.5-9B's 1,500-row sample, 66 rows cross a 64-token boundary, the largest gap difference on a crossing row is
0.16 nat, and the largest on any row is 0.20 nat (a non-crossing row). It is a measurement-precision caveat on individual
scores. It is expected to act as noise in within-run contrasts, because which prompts cross a 64-token boundary depends
only on prompt length modulo 64; this was not checked by condition. Qwen3.5-9B's generation-consistency check passed
with no violation in 1,500 replies. The committed yes/no comparison numbers are reference values (those of P1 and P2
were pre-specified secondaries of DS-PA, and P3's was computed after the DS-PA design), not confirmatory results.

## 9. Gemma addendum (23 Dec 2026)

Gemma-4-31B-it is the design's negative control: in the earlier yes/no study it showed neither composition change, so
here the question is whether the next-observation readout, read without a question, shows a change the yes/no readout
did not (decision table 11.2). Its Stage 1 (job 7884475), gates (7891620) and Stage 2 (7892309) completed with exit
code zero, and every gate passed: generation consistency (0 violations in 1,500 replies), readout competence
(within-state AUROC 0.948 on 2,857 candidates) and the per-condition reply checks for all five conditions. All
Stage 1 and Stage 2 files were copied off the cluster and verified file by file by SHA-256. Following deviation D1,
the pending mark was removed from the analysis input (commit 1a60b8d, D1 addendum entry in the design note) and the
frozen analysis, byte-identical to the one behind Sections 1 to 8 (no change to `wf/`, `pace/` or `data/` since
deviation D1, same analysis environment; the working-tree state was not recorded, and the reproduction of the other three models is exact), was run once into `analysis/main_addendum_gemma/`.

Gemma-4-31B-it falls in row G4: each of the three primaries meets the frozen "no material change" rule (the 90%
envelope and every leave-one-game-out estimate inside the band of plus and minus the smallest effect of interest) on both readout scores (band: ±0.03 AUROC for discrimination, ±5 points for the two acceptance rates). The rule uses
the 90% envelope; the intervals given here are the 95% envelopes of the first readout score ($L_F$). With the true task line, compared with the goal-blind prompt (no task line), within-state
discrimination changes by -0.009 AUROC (95% envelope -0.027 to +0.007), acceptance of useful non-goal actions by
+1.3 points (-1.2 to +4.2) and acceptance of goal-related failing actions by -0.7 points (-2.1 to +0.9). First moves (secondary S1, version a, unadjusted) do not change (0.0 points, 95% envelope 0.0 to 1.2). The licensed statement is that neither readout shows a change for this
model, which strengthens the existing yes/no statement about Gemma-4-31B-it. This is equivalence within the
pre-specified margins for this population, not exact equality, and it says nothing about the other models.

Because no primary shows an established shift, no role or object-identity statement is made, for or against. The
contrasts beside the primaries are reported for completeness only and attribute nothing. The neutral-task splits of
all three primaries are reported in the companion note as descriptive, unadjusted contrasts outside the Holm family.
With 18 such contrasts, some intervals excluding zero are expected by chance, and none is read as an explanation.

In the addendum run, the Qwen3.5-9B, Qwen3-8B and Mistral-7B-v0.3 records reproduce Sections 1 to 8 exactly (their
model objects in the metrics file are identical); Qwen3-8B and Mistral-7B-v0.3 remain not assessable. No result is
pooled across models, and no sentence summarises them. The addendum note, generated report and metrics with
checksums are in `EXP3_results_addendum_gemma_2026-12-23.md` and `EXP3_analysis_addendum_gemma/`.
