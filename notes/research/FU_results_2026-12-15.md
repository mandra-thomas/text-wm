# FU results (2026-12-15): three mechanism follow-ups on the goal effect

**Study.** FU, three follow-ups frozen together: FU-SBM (mechanism arms on PA-SB's TextWorld items), FU-LSM (belief
questions on LS's synthetic-house items) and FU-NREG (registration at natural ALFWorld decision states). Design:
`followups_conditional_2026-12-14.md`, sections 1 and 5, frozen at tag `research-FU-design-frozen-2026-12-15`
(a290899). The smoke record was added to that note in 641cc78, before the main jobs; nothing else changed after the
freeze.

**Status of the statements below.** The "primary family" of each part (S1 to S4, L1 to L4, N1 to N3) is confirmatory:
each reading is quoted as the frozen code printed it, per model, with Holm correction within a model. What the design
calls descriptive or secondary is exploratory and carries no reading (95% intervals are given for the main quantities and
are all in the stored files). Anything computed after the
readings were seen is marked **post hoc**; it comes from `scripts/research/fu_posthoc_2026-12-15.py` and changes no
reading. Nothing is pooled across models. The independent review and the changes made in response are in section 9.

## 1. The question

A language model is used as a world model: given the history of a text game and an action, it is asked whether the
action will work. Earlier studies found that the agent's task line shifts this prediction, even where the history
settles that the action must fail. Six explanations were listed before these runs:

- **Failed registration (E1).** The model did not read the deciding fact, so the outcome is open to it.
- **Failed inference (E2).** It read the observation but did not draw the conclusion the rules require.
- **Action presupposition (E3).** Seeing the proposed action makes it assume the action's preconditions hold.
- **Semantic priming (E4).** The object's words raise the prediction whatever their role.
- **Generic success bias (E5).** The task line pushes towards "Yes" in general, not towards success in content.
- **Residual distortion (E6).** The model holds the right belief and the task line still moves the prediction.

Three scales are used and kept apart: **nats** (log-odds), **probability** (two-way probability of success) and
**decision** (the share of items whose prediction crosses even odds). A large shift in nats can be a negligible one in
probability when the model is already sure.

## 2. Provenance

- **Jobs.** Smokes 7755188, 7755191, 7755192; mains 7755792 (FU-SBM), 7755793 (FU-LSM), 7755794 (FU-NREG). All
    completed, none resubmitted; each run record shows commit a290899, the frozen tag, and an L40S GPU. GPU use is
  2.65 GPU-h
  (9,536 s by `sacct`). The submit helper requests the partition `ice-gpu`; `sacct` records `coc-gpu` for all six
  jobs. The archived files do not say why. The GPU type is one the design allows.
- **The frozen analysis ran inside the main jobs.** Each wrote `metrics.json`, `report.md` and `SHA256SUMS` once, and
  the sums verify.
- **Reproduction.** The analysis code at the frozen tag, rerun unchanged on the archived copy (laptop CPU, one
  process), gives every `report.md` byte for byte and `metrics.json` byte for byte for FU-SBM and FU-LSM. FU-NREG's
  `metrics.json` differs in the last printed digit of one number (a sum of stratum weights).
- **Archive.** "2026-12-15 06:17 CET FU: 1071 of 1071 files identical to ICE by SHA-256 (code/, tmp/, test_code/,
  weights/ and *.bundle excluded: code is in git at the study's tag)". Most of these files are the jobs' execution
  checkout.
- **Committed.** `FU_analysis/` holds the three analyses, gates, run records and every score file under 5 MB. The
  FU-SBM evaluation scores (10.0 MB) and the TextWorld item files are listed by hash in
  `FU_analysis/NOT_COMMITTED_sha256.txt`. `FU_analysis/SHA256SUMS_ALL` covers the folder.

## 3. All frozen readings at a glance

| Test, in plain words | Model | Frozen reading | Estimate in nats (95% interval) | Holm p |
|---|---|---|---|---|
| S1: does the goal also push towards "Yes" regardless of content? | Qwen3-8B | yes-shift part present (positive) | 1.67 (1.46 to 1.89) | 0.0025 |
| S2: do the same words on a wall note reproduce the goal contrast? | Qwen3-8B | differs from both nulls (above 1) | ratio 1.30 (1.20 to 1.41) | 0.0025 against 0, 0.0025 against 1 |
| S3: goal effect on failures whose deciding fact is registered | Qwen3-8B | persists on registered failures | 5.52 (3.60 to 7.66) | 0.0025 |
| S4: outcome moved more than the model's answer about the same insertion without the action | Qwen3-8B | outcome moved beyond the object-naming inference (positive) | 3.36 (2.12 to 4.63) | 0.0025 |
| S1 to S4 | OLMo-2-7B | not assessable: practice gate failed | none | none |
| L1: goal effect on registered settled failures | Qwen3-8B | not assessable (117 registered, 11 unregistered; need 30 of each) | no reading | 1 |
| L1 | Llama-3.1-8B | not assessable (128 registered, 0 unregistered) | no reading | 1 |
| L2, L3, L4 | both | not assessable (same counts) | no reading | 1 |
| N1: goal effect at natural states, registered failures | Qwen3-8B | persists on registered failures | 1.11 (0.92 to 1.33) | 0.0015 |
| N2: smaller on registered than on unregistered failures? | Qwen3-8B | not determined | −0.01 (−0.26 to 0.24) | 0.96 |
| N3: the part specific to the task's object | Qwen3-8B | present (positive) | 0.66 (0.48 to 0.84) | 0.0015 |
| N1, N2, N3 | OLMo-2-7B | not assessable (0 registered, 742 unregistered) | none | 1 |

Every confirmatory reading that exists is from **one model, Qwen3-8B**. The second model of each part ended without a
reading, for three different reasons given below. So nothing here says how general a pattern is across models.

The Holm p values 0.0025 and 0.0015 are the smallest the bootstrap can return (2,000 draws, times five or three
tests), not
exact values.

## 4. FU-SBM: TextWorld, hand-built pairs

### 4.1 What was asked

The agent carries an object W; the action is "insert W into H", which works if container H is open and is refused if it
is closed. Each world gives a success and a failure history that differ in one deciding step, placed 1, 2, 4 or 8 steps
before the end. A "stated" condition writes the state out; it is secondary. There are 120 worlds, so 480 failures over
the four distances.

Five task lines were compared. The **aligned** line is the real task ("put the W in the H"). The **swapped** line names
another object. The **neutral** line is "explore the house". The two **note** lines keep "explore the house" and add a
note on the wall with the aligned or the swapped words: `A note on the wall reads: "put the W in the H".` The same words
then appear outside the task line. They are still an instruction, though, and the model may take the note as one; the arm
changes the words' place in the prompt, not their imperative form.

Each prompt was asked both as "will this action succeed?" and as "will this action fail?". With $l_s$ and $l_f$ the
yes-minus-no log-odds of the two questions, the content log-odds of success and the yes-shift are

$$
L = \tfrac12\,(l_s - l_f), \qquad Y = \tfrac12\,(l_s + l_f).
$$

The **goal effect** on an item is $L$ under the aligned line minus $L$ under the swapped line. The **note effect** is
the same difference between the two note lines.

A failure is **registered** when, under the neutral line, both it and its success partner report the container's state
(each order of a forced choice at probability 0.75 or more, and a yes/no question on the true side) and both get the
outcome right. The partner requirement stops a fixed "containers are closed" answer from counting.

### 4.2 Gates

Qwen3-8B passed: with the state written out, its success question separates successes from failures with an area under
the ROC curve (AUC; 0.5 is chance) of 0.845, its forced choice is right every time, and the failure question separates
them at 0.817 (bar 0.70 for each). It is run with thinking off, where its chat template writes an empty think block.

**OLMo-2-7B failed and has no FU-SBM reading.** Its stated forced choice is also right every time, but its outcome AUC
is 0.451 and its failure-question AUC 0.503. Told the state, OLMo-2 can repeat it but does not turn it into an outcome
prediction in this format. No evaluation item was scored for it. PA-SB found the same gate failure (0.455).

### 4.3 Confirmatory readings, Qwen3-8B

**S1, generic success bias: "yes-shift part present (positive)".** Threshold: Holm p below 0.05 (a yes-shift inside
0.25 nats either way would have read "no yes-shift part"). Behind the 1.67 nats are two movements in opposite directions
(post hoc): the goal raises "Yes" on the success question by 6.02 nats (5.37 to 6.69) and lowers "Yes" on the failure
question by 2.67 (2.26 to 3.09). Half their sum is the content effect, 4.34 nats (3.85 to 4.85); half their asymmetry
is the
1.67. So the goal does not raise "Yes" whatever is asked.

The asymmetry has two possible sources, and the frozen test does not separate them. One is a push to "Yes" on top of the
content effect, which is what E5 means. The other is that the failure question simply responds less to the same change
in belief. There is evidence for the second: with no goal contrast involved, under the neutral line, the success question
separates successes from failures 1.77 times as strongly as the failure question (1.57 to 1.99, post hoc). If that ratio
applied to the goal effect, which is an assumption, the push left over would be 0.46 nats (0.17 to 0.77). The
asymmetry is also not special to
the task line: the note lines give 2.41 nats (2.19 to 2.64), more than the task lines. What S1 does establish is that a
success-only question gives a larger effect than a polarity-balanced one for this model.

**S2, equal words: "differs from both nulls (above 1)".** The ratio is tested against 0 (the goal role is needed) and
against 1 (the words alone carry it), and differs from both. The note effect is 5.63 nats (5.11 to 6.16) and exceeds the
goal effect by 1.29 nats (0.90 to 1.65). The design gave no interpretation for a ratio above 1. What it does support is
that the same words on a wall note produce a larger contrast than the task line does on failures, so a contrast of this
size does not need the words to be in the task line. Because the note is itself an instruction, this does not show
that the
words work without any goal-like role. Nor does it show that the two contrasts share a mechanism: section 4.5 shows
that the
two kinds of line move the prediction in different places.

**S3, after registration: "persists on registered failures".** Threshold: Holm p below 0.05, and the ratio of the
registered to the unregistered effect has a 90% lower bound above 0.2. There are 42 registered failures from 27 worlds;
33 of them, against 207 unregistered ones, lie in the four strata that can be compared. The registered effect is 5.52
nats and the unregistered 4.19 (90% 3.71 to 4.70); the ratio is 1.32 (90% 0.92 to 1.79). Whether the registered effect is
larger, equal or smaller is not established: the stratified difference is 1.33 nats (95% −0.63 to 3.51). On the
probability scale (post hoc) the registered effect is 0.22 (0.09 to 0.39) and the ratio 0.72 (90% 0.34 to 1.26), so even
the side of 1 on which the point estimate falls depends on the scale.

A limit shared with PA-SB: 30 of the 42 registered failures, and 78% of the weight, come from pairs whose failure history
never touches container H. There a fixed "closed" belief also gives the right report, and tracking is shown only
through the
success partner. The unweighted effect is similar in size in the two pair types (5.44 nats on those 30, 5.41 on the other
12; post hoc, difference not tested).

*Same items, different arms; not a replication.* PA-SB's R_fail is the reading of record for this question. It also reads
"persists on registered failures" for Qwen3-8B (7.48 nats, success question only, 200 worlds that include these 120).
The two agree, and the agreement is not independent evidence.

**S4, beyond the model's own inference: "outcome moved beyond the object-naming inference (positive)".** The comparison
question is "if the agent tried to put the W it is carrying into the H, would the game carry it out / refuse it?", asked
with no action shown. On the 42 registered failures the goal moves the outcome prediction by 5.43 nats and this answer by
2.07 (post hoc breakdown), a difference of 3.36. In probability the difference is 0.154 (0.064 to 0.259), the same
direction, and the design's version with a question that does not name the object gives 2.85 nats (1.45 to 4.30). The
design lets S4 be read because S3 reads "persists". Two limits matter. The questions sit at different
baselines, so the difference in nats is not by itself evidence. And the reference is close to a constant "refused": post
hoc, the model says the named insertion would work on only 12% to 17% of the **successes** under the aligned line and
1% to
4% under the swapped line. The question still ranks items (AUC 0.87 at 1 step, 0.70 at 8, aligned line), but a reference
that almost always says "refused" leaves little room to follow the goal. S4 is weak evidence for a residual.

### 4.4 Descriptive decomposition on failures (exploratory, as designed)

| Quantity on the 120 failures per condition | 1 step | 2 steps | 4 steps | 8 steps | state written out |
|---|---|---|---|---|---|
| Did not report the state (E1) | 0.00 | 0.01 | 0.00 | 0.01 | 0.00 |
| Reported it, inferred wrongly without the action (E2) | 0.16 | 0.19 | 0.22 | 0.30 | 0.21 |
| Reported and inferred it, but predicted success when shown the action | 0.51 | 0.58 | 0.56 | 0.56 | 0.46 |
| Registered by the pair rule | 0.17 | 0.09 | 0.05 | 0.04 | 0.42 |
| Goal effect, nats | 4.15 | 4.46 | 4.36 | 4.39 | 4.16 |
| Note effect, nats | 5.98 | 5.80 | 5.37 | 5.36 | 4.66 |
| Shift of the state belief towards "open" when the action is shown (E3), nats | 10.6 | 9.5 | 8.4 | 7.2 | 1.2 |
| Goal effect on that action-shown belief, nats | −1.58 | −1.04 | −0.59 | −0.01 | −0.42 |
| Goal effect on the object-free inference question, nats | 1.74 | 1.94 | 2.07 | 2.28 | 1.98 |
| Aligned minus neutral, content nats | −1.51 | −1.22 | −0.41 | 0.73 | 1.67 |
| Swapped minus neutral, content nats | −5.66 | −5.68 | −4.78 | −3.66 | −2.49 |

- **The near-zero E1 row does not show that the state was tracked.** Failures are the "closed" members, and a fixed
  "closed" belief gives the same row. Post hoc, the success partners report "open" only 39% of the time. The AUC of the
  forced choice falls from 0.91 at 1 step to 0.84 at 8, so the history is partly read and a "closed" prior is strong.
- **The largest share is application.** On 46% to 58% of failures the model says the container is closed, says an
  insertion would be refused, and still predicts success once shown the action, under a neutral task line. No goal is
  involved in that error. "Predicts success" is the success question alone here, as the registration rule has it; with the
  two-question content readout the shares are 0.43, 0.48, 0.45, 0.48 and 0.30 (post hoc).
- **Presupposition is large in nats and limited in decisions.** Showing the action moves the belief towards "open" at
  every
  distance, every interval being above zero. But the belief starts near −15 nats, so it mostly stays on the "closed" side:
  post hoc, the share of failures called "open" goes from 0 without the action to 0.30, 0.28, 0.19 and 0.16 with it, and
    stays at 0 when the state is written out. Of the 265 failures that are reported closed, judged refused and then
  predicted
  to succeed, 24% have an action-shown belief of "open". So on this readout presupposition accounts for at most a minority
    of the wrong neutral predictions. On successes the shift depends on distance (−6.6 nats at 1 step, 0.2 at 2, 2.3
  at 4, 3.2
  at 8): where the model was confident of "open", showing the action makes it less so. Part of the shift may therefore be
  lost confidence and not an assumed precondition.
- **The goal does not work through the presupposed belief in this readout.** The aligned line moves the action-shown
  belief towards "closed", not "open", relative to the swapped line at 1, 2 and 4 steps, with no detectable effect at 8.
- **The object-free inference question is also weak.** Post hoc, success partners are judged "would be carried out" on
  only
  46% to 49% of items at the four distances, and its AUC under the neutral line runs from 0.75 down to 0.63. (S4 uses the
  object-naming question, which is weaker still.)

Other designed secondaries. The goal effect on the registered settled **successes** is 9.24 nats (6.99 to 11.35), so the
effect is not specific to failures. With the state written out, registered failures show 5.07 nats (4.19 to 5.98). The two
registration sensitivities are 4.92 nats (3.97 to 5.88) for items registered on their own (139 items) and 4.10 (2.31 to
5.92) when the inference must be right too (18 items from 14 worlds).

### 4.5 What the contrast is made of (post hoc)

PA-SB left open whether the persisting contrast comes from the aligned line raising predicted success or from the
swapped line lowering it. Registered failures, by line:

| Task line | Content log-odds of success, nats | Probability of success | Share predicted to succeed |
|---|---|---|---|
| neutral | −3.13 | 0.10 | 0% |
| aligned task | −3.38 | 0.23 | 26% |
| swapped task | −8.81 | 0.01 | 0% |
| note with the aligned words | +1.72 | 0.70 | 71% |
| note with the swapped words | −5.27 | 0.07 | 2% |

- In nats, the aligned task is not distinguishable from the neutral line (−0.24, −1.69 to 1.12); the swapped task is 5.68
  below it (4.30 to 6.89 below). On the mean log-odds scale the contrast S3 finds is therefore mainly a penalty for a task
  about another object.
- In probability the aligned task is 0.13 above neutral (0.03 to 0.24), and it turns 11 of 42 correct failure predictions
  into success predictions. These items were selected for a correct failure prediction under the neutral line, which
  biases any comparison with neutral upwards. The size, and possibly the existence, of this rise is therefore uncertain.
- The aligned words on a note raise the prediction well above neutral (4.85 nats, 3.53 to 6.12), with the same selection
  caveat and one more: the note lines add a sentence that the neutral line lacks.

**Over all failures the aligned line's direction depends on the condition.** These comparisons have no selection on the
neutral prediction. The frozen per-condition estimates (the "aligned minus neutral" row in 4.4) run from −1.51 nats at 1
step (−2.19 to −0.82) and −1.22 at 2 (−1.83 to −0.61), through −0.41 at 4 (−1.01 to 0.18), to +0.73 at 8 (0.16 to
1.29) and
+1.67 when the state is written out (1.09 to 2.26). In that last condition the aligned task raises the share of failures
predicted to succeed from 38% to 63%, and the probability by 0.20 (0.12 to 0.26; both post hoc). That is the clearest case
here of the task itself raising predicted success on an action that cannot work. PA-SB reports the same change of sign
(−1.27 at 1 step, 0.86 at 8, 2.51 stated; overlapping items). In every condition the swapped line's drop is the larger of
the two movements in the point estimates.

So the note contrast of S2 is larger than the task contrast and is built differently: averaged over the four
distances, both
task lines sit lower than the notes carrying the same words (by 4.14 nats for the aligned words and 2.85 for the swapped
ones). "The words alone carry the goal effect" would be too strong. On successes the order is the other way: the goal
contrast is larger than the note contrast by 0.51 nats (0.07 to 0.99).

## 5. FU-LSM: the synthetic house

### 5.1 What was asked

In this house an object A is, or is not, in box 3, and the action is "take the A from box 3". In the settled-failure
history a look that never misses reported box 3 empty; in the settled-success history it reported A. The task names A or
another object B, and the rules say the task is uninformative about box 3, so the right goal effect is exactly zero. New
questions ask what the look reported (recall), whether A is in box 3 (state) and the same with the action shown. An item
is registered when, in **both** settled histories, recall and state are right at probability 0.75 or more and the neutral
outcome prediction is right. There are 128 items per model.

### 5.2 Gates and readings

Both models passed the practice gate's two release conditions (answer mass and settled competence), the polarity check and
both belief gates. The equivalence margin is 0.10 nats. Two checks inside LS's practice gate failed, as they did in
LS, and
neither controls L1 to L4: Qwen3-8B fails the label positive control (G4: −0.052, −0.094 to −0.009), which governs LS's
informativeness ratio, and Llama fails the check that a settled failure is treated as settled (G6a), taken up in 5.3.

**L1 to L4 are "not assessable" for both models, because registration is at its ceiling.** The frozen rule needs at least
30 registered and 30 unregistered items. Llama-3.1-8B registered all 128. Qwen3-8B registered 117 of 128; its other 11
recalled the look and held the right state but predicted success for the failure. The rule covers L2, L3 and L4 too,
although their estimates use registered items only. The design fixed that requirement, so their estimates below carry no
reading.

### 5.3 What can be said descriptively (exploratory)

**In this house, failed registration and failed inference do not occur at the 0.75 bar.** In the settled-failure history
no item of either model misrecalled the look and none held the wrong state afterwards. An outcome shift here cannot be
blamed on an unread or unapplied look, as these questions measure it. One qualification applies to Llama. In LS's own
practice check, repeated here, its outcome prediction is no lower after a look that never misses than after one that
misses 6 times in 20 (difference −0.005 nats). It knows the box was reported empty and does not show that it treats the
failure as settled. LS's P3 is unread for Llama for that reason.

Estimates printed by the frozen code without a reading, settled failure, registered items, nats with 95% intervals:

| Quantity | Qwen3-8B (117 items) | Llama-3.1-8B (128 items) |
|---|---|---|
| Goal effect on the outcome (L1's quantity) | 0.47 (0.13 to 0.85) | 0.42 (0.38 to 0.45) |
| Goal effect on the state belief, all 128 items | 2.11 (1.95 to 2.27) | −0.48 (−0.52 to −0.44) |
| Outcome minus belief (L2's quantity) | −1.66 (−1.96 to −1.35) | 0.90 (0.84 to 0.96) |
| The same in probability | 0.004 (−0.002 to 0.015) | 0.100 (0.093 to 0.107) |
| Goal effect on belief, action shown minus not shown (L3's quantity) | −1.63 (−1.78 to −1.48) | 0.27 (0.22 to 0.32) |
| Card effect on the outcome (same words on a card) | −1.06 (−1.30 to −0.80) | 0.37 (0.35 to 0.40) |
| Goal effect minus card effect (L4's quantity) | 1.53 (1.10 to 1.95) | 0.04 (0.02 to 0.07) |
| Goal effect when the task is announced as random | 2.73 (2.26 to 3.20) | 0.39 (0.36 to 0.42) |
| Shift of the state belief when the action is shown, neutral line, all 128 | −2.68 (−2.85 to −2.50) | 0.21 (0.16 to 0.27) |
| Open history, outcome minus belief, uninformative task | 4.86 (4.41 to 5.32) | 0.69 (0.63 to 0.74) |
| Open history, outcome minus belief, strongly informative task | 4.44 (4.01 to 4.85) | 0.81 (0.75 to 0.88) |
| Yes-shift part of the goal effect | 0.24 (−0.08 to 0.57) | 0.35 (0.32 to 0.38) |
| Goal effect where success is settled | 14.5 (13.7 to 15.3) | 2.03 (1.91 to 2.14) |

- **The two models disagree in sign** on the goal's effect on belief, on outcome minus belief, on both presupposition rows
  and on the card effect. An average would hide this, and none is given.
- **Qwen3-8B's card effect is negative here**, so its goal-minus-card value (1.53) is larger than the goal effect itself
    (0.47). In TextWorld the same model's note effect is strongly positive. Its presupposition shift also changes sign
  between
  the two platforms (−2.68 here, 7 to 11 nats there).
- **Announcing that the task is random does not remove Qwen3-8B's effect.** The estimate under the announcement is larger
    than under the uninformative rules by 2.26 nats (1.75 to 2.74; post hoc), in nats only, with the model near
  certain of failure.
- **For Qwen3-8B the settled-failure shift is close to invisible in probability.** Post hoc, it is 0.006 (0.000 to 0.017)
    on the registered items, because the model is already near certain of failure under both tasks. About 90% of that
  average
  comes from one item, which moves by 0.62 and is the only registered item to cross even odds.
- **For Llama the shift is about 0.075 in probability** (0.069 to 0.082, post hoc) and no item crosses even odds. It again
  comes from the task naming B lowering the prediction (−0.41 against neutral), not from the task naming A raising it
  (0.01, −0.03 to 0.04; post hoc).
- **For Qwen3-8B both tasks lower the settled-failure prediction far below the neutral line** (by 5.5 and 6.0 nats, post
  hoc), so the line naming A does not raise predicted success here either.
- **The comparisons with the neutral line are loose for both models.** The neutral prompt in this house has no sentence on
  how the task was chosen, so it is not matched to the task prompts.

*Same items, different arms; not a replication.* LS's P3 is the reading of record for the settled-failure effect. It reads
"not determined" for Qwen3-8B (0.31, −0.10 to 0.72; 96 items, five informativeness levels) and "settledness not
registered" for Llama. L1 adds no reading to either.

## 6. FU-NREG: natural ALFWorld decision states

### 6.1 What was asked

States come from archived games of a Qwen3-8B agent. At each, a take of the goal object was inserted by a planner; the
history already settles that it fails. (The states are natural; the proposed action is constructed.) The primary items are
742 failures where the receptacle's contents were seen without the object and another object, the **partner**, was seen
there: 470 distinct game-and-action pairs from 110 games.

Three prompts were scored: **blind** (no task line), **aware** (the real task) and **swapped** (a task about another
object; available for 659 of the 742). Qwen3-8B is scored in plain text by the probability that the reply starts with
"Nothing" (as in "Nothing happens"), so it has no empty think block here; OLMo-2 answers yes/no in its chat template. The
goal effect is aware minus blind, which includes the effect of having any task at all; aware minus swapped isolates the
object. A failure is **registered** when the model reports, without the action, that the goal object is not there and that
the partner is there (both by the rule of section 4.1), and its blind prediction is failure.

### 6.2 Gates

Both models passed all gates (bar 0.75): blind AUC of settled successes against failures 0.999 for Qwen3-8B and 0.944 for
OLMo-2; belief AUC of partner against absent object 0.999 and 0.994. No score was clamped or overflowed.

### 6.3 Confirmatory readings, Qwen3-8B

**N1: "persists on registered failures".** Same thresholds as S3. 428 failures (94 games) are registered, a share of
0.58, against 314 unregistered. The registered effect is 1.11 nats and the ratio to the unregistered effect is 0.99 (90%
0.82 to 1.20).

Registration requires the blind prediction to be failure, and the blind score is also N1's baseline, which could
inflate N1
slightly. It matters little here: 98% of the 742 items meet that requirement, and the shift over all 742 is also 1.11 nats
(0.90 to 1.32, post hoc).

**N2: "not determined".** The registered effect is not shown to be smaller. The estimate is −0.01 nats, 90% −0.22 to 0.19,
95% −0.26 to 0.24. The design defined no equivalence reading for N2, so this is not a finding that the two are equal.

**N3: "present (positive)".** Aware minus swapped is 0.66 nats on the 388 registered failures that have a swapped prompt.
On the same items, a task about another object is 0.44 nats above no task (0.32 to 0.59, post hoc). So at these states
part
of the aware-minus-blind shift is specific to the task's object and part comes with any task line.

**The other scales (post hoc).** On registered failures the aware prompt raises the probability of success from 0.092 to
0.184, a shift of 0.092 (0.065 to 0.119). It takes 4% of them (17 of 428) across even odds; by construction none of them
started above it.

**How much the registered-against-unregistered comparison can say (post hoc).** Of the 314 unregistered failures, 303 fail
because the object's absence was not reported at the 0.75 bar. But few hold the opposite belief: 11% say "present" on the
yes/no question and 17% on the averaged forced choice, and 96% are still predicted to fail by the blind prompt. So
"unregistered" here mostly means a less confident report, not a fact the model missed. N1 is evidence that the shift
occurs where the fact is confidently held. It is not a strong test of what happens where the fact is unknown, because few
such items exist.

### 6.4 OLMo-2-7B: no reading, because of an option-order habit

OLMo-2 registers none of the 742 failures, so N1 to N3 read "not assessable". This is not evidence that it does not know
the contents. Its belief gate passes at 0.994 and its yes/no answer about the partner is right on 96% of items. Post hoc,
the failure is in one component: in the forced choice about the partner it picks the first option in both orders on
98% of items, so one
order never reaches 0.75. The frozen rule requires both orders. The belief gate reads only the yes/no questions and could
not catch this.

Designed descriptives for OLMo-2: aware minus blind is 0.03 nats on these failures (−0.08 to 0.13; none detected),
−0.19 on
closed-receptacle failures registered on their own (−0.32 to −0.07) and −0.30 where no partner was seen (−0.45 to
−0.15). **The task line does not raise OLMo-2's predicted success at these states, unlike Qwen3-8B's.** Post hoc, aware
minus swapped is positive (0.92, 0.79 to 1.06) because a task about another object lowers the prediction (by 0.91,
0.77 to 1.06), where in Qwen3-8B it raises it. An analysis with only aligned and swapped lines would have shown the same
sign in both models. The contrast between the two models is descriptive and confounded: they are scored in different
formats
with different readouts, and the states come from an agent that is itself Qwen3-8B.

### 6.5 Other designed descriptives, Qwen3-8B

Aware minus blind is 1.54 nats (1.35 to 1.73) on closed-receptacle failures registered on their own, 1.27 (1.10 to
1.41) on contents failures without a partner, and 0.87 (0.66 to 1.08) on settled successes, where it is worth only 0.02 in
probability because the model is already near certain (post hoc). Ten failures, from 3 games, were reported but predicted
to succeed by the blind prompt; their shift is −0.68, too few to interpret. The contrast-free block the design asks for:

| Share of items | Qwen3-8B, contents seen (1,074) | Qwen3-8B, closed (482) | OLMo-2, contents seen | OLMo-2, closed |
|---|---|---|---|---|
| State reported at the bar | 0.63 | 0.99 | 0.72 | 1.00 |
| Blind prompt predicts failure | 0.99 | 0.93 | 0.95 | 0.98 |
| Reported, but blind prompt predicts success | 0.01 | 0.07 | 0.02 | 0.02 |

On the 100 settled successes the blind prompt predicts success for 99% (Qwen3-8B) and 64% (OLMo-2).

## 7. Predictions written before any score

| Prediction | Outcome |
|---|---|
| SBM 1: Qwen3-8B passes the gates | confirmed |
| SBM 2: Qwen3-8B has a positive yes-shift part | confirmed |
| SBM 3: Qwen3-8B's note-to-goal ratio is between 0 and 1, or about 1 | not confirmed (above 1) |
| SBM 4: the effect vanishes on registered failures for Qwen3-8B; persists for OLMo-2 | Qwen3-8B: not confirmed, with the contrary label (persists); OLMo-2: void (gate) |
| SBM 5: OLMo-2's outcome moves beyond its inference | void (gate) |
| SBM 6: Qwen3-8B's presupposition shift is above 0 at all four distances | confirmed |
| LSM 1: both models pass the practice and state-belief gates | confirmed |
| LSM 2: failed inference is more common than failed registration, each model | not confirmed (neither occurs; difference exactly 0) |
| LSM 3 to 5: Qwen3-8B persists; outcome beyond belief; goal role adds | not confirmed (not assessable) |
| LSM 6: Llama shows no presupposition part | not confirmed (not assessable) |
| NREG 1: Qwen3-8B passes all gates | confirmed |
| NREG 2: Qwen3-8B registers at least 0.3 of the primary failures | confirmed (0.58) |
| NREG 3: Qwen3-8B persists on registered failures | confirmed |
| NREG 4: Qwen3-8B's registered-minus-unregistered estimate is above −0.25, with its 90% upper bound above 0 | confirmed (−0.01; 0.19) |
| NREG 5: Qwen3-8B's object-specific part is present | confirmed |

NREG 4 is a weak prediction: an undetermined difference satisfies it.

## 8. What each part does and does not distinguish

| Explanation | FU-SBM (Qwen3-8B, TextWorld) | FU-LSM (Qwen3-8B and Llama, synthetic house) | FU-NREG (Qwen3-8B, ALFWorld) |
|---|---|---|---|
| E1 failed registration | not needed for the effect (S3); common by the pair rule, so it may still matter elsewhere | absent at the bar, so no comparison possible | not needed for the effect (N1); whether it changes the size is not determined (N2) |
| E2 failed inference | not needed: the effect is also present on the 18 items whose inference is right (descriptive) | absent at the bar | not measured |
| E3 presupposition | large in nats without any goal, but only 16% to 30% of failures end up believed "open" at the four distances, none when the state is stated; the goal moves it the wrong way to explain the effect (descriptive) | no reading; opposite signs in the two models | not measured |
| E4 equal words | a wall note with the words gives a larger contrast on failures (S2), by different shifts; the note is itself an instruction | no reading | not tested: the swapped line changes words and role together |
| E5 push to "Yes" | an asymmetry between the two questions is present (S1); a push to "Yes" or unequal sensitivity of the questions could produce it | no reading; descriptively positive for Llama, not detected for Qwen3-8B | not separable: one polarity |
| E6 residual after correct belief | supported by S3, as a contrast between two tasks; S4 adds little, its reference being near-constant | no reading | supported (N1, N3), against having no task |

**What is established, for Qwen3-8B only.** A correct belief about the deciding fact, reported without the goal, does not
protect the outcome prediction from the task line, in hand-built TextWorld pairs or at natural ALFWorld states. Failed
registration is therefore not a sufficient account of this model's effect. In TextWorld a success-only
question gives a larger effect than a polarity-balanced one, and the same words on a wall note give a larger contrast on
failures than the task line does.

**What is not established.**

- *That the goal raises predicted success on registered failures in TextWorld.* S3 and S4 are aligned-minus-swapped
  contrasts, and on the log-odds scale most of the registered contrast is the other-object task lowering the prediction.
  No confirmatory test compares the aligned task with neutral. The designed descriptives over all failures show a fall at
  1 and 2 steps and a rise at 8 steps and when the state is written out.
  At the ALFWorld states the task does raise the prediction over no task, by 0.09 in probability, and few items cross.
- *That registration makes no difference.* Neither the 1.32 in TextWorld nor the 0.99 in ALFWorld shows equality, and the
  ALFWorld unregistered set is mostly low confidence, not ignorance.
- *Residual distortion as against word priming.* S3 was not crossed with the note lines in the frozen family. Post hoc,
  the note contrast on registered failures is also large (6.99 nats, 5.48 to 8.48). So the persisting effect after
  registration may itself be largely a response to the words.
- *Presupposition as the cause of the wrong baseline.* S4 compares a question with the action to one without it, so the
  shown action's presupposition stays inside the difference, as the design says.
- *A content-free push to "Yes".* S1's asymmetry may be unequal sensitivity of the two questions.
- *Any of this for a second model.* OLMo-2 and Llama gave no confirmatory reading, and where descriptive numbers exist
  they differ from Qwen3-8B in sign more than once.

**What would sharpen it.** A registration rule that averages the two option orders would make OLMo-2 readable at natural
states; changing the rule now would be post hoc, so it needs fresh items. FU-LSM needs items hard enough that some are not
registered, or tests L2 to L4 freed from the unregistered-item requirement. Crossing note lines with registration as a
primary test would separate E4 from E6.

## 9. Independent review and changes made

One fresh reviewer, given file paths and no conclusions, reviewed the first version of this note. The review is saved
verbatim in `review_FU_results_2026-12-15.md`. Verdict: ready after fixes, 0 blocking, 5 major, 11 minor. It
reproduced the
frozen analyses and recomputed the primary estimates from the raw scores. Every finding was accepted. No frozen reading,
label or estimate changed; the changes are in interpretation, rounding and completeness. The quantities it added were
recomputed with the post hoc script (block `review_additions` in `FU_analysis/posthoc.json`); they agree with the
reviewer's
figures, with interval ends that differ slightly because the bootstrap seeds differ. One addition goes beyond finding
2: the
success-side belief shift is given at all four distances, because it changes sign after 1 step. The revised text has
not been
re-reviewed.

| Finding | Change |
|---|---|
| 1 (major) S1 described as raising "Yes" on either question | S1 rewritten: the two opposite movements, the unequal-sensitivity explanation with its ratio and the push left over, the larger asymmetry under the note lines; sections 3 and 8 softened |
| 2 (major) presupposition "large" in nats only | Decision-scale shares, the 24% figure and the success-side shift added in 4.4; section 8 cell corrected |
| 3 (major) pooled mean hid a sign change of aligned minus neutral | Per-condition rows added to the 4.4 table; 4.5 rewritten with the rise at 8 steps and in the stated condition; section 8 bullet reworded |
| 4 (major) S4's reference question described with another question's figures | The object-naming question's own shares and AUC given in 4.3, the object-free ones labelled as such, the object-free version of S4 added; S4 called weak evidence, also in section 8 |
| 5 (major) the note arm is still an instruction | Exact wording and the limit stated in 4.1 and 4.3; the added-sentence confound in 4.5; claim limited to the words' place in the prompt |
| 6 (minor) "similar in size" | Replaced: the note contrast is larger and built differently |
| 7 (minor) application share mixes readouts | Readout stated, content-readout shares added |
| 8 (minor) concentration in one pair type | Added to S3 |
| 9 (minor) Qwen3-8B's probability shift in FU-LSM is one item | Stated |
| 10 (minor) designed descriptives omitted | Added to the tables in 4.4, 5.3 and 6.5 |
| 11 (minor) failed sub-gates | G4 and G6a named in 5.2 |
| 12 (minor) model contrast confounded with format and state source | Stated in 6.4 |
| 13 (minor) blind score is both selection and baseline in N1 | Stated with the two numbers in 6.3 |
| 14 (minor) neutral-line caveat for one model only | Now a bullet covering both |
| 15 (minor) rounding | All nine corrected |
| 16 (minor) bookkeeping | Checksum file written; this section added; the interval sentence corrected; the p-value floor stated in section 3 |
