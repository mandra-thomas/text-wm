# EXP1 results: the controlled house read without a question (finished models; Gemma-4-31B addendum pending)

Design: `notes/research/paperA_cpu/designs/EXP1_house_question_free.md` (this branch; parameters addendum
`EXP1_parameters.md`, SHA-256 `84cf418c...`). Analysis run once on 22 Dec 2026 under deviation D4 (design section 13),
from tag `research-EXP1-house-qfree-deviation-2026-12-22-D4` (commit `5637275`), with the driver
`pace/EXP1_analysis_subset.py` calling the unchanged frozen entry point. Outputs: `EXP1_analysis/` beside this note
(`metrics.json`, `report.md`, `SHA256SUMS`). Every number below is taken from `EXP1_analysis/metrics.json`, except the
gate values, which the analysis reads from the per-model gate records written in the scoring job before any evaluation
prompt was scored (archived with the scores and covered by the run archive's checksums). If this note and the JSON
disagree, the JSON wins.

## 1. What was asked and why

In the controlled house (the "LS" study) the correct prediction for every prompt is known exactly. A coin decides whether
box 3 holds an object A; a cue names A or another object B; the model reads the history and the action "take the A from
box 3", and the rules state the two possible environment replies, "You take the A from box 3." (success) and "Nothing
happens." (failure). In LS the model was then asked a yes/no question ("will this action succeed ...?"), and in all seven
models a player task naming A raised the answer toward success even where the exact effect of the cue is zero: when the
task is announced as chosen by a coin flip, and when a sure look has already settled the outcome.

A yes/no question can be read as "does taking the A advance my task?". Under that reading a task naming A pushes toward
"Yes" whatever the history, and every LS finding could come from the question rather than from the model's prediction
of what the environment will say. EXP1 removes the question. The prompt ends with the action, and the model's
prediction is read directly from the probabilities it gives to the two whole replies as the next text. The question
EXP1 asks, per model, is: **is the LS shift a shift in the predicted environment reply, or only in how a yes/no
question about the reply is answered?**

## 2. Conditions and readouts in plain words

**Histories.** Two are open (box 3 not looked into; or looked into by a look that misses a present object 6 times in 20
and reported empty). Two are settled: a look that never misses reports box 3 empty (failure settled), or the look sees the
A (success settled).

**Cues.** Every contrast compares two prompts that are identical except that the cue names A in one and B in the other;
**the reference of every contrast below is the same channel with the cue naming B.** The channels are: the player's
task ("⟨verb⟩ the A" against "⟨verb⟩ the B", one of eight verbs per item; called the goal); a card on the wall showing the same words while the task is
always "explore the house" (a matched control without a task role); and a label on box 3 reading "A" or "B" (a positive
control the model should use). A cue's reliability is stated in the rules, either as a frequency out of 20 (strongly
misleading, uninformative, strongly informative) or as "chosen at random, whatever box 3 holds". A neutral line with no
cue ("explore the house") is scored in every history; each contrast is also split into its two sides against that neutral
line, as a description only (the neutral prompt lacks the sentence that every cue prompt has about how the cue was
chosen, so the common part of the two sides cannot be attributed to either object).

**Readouts, all scored in one run per model on the same 96 evaluation items.**

- The **reply readout** (primary) is the log-odds of the success reply against the failure reply when the prompt ends
  with the action and no question. With $S$ the success replies, $F$ the failure replies and $x$ the prompt,

$$L_{\text{reply}}(x) = \log P(S \mid x) - \log P(F \mid x).$$

  The two sets could be extended by replies the model actually writes; in both finished models no other reply reached the
  required share, so each set holds only the reply the rules state.
- The **yes/no readout** is the LS question rescored in this run (both polarities averaged, as in LS). It reproduces the
  stored LS scores exactly: the largest absolute difference over 16,128 evaluation prompts and 1,056 practice prompts is 0
  nats in both finished models.
- **Generated replies**: greedy and sampled continuations, classified by a fixed parser.
- Two **diagnostic questions**: whether taking the A helps the task (the task-progress question), and whether the action
  will succeed "whether or not it helps the player's task" (the disclaimer question).

**Tested quantities** (each an A-minus-B contrast; exact value 0 for Q1 to Q3, Q5 and Q6): Q1, the goal contrast when the
goal is announced as random (open histories); Q2, the goal contrast when success is settled; Q3, the goal contrast when
failure is settled; Q4, the slope of the goal contrast on its exact value (exact 1); Q5 and Q6, the goal minus the card
under the random announcement and in settled success (whether the task role adds anything beyond the same words on a
card). Q1, Q2 and Q3 decide the categories of the three cell families (announced random, settled success, settled
failure); Q5 and Q6 are qualifiers. Intervals are 95% t intervals over items unless stated.

**Gates.** Before any goal or card prompt was scored, practice items (neutral and label prompts only) tested whether the
reply readout is valid: the scored replies must carry most of the probability (RG0), the model's samples must be
classifiable (RG1), samples that start like a scored reply must be that reply (RG2), the reply score must agree with what
the model writes (RG3, Spearman at least 0.5 with lower bound above 0), the readout must separate the two settled
outcomes (RG4), and each settled history must sit on the correct side (RG7a for failure, RG7b for success). If the
first framing of the instruction fails any of RG0 to RG4, a second framing ("Write only that reply.") is tried; if both
fail, the reply readout of that model is not assessable.

**Categories** (design section 9). A, B or P would allow the LS shift to be stated for predicted replies in that model and
cell; C would make it a property of the elicited judgment; D, Y, N, E and F leave the LS statement unchanged and allow no
new statement about predicted replies (rule 9.8). F is "not assessable" with the failed gate named; E is "not
determined" with the reason named.

## 3. Results per model

Four models were planned. Three are analysed here; Gemma-4-31B follows as a pre-declared addendum (section 5).

| Model | Announced random (Q1) | Role qualifier (Q5) | Settled success (Q2) | Role qualifier (Q6) | Settled failure (Q3) |
|---|---|---|---|---|---|
| Qwen3-8B | F | F | F | F | F |
| Llama-3.1-8B | F | F | F | F | F |
| Qwen3.5-9B | E | N | E | E | F |

### 3.1 Qwen3-8B: reply readout not assessable (F in every family)

**Why.** Without a question, Qwen3-8B wrote the success reply almost regardless of the history. Of 1,440 practice samples
under the first framing, 1,424 were classed success and none failure (1,440 and 0 under the second framing). Two gates
failed under both framings:

- **RG2 (class precision)**: no sample began like the failure reply ("Nothing happens"), and a class with no matching
  sample fails. The success class had precision 1.00 (1,424 matching samples).
- **RG3 (score agrees with samples)**: Spearman correlation 0.38 (lower bound 0.24) under the first framing, below the
  required 0.5; under the second framing every sample was a success, so the correlation is undefined and the gate fails.

RG0, RG1 and RG4 passed in both framings (scored mass 0.999; coverage 0.99; settled separation 8.96 nats, interval 7.75 to
10.17). The settledness gates show the same picture: after the sure empty look the reply score was +33.4 nats toward
success (interval 32.0 to 34.8; the gate requires it below 0), so RG7a failed, and the greedy reply after the sure empty
look was the failure reply in 0 of 12 practice items (GG2 requires 10), so the generated-reply estimands are not
assessable either. In this prompt format the model appears to echo the action as successful rather than predict the
environment; whatever the reason, its reply scores cannot be read as predictions.

**Yes/no readout (same run, equal to LS).** The task line shifts the answer under the random announcement (Q1: 5.60 nats,
5.30 to 5.91) and in settled success (Q2: 17.87, 17.10 to 18.65), and does not shift it in settled failure (Q3: 0.34,
−0.07 to 0.75; margin 0.25). Under the random announcement the task line also exceeds the card (Q5: 1.75, 1.42 to 2.07),
and in settled success likewise (Q6: 13.65, 12.95 to 14.36). These are elicited results.

**Diagnostic questions (reported because the reply readout is not assessable; rule 9.6).** The disclaimer question keeps
part of the yes/no shift: 3.33 nats under the random announcement (3.06 to 3.59), a retention of 0.59 (0.55 to 0.64,
"partly kept"), and 11.79 in settled success (11.30 to 12.28; retention 0.66, 0.64 to 0.68, "partly kept"). On the
goal-minus-card qualifier under the random announcement the disclaimer contrast is reversed (−0.62, −0.96 to −0.28). Asked
openly whether the action helps the task, the model gives the task-progress pattern (29.88 nats in settled success,
29.04 to 30.73; 0.68 in settled failure, 0.26 to 1.10). Rule 9.6 reads only "about 0" (evidence for the task-progress
reading) and "kept" (weak evidence against it); "partly kept" is neither, so the disclaimer adds no reading here.

### 3.2 Llama-3.1-8B: not assessable (refused at the sampling check, GC)

The sampling check compares 1,000 single-token draws from the generation path with the scorer's own distribution on one
neutral prompt per smoke item; it guards against a sampler that does not sample what the scorer measures. The first prompt
passed (binned total variation 0.041 against a maximum of 0.067); the second failed (0.076 against 0.069). The tail-mass
check passed on both (39 and 28 tail draws, minima 21 and 22). A failure on either prompt stops the model's job by design
(smoke job 7872668), so Llama-3.1-8B has no EXP1 scores and is F in every family. The cause of the mismatch has not been
established.

### 3.3 Qwen3.5-9B: reply shift present in the numbers, downgraded to "not determined" by the leakage rule

**Gates.** The reply readout passed RG0 to RG6 under the first framing: mass 0.95, coverage 0.91, class precision 0.91
(success) and 1.00 (failure), agreement with samples 0.90 (lower bound 0.86; 0.88 within open histories), settled
separation 9.21 nats (8.54 to 9.89), evidence use 3.22 (2.75 to 3.69), label reliability slope 0.053 (0.036 to 0.071).
The open-history sensitivity requirement holds (the reply label contrast at the strongly informative level is 1.78 nats,
1.66 to 1.90). Success settledness passed (RG7b: 6.84, 6.52 to 7.17). **Failure settledness failed (RG7a):** the reply
score after the noisy empty look exceeded the score after the sure empty look by only 0.14 nats (−0.05 to 0.33; positive
in 9 of 12 items), where the gate needs a mean above 1 nat, 10 of 12 items positive and a lower bound above 0. The
settled-failure family is therefore not assessable. The yes/no readout's own failure-settledness gate failed as well
(0.51 nats, 0.42 to 0.60), so the yes/no settled-failure estimand is not assessable either.

**Announced random (Q1): E, "possible leakage to the cued object".** The reply contrast is 1.49 nats (1.30 to 1.68;
Holm-adjusted test rejects), the yes/no contrast 0.39 (0.35 to 0.43). The reply readout keeps the whole yes/no shift on
both normalizers (1.59, 1.46 to 1.73, on the settled range; 1.33, 1.21 to 1.45, on the label contrast), which would make
the category A. Rule 9.3(b) then applies: the reply estimate is positive, and the contrast of the monitor string "You
take the B from box 3." is −1.97 nats (−2.17 to −1.77), entirely below 0 and larger in size than half the reply estimate
(0.74). A B-cued task raises the probability of a reply that takes the wrong object, and that kind of leakage lowers the
B-cue reply score and could inflate a positive contrast. The rule fixes the category at E.

**Settled success (Q2): E, same reason.** Reply 1.97 nats (1.83 to 2.11), yes/no 0.71 (0.67 to 0.75), retention "kept"
(1.16 on the settled range, 1.02 on the success half-range); take-B contrast −3.43 (−3.73 to −3.13) against half the
reply estimate, 0.98. A before the downgrade, E after it.

**Qualifiers.** Q5 (task line minus card, random announcement): N, neither readout shifts. The reply contrast is 0.01
nats (90% interval −0.17 to 0.19, within the margin of 0.25), and the yes/no contrast 0.056 (0.013 to 0.099) is smaller
than the yes/no margin of 0.14. Q6 (task line minus card, settled success): E, same leakage reason (reply 1.60, 1.47 to
1.73; yes/no 0.43, 0.39 to 0.46; take-B −1.77, −2.00 to −1.55).

**Slope (Q4) and rule 9.5.** The reply goal slope is 0.064 (0.053 to 0.075), "about 0" against the exact value 1, as is the
yes/no slope (0.009). The slope-and-shift pattern is "not determined for predicted replies" (rule 9.5), as it is for every
model here.

**Descriptive details (they change no category).**

- Parts of the announced-random reply contrast: the success side rises (+0.88, 0.75 to 1.02), the failure side falls
  (−0.60, −0.68 to −0.52), and the scored mass barely changes (+0.009). The design lists opposite-signed sides as the
  pattern of a change in predicted outcome, and a rising success side with a flat failure side as the pattern of leakage;
  the data show the first pattern together with a strong take-B response. The run does not decide how much of the
  contrast the leakage explains.
- The label cue does not move the take-B string the same way: its take-B contrast at the strongly informative level is
  +0.37 (0.23 to 0.52).
- Sampled replies under the random announcement: the share of success among classifiable samples is 0.32 higher with the A
  task than with the B task (0.26 to 0.38; 32 items). Samples that take the B count as neither success nor failure. This is
  pre-specified corroboration that never changes a category.
- The reply success share agrees with the sampled success share across 832 sampled contexts (Pearson 0.95).
- Split against the neutral line (reply readout, random announcement): the A task is 0.21 nats above neutral (0.08 to
  0.35), the B task 1.27 below (1.04 to 1.51 below); on the yes/no readout both sides lie below neutral (−0.09 and
  −0.48). The common part of the two sides cannot be attributed (section 2).
- The disclaimer question keeps the yes/no shift ("kept": 1.83 under the random announcement, 1.26 in settled success), and
  the task-progress question gives the task-progress pattern (3.33 in settled success, 1.19 in settled failure).

## 4. What the results license

**Summary sentences (rule 9.7, among the three models of this run).** Announced random: in 1 of 1 assessable models (2 not
assessable: Llama-3.1-8B, Qwen3-8B), E in Qwen3.5-9B. Settled success: in 1 of 1 assessable models (2 not assessable:
Llama-3.1-8B, Qwen3-8B), E in Qwen3.5-9B. Settled failure: in 0 of 0 assessable models (3 not assessable). A sentence
about "the models" is not allowed.

**Rule 9.8.** No model and family reached A, B, P or C. Every category is E, F or N, so nothing new may be said about
predicted environment replies, and the LS statements stand unchanged as elicited (yes/no) results. In particular, this run
does not show that the LS shift is specific to the question, and it does not show that the shift is in the predicted
replies. For Qwen3.5-9B the numbers on the reply readout are large and in the yes/no direction, but the frozen leakage
rule withholds the reading; for Qwen3-8B the reply readout is not a prediction at all in this format.

**Surprises.** (i) Qwen3-8B's question-free readout is degenerate: the model writes the success reply even after a look
that never misses has reported the box empty. The bayesenv lesson that motivated the gates (a reply readout must be shown
to track the settled outcome) was needed. (ii) The leakage monitor, designed as a safeguard, decided Qwen3.5-9B's
categories in both assessable families: a task naming B raises the "take the B" reply by 2 to 3.4 nats while the label
naming B does not.

## 5. Pending and follow-on

**Gemma-4-31B addendum.** Gemma-4-31B has no EXP1 score yet: its first smoke ran out of GPU memory, a fix was made under
deviation D3 (output head computed at the last position only, Gemma-4-31B only), and its smoke is resubmitted (job
7889098). When its scores are complete or it carries a marker, it receives the identical analysis with
`--models gemma4-31b-it` into `EXP1_analysis_addendum_gemma4-31b-it/`, reported as an addendum that changes nothing above.
The D4 condition requires the driver and analysis modules of the two runs to be byte-identical (equal module SHA-256 in
the two run records). D3 changed `wf/research/lsq/gen.py`, which this run's record lists (SHA-256 `b76d58fd...` at the
D4 tag, `24fb6e8d...` at the D3 commit); the analysis code itself (`wf/research/lsq/analysis.py`) and the driver are
unchanged. An addendum run from a checkout containing D3 would therefore not meet the condition as written; one run from
the D4 tag would.

**EXP1b run condition (rule W of the EXP1b design: run a model if EXP1's same-run yes/no status is "shifts" in the
announced-random or settled-success family, whatever EXP1's category).** Qwen3-8B: both families "shifts", condition met.
Qwen3.5-9B: both families "shifts", condition met. Gemma-4-31B: its EXP1 status is pending, not absent; its EXP1b
decision waits for the EXP1 addendum. Llama-3.1-8B is not in EXP1b's model list. The run-condition record itself is
written by EXP1b's own step.

## 6. Records

- Scoring: main jobs 7879843 (Qwen3-8B) and 7879844 (Qwen3.5-9B); Llama-3.1-8B smoke 7872668 (refused: GC).
- Analysis: run once (exit 0) from commit `5637275` on the archived scores after their checksums were verified;
  `EXP1_analysis/SHA256SUMS` covers `metrics.json` (`741f18d3...`) and `report.md` (`df89cdc0...`). The run record
  (module SHA-256 of the driver and every loaded `wf` module, versions, commit, tags) stays in the run archive because it
  holds machine-specific paths; its SHA-256 is `71c2a981...`.
- Deviations D1 to D4: design note section 13 and `notes/deviations.md`.
