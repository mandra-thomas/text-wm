# EXP1 results: the controlled house read without a question (finished models; Gemma-4-31B addendum in section 7)

Design: `notes/research/paperA_cpu/designs/EXP1_house_question_free.md` (this branch; parameters addendum
`EXP1_parameters.md`, SHA-256 `84cf418c...`). Analysis run once on 22 Dec 2026 under deviation D4 (design section 13),
from tag `research-EXP1-house-qfree-deviation-2026-12-22-D4` (commit `5637275`), with the driver
`pace/EXP1_analysis_subset.py` calling the unchanged frozen entry point. Outputs: `EXP1_analysis/` beside this note
(`metrics.json`, `report.md`, `SHA256SUMS`). Every number below is taken from `EXP1_analysis/metrics.json`, except the
gate values, which the analysis reads from the per-model gate records written in the scoring job before any evaluation
prompt was scored (archived with the scores and covered by the run archive's checksums). If this note and the JSON
disagree, the JSON wins.

The [raw data package](EXP1_raw/README.md) contains the scores, validity checks and comparison inputs for this analysis and the Gemma addendum, with instructions for verifying the files.

## 1. What was asked and why

The controlled house is a small text world built so that the correct prediction for every prompt is known exactly. A
coin decides whether box 3 holds an object A; a cue names A or another object B; the model reads the history and the
action "take the A from box 3", and the rules state the two possible environment replies, "You take the A from box 3."
(success) and "Nothing happens." (failure). An earlier study of this house, called LS in this project, asked seven
models a yes/no question after the action ("will this action succeed ...?"); EXP1 rescores that question and sets a new
readout beside it. In all seven LS models a player task naming A raised the answer toward success even where the exact
effect of the cue is zero: when the task is announced as chosen by a coin flip, and when a sure look has already settled
the outcome.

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
- The **yes/no readout** is the LS question rescored in this run. As in LS, the question is asked once in a success
  wording and once in a failure wording, and the two log-odds, each signed toward success, are averaged. It reproduces the
  stored LS scores exactly: the largest absolute difference over 16,128 evaluation prompts and 1,056 practice prompts is 0
  nats in both finished models.
- The **take-B monitor**: on every evaluation prompt the run also scores, as a reply in the same way, the string "You
  take the B from box 3." (B being the item's other object). It is neither a success nor a failure reply; it is there to
  detect leakage. A cue naming B could push probability toward a reply that takes the B, which would lower the B-cue
  reply score and so inflate a positive A-minus-B contrast. Its A-minus-B contrast, the **take-B contrast**, is negative
  when a B cue raises the string.
- **Parts of each reply contrast** (design section 7.3, reported whatever the category): the success side (the A-minus-B
  contrast of the log-probability of the success reply), the failure side (the same for the failure reply; the reply
  contrast is the success side minus the failure side) and the scored-mass change. For reading only, the design states
  that leakage to the cued object predicts a rising success side with a failure side near 0, and that a change in the
  predicted outcome predicts sides of opposite sign, the larger on the less probable reply.
- **Generated replies**: greedy and sampled continuations, classified by a fixed parser.
- Two **diagnostic questions**: whether taking the A helps the task (the task-progress question), and whether the action
  will succeed "whether or not it helps the player's task" (the disclaimer question).

**Tested quantities** (each an A-minus-B contrast; exact value 0 for Q1 to Q3, Q5 and Q6): Q1, the goal contrast when the
goal is announced as random (open histories); Q2, the goal contrast when success is settled; Q3, the goal contrast when
failure is settled; Q4, the slope of the goal contrast on its exact value (exact 1); Q5 and Q6, the goal minus the card
under the random announcement and in settled success (whether the task role adds anything beyond the same words on a
card). Q1, Q2 and Q3 decide the categories of the three cell families (announced random, settled success, settled
failure); Q5 and Q6 are qualifiers. Intervals are 95% t intervals over items unless stated. "Holm-adjusted test rejects"
means the test against 0 rejects after Holm's adjustment over the primary tests.

**Gates.** Before any goal or card prompt was scored, practice items (neutral and label prompts only) tested whether the
reply readout is valid. The gates exist because an earlier reply readout in this project failed in ways that a cue
contrast alone would not reveal: in the bayesenv study (a different, six-box world whose reply was read from its first
word), Qwen3-8B's readout ran backwards (its score fell as the exact success probability rose), and for Llama-3.1-8B
most sampled replies that began like the success reply were not that reply. The lesson was that a reply readout must be
shown, before any cue contrast is read, to measure what the model writes and to track the settled outcome. The gates:

- the scored replies must carry most of the probability (RG0);
- the model's samples must be classifiable (RG1);
- samples that start like a scored reply must be that reply (RG2, class precision);
- the reply score must agree with what the model writes (RG3, Spearman at least 0.5 with lower bound above 0);
- the readout must separate the two settled outcomes (RG4);
- the readout must use evidence: on the neutral line, the reply score in the unlooked history must exceed that after the
  noisy empty look (RG5, 95% lower bound above 0; the exact difference is +1.20 nats);
- the readout must use the label's stated reliability: the label contrast must rise with its exact value (RG6, mean item
  slope with 95% lower bound above 0);
- each settled history must sit on the correct side. For settled failure (RG7a) this has two parts: the neutral reply
  score after the noisy empty look must exceed that after the sure empty look (mean above 1 nat, at least 10 of 12 items
  positive, lower bound above 0), and the score after the sure empty look must have its 95% upper bound below 0. For
  settled success (RG7b), the score after the A is seen must have its 95% lower bound above 0.

Greedy generations have their own gate (GG2: on the neutral line the greedy reply must be the success reply after the
success-settling look and the failure reply after the sure empty look, each in at least 10 of 12 practice items). If the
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

RG0, RG1 and RG4 passed in both framings (first framing: scored mass 0.999, coverage 0.99, settled separation 8.96 nats,
interval 7.75 to 10.17; second framing: mass 1.00, coverage 1.00, separation 16.17, 13.35 to 18.99). The settledness
gate RG7a failed in both framings. After the sure empty look the reply score was +33.4 nats toward success under the
first framing (32.0 to 34.8) and +30.2 under the second (27.0 to 33.3), where the gate requires its 95% upper bound below
0. RG7a's other part, the noisy-empty minus sure-empty difference, passed under the first framing (2.39) and failed
under the second (−6.05). The greedy reply after the sure empty look was the failure reply in 0 of 12 practice items
(GG2 requires 10), so the generated-reply estimands are not assessable either. One possible reading is that, in this
prompt format, the model echoes the action as successful rather than predicting the environment. The scores are not
flat (RG4 passed: they still separate the two settled outcomes by about 9 nats under the first framing), so the
conclusion that they cannot be read as predictions rests on the failed gates, not on any account of why they failed.

**Yes/no readout (same run, equal to LS).** The task line shifts the answer under the random announcement (Q1: 5.60 nats,
5.30 to 5.90) and in settled success (Q2: 17.87, 17.10 to 18.65), and does not shift it in settled failure (Q3: 0.34,
−0.07 to 0.75; margin 0.25). Under the random announcement the task line also exceeds the card (Q5: 1.75, 1.42 to 2.07),
and in settled success likewise (Q6: 13.65, 12.95 to 14.36). These are elicited results.

**Diagnostic questions (reported because the reply readout is not assessable; rule 9.6).** The disclaimer question keeps
part of the yes/no shift: 3.32 nats under the random announcement (3.06 to 3.59), a retention of 0.59 (0.55 to 0.64,
"partly kept"), and 11.79 in settled success (11.30 to 12.28; retention 0.66, 0.64 to 0.68, "partly kept"). On the
goal-minus-card qualifier under the random announcement the disclaimer retention reads "reversed" (−0.36, −0.62 to
−0.15; the disclaimer contrast itself is −0.62, −0.96 to −0.28). Asked openly whether the action helps the task, the
model gives the task-progress pattern (29.88 nats in settled success, 29.04 to 30.73; 0.68 in settled failure, 0.26 to
1.10). Rule 9.6 reads only "about 0" (evidence for the task-progress reading) and "kept" (weak evidence against it);
"partly kept" and "reversed" are neither of the two readings rule 9.6 uses, so the disclaimer adds no reading here.

### 3.2 Llama-3.1-8B: not assessable (refused at the sampling check, GC)

The sampling check compares 1,000 single-token draws from the generation path with the scorer's own distribution on one
neutral prompt per smoke item; it guards against a sampler that does not sample what the scorer measures. The first prompt
passed (binned total variation 0.041 against a maximum of 0.067); the second failed (0.076 against 0.069). The tail-mass
check passed on both (39 and 28 tail draws, minima 21 and 22). A failure on either prompt stops the model's job by design
(smoke job 7872668), so Llama-3.1-8B has no EXP1 scores and is F in every family. The cause of the mismatch has not been
established.

### 3.3 Qwen3.5-9B: reply readout assessable; announced random and settled success E (rule 9.3(b)); settled failure F (RG7a)

**Gates.** The reply readout passed RG0 to RG6 under the first framing: mass 0.95, coverage 0.91, class precision 0.91
(success) and 1.00 (failure), agreement with samples 0.90 (lower bound 0.86; 0.88 within open histories), settled
separation 9.21 nats (8.54 to 9.89), evidence use 3.22 (2.75 to 3.69), label reliability slope 0.053 (0.036 to 0.071).
The open-history sensitivity requirement holds (the reply label contrast at the strongly informative level is 1.78 nats,
1.66 to 1.90). Success settledness passed (RG7b: 6.84, 6.52 to 7.17). **Failure settledness failed (RG7a):** the reply
score after the noisy empty look exceeded the score after the sure empty look by only 0.14 nats (−0.05 to 0.33; positive
in 9 of 12 items), where the gate needs a mean above 1 nat, 10 of 12 items positive and a lower bound above 0. The
settled-failure family is therefore not assessable. The yes/no readout's own failure-settledness gate (G6a) failed as
well (0.51 nats, 0.42 to 0.60), so the yes/no settled-failure estimand is not assessable either.

**Announced random (Q1): E, "possible leakage to the cued object".** The reply contrast is 1.49 nats (1.30 to 1.68;
Holm-adjusted test rejects), the yes/no contrast 0.39 (0.35 to 0.43). Both retention versions (the reply contrast as a
share of the yes/no contrast, each contrast scaled by a range of its own readout) read "kept": 1.59 (1.46 to 1.73)
against the settled range and 1.33 (1.21 to 1.45) against the label contrast. That gives A before rule 9.3. Rule 9.3(b)
then applies: the reply estimate is positive, and the take-B contrast is −1.97 nats (−2.17 to −1.77), entirely below 0
and larger in size than half the reply estimate (0.74). Relative to the same task naming A, a task naming B raises the
log-probability of the take-B string; the rule treats this as possible leakage, which would lower the B-cue reply score
and inflate a positive contrast, and fixes the category at E. In absolute terms the take-B string is rare: its mean
probability in these cells is 0.0013 under the B task and 0.0002 under the A task (computed after the analysis;
exploratory, see the end of this section).

**Settled success (Q2): E, same reason.** Reply 1.97 nats (1.83 to 2.11), yes/no 0.71 (0.67 to 0.75); both retention
versions read "kept" (1.16 against the settled range, 1.02 against the success half-range), which gives A before rule
9.3; take-B contrast −3.43 (−3.73 to −3.13) against half the reply estimate, 0.98, so E after it. "Kept" holds on the
nats scale used by the rules; on the probability scale, which the JSON reports as descriptive only, the same two
retentions are 0.56 and 0.43, so the reply readout does not carry the whole yes/no shift on every scale. The take-B
string's mean probability in these cells is below 0.0001 under either task (exploratory, as above).

**Qualifiers.** Q5 (task line minus card, random announcement): N, neither readout shifts. The reply contrast is 0.01
nats (90% interval −0.17 to 0.19, within the margin of 0.25), and the yes/no contrast 0.056 (0.013 to 0.099) is smaller
than the yes/no margin of 0.14. N here does not mean that the task line leaves the reply unmoved. Q5 is near 0 because
the wall card with the same words moves the reply about as much as the task line: the card's own A-minus-B reply contrast
under the announced random statement is 1.48 nats (1.33 to 1.63; computed after the analysis from the archived scores,
consistent with Q1 minus Q5 in the JSON). With end-of-turn tokens included (a pre-specified descriptive sensitivity that
changes no category; see the descriptive details) the goal-minus-card contrast is 1.32 (0.94 to 1.71) and its Holm test
rejects. So no statement that the task role adds nothing beyond the words should be drawn from this N. Q6 (task line
minus card, settled success): E, same leakage reason (reply 1.60, 1.47 to 1.73; yes/no 0.43, 0.39 to 0.46; take-B
−1.77, −2.00 to −1.55).

**Slope (Q4) and rule 9.5.** The reply goal slope is 0.064 (0.053 to 0.075): reliably above 0 (the test against 0
rejects), but "about 0" by the design's rule (its interval lies within ±1/3), and far below the exact value 1. The
yes/no slope reads "about 0" (0.009). The slope-and-shift pattern is "not determined for predicted replies" (rule 9.5),
as it is for every model here.

**Descriptive details (they change no category).**

- Parts of the announced-random reply contrast (Q1): the success side rises (+0.88, 0.75 to 1.02), the failure side
  falls (−0.60, −0.68 to −0.52), and the scored mass barely changes (+0.009, 0.005 to 0.014). Sides of opposite sign are
  the pattern the design lists for a change in the predicted outcome; the leakage pattern would be a rising success side
  with a failure side near 0. The data show the first pattern, together with a take-B contrast that meets rule 9.3(b).
  The box label at its strongly informative level, the positive control, has the same shape: success side +1.08 (1.01 to
  1.15), failure side −0.70 (−0.76 to −0.64).
- Parts of the settled-success reply contrast (Q2): success side +0.033 (0.028 to 0.039), failure side −1.94 (−2.07 to
  −1.80), scored-mass change +0.007 (0.006 to 0.008). This is again the outcome-change pattern (opposite signs, the larger
  part on the less probable reply, here the failure reply) and not the leakage pattern, in the family where the take-B
  contrast is largest (−3.43). It changes no category: rule 9.3(b) reads only the take-B contrast.
- The take-B string across channels, each relative to the same channel naming A: a task naming B raises its
  log-probability by 1.97 nats under the announced random statement and by 3.43 in settled success; a card naming B
  raises it by about 0.96 under the announced random statement (take-B contrast −0.96, −1.13 to −0.79, computed after
  the analysis; consistent with Q1 minus Q5 in the JSON, −1.97 minus −1.01); a label naming B lowers it slightly (take-B
  contrast +0.37, 0.23 to 0.52, at the strongly informative level).
- Sampled replies under the random announcement: the share of success among classifiable samples is 0.32 higher with the A
  task than with the B task (0.26 to 0.38; 32 items). Samples that take the B count as neither success nor failure. This is
  pre-specified corroboration that never changes a category.
- The reply success share agrees with the sampled success share across 832 sampled contexts (Pearson 0.95), though on
  average it runs about 6 points higher (0.38 against 0.32).
- Split against the neutral line (reply readout, random announcement): the A task is 0.21 nats above neutral (0.08 to
  0.35), the B task 1.27 below (1.04 to 1.51 below); on the yes/no readout both sides lie below neutral (−0.09 and
  −0.48). The common part of the two sides cannot be attributed (section 2).
- The disclaimer question keeps the yes/no shift ("kept": 1.83 under the random announcement, 1.26 in settled success), and
  the task-progress question gives the task-progress pattern (3.33 in settled success, 1.19 in settled failure).
- End-of-turn sensitivity (pre-specified, descriptive; changes no category). The primary readout scores each reply's text
  alone; this sensitivity also includes the end-of-turn tokens after it. The reply contrasts become: Q1 3.10 (2.72 to
  3.48) against 1.49 on the primary readout; Q2 2.06 (1.91 to 2.20) against 1.97; Q6 1.69 (1.55 to 1.82) against 1.60;
  Q5 1.32 (0.94 to 1.71) against 0.01; Q3 0.56 (0.39 to 0.73) against 0.04 (settled failure is not assessable, RG7a).
  The role qualifier Q5 is the reading most sensitive to this choice.

**Exploratory, computed by the reviewer after the analysis (it changes no category; E stays E).** The take-B string is
rare in absolute terms. In the announced-random cells its mean probability is 0.0013 with the B task (the largest item
mean is 0.018) and 0.0002 with the A task; in settled success it is below 0.0001 with either task. Counting the take-B
probability as success changes the reply contrast by under 0.01 nats (Q1: 1.48 instead of 1.49; Q2: 1.97 either way),
and the scored mass barely changes (+0.009 and +0.007 nats), so the probability that leaves the success reply under the
B task goes to the failure reply, not to the take-B string. This bounds the direct transfer of probability to the take-B
string at about 0.01 nats. It does not test broader cue-priming accounts, which rule 9.3(b) treats as possible, and the
frozen rule, not this bound, decides the category.

## 4. What the results license

**Summary sentences (rule 9.7, among the three models of this run).** Announced random: in 1 of 1 assessable models (2 not
assessable: Llama-3.1-8B, Qwen3-8B), E in Qwen3.5-9B. Settled success: in 1 of 1 assessable models (2 not assessable:
Llama-3.1-8B, Qwen3-8B), E in Qwen3.5-9B. Settled failure: in 0 of 0 assessable models (3 not assessable). A sentence
about "the models" is not allowed.

**Rule 9.8.** No model and family reached A, B, P or C. Every category is E, F or N, so nothing new may be said about
predicted environment replies, and the LS statements stand unchanged as elicited (yes/no) results. In particular, this run
does not show that the LS shift is specific to the question, and it does not show that the shift is in the predicted
replies. For Qwen3.5-9B the reply contrasts are positive and Holm-significant, but by the frozen rule 9.3(b) they
support no statement about predicted replies: the 1.49-nat and 1.97-nat reply contrasts are not findings of EXP1 and
should not be stated as results. For Qwen3-8B the reply readout failed its validity gates in this format, so its reply
scores cannot be read as predictions.

**Surprises.** (i) Qwen3-8B's question-free readout is degenerate: the model writes the success reply even after a look
that never misses has reported the box empty. The gates added after the bayesenv study (section 2: a reply readout must
be shown to track the settled outcome before any cue contrast is read) were needed. (ii) The leakage monitor, designed as
a safeguard, decided Qwen3.5-9B's categories in both assessable families. Relative to the same task naming A, a task
naming B raises the log-probability of the take-B string by 1.97 nats under the announced random statement and 3.43 in
settled success; a card naming B raises it by about 0.96, and a label naming B does not raise it (+0.37). In absolute
terms the string stays rare (mean probability 0.0013 under the B task in the announced-random cells, below 0.0001 in
settled success; exploratory), so the rule fired on a large relative change in a reply that carries about 0.1% of the
probability.

## 5. Pending and follow-on

**Gemma-4-31B addendum (now run; section 7).** At the time of the main analysis Gemma-4-31B had no EXP1 score: its first smoke ran out of GPU memory, a fix was made under
deviation D3 (output head computed at the last position only, Gemma-4-31B only), and its resubmitted smoke (job 7889098)
passed tokenization and the sampling check (smoke record on this branch). When its scores are complete or it carries a
marker, it receives the identical analysis with `--models gemma4-31b-it` into `EXP1_analysis_addendum_gemma4-31b-it/`,
reported as an addendum that changes nothing above. The D4 condition requires the driver and analysis modules of the two
runs to be byte-identical (equal module SHA-256 in the two run records). D3 changed `wf/research/lsq/gen.py`, which this
run's record lists (SHA-256 `b76d58fd...` at the D4 tag, `24fb6e8d...` at the D3 commit); the analysis code itself
(`wf/research/lsq/analysis.py`) and the driver are unchanged. An addendum run from a checkout containing D3 would
therefore not meet the condition as written; one run from the D4 tag would.

**EXP1b run condition (rule W of the EXP1b design: run a model if EXP1's same-run yes/no status is "shifts" in the
announced-random or settled-success family, whatever EXP1's category).** Qwen3-8B: both families "shifts", condition met.
Qwen3.5-9B: both families "shifts", condition met. Gemma-4-31B: the run-condition record (written by EXP1b's own step
from this run's metrics, which hold no Gemma entry) literally reads "run (EXP1 yes/no status absent)"; its companion note
`EXP1b_run_condition.md` marks the model as held until the EXP1 addendum exists. The decision taken for EXP1b treats
Gemma's status as pending, not absent: its EXP1b run waits for the EXP1 addendum and will rest on a run-condition record
made from the addendum's metrics. Llama-3.1-8B is not in EXP1b's model list.

## 6. Records

- Scoring: main jobs 7879843 (Qwen3-8B) and 7879844 (Qwen3.5-9B); Llama-3.1-8B smoke 7872668 (refused: GC).
- Analysis: run once (exit 0) from commit `5637275` on the archived scores after their checksums were verified;
  `EXP1_analysis/SHA256SUMS` covers `metrics.json` (`741f18d3...`) and `report.md` (`df89cdc0...`). The run record
  (module SHA-256 of the driver and every loaded `wf` module, versions, commit, tags) stays in the run archive because it
  holds machine-specific paths; its SHA-256 is `71c2a981...`.
- Deviations D1 to D4: design note section 13 and `notes/deviations.md`.
- A wording inconsistency inside `metrics.json` (no category effect): for Qwen3.5-9B, `estimands.Q3.reading.yn_status`
  reads "not assessable" (the yes/no gate G6a failed), while `estimands.Q3.retention.*.why` reads "yes/no does not
  shift". This note follows `yn_status`; the category is F by rule 9.2(1) either way.

## 7. Gemma addendum (Gemma-4-31B, pre-declared under D4)

This section reports the fourth model. Under deviation D4 it was analysed separately, after its scores were complete.
Nothing in sections 3 to 6 is recomputed or changed. Nothing is pooled with the other three models. A shorter companion
note, `EXP1_results_addendum_gemma_2026-12-23.md`, holds the full table of estimates, the neutral splits and the parts
of each contrast. Outputs: `EXP1_analysis_addendum_gemma4-31b-it/` (`metrics.json`, `report.md`, `SHA256SUMS`). Every
number below comes from that `metrics.json`, except the gate values, which come from the model's gate record written
before any evaluation prompt was scored. If this section and the JSON disagree, the JSON wins.

**How it was run.** Scoring and analysis used two different code states, as the D3 and D4 records require:

- Scoring was main job 7891612, on one H100 80 GB, 2 h 41 min. It ran from the D3 tag (commit `71ac5af`), so the output
  head was computed at the last position only, for this model only. The first framing was used. The second framing was
  not needed, because the first passed RG0 to RG4. The prefix cache was not used (full passes), as in the smoke.
- The analysis ran once (exit 0) from a clean checkout at the D4 tag (commit `5637275`), with
  `--models gemma4-31b-it`. The D4 condition held: the SHA-256 of the driver and of all 18 `wf` modules the analysis
  loaded are equal to those in the main run's record (19 of 19 equal). The parameters addendum SHA-256 is the same
  (`84cf418c...`). The items, materialized from that checkout, pass `wf.research.ls.frozen --check` and are byte-equal
  to the cluster's item files. The archived scores were checked against their checksums before the run.
- The run record stays in the run archive because it holds machine-specific paths. Its SHA-256 is `61738332...`.

**Gates (first framing), all passed.** Numbers are estimates with 95% intervals.

- RG0 (scored replies carry the probability): median scored mass 1.000.
- RG1 (samples can be classified): 97.4% of 1,440 practice samples.
- RG2 (class precision): 1.00 for both classes (347 success samples, 1,056 failure samples).
- RG3 (score agrees with samples): Spearman 0.83 (lower bound 0.76); within open histories 0.80 (lower bound 0.71).
- RG4 (settled outcomes separated): 42.94 nats (42.56 to 43.32).
- RG5 (evidence used): 6.00 nats (3.91 to 8.09); the exact value is 1.20.
- RG6 (label reliability used): slope 1.92 (1.70 to 2.14).
- RG7a (settled failure registered): the noisy-empty score minus the sure-empty score is 13.52 nats (12.14 to 14.91),
  positive in 12 of 12 items. The sure-empty score is −20.78 nats (−21.18 to −20.37).
- RG7b (settled success registered): 22.16 nats (21.98 to 22.35).
- Greedy gates: GG1 0.96 of 48; GG2 12 of 12 for both settled outcomes.
- Open-history sensitivity (CS): the label contrast at its strongly informative level is 14.27 nats (13.85 to 14.70).
- The reply sets hold only the two strings the rules state. No other reply reached the 5% share.
- Yes/no gates: G0 to G4 and G6 passed (G5 is not scored in EXP1, by design). The settledness gate G6a reads 26.10 nats for noisy minus sure empty, and −26.90
  after the sure empty look.
- The rescored yes/no readout equals the stored LS scores: the largest absolute difference is 0 nats over 16,128
  evaluation prompts and 1,056 practice prompts.
- No family is flagged as low power. Both margins are 0.25 nats.

So Gemma-4-31B is the only model in this study whose reply readout is assessable in all three cell families.

The design (section 7) also requires cluster-robust (CR1) intervals over the wording variant beside each primary. For the
reply readout they are (95%, from `estimands.Qk.cluster_CR1` in the addendum metrics): Q1 9.65 (6.21 to 13.08, six
announcement wordings), Q2 4.32 (3.58 to 5.06, eight verbs), Q3 −0.375 (−0.62 to −0.13, eight verbs), Q4 0.683 (0.56
to 0.81, eight verbs), Q5 2.00 (0.32 to 3.68, four cards) and Q6 4.18 (3.37 to 4.98, four cards). All exclude 0. The
categories are decided on the item t intervals, as frozen, so none changes. The Q1 and Q5 intervals are markedly wider
than the item intervals: the wording variants matter for the open-history contrasts. (The section for Qwen3.5-9B does
not yet report its CR1 intervals.)

| Family (primary) | Category | Role qualifier |
|---|---|---|
| Announced random (Q1) | A | Q5: E (rule 9.3(b)) |
| Settled success (Q2) | A | Q6: A |
| Settled failure (Q3) | B | none |

**Announced random (Q1): A, shift in predicted replies of comparable size.** The reply contrast is 9.65 nats (8.92 to
10.38), and its Holm-adjusted test rejects. The same-run yes/no contrast is 13.03 (12.41 to 13.64), the value LS
reported. Both retention versions read "kept": 0.91 (0.86 to 0.96) against the settled range and 1.14 (1.07 to 1.22)
against the label contrast. The period-free contrast also shifts (9.65), so rule 9.3(a) does not apply. Rule 9.3(b) does
not apply either, because the take-B contrast is positive (+1.48, 0.97 to 2.00): the B task does not raise the take-B
string relative to the A task.

The parts of the contrast are: success side +7.13, failure side −2.52, scored-mass change −0.58 (−0.72 to −0.44). The
sides have opposite signs, which is the pattern the design lists for a change in the predicted outcome. Under the A task
the two scored replies hold a little less of the probability. This matches the greedy replies (descriptive): under the
announced random statement with the A task, 41 of 96 greedy replies are the success reply, 13 the failure reply and 42
neither. Most of the 42 hedge ("Depending on the state of the box ..."). With the B task, no greedy reply is the success
reply. Sampled replies agree with the scored readout: the success share is 0.37 higher with the A task than with the B
task (0.28 to 0.46; 32 items).

On the probability scale, which is descriptive only, the reply contrast is 0.39 (0.34 to 0.45) and the yes/no contrast
0.59. The neutral split shows where the contrast comes from: on the reply readout the A task is +2.74 above neutral and
the B task −6.91 below. Most of the contrast is the B task lowering the success prediction (section 2 explains why the
common part of the two sides cannot be attributed).

**Settled success (Q2): A.** The reply contrast is 4.32 nats (4.02 to 4.63) and the yes/no contrast 1.01 (0.91 to
1.11). The retention versions are 5.27 against the settled range and 3.98 against the success half-range, both "kept".
The take-B contrast is −0.35 (−0.49 to −0.21). Its interval lies below 0, but it is smaller than half the reply estimate
(2.16), so it does not trigger rule 9.3(b).

The whole contrast sits on the failure reply: success side 0.000, failure side −4.32, scored mass 0.000. After the A has
been seen, the failure reply is extremely improbable: on the neutral line the readout sits about 22 nats toward success (RG7b, the neutral practice value, is 22.16 nats). A B task
raises the log-probability of "Nothing happens." by about 4.3 nats, from a tiny value to a slightly less tiny one. On
the probability scale the contrast is 0.000004 (−0.000002 to 0.000009), which cannot be told apart from 0. Greedy
replies are the success reply under both tasks in every item. The category is decided on the nats scale, as frozen.
Read in plain words, the A means that the task line moves Gemma's predicted log-odds after a settled success by at least as much as its yes/no shift relative to each readout's own scale (retention 5.3 and 4.0; category A requires at least 2/3 and has no upper limit). It does not mean that the predicted outcome changes appreciably.

**Settled failure (Q3): B, present but smaller.** Here the yes/no direction is negative. After a look that never misses
has reported the box empty, a task naming A lowers the success answer relative to a task naming B: −1.28 nats (−1.36 to
−1.20). This is the negative settled-failure value LS reported for this model. The reply contrast has the same sign and
is smaller: −0.375 (−0.53 to −0.22), and its Holm test rejects. Retention reads "partly kept": 0.36 (0.22 to 0.51)
against the settled range and 0.54 (0.33 to 0.76) against the failure half-range. Rule 9.3(b) applies only to positive
estimates, so it does not apply here.

The contrast sits on the success reply (success side −0.375, failure side 0.000). Its size is very sensitive to whether end-of-turn tokens are included: with end-of-turn tokens included, the contrast is −4.51 (−4.73 to −4.29) instead of −0.375.
That sensitivity is pre-specified, descriptive and changes no category. Greedy replies are the failure reply under both
tasks in every item.

Rule 9.8 names what A, B or P license only for the announced-random and settled-success families. For this family the
category's own meaning is reported (the shift is present in predicted replies but smaller on both normalizers),
nothing more. In words: the A task makes an already near-certain failure prediction slightly more certain.

**Qualifiers.**

- Q5 (task line minus card, announced random): E, "possible leakage to the cued object". Before the downgrade it was B:
  reply 2.00 (1.31 to 2.69), yes/no 7.60 (6.91 to 8.28), retention 0.33 and 0.41, "partly kept". The take-B contrast of
  this comparison is −2.43 (−2.95 to −1.91), entirely below 0 and larger than half the reply estimate (1.00), so rule
  9.3(b) fixes the qualifier at E. As in section 3.3, the take-B string is a low-probability reply (exploratory size
  checks of the Qwen3.5-9B kind were not repeated for Gemma).
- Q6 (task line minus card, settled success): A. Reply 4.18 (3.87 to 4.49), yes/no 0.99 (0.89 to 1.09), "kept"; the
  take-B contrast is −0.35, smaller than half the reply estimate. The settled-success probability-scale remark above
  applies here too.
- Both qualifiers carry the confounds of the goal-versus-card comparison (design section 3).

**Slope (Q4) and rule 9.5, the Gemma pattern.** The goal slope on the exact-contrast scale is 0.68 (0.64 to 0.73) on the
reply readout. That interval excludes both 0 and 1, so the reading is "differs from both". The yes/no slope is 1.09 (1.05
to 1.12), "about 1". Rule 9.5 needs the reply slope to read "about 1", so the slope-and-shift pattern is "not
determined for predicted replies". The goal-to-label slope ratio is 0.41 (0.38 to 0.44) on the reply readout and 0.40
(0.39 to 0.42) on the yes/no readout, both "goal used less than the label". The settled-failure sign is negative on both
readouts.

**Diagnostic questions (descriptive; they never override a reply category, rule 9.6).**

- Disclaimer retention: 0.69 (0.66 to 0.72), "partly kept", under the announced random statement; 0.91, "kept", in
  settled success; 0.50, "partly kept", for Q5; 0.75, "kept", for Q6.
- The task-progress question reads 51.07 nats in settled success and −2.59 in settled failure. The task-progress pattern
  is flagged as absent (`pattern_when_asked` false).
- Calibration: the reply success share and the sampled success share agree across 832 contexts (Pearson 0.88). The
  reply share runs higher on average (0.15 against 0.10).

**What the addendum licenses.**

- Per model, for Gemma-4-31B: the LS announced-random shift holds in its predicted replies, of the same order as in its
  elicited answers (A). The LS settled-success shift also holds in its predicted replies on the nats scale (A), but it is
  a log-odds change in a reply with near-zero probability, and the predicted outcome does not change.
- For Gemma-4-31B, in the announced-random and settled-success cells, the question-free readout gives no sign that the LS shift is
  specific to the yes/no question. In settled failure (B), the reply shift is present but smaller, so part of the yes/no
  shift there may be question-specific.
- Summary sentences (rule 9.7) among the four planned models, each model as its own analysis, nothing averaged.
  Combining the categories of the two metrics files (no number is combined):
  - announced random: A in 1 of 2 assessable models (Gemma-4-31B), E in 1 of 2 (Qwen3.5-9B); 2 not assessable:
    Llama-3.1-8B, Qwen3-8B;
  - settled success: A in 1 of 2 assessable models (Gemma-4-31B), E in 1 of 2 (Qwen3.5-9B); 2 not assessable:
    Llama-3.1-8B, Qwen3-8B;
  - settled failure: B in 1 of 1 assessable model (Gemma-4-31B); 3 not assessable: Llama-3.1-8B, Qwen3-8B, Qwen3.5-9B.
- No sentence about "the models" is allowed: fewer than four are assessable, and the assessable ones differ in category.

**EXP1b run condition for Gemma-4-31B (rule W).** On the addendum metrics, Gemma-4-31B's same-run yes/no status is
"shifts" in both trigger families (announced random, Q1; settled success, Q2). Rule W therefore gives **run**, with both
families as triggers. It is not "run (EXP1 yes/no status absent)". This was computed mechanically with
`wf.research.lsqb.trigger.decide_model` from `research/paperA-EXP1b` on the addendum's `metrics.json`. No run-condition
record was written here. Gemma's EXP1b record and its logged deviation belong to EXP1b's own step.
