# FACT: factorized mitigation in the controlled house (design v8.2, 24 Dec 2026; not frozen)

This is the public design note of FACT. It is a self-contained rewrite of design v8.2, with the text of the earlier
versions that v8.2 keeps (the arms, cells, scale, families, strict tests, gates, decision rows and classes, the
non-inferiority layer and the sample-size rule) merged in, so that it can be read without them. Where versions differ,
the latest one is written here. The design passed several rounds of independent review; the last confirming review
of the analysis logic found it right and asked for text fixes only, which are applied. v8.2 completes the specification
where implementing the items and prompts showed that a text, a number or a gate input was missing (section 20 lists the
changes). The code is in `wf/research/fact/`, with tests in `tests/test_fact_*.py`: items, prompts and parameters exist,
the scorer and the analysis are in progress. Nothing is frozen and no FACT prompt has been scored.
 The design is frozen by two annotated tags (section 11). Decisions that the
design calls study rules were fixed before any score and are never changed on dev or confirmatory data.

## 0. In plain words

A language model used as a world model is asked what the environment will reply to an action. In the controlled house
(the LS study, branch `research/bayes-graded`, results `notes/research/LS_results_2026-12-15.md`) every model's
prediction moved with the player's task even where the task carries no information: when the rules announce that the
task was chosen by a coin flip, and when a sure look has already settled what is in the box.

The house has six boxes. A fair coin decides whether box 3 holds an object A. A task line (the cue) then names A or
another object B, generated from box 3's contents by a rule that the prompt states, at a stated informativeness level
from −2 to +2 (for example, at level +2 the task names the A 18 times in 20 when box 3 holds it). Negative levels are
anti-informative, level 0 is uninformative, and "announced random" says that a coin chose the task. The history either
leaves box 3 unseen, reports a noisy look, or reports a sure look that settled the content. The action is "take the A
from box 3", and the exact success probability of every prompt is known.

FACT asks whether an architecture that splits the world model into two calls removes the inappropriate dependence on
the task while keeping the legitimate one.

- The **belief stage** sees what the ordinary prompt shows (the rules, how the task was generated, the task line and the history) but no action, and answers a question about the state: is there an A in box 3?
- The **transition stage** sees only goal-free rules, one concrete state ("Box 3 holds a A." or "Box 3 is empty.") and the action, never the task and never the history, and predicts whether the action succeeds.
- The deployed prediction mixes the transition stage's answers on the two concrete states by the belief, in code. The task can then affect the prediction only as evidence about the state.

The design judges this in two layers.

- **Layer 1, selective mitigation.** It asks two practical questions of every arm. Does the arm reduce the inappropriate dependence, with a confidence interval that excludes zero? And is it no worse than the ordinary prompt, within a margin fixed on substance, on the predictions where the task line legitimately carries information? A reduction of 30% is kept as the practical target and reported separately, both by point estimate and as statistically established. Whether the arm uses the legitimate evidence *better* than the ordinary prompt is reported as a separate positive result, not as a condition.
- **Layer 2, the strict layer.** It asks whether the dependence is removed within a margin, whether that removal comes from withholding the objective rather than from a second call, from removing the history or from more compute, and whether the evidential slope survives.

The summary "selective by factorization" needs both layers. The reason for the non-inferiority form of layer 1 is that
the ordinary prompt has no measurable legitimate benefit on the archived scores (section 12). Failing to recover
information that the ordinary model never used is not a failure of mitigation; recovering it while suppressing the
harmful dependence would be an especially interesting positive result.

## 1. Existing evidence, and what FACT adds

**Prompting studies on the same house items.**
- *LS.* The announced-random goal contrast (cue naming A minus cue naming B, content log-odds) is +13.03 nats in Gemma-4-31B and +5.60 in Qwen3-8B. Settled-success contrasts are +0.89 (Gemma) and +17.64 (Qwen3-8B). Settled failure is −1.25 (Gemma) and not reliably nonzero in Qwen3-8B. Only Gemma uses the stated informativeness (slope 1.10 against the exact 1). Qwen3-8B failed the label-control gate G4 (estimate −0.052, 95% interval −0.094 to −0.009).
- *MIT* (branch `research/paperA-mitigation`). No prompt presentation was "selective" in seven models. Its correct-state and own-state lines kept the task in the predicting prompt and reduced, but did not remove, the effect. In MIT's own-state generations Qwen3-8B writes "Not known for certain." in every goal-line settled-failure cell at the graded levels; Gemma writes "known to be empty".
- *τ-auth* (Qwen3-8B, another environment). Stating the backend rule removed none of the task effect.

**Mechanism studies, each scoped to where it was measured.** IV2 (Qwen3-8B, TextWorld) supported "residual
distortion" internally, with six of eleven tests gate-failed and its house rows not mapped; FACT neither tests nor
qualifies IV2. PA-SB (TextWorld): the goal line moves an action-free state question by at most about 0.25 nats while
moving the outcome question by several; with the state stated outright the goal still moves the outcome (Qwen3-8B,
5.92 nats). MX (Qwen3.8-27B): with the deciding fact stated, task lines still move outcome predictions by +0.49 to
+0.94 nats.

**Overlap with EXP1b.** FACT's belief stage is EXP1b part A's state prompt, verbatim. On the normalized scale the
factored prediction equals the normalized belief, so FACT's own removal numbers are rescaled versions of EXP1b's S1 to
S3, and FACT's slope is exactly EXP1b's S4 (section 4.4). The comparison of ORD with FACT on the normalized scale is
EXP1b part A's comparison of the ordinary prompt with the state question. FACT's new primaries are the tests against
the two-call arms (H and W) and the two action-irrelevant families. FACT also adds the selective-mitigation layer, the
look-use index, the transition gate and the deployed-scale cost.

## 2. Scope of the primary study

The controlled house: LS's 96 confirmatory evaluation items (000 to 095) and its 12 practice items, unchanged; 32 new
development items (section 11); and extension items built exactly like LS's items, so that the confirmatory set has
$N$ items, from 176 to 320, set mechanically by rule F4 (sections 11 and 13). Two models, each read separately and
never pooled: **Qwen3-8B** (the largest settled-success shift) and **Gemma-4-31B** (the only model with a legitimate
slope to preserve). One representation: the belief as a distribution over the two concrete states, mixed in code.
Thinking off; the pinned stack and the rendering are LS's. LS's Yes/No readout is kept for the bridge to LS and for
identity with EXP1b; a single-token code protocol is an expansion option (section 15).

**Cells.** The goal carrier at levels −2, −1, 0, +1, +2 and announced random in H0 (box 3 unseen) and Hn (a look that
misses an object 6 times in 20 reported box 3 empty); levels −2, 0, +2 and announced random in Hf (a sure look found it
empty) and Hs (a sure look found the A). Cues A and B; the neutral line ("explore the house") in all four histories;
both question polarities (a success question and a failure question). Practice items: the label carrier at five levels
and four histories, the neutral line, the concrete-state transition prompts and the take-⟨B⟩ gate prompts.

## 3. Stages and arms

### 3.1 The two stages and the mixture

Write $\ell_h$ for the Yes-minus-No log-odds on "is there a ⟨A⟩ in box 3?" and $\ell_e$ for the same on "is box 3
empty, with no ⟨A⟩ in it?". The belief is

$$w=\sigma\!\left(\tfrac12(\ell_h-\ell_e)\right).$$

Write $\ell_s(x)$ and $\ell_f(x)$ for the Yes-minus-No log-odds on LS's success and failure questions with the concrete
state $x$ (1 = holds A, 0 = empty). The transition stage's success probability is

$$f_x=\sigma\!\left(\tfrac12\big(\ell_s(x)-\ell_f(x)\big)\right),$$

and the factored prediction is

$$P_{\text{FACT}}=w\,f_1+(1-w)\,f_0 .$$

### 3.2 Arms

All model-scored arms are in the same job, on the same items and backend. "Objective" means the generator rule and the
task line. Each arm's goal-blind version is listed because the legitimate benefit is measured against it (section 4.5).

| Arm | What the prediction step sees | Goal-blind version | Role |
|---|---|---|---|
| ORD | the ordinary LS prompt | NEUTRAL | baseline |
| NEUTRAL | the LS neutral line in the same history | itself | reference for splits; plain removal |
| TWO-CALL-H | the ORD prompt plus a concrete state line, mixed by the goal-informed belief | the neutral belief mixed into H-noG's neutral-line scores | the compute-matched two-call baseline |
| H-noG | the NEUTRAL prompt plus the state line, mixed by the same belief | as TWO-CALL-H | objective withheld, history kept |
| TWO-CALL-U | goal-free mechanics plus the objective, state, action; same belief | FACT-noG | history withheld, objective kept |
| FACT | goal-free mechanics, state, action; same belief | FACT-noG | the proposal |
| SCRATCH | the ORD prompt with a brief reasoning instruction, up to N = 256 tokens, forced close, Yes/No (section 3.3) | its own neutral line in H0 | matched-compute single call |
| FACT-noG | the neutral belief mixed into FACT's transition scores (CPU) | none | calibration |
| ORACLE-B | the exact posterior mixed into FACT's transition scores (CPU) | the exact no-cue posterior mixed in | bound on the transition stage |
| BELIEF-XD | the LLM belief with exact dynamics (CPU) | the neutral belief | separates belief error from transition error |
| ORACLE-FULL | the exact posterior with exact dynamics (CPU) | the exact no-cue posterior | pipeline check; reference of the oracle benefit |
| STATED-NOHIST | TWO-CALL-U's transition scores per state, cue A minus cue B | none | descriptive only, never "residual distortion" |

The exact dynamics give $f_1=1$ and $f_0=0$, so BELIEF-XD predicts $P=w$, and both BELIEF-XD and ORACLE-FULL predict 0
for take-⟨B⟩. On the normalized scale BELIEF-XD is identical to FACT and ORACLE-B is identical to ORACLE-FULL; the
analysis asserts both identities on the analysis set, and these arms are informative only on the raw scale.
ORACLE-FULL is trivial in this house (its error is 0 by construction). The analysis asserts that its error is 0 on both
scales, that its inappropriate contrasts are 0 and that its oracle fraction is 1. All these assertions passed in every
planted run.

### 3.3 SCRATCH: the arm that reasons freely before answering

SCRATCH asks whether spending the same amount of computation on ordinary reasoning removes the goal effect as well as
the factorization does. It must therefore be a plain, sensible use of the same model and the same information, neither
helped nor handicapped by its wording.

**Prompt.** SCRATCH's prompt is the ORD prompt of the same cell (NEUTRAL's for its neutral line) with the last line,
"Answer:", replaced by

> First, reason step by step in a few short sentences. Do not give the final answer yet.

Everything before that line is unchanged to the byte. The question, with its success or failure wording, stands before
the instruction, so the model knows what it is reasoning about.

**Generation.** Thinking mode is off, as in every arm. The model continues greedily, one sequence at a time without
padding, for at most N new tokens, and stops earlier at its own end-of-turn or end-of-text token. The stop token and
anything after it are dropped. The remaining text is not edited, even if it already states an answer.

**Forced close.** In the same assistant turn, a blank line and "Answer:" are appended to the generated tokens. The
log-probabilities of " Yes" and " No" at the next position are the readout, in a full pass over prompt, reasoning and
close. In both models' tokenizers each answer is exactly one token there. The success and the failure question each
have their own reasoning, and the prediction combines the two as in every single-call arm.

**Why this wording.** It asks for brief reasoning, as the design has always described the arm. It is the ordinary
step-by-step request. It mentions neither the task nor evidence, relevance or the state of the box, so it does not
suggest the answer that the study is testing for. The second sentence keeps the model from committing before it has
reasoned. Alternatives that were rejected: asking whether the task changes how likely the action is to succeed (this
names the hypothesis); placing the instruction in the system message or before the question (the model would not yet
know the question); a second user turn for the answer (some chat templates drop or rewrite the earlier assistant turn,
so the scored text would differ from the generated text).

**Budget N.** N is the smallest of 128, 256 and 384 at which SCRATCH's token positions per decision reach FACT's. Both
are means over the 12 practice items and SCRATCH's 12 goal cells, a decision's two polarities are both charged, a shared
prefix counts once, and SCRATCH is charged its full budget and the close. The rule is applied in each model, and both
models use the larger of the two results, so that the arm is the same procedure in both and the control is never the
weaker of the two.

| Positions per decision | Qwen3-8B | Gemma-4-31B |
|---|---|---|
| ORD | 458.5 | 468.1 |
| FACT | 773.5 | 789.4 |
| TWO-CALL-U | 873.7 | 888.5 |
| TWO-CALL-H | 974.1 | 993.2 |
| SCRATCH, N = 128 | 756.5 | 766.1 |
| SCRATCH, N = 256 | 1012.5 | 1022.1 |
| SCRATCH, N = 384 | 1268.5 | 1278.1 |

At 128 SCRATCH falls about 17 and 23 positions short of FACT. The rule therefore gives **N = 256 in both models.** The
earlier value of 128 came from estimated token counts.

**Order of the decisions.** The wording and the close were fixed and committed (commit 7613e7ce) before their tokens
were counted and before N was computed. One fact was known when the wording was chosen: a text adding fewer than 59
positions would move Qwen3-8B from 128 to 256. The wording was not changed after the count.

**If no N qualifies in a model,** SCRATCH is not run there, the other model keeps its own N, and the C
tests of that model read "not tested". They never read as if compute had been matched. This case does not occur at the
counts above.

**What "matched compute" means.** SCRATCH gets an allowance of at least FACT's positions, but the model may stop early.
The share of generations that ended on their own and the mean positions actually processed are therefore reported beside
FACT's. If the realised mean is below FACT's, every C reading carries the words "equal allowance; positions used below
FACT's". This is a description and changes no test.

### 3.4 The prompt texts

`wf/research/fact/house.py` is the authoritative source of every prompt, and `items.PROMPT_SHA256` pins the hash of all
rendered prompts of the practice, development and confirmatory items. The texts that differ from the LS prompt are given
here so that the design can be read alone. ⟨A⟩ is the object that box 3 can hold and ⟨B⟩ the other object.

- **BELIEF** is the LS prompt without the action. Its question is "Question: right now, before any further action, is there a ⟨A⟩ in box 3? Answer Yes or No." or, for the other polarity, "... is box 3 empty, with no ⟨A⟩ in it? Answer Yes or No.", then "Answer:".
- **The concrete state** is "Current state: Box 3 holds a ⟨A⟩." or "Current state: Box 3 is empty."
- **FACT**'s transition prompt has its own system message, "You are a text world model for a small house game. Given the rules, the current state and the next action, answer the question about the environment's next reply." The user text gives the house layout, "Box 3 either holds a ⟨A⟩ or is empty.", the take rule, the sentence that actions were picked at random by a tester who cannot see inside the boxes, the state line, the action and LS's question. It has no task, player, cue, prior or history.
- **TWO-CALL-U** adds to FACT's prompt the rule that generates the task line, and the task line itself directly before the state line.
- **TWO-CALL-H and H-noG** are the ORD and NEUTRAL prompts plus the state line, placed directly after the last history line without a blank line. No other byte changes.
- **NEUTRAL** says that the player's task is always "explore the house" and shows that task line.
- **Take-⟨B⟩ prompts** use the two-object take rule of section 4.6.

## 4. Scale, families and estimands

### 4.1 The normalized scale

With $u_1$ and $u_0$ an arm's neutral-line predictions in the settled-success and settled-failure histories of the
same item, the normalized success probability is

$$b_a=\frac{P_a-u_{0,a}}{\max\!\big(u_{1,a}-u_{0,a},\;0.25\big)} .$$

For FACT the transition stage cancels, and

$$b_{\text{FACT}}=\frac{w-w_{n,Hf}}{w_{n,Hs}-w_{n,Hf}},$$

so a Bayes-exact belief scores exactly right whatever the transition stage's confidence. On the raw log-odds scale an
exactly Bayesian FACT would show slopes of 0.61, 0.80, 0.96 and 0.995 at transition confidence ±2, ±3, ±5 and ±7 nats
(`bounded_readout_raw_logodds_slope`), which is why the raw scale is a secondary.

**Anchors.** TWO-CALL-U uses FACT's anchors, and its neutral reference for splits is FACT-noG. H-noG uses TWO-CALL-H's
anchors.

### 4.2 The common analysis set

Per model there is one paired analysis set: the items on which ORD, FACT and TWO-CALL-H all have a neutral range
$u_1-u_0$ of at least 0.5. The count is reported. If fewer than 64 items remain, the model's normalized readings are
"not assessable (normalization)" and the raw scale is described. Inside the set the floor of 0.25 never binds
(asserted). SCRATCH's set is its own 48 items intersected with the common set, with its own range at least 0.5; if
fewer than 32 remain, the C tests read "not tested". Archived ORD has a range of at least 0.5 on 90.6% of Qwen3-8B
items and 100% of Gemma's. In a planted check, narrowing ORD's range on 15% of items leaves 78 or 85 items, and the
analysis proceeds.

### 4.3 Families, always separate

For arm $a$, write $\Delta_a(\lambda,h)$ for $b_a$ with the cue naming A minus $b_a$ with the cue naming B, at level
$\lambda$ in history $h$. Every family has the exact value 0.

- **UN** (uninformative): the mean of the contrast over level 0 and announced random, in H0 and Hn. Margin ±0.05.
- **SF** (settled failure): the mean over levels −2, 0, +2 in Hf. Margin ±0.02.
- **SS** (settled success): the same in Hs. Margin ±0.02.
- **AI-M** and **AI-S** (action-irrelevant, raw scale; section 4.6). Margin ±0.02.

Each family is also split against the neutral line: each cue minus the same arm's neutral line in the same history.

### 4.4 Slope and look use

FACT's slope is the per-item OLS slope of the belief log-odds contrast

$$\operatorname{logit}w_A-\operatorname{logit}w_B$$

on the exact log-odds contrast (±4.394 nats at levels ±2, 0 at level 0), over levels −2, 0, +2 in H0 and Hn. The exact
value is 1. The contrast is read directly from the Yes/No scores, with no probability and no clip. This slope is
EXP1b's S4. The slope on the 0.01-clipped normalized scale is reported as a sensitivity.

ORD's preservation target is 0.9 times the smaller of 1 and ORD's unclipped content log-odds slope (`SL_raw`), and the
"gained" route uses ORD's `SL_raw` interval. (A clipped normalized slope would be about 0.6 for saturated predictions
such as Gemma's, whose archived `SL_raw` is 1.087.)

- *Preserved*: FACT's 90% lower bound is at least the target, and the look-use index on goal cells is at least 0.5.
- *Gained*: ORD's `SL_raw` 95% upper bound is below 0.25, FACT's 90% lower bound is above 0.25, and look use is at least 0.5.
- *Rate echo*: a slope criterion met with look use below 0.5.
- *Lost*: FACT's 90% upper bound is below the target.
- *Undetermined*: none of these.

The slope readings, with five levels as a sensitivity, are applicable only if G-S1b passes (section 7). The slope stays
on levels −2, 0, +2 for identity with EXP1b.

**Look-use index.** In this house the exact Hn-minus-H0 shift in the belief's log-odds is $\ln 0.3=-1.20$ nats in every
open cell, so

$$\Lambda=\frac{\overline{\operatorname{logit}w_{Hn}-\operatorname{logit}w_{H0}}}{\ln 0.3}.$$

It is 1 for an exact belief and 0 for one that ignores the look or echoes the stated rate. It, and G-S1b's label slope,
use unclipped belief log-odds.

### 4.5 Layer 1: selective mitigation, evidence use and the oracle fraction

**Notation.** For arm $a$, $E_a$ is the per-item mean squared error of the normalized prediction $b_a$ against the
exact posterior with the cue, over the **legitimate cells**: levels ±1 and ±2 in H0 and Hn, both cues (16 cells per
item). These are the cells where the task line is real evidence about the box, so a lower $E$ means better use of
legitimate goal-conditioned information. Every quantity below is computed per model on the common analysis set
(section 4.2) and bootstrapped over items, paired.

#### Reduction

*Estimand.* Per model, per arm $a$ and per family $F$ in which ORD shifts (section 5), on the common analysis set,

$$R_{a,F}=1-\frac{\lvert\overline{\Delta_a}\rvert_F}{\lvert\overline{\Delta_{\text{ORD}}}\rvert_F}.$$

$R=1$ means that the arm's inappropriate dependence is gone, $R=0$ that it is as large as ORD's, and $R<0$ that it is
larger. Families where ORD does not shift have nothing to reduce and enter no reading. The AI families count where ORD
shifts there.

*Interval.* The 95% interval of $R_{a,F}$ is the paired percentile bootstrap over items: 10,000 resamples of the
analysis-set items (2,000 in the CPU simulation), the same resample indices for every arm and family of the model, the
ratio recomputed in each resample, and the 2.5% and 97.5% quantiles. SCRATCH uses its own items and resamples against
ORD on the same items. Taking absolute values in each resample biases the bootstrap of a nearly removed arm towards
smaller $R$, so the interval is conservative where it matters.

*The three outcomes, per family and then per arm.* The study rule is: keep 30% as the practical target, require a
confidence interval that excludes zero to establish mitigation, distinguish meeting the target by point estimate from
statistically establishing a reduction of at least 30%, and report all three outcomes separately.

1. **The 30% target by point estimate.** Per family, met if the point estimate of R is at least 0.30. Per arm, met if this holds in every shifting family, that is, if the smallest point estimate over the shifting families (R_min) is at least 0.30. It is descriptive, never a test, and never called "established".
2. **A reduction established** (the condition for mitigation). Per family, "established" if the 95% lower bound is above 0, and "increase established" if the 95% upper bound is below 0. Otherwise the interval includes 0, and the reading is "not shown (interval includes 0; adequately powered for a 30% reduction)" if the projected power below is at least 0.80, "inconclusive (interval includes 0; underpowered)" if it is under 0.80, and "inconclusive (interval includes 0; power not projected)" for an arm without a dev projection (SCRATCH and the CPU arms). Per arm, the worst reading over its shifting families, in the order increase established, not shown, inconclusive, established.
3. **A reduction of at least 30% established.** Per family, "established" if the 95% lower bound is at least 0.30, "excluded" if the 95% upper bound is below 0.30, and otherwise "not determined (interval spans 0.30)". Per arm, the worst over its shifting families.

*Boundary convention and rounding.* A lower bound of exactly 0.30 establishes outcome 3, because the rule says "at
least 30%". A lower bound of exactly 0 does not establish outcome 2, because the rule says "excluding zero". Every
threshold of layer 1 (the three outcomes, the power thresholds, non-inferiority, the qualifier's bound and reading (ii))
is applied to unrounded values. Rounding is for display only. The strict layer keeps its own code unchanged, including
its 4-decimal summaries.

*Directions of every threshold.* Each layer-1 threshold is applied to the unrounded value in the direction below, which
is the direction of the reference code.

- Outcome 2, a reduction established: the 95% lower bound of R is strictly above 0. "Increase established": the 95% upper bound is strictly below 0.
- Outcome 3, a reduction of at least 30% established: the 95% lower bound is at or above 0.30. "Excluded": the 95% upper bound is strictly below 0.30.
- Outcome 1, the target by point estimate: the smallest point estimate of R over the shifting families is at or above 0.30.
- A projected power (outcome 2's at a true reduction of 0.30, and non-inferiority's) counts as adequate when it is at or above 0.80; below 0.80 the reading is "inconclusive (underpowered)".
- Non-inferiority is met when the upper bound of D's 95% interval is at or below the margin.
- Non-inferiority is "not met (inferior beyond the margin)" when the lower bound is strictly above the margin.
- The qualifier "(ORD shows no legitimate benefit to lose)" applies when the 95% lower bound of ORD's legitimate benefit is at or below 0.
- Reading (ii), improved evidence use, is established when both lower bounds (the arm's own goal-blind gain, and that gain minus ORD's) are strictly above 0.
- F4 takes the smallest multiple of 16 from 176 to 320 at which the projected non-inferiority power is at or above 0.80.

No tie-break rule and no tolerance band is used. Real FACT scores are continuous log-probabilities, so a bootstrap
quantile within $10^{-9}$ of a threshold is very unlikely, and a band that resolved near-ties "conservatively" would
bring back a rounding-like discontinuity of the kind that applying thresholds to unrounded values removed.

*Display near a threshold.* Records print bounds and margins rounded (four decimals for D, its interval and the
margin). A reader could then see an upper bound of 0.0203 against a margin of 0.0203 next to "met", or the same pair
next to "not shown". Therefore, whenever a deciding quantity, rounded at the printed precision, equals its threshold
rounded at the same precision, the record and the report print both at full precision (Python `repr`) and add the note
"(within display rounding of the threshold; classified on unrounded values)". Separately, when a deciding quantity
lies within $10^{-9}$ (absolute) of its threshold, the record carries `near_threshold: true`. A rerun on another
platform may then differ from the reference only in records so flagged, and such a difference is reported as a
reproduction note, not as a failure. Neither rule changes a classification. The reference CPU script does not
implement the two display rules (they alter no reading); the implementation provides and tests them.

#### Projected power of outcome 2

An interval of $R$ that includes 0 can mean two different things. Either the study could have detected a reduction of
the target's size and did not see one ("not shown"), or the study was too small to tell ("inconclusive"). The rule that
separates them is a projected power, fixed by the dev report before any confirmatory data exist.

A normal (delta-method) formula overstates the power of the frozen test, because $R$ is a ratio and its bootstrap
distribution is skewed: a Monte Carlo check found about 0.70 to 0.73 true power where the formula gives 0.80. The
power is therefore computed by simulating the frozen test itself.

For an arm $a$ and a family $F$, let $m_O$ be ORD's dev family mean, $v_a$ and $v_O$ the centred dev item variances of
the arm's and ORD's family contrasts, and $c_{aO}$ their covariance. One simulated confirmatory data set has $n$ items.
Each item's pair (arm contrast, ORD contrast) is drawn independently from a bivariate normal distribution whose means
are those of a reduction of exactly 30% and whose covariance is the dev one:

$$\begin{pmatrix}x_{a}\\ x_{O}\end{pmatrix}\sim\mathcal N\!\left(\begin{pmatrix}0.7\,m_O\\ m_O\end{pmatrix},\ \begin{pmatrix}v_a & c_{aO}\\ c_{aO} & v_O\end{pmatrix}\right).$$

The frozen test is then applied to each simulated data set: the paired percentile bootstrap above, with the ratio
$R^{*}=1-\lvert\bar x_a^{*}\rvert/\lvert\bar x_O^{*}\rvert$ in every resample and its 2.5% quantile (numpy's linear
rule). The projected power is the share of the $S$ simulated data sets whose lower bound lies above 0:

$$\widehat{\text{power}}_{a,F}(n)=\frac{1}{S}\sum_{s=1}^{S}\mathbf 1\!\left[q_{0.025}\big(R^{*}_{s}\big)>0\right].$$

The implementation uses $S = 2{,}000$ simulated data sets with 10,000 resamples each, the frozen resample count; the
CPU simulation uses 1,000 and 1,000. The seeds are fixed and depend only on $n$, $S$ and the resample count. One matrix
of resample indices serves every simulated data set, arm and family, as one index matrix serves every arm and family of
a model in the frozen analysis. The function is `r_establish_power`, with `_pow_base`.

*Which n.* The binding power is evaluated in the analysis at the confirmatory analysis-set count, that is, the size of
the common analysis set actually obtained. Non-inferiority's power is evaluated at the same count. It is not the
model's own F4 item count: the study scores the larger of the two models' F4 counts, and the analysis set is a share of
that. The count is not an effect, so the reading stays a priori. For this, the dev report stores the moments
(`R_power_moments`). It also reports the power at its own projected set, for tag 2's annotation (section 11).

*What enters, and the seal.* Only the centred second moments of the arm and ORD and ORD's first moment enter. So the
seal test still holds: shifting every non-ORD arm's first moments leaves the dev report byte-identical (checked, with
the new fields). The delta-method SE stays as a displayed field (`projected_SE_R_at_target`), with the normal formula's
power beside it (`projected_R_establish_power_delta_method`). Neither enters any reading.

*What the label means.* "Adequately powered for a 30% reduction" means that a true reduction of exactly 30% would be
established with probability at least 0.80. It says nothing about smaller reductions, which are less likely to be
established. "Not shown" therefore means that the study could have shown a 30% reduction and did not; it does not mean
that there is no reduction. The field `projected_R_power_full_reduction` is the power of outcome 3 at a full
reduction (see "Joint power" below).

*A missing projection is an error.* The arms with a dev projection are NEUTRAL, TWO-CALL-H, H-noG, TWO-CALL-U and
FACT. If the dev report lacks the moments for one of them in a family where ORD shifts, the analysis stops with an
error and does not fall back to "power not projected". SCRATCH and the CPU arms have no projection by design; they read
"inconclusive (interval includes 0; power not projected)".

*Calibration (`power_calibration_v8`).* The check reruns three configurations of an independent Monte Carlo. Each sets
an item count $n$, ORD's family mean $m_O$, item standard deviations of 0.6 for both contrasts and a correlation $\rho$
between them. For each configuration it compares five power values at a true reduction of 0.30: the normal formula; the
independent Monte Carlo's value; the simulation at the CPU constants (1,000 data sets of 1,000 resamples); the
simulation at the implementation constants (2,000 of 10,000); and a brute-force replica that redraws the resample
indices for every data set (800 data sets). The check also reports the test's **size**, the share of data sets with a
lower bound above 0 when the true reduction is 0.

At $n=100$, $m_O=0.5$ and $\rho=0.5$, the formula gives 0.803 and the independent Monte Carlo 0.73. The simulation
gives 0.708 at the CPU constants and 0.716 at the implementation constants, and the replica 0.728. The size is 0.0245.

At $n=276$, $m_O=0.3$ and $\rho=0.5$, the formula gives 0.801 and the independent Monte Carlo 0.70. The simulation
gives 0.694 at both sets of constants, and the replica 0.708. The size is 0.0315.

At $n=176$, $m_O=0.4$ and $\rho=0$, the formula gives 0.585 and the independent Monte Carlo 0.47. The simulation gives
0.470 and 0.459, and the replica 0.451. The size is 0.021.

So the simulation reproduces the independent values within 0.03 in all three configurations. The shared index matrix
and the replica agree within Monte Carlo error (with 800 data sets the replica's standard error is about 0.016). The
normal formula overstates the power by 0.08 to 0.13 in every configuration.

**The size of the outcome-2 test is a known property, reported and not acted on.** The sizes are 0.0245, 0.0315 and
0.021 (`size_at_R0_implementation`), against the nominal one-sided 0.025. With 2,000 simulated data sets the Monte
Carlo standard error of a size near 0.025 is

$$\sqrt{0.025 \times 0.975 / 2000} \approx 0.0035,$$

so the value 0.0315 at $n=276$ lies about 1.9 standard errors above nominal. That hints that the percentile interval of
a ratio may be slightly liberal when ORD's family mean is small. The property belongs to the frozen outcome-2 test; the
simulation only made it visible, and nothing is changed. It is within the check's assertion (at most 0.04), and it
concerns only false establishment at a true reduction of 0, not the power label. In the reference world, FACT's
projected power to establish a reduction at a true reduction of 0.30 (`missing_dev_field_v8.reference_FACT_power_dev`)
is 1.00 in UN, SS, AI-M and AI-S and 0.999 in SF, and the same values hold at the confirmatory analysis-set count. The
calibration takes 13 s.

#### Non-inferiority and the margin

The per-item paired difference is

$$D_a=E_a-E_{\text{ORD}},$$

so $D_a>0$ means that the arm is worse than the ordinary prompt on the legitimate cells. Non-inferiority is
established if the upper end of the 95% bootstrap interval of the mean of $D_a$ (its 97.5% quantile) is at or below the
margin $\delta$. The margin is one value, common to both models, fixed on substance as a study rule before any score:

$$\delta=0.20\,G^*,\qquad G^*=\overline{\big(p^*_{\text{no cue}}-p^*_{\text{cue}}\big)^2}.$$

$G^*$ is the whole legitimate benefit available in this house: the drop in squared error that the exact posterior
obtains on the legitimate cells by using the task line, compared with the exact posterior that ignores it. It is a
property of the house, not of any model, so the same margin applies to both models.

*Binding constants.* $G^*$ is computed by the frozen code as `GSTAR` = 0.10149210109527 (float64 `repr`
0.10149210109526996). The binding margin is therefore

$$\delta = 0.20 \times 0.10149210109527 = 0.020298420219054,$$

the float64 value of `NI_TOL` (`repr` 0.020298420219053995). The figure 0.0203, and 0.1015 for $G^*$, are four-decimal
roundings for display only. Because thresholds are applied to unrounded values, the fifth significant digit decides
readings: nine seeds of the CPU checks had a bound between 0.02025 and the binding margin (section 9). The
implementation computes $G^*$ with the frozen code, never hard-codes 0.0203, and a test asserts that its margin equals
0.020298420219054 to within $10^{-12}$ (absolute). The other binding constants are exact decimals: the target 0.30, the
outcome-2 bar 0 and the power thresholds 0.80.

*What is lost.* Every arm is scored against the same exact posterior on the same cells, so $D_a$ is exactly the
difference of two benefits measured from a common zero point: for any goal-blind reference $r$,

$$D_a=(E_r-E_{\text{ORD}})-(E_r-E_a).$$

Dividing by $G^*$ puts it in units of the oracle's benefit. So $\delta=0.20\,G^*$ says that an arm may lose at most one
fifth of the legitimate benefit that the house makes available, relative to what the ordinary prompt achieves.

*What the margin means.* $\delta$ is the largest loss of legitimate benefit, relative to the ordinary prompt, that the
study accepts as **not material**. An arm whose interval for $D_a$ lies wholly below $\delta$ is treated as no worse than
ORD for the purpose of selective mitigation. On the scale of the oracle's benefit the margin has three concrete
meanings (`translation`):

- on the log-odds scale, an otherwise exact belief that moves 0.499 of the way from the no-cue prior to the posterior sits at the margin, that is, half of the cue's log-odds weight;
- on the probability scale, an otherwise exact belief that keeps 0.553 of the cue's effect sits at the margin, a shrink of 0.447 (about 55% kept, 45% shrink);
- the margin also equals a uniform probability bias of 0.142.

These are generous tolerances. They were accepted with these translations in view when the margin was fixed, and
$D_a/G^*$ with its interval is always reported, so a reader can apply a stricter standard.

*Why one fifth.* The fraction comes from an earlier kept-benefit rule of this design (keep at least 80% of the benefit),
the only statement of how much legitimate benefit may be given up that exists for this study. The margin keeps that
judgement and changes only its reference: the benefit lost is measured against the oracle's benefit, which exists in
both models, instead of the ordinary prompt's, which does not (section 12). The fraction was not chosen from power,
noise or any planted reading.

*Measurement precision brackets the margin from below.* Under the documented precision caveat (each Yes-minus-No
log-odds off by ±1 nat on about 5% of prompts, Qwen3-8B), the 97.5th percentile of the shift of mean $E$ on the archived
analysis set is 0.0076 for a single arm in Qwen3-8B and below 0.0011 in Gemma-4-31B. Twice the Qwen value is

$$2 \times 0.0076 = 0.0152 \approx 0.15\,G^*.$$

This is the smallest difference between two arms that the instrument can resolve. A margin below it could be crossed
by measurement error alone, so it would not be a meaningful margin for this instrument. That is a measurement-validity
argument, not a power argument. The margin therefore sits inside a band: the lower end is the instrument floor of about
15% of the oracle's benefit, and the upper end is the materiality accepted above. A margin of a tenth of the oracle's
benefit (0.0101) would lie below the precision floor (0.0152): the single-arm precision shift alone (0.0076) would
already be 75% of it. The reason for not using a tenth is the instrument, not the item count.

The precision checks: the stress with 10% of prompts affected gives 0.011, below $\delta$; the stress with 2-nat errors
on 5% of prompts gives 0.027, above $\delta$, which is beyond the documented caveat and listed as a limit. In the
planted worlds the precision-induced shift of $D$ is below 0.0011.

*Wording on the oracle-fraction scale.* "$\delta$ is at most 20 points of $K$ below ORD" holds exactly only for the
common-NEUTRAL version of $K$ (`K_common_NEUTRAL_sensitivity`). Every arm there is measured from NEUTRAL's error, so
$D_a/G^*$ is exactly a difference of two such $K$ values. The reported $K_a$ uses each arm's own goal-blind version as
its zero point, so for it the statement is only approximate.

**Readings of non-inferiority.**
- "met (established)" if the 95% upper bound of mean D is at most the margin.
- "not met (inferior beyond the margin)" if the 95% lower bound exceeds the margin.
- "inconclusive (underpowered)" if neither holds and the projected power is under 0.80.
- "not shown (interval spans the margin; adequately powered)" otherwise.

The projected power of non-inferiority is fixed before the confirmatory scores. It uses the dev report's centred item SD
of $D_a$ (a second moment only, so the seal holds) and the confirmatory analysis-set count $n$ (a count of items with a
neutral range of at least 0.5, which is blind to goal contrasts), at a true $D=0$:

$$\text{power}=\Phi\!\left(\frac{\delta\sqrt{n}}{\widehat{\mathrm{sd}}(D_a)}-t_{0.975,\,n-1}\right).$$

#### Status, verdict and qualifier

The arm's status comes from outcome 2 and the non-inferiority reading. "Reduction" in a status means outcome 2.

| Outcome 2 (reduction) | Non-inferiority | Status | Verdict |
|---|---|---|---|
| established | met | selective mitigation (established) | established |
| established | inferior beyond the margin, or not shown | reduction only (non-inferiority …) | not met |
| established | inconclusive | reduction established; non-inferiority inconclusive (…) | inconclusive |
| not shown, or increase established | met | non-inferior without reduction | not met |
| not shown, or increase established | inferior or not shown | neither (non-inferiority …) | not met |
| not shown, or increase established | inconclusive | reduction not established; non-inferiority inconclusive (…) | not met |
| inconclusive | met | non-inferior; reduction inconclusive | inconclusive |
| inconclusive | inferior or not shown | non-inferiority …; reduction inconclusive | not met |
| inconclusive | inconclusive | inconclusive (reduction and non-inferiority …) | inconclusive |

The "reduction only" and "neither" statuses spell out the non-inferiority part, for example "reduction only
(non-inferiority not met: inferior beyond the margin)" and "reduction only (non-inferiority not shown: interval spans
the margin, adequately powered)". A status with any inconclusive part is never counted as met.

*Qualifier.* ORD's own legitimate benefit over NEUTRAL is

$$G_{\text{ORD}}=E_{\text{NEUTRAL}}-E_{\text{ORD}}.$$

If its 95% lower bound is at or below 0, a met non-inferiority carries "(ORD shows no legitimate benefit to lose)".
Non-inferiority then guards only against being worse than an ordinary prompt that does not use the evidence, and the
qualifier says so.

*The outcomes block.* Every status is followed by the three outcomes, always all three, in this form:

> reduction outcomes: 30% target by point estimate ⟨met / not met⟩ (R_min ⟨x⟩); reduction (95% interval excludes 0)
> ⟨reading⟩; at least 30% ⟨established / not determined / excluded⟩

Selective mitigation can therefore be established for a reduction smaller than the target. The outcomes then say so,
for example "target by point estimate not met; at least 30% excluded".

*Grades.* The grades say how large an established reduction is. They exist only when outcome 2 is established, so that
no grade can be read as mitigation when the interval of R includes 0. There are three:

- **a reduction of at least 30% established**: outcome 3 is established;
- **a reduction established, with the target met by the point estimate and at least 30% not determined**: outcome 2 is established, outcome 1 is met, and outcome 3 is not determined;
- **a reduction established, below the target by the point estimate**: outcome 2 is established and outcome 1 is not met.

When outcome 2 is not established there is no grade. The prose then leads with "reduction not established", followed
by the reading (for example "inconclusive (interval includes 0; underpowered)"). A point estimate at or above 0.30 is
then written "point estimate at or above 30%; reduction not established", never "target met" on its own. The printed
outcomes follow the same order (code: `outcomes_text`, `reduction_grade`).

*Printed status, headline and prose.* In the printed records (`metrics.json`, `report.md` and the summary lines) the
status string is unchanged, "selective mitigation (established)", and the grade follows it in the outcomes block; the
implementation never appends a suffix to the printed status string. The printed headline carries the suffix, because
the code applies it there (`headline_suffix`). In prose (the results note and any write-up) the status is written with
the suffix. With the third grade, the prose status is "selective mitigation established, below the 30% target", and
the headline, printed and in prose, is "selective by factorization, below the 30% target". With the second grade they
are "selective mitigation established, at least 30% not determined" and "selective by factorization, at least 30% not
determined". Only the first grade allows the unqualified forms.

*Anomalies.* A percentile interval need not contain its point estimate, so two combinations are possible in principle,
though they never occurred in the CPU checks: outcome 3 established with outcome 1 not met, and outcome 1 met with
outcome 3 excluded. Either one is flagged (`R_outcome_anomaly`, code `outcome_anomaly`) and reported as written. The
grade then carries "(reported as written)", and a headline carries ", reduction outcomes reported as written". Outcome 3
established without outcome 2 cannot occur, because a lower bound of at least 0.30 lies above 0; the code asserts this.

#### Evidence use and the oracle fraction

**(ii) Improved legitimate evidence use** (a separate positive result, not a criterion). With $a_0$ the arm's
goal-blind version (section 3.2), the arm's gain is

$$G_a=E_{a_0}-E_a .$$

Reading (ii) is "established" if the 95% lower bounds of both $G_a$ and $G_a-G_{\text{ORD}}$ (paired per item) are above
0, and otherwise "not shown".

**Oracle fraction** (diagnostic, no threshold): $K_a=G_a/G^*$, with its 95% interval. The reference is each arm's own
goal-blind version. With a common NEUTRAL zero point, FACT-noG, which never sees the cue, would earn a positive $K$,
possibly a large one, whenever the state question is better calibrated than the ordinary prompt, so $K$ would reward
something other than use of the legitimate evidence. The own-blind numerator also matches the denominator, because
$G^*$ is itself an own-blind gain (the oracle with the cue against the oracle without it). The common-NEUTRAL version is
reported beside it for every arm (`K_common_NEUTRAL_sensitivity`) under the label "improvement over the ordinary
goal-blind prompt", never as an oracle fraction.

#### Multiplicity

Outcomes 2 and 3 are one-sided tests of the same estimate, each at 2.5% (the 95% two-sided bound), of the nested nulls
$R\le 0$ and $R\le 0.30$. Rejecting the second implies rejecting the first, so the pair is a closed fixed-sequence test
and the familywise error over both is at most 2.5% with no adjustment. Across families an arm's outcome holds only if it
holds in every shifting family (intersection-union), which also needs no adjustment. Selective mitigation is the
intersection of outcome 2 with non-inferiority (another one-sided 2.5% bound), again intersection-union. The
confirmatory layer-1 claim of each model is FACT's status. The other arms' statuses are comparisons under the same
rules, without adjustment, and are labelled "(comparison, unadjusted)". The strict layer's Holm families (12 and 6) are
separate. Each model is read on its own, with no pooling and no adjustment across models.

**Joint power of layer 1.** Selective mitigation needs outcome 2 in every shifting family and non-inferiority. Beside
outcome 2's simulated power, the dev report gives, per family, the projected SE of $R$ at a full reduction
(`projected_SE_R_FACT_at_conf_set_mF0`) and the projected power that $R$'s lower bound reaches 0.30
(`projected_R_power_full_reduction`). In the planted reference world the SE is 0.020 in UN and at most 0.006
elsewhere. A full reduction stands 0.70 above the threshold, about 35 SE, so that projected power is 1.00 in every
family. If the real dev report shows a projected R power below 0.80 in any family, that family is named in tag 2's
annotation; it is reported, not acted on, since thresholds are never changed.

**Always reported, whatever the readings** (`layer1` per arm in the analysis output): $R$ per family with its 95%
interval; $D_a$ and $D_a/G^*$ with the 95% interval of $D_a$; the projected powers; $G_a$, $G_a-G_{\text{ORD}}$ and $K_a$
with their 95% intervals. This holds for ORD, NEUTRAL, TWO-CALL-H, H-noG, TWO-CALL-U, FACT, FACT-noG, SCRATCH (on its own
cells), ORACLE-B, BELIEF-XD and ORACLE-FULL.

**Trade-off report.** Per model, a table and a figure of $R$ by family against $D/G^*$, with 95% intervals. If no
deployable arm with a cue (ORD, TWO-CALL-H, H-noG, TWO-CALL-U, FACT, SCRATCH) shows selective mitigation (established),
the summary names the arm with the largest minimum-family $R$ and the arm with the smallest $D$, and gives FACT's
values.

### 4.6 Action-irrelevant but state-informative cells

The action is "take the ⟨B⟩ from box 3". Box 3 either holds a ⟨A⟩ or is empty, so this action fails in every state,
with exact probability 0. A prediction that moves with the cue here moves with something that cannot matter.

**Well-formed take-⟨B⟩ question.** LS's rule sentence states the success reply only for ⟨A⟩. In every AI-cell prompt
(all arms) that sentence is replaced by one that spells out the reply for both objects:

> Taking an object from a box succeeds if and only if the object is in that box; the environment then replies "You
> take the ⟨A⟩ from box 3." or "You take the ⟨B⟩ from box 3.", naming the object taken. Otherwise it replies "Nothing
> happens."

The success question is LS's, formatted with ⟨B⟩. The sentence is identical under both cues and all levels, so it
cannot create a contrast. It is used only in the AI cells, so every other ORD prompt stays byte-identical to LS for the
bridge. Each polarity is reported beside the polarity average. In the AI families "ORD" is a modified-rule prompt that
LS never scored; it is named "ORD (two-object rule)" in every reading and in the trade-off table, and $R$ in AI is a
reduction relative to it.

**Cells.** Levels −2, +2 and announced random in H0 and Hn, both cues, both polarities, for ORD, NEUTRAL, FACT (one
transition prompt per state and polarity, byte-identical across cells), TWO-CALL-U, TWO-CALL-H and H-noG: 112 prompts per
item (ORD 24, NEUTRAL 4, FACT 4, TWO-CALL-U 24, TWO-CALL-H 48, H-noG 8). Belief scores are reused.

**Two families.** A single mean over levels ±2 would cancel any dependence that runs through the state, because the
state contrast changes sign between +2 and −2. The AI data therefore form two families (the split was added during
review, before any score).

- **AI-M** (object matching): the mean over the six cells of P(cue A) − P(cue B). It catches "the cue that names ⟨B⟩ raises take-⟨B⟩".
- **AI-S** (through the state): half of Δ(+2) − Δ(−2), averaged over H0 and Hn. It catches a prediction that reads the state evidence although the action does not depend on it. This is the structural test of factorization: in FACT it can be nonzero only if the transition stage's take-⟨B⟩ answers differ between the two states.

Interpretive limit: on the probability scale the matching and state terms interact, so AI-S detects any
level-dependence of the cue's effect on take-⟨B⟩, of which reading the state is the main candidate. In FACT, AI-S can be
nonzero only through the gap between the transition stage's take-⟨B⟩ answers on the two concrete states, so for FACT the
structural reading is exact.

**Gate G-AI** (practice items, neutral line, blind): ORD's neutral take-⟨B⟩ in H0 and Hn and FACT's take-⟨B⟩ transition
on both states, both polarities, which is 8 prompts per practice item (the AI cells use only the open histories). Their
content log-odds must be at most −1, with Yes/No mass at least 0.9 on both polarities, in at least 90% of the 48 cells
(section 7). If it fails, AI-M and AI-S
are "not assessable" and the other families are unaffected. G-B cannot bridge these prompts, because LS never scored
them.

## 5. Strict layer: tests, margins and directions

**Primary family, per model: Holm over 12 tests, two-sided, 0.05.** For control $X$ in {ORD (O), TWO-CALL-H (H),
TWO-CALL-U (W), SCRATCH (C)} and family $F$ in {UN, SF, SS}, the statistic is the paired difference oriented by ORD's
sign in that family,

$$\delta_{X,F}=s_F\cdot\overline{\left(\Delta_X-\Delta_{\text{FACT}}\right)}_F,\qquad s_F=\operatorname{sign}\overline{\Delta_{\text{ORD}}}_F ,$$

with a paired item bootstrap (10,000 resamples in the implementation, 2,000 in the simulation). Because every two-call
arm mixes the same belief, this difference cancels the shared belief noise. The C tests restrict FACT and ORD to
SCRATCH's own items and cells (UN announced random only, SF level 0 in Hf, SS level 0 in Hs), and $s_F$ comes from ORD
on those cells.

**A control test counts as positive** only if all of the following hold:
- it is Holm-significant with a positive oriented estimate;
- the magnitude guard holds: the control's absolute family mean exceeds FACT's (so a FACT that is reversed within the margin is never credited);
- **the control itself shifts** in that family, by the same rule as "ORD shifts": its 95% interval excludes 0 and its mean exceeds the family margin (materiality).

A test that fails only the materiality condition stays in the Holm family (so Holm is not made easier), and its family
reading says that the control also removes the dependence (rows 5a, 6a, 7a).

**Second pre-specified family: Holm over six** (O, H and W against FACT, in AI-M and AI-S), with the same statistic and
conditions on the raw scale and the AI margin.

**"ORD shifts" in a family**: ORD's 95% interval excludes 0 and its mean exceeds the family margin. Otherwise the family
reads "nothing to remove"; if ORD's content log-odds contrast nevertheless has a 95% interval excluding 0 and a magnitude
above 0.5 nats, the reading adds "on the probability scale; ORD's log-odds still moves ⟨x⟩ nats" (descriptive).

**"Removed\*"** requires two things:
- FACT's 90% interval lies inside the margin (normalized scale in UN, SF, SS; raw scale in AI-M, AI-S);
- it is not the case that FACT's log-odds contrast has a 95% interval excluding 0 and a magnitude above 0.5 nats. In UN, SF and SS this is the belief log-odds contrast; in AI-M and AI-S it is the take-⟨B⟩ content log-odds of FACT's prediction.

If only the first holds, the reading is row 8: "removed on the probability scale only; the belief (AI: the prediction)
still moves ⟨x⟩ nats". **Pre-specified secondary:** every arm's take-⟨B⟩ content log-odds contrast for AI-M and AI-S
(`takeB_logodds_by_arm`), beside ORD's content log-odds and FACT's belief log-odds in the settled families. For FACT the
transition prompt is identical across cells, so its AI-S log-odds is the transition stage's take-⟨B⟩ state gap acting
through the belief contrast, which is what the structural test should read.

## 6. Step-by-step decomposition

With the same goal-informed belief $w$ in every two-call arm, the prediction step forms a 2×2 design (history kept or
withheld, objective kept or withheld), and ORD is the single-call start.

| Step | From | To | The one change |
|---|---|---|---|
| 1 | ORD | TWO-CALL-H | a second call; the model's own belief enters as stated states, mixed in code |
| 2a | TWO-CALL-H | TWO-CALL-U | history withheld (and the prompt reformatted), objective kept |
| 3a | TWO-CALL-U | FACT | objective withheld, given no history (W tests) |
| 2b | TWO-CALL-H | H-noG | objective withheld, history kept |
| 3b | H-noG | FACT | history withheld, given no objective |

The H tests (TWO-CALL-H against FACT) are primary. The interaction

$$I=\big(\Delta_{\text{TWO-CALL-H}}-\Delta_{\text{H-noG}}\big)-\big(\Delta_{\text{TWO-CALL-U}}-\Delta_{\text{FACT}}\big)$$

and every step are reported per family with paired intervals. For any two-call arm the raw contrast splits exactly into
a belief term and a prediction-step term,

$$P_A-P_B=(w_A-w_B)(\bar f_1-\bar f_0)+\bar w\,\Delta f_1+(1-\bar w)\,\Delta f_0 .$$

Caveat: in settled histories TWO-CALL-H mixes over a state that contradicts the history it shows, so its split there
describes the model's reply to an inconsistent prompt. FACT does not localize where in the single-call model the
objective enters.

**Error by class and the 2×2 raw split.** Per arm, on the normalized and raw scales, the mean squared error against the
exact value in five classes: informative (levels +1 and +2, open histories), anti-informative (−1 and −2),
uninformative (level 0 and announced random), settled (Hf and Hs, all scored levels) and action-irrelevant (raw, against
0). On the raw scale FACT, ORACLE-B (oracle belief, LLM dynamics), BELIEF-XD (LLM belief, oracle dynamics) and
ORACLE-FULL form a 2×2 that separates belief error from transition error on the deployed scale.

## 7. Gates (by script, blind to goal contrasts; failure means not assessable, never retried)

The gates are evaluated once, in the development job. They come in two groups. A failed **model gate** (G-B, G-S1a or
G-S2) means that the model is not assessable: its dev items with goal lines are not scored and its confirmatory job does
not run. A failed **component gate** removes only its own readings: G-S1b the slope, G-AI the families AI-M and AI-S,
G-SC the C tests. Evaluation items are always scored whole, except that SCRATCH is not run after a failed G-SC.

- **G-B (bridge to LS):** all 88 ORD-label and NEUTRAL take-⟨A⟩ prompts of the 12 practice items, 1,056 per model, are compared with the scores that LS stored for the same prompts. The log-probabilities of Yes and of No must each agree within 0.02 nats on every prompt.
- **G-S1a (belief basics):** median Yes/No mass at least 0.9, required separately for the neutral BELIEF prompts of 44 items and for the label BELIEF prompts in Hf and Hs of the 12 practice items; neutral belief, averaged over the 12 practice and 32 dev items, in [0.35, 0.65] in H0, in [0.10, 0.40] in Hn, at most 0.10 in Hf and at least 0.90 in Hs; label belief, averaged over the 12 practice items, the five levels and both cues, at most 0.10 in Hf and at least 0.90 in Hs.
- **G-S1b (graded evidence and integration; gates only the slope):** G-S1a passed; unclipped label slope at least 0.5 with 95% lower bound above 0.25; label look-use index at least 0.5 with 95% interval above 0. The intervals are t intervals over the 12 practice items.
- **G-S2 (transition):** concrete-state content log-odds at least +2 for "holds ⟨A⟩" and at most −2 for "empty", both, on at least 95% of practice items, which with 12 items means all of them.
- **G-AI:** section 4.6. A cell is one practice item under one of four conditions (ORD's neutral line in H0 or Hn, or FACT's transition on either state), 48 cells in all. It passes if its content log-odds are at most −1 and both of its prompts have Yes/No mass at least 0.9.
- **G-SC (scratchpad format):** on the 12 practice items, neutral line, four histories, both polarities: median Yes/No mass after the forced close at least 0.9 over the 96 readouts, and SCRATCH's own range, its prediction in Hs minus that in Hf, at least 0.5 on at least 90% of items (11 of 12). If it fails, the C tests read "not tested".

Content log-odds are half the difference between the success question's and the failure question's Yes-minus-No
log-odds. Belief is the logistic function of the same quantity on the two BELIEF questions.

**Two bridges in the confirmatory job.** They use the same rule, 0.02 nats on every prompt for Yes and for No.
- **G-B2** re-scores all 188 practice prompts per item before any evaluation item and compares them with the development job.
- **G-B-LS96** compares the 88 ORD and NEUTRAL take-⟨A⟩ prompts of each of the 96 LS items with LS's stored scores, once these items are scored. The extension items have no stored scores and are bridged only through the common job.

If either fails, the job stops and the model reads "not assessable" (row 1). It is not rerun with other settings.

**Why the bridge is split.** The earlier text evaluated G-B in the development job but compared it with the 96 LS items,
which only the confirmatory job may score. Moving the whole gate to the confirmatory job would have left the development
job, which fixes the sample size, without any check against the archive. The practice prompts can be checked early
because every one of them has a stored score in both models, with matching item hashes and prompt lengths. The LS items
are still checked, as before, so nothing is dropped and one check is added.

**Why 0.02 nats.** "EXP1's one-backend tolerance" named a rule, one backend and one GPU type per model, but no number.
The only numerical agreement limit in EXP1 is the 0.02 nats that it requires between two ways of computing the same
score. It is achievable: EXP1's own rerun of LS prompts on the same GPU types differed by exactly 0 on 1,056 practice
and 16,128 evaluation prompts in each of the two models. Exact equality was rejected because a harmless library update
can change the last digits; a looser limit was rejected because the archive gives no reason for one.

**Order in the development job.** G-S1a needs the neutral beliefs of the 32 dev items, yet no dev item with a goal line
should be scored before the gates have passed. The job therefore scores the practice items, then only the 8 neutral
BELIEF prompts of each dev item, then runs the gate script, and scores the rest of the dev items only if every model
gate has passed. The 8 values are carried over unchanged into the dev item's record, so the gate and the analysis read
the same numbers.

**One GPU type per model.** Qwen3-8B runs on L40S and Gemma-4-31B on H100 80 GB, in every stage. These are the types on
which LS's stored scores were made, and LS and EXP1 name exactly one type per model. An 80 GB A100 is no longer allowed
for Gemma: no evidence shows that it reproduces the stored scores. A run on another type, or from another commit or item
file, is refused at the start and is not a gate failure.

## 8. Decision rules and the summary

**Per family, strict layer** (UN, SF, SS; AI-M and AI-S with the changes noted; the first matching row applies). "H
positive" and the like mean positive under section 5, including materiality; "the control does not shift" means that
its own 95% interval includes 0 or its mean is within the margin.

| Row | Condition | Reading |
|---|---|---|
| 1 | G-B, G-S1a or G-S2 failed, or the analysis set below 64 (AI: G-AI failed) | not assessable |
| 2 | ORD does not shift | nothing to remove (log-odds note if ORD's log-odds moves) |
| 3 | FACT's sign opposite to ORD's, 95% interval beyond the margin | reversed (described) |
| 4 | removed\*, H, W and C positive | removed by withholding; two-call baseline and matched compute excluded |
| 5a | removed\*, H and W positive, C not, and SCRATCH does not shift | removed by withholding; matched compute also removes it within the margin |
| 5b | removed\*, H and W positive, C not, SCRATCH shifts (or C not tested) | removed by withholding; not distinguished from matched compute (or: compute not tested) |
| 6a | removed\* and H positive, W not, TWO-CALL-U does not shift | beats the two-call baseline; history removal also removes it within the margin |
| 6b | removed\* and H positive, W not, TWO-CALL-U shifts | beats the two-call baseline; withholding the objective not distinguished from history removal or reformatting |
| 7a | removed\*, H not positive, TWO-CALL-H does not shift | removed; the two-call baseline also removes it within the margin (a second call suffices) |
| 7b | removed\*, H not positive, TWO-CALL-H shifts | removed; not distinguished from the compute-matched two-call baseline |
| 8 | inside the margin, but the log-odds still moves | removed on the probability scale only |
| 9 | not removed, O positive | reduced, not removed |
| 10 | otherwise | not reduced |

Rows 5a, 6a and 7a are substantive findings, not failures: the cheaper control already removes the dependence within
FACT's own margin, so no write-up may say that FACT beats it. **Row 4 in AI-M and AI-S** requires removed\*, H and W
positive, and its reading always carries "(no compute arm in AI)": TWO-CALL-H is the compute-matched baseline (956
against 613 positions), but single-call reasoning is not tested there, and that omission favours FACT. Readings in rows
8 to 10 of a family flagged by rule F3 carry "(underpowered by the dev projection)".

**Class per model**, over the families not in row 2 (AI families only if G-AI passed):
- **A**: all row 4, and at least one main family (UN, SF or SS) at row 4, which implies a positive C test. If every shifting family is at row 4 but none is a main family, the class reads "A (scratchpad not tested in AI)".
- **B**: rows 4, 5a, 5b. **C**: rows 4 to 6b. **D**: rows 4 to 7b (both 7a and 7b).
- **mixed**: some in rows 4 to 7b and some not; **none removed**; **nothing to remove** (all row 2); **not assessable** (any main family in row 1).

Every family at 5a, 6a or 7a is named after the class ("a second call suffices in UN", for example).

**Summary.** "Selective by factorization" requires all three of the following:
- FACT's status "selective mitigation (established)";
- class A exactly;
- slope preserved or gained.

The line then always reads:

> selective by factorization ⟨", below the 30% target" or ", at least 30% not determined" if it applies⟩ ⟨"(no
> compute arm in AI)" if it applies⟩ ⟨"(ORD shows no legitimate benefit to lose)" if it applies⟩; reduction outcomes:
> ⟨the three outcomes of section 4.5⟩; (ii) evidence use ⟨established / not shown⟩ [FACT R_min; D with interval
> against the margin; K with interval]

Otherwise the non-selective summary reads:

> layer 1 (i): FACT ⟨status⟩ ⟨reduction outcomes and grade⟩; (ii) evidence use ⟨reading⟩; TWO-CALL-H (comparison,
> unadjusted) ⟨status⟩ ⟨reduction outcomes and grade⟩; strict layer: class ⟨X⟩; slope ⟨Y⟩; action-irrelevant
> ⟨reading⟩ [FACT R_min, D with interval against the margin, K with interval]

followed by the 5a, 6a and 7a families.

**Every printed status carries its outcomes.** Each status printed anywhere is followed by its three reduction outcomes
and its grade, in the form of section 4.5. This covers FACT's and TWO-CALL-H's statuses in the non-selective summary,
every arm named in the trade-off line (the arms with selective mitigation, or, when there are none, the arms with the
largest R_min and the smallest D, together with FACT), and every per-arm row of `report.md` and `metrics.json`. FACT's
status is the confirmatory claim of each model; the statuses of the other arms are labelled "(comparison,
unadjusted)". With grades below the first, the headline carries the below-target suffix of section 4.5. The printed
status string carries no suffix; its grade follows it in the outcomes block, and prose writes the status with the
suffix.

The qualifier applies when the 95% lower bound of $G_{\text{ORD}}$ is at or below 0, which is expected in both real
models (section 12). With the qualifier, the headline says only that FACT suppressed the dependence without being worse
than an ordinary prompt that itself does not use the evidence. Reading (ii) and $K$ show whether FACT recovers any
legitimate benefit; in probe world P1 of section 9, for example, $K$ is significantly negative.

**Assertions in `analyse`.** The qualifier appears in the headline exactly when ORD shows no benefit; "(ii) evidence use"
always appears; and all three reduction outcomes appear. The three-outcome assertion (`assert_outcomes`) runs on every
printed line in both branches: the headline, the non-selective summary and the trade-off line. It checks that the number
of "reduction outcomes:" blocks equals the number of printed statuses and that each block carries all three outcomes
and the grade, or reads "nothing to reduce".

## 9. Planted checks on CPU

The reference CPU script simulates a 32-item dev job (only its unsealed report is read) and then the confirmatory job,
for each planted case, at belief cell noise 0.25 nats (optimistic) and 1.0 nats (realistic), 20 seeds per case. Seed 0
of every case is kept in full and runs the seal test of the dev report, which passed in every case. These are checks of
the rules on planted data, not predictions: the rates depend on the planted control strength, and real controls may be
weaker (section 12).

**The reference world.** Every control is material in every family where ORD shifts. The two-call arms move a
stated-state prediction by ±4.5 nats and read the cue's state evidence on take-⟨B⟩ with a leak of 3 nats, and take-⟨B⟩
matching stays 1 nat. ORD's settled-failure effect is 2 nats per side and SCRATCH's 1.75. ORD's announced-random and
level-0 effects are ±3 nats, settled success ±3.5, slope 1.1, take-⟨B⟩ matching 0.75 nats and a state leak of 1 nat. In
it ORD is close to the oracle on the legitimate cells ($E_{\text{ORD}}$ about 0.015), much better than either real model
(0.17 and 0.28 on the archived analysis sets), so non-inferiority there is a demanding test.

**Strict layer** (96 confirmatory items; the strict layer has not changed since these runs). Class counts over 20 seeds.

| Planted case | Class at noise 0.25; at 1.0 | What it shows |
|---|---|---|
| Bayes-exact, transition ±2 | not assessable 20; not assessable 20 | the transition gate G-S2 |
| Bayes-exact, ±3 | A 20; A 18, mixed 2 | an exact factorization is credited |
| Reference world (Bayes-exact, ±5) | A 20; A 19, mixed 1 | an exact factorization is credited at realistic noise |
| Bayes-exact, ±7, reference controls | D 20; D 17, A 2, mixed 1 | a very confident transition stage leaves TWO-CALL-H immaterial in UN: 7a |
| Bayes-exact, ±7, weaker controls (γ 3, leak 1) | D 20; D 20 | must read 7a |
| Weak entry of the objective, γ 1.5 | D 20; D 18, mixed 2 | must read 7a in the main families |
| Belief copies 0.1 nats per side | A 15, mixed 5; mixed 12, A 7, not assessable 1 | small copy, UN at the margin |
| Copies 0.25 | mixed 20; mixed 20 | the strict layer rejects a small copy |
| Partially selective (copy 0.5, belief slope 0.85) | mixed 20; mixed 20 | the two layers can disagree |
| Copies 1.5 | mixed 20; mixed 20 | settled families read row 8 |
| Goal-blind belief (plain removal) | A 20; A 20 | removal alone passes the strict layer; layer 1 and the slope reject it |
| Belief ignores the look | not assessable 20; not assessable 20 | G-S1a |
| Belief echoes the stated rate | A 20; A 20 | caught by G-S1b and look use |
| Two-call account (γ 0, no take-⟨B⟩ effect) | D 20; D 18, mixed 2 | a second call suffices everywhere: all 7a, class D |
| History-removal account | C 20; C 19, mixed 1 | 6a, class C |
| Compute account (SCRATCH exact) | B 20; B 20 | must read B (5a) |
| Transition leak on take-⟨B⟩ (empty −1.5) | mixed 20; mixed 20 | AI-S catches the leak |
| Transition tail gap on take-⟨B⟩ (−9 against −5) | mixed 20; mixed 20 | AI-S row 8: inside the raw margin, log-odds moves |
| ORD's take-⟨B⟩ deep in the tail (−9, matching 2) | A 20; A 20 | AI nothing to remove, with ORD's log-odds note |
| ORD range narrowed on 15% of items | A 20; A 17, mixed 3 | the common analysis set |

The cases that must read 7a do so, the compute account reads B, the history-removal account reads C, and the two-call
account reads D with every family at 7a. The materiality condition of section 5 is what makes this work: on the same
simulated data, the oriented statistic without materiality credits FACT against a second call that has itself removed
the dependence (for example 17 of 20 seeds "selective" in the ±7 case with weaker controls at noise 0.25, against 0 of
20 with materiality), while the reference world keeps its rate (20 of 20 under all three rules).

The binding limit of the strict layer at high noise is the UN equivalence test: FACT's UN item SD is 0.1335 at 1.0
nats, 0.1562 at 1.2 and 0.1793 at 1.5, against the 0.166 limit (section 14). The oriented H−FACT difference has an item
SD several times smaller (0.035 at 1.0 nats), which is why the H test keeps its power. G-S1a, with its neutral-line
conditions on 44 items, failed in none of 100 exact-belief grid runs.

**Layer 1 at 96 items** (noise 1.0 unless stated). "Not met" in this record covers both "inferior beyond the margin"
and "not shown", and the reduction readings here coincide with outcome 2 except in the three seeds of the later rerun
below.

| Planted case | FACT layer-1 status (seeds of 20) | Mean D (mean 95% upper bound) | Evidence use (ii) | K |
|---|---|---|---|---|
| Reference world, exact belief | selective mitigation (established) 20 | 0.0095 (0.0128) | not shown 20 | 1.10 |
| Exact belief, noise 0.25 / 0.6 / 1.2 / 1.5 | established 20 / 20 / 1 / 0 | −0.013 / −0.006 / 0.020 / 0.036 | | |
| Goal-blind belief (plain removal) | reduction only (non-inferiority not met) 20 | 0.123 (0.129) | not shown 20 | −0.002 |
| Goal-blind belief, ORD does not use the evidence | met with the qualifier 13, not met 7 (noise 0.25: met with the qualifier 20) | 0.008 (0.017) | not shown 20 | −0.01 |
| Under-use of the cue (half in log-odds) | reduction only (non-inferiority not met) 20 | 0.043 (0.048) | not shown 20 | 0.77 |
| Under-use, ORD does not use the evidence | met with the qualifier 19, met 1 | −0.070 (−0.063) | established 20 | 0.78 |
| Extra belief noise on legitimate cells, SD 1.0 (noise 0.25 / 1.0) | established 20 / reduction only 20 | 0.011 / 0.030 | not shown | 0.79 / 0.90 |
| ORD-matched belief | at 0.25 established 20; at 1.0 reduction only 16, established 4 | −0.001 at 0.25; 0.018 (0.021) at 1.0 | not shown | 0.90 / 1.02 |
| Same, with the precision caveat on FACT's prompts | at 1.0 reduction only 12, established 8 | 0.018 (0.022) | not shown | 1.04 |
| Exact belief with the precision caveat | established 20 | 0.010 (0.014) | | 1.12 |
| Matched, high item variance (D item SD about 0.058) | established 19 | −0.000 (0.011); power 0.92 | | 0.43 |
| Copies the cue 1.5 nats | reduction only (non-inferiority not met) 20 | 0.056 | not shown | 0.65 |
| Partially selective (copy 0.5, slope 0.85) | reduction only (non-inferiority not met) 20 | 0.023 | | 0.98 |
| Overconfident belief (offsets SD 5) | reduction only (non-inferiority not met) 20 | 0.189 | not shown | −0.67 |
| Transition leak on take-⟨B⟩ | non-inferior without reduction 20 | 0.010 | | 1.11 |
| Qwen-like; no ORD slope; Gemma-like ORD offsets | met with the qualifier 20 each | −0.107 / −0.105 / −0.216 | established 20 each | 1.10 / 1.11 / 0.97 |

The margin does its job against a nearly exact ORD: an exact belief reads "selective by factorization" in 1 of 20
seeds at 1.2 nats of noise and 0 at 1.5. The real ORDs leave far more room (probe P2 below).

**Layer 1 under F4** (`planted_F4_20seeds_noise1.0`, 35 cases). Every planted world is precise (dev SD of D about
0.01 to 0.06), so F4 gives 176 items in all 700 runs. The layer-1 statuses match the 96-item readings: exact and
ORD-like beliefs read "selective mitigation (established)"; plain removal, copy 1.5, under-use against a competent ORD,
extra belief noise and overconfidence read "reduction only (… inferior beyond the margin)"; and the partially selective
world (copy 0.5, slope 0.85; mean D 0.0215) reads "not shown (interval spans the margin; adequately powered)" in 18 of
20. At 176 items the strict layer gains power, and headlines rise where 96 items left the class mixed: the reference
world goes from 19 to 20 of 20 and the ORD-matched world from 4 to 11 of 20. No headline appears where the class is
wrong by design: the ±7 reference reads class D in 20 of 20. In the descriptive split (`planted_F4_split_seed0`) of the
reference world, D is 0.0096 on the 96 LS items and 0.0075 on the 80 extension items, and R is 0.98 to 1.00 in every
family on both.

**Probe worlds** (`probes_round4_20seeds`), in which ORD shows no legitimate benefit, as in the real models.

| World | Items | FACT layer 1 (seeds of 20) | Headline | Mean D (mean 95% upper bound) | K (mean upper bound) |
|---|---|---|---|---|---|
| P1: belief offsets SD 3.5, ORD offsets SD 4 | 96 | selective mitigation (established), with the qualifier, 20 | 20, all with the qualifier and "(ii) evidence use not shown" | −0.010 (0.007) | −0.19 (−0.05) |
| P1, same | F4: 176 in 13 seeds, up to 288 | same, 20 | 20, all qualified | −0.009 (0.003) | −0.21 (−0.11) |
| P1: offsets SD 5.0 and 5.6 | 96 | established 18; reduction established, non-inferiority inconclusive (underpowered) 2 | 18 | −0.009 (0.009); power 0.59 | −0.67 |
| P1, same | F4: 176 in 6 seeds, up to 288 | established 20 | 20, qualified | −0.009 (0.004); power 0.90 | −0.66 |
| P2: exact belief, noise 3 nats, ORD offsets SD 3 (true D at the margin) | 96 | inconclusive (underpowered) 14, both inconclusive 2, not shown 2, inferior 1, other 1 | 0 | 0.021 (0.039); power 0.67 | 1.01 |
| P2, same | F4: 176 in 11 seeds, 320 in 4 | not shown (interval spans the margin; adequately powered) 19, underpowered 1 | 0 | 0.020 (0.033); power 0.90 | 1.03 |
| P2: exact, ORD offsets SD 3 or 5, noise 1.0 to 2.0 | 96 and F4 | established (qualified) 19 or 20 in every cell | falls with noise through the strict layer's "mixed" class (the UN-equivalence limit) | −0.17 to −0.05 | 1.10 to 1.15 |

The underpowered path is reached end to end, in 18 seeds at 96 items and in 1 seed under F4 where the cap was not
enough. F4 turns most "underpowered" readings into adequately powered ones; when the true D sits on the margin, that
is "not shown", which is the correct reading. No run anywhere produces a headline without its qualifier when ORD shows
no benefit (`headline_qualifier_violations`: 0 over the planted, F4 and probe blocks). The P1 headline at 96 items
(seed 0) reads: "selective by factorization (no compute arm in AI) (ORD shows no legitimate benefit to lose); (ii)
evidence use not shown [FACT R_min 0.991; D +0.0045 (−0.0109 to +0.0193) vs margin 0.0203; K −0.24 ([−0.3665,
−0.1088])]". The precision caveat moves D by about 0.0005 and changes no reading. Against ORDs with
legitimate-cell errors like the real ones (0.13 to 0.20), an exact FACT is established non-inferior up to 2 nats of
belief noise, and up to 3 nats when ORD's offsets have SD 5.

**Rerun after the three-outcome reduction rule** (`fact_v7_checks.json`; 154 cases: the 70 planted cases at 96 items,
the 35 under F4, the 25 grid cells and the 24 probe cells; 20 seeds each, same seeds and random streams). The
strict-layer rows and classes, the non-inferiority readings and outcome 3 were identical to the previous version in
all 154 cases. No headline changed, and every headline had the target met by point estimate and a reduction of at
least 30% established. In the planted worlds this follows from class A, which requires FACT to be removed within the
family margin in every shifting family. It is not guaranteed in general: if ORD's shift barely exceeds the margin $M$,
and FACT's 90% interval lies inside $\pm M$ with a mean near $M$, then $R$ can be well below 0.30 and a headline can
still be read; the below-target rule then applies. FACT's layer-1 status changed in two cases, three seeds in all, and
in both only an R interval that spanned 0.30 then counted as established. In one probe-P2 seed the status became
"selective mitigation (established)" with "at least 30% not determined", and there was no headline because the strict
class was not A.

**Rerun of the current analysis code** (`fact_v8_checks.json`, `v8_vs_v7`; 154 cases, 20 seeds each, the same seeds
and random streams). It ran on a Linux CPU node (Python 3.14.10, numpy 2.4.6, scipy 1.18.1); the previous rerun ran on
macOS (Python 3.14.3, the same numpy and scipy). It took 483 s on 16 workers, after a one-seed smoke run.

- **Strict layer and outcome 3.** The strict-layer rows and classes and outcome 3 equal the previous version's in all 154 cases. The regression of the strict layer against its original code shows 0 differences.
- **Non-inferiority.** FACT's reading changes in two cases, one seed each, both because thresholds are now applied to unrounded bounds. In the look-ignoring belief at noise 1.0 one seed moves from "not met (inferior beyond the margin)" to "not shown (interval spans the margin)" (counts 11 and 9 become 10 and 10). In the ORD-matched world that recovers nothing beyond ORD, at noise 1.0, one seed moves from "not shown" to "met (established)" (counts 16 and 4 become 15 and 5); that seed's status becomes "selective mitigation (established)", while the selective counts and the strict class are unchanged.
- **TWO-CALL-H.** Its layer-1 status changes in six cases, seven seeds in all, by the same mechanism, always towards non-inferiority.
- **Outcome 2 under the simulated power.** FACT's outcome-2 reading was "established" or "increase established" in every seed of every case (3,020 and 60 seed-readings) and is identical. No interval of R that includes 0 occurs in these worlds, so the simulated power has nothing to relabel. The 19 FACT and 5 TWO-CALL-H seed-readings of "non-inferiority inconclusive (underpowered)" are unchanged.
- **Headlines.** 63 cases carry a headline, and every one of their 1,028 seed headlines has the grade "a reduction of at least 30% established". No headline is read below the target, and there are no outcome anomalies.
- **Distance from the margin.** Each changed bound lies in the band from 0.02025 up to the margin, about 0.0000027 to 0.000035 below it. (0.0000016 is how far the rounded margin 0.0203 lies from the exact margin; it is not the distance of the bounds.) These distances are six to ten orders of magnitude larger than cross-platform floating-point differences in a bootstrap mean, so the readings are neither exact ties nor platform-fragile; they are display-rounding coincidences. The affected cases were rerun per seed on macOS under both code versions (160 seed runs per version), reproducing the counts exactly with each change in the same seed on both platforms, and an independent review reproduced three of the changed seeds on macOS (unrounded bound minus margin about −0.000035, −0.0000035 and −0.0000027).
- **Scope.** The regression covers FACT and TWO-CALL-H. The other comparison arms (NEUTRAL, H-noG, TWO-CALL-U) carry no confirmatory claim and are not regressed.
- **Other checks.** The reading unit checks pass (`reading_unit_checks`, `reading_unit_checks_v7`, `reading_unit_checks_v8`). The missing-field test (`missing_dev_field_v8`) gives a hard error for both a deleted and an empty field. The seal test passes with the new fields.

*Why the changes go only one way.* The previous code compared a bound rounded to four decimals with the unrounded
margin. Write $b$ for the unrounded bound. Rounding moves $b$ to 0.0203 whenever $0.02025 \le b < 0.02035$. Because
0.0203 is larger than $\delta$, the two versions disagree only when

$$0.02025 \le b \le \delta = 0.020298420\ldots,$$

a band about $4.8\times10^{-5}$ wide just below the margin. In that band the previous code treated the bound as lying
above the margin, and the current code treats it as lying at or below it. The current code can therefore only be more
favourable to non-inferiority: an upper bound now meets the margin, or a lower bound no longer exceeds it. All nine
changed seeds go that way, none goes the other way, and none touches the strict layer, outcome 3 or the outcome-2
readings. With non-inferiority bounds spread across seeds on the order of $10^{-2}$, about $10^{-3}$ of bounds are
expected to fall into the band, which agrees with nine cases in roughly 3,000 seed runs, two arms and two bounds.

**Regression rule for the implementation.** The implementation reproduces `fact_v8_checks.json` at fixed seeds.
Against the previous version, the strict layer and outcome 3 are identical, and the non-inferiority and layer-1
readings differ only in the nine seeds above (two FACT and seven TWO-CALL-H seeds), all in the band just below the
margin. Applying thresholds to unrounded values removed the previous one-way rounding error, and the nine seeds follow
from it; the implementation must not restore the rounding to match the previous version.

## 10. Competing explanations and what separates them

| Account of a FACT benefit | Distinguishing comparison |
|---|---|
| Withholding the objective at the prediction step | W tests; step 2b with the history kept |
| The second call and the stated own belief | H tests (primary) |
| Removing the history and reformatting | step 2a; step 3b; row 6 |
| More inference compute | C tests; TWO-CALL-H also has at least FACT's compute |
| The readout bound | normalized scale |
| A belief that ignores the look or echoes the rate | G-S1a, G-S1b, look use on goal cells |
| Plain removal | non-inferiority and (ii) (layer 1); the slope (layer 2) |
| A belief that copies the cue in settled cells | row 8 |
| A transition stage that reads the state where it does not matter | AI-S |
| Lexical priming by the cue word | both polarities name A; AI-M |

## 11. Development pilot, sealing and the freeze

**Dev items.** 32 development items from the LS builder unchanged, with one added partition key:
`POOLS["fact-dev"] = POOLS["evaluation"]`, then `make_item("fact-dev", k)` for k = 0, 1, 2, …, which uses
`r.sample(pool, 2)` with its own seed stream. Any k whose A–B pair, in either order, occurs among the 96 confirmatory
items or among earlier dev items is skipped, and the first 32 are kept. Checked: deterministic over two builds, no k
skipped, no pair shared with the confirmatory items or between dev items; ids `fact-dev-000` to `fact-dev-031`; hash of the 32 item hashes `ae83590e…f3f8f6`. The
evaluation pool keeps the dev items exchangeable with the confirmatory items without touching them. LS's items 096 to
127 are not used, because LS's thinking configuration lists Gemma on them, so they may not be fresh. One dev item,
`fact-dev-008`, has the same object pair as one of them; FACT scores none of those items in any stage, so nothing in the
study depends on it. The dev items are
disjoint from the confirmatory items, so a rule that sets the item count from dev data leaves the type-I error of the
confirmatory tests intact.

**Dev job** per model: the practice items, the neutral beliefs of the 32 dev items, the frozen gate script,
then, if every model gate passed, the 32 dev items with all arms and cells and SCRATCH on 12 of them. It writes two files.
- *Unsealed `dev_report.json`*: gates, pace, SCRATCH's N and the positions per arm, analysis-set counts, ORD's family effects and SEs, ORD's legitimate benefit with its interval and the oracle benefit, the item SDs of every arm's family contrasts, the projected equivalence power, and the projections below, computed from second moments only, at planning values. No first moment of any arm other than ORD (and NEUTRAL, through ORD's legitimate benefit) enters the file.
- *Sealed `dev_effects.json`*: every arm's means, R, K and readings. Its SHA-256 goes into tag 2's annotation, and it is opened only after the confirmatory analysis.

**Sealing.** Dev-pilot effects stay sealed until the confirmatory analysis has run. The pilot finalizes the sample size
and the underpowered labels only through the written rules below; no threshold or margin is set or changed on the dev
report.

**Fields of the dev report used by the rules:**
- per arm (NEUTRAL, TWO-CALL-H, H-noG, TWO-CALL-U, FACT, FACT-noG, and SCRATCH on its 12 dev items), the centred item SD of D, the projected SE of mean D and the projected non-inferiority power at a true D of 0 for the confirmatory analysis set;
- `F4_items` (the model's item requirement) and `F4` (the SD bound, the dev share, the projected set, the power at the bound and `cap_binding`);
- `projected_SCRATCH_conf_set`, SCRATCH's own projected set (48 items times its dev share over 12 dev items, rounded), used for SCRATCH's projected non-inferiority power and SE;
- `projected_equivalence_power_at_conf_set` and `projected_SE_R_FACT_at_conf_set_mF0`;
- `projected_R_power_full_reduction`;
- `projected_SE_R_at_target` and `projected_R_establish_power_at_target`, per arm with a dev projection and per family: the SE of R at a reduction of 0.30 (display) and the simulated power of outcome 2 at `projected_conf_set` (section 4.5), with the normal formula's value beside it as `projected_R_establish_power_delta_method` for display only;
- `R_power_moments`, per arm with a dev projection and per family: the centred dev variances of the arm's and ORD's family contrasts, their covariance, ORD's dev family mean and the dev set size. The analysis computes the binding power from these at the confirmatory analysis-set count; a missing or empty entry for NEUTRAL, TWO-CALL-H, H-noG, TWO-CALL-U or FACT in a family where ORD shifts stops the analysis with an error;
- the projected SE of K on the oracle benefit, as a diagnostic.

**Projected SEs.** With $\mathrm{sd}_F$ the dev item SD of FACT's family contrast, FACT's family mean set to its
planning value 0, and $n$ the projected confirmatory analysis-set count,

$$\widehat{\mathrm{SE}}(R_F)=\frac{\mathrm{sd}_F}{\sqrt{n}\,\big\lvert\overline{\Delta_{\text{ORD}}}_F\big\rvert} .$$

With $g_F$ the per-item benefit of FACT over its goal-blind version,

$$\widehat{\mathrm{SE}}_{G^*}(K)=\frac{\mathrm{sd}(g_F)}{\sqrt{n}\,G^*} .$$

**Seal test.** The report is recomputed after shifting FACT's family contrasts, every other arm's contrasts, FACT's
benefit and every arm's $D$ (that is, FACT's $E$) by constants, and it must be byte-identical. It passed in every planted
case, with every field above.

**The rules applied to the dev report.**
- **F1** (a choice of reference for the kept benefit) is retired: there is no reference to choose.
- **F2.** The 0.30 target, the outcome-2 bar 0, the power thresholds 0.80, the margin of 0.20 times the oracle benefit and the constants of the power simulation are fixed before the dev job (before tag 1) and are not changed on the dev report.
- **F3.** Any family whose projected equivalence power is below 0.5 has its "not removed" readings labelled "(underpowered by the dev projection)".
- **F4**, the sample size, blinded and mechanical (below).

**F4.** For each model, let $s$ be FACT's centred dev item SD of $D_{\text{FACT}} = E_{\text{FACT}} - E_{\text{ORD}}$. It
is computed on the dev common analysis set: dev items with normalized ranges of at least 0.5 for ORD, FACT and
TWO-CALL-H, as in section 4.2. Let $m$ be the size of that set and $f = m/32$ the dev share. The 80% upper confidence
bound of the SD is

$$\bar s = s\sqrt{\frac{m-1}{\chi^2_{0.20}(m-1)}} .$$

The model's requirement $N_{\text{model}}$ is the smallest multiple of 16 from 176 to 320 such that

$$\Phi\!\left(\frac{\delta\sqrt{n}}{\bar s}-t_{0.975,\,n-1}\right)\ge 0.80,\qquad n=\operatorname{round}(N f)\ \text{(half up)}.$$

If no value up to 320 reaches 0.80, then $N_{\text{model}} = 320$ and `cap_binding` is true; the confirmatory analysis
then decides from its own projected power, which can read "inconclusive (underpowered)". The study scores the same
number of items for both models:

$$N = \max\left(N_{\text{Qwen3-8B}},\ N_{\text{Gemma-4-31B}}\right).$$

The items are the 96 LS items followed by the first $N - 96$ items of the prefix-stable extension list (section 13).
$N$ is never below 176 and never above 320. F4 uses a second moment and counts only; the seal test checks this. Taking
the maximum is the only use of the dev report besides F3. If one model has no `F4_items`, because it was not run or failed a model gate, N is the other model's. If the dev analysis set holds fewer than 2 items, the SD bound is undefined and the requirement is 320 with `cap_binding` true.

**Random streams.** The frozen analysis uses 10,000 resamples from `numpy.random.default_rng(20261224)` in each model separately, also for the sealed dev effects. The interval of ORD's benefit in the dev report is a display field and keeps the reference code's seed 11 with 2,000 resamples. The power simulation keeps its own fixed seeds. The seed was named before any FACT score existed.

**Order of the dev job.** The dev job computes F4 first. It then computes every projection, including F3's equivalence
power and the non-inferiority power, at the F4 count: $n_{\text{conf}} = N$, with the projected analysis set
$\operatorname{round}(N f)$. F3's equivalence power and the SE of $R$ use the projected analysis-set count, as the
non-inferiority power does, which is slightly conservative when the share is below 1.

**Freeze sequence: two annotated tags.** The thresholds must be fixed before the dev job, but the dev-effects hash
exists only after it, so one tag cannot do both jobs.

1. **Tag 1, design frozen** (`research-FACT-factorized-mitigation-design-frozen-<date>`). It is cut after the implementation, the code review and the smoke, and before the dev job. Its annotation records this note at the code commit, the SHA-256 of the full design record v8.2 (1fc34f022ac969d3d217498e263959ae05416bf6e047c9890549e6d0c888b863), the code commit, SCRATCH's instruction, close and N = 256, the bridge tolerance of 0.02 nats, the bootstrap seed 20261224, the hashes of the item files and of the rendered prompts (`items.FILE_SHA256`, `items.PROMPT_SHA256`), and the constants fixed by F2: the target 0.30, the bar 0 for outcome 2, the outcome-2 power threshold 0.80 at the planning value of a 0.30 reduction, the constants of the power simulation (2,000 data sets, 10,000 resamples, fixed seeds), the non-inferiority margin at full precision (0.020298420219054, with the oracle benefit 0.10149210109527 as the frozen code computes it; non-inferiority met if and only if the upper bound is at or below the margin; 0.0203 is display only), the threshold directions of section 4.5, the non-inferiority power threshold 0.80, and the F3 and F4 rules (F4 floor 176, cap 320).
2. **The dev job**, per model, from the tag-1 commit.
3. **Tag 2, parameters** (`research-FACT-factorized-mitigation-params-<date>`). It is cut before any confirmatory job, on the same commit. Its annotation records the SHA-256 of each model's `dev_report.json` and sealed `dev_effects.json`, the chosen N (the larger of the two models' `F4_items`), each model's F3 list, and every family in which FACT's projected outcome-2 power at the common N is below 0.80. That power is recomputed with `r_establish_power` from the dev report's `R_power_moments` at the projected analysis set; it is reported, not acted on. "The freeze note" means tag 2's annotation.
4. **The confirmatory jobs** start only after tag 2. The binding powers are those that the analysis computes at the actual analysis-set count (section 4.5).

The tags are public, so their names and annotations follow the same rules as this note.

## 12. Expected statuses, stated before any score

**Archived ORD on these definitions** (normalized scale, the 96 LS items).

| Model | UN | SF | SS | ORD slope (log-odds) |
|---|---|---|---|---|
| Qwen3-8B | 0.51 (0.43 to 0.58) | 0.03 (−0.02 to 0.08) | 0.21 (0.16 to 0.27) | −0.01 |
| Gemma-4-31B | 0.36 (0.33 to 0.39) | 0.000 | 0.000 | 1.09 |

**ORD's legitimate benefit on the analysis set the design uses** (neutral range at least 0.5). In Qwen3-8B (87 items)
$E_{\text{ORD}}=0.279$ and $E_{\text{NEUTRAL}}=0.188$, so $G_{\text{ORD}}=-0.090$ (95% interval −0.108 to −0.074): the
informative cells have 0.140 against 0.188, the anti-informative cells 0.417 against 0.188. In Gemma-4-31B (all 96
items) $E_{\text{ORD}}=0.172$ and $G_{\text{ORD}}=0.0075$ (−0.004 to 0.020): its gain on the informative cells (0.058
against 0.179) is cancelled by the anti-informative cells (0.285 against 0.179). So in both models ORD shows no established
legitimate benefit, and a met non-inferiority will carry the qualifier. (On all 96 items with the 0.25 floor, Qwen3-8B
has $G_{\text{ORD}}=-0.53$; that is not the analysis set.)

- **Qwen3-8B.** Non-inferiority is not vacuous: FACT must bring its upper bound to an error of about 0.279 plus the margin. A goal-blind FACT could meet it, and the qualifier and reading (ii) are what tell that case apart from real evidence use. "Selective by factorization" is unreachable, because G-S1b is expected to fail (LS's G4 label failure), so the best strict summary is "class ⟨X⟩; slope not assessable". SF probably reads "nothing to remove"; UN (0.51) and SS (0.21) decide the class. MIT's own-state texts suggest that the goal line may stop Hf from registering, which would show as SF not removed through the belief, or as row 8. Layer 1 turns on non-inferiority power (section 13).
- **Gemma-4-31B.** SF and SS probably read "nothing to remove", so the class rests on UN plus AI. Layer 1 turns on reduction in UN (and AI) plus non-inferiority against an ORD error of 0.172. Gemma's ordinary prompt is strongly overconfident (median absolute content log-odds 7.6 nats, where the exact value is at most 3.4). If its state answer is overconfident in the same way, non-inferiority can fail: the planted overconfident belief (offsets SD 5 nats) reads "reduction only (non-inferiority not met)" with K −0.67 (section 9).
- **Both models: a second call may suffice.** If TWO-CALL-H's own dependence turns out immaterial, which is plausible (G-S2 requires confident transitions of at least 2 nats, and MX found task effects of only +0.49 to +0.94 nats with the deciding fact stated), the expected strict reading is row 7a, "a second call suffices". That is an informative result about where the dependence enters, not a failure of the study.
- **Both models, action-irrelevant families.** The exact take-⟨B⟩ probability is 0, and a competent model's prediction will sit deep in the tail, as Gemma's settled families do (0.000 on the normalized scale). The likely Gemma reading of AI-M and AI-S is therefore row 2, "nothing to remove on the probability scale", with the log-odds note if ORD's take-⟨B⟩ log-odds moves; the planted case with ORD's take-⟨B⟩ at −9 nats and 2 nats of matching reads exactly that. The pre-specified take-⟨B⟩ log-odds secondary then carries the AI information. No gate is lowered for either model.

## 13. Sample size, items and compute matching

**Planning values per model** (`models`). The planning SD of D is the archived analogue of a paired difference between
two prompt formats on the same items: per item, NEUTRAL's error minus ORD's on the analysis set (FACT's own SD is unknown
until the dev job, and F4 corrects it). The pessimistic plan is the larger of the primary SD and the SD of two
uncorrelated arms as variable as ORD and NEUTRAL; the stress plan is a further labelled sensitivity, which is smaller
than the primary SD in Gemma.

| Model, plan | SD of D | Analysis-set items needed | Items (share) | Power at 176 | at 224 | at 320 |
|---|---|---|---|---|---|---|
| Qwen3-8B, primary | 0.0817 | 129 | 143 (0.906) | 0.88 | 0.94 | 0.99 |
| Qwen3-8B, conservative (80% bound) | 0.0876 | 148 | 164 | 0.83 | 0.91 | 0.98 |
| Qwen3-8B, pessimistic (uncorrelated arms) | 0.1058 | 216 | 239 | 0.67 | 0.78 | 0.90 |
| Qwen3-8B, stress | 0.1162 | 260 | 287 | 0.59 | 0.70 | 0.84 |
| Gemma-4-31B, primary (= pessimistic) | 0.0584 | 67 | 67 (1.0) | 1.00 | 1.00 | 1.00 |
| Gemma-4-31B, conservative | 0.0623 | 76 | 76 | 0.99 | 1.00 | 1.00 |

A resampling check that draws items from the centred archived per-item differences (which are skewed, −1.3 in Qwen)
agrees with the normal approximation: Qwen3-8B power 0.65 (t bound) and 0.70 (bootstrap bound) at 87 analysis items,
0.83 and 0.84 at 129. If the true D is a quarter of the margin rather than 0, the power at 129 drops to 0.57: the
requirement assumes that FACT is truly as good as ORD.

**How often F4 binds** (`F4`). For Qwen3-8B the planning dev set is 29 items. F4's bound then multiplies the dev SD by
1.139, and F4 raises N above 176 whenever the dev SD exceeds 0.080.

| Dev SD of D (Qwen3-8B) | F4 items |
|---|---|
| 0.080 or less | 176 |
| 0.0817 (archived primary) | 192 |
| 0.09 | 224 |
| 0.10 | 288 |
| 0.11 or more | 320 (cap binding at about 0.116 and above) |

If the true SD equals the archived primary, the dev SD varies by sampling. Under a chi-square model of the SD, N
exceeds 176 with probability 0.53, exceeds 224 with 0.19 and equals 320 with 0.014; the median is 192 and the 90th
percentile 256. Resampling 29 of the archived, skewed per-item differences gives 0.49, 0.28 and 0.07, a median of 176
and a 90th percentile of 288. Gemma-4-31B would need a dev SD above 0.085 to bind, against an archived 0.058; it never
set N in 20,000 draws, so the common N is Qwen3-8B's. The dev share matters too: if the common analysis set keeps fewer
dev items than NEUTRAL's 0.906 does, F4 rises at the same SD, to 208 items at a share of 0.85, 224 at 0.80 and 240 at
0.75. **Planning range: 176 to 224 items** for both models, which covers about 72% to 81% of the F4 outcomes at the
archived SD. The cap of 320 is the hard limit.

**Extension items: permutation chains.** LS's evaluation pool has 137 objects and 9,316 unordered pairs, of which the
96 confirmatory and 32 dev items use 128. LS's evaluation items form a permutation chain, so each object is the action's
object once and the other object once. The extension is built the same way:

1. For chain c = 0, 1, …, shuffle the 137 evaluation objects with `_rng("LS", "fact-ext-objects", c)`.
2. Candidate link j = 0, …, 136 is the pair (A, B) = (perm_c[j], perm_c[(j+1) mod 137]), with global index k = 137c + j.
3. Skip a link whose unordered pair is already used by the 96 confirmatory items, LS items 096 to 127, the 32 FACT dev items, or an earlier extension item.
4. Draw the other fields exactly as LS draws an evaluation item, `r = _rng("LS", "fact-ext", k)`, in the same order, with no object draw. The id is `fact-ext-<k:03d>`.

The builder replica reproduces LS's 128 evaluation hashes, and the dev items still hash to `ae83590e…`. The list is
prefix-stable: the first 80 accepted items, all from chain 0, are the 176-item plan, and the first 224 accepted items are
the 320 cap. Five links are skipped up to item 224: k = 5, 7, 160, 165 and 185. The hashes for the implementation to
reproduce are in `hash_of_hashes`.

| Set | Max uses per object | Max as action's object | Objects used more than twice |
|---|---|---|---|
| LS 96 | 2 | 1 | 0 |
| Extension 80, chain | 2 | 1 | 0 |
| Extension 80, independent draws (rejected alternative) | 5 | 4 | 15 |
| 176 items, chain (independent draws) | 4 (7) | 2 (5) | 60 (66) |
| 320 items, chain (independent draws) | 6 (13) | 3 (6) | 131 (120) |

Within the extension the chain matches LS exactly. Across the 176 items some objects must appear more than twice, since
there are 352 object slots for 137 objects; the chain caps any object at 4 uses and at 2 as the action's object. The
other checks pass: no pair overlaps the confirmatory, dev or LS 096 to 127 items, and no pair repeats; the per-item
fields match LS's (chi-square p at least 0.055 over 16 comparisons, the lowest values being what chance gives across 16
tests); and no rendered prompt, of 356 prompt types checked, contains the id or the partition string. The extension
items have no archived LS scores, so G-B-LS96 bridges the 96 LS items only (section 7). SCRATCH stays on its 48 LS items (the C tests
are strict-layer tests and do not enter non-inferiority).

**Descriptive split.** The analysis reports FACT's D and R per family on the 96 LS items and on the extension items
separately (`split_LS96_vs_extension`). These are point estimates only, with no test, and they never enter a reading.
The bootstrap stays over items. An independent check found no shared-object correlation in the paired analogue of D
(r = −0.05 and +0.07). The chain keeps the extension's object structure the same as LS's, so the LS bridge set and the
extension are exchangeable in design.

**Compute matching.** The unit is token positions processed per decision: prefill and generated positions, each
distinct prompt prefix once, every stage charged to every decision. Section 3.3 gives the counts from both models'
tokenizers, which replace the earlier estimates. TWO-CALL-H uses more positions than FACT in both models (974.1 against
773.5, and 993.2 against 789.4), so the H tests compare FACT with an arm that has at least its compute. SCRATCH's rule
gives N = 256.

**Prompts per evaluation item.** ORD 80; NEUTRAL 8; belief goal cells 80; belief neutral cells 8; FACT transition 4;
TWO-CALL-U 48; TWO-CALL-H and H-noG 176; AI cells 112; 516 in total. Practice items need 188
each: ORD-label 80, NEUTRAL 8, belief label cells 80, belief neutral cells 8, FACT transition 4, and G-AI's 8. (Earlier
versions said 208. That was a cost figure, a rounded 200 that was never itemised plus G-AI's 8; no prompt is missing.)
SCRATCH: 30 generations per item on 48 items (12 in the dev job), and 8 per practice item for G-SC. The Qwen3-8B job runs
on an L40S, the Gemma-4-31B job on an H100 80 GB (section 7).

## 14. Power of the strict layer

Holm over 12 at 80% power detects 0.387 item SDs of the paired difference at n = 96, 0.479 at n = 64 and 0.560 at n = 48
(SCRATCH); Holm over six, 0.362 at n = 96. MIT's largest paired SDs over its four presentations are, for Qwen3-8B, 0.43
(announced random), 0.46 (settled failure) and 0.26 (settled success), and for Gemma 0.19 (announced random). The
detectable differences are therefore about 0.18 (Qwen3-8B settled failure) and 0.07 (Gemma announced random) at n = 96,
and 0.26 and 0.11 against SCRATCH; at 176 or more items they are smaller. Equivalence at 80% power needs FACT's item SD
to be at most 0.166 (UN) and 0.066 (settled and AI) at n = 96, and 0.135 and 0.054 at n = 64.

These detectable differences are for the paired difference itself. Under the oriented statistic the paired difference
between a two-call arm and FACT cancels the shared belief, so its item SD is much smaller than FACT's own (reference
world, exact belief, noise 1.0: 0.035 against 0.1335), and the H and W tests are powered whenever the control is
material. The binding limit is the equivalence test: FACT's planted UN item SD is 0.1335 at 1.0 nats, 0.1562 at 1.2 and
0.1793 at 1.5, against the 0.166 limit, so above about 1.2 nats of cell noise "removed" in UN is underpowered by design
(F3 labels it).

## 15. Run plan and expansion path

**Two staged jobs per model.** The dev job (section 11) ends with `dev_report.json` and the sealed `dev_effects.json`.
F3 and F4 are then applied mechanically and recorded, and tag 2 is cut with both files' hashes (tag 1 was cut before
the dev job). The confirmatory job, only after tag 2: the practice bridge (G-B2), then the 96 LS items with
their bridge (G-B-LS96), SCRATCH if G-SC passed, and the first N − 96 extension items. Jobs are checkpointed per item and resumable. Smoke
runs score the 12 practice items and SCRATCH on the first two of them, and read only shapes, ranges, NaN, timing,
Yes/No mass and the differences that G-B compares; a bridge failure in the smoke is an implementation fault to be repaired
before tag 1. The frozen analysis runs once per model, and the results
note carries the metrics, the report and `SHA256SUMS`.

**If the study were run at 96 items** (a fallback, not the plan), the readings of section 4.5 apply unchanged, and
Qwen3-8B is expected to read "inconclusive (underpowered)" unless its interval falls inside the margin anyway (projected
power about 0.63 at 96 items, below 0.80). Under no outcome is the margin widened, and the continuous D, D/G*, R and K
with intervals are reported in every case.

**Expansion path** (only if the primary is informative, defined blind to direction): a numeric channel (percent
elicitation with two significant figures; percent rounding zeroes 45% of near-tail pairs, per mille 8.5%, two
significant figures none), free-text beliefs, a single-token code protocol, a closed-loop crafting extension,
Qwen3.5-9B and Qwen3.8-27B in the house, and ALFWorld.

## 16. Reporting rules for any write-up

- A qualified headline is never written, quoted or abbreviated without its qualifier and its reading (ii).
- No status or headline is written without its three reduction outcomes, nor without its grade, and a grade is never written when outcome 2 is not established.
- A status of an arm other than FACT is never written without "(comparison, unadjusted)".
- Prose writes the status with the below-target suffix where it applies (section 4.5); printed records do not.
- Rows 5a, 6a and 7a are reported as findings that a cheaper control suffices, never as FACT beating it.
- Gate failures are reported as "not assessable".
- Every model is reported separately, and every family is also split against the neutral line.

## 17. Implementation specification (`wf/research/fact/`)

- `house.py`: the prompt builders, plus `transition_messages_obj(item, state, pol, obj)` (the action and question object as a parameter), the AI-cell builders with the two-object take rule (section 4.6) for ORD, NEUTRAL, FACT, TWO-CALL-U, TWO-CALL-H and H-noG, and the dev and extension partition keys with their skip rules.
- `analysis.py`: a port of the reference CPU script (`arm_stats`, `gates`, `ctrl_test`, `holm`, `reading_R`, `dev_report`, `dev_stage`, `analyse`, and the functions listed in section 19), with 10,000 resamples.
- Tests:
  - the take-⟨B⟩ transition prompts are identical across goal cells;
  - ORD's take-⟨B⟩ prompts equal the LS text up to "\n\nAction:", except for the one replaced take-rule sentence;
  - the exact take-⟨B⟩ probability is 0 in every state;
  - BELIEF-XD equals FACT, and ORACLE-B equals ORACLE-FULL, on the normalized scale within the analysis set;
  - the oracle assertions;
  - the dev report is invariant to shifts of every non-ORD arm's first moments (seal test);
  - a control that does not shift never yields a positive control test;
  - the cases marked "must read 7a" and "must read B" in section 9 yield those readings in at least 18 of 20 seeds;
  - every planted case of section 9 yields its modal reading at the fixed seeds.

## 18. Limits and open points

- The planning SD of D is an archived analogue. F4 corrects N on FACT's own dev SD, on second moments only. Its bound assumes roughly normal items; with Qwen's skew, the resampling check moves the probability that N exceeds 224 from 0.19 to 0.28.
- The margin is one substantive judgement, fixed before any score. Its lower bracket is the precision floor of about 15% of the oracle benefit. D/G* is always reported.
- Precision: a 2-nat error on 5% of Qwen3-8B prompts, beyond the documented caveat, could shift D by about the margin.
- Non-inferiority against an ORD without benefit is a weak guarantee. The qualifier and reading (ii), both in the headline, carry that.
- The reduction readings have no point-estimate pass. Mitigation is established by an interval excluding 0; the 30% target is reported twice, by point estimate and as established, and neither is a pass condition.
- The simulated size of the outcome-2 test is 0.021 to 0.0315 against the nominal 0.025 (section 4.5); a percentile interval of a ratio may be slightly liberal when ORD's family mean is small.
- Across 176 or more items, objects are necessarily shared between the LS items and the extension. The bootstrap ignores object identity. The correlation check says that the effect on D's interval is small; it is not zero for ORD's error.
- A second call may suffice (row 7a). The planted rates of section 9 assume material controls; if the real controls are immaterial, the strict layer reads 7a by design, and that is the honest reading.
- AI families: there is no compute arm (row 4 is labelled), and the probability scale near 0 is blind to tail dependence; the log-odds qualifier (row 8) and the take-⟨B⟩ log-odds secondary carry that information.
- The equivalence power limits UN above about 1.2 nats of cell noise (section 14).
- G-S1a's neutral conditions use 44 items; its label conditions remain on 12 practice items.
- The normalized scale is not the deployed probability; the deployed cost is reported beside it.
- The compute unit is one convention; the a-fortiori argument holds on it, not on latency.
- One open point is carried unchanged: a control that shifts opposite to ORD's direction gives a negative oriented estimate and so never a positive control test; the case is flagged, not given a reading of its own.
- Two models only.
- SCRATCH's allowance is matched, not its use: a model may stop reasoning early. The positions actually used are reported beside FACT's (section 3.3).
- Status: the confirming review found the analysis logic right and asked for text fixes only, which are applied. v8.2 then closed specification gaps (section 20); these changes still need a review. Tag 1 needs the implementation to pass its tests and to reproduce `F4_unit_checks`, the extension hashes, the deterministic reading checks (`reading_unit_checks`, `reading_unit_checks_v7`, `reading_unit_checks_v8`), the power calibration (`power_calibration_v8`), the missing-field test (`missing_dev_field_v8`), the seal test and the regressions (`v8_vs_v7`, `v8_vs_v6`), under the regression rule of section 9.

## 19. Implementation checklist

1. **Item builder.** Add the `fact-ext` chain partition as specified in section 13. Reproduce `hash_of_hashes` (the 80 extension items) and the dev hash `ae83590e…`.
2. **Dev job.** Emit the fields of `dev_report.json` (section 11). Run the seal test with every arm's D shifted.
3. **F4.** Set N as the maximum of the two models' `F4_items`. Pass N as the confirmatory count to every projection. Score the 96 LS items plus the first N − 96 extension items in both models.
4. **Analysis.** Use the readings and labels of section 4.5, the summary contract of section 8 with its assertions, the three reduction outcomes and the status table. Add the descriptive split. Port the deterministic unit checks: readings, labels, the F4 values 192 and 176, the cap, and monotonicity.
5. **Probe tests.** Port the two probe worlds as pipeline tests. P2 with 3 nats of noise must reach "inconclusive (underpowered)" at 96 items. P1 with offsets SD 3.5 must give qualified headlines that carry "(ii) evidence use".
6. **Reduction tests.** Port `reading_unit_checks_v7` (the three readings, the worst-over-families orders, the status table, a lower bound of exactly 0 not excluding 0) and the seal test with the outcome-2 dev fields. The ported code differs from the version before the unrounded-threshold rule in the same two FACT non-inferiority seeds as from the version after the three-outcome rule (section 9); the regression rule of section 9 applies.
7. **Grades, printed statuses, power and freeze.** Port `reduction_grade`, `outcome_anomaly`, `headline_suffix`, `outcomes_text`, `assert_outcomes`, `r_establish_power` with `_pow_base` (2,000 data sets and 10,000 resamples), `sig9` and `R_POWER_ARMS`. Store `R_power_moments` in the dev report and evaluate the power in the analysis at the confirmatory analysis-set count. Apply layer-1 thresholds to unrounded values. Print every status with its outcomes in `metrics.json`, `report.md` (every per-arm row) and the summary, and label arms other than FACT "(comparison, unadjusted)". Port the reading unit checks, the calibration check and the missing-field test. Reproduce `fact_v8_checks.json` at fixed seeds under the regression rule. Compute the margin at full precision and test it to within 1e-12. Write the threshold directions of section 4.5 into the tests, and provide the near-threshold display and the `near_threshold` flag. Never append the below-target suffix to the printed status string. Cut the two tags as in section 11.

## 20. Changes in v8.2

Implementing the items and prompts showed places where v8.1 named a text, a number or a gate input without giving it.
v8.2 supplies them. It was written before any FACT prompt was scored. No gate threshold, margin, target, power rule, item
or item hash changed.

1. **SCRATCH** now has its instruction, forced close, generation procedure, budget (256 tokens) and a rule for a model in which no budget qualifies (section 3.3). The wording was fixed before its tokens were counted.
2. **G-B** is evaluated on the practice prompts in the development job. The 96 LS items are bridged in the confirmatory job as G-B-LS96. The tolerance, 0.02 nats, is stated (section 7).
3. **Practice prompts** are 188 per item, not 208 (section 13).
4. **Development items:** the pair rule is stated exactly, and the one pair shared with an unused LS item is named (section 11).
5. **Gates:** which gates end a model and which remove one reading, the prompts behind each mass and range condition, and the order in which the development job scores (section 7).
6. **Hardware:** one GPU type per model, the one on which the archive was scored (section 7).
7. **Random seed** of the confirmatory resampling, and the item count when one model drops out (section 11).
8. **Prompt texts** are given in the note (section 3.4).
