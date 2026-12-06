# Workstream E results: does the goal move the retrieved state, or the prediction given the retrieved state?

**Status: exploratory study with a frozen procedure.** Design: [E_mechanism_design.md](E_mechanism_design.md) (frozen
at `research-E-design-frozen-2026-12-04`; deviation D1 is provenance only; run record in its section 14; gate outcome
recorded after section 15). Metrics: `/storage/ice1/2/1/gmat3/research/E/analysis/metrics.json`, copied as
[E_metrics.json](E_metrics.json), SHA-256 `e8bd2757b69064fea46d9340eccee82ffe63a8aa371b8cd06c44148887ee1411` (analysis
job 7565099, commit 010e0af). Every number below is read from that file. Intervals are 95% game-clustered percentile
bootstrap intervals (2,000 resamples). GPU use: about 4.0 GPU-hours.

[Post hoc note, 2026-12-06: an adversarial audit found that some sentences below say more than the evidence
supports. They are left as written, each followed by a bracketed, dated correction. The corrections, and the numbers
behind them, are in section 7, "Post hoc additions after the audit of 2026-12-06".]

## 1. What was done, in plain words

**Background.** The goal effect is the change in a model's log-odds that an ALFWorld action succeeds when only the
task line changes, from the real task (naming the action's object, *aligned*) to the same task naming another object
in the room (*swapped*). It is measured on actions whose failure the visible history already settles. Earlier work
found it in every competent model, and found that stating the deciding facts in the prompt removes little of it.

**The question.** Predicting an action's outcome involves at least two steps: retrieving the fact that decides it
(for example, "is the agent at cabinet 3?") and applying the environment's rule to that fact. Does the goal move the
fact the model states (*retrieval*), the prediction given the stated fact (*application*), or both?

**The prompts.** Each item is scored in several response layouts, using the project's few-shot prompt with the final
line replaced. All answers are teacher-forced; the readout is log p(Yes) − log p(No) at the answer position.

- **Direct**, in two polarities: "will this action succeed?" and the reversed "will the environment reply 'Nothing
  happens.'?". A generic shift toward "Yes" moves both polarities the same way; a change of belief moves them in
  opposite directions, so polarity-averaged quantities remove the generic shift.
- **Chain**: question 1 asks the deciding fact (correct answer No; "Yes" is the fact that would let the action
  work), and question 2 asks the outcome. Question 1's answer is read (retrieval), then forced to "No" (the correct
  fact) or "Yes" (the counterfactual one), and question 2 is read after it.
- **Twin**: question 1 replaced by a related question whose correct answer is Yes, to separate a specific shift
  toward the enabling fact from a generic yes-shift.
- **Format control**: question 1 replaced by "Is the action above written in English?", answered Yes. This keeps the
  two-question layout while the stated fact does not bear on the outcome. [Correction 2026-12-06: Qwen's own answer
  to this question is "No" on most items, and "No" more often under the swapped task than under the aligned one. So
  the forced "Yes" is a statement the model mostly rejects, and rejects more under the swapped task; the control is
  not a neutral two-question baseline. See section 7.2.]

**Conditions:**

- aligned task;
- swapped task;
- neutral task ("explore the room");
- the listed word: the swapped task plus "The following word appears in this note: [object]", against the same
  sentence with a control object (a replication of the lexsem contrast with other controls).

**Arms:**

- **Qwen3-8B, plain text** (primary).
- **Llama-3.1-8B-Instruct, chat template** (primary).
- **Qwen3-8B with the empty think block** (secondary, descriptive; no numerical floor by design).

**Items.** 1,200: 900 later-step items (110 games) whose history does not name the action's object, and 300 step-0
items (120 games). The *known* subset is the items whose deciding fact and twin the model answers correctly under the
neutral task.

**Quantities** (aligned minus swapped, per item, then averaged). With $D^\pm$ the direct readouts:

$$\text{Bel}_0 = \tfrac12(\Delta D^+ - \Delta D^-),\qquad \text{Bias}_0 = \tfrac12(\Delta D^+ + \Delta D^-).$$

$\text{Bel}_0$ is the direct belief effect and $\text{Bias}_0$ the generic yes-shift. With $R_1$ and $T_1$ the
question-1 readouts of the state question and its twin, the specific retrieval shift is

$$\text{Ret} = \tfrac12(\Delta R_1 - \Delta T_1).$$

$\text{App}_{-}$ and $\text{App}_{+}$ are the polarity-averaged goal effects on the prediction after the stated "No"
and after the stated "Yes". $\text{Fmt}$ is the same after the format control.

The shares:

$$s_{\text{app}} = \frac{\overline{\text{App}_{-}}}{\overline{\text{Fmt}}},\qquad s_{\text{exc}} = \frac{\overline{\text{App}_{-}} - \overline{\text{Doubt}}}{\overline{\text{Fmt}}},\qquad s_{\text{gate}} = \frac{\overline{\text{App}_{-}} - \overline{\text{App}_{+}}}{\overline{\text{Fmt}}}.$$

- The *application share* $s_{\text{app}}$ is how much of the goal effect survives once the correct deciding fact has
  been stated.
- $\text{Doubt}$ is the push after "No" that a model holding its stated "No" with a small, goal-independent doubt
  would show. So the *excess share* $s_{\text{exc}}$ says whether that push exceeds coherent doubt.
- The *gating share* $s_{\text{gate}}$ (descriptive) compares the pushes under the two stated facts.
- The *mediated share* is the part of the goal's effect on the response's own marginal prediction that runs through
  the stated fact: the natural indirect effect over the total.

**Zones** (design section 6):

- *Retrieval*: below −0.25 nats "away from the enabling state"; −0.25 to 0.25 "no specific shift beyond 0.25 nats";
  above 0.25 "toward".
- *Application and mention shares*: below 0.25 "removed", 0.25 to 0.75 "partly kept", 0.75 to 1.25 "kept", above 1.25
  "larger".
- *Excess share*: below −0.25 "below the doubt model", −0.25 to 0.25 "within", above 0.25 "beyond".
- *Mediated share*: below 0.25 "little", 0.25 to 0.75 "partly", above 0.75 "mostly".

An interval touching two zones reads "undecided". A reading is *fragile* when an interval end lies within two
numerical floors of a boundary. [Correction 2026-12-06: the rule compares the interval ends of 900-item means with a
per-item floor, so it marks almost every reading fragile (31 of 34 flags in the Qwen plain and Llama arms). It is
conservative and carries little information; "fragile" below does not mean a reading would change on other
hardware. See section 7.4.]

## 2. Gates

| Arm | Integrity | Lexsem reproduction (450 items) | Readout mass | Uses the stated fact (G4) | Polarity (G6) | Known items, later / step 0 |
|---|---|---|---|---|---|---|
| Qwen plain | pass | max difference 0.0 nats | pass (min 0.993) | pass: +3.23 and +4.43 nats | pass | 189 / pass |
| Llama chat | pass | max difference 0.0 nats | pass (min 0.976) | **fail**: +0.51 nats (later), +0.43 (step 0) | **fail**: reversed question answered "Yes" on 47.7% (later), 54.3% (step 0) | 109 (fewer than 150) / 0 |
| Qwen think block | pass | max difference 0.0 nats | pass | pass: +8.15 and +8.75 nats | pass | 380 / 300 |

G4 requires the neutral-task prediction to depend on the stated fact by at least 1 nat on average in each polarity.
G6 requires each polarity question to be answered correctly on at least 70% of items. Numerical floors (A40 against
L40S, 100 items): 0.169 nats (Qwen plain), 0.118 nats (Llama chat).

**Consequence.** For Llama, the application, excess, gating and mediated shares and the joint account are "not
assessable: the prediction does not use the stated state". Every Llama reading is flagged "yes-bias not separated",
and its retrieval shift is still read. Its known subset is not read. Both Qwen arms are read in full.

## 3. Readings, later steps (primary stratum)

| Quantity | Qwen plain | Qwen think block (descriptive) | Llama chat |
|---|---|---|---|
| Direct belief effect $\text{Bel}_0$ (nats) | 1.174 (1.036 to 1.301) | 4.716 (4.301 to 5.096) | 2.242 (2.032 to 2.450) [2026-12-06: success polarity only, because the polarity gate failed; polarity-averaged 1.495 (1.367 to 1.623); section 7.3] |
| Generic yes-shift $\text{Bias}_0$ | 0.057 (−0.005 to 0.121) | −2.237 (−2.498 to −1.960) | 0.747 (0.660 to 0.835), not separated |
| Retrieval shift (nats) | 0.218 (0.148 to 0.289): **undecided** (no shift / toward), fragile | 1.813 (1.550 to 2.079): **toward the enabling state** | 0.180 (0.149 to 0.210): **no specific shift beyond 0.25**, fragile |
| ... location questions only | 0.330 (0.236 to 0.423), 435 items: undecided | 1.892 (1.511 to 2.288): toward | 0.112 (0.063 to 0.157): no shift |
| ... other questions | 0.113 (0.023 to 0.199), 465 items: no shift | 1.739 (1.393 to 2.058): toward | 0.244 (0.205 to 0.283): undecided |
| Application share | 0.912 (0.829 to 1.010): **kept**, fragile [2026-12-06: 1.036 (0.976 to 1.102) with the direct belief effect as denominator; section 7.2] | 0.691 (0.641 to 0.750): **partly kept** [2026-12-06: 0.556 (0.505 to 0.605) with the direct denominator; section 7.2] | not assessable |
| Excess share | −0.226 (−0.307 to −0.163): **undecided** (below / within the doubt model), fragile [2026-12-06: almost no power against an outcome-level account here; section 7.1] | −1.055 (−1.181 to −0.948): **below the doubt model** | not assessable |
| Gating share | −0.308 (−0.392 to −0.241): undecided (smaller after "No" / about the same) | −1.109 (−1.233 to −1.000): smaller when the stated fact rules success out | not assessable |
| Mediated share | 0.023 (0.015 to 0.033): **little through the stated state** [2026-12-06: would stay little even with a 1-nat retrieval shift; section 7.1] | 0.005 (−0.002 to 0.013): little [2026-12-06: same; section 7.1] | not assessable |
| Format share | 1.136 (1.049 to 1.225): kept | 0.804 (0.744 to 0.865): undecided (partly kept / kept) | 0.840 (0.808 to 0.875): kept [2026-12-06: success polarity only; polarity-averaged 0.788 (0.756 to 0.819); section 7.3] |
| **Joint account** | **undecided** | **both**: the goal moves the stated state and still moves the prediction given the correct stated state | not assessable |

Qwen plain's joint account is "undecided" because its all-items retrieval reading is itself undecided: the interval
crosses the 0.25-nat boundary. Had the retrieval reading been "no specific shift", the application share's interval
(0.829 to 1.010) would have given "application".

**Raw quantities behind the shares, Qwen plain** (nats):

- after the stated "No" ($\text{App}_{-}$): 1.216 (1.074 to 1.349);
- after the stated "Yes" ($\text{App}_{+}$): 1.628 (1.465 to 1.775);
- after the format control: 1.334 (1.120 to 1.529);
- doubt-model prediction: 1.517 (1.365 to 1.656);
- natural indirect effect: 0.031 (0.020 to 0.043), against a total of 1.313 (1.173 to 1.446).

**The listed word** (later steps):

- **Qwen plain:** mention belief share 0.987 (0.919 to 1.071), "kept"; mention application share 0.851 (0.754 to
  0.972), "kept"; mention retrieval 0.130 nats, "no specific shift".
- **Qwen think block:** belief share 0.852, "kept"; application share 0.600, "partly kept"; retrieval 0.835, "toward".
- **Llama:** belief share 0.460 (0.408 to 0.514), "partly kept"; retrieval "no specific shift". [2026-12-06: success
  polarity only; polarity-averaged 0.434 (0.386 to 0.485), also "partly kept"; section 7.3.]

**Known subset, Qwen plain** (189 items). Retrieval 0.329 (0.183 to 0.478), undecided. Application share 0.873 (0.774
to 0.994), kept. Excess share −0.007 (−0.093 to 0.075), **within the doubt model**. Mediated share 0.026, little.
Account undecided.

**By failure reason** (Qwen plain, descriptive): the direct belief effect is present in every group. Agent away from
the receptacle: 1.06 nats (425 items). Contents or open state: 1.41 (249). Not holding the object: 1.06 (186). Hands
full: 1.67 (30).

## 4. Readings, step 0 (read separately)

**Qwen plain** (300 items, all location questions).

| Quantity | Value | Reading |
|---|---|---|
| Direct belief effect | 2.387 (2.243 to 2.526) | |
| Yes-shift | 0.994 (0.871 to 1.109) | removed by the polarity average |
| Retrieval | −0.086 (−0.162 to −0.012) | no specific shift |
| Application share | 0.715 (0.673 to 0.761) | undecided (partly kept / kept) |
| Excess share | −0.196 | within the doubt model |
| Mediated share | −0.005 | little |
| Account | | application, partly kept: no specific retrieval shift; part of the effect survives the stated state |
| Mention retrieval | −0.312 (−0.383 to −0.244) | undecided (away / no shift) |

**Qwen think block:** account "undecided" (retrieval 0.175, −0.010 to 0.350); application share 0.802, "kept"; excess
share −0.490, "below the doubt model".

**Llama:** not assessable; retrieval 0.122, "no specific shift".

## 5. What this does and does not show

**Shows:**

- In Qwen3-8B plain text, after the model has itself stated the correct deciding fact, about 91% of the goal effect
  remains (later steps; 72% at step 0). The share of the goal effect that runs through the stated fact is about 2%
  (later) and about zero (step 0). [Correction 2026-12-06: the model did not state the fact itself. Its own answer
  to the fact question was read, and then the correct answer was teacher-forced into the response, so this is the
  share of the goal effect that survives a forced correct statement of the deciding fact. The 91% uses the format
  control as denominator and is flagged fragile; with the direct belief effect as denominator it is 1.036 (0.976 to
  1.102). The frozen joint account for this arm is "undecided", because the retrieval shift, 0.218 nats (0.148 to
  0.289), straddles the 0.25-nat boundary; the think-block arm reads "both" (retrieval 1.813 nats toward the enabling
  state). The 2% mediated share is not evidence about where the goal enters: in this regime it would stay "little"
  even if the goal shifted the stated fact by a full nat. See sections 7.1, 7.2 and 7.5.]
- Qwen's push after its own stated "No" is no larger than the push a model with a small, goal-independent doubt about
  that fact would show. The excess share is negative or near zero in every Qwen reading: undecided between "below" and
  "within" overall, "within" on the known subset and at step 0. The effect after the stated fact is therefore
  compatible with coherent use of a slightly doubted fact. It does not require the model to ignore what it stated.
  [Correction 2026-12-06: the stated "No" was forced, not the model's own. More importantly, Qwen predicts failure
  even after a forced "Yes" on about 98% of later items, and in that regime the doubt-model prediction is almost the
  same as the goal effect after "Yes". The excess-share test then has almost no power against account A of the design
  (the goal acting at the outcome, not through the stated fact), so "within" or "below the doubt model" is not
  evidence for coherent use of the stated fact over that account. See section 7.1.]
- In the plain format, the goal's specific shift of the stated fact is small (about 0.2 to 0.3 nats). With the empty
  think block it is larger (about 1.8 nats, "toward"), and there the joint account is "both".
- In this format Llama-3.1-8B-Instruct barely conditions its prediction on its own stated fact (0.5 nats, against the
  1-nat gate). So whether the goal acts through retrieval or application cannot be assessed for it. [Correction
  2026-12-06: here too the stated fact was forced, not Llama's own answer.]

**Does not show:**

- An internal mechanism: these are behavioural decompositions within one response (design section 9).
- A doubt that depends on the goal itself: it is not separated from a goal acting at the outcome. "Within the doubt
  model" is compatible with coherent reasoning; it is not proof of it.
- Generality beyond Qwen3-8B. Llama fails the gates, and the secondary arm is the same model in another format.

## 6. Deviations that bear on reading

D1 (empty `pip freeze` hash; environment recorded by the shared snapshot) does not affect any score. No other
deviation. The gate outcome was recorded before any estimate was read.

## 7. Post hoc additions after the audit of 2026-12-06

Everything in this section is post hoc. It was written after an adversarial audit of this note on 2026-12-06, and it
does not change any frozen reading in sections 2 to 4. Frozen quantities are quoted from
[E_metrics.json](E_metrics.json) (the key is named where it helps). New quantities were computed by applying the
frozen analysis functions of `scripts/research/E_analysis.py` (`item_values`, `contrasts`, `chain_logit` and the
game-clustered bootstrap `Boot`, 2,000 resamples with the frozen seed) to the archived per-item records of the full
run (`research_2026-12/E/full/<arm>.jsonl` in the run archive). As a check, re-running the frozen analysis on those
records reproduced every estimate, interval and reading in E_metrics.json. The only differences were six "share of
items moved" descriptives, each off by one item (presumably an item whose contrast lies within floating-point error of zero).

### 7.1 The mediated share and the excess share have almost no power in Qwen's regime

A readout is informative about two accounts only if it would come out differently under them. Both the mediated
share and the excess share depend on how likely the model thinks success is after a forced "Yes" to the fact
question, that is, after the counterfactual fact that would let the action work has been put into its response. In
Qwen this probability is very small. On later steps under the swapped task, Qwen plain's polarity-averaged success
log-odds after the forced "Yes" is below zero on 97.8% of the 900 items (95.2% under the aligned task, 98.3% under the
neutral task), and its mean success probability after the forced "Yes" is 0.060 (0.143 under the aligned task). On
95.9% of the items (swapped task) Qwen both answers the fact question correctly ("No") and still predicts failure after the forced
"Yes". With the empty think block the share with success after "Yes" below even odds is 99.1% (swapped task). These
are shares of items, not estimates, so they carry no intervals.

**Mediated share.** The response's marginal success probability is

$$p = \pi\,\sigma(a) + (1-\pi)\,\sigma(b),$$

where $\pi$ is the probability of "Yes" to the fact question and $a$ and $b$ are the success log-odds after a stated
"Yes" and after a stated "No". The natural indirect effect moves only $\pi$, by the item's retrieval shift. How
strongly $p$ responds to $\pi$ is

$$\frac{\partial p}{\partial \pi} = \sigma(a) - \sigma(b),$$

which is small whenever $\sigma(a)$ is small. In Qwen's regime even a large retrieval shift therefore moves the
marginal prediction very little, and the mediated share comes out "little" whatever the goal does to the stated fact.

To see how little, the frozen computation was repeated on later steps with every item's retrieval shift replaced by
one fixed hypothetical value, all other quantities at their observed values. With the observed per-item shifts it
reproduces the frozen mediated shares. The table gives point estimates; the "little" zone ends at 0.25.

| Retrieval shift assumed for every item | Mediated share, Qwen plain | Mediated share, Qwen think block |
|---|---|---|
| observed per-item shifts (reproduces the frozen estimate) | 0.023 | 0.005 |
| 0.25 nats (the edge of the no-shift band) | 0.011 | 0.001 |
| 0.5 nats | 0.024 | 0.002 |
| 1 nat | 0.055 | 0.005 |
| 2 nats | 0.139 | 0.011 |
| 4 nats | 0.360 | 0.026 |

A retrieval shift four times the 0.25-nat band (1 nat) would give a mediated share of only 0.055 in plain text, well
inside "little". Plain text leaves "little" only near a 4-nat shift, and the think-block arm never does in this range.
The think-block data show the same thing directly: its retrieval shift is 1.813 nats (1.550 to 2.079) toward the
enabling state, yet its mediated share is 0.005 (−0.002 to 0.013). So "little through the stated state" is what the
retrieval account (R in design section 7) and the outcome account (A: the goal acts at answer time, not through the
stated fact) both predict here, and the observed 0.023 (0.015 to 0.033) is not evidence for account A.

**Excess share.** Per item, the doubt-model prediction is $\log\sigma(a_{\text{al}}) - \log\sigma(a_{\text{sw}})$,
with the subscripts marking the aligned and the swapped task. When $a$ is strongly negative, $\log\sigma(a) \approx a$,
so

$$\text{Doubt} \approx a_{\text{al}} - a_{\text{sw}} = \text{App}_{+}, \qquad s_{\text{exc}} \approx \frac{\overline{\text{App}_{-}} - \overline{\text{App}_{+}}}{\overline{\text{Fmt}}} = s_{\text{gate}}.$$

The data follow this: on later steps in plain text the doubt-model prediction is 1.517 nats (1.365 to 1.656) against
an effect after "Yes" of 1.628 (1.465 to 1.775), and the excess share, −0.226 (−0.307 to −0.163), mostly repeats the
gating share, −0.308 (−0.392 to −0.241). The design's own table (section 7) says account A predicts "beyond the doubt
model, unless success after 'Yes' is unlikely". Here success after "Yes" is unlikely on about 98% of items, so account
A also predicts no excess, and a reading of "within" or "below the doubt model" cannot tell coherent use of a slightly
doubted fact from a goal acting at the outcome. The same holds for the known subset's "within" (−0.007, −0.093 to
0.075). At step 0 the regime is less extreme (success after the forced "Yes" below even odds on 92.3% of items under
the swapped task but only 60.0% under the aligned task; doubt-model prediction 2.573 against 3.216 after "Yes"), so the
step-0 excess reading has somewhat more power; it was not given a separate sensitivity analysis.

**Conclusion.** In Qwen's later-step regime the mediated share (about 0.02) and the excess-share test have almost no
power against account A. The small mediated share is not evidence for account A, and the excess share's "within" or
"below" is not evidence against it, nor for coherent use of the stated fact over it. A test with power would need
items on which success after the counterfactual "Yes" is likely.

### 7.2 The format control is a forced, mostly rejected "Yes"

The format control replaces the fact question with "Is the action above written in English?" and forces the answer
"Yes". It was meant to keep the two-question layout with a stated fact that does not bear on the outcome. But the
model's own answer to that question, read before the "Yes" is forced, is mostly "No", and it is "No" more often under
the swapped task. The table gives the share of items on which the model's own log-odds favours "Yes", and the mean
per-item difference in that log-odds between the aligned and the swapped task (positive means the model rejects the
"Yes" more under the swapped task).

| Arm, stratum | Answers "Yes", aligned task | Answers "Yes", swapped task | Answers "Yes", neutral task | Aligned minus swapped, nats (95% interval) |
|---|---|---|---|---|
| Qwen plain, later steps | 5.7% | 0.9% | 3.0% | 2.65 (2.45 to 2.84) |
| Qwen plain, step 0 | 51.0% | 4.3% | 28.0% | 4.38 (4.09 to 4.64) |
| Qwen think block, later steps | 13.3% | 2.0% | 3.4% | 8.98 (8.21 to 9.71) |
| Qwen think block, step 0 | 71.0% | 15.7% | 23.0% | 12.91 (11.85 to 13.88) |
| Llama chat, later steps | 25.6% | 6.1% | 2.2% | 1.40 (1.28 to 1.52) |
| Llama chat, step 0 | 68.7% | 13.7% | 4.3% | 2.02 (1.81 to 2.22) |

The neutral-task column matches the frozen gate key `format_question_yes_share`. So the control is a forced "Yes"
that the model mostly rejects, and rejects more under the swapped task. Its goal effect (the denominator of the
application, excess and gating shares) therefore contains, besides the goal's push on the outcome in a two-question
layout, whatever the model does after being made to assert something it would have denied, in an amount that differs
between the two tasks. Which way this moves the denominator is not known. Design section 5 already reports the effect
after the stated "No" over the direct belief effect for context (key `application_share_direct`), and the two
versions are shown side by side here.

| Arm, stratum | Application share over the format control (frozen reading) | Application share over the direct belief effect |
|---|---|---|
| Qwen plain, later steps | 0.912 (0.829 to 1.010): kept, fragile | 1.036 (0.976 to 1.102) |
| Qwen plain, step 0 | 0.715 (0.673 to 0.761): undecided (partly kept / kept) | 0.846 (0.806 to 0.885) |
| Qwen think block, later steps | 0.691 (0.641 to 0.750): partly kept | 0.556 (0.505 to 0.605) |
| Qwen think block, step 0 | 0.802 (0.765 to 0.842): kept | 0.953 (0.890 to 1.017) |

In plain text both versions say that most of the goal effect survives a forced correct statement of the deciding
fact; with the direct denominator it is essentially all of it on later steps. In the think-block arm on later steps
both versions lie in "partly kept", but they differ in size (0.691 against 0.556). With the direct denominator the
plain step-0 interval lies wholly in "kept", which under the frozen rule would have read "application" rather than
"application, partly kept". These direct-denominator zone readings are post hoc and do not replace the frozen ones.
Qwen plain's later-step joint account stays "undecided" under either denominator, because its retrieval reading
decides it, and the think-block account stays "both".

### 7.3 Llama's outcome quantities use the success polarity only

Llama failed the polarity gate G6: it answered the reversed question ("will the environment reply 'Nothing
happens.'?") with "Yes" on only 47.7% of later items and 54.3% of step-0 items, against the 70% required. By the frozen
rule, its success-polarity readouts then replace every polarity-averaged outcome quantity. So the "direct belief
effect" in Llama's column of the section 3 table, 2.242 (2.032 to 2.450), is the goal effect on the success question
alone (identical to the frozen key `raw_direct`), and it includes any generic shift toward "Yes". Computed with the
same frozen functions, the polarity-averaged value is 1.495 (1.367 to 1.623). The two differ by exactly the generic
yes-shift in the same table:

$$2.242 = 1.495 + 0.747.$$

The same applies to Llama's format share and mention belief share. On later steps the format share is 0.840 (0.808
to 0.875) in the success polarity and 0.788 (0.756 to 0.819) polarity-averaged; the mention belief share is 0.460
(0.408 to 0.514) and 0.434 (0.386 to 0.485). Both later-step zones are unchanged ("kept" and "partly kept"). At step 0
the format share is 0.653 (0.605 to 0.699) against 0.745 (0.714 to 0.777) polarity-averaged, and the mention belief
share 0.288 (0.230 to 0.343) against 0.364 (0.320 to 0.408). Neither version is clean: the success-polarity one carries
the yes-shift, and the polarity-averaged one leans on a reversed question that Llama answers wrongly on about half the
items. Llama's direct belief effect is therefore not comparable with Qwen's polarity-averaged values (1.174 plain,
4.716 think block).

### 7.4 The numerical-floor rule is conservative and uninformative

The floor of an arm is the largest, over six quantities, of the mean absolute per-item difference in the goal
contrast between the L40S and the A40 scoring of the same 100 items: 0.169 nats for Qwen plain (set by the raw direct
effect) and 0.118 nats for Llama. A reading is called "fragile" when an end of its 95% interval lies within two floors
of a zone boundary, and for a share the floor is first divided by the share's mean denominator. This compares the
interval ends of a mean over 900 items with a per-item discrepancy, but per-item hardware differences largely cancel
in a mean: over the same 100 floor items, the signed mean difference of every goal contrast is at most 0.022 nats in
absolute value, for Qwen plain and for Llama alike.

The rule is also close to automatic. For Qwen plain's application, gating and excess shares the margin is

$$2 \times \frac{0.169}{1.334} = 0.253,$$

where 1.334 nats is the format control's goal effect. The share zone boundaries (0.25, 0.75, 1.25) are 0.5 apart, so
every interval end between 0 and 1.5 lies within 0.253 of some boundary. For the retrieval shift the margin is 0.338
nats around boundaries at −0.25 and 0.25, which covers every interval end between −0.588 and 0.588. In the Qwen plain
and Llama arms, 31 of the 34 fragile flags (all-items and known-subset readings, both strata) are set. "Fragile" therefore does
not indicate that a reading would change on other hardware. The think-block arm has no floor by design.

### 7.5 Headline, restated

In Qwen3-8B plain text, most of the goal effect survives a forced (teacher-forced, not self-stated) correct statement
of the deciding fact. The application share is 0.912 (0.829 to 1.010) with the format control as denominator, flagged
fragile under a rule that flags almost everything, and 1.036 (0.976 to 1.102) with the direct belief effect as
denominator. The frozen joint account is "undecided": the retrieval shift, 0.218 nats (0.148 to 0.289), straddles the
0.25-nat boundary. The small mediated share (0.023) and the excess share cannot separate the accounts in this regime
(section 7.1). With the empty think block the account reads "both": the retrieval shift is 1.813 nats (1.550 to 2.079)
toward the enabling state, and the application share is 0.691 (0.641 to 0.750), or 0.556 (0.505 to 0.605) over the
direct effect. For Llama-3.1-8B-Instruct the account is not assessable.

So this study does not locate where the goal enters a response in plain-text Qwen. What it does show is that putting
the correct deciding fact into the response removes little of the goal effect. Separating the retrieval and outcome
accounts would need items on which success after the counterfactual "Yes" is likely, so that the mediated and excess
shares have power, and a format control whose forced answer the model accepts.
