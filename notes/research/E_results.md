# Workstream E results: does the goal move the retrieved state, or the prediction given the retrieved state?

**Status: exploratory study with a frozen procedure.** Design: [E_mechanism_design.md](E_mechanism_design.md) (frozen
at `research-E-design-frozen-2026-12-04`; deviation D1 is provenance only; run record in its section 14; gate outcome
recorded after section 15). Metrics: `/storage/ice1/2/1/gmat3/research/E/analysis/metrics.json`, copied as
[E_metrics.json](E_metrics.json), SHA-256 `e8bd2757b69064fea46d9340eccee82ffe63a8aa371b8cd06c44148887ee1411` (analysis
job 7565099, commit 010e0af). Every number below is read from that file. Intervals are 95% game-clustered percentile
bootstrap intervals (2,000 resamples). GPU use: about 4.0 GPU-hours.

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
  two-question layout while the stated fact does not bear on the outcome.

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
numerical floors of a boundary.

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
| Direct belief effect $\text{Bel}_0$ (nats) | 1.174 (1.036 to 1.301) | 4.716 (4.301 to 5.096) | 2.242 (2.032 to 2.450) |
| Generic yes-shift $\text{Bias}_0$ | 0.057 (−0.005 to 0.121) | −2.237 (−2.498 to −1.960) | 0.747 (0.660 to 0.835), not separated |
| Retrieval shift (nats) | 0.218 (0.148 to 0.289): **undecided** (no shift / toward), fragile | 1.813 (1.550 to 2.079): **toward the enabling state** | 0.180 (0.149 to 0.210): **no specific shift beyond 0.25**, fragile |
| ... location questions only | 0.330 (0.236 to 0.423), 435 items: undecided | 1.892 (1.511 to 2.288): toward | 0.112 (0.063 to 0.157): no shift |
| ... other questions | 0.113 (0.023 to 0.199), 465 items: no shift | 1.739 (1.393 to 2.058): toward | 0.244 (0.205 to 0.283): undecided |
| Application share | 0.912 (0.829 to 1.010): **kept**, fragile | 0.691 (0.641 to 0.750): **partly kept** | not assessable |
| Excess share | −0.226 (−0.307 to −0.163): **undecided** (below / within the doubt model), fragile | −1.055 (−1.181 to −0.948): **below the doubt model** | not assessable |
| Gating share | −0.308 (−0.392 to −0.241): undecided (smaller after "No" / about the same) | −1.109 (−1.233 to −1.000): smaller when the stated fact rules success out | not assessable |
| Mediated share | 0.023 (0.015 to 0.033): **little through the stated state** | 0.005 (−0.002 to 0.013): little | not assessable |
| Format share | 1.136 (1.049 to 1.225): kept | 0.804 (0.744 to 0.865): undecided (partly kept / kept) | 0.840 (0.808 to 0.875): kept |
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
- **Llama:** belief share 0.460 (0.408 to 0.514), "partly kept"; retrieval "no specific shift".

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
  (later) and about zero (step 0).
- Qwen's push after its own stated "No" is no larger than the push a model with a small, goal-independent doubt about
  that fact would show. The excess share is negative or near zero in every Qwen reading: undecided between "below" and
  "within" overall, "within" on the known subset and at step 0. The effect after the stated fact is therefore
  compatible with coherent use of a slightly doubted fact. It does not require the model to ignore what it stated.
- In the plain format, the goal's specific shift of the stated fact is small (about 0.2 to 0.3 nats). With the empty
  think block it is larger (about 1.8 nats, "toward"), and there the joint account is "both".
- In this format Llama-3.1-8B-Instruct barely conditions its prediction on its own stated fact (0.5 nats, against the
  1-nat gate). So whether the goal acts through retrieval or application cannot be assessed for it.

**Does not show:**

- An internal mechanism: these are behavioural decompositions within one response (design section 9).
- A doubt that depends on the goal itself: it is not separated from a goal acting at the outcome. "Within the doubt
  model" is compatible with coherent reasoning; it is not proof of it.
- Generality beyond Qwen3-8B. Llama fails the gates, and the secondary arm is the same model in another format.

## 6. Deviations that bear on reading

D1 (empty `pip freeze` hash; environment recorded by the shared snapshot) does not affect any score. No other
deviation. The gate outcome was recorded before any estimate was read.
