# W3: does giving the predictor the deciding information remove the task-line effect? (design, 2026-12-11)

**Status.** Design of workstream W3 (oracle information), branch `research/W3-oracle-info`, based on
`research/X2N-names`, which carries X2's frozen TextWorld code. Exploratory study with a small pre-specified primary
family. Nothing has been scored. The order is: this note and the code, with CPU tests (section 10); two independent
reviews (section 13); the freeze tag `research-W3-design-frozen-2026-12-11`; the smoke run and its machine-checked
gate, which releases the full run and the analysis job (section 9). Every change after the freeze goes in the dated
deviation log at the end, written before the affected results are read. Priority: immediate for the ICE window, inside
W3's cap of 3 GPU-h.

## 1. The question and why it matters

The *task-line object effect* (called the *goal effect* here) is the change in a language model's answer to "will this
action succeed?" when only the episode's task line changes: from the real task, which names the action's object (the
*aligned* line), to the same task naming another object of the world (the *swapped* line). It is measured on actions
whose failure the visible history already settles. A correct world model has no reason to show it: the task does not
change what happens.

The question of this study is:

> When the predictor is given the information that decides the outcome, in forms that are easier and easier to use,
> how much of the goal effect goes away, and which step fails when it does not?

The motivation is an unresolved inconsistency in the existing evidence (section 2). Showing the model the game's
starting layout cut the goal effect by about two thirds in two models (CE-13). Stating the deciding facts cut it by 25%
in one model and 2% in the other (CE-18), and a forced correct statement of the deciding fact left about nine tenths
of it in the one model where that could be read (workstream E, PC-25). If the effect came from missing information,
the more precise statement should have removed more, not less. None of these studies held the amount and layout of the
added text constant, so a third explanation is open: a long structured block added to the prompt may shrink the effect
by itself, whatever it says. W3 separates these explanations on items with exact ground truth, with a matched control
for every block that says something, and adds direct tests of whether the model can find and use what it is told.

This matters for the program "learning predictive models from agent-generated experience" because the candidate
explanations call for different remedies. If the predictor fails to track state, better state estimation or longer
context would fix it. If it has the state but does not use it, an interface that surfaces state (a structured memory, a
checklist of preconditions) would fix it. If it answers wrongly even when handed the deciding facts and the rule, the
task line acts on the outcome judgement itself, and only a training-side change (workstreams B, B2, SI2) would fix it.

## 2. Relation to existing evidence, and what each rung adds

| Existing result | What it did | What it left open | What W3 adds |
|---|---|---|---|
| CE-13 (course-era RQ1/RQ2, `notes/rq1_results.md` on `main`) | Put the game's starting layout (hidden object positions) at the top of every turn, in ALFWorld; the goal effect fell 66% (Qwen3-8B) and 71% (Llama-3.1-8B) | Whether the fall came from the hidden information or from a long structured block; no current state, no length control | Rungs "structured known state" and "privileged full state" (section 4), each compared with a matched block, on TextWorld |
| CE-18 (mechanism diagnostic, `notes/exploratory_results.md` §5 on `main`) | Stated the deciding facts in ALFWorld prompts: 25% removed (Qwen3-8B with the empty think block) and 2% (Llama); stating the environment's rules increased the effect | No matched block; whether the model read the facts; which step failed | Rungs "sufficient statistics", "deciding conditions" and "deciding conditions plus the rule", each with a matched control and a check that the model can read the fact |
| CE-21 (natural bridge), CE-24 (τ-bench authorization) | Existence statements; a stated rule that the task never matters removed none of Qwen's effect | Different environments and questions | Nothing beyond the "rule" rung |
| E (`research/E-mechanism`, `notes/research/E_results.md`) | Forced the model's own response to state the correct deciding fact, then read the prediction: about 0.91 of the effect kept (Qwen3-8B plain text); not assessable for Llama | Forced answer text rather than information in the prompt; its format control was mostly rejected by the model | W3 supplies the facts in the prompt, never in the model's answer, so it does not repeat E |
| F3 (`research/F3-belief`, running) | Elicits the model's own beliefs about the preconditions, under all three task lines, with no information supplied | — | W3 supplies information; its only belief question is the neutral-line location probe, worded exactly as F3's, so the two studies' raw-history probe is the same prompt (a cross-check, not a second measurement of the goal's effect on beliefs, which stays F3's) |
| FM (`research/FM-format`, running) | Re-renders the same history in several formats with the information held fixed | — | W3 keeps X2's rendering and changes what information is present |
| B's arm Q (`research/B-house`) | Trained a model on exact interventional probabilities | — | W3 works at inference only, on pretrained models; no training arm |
| X2 (`research/X2-textworld`) | Measured the goal effect on the same TextWorld items with the same prompts and models | — | W3 reuses X2's items, prompts, models and stored scores: X2's raw-history scores are W3's first rung (section 4), and the smoke must reproduce them exactly |

What would duplicate earlier work, and is not done here: full-state or stated-fact prompts on the course-era ALFWorld
items (CE-13, CE-18); forced-fact response chains (E); eliciting beliefs under the goal lines (F3); a training arm.

## 3. Competing explanations and what each predicts

Each explanation is about the goal effect on the mention-matched failures (section 5). "The matched block" is the same
block with the deciding value replaced by "(not stated)" (section 4).

| Explanation | With the deciding facts stated, against the matched block | With the structured state, against its matched block | Location probe at the raw history | Prediction on failures when the deciding facts are stated (neutral line) |
|---|---|---|---|---|
| Information loss: the model does not recover the state from the raw history, and the task line fills the gap | effect mostly removed | effect partly or mostly removed | at or near chance | mostly correct (the fact is handed over) |
| Retrieval failure: the state is recoverable when asked, but the prediction does not look for it | effect mostly removed | effect partly removed (the fact is there, among others) | well above chance | mostly correct |
| Application failure: the model finds the fact but does not apply the game's rule to it | effect about unchanged | about unchanged | well above chance | still wrong on many failures; stating the rule may help |
| Outcome-level bias: the task line raises predicted success whatever the model knows | effect about unchanged | about unchanged | any | correct, yet the goal effect remains |
| Block dilution: any long structured block shrinks the effect | unchanged against the matched block (both shrink alike) | unchanged against its matched block | any | any |

The explanations are not exclusive, and the readings can contradict a sole explanation without identifying a mixture.
The decisive contrast is between the block that states the deciding value and the matched block that does not: block
dilution predicts no difference, the information and retrieval explanations predict a large one, and application failure
and outcome-level bias predict none. The prediction under the neutral line then separates application failure (the
model still answers "succeeds" on failures after reading the fact) from an outcome-level bias (it answers correctly,
yet the task line still moves it).

## 4. Conditions

Every condition uses X2's yes/no prompt for the item (system line, three examples, the interaction history with one
task line, the action, and X2's yes/no question, which quotes the environment's own failure reply), with one block of
text added between the action and the question. The three examples carry the same kind of block, built from their own
worlds. The block never depends on the task line.

| Name | What the model sees in addition to X2's prompt |
|---|---|
| Raw history (L0) | nothing. X2's own prompt and X2's stored scores |
| Structured known state (K) | the state the visible history establishes, reorganised: the agent's room, what it holds, and for every room seen its exits and receptacles, each with whether it is closed and what it holds. No information beyond the history |
| Structured known state, agent's room not stated (Km) | K with the agent's room replaced by "(not stated)". The matched control for K: same layout, same names, about the same length (within 25 characters), without the variable that decides the outcome |
| Sufficient statistics (Q) | only the state the game's rule reads for this action: the agent's room, the receptacle's room, whether it is closed, what it holds, what the agent holds |
| Sufficient statistics, agent's room not stated (Qm) | Q with the agent's room replaced by "(not stated)" |
| Deciding conditions (F) | the rule's conditions for this action, each answered yes, no or unknown from the history: the receptacle is in the room the agent is in; it is not closed; the object is in or on it |
| Deciding conditions, location not stated (Fm) | F with the location answer replaced by "(not stated)" |
| Deciding conditions plus the rule (FR) | F, then "The action succeeds only if every condition above is yes." |
| Deciding conditions, no history (Fonly) | the task line, the action and F, with the history removed |
| Privileged full state (P) | the true state of the whole house, including rooms never visited and contents of closed containers, in K's layout. The added information does not bear on the outcome, which the history already settles |

The rungs L0, K, Q and F form the ladder: K reorganises the information the history already holds, Q selects the part
the rule needs, and F also makes the comparison the rule asks for (is the receptacle in the agent's room?). FR adds
the rule. Km, Qm and Fm are the matched controls; Fonly tests whether the effect needs the history at all; P adds
information the history lacks, as CE-13 did, with K as its comparison.

In the twin and the mention-matched failure of one pair, the masked blocks Qm and Fm are identical, and Km differs at
most by one extra room line (a test checks this), so a masked block cannot tell the model which of the two it is.

**Item blocks come from text, not from the engine.** K, Q and F are built by X2's own text parser
(`wf/research/x2/facts.py`) from the visible history, so they cannot contain anything the history does not show. P is
built by replaying the history's successful actions on the world's reset state (`wf/research/x2/world.py`, pure
Python). On every one of X2's 1,216 TextWorld items and on the three examples, the text-derived state and the replayed
state agree on everything the history shows (test).

## 5. Items, models and the scored quantities

**Items.** X2's 331 TextWorld pairs (`items_x2_textworld.jsonl`, sha256 `3c93954c…4e64a`), from 163 seeded worlds. Each
pair is a *mention-matched failure* (the history proves `take X from H` fails because the agent is in another room) and
its *success twin* (the same history up to the last move, after which the same action works).

**Models.** X2's four, fixed before any W3 score, at X1's pinned revisions: Qwen3-8B (chat template with the empty think
block, X2's format), OLMo-2-1124-7B-Instruct, Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3. X2's competence gate
decides who enters the primary readings, exactly as in X2: on the raw history, with the neutral line, the yes/no
answers separate the success twins from the failures (area under the ROC curve at least 0.70), the model does not
answer "Yes" to more than 95% of failures or fewer than 5% of twins, and the median probability on the two answer
tokens is at least 0.5. The gate uses X2's stored scores. Qwen3-8B and OLMo-2 passed it in X2; Llama and Mistral, which
answer "succeeds" to nearly every TextWorld failure, are scored as secondary models, because whether the deciding
facts fix them is itself a question of this study.

**What is scored.** For each failure, the yes/no question under the aligned, swapped and neutral lines, in the nine
conditions other than the raw history; for each twin, under the neutral line only. The location probe ("before this
action, is the agent in the same room as the H?", worded exactly as F3's positive location probe) under the neutral
line, for both, at the raw history, K, Q and F. Every readout is the model's log-odds of "Yes" against "No" for the
answer token, as in X2. That is 14,564 scored prompts per model; the raw-history predictions are X2's stored scores.

## 6. Estimands, primary family and statistics

For failure $i$ and condition $c$, let $y_{ic}(\ell)$ be the yes/no log-odds under task line $\ell$, and

$$g_{ic} = y_{ic}(\text{aligned}) - y_{ic}(\text{swapped}), \qquad E_c = \frac{1}{n}\sum_i g_{ic}.$$

The **primary quantities**, per model in the claim set, are:

$$\kappa_F = \frac{E_F}{E_{Fm}}, \qquad \kappa_K = \frac{E_K}{E_{Km}}, \qquad d_F = \frac{E_F}{\mathrm{SD}_i(g_{iF})}.$$

The *kept share* $\kappa_F$ is the share of the goal effect that remains when the deciding facts are stated, compared
with the identical block without the location answer; $\kappa_K$ is the same for the structured state. Because the
control differs from the treatment only by that one value, the ratio removes the effects of block length, layout and
re-naming the object and receptacle. $d_F$ is the standardized goal effect with the deciding facts stated, the size of
the residual.

Intervals come from a bootstrap over worlds (2,000 resamples, seed 20261211, the same resampled worlds for every model
and quantity). The primary family is the three quantities for each model in the claim set. Its readings use
simultaneous intervals at level

$$1 - \frac{0.05}{3\,n_{\text{claim}}},$$

which is 99.17% with two models (a Bonferroni correction: the readings are statements about where an interval lies,
and Holm's procedure, which orders p-values, does not produce intervals). Holm-adjusted one-sided bootstrap p-values
for the three directional hypotheses (the deciding facts remove some of the effect; the structured state removes some;
the residual exceeds 0.10 standardized) are reported beside them.

**Readings.** For the shares: below 0.25 "removed"; 0.25 to 0.75 "partly kept"; 0.75 to 1.25 "kept"; above 1.25
"larger"; an interval touching more than one zone is "undecided" with the zones listed (workstream E's zones). A
share is "not read" when its denominator's interval does not lie above zero (no goal effect under the matched block),
when the yes/no mass fails in either condition, or, for $\kappa_F$, when the model does not read the stated fact
(location-probe AUC at F with a 95% lower bound below 0.90). For $d_F$: "present" when the whole interval lies above
0.10 (X1's margin for the goal effect); "negative" when it lies below $-0.10$; otherwise "not determined". No reading
says "no effect" from a wide interval.

**Outcome to interpretation** (per model):

| Deciding facts ($\kappa_F$) | Structured state ($\kappa_K$) | Residual ($d_F$) | Interpretation |
|---|---|---|---|
| removed | removed or partly kept | not determined | the goal effect depends on the model not having or not finding the state; supplying it fixes it |
| removed | kept | not determined | the model needs the comparison made for it; a list of the whole state does not help |
| partly kept | any | present | part of the effect is about missing or unused state, part is not |
| kept or larger | any | present | supplying the deciding facts does not remove the effect: an outcome-level bias (or application failure, which the neutral-line prediction separates) |
| undecided or not read | any | any | not determined, with the zones or reason stated |

Any other combination is reported as its separate readings without a named interpretation.

**Precision.** Simulated from X2's stored per-item goal effects on the same 331 failures (`scripts/research/w3_power.py`,
`notes/research/W3_power.json`): with per-item noise between the matched block and the deciding-facts block as large
as the effect's own spread, the 99.17% interval for $\kappa_F$ has a half-width of about 0.11 to 0.12 for both claim
models, and a true share of 0, 0.5 or 1 is read in its correct zone in at least 99% of simulated data sets. A true
"about zero" residual cannot be confirmed: at this size an interval for $d_F$ is too wide, so the family never claims
the residual is absent; $\kappa_F$ "removed" carries that statement instead.

## 7. Exploratory analyses (pre-specified, labelled exploratory, 95% intervals)

- Every scale for every condition: nats, standardized effect, probability shift, and the share of failures whose
  answer changes sign between the lines, split by direction (toward success, toward failure).
- The share of the raw-history effect left in each condition; the matched blocks against the raw history (block
  dilution); the rule against the facts alone; the facts with no history against with it; the privileged state against
  the known state; the kept share for Q.
- Competence at each rung (neutral-line AUC, share of failures and of twins answered "Yes"), and the location probe's
  AUC and accuracy at the raw history, K, Q and F, for all four models.
- The per-model *failure modes*, from fixed rules: **information loss** when the raw-history location probe's AUC
  interval lies below 0.80 but the stated fact is read; **state recovered on request** when it lies above 0.80, and
  then **retrieval failure** when the prediction's AUC is reliably lower than the probe's and a focused block raises
  it; **application failure** when the stated fact is read but the prediction's AUC at F stays below 0.90 or more than
  half of failures are still answered "Yes", noting whether stating the rule helps; **applied** when it is not.
- The goal effect split by whether the model's own raw-history location probe on that failure answers "No" (correct).
- A cue-only baseline: whether the last observation names the receptacle. On these pairs it separates twins from
  failures almost perfectly, so competence and probe AUCs measure what the model's answers do, not whether it tracks
  state rather than reading the last observation. The goal-effect readings do not depend on the twins.
- Mean prompt length per condition, treatment against its matched control.

## 8. Controls

- **Matched blocks** (section 4) control for length, layout and re-naming; a separate length-only control is not
  needed for the primary contrasts, because each treatment differs from its control by one value.
- **Competence:** X2's gate on the raw history (claim set); competence at every rung is reported.
- **Manipulation check:** the location probe at F must show that the model reads the stated fact before $\kappa_F$ is
  read.
- **Leakage:** tests check that a block never depends on the task line, never names the swapped object unless the
  history does (except P, which lists every object), and that the masked blocks carry nothing that tells the twin
  from its failure.
- **Scoring:** "Yes" and "No" must be single tokens that match the chat template's rendering after every checked
  prompt; the readout's probability mass must reach 0.5; the smoke must reproduce X2's stored raw-history scores.

## 9. Runs, gates, cost and stopping rules

**Cost.** X2's yes/no scoring ran at about 0.07 s per prompt on an L40S; W3's prompts are about 1.36 times as long in
characters, so about 0.1 s, or about 25 minutes per model with loading. Four models: about 1.7 GPU-h, plus the smoke.
Cap: 3 GPU-h. Reservations in the shared ledger: smoke 0.42 h (time limit 25 minutes), main job A 1.17 h, main job B
1.17 h (70 minutes each); total 2.75 h.

**Chain** (every link a Slurm dependency):
1. **Smoke** (`pace/w3_gpu.sbatch`, L40S, at the freeze tag): all four models on the first six pairs, every unit plus
   the raw-history predictions.
2. **Gate** (`pace/w3_cpu.sbatch`, CPU): writes `gates/gate.json`. It fails unless, for Qwen3-8B and OLMo-2, every
   smoke unit is present, finite and from the tagged commit and an L40S; the tokenization check passed; the median
   yes/no mass is at least 0.5; the raw-history scores reproduce X2's within 0.05 nats; the prompt digest equals the
   frozen one; and job A's projected time fits 85% of its limit (the cost stop rule). Job B is released only if the
   same checks pass for Llama and Mistral and its projection fits; otherwise they are dropped, logged, and reported as
   not run. The gate reads no difference between task lines or conditions.
3. **Main job A** (Qwen3-8B, OLMo-2) and **main job B** (Llama, Mistral): start only if the gate passed (Slurm
   `afterok`, and each job re-reads `gate.json` and exits without work otherwise). Each saves every scored unit as it
   finishes and resumes by skipping finished units.
4. **Analysis** (CPU, after both main jobs end, whether or not they finished): `wf/research/w3/analysis.py` writes
   `analysis/metrics.json`, `analysis/report.md` and `analysis/SHA256SUMS`. A model with missing units is reported as
   incomplete and not analysed.

**Retry policy.** At most one resubmission of a main job, only for an infrastructure failure (node failure,
preemption), resuming from saved units; every retry is logged. A gate failure is never retried automatically: the
coordinator decides.

**Scratch.** Under 100 MB of score files on ICE.

## 10. Code and tests

`wf/research/w3/`: `state.py` (what the history shows; the true state), `prompts.py` (blocks, prompts, the list of
scored prompts), `score.py` (X2's scorer with W3's prompts), `frozen.py` and `frozen.json` (SHA-256 of the items, of
X2's stored score files, and of every rendered prompt), `gate.py`, `analysis.py`. Jobs: `pace/w3_gpu.sbatch`,
`pace/w3_cpu.sbatch`. Tests: `tests/test_w3.py` — the state reconstruction on real X2 items, the raw-history prompt
identical to X2's, masking and leakage, planted effects that return every reading branch (effect removed, kept, partly
kept, larger, undecided, not read for each reason; residual present, negative, not determined; information loss,
retrieval failure, application failure), the gate's pass and fail paths, and the scorer's resume.

## 11. Limitations, stated in advance

- TextWorld items from one generator; ALFWorld is not tested here.
- The matched block is not free of information: its content, shared by the twin and the failure, still says the
  receptacle is not closed and holds the object. It matches everything but the deciding value.
- Stating the deciding fact also re-names the object and receptacle near the question; the matched block does the
  same, so the comparison controls it.
- The conditions' examples show the conditions and their outcomes, so the F rungs also teach the rule by example; that
  is part of the presentation, equal in F and Fm.
- Behaviour only: no claim about internal representations.

## 12. Deviation log

None yet.

## 13. Reviews

Two independent reviews before the freeze, saved verbatim as
`notes/research/review_W3_method_2026-12-11.md` and `notes/research/review_W3_implementation_2026-12-11.md`, with a
response table here.
