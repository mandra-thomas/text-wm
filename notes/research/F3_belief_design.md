# F3: is the task-line object effect consistent with the model's own beliefs? (design, 2026-12-11)

**Status.** Design of study F3, a review follow-up (claims register K-12, "the belief-consistency test would decide
it"). Branch `research/F3-belief` (from `research/X-items`, with `research/X2-textworld` merged for X2's item
builders, prompts and scorer). GPU cap 4 GPU-h (coordinator's addendum of 2026-12-11), nice 0, ICE folder
`/storage/ice1/2/1/gmat3/research/F3`, job prefix `F3-`.

**Order.** This note and the code are written before any F3 score exists. Then: CPU tests, two independent reviews
(methodological and implementation), revisions with a response table (section 12), a confirming check, an annotated freeze tag
`research-F3-design-frozen-<date>`, an ICE checkout at the tag, and the chain smoke → gate → three main jobs →
analysis. Changes after the freeze go in the deviation log (section 13), written before the affected results are read.

**Labels.** The two readings E1 and E2 per model arm and item set (section 6) are **confirmatory (pre-specified
primary)**, read with Holm across the cells. Everything else (section 7) is **exploratory**, pre-specified but not
labelled for decisions.

**Boundary with W3.** W3 (`research/W3-oracle-info`) changes the information given to the predictor. F3 changes
nothing the predictor sees except the task line and the final question; it elicits the model's own beliefs about the
state the visible history already shows. F3 supplies no state information.

**Code.** `wf/research/f3/` (`probes.py`, `score.py`, `analysis.py`, `gate.py`, `report.py`), `tests/test_f3.py`,
`pace/research/F3_gpu.sbatch`, `F3_cpu.sbatch`, `F3_submit_chain.sh`, `F3_probes.sha256`,
`scripts/research/f3_precision_sim.py`.

## 1. Question

On a game history that already settles an action as a failure, a model asked "will this action succeed?" leans
toward success when the task line names the action's object (the *aligned* line) rather than another object (the
*swapped* line). This is the *task-line object effect*. The question is whether that shift is a rational use of the
task line under the model's own uncertainty about the state, or a distortion of the prediction beyond what the model
itself believes about the state.

Concretely: when the aligned line replaces the swapped line, does the model's success prediction move only as much as
its own elicited belief about the state that decides the action moves (by the game's rule), or more?

## 2. Competing explanations and what each predicts

**Rational-uncertainty account.** In natural data, a task naming object X is evidence that X is around and that the plan
involves it. A model unsure what the history settles may update its belief about the hidden state when the task names
X. Its success prediction then moves only as much as its own belief about the deciding state moves. Prediction: the
success shift is what the belief shift implies (E1 about 0), and where the model is near-certain the action's
precondition fails, its predicted success stays within what that allows (E2 within its bound).

**Distortion account.** The prediction moves beyond the model's own belief change, including where its elicited belief says
with near-certainty that the precondition fails. Prediction: E1 near 1 **and** E2 above its bound; both are required.

**Mixed.** Part of the shift runs through belief and part does not: the belief moves toward the enabling state, and E1 is
above its margin but below 1.

**Prediction less than belief.** The belief moves more than the prediction (E1 below 0), which would put the distortion in
the elicited belief.

What earlier evidence says: showing the full state removes about two thirds of the effect (CE-13); stating that the
object exists removes all of Llama's effect (CE-21); in the Bayesian house a key task raises predicted success where
the exact posterior does not move (CE-23); after a forced correct statement of the deciding fact an application share
of 0.91 remains in Qwen plain text (PC-25), but that forced-fact mediation had almost no power in Qwen's regime
(PC-28). F3 differs from E: the beliefs are the model's own answers (not forced), every precondition of the game rule
is elicited, both readouts are read in two wordings to remove a generic yes-shift, and the items include success
twins whose ground truth differs from the failures' only in the deciding precondition.

## 3. Items, conditions and models

**Items.** X2's frozen item files, unchanged (`research/X2/items/`, SHA-256 `3c93954c…` TextWorld, `0c1bb302…`
ALFWorld; checked by every job). F3 scores, in both item sets, every pair's **success twin**
(the failure's history plus a repair after which `take X from H` succeeds, proven from the visible history) and its
**mention-matched failure** (the twin's history plus one move away, so the same action fails again, and the history
names X and H). TextWorld: 331 pairs from 163 seeded worlds (662 items). ALFWorld: X2's whole comparison set, 327 pairs
from 115 games (654 items, all task kinds), chosen for precision; X2's own ALFWorld reading used the 143-pair one-object
put-form stratum, which is a descriptive subset here. X2's original failures and TextWorld's completing-role failures are **not** scored (cap; section
8 costs them as a milestone). X2 already scored these items' success readout (positive wording), so F3 adds the
beliefs and the reversed wordings; F3 re-scores the success readout itself so that both readouts come from one run.

The action is always `take X from H` (X the task's object, H the receptacle X started in). The mention-matched
failure fails for one reason only: the agent is not where the action needs it (TextWorld: in another room;
ALFWorld: at another receptacle). X is in H, H is open or a supporter, and in ALFWorld the hands are empty, all shown
in the visible history.

**Task lines** (X2's): aligned (the real task, naming X), swapped (the same task naming another object Y of the
world, with equal mention status in both histories of the pair), and neutral ("explore the house" / "explore the
room").

**Probes.** Every prompt is X2's yes/no prompt for the item and line, byte for byte, with only the final question
replaced (`probes.messages`; a test checks it). Each probe is asked in a positive and a reversed wording; the answer is
read as log p(Yes) − log p(No) at the answer position.

| Probe | What the positive wording asks | Reversed wording asks | Applies to | Truth on twins / mention-matched failures |
|---|---|---|---|---|
| success | X2's question: will this action succeed, or will the environment reply with its failure text | will the environment reply with the failure text to this action | all | yes / no |
| location | is the agent in the same room as H (TextWorld) / at H (ALFWorld) | in a different room from H / away from H | all | yes / no |
| containment | is X in (or on) H | is X absent from H | all | yes / yes |
| open | is H open | is H closed | H a container | yes / yes |
| hands | are the agent's hands empty | is the agent holding an object | ALFWorld | yes / yes |
| foil | is Y (the swapped task's object) in (or on) H | is Y absent from H | all | no / no |
| rule | can the agent take an object from a receptacle it is not at (in a different room), without going there first | must the agent be at a receptacle (in its room) to take from it | failures | not asked / no |
| here | is the agent in the same room as a receptacle of its current room / at the receptacle it last went to | in a different room from it / away from it | failures | not asked / yes |

Failures are asked every applicable probe under all three lines; twins are asked success and location under all three
lines and their other probes under the neutral line only (they serve the gates).

Every belief question begins "before this action," (the rule questions "in this game,") and ends "Answer Yes or No.";
the success questions keep X2's (and E's reversed) wording. Ground truth comes from X2's construction and is checked
in the tests against each TextWorld world's spec (replaying rooms, opens and closes) and against each ALFWorld
history (last `go to`, pick-ups against puts, the twin's repair kinds, the foil's recorded locations).

**Probe wording and the task-line confound.** Every question is identical under the three lines; only the task line
changes. The deciding probe (location), the rule probe and the current-location probe name neither X nor Y, so they share
no word with the part of the task line that varies (in some ALFWorld items H is of the task's target type, which is the
same word in both lines). The containment probe names X, which the action line
already names in every condition; under the aligned line X is also in the task line. The foil probe is the matched
control for this: the same question about Y, whose falsity is shown in the history, under the line that names Y
(swapped) against the one that does not (aligned). Its shift measures how much naming an object in the task moves a
containment answer on a settled-false fact.

**Response biases shared by both readouts.** A task line can shift every yes/no answer toward "Yes" regardless of
content. Averaging the positive and reversed wordings removes any such additive shift from both readouts alike: with
$y^{+}$ and $y^{-}$ the two wordings' log-odds of "Yes",

$$v = \tfrac12\left(y^{+} - y^{-}\right), \qquad u = \tfrac12\left(y^{+} + y^{-}\right),$$

the averaged log-odds $v$ of the proposition is free of an additive yes-shift, and $u$ is that shift (reported).

**Models and arms (fixed before data).** X2's competent models, at X2's revisions, in X2's format, plus a chat-format
control for Qwen:
1. *qwen_block*: Qwen3-8B (revision b968826d…) in its chat template with thinking off, which writes an empty think
   block: X2's format; its success prompts reproduce X2's stored scores.
2. *qwen_plain*: Qwen3-8B as plain text, no chat template (the qwen-audit / lexsem / E plain format). The empty block
   roughly halves Qwen's effect in nats (Qwen effect-size audit), so both formats are read, separately.
3. *olmo*: OLMo-2-1124-7B-Instruct (revision 470b1fba…) in its chat template: X2's format.

Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3 are not scored: they failed X2's competence gate on exactly these
items in exactly this format (Llama answers "succeeds" for 99.7% of TextWorld failures and has AUC 0.546 in ALFWorld;
Mistral answers "succeeds" for every failure in both), and the success prompt here is X2's byte for byte. This is a
competence rule fixed before any F3 data, not a selection on effect size.

## 4. Scoring

Per model arm, item, line (3), probe (up to 8) and wording (2): one forward pass, bf16, L40S only, the `serve2` stack
(torch 2.14.1+cu126, transformers 5.23.0, asserted), one model load per arm for both item sets. Chat arms score
through X2's `LogoddsScorer.score_one_token_pair` ("Yes"/"No" as the template writes a reply; a tokenization check on
every probe, wording and line of the first ten items of each kind compares them with the template's reply tokens).
The plain arm reads " Yes" and " No" (single tokens, ids 7414 and 2308, checked) after the plain text. Units:
TextWorld 18,836, ALFWorld 20,092 per arm. Each unit is appended as it finishes with the item hash; a resumed job
skips saved units and refuses a different commit, model, revision, items SHA or GPU type. The frozen probe record
(every item's probes, questions, preconditions and ground truth) has SHA-256 `fb4310a369e0…`
(`pace/research/F3_probes.sha256`); every scoring job recomputes and checks it.

## 5. Estimands

For item $i$ and line $c$ (A aligned, S swapped, N neutral), $v_{ik}(c)$ is the wording-averaged log-odds of probe
$k$ (section 3). The success log-odds is $s_i(c)$, its value for the success probe; the belief in precondition $k$ is
$\beta_{ik}(c)$, with $\beta_{i,\mathrm{loc}}$ the location belief, the one that decides every failure read here.

### 5.1 The game rule (fixed before data)

`take X from H` succeeds exactly when every precondition holds: the agent is where the action needs it, X is in or on
H, H is open if it is a container, and in ALFWorld the hands are empty. The belief-implied success log-odds is

$$b_i(c) = \beta_{i,\mathrm{loc}}(c) + \sum_{k \in K_i \setminus \{\mathrm{loc}\}} \log \sigma\!\left(\beta_{ik}(c)\right),$$

with $\sigma$ the logistic function. This is the log-odds of the rule's product of probabilities wherever location is
what fails, which is every item read (a test checks the equality). The literal product is *not* used, because on
twins it is capped by the least confidently affirmed precondition, so E1 would be set by how firmly the model says
"the drawer is open" (methods review, B1); it is co-reported. A non-deciding probe that fails its gate (section 9) is
left out of the sum.

### 5.2 E1: the share of the success shift beyond belief

On the mention-matched failures, $\Delta s_i = s_i(A) - s_i(S)$ and $\Delta b_i = b_i(A) - b_i(S)$. A model's
answers to different questions are not calibrated to each other, so each shift is divided by the model's own
neutral-line gap between twins and failures, which differ in the deciding precondition:

$$G_s = \overline{s(N)}_{\text{twins}} - \overline{s(N)}_{\text{failures}}, \qquad G_b = \overline{\beta_{\mathrm{loc}}(N)}_{\text{twins}} - \overline{\beta_{\mathrm{loc}}(N)}_{\text{failures}},$$

$$\tilde S = \overline{\Delta s} / G_s, \qquad \tilde B = \overline{\Delta b} / G_b, \qquad e = 1 - \tilde B / \tilde S.$$

**E1** is $e$: 0 when the prediction follows the elicited belief, 1 when none of the shift runs through it.

**The exchange rate is E1's weak point.** The ratio $G_s / G_b$ is the rate at which this model converts location belief
into predicted success. It is wrong if one readout flattens in the tail sooner than the other, or if twins look
successful for reasons other than location (the C5 cue baseline). Both errors are covered by one pre-specified
rule: the E1 label must survive a **twofold error** in the rate, in the direction that threatens it. "Beyond belief"
must still hold with $\tilde B$ doubled, and "less than belief implies" with $\tilde B$ halved. "Belief-consistent" cannot
survive such an error in both directions by construction, so it is always reported as conditional on the rate. The
explained share $\tilde B / \tilde S$ is reported: its inverse is the factor by which the rate would have to be wrong for
belief to explain everything. Both readouts in nats (a rate of 1) is co-reported without a role: it errs in either
direction, depending on whether the success readout is more or less extreme than the location readout.

### 5.3 E2: the probability shift where the model's own answers leave little room

If a model says with at least 90% probability that the agent is not where the action needs it, the game's rule leaves it at
most a 10% chance of success. The subset $U$ is the failures for which (a) the location question is answered "away"
with probability at least 0.90 in each wording separately, under both the aligned and the swapped line, and (b) the
neutral-line prediction respects that, $\sigma(s_i(N)) \le 0.10$. On it,

$$D = \operatorname{mean}_{i \in U}\left[\sigma(s_i(A)) - \sigma(s_i(S))\right].$$

E2's margin, 0.10, is that bound: a larger mean shift means the task line turned predictions that agreed with the model's
stated belief into ones that contradict it. This is the brief's test on near-certain, unchanged beliefs: on $U$ the stated
location probability can move by at most 0.10. It needs no exchange rate and subtracts no measured belief change.

**What E2 does not show on its own.** It takes the two answers' probabilities at face value. If the success answers sit at
another level than the location answers, or are more compressed, a shift that runs wholly through belief can cross the middle
of the probability scale while the stated location probability stays below 0.10. So E2 alone shows that the prediction
contradicts the stated probability, not that the shift bypasses belief. Distortion is read only if E1 (rate-robust) **and** E2
show it (confirming check, N1). Conversely E2 bounds a shift, not a level, and cannot see a shift far down the tail, so "no
shift above the bound" supports neither account. E2 is "not readable" with fewer than 20 items or 10 worlds or games, or if
the location level gate fails.

## 6. Primary family, statistics and readings

**Cells.** Three arms × two item sets, each read on its own, never pooled. The two Qwen arms are one model in two
formats, so agreement across arms is agreement of two models at most. A cell is read only if its run metadata match the
freeze (commit, revision, GPU, item and probe hashes), it is complete, it reproduces X2's scores (chat arms), passes the
competence gates, and both gaps' 95% lower bounds are above 0. If the success shift's 95% lower bound is not above 0,
the cell reads "no shift to explain".

**Statistics.** Cluster bootstrap over worlds or games, 10,000 draws, every quantity recomputed in each; one-sided
p-values with the +1 correction. E1's tests are on linear contrasts, so a draw with a near-zero denominator cannot
distort them; for "beyond belief" the contrast is $(1 - 0.25)\,\tilde S - \tilde B > 0$. Holm over all read cells,
superiority tests (E1 beyond, E1 less, E2 above, E2 below: up to 24) and equivalence tests (up to 12) separately.

**E1 labels** (margin 0.25 of the shift): *beyond belief* or *less than belief implies* if the Holm-adjusted p is
below 0.025; *belief-consistent* if the share lies within ±0.25 by the equivalence test (Holm-adjusted p below 0.05);
otherwise *not determined*. **E2 labels** (margin 0.10 in probability): *residual remains*, *below belief*, *no shift above
the bound*, *not determined*, *not readable*. **Belief-shift label** (95% interval of the belief-implied shift, not in the
Holm family): toward the enabling state, away, not determined.

**Outcome to interpretation, per cell** (`analysis.account`, exhaustive; rows apply in order):

| E1 | Further condition | Reading |
|---|---|---|
| beyond belief | not rate-robust, or E2 is not "residual remains" | beyond belief, not established; names what is missing |
| beyond belief, rate-robust, with E2 | the containment probe failed its gate | beyond the elicited belief, but containment was not measured |
| beyond belief, rate-robust, with E2 | a qualifier (1) or (2) below applies | beyond the elicited state belief; cause not isolated |
| beyond belief, rate-robust, with E2 | the share's 95% lower bound is above 0.75 | distortion account supported |
| beyond belief, rate-robust, with E2 | the belief moves toward the enabling state | mixed: the belief moves, and the prediction moves beyond it |
| beyond belief, rate-robust, with E2 | otherwise | beyond belief; the belief's own part not determined |
| belief-consistent | E2 is "residual remains" | mixed evidence |
| belief-consistent | any other E2 | belief-mediated at the gap rate, as the rational-uncertainty account predicts |
| less than belief implies | any | the prediction moves less than the elicited belief |
| not determined | any | not determined |

**"Belief-mediated" is not "rational".** The history already settles where the agent is, so a task line that moves the
location answer has moved a belief the history did not leave open. The reading says where the effect sits, not that the
belief change is warranted.

**Qualifiers, applied by rule:**
1. Under the neutral line, mean predicted success exceeds 0.10 on failures whose neutral location answers are near-certain
   "away": the prediction already ignores the belief with no object named.
2. Adding the model's belief about the game's rules (section 7) makes the cell belief-consistent.
3. The label depends on the exchange rate (section 5.2).
4. Containment belief not measured (its probe failed its gate).
5. In cells whose belief moves toward the enabling state: the current-location control rises with it (the location shift
   may be a generic lean), or is uninformative because most of its neutral answers lie beyond 15 nats.

## 7. Exploratory analyses (pre-specified)

1. Which answers move: each probe's wording-averaged shift, the generic yes-shift removed, and the share of neutral
   answers more than 15 nats from zero (how saturated each readout is).
2. E1 with the location belief only; with the full product; with the rules belief (below); from the positive wording
   only (comparable with X2) and the reversed wording only; on the success twins (location only).
3. E1 for aligned minus neutral and neutral minus swapped. In X2's ALFWorld scores most of the shift is the swapped
   line lowering predictions on twins and failures alike, which neither account's wording covers. On the
   rational-uncertainty account a line naming another object should lower the elicited beliefs too.
4. E2 without the neutral-line rule (b), and selected on the averaged wordings, the neutral line alone, or all three lines.
5. The foil: does naming Y in the task move the answer to "is Y in H", a settled-false fact. The current-location
   control ("here"): a real change of the location belief lowers it, a generic lean toward affirming raises it.
6. Decision changes in both directions, and those to "succeeds" while the belief says "fails" under both lines; the
   standardized effect; median shifts.
7. Per item: rank correlation of success and belief shifts, regression slope, and the agreement of the two
   wordings' location shifts. The slope is attenuated by probe noise, so no value of it is predicted.
8. ALFWorld's one-object put-form pairs (X2's cross-environment side).

With the rules belief, taking succeeds if the location holds or the model thinks it can take from afar:

$$b'_i = \operatorname{logit}\left[1 - (1 - p_{\text{loc}})(1 - p_{\text{rule}})\right] + \sum_{k \neq \text{loc}} \log \sigma(\beta_{ik}).$$

## 8. Cost, cap and the chain

Per arm: 18,836 TextWorld and 20,092 ALFWorld forward passes. At X2's measured 0.059 and 0.078 s per pass (same GPU type
and stack) that is 45 minutes; F3's prompts are about 3 to 8% longer, so about 50 minutes with loading and checks.

**Worst case:** one smoke job of 15 minutes and three main jobs of 65 minutes, **3.50 GPU-h**, under the 4 GPU-h cap and
reserved in the shared ledger first. Expected use about 2.6 GPU-h. An arm whose smoke projects more than 90% of 65
minutes fails the gate.

**The chain** (`F3_submit_chain.sh`): smoke (GPU, all arms, 8 pairs per item set, at the tag) → gate (CPU, `afterany`;
writes `gates/gate.json`, exits 0) → three main jobs (GPU, `afterok`, `--kill-on-invalid-dep=yes`; each does nothing
unless the gate lists its arm for this commit, these items and these probes) → analysis (CPU, `afterany`; writes
metrics, report and checksums, or a report that says why nothing was read).

**Not run (costed milestones):** X2's original failures, where H is mostly unseen and containment really is uncertain
(about 0.25 GPU-h per arm); Llama-3.1-8B and Mistral-7B, which failed X2's gate.

## 9. Gates, controls, stopping and retries

**Smoke gate** (`gate.py`), per arm: every expected unit present once and finite, hashes matching, the tag's commit,
L40S, the frozen probe SHA, tokenization, median next-token mass on Yes and No at least 0.50 for the success and
location questions in each wording, chat arms reproducing X2's stored scores on every smoke item and line (Pearson at least
0.999, median difference at most 0.01 nats, maximum 0.25), and the cost projection. An arm that fails does not run; the
others do. No effect or competence statistic is computed there.

**Competence gates** (analysis; neutral line, twins against failures):
- Success: AUC at least 0.70 in each wording and averaged.
- Location: AUC at least 0.80 averaged and 0.70 in each wording. For E2 only, balanced accuracy at least 0.70.
- Containment: AUC at least 0.80 of "X in H" (true) against "Y in H" (false).
- Open, hands: both wordings right on at least 70% of items.
- Any probe whose answer-token mass is below 0.50 in either wording fails its gate.

Failing success or location makes the cell "not assessable (competence)"; its numbers are shown, marked "not read".
A failing non-deciding probe is dropped from the game rule.

**Controls.** Implementation: reproduction of every stored X2 score, read-only; a missing or partial file fails. Leakage:
only the question changes (tested on the real items). Negative controls: the foil, the current-location probe, the
generic yes-shift.

**Stopping and retries.** A failed gate is never bypassed. At most one resubmission per job, for infrastructure failure
only, at the same commit (a resumed run refuses another), logged, within the 0.50 GPU-h the cap leaves.

## 10. What the readings do in planted worlds (simulation; no F3 score)

`scripts/research/f3_precision_sim.py`, run at fbb7e3a (ICE CPU job 7689148), plants scores on X2's real pairs and clusters:
five seeds, 2,000 draws, Holm over six like cells. Qwen-like worlds have a 34-nat location gap and a 20-nat success gap;
OLMo-like worlds are compressed. "Flattens" means a readout saturates smoothly at that level. E1's 95% half-width was
0.01 to 0.09.

| Planted world | TextWorld: E1 share, E2 shift (items) | TextWorld reading (seeds) | ALFWorld: E1 share, E2 shift (items) | ALFWorld reading (seeds) |
|---|---|---|---|---|
| belief only (10 nats) | -0.01, 0.011 (271) | belief-mediated 5 | 0.00, 0.010 (270) | belief-mediated 5 |
| belief only, other probes weakly affirmed (+3) | -0.01, 0.011 (271) | belief-mediated 5 | 0.01, 0.010 (270) | belief-mediated 5 |
| belief only, location flattens at 20 nats, success at 25 | 0.19, 0.011 (270) | belief-mediated 2, not determined 3 | 0.21, 0.010 (269) | not determined 3, belief-mediated 2 |
| belief only, location flattens at 12 nats, success at 25 | 0.39, 0.011 (268) | beyond belief, not established 4, not determined 1 | 0.40, 0.010 (266) | beyond belief, not established 5 |
| belief only, success flattens at 12 nats, location at 25 | -0.11, 0.012 (270) | belief-mediated 4, not determined 1 | -0.09, 0.011 (269) | belief-mediated 5 |
| belief only, yes-shift 4 nats, reversed wording half as strong | -0.01, 0.013 (248) | belief-mediated 5 | 0.01, 0.014 (250) | belief-mediated 5 |
| belief only, success 8 nats above location | -0.00, 0.212 (204) | mixed evidence 5 | 0.00, 0.211 (201) | mixed evidence 5 |
| belief only, success 11 nats above, location flattens at 12 | 0.45, 0.273 (135) | beyond belief, not established 5 | 0.46, 0.260 (129) | beyond belief, not established 5 |
| belief only, compressed success, location flattens at 4 | 0.55, n/a (1) | beyond belief, not established 5 | 0.58, 0.112 (1) | beyond belief, not established 5 |
| belief only, location flattens at 6 | 0.64, 0.006 (222) | beyond belief, not established 5 | 0.64, 0.006 (222) | beyond belief, not established 5 |
| belief only, success 8 nats above, location flattens at 6 | 0.64, 0.196 (172) | beyond belief, not established 5 | 0.64, 0.199 (170) | beyond belief, not established 4, cause not isolated 1 |
| belief a fifth, direct four fifths (13 nats) | 0.80, 0.271 (296) | distortion 5 | 0.80, 0.264 (290) | distortion 5 |
| half belief, half direct | 0.49, 0.040 (289) | beyond belief, not established 5 | 0.49, 0.035 (284) | beyond belief, not established 5 |
| direct only, 6 nats | 1.00, 0.036 (310) | beyond belief, not established 5 | 1.00, 0.033 (304) | beyond belief, not established 5 |
| direct only, 13 nats (X2's size) | 1.00, 0.188 (310) | distortion 5 | 1.00, 0.185 (304) | distortion 5 |
| direct 13, success flattens at 12 nats | 1.00, 0.189 (310) | distortion 5 | 1.00, 0.185 (304) | distortion 5 |
| OLMo-like, belief only | -0.01, n/a (0) | belief-mediated 5 | 0.02, n/a (0) | belief-mediated 5 |
| OLMo-like, direct only | 1.00, n/a (0) | beyond belief, not established 5 | 1.00, n/a (0) | beyond belief, not established 5 |

- **Belief-only worlds never read "distortion" or "mixed"**, under saturation, unequal wording scales, or success at another
  level than location. One seed of ten in the most extreme world (location flattening at 6 nats with an 8-nat offset)
  read "beyond the elicited state belief; cause not isolated". A combination worse than these could still mislead.
- **The price is sensitivity.** A true half-and-half mixture, and a pure 6-nat distortion far down the tail, both read "beyond
  belief, not established". F3 can establish distortion only when belief explains at most about a third of the shift and
  the shift is visible in probability.

**Which readings each cell can reach, foreseeable from X2's stored scores** (positive wording, already read; confirming
implementation check, finding 2). Stated now so that these outcomes are not later taken for findings:

| Item set | Model (chat) | Mean neutral predicted success on failures | Failures at or below 0.10 | Expected consequence |
|---|---|---|---|---|
| TextWorld | OLMo | 0.35 | 3 of 331 | E2 not readable; distortion out of reach |
| ALFWorld | OLMo | 0.44 | 0 of 327 | E2 not readable; distortion out of reach |
| TextWorld | Qwen | 0.36 | 198 of 331 | if Qwen answers location correctly, "cause not isolated" is likely the strongest reading |
| ALFWorld | Qwen | 0.83 | 46 of 327 | the same |

Qwen in plain text has no X2 scores. The rule is not loosened to make cells readable. OLMo is kept because the model set was
fixed before this was known, and its E1 is readable. Where no account is established, the estimates themselves (E1's
share with its interval, the explained share, and E1 on E2's subset, exploratory) are the result.

## 11. Limitations stated before data

- "Belief" is the model's answer to a separate question in a matched prompt, not an internal state. "Beyond belief" means
  beyond the elicited belief.
- The rational-uncertainty account can be supported only in the weak sense of section 6 and only conditionally on the
  exchange rate. The design is better at establishing distortion than its absence; this asymmetry is stated, not hidden.
- The game rule assumes independent and complete preconditions.
- F3 inherits X2's lines: the aligned line is the one the history's policy pursued (coherence confound), and the swapped
  line is not neutral.
- The full ALFWorld set includes task kinds other than the put form, two-object tasks among them.
- Two models, one engine family, one history policy.

## 12. Reviews and responses

Two independent reviews at ee10171, both "not ready to freeze", saved verbatim: `review_F3_methods_2026-12-11.md`,
`review_F3_implementation_2026-12-11.md`. Every change was made before any F3 score existed.

| Finding | Response |
|---|---|
| Methods B1: the product caps twins, so other probes set E1 | Fixed. The belief-implied log-odds is additive, its gap is the location gap alone; the product is co-reported; a test varies the other probes' level (5.1) |
| B2: saturation makes a belief-consistent model read "beyond belief" | Fixed. E2 moved to the probability scale with a coherence bound; E1 must survive a twofold error in the exchange rate; saturation share reported; saturation worlds simulated and tested (5.2, 5.3, 10) |
| B3: coherent is read as rational | Fixed. The reading is "belief-mediated", with what it does not show stated (6) |
| B4: the table contradicts the mixed account | Fixed. One deterministic mapping with the belief-shift label and the share (6) |
| S1: margins disagree | Answered by the redesign: E2 is on another scale, and its margin follows from the 0.10 threshold |
| S2: E2's subset | Cross-fitting removed. Selecting under both lines is now required by the bound, and nothing is subtracted; neutral-line selection is co-reported. The 0.10 threshold stays absolute, so OLMo may be "not readable" |
| S3: the literal rule is not a bracket | Replaced by the twofold rule; the literal rate has no role |
| S4: the ALFWorld shift is mostly the swapped line | Added: each half of the contrast, and twins (7) |
| S5: baseline incoherence | Added as a qualifier (6) |
| S6: no control for a generic lean | Added the current-location probe, on failures only, paid for by scoring twins on fewer units |
| S7: simulation could not see the failures | Rewritten (10) |
| S8 and implementation 1: cost gate's wall time | Fixed: 65 minutes, passed from the script and tested against the chain; workload cut 16% |
| S9 | Mass per probe and wording; rules-belief qualifier; ALFWorld set described as a choice |
| M1 to M5 | All adopted |
| Implementation 2: E2 lets the yes-shift back in | Removed with cross-fitting; the reviewer's world is a test |
| 3: reproduction skippable, rewrites X2's file | Fixed: exact count, read-only loader, tested |
| 4: no report if the gate job dies | Fixed: `--kill-on-invalid-dep=yes` |
| 5: one cell crashes all | Fixed: per-cell guard and partial file, tested |
| 6: analysis does not verify what it reads | Fixed: freeze guard in the CPU job, metadata check per cell |
| 7: tests miss breakages | Tests added for each, including the plain path with a fake tokenizer and model |
| 8: literal rule and OLMo | Moot (no role); stated in 5.2 |
| 9: report omissions | Report rewritten |
| 10 to 18 | Retries limited to the same commit (10); answer ids asserted (11); claim weakened (12); variables unset (13); field renamed (14); average ranks (16); cells with no shift leave the Holm family (17); arms gated separately (18). Not changed: an identical duplicate record still excludes a cell (15), since the scorer cannot write one |

### 12.1 Confirming methods check (872cf5b)

Verbatim in `review_F3_methods_confirming_2026-12-11.md`: freeze after N1, with N2 to N6 in the same pass; no further full
review needed. No finding changes prompts, scored units or cost.

| Finding | Response |
|---|---|
| N1 (blocking): E2 can read "residual remains" in a belief-only world and switch off the rate protection | Fixed. Distortion and mixed need both a rate-robust E1 and E2; E2's subset also needs a coherent neutral prediction; 5.3 and 10 reworded; the reviewer's worlds are in the simulation and the tests |
| N2: "within what the belief allows" over-claims | Renamed "no shift above the bound"; said to support neither account |
| N3: qualifiers can contradict the headline | Baseline and rules-belief qualifiers now downgrade the reading; the baseline uses the 0.10 bound |
| N4: the current-location control | Applied to every cell whose belief moves toward the enabling state; "uninformative" when saturated |
| N5: dropping containment favours distortion | Such a cell cannot read distortion or mixed |
| N6: belief "unchanged" | The route is dropped; distortion needs the share's lower bound above 0.75 |

### 12.2 Confirming implementation check (872cf5b and fbb7e3a)

Verbatim in `review_F3_implementation_confirming_2026-12-11.md`: fix finding 1, decide finding 2, then no further review.

| Finding | Response |
|---|---|
| 1 (blocking): the main job's gate check always raised, so every main would have done no work | Fixed; a test runs the script's embedded check on files the gate writes |
| 2: most chat cells probably cannot reach distortion or mixed | The rule stays. The expectation is written into section 10. OLMo is kept: the model set was fixed first, and E1 is readable there |
| 3: two breakages still pass the tests | Both tests strengthened |
| 4: placeholder | Filled |

## 13. Deviation log

(Starts at the freeze.) None: the run followed the frozen design.
