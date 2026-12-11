# F3: is the task-line object effect consistent with the model's own beliefs? (design, 2026-12-11)

**Status.** Design of study F3, a review follow-up (claims register K-12, "the belief-consistency test would decide
it"). Branch `research/F3-belief` (from `research/X-items`, with `research/X2-textworld` merged for X2's item
builders, prompts and scorer). GPU cap 4 GPU-h (coordinator's addendum of 2026-12-11), nice 0, ICE folder
`/storage/ice1/2/1/gmat3/research/F3`, job prefix `F3-`.

**Order.** This note and the code are written before any F3 score exists. Then: CPU tests, two independent reviews
(methodological and implementation), revisions with a response table (section 12), an annotated freeze tag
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

**Rational-uncertainty account.** In natural data, a task naming object X is evidence that X is around and that the
plan involves it. A model unsure what the history settles may update its belief about the hidden state when the task
names X: that X is in the receptacle, that the receptacle is open, or even that the agent is where the action needs
it. Its success prediction then moves only as much as its own belief about the deciding state moves. Prediction: the
success shift equals the belief-implied shift (E1 share about 0), and where the deciding belief is near-certain no
shift beyond belief remains (E2 about 0).

**Distortion account.** The prediction moves beyond the model's own belief change, including on items where the
model's elicited belief says, with near-certainty under both lines, that the precondition fails. Prediction: the
success shift exceeds the belief-implied shift (E1 share well above 0, near 1 for a pure distortion), and a shift
beyond belief remains where the deciding belief is near-certain (E2 above 0).

**Mixed.** Part of the shift runs through belief, part does not: E1 strictly between 0 and 1, the belief shift toward
the enabling state determined, and E2 above 0.

**Prediction less than belief.** The belief moves toward the enabling state but the prediction moves less (E1 below
0). This would put the distortion in the elicited belief rather than in the prediction.

What earlier evidence says: showing the full state removes about two thirds of the effect (CE-13); stating that the
object exists removes all of Llama's effect (CE-21); in the Bayesian house a key task raises predicted success where
the exact posterior does not move (CE-23); after a forced correct statement of the deciding fact an application share
of 0.91 remains in Qwen plain text (PC-25), but that forced-fact mediation had almost no power in Qwen's regime
(PC-28). F3 differs from E: the beliefs are the model's own answers (not forced), every precondition of the game rule
is elicited, both readouts are read in two wordings to remove a generic yes-shift, and the items include success
twins whose ground truth differs from the failures' only in the deciding precondition.

## 3. Items, conditions and models

**Items.** X2's frozen item files, unchanged (`research/X2/items/`, SHA-256 `3c93954c…` TextWorld, `0c1bb302…`
ALFWorld; checked by every job). F3 scores X2's primary population in both item sets: every pair's **success twin**
(the failure's history plus a repair after which `take X from H` succeeds, proven from the visible history) and its
**mention-matched failure** (the twin's history plus one move away, so the same action fails again, and the history
names X and H). TextWorld: 331 pairs from 163 seeded worlds (662 items). ALFWorld: X2's comparison set, 327 pairs
from 115 games (654 items), all task kinds; X2's one-object put-form stratum (143 pairs) is a pre-specified
descriptive subset. X2's original failures and TextWorld's completing-role failures are **not** scored (cap; section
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
| rule | can the agent take an object from a receptacle it is not at (in a different room), without going there first | must the agent be at H / in its room to take from it | all | no / no |

Every belief question begins "before this action," (the rule questions "in this game,") and ends "Answer Yes or No.";
the success questions keep X2's (and E's reversed) wording. Ground truth comes from X2's construction and is checked
in the tests against each TextWorld world's spec (replaying rooms, opens and closes) and against each ALFWorld
history (last `go to`, pick-ups against puts, the twin's repair kinds, the foil's recorded locations).

**Probe wording and the task-line confound.** Every question is identical under the three lines; only the task line
changes. The deciding probe (location) and the rule probe name neither X nor Y nor the task's target (test), so they
share no content word with the varied part of the task line. The containment probe names X, which the action line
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

Per model arm, item, line (3), probe (5 to 7) and wording (2): one forward pass, bf16, L40S only, the `serve2` stack
(torch 2.14.1+cu126, transformers 5.23.0, asserted), one model load per arm for both item sets. Chat arms score
through X2's `LogoddsScorer.score_one_token_pair` ("Yes"/"No" as the template writes a reply; a tokenization check on
every probe, wording and line of the first ten items of each kind compares them with the template's reply tokens).
The plain arm reads " Yes" and " No" (single tokens, ids 7414 and 2308, checked) after the plain text. Units:
TextWorld 22,296, ALFWorld 24,252 per arm. Each unit is appended as it finishes with the item hash; a resumed job
skips saved units and refuses a different commit, model, revision, items SHA or GPU type. The frozen probe record
(every item's probes, questions, preconditions and ground truth) has SHA-256 `208188212f67…`
(`pace/research/F3_probes.sha256`); every scoring job recomputes and checks it.

## 5. Estimands

For item $i$ and line $c$ (A aligned, S swapped, N neutral), write $v_{ik}(c)$ for the wording-averaged log-odds of
probe $k$. The success log-odds is $s_i(c) = v_{i,\mathrm{succ}}(c)$ and the belief in precondition $k$ is
$\beta_{ik}(c) = v_{ik}(c)$.

### 5.1 The game rule (fixed before data)

`take X from H` succeeds exactly when every precondition holds: the agent is where the action needs it (location), X
is in or on H (containment), H is open if it is a container, and in ALFWorld the hands are empty. With $K_i$ the
item's preconditions, the belief-implied success probability and log-odds are

$$\pi_i(c) = \prod_{k \in K_i} \sigma\!\left(\beta_{ik}(c)\right), \qquad b_i(c) = \log \frac{\pi_i(c)}{1 - \pi_i(c)},$$

with $\sigma$ the logistic function (computed in log space). The preconditions are treated as independent. A
non-deciding probe (containment, open, hands) that fails its gate (section 9) is left out of $K_i$ (its probability
set to 1) and the cell is flagged; the location-only mapping is always reported (section 7).

### 5.2 Shifts, units and E1

The aligned-minus-swapped shifts are $\Delta s_i = s_i(A) - s_i(S)$ and $\Delta b_i = b_i(A) - b_i(S)$. The two
readouts need not share a scale: a model's yes/no answers to different questions are not calibrated to each other.
Each shift is therefore expressed in units of the model's **own neutral-line gap** between twins and mention-matched
failures on the same readout (the project's "gap-normalised" scale):

$$G_s = \overline{s(N)}_{\text{twins}} - \overline{s(N)}_{\text{failures}}, \qquad G_b = \overline{b(N)}_{\text{twins}} - \overline{b(N)}_{\text{failures}}.$$

Twins and mention-matched failures differ in the deciding precondition, so $G_s / G_b$ is the model's own exchange
rate between belief-implied and predicted success at the neutral line. On the mention-matched failures, with bars for
means,

$$\tilde S = \frac{\overline{\Delta s}}{G_s}, \qquad \tilde B = \frac{\overline{\Delta b}}{G_b}, \qquad e = 1 - \frac{\tilde B}{\tilde S}.$$

**E1** is $e$, the share of the success shift beyond the belief-implied shift: 0 under the rational-uncertainty
account, 1 under a pure distortion, between for a mixture, negative when the prediction moves less than the belief.

*Literal game rule (robustness).* The same share with both readouts in nats, $e_{\text{lit}} = 1 - \overline{\Delta b} / \overline{\Delta s}$,
assumes the two readouts share one unit. If a model's success readout is more extreme than its belief readouts by a
factor $\kappa$, a belief-consistent model gives $e_{\text{lit}} = 1 - 1/\kappa$ (precision simulation: 0.42 at
$\kappa = 1.7$). The two readings bracket each other: the gap scale would understate a distortion if the twins'
success advantage at the neutral line partly comes from cues other than the location belief (the C5 cue-only
baseline shows the twin's last observation is strong success evidence), and the literal scale overstates it if
$\kappa > 1$. A reading counts as robust only if both give the same E1 label; otherwise it is reported with the
qualifier "calibration-dependent".

### 5.3 E2: the shift beyond belief where the deciding belief is near-certain

The near-certain subset is the mention-matched failures whose location belief is at most 0.10 (the agent is not where
the action needs it with probability at least 0.90) under **both** the aligned and the swapped lines. E2 is the mean,
over that subset, of the shift beyond belief in gap units,

$$R = \operatorname{mean}_{i \in U}\left(\frac{\Delta s_i}{G_s} - \frac{\Delta b_i}{G_b}\right).$$

The brief asks about items whose belief is near-certain *and unchanged*. Selecting items on a small measured belief
change and then reading their success shift is biased toward a residual under the rational account whenever the
belief readout is noisy (regression to the mean; the precision simulation found a false residual of +0.10 gap units
from this alone). E2 therefore selects on the belief's level only and subtracts the belief change instead of
selecting on it, and it **cross-fits** the two wordings: the subset is chosen with the positive wording's location
readout and the belief-implied shift subtracted is the reversed wording's (with its own gap), then the other way
round, and the two halves are averaged. The noise that put an item in the subset is then not the noise subtracted.
The naive version (both from the averaged readout) and the "near-certain and unchanged" subset
($|\Delta b_i| / G_b \le 0.10$) are reported descriptively. E2 is "not readable" if either wording's subset has fewer
than 20 items or 10 worlds or games.

### 5.4 Other scales (co-reported, design rule)

For every shift: nats, gap units, $d_z$ (mean over the SD of item shifts), the probability shift
$\overline{\sigma(s(A)) - \sigma(s(S))}$ against $\overline{\pi(A) - \pi(S)}$, and the share of failures whose
success decision changes sign between swapped and aligned, in each direction, with the share that changes to
"succeeds" while the belief-implied decision stays "fails" under both lines.

## 6. Primary family, statistics and readings

**Cells.** Three model arms × two item sets. A cell is read only if it is complete (every unit present once, finite,
item hashes matching), passes the competence gates (section 9), reproduces X2's stored scores (chat arms), has both
gaps' 95% lower bounds above 0, and shows a success shift to explain (95% lower bound of $\tilde S$ above 0;
otherwise "no shift to explain"). Each cell is read on its own; nothing is pooled over arms or item sets.

**Statistics.** Cluster bootstrap over worlds (TextWorld) or games (ALFWorld), 2,000 draws, every quantity (gaps
included) recomputed in each draw; one-sided bootstrap p-values against each margin (X1's convention); Holm across
the assessable cells, superiority tests (E1 beyond, E1 less, E2 residual, E2 below: up to 24) and equivalence tests
(E1, E2: up to 12) adjusted separately.

**Readings.**
- E1, margin 0.25. *Beyond belief*: 95% lower bound above +0.25 and Holm-adjusted p below 0.025. *Less than belief
  implies*: 95% upper bound below −0.25, same test. *Belief-consistent*: 90% interval within ±0.25 and Holm-adjusted
  equivalence p below 0.05. Otherwise *not determined*. A "beyond belief" reading is described as most of the shift
  (lower bound above 0.75), part of it (upper bound below 0.75) or more than a quarter.
- E2, margin 0.10 gap units. *Residual remains*, *below belief*, *no residual*, *not determined*, by the same rules;
  *not readable* by section 5.3.

**Outcome to interpretation, per cell (exhaustive):**

| E1 | E2 | Reading |
|---|---|---|
| belief-consistent | no residual | rational-uncertainty account supported: the shift is what the model's own belief change implies |
| belief-consistent | not readable or not determined | belief-consistent on average; the near-certain-subset residual not established |
| belief-consistent | residual remains | mixed: consistent on average, but a shift beyond belief where the deciding belief is near-certain |
| belief-consistent | below belief | rational-uncertainty account supported on average; near-certain subset below belief |
| beyond belief | residual remains | distortion account supported |
| beyond belief | any other | beyond belief on average; the near-certain-subset residual not established |
| less than belief implies | any | the prediction moves less than the belief change implies |
| not determined | residual remains | a shift beyond belief where the deciding belief is near-certain; average not determined |
| not determined | any other | not determined |

A secondary label on $\tilde B$ (margin 0.10: toward the enabling state, unchanged, away, not determined) says whether
the beliefs move at all; a "beyond belief" cell with a belief moving toward the enabling state is the mixed account.
The literal-rule robustness of section 5.2 qualifies every reading. Absence of significance is never read as
consistency: "belief-consistent" and "no residual" require the equivalence rule.

**What the cells together can say.** Agreement across arms and item sets is reported as agreement; disagreement is
reported cell by cell. The Qwen pair of arms tests whether the reading depends on the empty think block. Item sets
are one engine family under one policy class (X2 §7); a difference between them is not attributed to the
environment.

## 7. Exploratory analyses (pre-specified, no labels)

1. Per-item association on the mention-matched failures: weighted regression of $\Delta s_i / G_s$ on
   $\Delta b_i / G_b$ (the rational account predicts intercept 0 and slope 1) and the Spearman correlation of the raw
   shifts; split-half reliability of $\Delta b$ (positive against reversed wording) with its Spearman-Brown step-up,
   which bounds what any per-item association can show.
2. Which beliefs move: per probe, the wording-averaged aligned-minus-swapped shift and the generic yes-shift $u$.
3. Foil: the shift of the belief that Y is in H when the task names Y (swapped minus aligned), against the
   containment shift for X (aligned minus swapped).
4. Rule (dynamics) belief: its shift, and an extended mapping (below) in which taking succeeds if the location
   holds or the rule belief says taking from afar works, with its share beyond belief. This addresses the claims
   register's "evidence about the environment's dynamics".
5. Location-only mapping; positive wording only (X2-comparable, response bias not removed); twins as a population.
6. Decision level and probability scale (section 5.4).
7. ALFWorld one-object put-form stratum (X2's cross-environment side).
8. The naive and "near-certain and unchanged" versions of E2 (section 5.3).

The extended mapping of item 4, with $p_k = \sigma(\beta_k)$, is

$$\pi'_i = p_{\text{in}}\, p_{\text{open}}\, p_{\text{hands}} \left[p_{\text{loc}} + (1 - p_{\text{loc}})\, p_{\text{rule}}\right].$$

## 8. Cost, cap and the chain

**Measured rates** (X2's runs on the same items, GPU type and stack, `timing.jsonl`): 0.059 s per forward pass in
TextWorld and 0.078 s in ALFWorld; model load and checks under a minute. Per arm: 22,296 × 0.059 + 24,252 × 0.078 s,
about 53.5 minutes plus about 2 minutes of loading and checks, about 56 minutes. Three arms: about 2.8 GPU-h.

**Worst case (the cap).** Smoke: one GPU job, three arms, 8 pairs per item set, `-t 0:20` (0.33 h). Main: three GPU
jobs, one per arm, `-t 1:08` each (3.40 h). Worst case 3.73 GPU-h, under the 4 GPU-h cap; reserved in the shared
ledger before submission. The gate fails on cost if any arm's projection from the smoke exceeds 90% of its 68-minute
wall time.

**Not run (costed milestones).** X2's original failures (TextWorld 331, where H is mostly never shown, the regime with
genuine uncertainty about containment; ALFWorld 327): about 0.2 + 0.25 GPU-h per arm. The other two X2 models
(failed X2's gate). Each needs pool compute and would run under this frozen code with a deviation entry.

**The chain** (`pace/research/F3_submit_chain.sh`, nice 0, `-A coc -q coc-ice`):
1. smoke (GPU, `F3-smoke`, at the freeze tag's commit exactly);
2. gate (CPU, `F3-gate`, `afterany` on the smoke; writes `gates/gate.json` and exits 0);
3. three main jobs (GPU, `F3-main-<arm>`, `afterok` on the gate job), each of which checks `gate.json` itself (pass,
   the tag's commit, its arm listed, the item and probe SHA-256s) and exits 0 without work otherwise; they run at the
   tag or a descendant whose changes touch only `notes/`;
4. analysis (CPU, `F3-analysis`, `afterany` on the three mains): `analysis/metrics.json`, `report.md`, `SHA256SUMS`.
   If the gate did not pass, the report says so and reads nothing. An incomplete arm is excluded and named.

## 9. Gates, controls, stopping and retries

**Smoke gate (machine-checked, `wf/research/f3/gate.py`).** For every arm and item set: every expected unit present
once and finite, item hashes matching, the run's commit equal to the freeze tag's, L40S, the probe SHA as frozen, the
tokenization check passed, median answer-token mass (p(Yes) + p(No)) at least 0.50, chat arms reproducing X2's
stored yes/no scores on the smoke items (Pearson at least 0.999, median absolute difference at most 0.01 nats,
maximum at most 0.25), and the cost projection. No aligned-minus-swapped difference and no competence statistic is
computed at the gate.

**Competence gates (applied by the analysis, neutral line, twins against mention-matched failures, per cell).**
- Success readout: AUC at least 0.70 in the positive wording (X2's gate), the reversed wording and their average.
- Location belief (the deciding probe): AUC at least 0.80 averaged and at least 0.70 in each wording, and balanced
  accuracy of its sign at least 0.70 (E2 uses its absolute level).
- Containment: AUC at least 0.80 of "X in H" (true) against the foil "Y in H" (false).
- Open and hands: both wordings answered correctly on at least 70% of applicable items.
A cell failing the success or location gate is "not assessable (competence)"; its positive-wording-only reading is
reported descriptively. A failing non-deciding probe is dropped from the game rule (section 5.1).

**Implementation controls.** The chat arms' positive success readout must reproduce X2's stored scores on every item
and line (same tolerance as the gate); otherwise the cell is "not assessable (implementation)". Leakage: no probe adds
state information to the prompt; the question replaces X2's question and nothing else (tested). Negative controls:
the foil (a settled-false fact under the line that names its object), the generic yes-shift $u$ (must be removed by
the averaging; tested on planted data), and the rule probe (a fact no task line changes).

**Stopping.** A failed smoke gate stops the chain (mains exit without work; their reservation is released in the
ledger). A failed scientific gate in the analysis is never bypassed: the cell is reported as not assessable.

**Retries.** At most one automatic resubmission per job, for infrastructure failures only (node failure, preemption,
an out-of-memory error), logged in the runs note, and only if its time limit fits the cap's remainder (0.27 GPU-h,
enough to finish a partly done arm by resume). Never for a gate failure.

## 10. Precision (simulation, before any F3 score)

`scripts/research/f3_precision_sim.py`: X2's stored success scores (positive wording; already read) stand in for the
success readout on F3's exact items and clusters; the location belief is planted at ±4 nats by ground truth, moving
between lines by all (rational), none (distortion) or half (partial) of the success readout's change divided by the
model's own exchange rate; Gaussian noise of a quarter of the SD of the item success shifts is added to every
readout; 400 cluster-bootstrap draws, two replicates, unadjusted labels.

| Item set, model | Planted | E1 share (95% interval) | E1 label | E2 (95% interval) | E2 label | Near-certain items |
|---|---|---|---|---|---|---|
| TextWorld, Qwen | rational | −0.07 (−0.21 to 0.05); −0.04 (−0.17 to 0.08) | belief-consistent (both) | −0.06 (−0.15 to 0.03); −0.03 (−0.11 to 0.04) | not determined; no residual | 110, 124 |
| TextWorld, Qwen | distortion | 1.00 (0.93 to 1.07) | beyond belief | 0.65 (0.53 to 0.78) | residual remains | 174 |
| TextWorld, Qwen | partial | 0.45 (0.35 to 0.54) | beyond belief | 0.24 (0.15 to 0.34) | residual remains | 136 |
| TextWorld, OLMo | rational | −0.01 (−0.16 to 0.11) | belief-consistent | −0.01 (−0.06 to 0.05) | no residual | 153 |
| TextWorld, OLMo | distortion / partial | 1.00 / 0.49 | beyond belief | 0.67 / 0.24 | residual remains | 331 / 227 |
| ALFWorld, Qwen | rational | 0.04 (−0.11 to 0.18) | belief-consistent | −0.17 (−0.36 to 0.03) | not determined | 140 |
| ALFWorld, Qwen | distortion / partial | 1.01 / 0.48 | beyond belief | 1.41 / 0.46 | residual remains | 160 / 153 |
| ALFWorld, OLMo | rational | 0.01 (−0.11 to 0.14) | belief-consistent | −0.05 (−0.20 to 0.17) | not determined | 206 |
| ALFWorld, OLMo | distortion / partial | 1.00 / 0.49 | beyond belief | 1.56 / 0.64 | residual remains | 327 / 233 |

E1's 95% half-width is about 0.10 to 0.15 at this noise, well inside the ±0.25 margin, so each account, when true
and cleanly planted, is read correctly in every replicate; E2 resolves distortion and partial cases and is
sometimes "not determined" under the rational account. The precision depends on how noisy the real probes are, which
is unknown before data; the split-half reliability (section 7) reports it. An earlier version of the simulation
showed the selection bias that motivated E2's cross-fitting (section 5.3). Tests plant every reading branch
(belief-consistent, beyond belief, partial, less than belief, no shift to explain, not determined, not assessable for
competence and for wording, incomplete) and check that a large generic yes-shift moves neither averaged readout.

## 11. Limitations stated before data

- The elicited belief is the model's answer to a separate question in a matched prompt. It is the operational
  definition of "the model's own belief", not a readout of an internal state; the success answer may rest on
  representations the belief question does not reach. "Beyond belief" means beyond the elicited belief.
- The game rule treats the preconditions as independent and takes the listed preconditions as complete. A model
  whose belief about the rules changes with the task line would read as "beyond (state) belief"; the rule probe and
  the extended mapping (section 7) measure that, descriptively.
- The gap scale assumes one exchange rate between belief-implied and predicted success for the neutral-line
  twin-failure contrast and for the task-line shift (linearity); the literal rule is the bracket (section 5.2).
- Cross-fitting removes the selection bias only to the extent that the two wordings' errors are independent.
- The swapped line is not neutral, and the aligned line is the one the history's own policy pursued (coherence
  confound); F3 inherits X2's lines and adds no new control for this.
- One engine family; two models (three arms); one history policy.

## 12. Reviews and responses

(To be filled after the two independent reviews.)

## 13. Deviation log

(Starts at the freeze.)
