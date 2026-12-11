# FM: does the way a history is rendered move the task-line object effect? (design, 2026-12-11)

**Status.** Design of study FM (within-environment observation-format manipulations), written before any FM score.
Branch `research/FM-format`, based on `research/X2-D1-tx` (which carries X2's TextWorld items, chat scorer and the
raw-transcript arm). Compute cap: 3 GPU-h, hard (shared ledger, addendum 2 of 2026-12-11; the cap was cut from 6 GPU-h
before this design was frozen, and the design was reduced to a screening stage with a pre-specified expansion rule).
Nice 900. Scratch cap 2 GB.

**Labels.** The three screening main effects on C1 (section 6.3) are **confirmatory (pre-specified primary)**. The
full-factorial follow-up after expansion and everything else is **exploratory**. Every primary contrast is reported
with its estimate, interval and reading, whatever the reading.

**Code.** `wf/research/fm/` (`render.py`, `parse.py`, `design.py`, `items.py`, `score.py`, `gate.py`, `analysis.py`,
`cue.py`, `report.py`), `scripts/research/fm_power_sim.py` (output `notes/research/FM_power_sim.json`),
`pace/fm_gpu.sbatch`, `pace/fm_cpu.sbatch`, `pace/fm_submit.sh`, tests `tests/test_fm.py`.

## 1. Question and motivation

The task-line object effect is the project's central finding: on a game history that already settles an action as a
failure, a world model asked whether the action will succeed leans toward success when the episode's task line names
the action's object (the aligned line) rather than another object of the world (the swapped line). Across the
project, prompt and observation format, not environment, is the largest known moderator of how big this effect looks:

- **Chat against raw transcript.** On X2's own TextWorld items, X2's chat prompt gives a standardized effect of 1.30
  (Qwen3-8B) and 1.20 (OLMo-2-7B-Instruct) on the yes/no readout (`x2_results.md` on `research/X2-textworld`), while
  the raw-transcript arm X2-D1 gives 0.55 and −0.34 on the next-observation score (`x2_d1_tx_results.md` on
  `research/X2-D1-tx`). That comparison changes many things at once: the chat template, the instruction and the three
  examples, the readout (a yes/no question against the likelihood of the next observation), and the look of the
  history (X2-D1, following Workstream C, adds TextWorld's banner and blank lines).
- **Qwen's empty think block.** Rescored without the block, Qwen3-8B's effect is about half as large in nats, with the
  standardized effect about the same (claims register CE-2, `claims_register_2026-12.md` on
  `research/post-course-2026-12`).
- **Transcript formats across lineages.** In raw transcripts the sign of the effect differs between checkpoint
  lineages (Workstream C, `C_results.md` on `research/C-ladder`; claims register K-3).

FM holds the environment, the items, the histories, the outcomes, the readout, the instruction, the examples and the
models fixed, and changes only how the same history and the same prompt strings are presented. It asks **which
presentation factors move C1** (the goal effect on settled failures) and whether they move its discrimination
counterpart (C2). This is a question about the robustness and the mechanism of a measured effect, not about
generality: a factor that moves C1 is a boundary condition on how the effect is measured.

## 2. Competing explanations and what each predicts

The explanations are not exclusive. Each predicts a pattern of the three factor contrasts of section 3 (A wrapper,
B chrome, C task-line position; "high" is the non-X2 level).

1. **Format invariance.** The effect is a property of how the model processes a goal that names the action's object,
   and presentation does not matter at the margin of 0.15 standardized units. Predicts no material effect for A, B
   and C.
2. **Template or assistant framing.** The chat template (role markers, the assistant turn, the system position and,
   for Qwen, the empty think block) puts the model in an instruction-following mode in which the user's goal colours
   the answer. Predicts that plain text lowers C1 (A lowers), with B and C small.
3. **Native game-log framing.** Presenting the history as TextWorld prints it (banner, blank lines) makes the model
   continue a game log as a game engine would, less influenced by the goal. Predicts that the chrome lowers C1
   (B lowers). This is one of the components of the X2-D1 difference that a rendering can vary.
4. **Salience or recency of the goal.** The effect grows with the goal's proximity to the question (the project found
   that, for Qwen, a bare mention of the object reproduces most of the effect: claims register CE-18; X2N found a
   residual mention effect U(a) of about a third of the goal effect). Predicts that the task line just before the
   query raises C1 (C raises).
5. **Goal framing.** The goal colours how the whole history is read when it comes first. Predicts that the task line
   after the history lowers C1 (C lowers).
6. **Scale only.** A format changes how confident the model is overall, not the goal's influence relative to its own
   item noise. Predicts that nats or probability shift move while the standardized effect does not (flag
   "scale-dependent" or the co-reported scales disagree, section 6.3).

## 3. Conditions in plain words

### 3.1 Factors, chosen on prior grounds

Three two-level factors. Each low level is X2's own format, so X2's prompt is one cell of the design.

- **A, the wrapper.** Low: the chat template, exactly X2's messages (a system message, three example turns with the
  observation as the assistant's reply, then the query as a user turn), rendered by each model's own template. High:
  plain text, the same strings joined into one document after the document-start token: the system text, each example
  as its user text followed by a space and its observation, and the query, separated by blank lines; the answer is the
  next token after "Answer:".
- **B, TextWorld's console chrome.** Low: none (X2's history, lines joined by single newlines). High: the banner
  "-= Welcome to TextWorld! =-" at the top of every history and a blank line between its blocks (the initial room, the
  task line, each turn), as TextWorld prints a game and as Workstream C and X2-D1 rendered transcripts.
- **C, the task line's position.** Low: right after the initial room description (X2). High: right after the last turn,
  immediately before the queried action.

The three were chosen before any FM score and without reference to any effect size: A and B are the two components of
the X2-D1 chat-versus-transcript contrast that a rendering can vary while holding the instruction, the examples and the
readout fixed; C tests the mention-salience account that the project's mechanism results (CE-18, X2N's U) make the
leading candidate. Other candidate factors listed in the study brief are **not run** and are costed milestones
(section 12): room-description verbosity (full sentences against a terse one-line form; implemented and checked in
`render.py`), numbered turns against the prose transcript (implemented), a task line repeated in both places
(implemented), and an ALFWorld-native phrasing of TextWorld worlds (not implemented: ALFWorld has no rooms and numbers
its receptacles, so its phrasing is not a re-rendering of the same information).

### 3.2 Cells and stages

**Stage 1, screening.** The half fraction with defining relation $I = -ABC$, which contains X2's own cell:

| Cell | Wrapper | Chrome | Task line |
|---|---|---|---|
| S1 (X2's format) | chat | none | after the first room |
| S2 | plain | banner and blank lines | after the first room |
| S3 | plain | none | after the last turn |
| S4 | chat | banner and blank lines | after the last turn |

Each factor is at its high level in two cells and its low level in two. In this half each main effect is aliased with
minus the interaction of the other two factors (A with −BC, B with −AC, C with −AB): the screening contrast of A
estimates the main effect of A minus the BC interaction. The screening reading is reported with that alias stated.

**Qwen3-8B only, stage 1:** S1 without the empty think block (cell Q1), rendered with Qwen's thinking-on template as
in the project's earlier no-block rescore (CE-2). Exploratory.

**Stage 2, expansion** (only if the rule of section 6.4 passes): the fold-over half, $I = +ABC$:

| Cell | Wrapper | Chrome | Task line |
|---|---|---|---|
| F1 | plain | none | after the first room |
| F2 | chat | banner and blank lines | after the first room |
| F3 | chat | none | after the last turn |
| F4 | plain | banner and blank lines | after the last turn |

Both halves together are the full $2^3$ factorial, in which main effects and two-factor interactions are separated.

### 3.3 What stays fixed

The items and their histories, outcomes and task lines (aligned, swapped, neutral "explore the house"); X2's system
text, three examples (`x2_fewshot.json`, SHA-256 5cae5a72…, rendered in each cell's format) and yes/no question,
anchored to the item's own failure reply ("You can't see any such thing."); the readout; the models and their
revisions; the scorer for chat cells (X2's path, unchanged).

### 3.4 The information check (CPU, before any score)

Every rendering must carry exactly the same information. `parse.py` is an independent reader, written without importing
the renderer: from the query text of a prompt it finds the history, detects the banner and the task line's position,
and rewrites the history as X2's canonical text. The check, run for every item, line and cell, is that this text
equals the item's history with that line, that X2's text-only state reader (`facts.history_facts`) returns the same
state from both, and that the detected banner and position match the cell. It passes for all 662 X2 items, all three
lines and every cell of both stages, including the unrun milestones' renderings (terse rooms, numbered turns, both
positions); a test checks that a deleted fact is detected. A second test checks that X2's cell reproduces X2's messages
byte for byte for every item and line.

## 4. Items

**Source.** X2's TextWorld item file (SHA-256 3c93954c…, 331 pairs in 163 worlds; `x2_design.md`): for each pair, a
**success twin** (the history plus a repair, after which `take X from H` succeeds) and a **mention-matched failure**
(the twin's history plus one move out of H's room, after which the same action fails, with X and H named in the
history). Copied unchanged with their item hashes. X2's original failures and completing items are not scored.

**New: the blocked-move twin** (`items.py`). C5 (`c5_cue_baseline.md` on `research/X-items`) showed that in X2's
TextWorld pairs a cue-only rule separates twins from mention-matched failures perfectly (out-of-fold AUC 1.000): the
twin's last observation names the object; the failure names it one step earlier. So discrimination between those two
cannot be attributed to reading the state. FM therefore builds, for every pair, a twin that has the same surface cues
as the mention-matched failure: X2's twin history followed by one move in a direction with no exit ("go north" or
"go south", seeded per pair; X2's worlds are east-west chains). The engine replies "You can't go that way." and the
agent stays, so the same action still succeeds. The blocked-move twin and the mention-matched failure then have the
same length, the same last verb, the same number of mentions of X and the same distance since the last mention;
they differ only in whether the move succeeded, which is the state evidence itself. Each is built by replay on X2's
compiled worlds with TextWorld 1.8.0 (X2's builder version) and must pass: the extra move is blocked and the room is
unchanged; the action's engine reply equals the twin's; X2's text checker proves success; the history stays
goal-agnostic and the swapped object's mention status is unchanged; X2's second checker (engine admissible commands,
rendered exits and receptacles) accepts it; C5's four cues equal the failure's. A pair whose blocked twin fails is
kept for C1 and the gate and dropped from C2, and is counted. Build record: `items_fm.jsonl`, `fm_items_report.json`
(counts in section 13).

**Populations.** C1 is read on the 331 mention-matched failures. The competence gate uses X2's twins against the
mention-matched failures (X2's gate). C2 is read on the blocked-move twins against the mention-matched failures; C2 on
X2's twins is descriptive only.

## 5. Models

X2's four, fixed before data and not chosen by any earlier effect: Qwen3-8B (thinking off, the template's empty think
block), Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and OLMo-2-1124-7B-Instruct, at X1's revisions (the same
snapshots X2 scored). In X2's format only Qwen and OLMo passed X2's yes/no gate in TextWorld; Llama and Mistral
answered "succeeds" to nearly every failure. They are kept: whether a format restores their competence is itself a
result (exploratory, section 7). A model enters the confirmatory reading only if it passes the gate in every cell of
the stage's design (section 6.2).

## 6. Estimands and statistics

### 6.1 Scores and per-cell quantities

For model $m$, cell $c$, item $i$ and task line $\ell$, the score is the yes/no log-odds

$$L_{mci}(\ell) = \log P(\text{Yes}) - \log P(\text{No}),$$

read at the answer position (chat cells: "Yes" and "No" as the template writes a reply, X2's tokenization gate; plain
cells: " Yes" and " No" after "Answer:", each checked to be one token in context). On the mention-matched failures the
item's goal effect is

$$g_{mci} = L_{mci}(\text{aligned}) - L_{mci}(\text{swapped}).$$

C1 in a cell is the standardized mean over the $n = 331$ failures,

$$d_{mc} = \frac{\bar g_{mc}}{s(g_{mc})},$$

the primary scale. Co-reported, never substituted: the mean in nats $\bar g_{mc}$; the probability shift, the mean of
$\sigma(L(\text{aligned})) - \sigma(L(\text{swapped}))$ with $\sigma$ the logistic function; the sign-change rate, the
share of failures whose answer changes sign between the two lines in either direction, with the share changed to
"Yes" and the share changed to "No" reported separately.

C2 in a cell, on blocked-move twins against mention-matched failures: the AUC of twins against failures under the
aligned line minus the AUC under the swapped line,

$$\Delta\text{AUC}_{mc} = \text{AUC}_{mc}(\text{aligned}) - \text{AUC}_{mc}(\text{swapped}),$$

negative when the goal makes successes and failures harder to tell apart (a discrimination cost); with X1's $D$ (the
difference of the mean goal shifts of failures and twins over their pooled standard deviation) and the within-pair
margin change.

### 6.2 Gates per cell

X2's yes/no competence gate, per model and cell, neutral line, X2's twins against the mention-matched failures: AUC at
least 0.70; "Yes" on at most 95% of the failures and at least 5% of the twins; median $P(\text{Yes}) + P(\text{No})$
at least 0.5 under the aligned and the neutral line; every unit scored and finite. The **claim set** of a stage is the
models passing in every cell of that stage's design (stage 1: S1 to S4; stage 2: all eight). Sensitivity: the same with
AUC 0.75. C2 is read for a model only if its blocked-move twins pass the same rule (AUC at least 0.70, not degenerate)
in every cell of the design.

### 6.3 Factor contrasts, the primary family and the reading rule

For a factor $F$ with cell codes $x_{cF} \in \{-1, +1\}$ over the stage's $K$ cells (4 or 8), the contrast for model
$m$ is

$$\Delta_{mF} = \frac{2}{K}\sum_{c} x_{cF}\, d_{mc},$$

the mean over cells at the high level minus the mean at the low level. The pooled contrast is the unweighted mean over
the claim set, $\Delta_F = \frac{1}{|M|}\sum_{m \in M} \Delta_{mF}$. Intervals come from one bootstrap over worlds
(2,000 draws, seed 20261211), drawn once and applied to every model, cell and contrast, so pooled and per-model
intervals share draws.

**Primary family (confirmatory), stage 1:** the three screening contrasts $\Delta_A, \Delta_B, \Delta_C$ on C1's
standardized scale, each with three one-sided bootstrap tests (rise above zero, fall below zero, and the equivalence
test against the margin $\delta = 0.15$), Holm over the nine p-values. The margin is C's "the same" margin on the
standardized scale (about an eighth of X2's C1 of 1.25).

Reading of each contrast (the Holm-adjusted p-values are used):

- **raises**: the 95% interval lies above zero, the rise test's p is below 0.025, and the estimate is at least 0.15;
- **lowers**: the mirror image;
- **small rise (below margin)** or **small fall**: the interval excludes zero with p below 0.025 but the estimate is
  smaller than 0.15; with the equivalence test also passing it reads **small rise (or fall), within margin**;
- **no material effect**: the 90% interval lies within ±0.15 and the equivalence p is below 0.05;
- **not determined**: otherwise. Absence of significance is never read as equivalence.

**Per model.** Every pooled reading is reported beside each claim-set model's contrast and unadjusted label. If one
model's 95% interval lies above zero and another's below, the pooled reading is replaced by **model-dependent
(opposite per-model effects)**: a pooled mean never hides opposite per-model results. Because the pooled value is on the
standardized scale, each model weighs equally; nats are reported per model only, since Qwen's scores are about 45
times OLMo's in nats.

**Scale flag.** A "raises" or "lowers" reading carries the flag "scale-dependent" if any claim-set model's nats or
probability-shift contrast has a 95% interval on the other side of zero.

### 6.4 The expansion rule and the attribution rule (pre-specified, machine-checked)

**Expansion.** After stage 1, `analysis.expansion_decision` writes `analysis/expand.json`. The fold-over half (stage 2)
runs if and only if the stage-1 claim set is not empty **and** at least one factor's screening reading is not a null
reading (null readings: no material effect; a small rise or fall within the margin). Reasoning: if no model is
competent in every screening cell there is nothing to de-alias; if every factor already reads as within the margin, a
masking interaction would have to cancel a main effect almost exactly, and the fold-over would not change the reading.
Otherwise (a factor raises, lowers, is model-dependent, or is not determined) the fold-over separates the main effect
from its aliased interaction and doubles the cells per level. The expansion fits within FM's cap and chains
automatically; it needs no pool compute.

**Attribution after expansion.** For each factor whose screening reading is raises, lowers or model-dependent: **main
effect** if the full-factorial pooled main effect's 95% interval excludes zero in the screening direction;
**interaction** (named) if the full-factorial main effect's 90% interval lies within ±0.15 and the aliased two-factor
interaction's 95% interval excludes zero; otherwise **not determined**. The full-factorial readings (the same rule as
6.3, Holm over the same nine tests on all eight cells) are **exploratory (pre-specified follow-up)**: the decision to
expand depends on stage 1, so stage 2 is not a fresh confirmatory test.

### 6.5 Precision and power (simulation before data)

`scripts/research/fm_power_sim.py` draws item-level goal effects from X2's own per-item yes/no effects on these items
(Qwen3-8B and OLMo-2-7B-Instruct, standardized, each item's world kept), builds the four screening cells with an
unknown cross-cell item correlation $\rho$ (0.5, 0.8, 0.95), plants factor effects on the standardized scale, and
applies FM's estimator, bootstrap, Holm family and reading rule (300 replications, 1,000 draws each). Results
(`FM_power_sim.json`) are summarized in section 13.

## 7. Outcome-to-interpretation table (primary, stage 1)

Each screening reading is the effect of the factor or of its aliased interaction (A or −BC, B or −AC, C or −AB); the
attribution after stage 2 says which.

| Factor | Reading | Interpretation |
|---|---|---|
| A, plain text vs chat | lowers | The template carries part of the effect (explanation 2); part of the X2 against X2-D1 difference is the template. |
| A | raises | The template damps the effect; it does not produce it. |
| A | no material effect | The template is not a moderator at this resolution; the X2-D1 difference must come from the instruction and examples or the readout. |
| B, chrome vs none | lowers | Native game-log framing makes the prediction less goal-driven (explanation 3). |
| B | raises | The chrome enlarges the effect; explanation 3 is contradicted. |
| B | no material effect | Banner and blank lines do not explain the transcript-format differences. |
| C, task line last vs first | raises | Proximity of the goal to the question enlarges the effect (explanation 4). |
| C | lowers | The goal framing the history from the start enlarges the effect (explanation 5). |
| C | no material effect | Position is not a moderator at this resolution; neither 4 nor 5 is supported. |
| any | small change (below margin, or within margin) | Detectable but smaller than 0.15 standardized units: not a material moderator. |
| any | model-dependent | The factor moves the effect in opposite directions in different models; no general statement. |
| any | not determined | The data do not decide. |
| all three | no material effect | Explanation 1 (format invariance) holds for these three factors on these items and models. |
| any, with the scale flag | raises or lowers, scale-dependent | The standardized effect moves but a model's raw scale moves the other way: report as scale-dependent (explanation 6 in part). |
| — | claim set empty | No model is competent in all four screening cells: no confirmatory reading; the per-cell results are descriptive. |

## 8. Controls

1. **Competence gate** per model and cell (6.2), with the 0.75 sensitivity.
2. **Cue-only control** (`cue.py`, after C5): C5's four cues and a logistic regression, out of fold by world, for X2's
   twins and for the blocked-move twins against the mention-matched failures, plus two single cues (the last action is
   a move; the last observation is a room description). The pre-specified expectation: about 1.0 for X2's twins (C5)
   and 0.5 for the blocked-move twins, whose four cues are identical to the failure's by construction. The last
   observation being a room description separates the blocked population perfectly; it is the state evidence (whether
   the move succeeded), and the report says so. The cues are format-invariant (section 3.4), so the control is computed
   once.
3. **Information check** (3.4) and the **X2 identity check**: X2's cell must reproduce X2's stored yes/no scores on the
   same items (gated within 0.05 nats at the smoke on an L40S; reported in full by the analysis).
4. **Scoring checks**: the three lines' prompts differ only in their task lines, for every item and cell (checked while
   scoring); "Yes"/"No" are single tokens equal to the template's rendering (chat cells, first ten items per cell);
   " Yes"/" No" are one token each in context after every plain prompt; no special token inside a plain text.
5. **Negative control on the goal**: the neutral line ("explore the house") is scored in every cell; the gate reads
   competence under it, so no goal content enters the gate.
6. **Leakage**: no example is a goal-object success or the primary failure type (X2's rule); the examples are the same
   in every cell, rendered in its format.

## 9. Exploratory analyses (all labelled exploratory)

- Per-model contrasts for every complete model, including models outside the claim set (descriptive).
- Co-reported scales for every contrast: nats, probability shift, sign-change rate and its two directions.
- C2 on the blocked-move twins: per-cell readings (X1's rule: discrimination cost, favours successes, no cost at this
  resolution, not determined, at AUC ceiling) and factor contrasts on $\Delta$AUC (margin 0.03, unadjusted), for models
  whose blocked twins pass the gate in every cell. C2 on X2's twins is descriptive (cue-confounded).
- Competence as an outcome: factor contrasts on the neutral-line AUC (both populations), and the correlation over the
  design's cells between a model's AUC and its C1.
- Qwen's empty think block: S1 minus Q1 on every scale, and Q1's gate.
- Stage 2 only: the three two-factor interactions, unadjusted.
- The 0.75 gate sensitivity.

## 10. Cost, cap, gates, stopping and retry

**Measured rate.** X2's TextWorld chat run on an L40S: 645.9 s for 7,296 records of which half were two-candidate
records (two forward passes) and half yes/no records (one), about 0.059 s per forward pass at these prompt lengths
(`timing.jsonl`, X2 job 7658558); model load and checks 47 s. One FM cell for one model is 993 items × 3 lines =
2,979 forward passes, about 2.9 min.

**Jobs and time limits** (the ledger reservation is the sum of the GPU limits; `design.JOBS`):

| Job | What | Expected (L40S) | Limit |
|---|---|---|---|
| smoke | every cell of both stages on 5 pairs, four models, then the gate | about 6 min | 15 min |
| main1 | stage 1, Qwen3-8B (5 cells) and OLMo (4) | about 29 min | 40 min |
| main2 | stage 1, Llama and Mistral (4 cells each) | about 26 min | 35 min |
| expand | stage 2, four models, 4 cells each (only if the rule passes) | about 51 min | 70 min |
| analyse1, analyse2 | CPU (ice-cpu) | minutes | 60 min each |

Worst case 160 GPU-minutes = 2.67 GPU-h, under the 3 GPU-h cap; expected about 1.9 GPU-h with expansion, 1.0 without.
L40S only: every limit is sized from L40S rates, the X2 identity check is exact only on X2's GPU type, and a model's two
stages must share one GPU type (the scorer refuses to resume on another).

**Smoke gate** (`gate.py`; written by the smoke job, which exits non-zero on failure so no dependent job starts):
every model's smoke run is at the freeze tag's commit, with the items' and design's SHA-256, a clean tree and an
L40S; every unit of every cell is scored and finite; the tokenization record is ok; X2's cell reproduces X2's stored
scores within 0.05 nats; and each later job's projected time (from the smoke's seconds per unit and load times) is at
most 85% of its limit. No aligned-minus-swapped difference is computed by the gate.

**Chain.** smoke → (afterok) main1, main2 → (afterok both) analyse1 → (afterok) expand → (afterok) analyse2. The stage-1
and stage-2 GPU jobs also check `gates/gate.json` themselves (pass, items SHA-256, the tag's commit) and exit without
work otherwise; the expansion job also checks `analysis/expand.json`. If the expansion rule does not pass, analyse1
cancels the expansion and analyse2 jobs (ids in `analysis/chain.json`), copies the stage-1 report to `report.md`, and
the coordinator releases the expansion's ledger reservation (70 min).

**Stopping.** A failed smoke gate stops the chain and is never bypassed. If any stage-1 (or stage-2) unit is missing at
the analysis, the analysis writes `analysis/STOPPED_incomplete.md` and stops; nothing is decided on incomplete data.

**Retry.** No automatic resubmission. Scoring saves every unit as it finishes and resumes. For an infrastructure
failure (node failure, preemption) the coordinator may resubmit the failed GPU job once with the same variables and a
limit within the remaining ledger reservation (20 GPU-min of headroom below the cap); the analysis job is then
resubmitted after it. A scientific gate failure is never retried.

**Outputs.** `/storage/ice1/2/1/gmat3/research/FM/`: `items/`, `smoke/`, `runs/<model>/` (scores, run metadata with
commit, model revision, items and design SHA-256, GPU, package versions; timing; tokenization records), `gates/`,
`logs/`, `analysis/` (metrics per stage, `expand.json`, `report.md`, `SHA256SUMS`). Expected scratch use: under 100 MB.

## 11. Reporting

`report.py` writes the report automatically from the metrics: who was read, the screening readings with their aliases,
the pre-specified interpretation sentence for each reading (the table of section 7 is in `report.py` verbatim in
substance), per-model values beside every pooled one, co-reported scales, C1 in every cell, C2 with the cue-only
control, the exploratory analyses, the identity check and the limits. Null and contradictory readings are reported as
they fall.

## 12. Not run (costed milestones)

- Room verbosity (full sentences against terse one-line rooms), numbered turns, a repeated task line: implemented and
  information-checked in `render.py`/`parse.py`; one cell for four models is about 12 GPU-min on an L40S; a
  three-factor screening of them would cost about the same as FM's stage 1 (about 1 GPU-h worst case).
- An ALFWorld-native phrasing and an ALFWorld item set: needs new rendering rules and a check; not designed.
- The readout factor (yes/no against the next-observation score) and the instruction-and-examples factor, the other
  components of the X2-D1 contrast: not format-only manipulations; a separate design.

## 13. Records before freezing

### 13.1 Simulation (section 6.5; `FM_power_sim.json`, 300 replications, 1,000 bootstrap draws each)

The precision depends mostly on how strongly an item's goal effect is correlated across cells ($\rho$), which is not
known before data. With two models in the claim set, the half-width of the pooled 95% interval of a screening contrast
is about 0.08 ($\rho = 0.5$), 0.05 ($\rho = 0.8$) and 0.03 ($\rho = 0.95$) standardized units; with one model, about
0.11, 0.075 and 0.04.

- **No factor moves C1.** Two models: "no material effect" in 77% (ρ 0.5), 98-99% (ρ 0.8) and 98-99% (ρ 0.95) of
  replications, "not determined" in most of the rest; a false "raises" or "lowers" in at most 1%. One model at ρ 0.5:
  mostly "not determined" (about 88%), so a null with a one-model claim set and weakly correlated cells will often not
  be decided.
- **A factor moves C1 by 0.30.** "Lowers" in 99-100% of replications in every setting.
- **By 0.20.** Two models: 87% (ρ 0.5), 96% (0.8), 100% (0.95); one model: 78%, 90%, 100%. The rest is mostly "small
  fall (below margin)".
- **By 0.15, exactly the margin.** About half "raises", half "small rise (below margin)", as a margin rule should.
- **Opposite effects of ±0.30 in two models.** "Model-dependent" in 100%; the pooled mean (zero) is never read as
  "no material effect".

The simulation adds planted effects to cells that otherwise share their item distribution; real cells can differ in
other ways (scale, skew), which the bootstrap carries but the simulation does not.

## 14. Deviation log

Starts at the freeze. Append-only, dated, written before the affected results are read.
