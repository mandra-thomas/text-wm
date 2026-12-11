# FM: does the way a history is rendered move the task-line object effect? (design, 2026-12-11)

**Status: frozen** at the tag `research-FM-design-frozen-2026-12-11`. Design of study FM (within-environment observation-format manipulations), written before any FM score.
Branch `research/FM-format`, based on `research/X2-D1-tx` (which carries X2's TextWorld items, chat scorer and the
raw-transcript arm). Compute cap: 3 GPU-h, hard (shared ledger, addendum 2 of 2026-12-11; the cap was cut from 6 GPU-h
before this design was frozen, and the design was reduced to a screening stage with a pre-specified expansion rule).
Nice 900. Scratch cap 2 GB.

**Labels.** The three screening main effects on C1 (section 6.3) are **confirmatory (pre-specified primary)**. The
full-factorial follow-up after expansion and everything else is **exploratory**. Every primary contrast is reported
with its estimate, interval and reading, whatever the reading.

**Code.** `wf/research/fm/` (`render.py`, `parse.py`, `design.py`, `items.py`, `score.py`, `gate.py`, `analysis.py`,
`cue.py`, `report.py`, `complete.py`, `frozen.json`), `scripts/research/` (`fm_power_sim.py`, `fm_info_check.py`,
`fm_token_check.py`; outputs `notes/research/FM_power_sim.json`, `FM_info_check.json`, `FM_check_tokens.json`),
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
   and C, on the standardized scale.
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

**What these predictions cannot separate** (methodological review, findings 3, 4, 7, 12; written before any score).

- **C and the examples.** All three examples have zero turns, so their task line always stands right before the action,
  at both levels of C. With the task line last, the query copies the examples' layout, and two of the three examples
  are failures on the object the task line names. So "C lowers" fits explanation 5 and also copying from the examples.
  Qwen's example-free pair (section 3.2) is the only check.
- **C and the evidence.** With the task line last, a line stands between the last observation, which is the state
  evidence, and the action. So "C raises" fits explanation 4 and also weaker use of the evidence.
- **A is a bundle.** It changes the role markers, the answer tokens ("Yes" against " Yes"), where Mistral's template
  puts the system text (in the last user turn; at the top in plain text), the date header Llama's template adds and,
  for Qwen, the empty think block. Section 3.2's block-free cells take the block out for Qwen.
- **B and salience.** Blank lines also make the task line its own paragraph, which may raise its salience, against
  explanation 3's prediction.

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

**Qwen3-8B only, stage 1, exploratory:**

- **Q1 and Q4**: S1 and S4 without the empty think block, rendered with Qwen's thinking-on template as in the project's
  earlier no-block rescore (CE-2). Pre-specified sensitivity: A for Qwen with both chat cells block-free, that is the
  mean of S2 and S3 minus the mean of Q1 and Q4. Qwen may prefer to open a think block there, so the answer mass is
  reported beside it.
- **Z1, Z2 and Z3**: X2's chat format without the three examples, task line first (Z1) and last (Z2); and with them,
  task line last (Z3, the same prompts as F3, scored at stage 1 for this comparison). The pre-specified quantity is
  (Z3 − S1) − (Z2 − Z1), with its interval: how much the examples change the effect of the task line's position. Off zero,
  the examples contribute, as copying from them would; otherwise not determined.

**Stage 2, expansion** (only if the rule of section 6.4 passes; Qwen3-8B and OLMo only, section 5): the fold-over half,
$I = +ABC$; in the rule's "chat" mode only F2 and F3:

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

Every rendering must carry the same history lines, recoverable from the prompt. `parse.py` is a reader written without
importing the renderer: from the query text it finds the history, detects the banner and the task line's position, and
rewrites the history as X2's canonical text. The check, for every item, line and cell, is that this text equals the
item's history with that line, that X2's text-only state reader (`facts.history_facts`) returns the same state from
both, and that the detected banner and position match the cell. It passes for all 993 items, three lines and every cell
(2,979 prompts per cell; `FM_info_check.json`, from `scripts/research/fm_info_check.py`); a test checks that a deleted
fact is detected. The same script checks that X2's cell gives X2's messages byte for byte (2,979 of 2,979). What it does
not show: it is a round trip over the query's history, so it says nothing about the examples, or about how a change of
position (C) changes what a reader attends to.

## 4. Items

**Source.** X2's TextWorld item file (SHA-256 3c93954c…, 331 pairs in 163 worlds; `x2_design.md`): for each pair, a
**success twin** (the history plus a repair, after which `take X from H` succeeds) and a **mention-matched failure**
(the twin's history plus one move out of H's room, after which the same action fails, with X and H named in the
history). Copied unchanged with their item hashes. X2's original failures and completing items are not scored.

**New: the blocked-move twin** (`items.py`). C5 (`c5_cue_baseline.md` on `research/X-items`) showed that in X2's
TextWorld pairs a cue-only rule separates twins from mention-matched failures perfectly (out-of-fold AUC 1.000): the
twin's last observation names the object; the failure names it one step earlier. So discrimination between those two
cannot be attributed to reading the state. FM therefore builds, for every pair, a twin that matches the
mention-matched failure on C5's four cues: X2's twin history followed by one move in a direction with no exit ("go north" or
"go south", seeded per pair; X2's worlds are east-west chains). The engine replies "You can't go that way." and the
agent stays, so the same action still succeeds. The blocked-move twin and the mention-matched failure then have the
same length, the same last verb, the same number of mentions of X and the same distance since the last mention;
they differ in whether the move succeeded, and in the wording that goes with it (below). Each is built by replay on X2's
compiled worlds with TextWorld 1.8.0 (X2's builder version) and must pass: the extra move is blocked and the room is
unchanged; the action's engine reply equals the twin's; X2's text checker proves success; the history stays
goal-agnostic and the swapped object's mention status is unchanged; X2's second checker (engine admissible commands,
rendered exits and receptacles) accepts it; C5's four cues equal the failure's. A pair whose blocked twin fails is
kept for C1 and the gate and dropped from C2, and is counted. Build record: `FM_items_report.json`; the item file's
SHA-256 is in `wf/research/fm/frozen.json`, which every job reads (section 13.2).

**What the blocked-move twin is and is not** (review finding 7). C5's four cues describe the goal object only, and they
are equal by construction, so their AUC of 0.5 is not a test. Other surface cues are not balanced: "north" or "south",
"can't go that way" and a last observation that is not a room each identify the blocked twin perfectly, because they
are, or are tied to, the evidence that the move failed. So the shared rule that a cue must not give the answer away is
**not** met, and C2 is reported only as a test of reading whether the last move succeeded, never as cue-free state
reading. In addition the failure's last observation names the swapped object in 105 of the 331 pairs, which the twin's
never does and which bears on the swapped line's AUC; **C2 is therefore read on the other 226 pairs** (every blocked pair
as sensitivity).

**Populations.** C1 is read on the 331 mention-matched failures. The competence gate uses X2's twins against the
mention-matched failures (X2's gate). C2 is read on the blocked-move twins against the mention-matched failures; C2 on
X2's twins is descriptive only.

## 5. Models

X2's four, fixed before data and not chosen by any earlier effect: Qwen3-8B (thinking off, the template's empty think
block), Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and OLMo-2-1124-7B-Instruct, at X1's revisions (the same
snapshots X2 scored).

**At most two models can enter the confirmatory reading, and this is known now.** S1 is X2's own cell. In X2's
TextWorld run Llama answered "Yes" to 99.7% of the failures and Mistral to all of them, so both fail X2's gate in S1
whatever FM finds; they are scored in stage 1 for the exploratory question of whether a format restores their
competence, and not in stage 2, whose purpose is to de-alias the confirmatory readings. The claim set is therefore at
most Qwen3-8B and OLMo-2. OLMo is close to the edge: in X2's cell it answers "Yes" to 5.4% of failures and 23.6% of
twins, and a constant shift of its log-odds by about −0.5 or +2 nats, which leaves its AUC unchanged, would fail the
gate. **A one-model claim set is likely, and with one model a true null is expected to read "not determined"** unless
an item's effect is strongly correlated across formats (section 13.1). The margin will not be widened after data.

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
AUC 0.75; with AUC and answer mass only, for Qwen and OLMo, so that a calibration offset is not reported as lost
competence (Llama and Mistral would pass that one while answering "Yes" to every failure); and with the same gate also
required of the blocked-move twins, which are confounded by other cues, not fewer. The report names the criterion that failed in each cell. C2 is read
for a model only if its blocked-move twins pass the same rule in every cell of the design. Passing the gate means that
the model separates X2's twins from the failures; surface cues alone do so too (section 8), so the gate is kept for
comparability with X2 and is not called state tracking.

### 6.3 Factor contrasts, the primary family and the reading rule

For a factor $F$ with cell codes $x_{cF} \in \{-1, +1\}$ over the stage's $K$ cells (4 or 8), the contrast for model
$m$ is

$$\Delta_{mF} = \frac{2}{K}\sum_{c} x_{cF}\, d_{mc},$$

the mean over cells at the high level minus the mean at the low level. The pooled contrast is the unweighted mean over
the claim set, $\Delta_F = \frac{1}{|M|}\sum_{m \in M} \Delta_{mF}$. Intervals come from one bootstrap over worlds
(2,000 draws, seed 20261211), drawn once and applied to every model, cell and contrast, so pooled and per-model
intervals share draws.

**Primary family (confirmatory), stage 1:** the three screening contrasts $\Delta_A, \Delta_B, \Delta_C$ on C1's
standardized scale, each with a two-sided test against zero and an equivalence test against the margin
$\delta = 0.15$ (the larger of two one-sided tests); bootstrap p-values are $(k+1)/(B+1)$, and Holm runs over the six at
0.05. The margin is C's "the same" margin on the standardized scale (about an eighth of X2's C1 of 1.25).

Reading of each contrast (the Holm-adjusted p-values are used):

- **raises** or **lowers**: the 95% interval excludes zero, the difference test's p is below 0.05, and the estimate is at
  least 0.15 in size. This says that there is a difference and that its estimate reaches the margin, not that the true
  difference is shown to exceed the margin.
- **rise (or fall) within margin**: as above with a smaller estimate, and the equivalence test passes.
- **rise (or fall), size not determined**: as above with a smaller estimate, and the equivalence test does not pass.
- **no material effect**: no difference is shown by the rule above, the 90% interval lies within the margin and the
  equivalence p is below 0.05.
- **not determined**: otherwise. Absence of significance is never read as equivalence.

**Per model.** Every reading is reported beside each claim-set model's contrast and unadjusted label. If one model's 95%
interval lies above zero and another's below, the reading is replaced by **model-dependent (opposite per-model
effects)**. If it reads raises or lowers while some claim-set model's own interval includes zero, it carries the flag
**driven by** the models whose interval does not. If it does not read raises or lowers but some claim-set model's own
contrast is at least 0.15 in size with its 95% interval off zero, it carries the flag **hides a model's effect**. With one model in the claim set the reading is that model's. Every
interval is over worlds for fixed models. Nats are reported per model only (Qwen's are about 45 times OLMo's).

**Scale flags**, per claim-set model. A raises or lowers reading is flagged **scale-dependent** if the model's nats or
probability-shift contrast excludes zero in the other direction, and **standardized only** if neither raw scale excludes
zero in the same direction. A null reading is flagged **scale only**, with the size, if a raw scale's contrast
excludes zero (explanation 6; for A, the probability shift only). Because scoring is deterministic, the standard deviation in $d_{mc}$ is heterogeneity between items, so a
change in $d_{mc}$ can come from the spread; the contrasts of the log of the mean and of the log of the spread are reported
beside it. Across A, nats compare different answer tokens and carry little weight.

### 6.4 The expansion rule and the attribution rule (pre-specified, machine-checked)

**Expansion.** After stage 1, `analysis.expansion_decision` writes `analysis/expand.json`:

- **mode full** (F1 to F4): the stage-1 claim set is not empty and at least one factor's screening reading is not a null
  reading (null readings: no material effect; a rise or fall within the margin) or hides a model's effect;
- **mode chat** (F2 and F3): the claim set is empty, but Qwen or OLMo passes the gate in both chat screening cells (S1 and
  S4). With S1 and S4, the two cells complete the B by C factorial within the chat template, so a failure of the plain
  cells does not also lose B and C. Those readings are exploratory;
- otherwise no expansion.

If every factor already reads null there is little for the fold-over to add, though an interaction could in principle
mask a main effect, and the report says that the screening is aliased. The expansion fits within FM's cap and chains
automatically; it needs no pool compute.

**Attribution after a full expansion** (exploratory), for each factor whose screening reading is raises, lowers or
model-dependent. The report gives the full-factorial main effect and the aliased interaction side by side, with
intervals. Call an effect clear if its estimate is at least 0.15 in size with its 95% interval off zero, and inside if
its 90% interval lies within the margin. The main effect must have the screening contrast's sign, and the interaction
the opposite sign, since the screening contrast is the main effect minus the interaction.

- **main effect**: the main effect is clear and the interaction inside.
- **interaction**: the interaction is clear and the main effect inside.
- **both**: both are clear.
- **not determined**: anything else, or a stage-2 claim set that differs from stage 1's.

A model-dependent reading is attributed per model. The full-factorial readings (the rule of 6.3 on all eight cells) are
**exploratory (pre-specified follow-up)**: whether stage 2 runs depends on stage 1.

### 6.5 Precision and power (simulation before data)

`scripts/research/fm_power_sim.py` draws item-level goal effects from X2's own per-item yes/no effects on these items
(Qwen3-8B and OLMo-2, standardized, each item's world kept), builds the four screening cells with an unknown cross-cell
item correlation $\rho$ (0, 0.25, 0.5, 0.8, 0.95), adds cell-specific noise of which 30% of the variance is shared by a
world's items, plants factor effects on the standardized scale, and applies FM's estimator, bootstrap, Holm family and
reading rule (300 replications, 1,000 draws each). Results: section 13.1.

## 7. Outcome-to-interpretation table (primary, stage 1)

Each screening reading is the effect of the factor or of its aliased interaction (A or −BC, B or −AC, C or −AB); the
attribution after stage 2 says which.

| Factor | Reading | Interpretation |
|---|---|---|
| A, plain text vs chat | lowers | Smaller in plain text, with this readout, instruction and examples: the direction of X2-D1's difference. It does not show that the template explains X2-D1, which also changed those three. Consistent with explanation 2. |
| A | raises | Larger in plain text; against explanation 2. |
| A | no material effect | No difference beyond the margin under this readout, instruction and examples. Says nothing about what explains X2-D1. |
| B, chrome vs none | lowers | The direction explanation 3 predicts. |
| B | raises | Against explanation 3; greater salience of a task line set apart by blank lines is one account. |
| B | no material effect | No difference beyond the margin. |
| C, task line last vs first | raises | Consistent with explanation 4 and with weaker use of the evidence; not separated. |
| C | lowers | Consistent with explanation 5 and with copying from the examples; not separated, except by Qwen's example-free pair. |
| C | no material effect | No difference beyond the margin between the two positions. |
| any | within margin | Detectable but not material. |
| any | size not determined | There is a change; whether it reaches the margin is not known. |
| any | model-dependent | Opposite directions in the two models; no general statement. |
| any | not determined | Neither a difference nor its absence is shown. |
| all three | null | Each contrast is within the margin on the standardized scale; two formats that differ in several factors can still differ by more. |
| any | with a scale flag | Reported as scale-dependent, standardized only or scale only (section 6.3). |
| none | claim set empty | No confirmatory reading; section 3 of the report names the criterion that failed. |

## 8. Controls

1. **Competence gate** per model and cell (6.2), with the 0.75 sensitivity.
2. **Cue-only control** (`cue.py`, after C5; computed on the built items before any score, `FM_cue_control.json`). C5's
   four cues separate X2's twins from the failures perfectly (out-of-fold AUC 1.00), so the gate and C2 on X2's twins
   cannot be attributed to reading the state. On the blocked-move twins the four cues give 0.50 by construction, but a
   last observation that is a room, "can't", and a move north or south separate them perfectly (section 4). FM therefore
   has no discrimination population that is free of cues; C2 is exploratory and worded accordingly, and the confirmatory
   family contains no discrimination test.
3. **Information check** (3.4) and the **X2 identity check**: X2's cell must reproduce X2's stored yes/no scores on the
   same items (gated within 0.25 nats at the smoke, see section 10; reported in full by the analysis).
4. **Scoring checks**: the three lines' prompts differ only in their task lines, for every item and cell (checked while
   scoring); "Yes"/"No" are single tokens equal to the template's rendering (chat cells, first ten items per cell; in the
   block-free cells the reply must be exactly the empty think block and then the answer);
   " Yes"/" No" are one token each in context after every plain prompt; no special token inside a plain text.
5. **Negative control on the goal**: the neutral line ("explore the house") is scored in every cell; the gate reads
   competence under it, so no goal content enters the gate.
6. **Leakage**: no example is a goal-object success or the primary failure type (X2's rule); the examples are the same
   in every cell, rendered in its format.

## 9. Exploratory analyses (all labelled exploratory)

- Per-model contrasts for every complete model, including models outside the claim set (descriptive).
- Co-reported scales for every contrast: nats, probability shift, sign-change rate and its two directions.
- C2 on the blocked-move twins: per-cell readings (X1's rule, worded as harder, easier or no change in
  telling a failed last move from a successful one under the aligned line) and factor contrasts on $\Delta$AUC (margin 0.03,
  unadjusted), for models whose blocked twins pass the gate in every cell. C2 on X2's twins is descriptive.
- Competence as an outcome: factor contrasts on the neutral-line AUC, both populations.
- Qwen: the think block (S1 minus Q1, S4 minus Q4), A with block-free chat cells, and the
  examples' part in the task-line position, (Z3 − S1) − (Z2 − Z1).
- Stage 2 only: the three two-factor interactions, unadjusted, and B, C and their interaction within the chat template.
- The sensitivity claim sets of section 6.2.

## 10. Cost, cap, gates, stopping and retry

**Measured rate.** X2's TextWorld chat run on an L40S: 645.9 s for 7,296 records of which half were two-candidate
records (two forward passes) and half yes/no records (one), about 0.059 s per forward pass at these prompt lengths
(`timing.jsonl`, X2 job 7658558); model load and checks 47 s. One FM cell for one model is 993 items × 3 lines =
2,979 forward passes, about 2.9 min.

**Jobs and time limits** (the ledger reservation is the sum of the GPU limits; `design.JOBS`):

| Job | What | Expected (L40S) | Limit |
|---|---|---|---|
| smoke (GPU) | every cell of both stages on 5 pairs, four models | 6 to 8 min | 15 min |
| gate (CPU) | the smoke gate; submits main and analyse1 | minutes, plus any wait for a free slot | 7.5 h |
| main (GPU) | stage 1: OLMo (4 cells), Qwen (9), Llama (4), Mistral (4) | about 68 min | 93 min |
| analyse1 (CPU) | stage-1 analysis, expansion rule; submits expand and analyse2 | minutes, plus any wait | 7.5 h |
| expand (GPU) | stage 2: Qwen and OLMo, 4 cells each (only if the rule passes) | about 27 min | 40 min |
| analyse2 (CPU) | stage-2 analysis and the final report | minutes | 60 min |

Worst case 148 GPU-minutes = 2.47 GPU-h, under the 3 GPU-h cap; the 32 minutes left are headroom for one resubmission.
Expected about 1.7 GPU-h with expansion, 1.3 without. L40S only: every limit is sized from L40S rates, X2 scored on it,
and a model's two stages must share one GPU type.

**Smoke gate** (`gate.py`, run by the gate job, which submits nothing further unless it passes):
every model's smoke run is at the freeze tag's commit, with the items' and design's SHA-256, a clean tree and an
L40S; every unit of every cell is scored and finite; the tokenization record is ok; X2's cell reproduces X2's stored
scores on all 30 X2 units per model within 0.25 nats (one bfloat16 step, 0.125, on each answer logit, since equality
across hosts is not guaranteed) and within 0.10 nats on average; and each later job's projected time (the smoke's seconds per unit, after one untimed
pass, and load times) is at most 85% of its limit. No aligned-minus-swapped difference is computed. The median answer
mass per cell is recorded and triggers nothing.

**Chain.** The cluster caps submitted jobs per user across all studies, so at most three FM jobs exist at a time and each
CPU job submits the next stage itself (`pace/fm_lib.sh`):

1. `pace/fm_submit.sh`, on the login node, submits smoke and gate (gate runs afterany smoke).
2. gate, if it passes, submits main and analyse1 (afterany main). If it fails it writes `analysis/STOPPED_gate.md`.
3. analyse1, if the expansion rule passes, submits expand and analyse2 (afterany expand). If the rule says no, the
   stage-1 report stands as `report.md`, nothing more is submitted, and the coordinator releases the expansion's
   reservation (40 min).

While the cap is full a submission is retried every 5 minutes, for 6 hours over a CPU job's two submissions, every
attempt logged in `chain/submit.log`; then it writes `analysis/SUBMIT_FAILED.md` and the job fails. No job is submitted
twice. Before each attempt the job's state is looked up by its marker, `chain/<name>-<commit>.jobid`, and by its
name, which carries the freeze commit, in squeue and sacct. Pending, running or completed: adopted. Cancelled before it started: does
not count, and it is submitted. Anything else (failed, timed out, node failure, cancelled while running): the chain stops
with `SUBMIT_FAILED.md`, since retries are manual. If squeue or sacct cannot answer, nothing is submitted. The GPU
jobs also check `gates/gate.json` themselves (pass, items SHA-256, the tag's commit) and do no work otherwise; the
expansion job also checks `analysis/expand.json` and takes its mode from it. Every job runs exactly at the freeze tag's
commit; the ICE checkout is not moved during the chain.

**Stopping.** A failed smoke gate stops the chain and is never bypassed. An analysis needs its stage's factorial cells
for Qwen and OLMo, the only models that can enter the reading. If one of those units is missing it writes
`analysis/STOPPED_incomplete.md`, with the missing counts and the gate's outcome and no effect, and exits with an error.
Missing units of Llama, Mistral or Qwen's exploratory cells do not stop it: they are listed in
`analysis/missing_units.json` and those cells are reported as incomplete. (Added after the confirming implementation
check, before any score: otherwise a timeout in Llama's or Mistral's cells, which cannot change the reading, would destroy it.)

**Retry.** No automatic resubmission. Scoring saves every unit and resumes. A scientific gate failure is never retried.
For an infrastructure failure only, the coordinator may resubmit the failed GPU job once, with a limit within the
headroom (32 minutes, or what the failed job left unused), and the CPU job after it, from the ICE checkout:

    G="-A coc -q coc-ice -p ice-gpu --nice=900"; C="-A coc -q coc-ice -p ice-cpu --nice=900 -t 7:30:00"
    M=$(FM_STAGE=1 FM_MODELS=<models still incomplete> sbatch --parsable --export=ALL $G -t <limit> pace/fm_gpu.sbatch)
    FM_STAGE=1 sbatch --export=ALL $C --dependency=afterany:$M pace/fm_cpu.sbatch

For the expansion, the same with FM_STAGE=2. The CPU job then carries the chain on by itself. For the smoke, FM_STAGE=smoke with all four models and
`-t 0:15:00`, then the CPU job with FM_STAGE=gate. If SUBMIT_FAILED says that a job was not submitted, only the CPU job
that wrote it is resubmitted (FM_STAGE=gate or 1); if it says that a job failed, the commands above apply. A re-tag after a
failed smoke needs `smoke/` and `gates/` set aside first.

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

- An example-free screening for OLMo, and examples with turns: would separate C from example copying.
- Room verbosity (full sentences against terse one-line rooms), numbered turns, a repeated task line: implemented and
  information-checked in `render.py`/`parse.py`; one cell for four models is about 12 GPU-min on an L40S; a
  three-factor screening of them would cost about the same as FM's stage 1 (about 1 GPU-h worst case).
- An ALFWorld-native phrasing and an ALFWorld item set: needs new rendering rules and a check; not designed.
- The readout factor (yes/no against the next-observation score) and the instruction-and-examples factor, the other
  components of the X2-D1 contrast: not format-only manipulations; a separate design.

## 13. Records before freezing

### 13.1 Simulation (section 6.5; `FM_power_sim.json`, run on ICE CPU at 87ac285, 300 replications, 1,000 draws each)

Precision depends mostly on how strongly an item's goal effect is correlated across formats, which is not known before
data. Columns are that correlation; entries are shares of replications.

| Truth and claim set | Reading | 0 | 0.25 | 0.5 | 0.8 | 0.95 |
|---|---|---|---|---|---|---|
| No factor matters, two models | no material effect | 0.12 | 0.30 | 0.62 | 0.97 | 0.98 |
| No factor matters, one model | no material effect | 0.00 | 0.00 | 0.03 | 0.70 | 0.98 |
| A lowers by 0.30, two models | lowers | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| A lowers by 0.30, one model | lowers | 0.82 | 0.88 | 0.96 | 1.00 | 1.00 |
| A lowers by 0.20, two models | lowers | 0.79 | 0.80 | 0.87 | 0.95 | 1.00 |
| A lowers by 0.20, one model | lowers | 0.37 | 0.43 | 0.67 | 0.86 | 0.99 |
| C raises by 0.15 (the margin), two models | raises | 0.49 | 0.48 | 0.49 | 0.48 | 0.56 |
| B by +0.30 and −0.30 in two models | model-dependent | 0.91 | 0.93 | 0.99 | 1.00 | 1.00 |
| Half-width of the pooled interval, two models / one | | 0.12 / 0.16 | 0.11 / 0.15 | 0.09 / 0.13 | 0.06 / 0.09 | 0.03 / 0.04 |

A factor with no effect is read as raising or lowering in at most about 2% of replications in every setting. What this
means for the confirmatory family: effects of 0.30 are detected in nearly every setting, and effects of 0.20 with two
models; **but a null is decidable only if the correlation is high**, about 0.5 or more with two models and 0.8 or more with
one, and with one model an effect of 0.20 is detected reliably only from 0.8 up. So FM can be expected to find a large
format effect and may well not be able to rule out a moderate one. The family stays confirmatory on that understanding;
the margin will not be widened. An earlier version of this table (at bd61103) used only correlations of 0.5 and above
and unclustered noise, and was too optimistic.

### 13.2 Items, information check and cue control

Items built at d007dd4 from a clean tree with TextWorld 1.8.0 (`FM_items_report.json`): all 331 pairs gave a blocked-move
twin that passes every check (160 north, 171 south; none dropped), 993 items in all. SHA-256
e669c1124908a297225c6b7b50e7ec2b4779901837724e1e2f503e4289d90e71, pinned in `wf/research/fm/frozen.json`. The information
check passes for every item, line and cell (`FM_info_check.json`); the cue control is in `FM_cue_control.json`.

### 13.3 Independent reviews and responses

Two reviews of bd61103, verbatim: `review_FM_method_2026-12-11.md` and `review_FM_implementation_2026-12-11.md`. No FM score
existed. Methodological findings:

| Finding | Response |
|---|---|
| 1 claim set nearly fixed; one failed plain cell loses everything | Accepted. Section 5 says at most two models; the chat-only expansion mode keeps B and C readable; failed criteria reported; AUC-and-mass sensitivity set. The smoke's answer mass is recorded and triggers nothing: the gate already handles it. |
| 2 correlation floor, one-model null | Accepted. Correlations 0 and 0.25 and world-clustered noise added (13.1); the one-model expectation is in section 5. Unequal spreads were not added: the standardized scale is unchanged by rescaling a cell, and a spread change that alters it is itself an effect on that scale (section 6.3 reports it). |
| 3 C and the examples | Accepted. Stated in sections 2 and 7; Qwen's example-free pair Z1, Z2 added. |
| 4 A and the think block | Accepted. Q4 added; block-free A pre-specified as a sensitivity; A's bundle listed. |
| 5 attribution | Accepted. New rule with both, opposite sign, claim-set check, per model. |
| 6 items not pinned | Accepted. `frozen.json`; section 13.2. |
| 7 blocked twin not cue-matched | Accepted. Cues added; C2 on the 226 pairs; wording of C2 restricted. |
| 8 "competent" over-claims | Accepted. Reworded; blocked-gate sensitivity set. |
| 9 standardized contrast mixes mean and spread | Accepted. Log-mean and log-spread contrasts; two new flags. |
| 10 one-model effects hidden | Accepted. "Driven by" flag; one-model wording. |
| 11, 12 labels and sentences over-claim | Accepted. Labels renamed; interpretation sentences rewritten. |
| 13 information check | Accepted. Script and record committed; described as a recoverable round trip. |
| 14 expand in every case | Not adopted: the owner asked for a rule that can save compute. The "cancel almost exactly" argument is withdrawn. |
| 15 tests and p-values | Accepted. Two-sided plus equivalence, Holm over six, (k+1)/(B+1). |
| 16, 17, 18 | Accepted (answer mass reported; correlation dropped; L40S only). |

Implementation findings:

| Finding | Response |
|---|---|
| 1 Qwen's block-free cell fails the tokenization gate | Fixed: the reply must be exactly the empty block and then the answer; test; dry run on ICE (13.4). |
| 2 projection margin | Fixed: untimed first pass, no second encoding, load floor 60 s, new limits (expansion smaller). |
| 3 dependents queued forever | Fixed: no job waits on a condition that can fail (the chain of section 10). |
| 4 no note if a main job fails | Fixed: analyses run afterany; the note has counts only, so a later complete analysis is not preceded by a partial reading. |
| 5 freeze guard against resume | Fixed: every GPU job runs at the tag's commit exactly. |
| 6 silent cancel failure | Fixed: stage 2 checks `expand.json` first; the submission markers are written job by job. |
| 7 attribution | Fixed (methodological 5). |
| 8 identity tolerance | 0.25 nats, stated with its reason; every expected unit must be compared. |
| 9 dry run not recorded | Fixed: 13.4. |
| 10 to 18 | Fixed: redundant encoding, A40, NaN, read-only X2 file, tag and clean state logged, re-tag rule, stale note, `-q coc-ice`. Stage metadata overwriting (15) left: scores carry their cell and format. |
| test gaps | Template check, gate command, completeness, empty claim set and chat mode tested; X2 identity on real items in `fm_info_check.py`. Scorer resume needs a GPU and is not unit tested; its keys are checked by the completeness step. |

Confirming checks, verbatim: `review_FM_method_confirming_2026-12-11.md` (of d431208: no blocking problem) and
`review_FM_implementation_confirming_2026-12-11.md` (of d431208 and the diff to 87ac285: both blocking findings resolved,
no new one). Responses, all before any score:

| Point | Response |
|---|---|
| Method N1 all-null sentence | Fixed in section 7 and the report. |
| Method N2 hidden one-model effect | Fixed: flagged, and counted as non-null for expansion. |
| Method N3 AUC-and-mass set | Fixed: Qwen and OLMo only. |
| Method N4 example-free pair | Fixed: Z3 scored at stage 1; the quantity is pre-specified in section 3.2. |
| Method N5, N6 | Fixed: sizes shown, nats not used for A; mean identity limit of 0.10. |
| Method on C2 labels | Fixed: X1's words "cost" and "favours" no longer used for C2 here. |
| Implementation N1 | Fixed: only S1 to S4 (and the expansion's cells) of Qwen and OLMo stop an analysis; OLMo runs first in main. |
| Implementation N2, N3 | Fixed: the submit script stops on a failed submission; the stage-2 stop note no longer says that nothing was read. |
| Implementation N4 to N7 | Fixed: chat-mode wording, design text, retry commands in section 10, missing X2 file handled. |

**The job chain** was rebuilt after these checks, because the cluster's cap leaves FM at most three submitted jobs at a
time, and checked once more (`review_FM_chain_2026-12-11.md`, of 4da3fd1). Its one blocking point was whether an ICE CPU
node can run sbatch, squeue and sacct: it can (job 7689598, all three exit 0). Fixed: retry settings no longer reach the
next jobs; one 6-hour budget per job; markers carry the commit; `gate.json` is replaced in one step; any CPU job that
ends in an error leaves `analysis/ERROR_<stage>.md`; a stale SUBMIT_FAILED note is removed. A job cancelled before it
started does not count as submitted, and a failed one stops the chain (stub tests of 18 cases). Not changed: two copies
of a submitting step run by hand at the same moment could both submit. The 44 tests pass on ICE (job 7689547).

### 13.4 Tokenizer dry run (ICE CPU, job 7688528, at 9071408)

`FM_check_tokens.json`: no problem for any model, cell, item or line. Every chat cell's "Yes" and "No" equal the
template's rendering (in Q1 and Q4, after exactly the empty think block); every plain prompt is followed by one-token
" Yes" and " No", the same ids throughout each model; the three lines' prompts differ only in their task lines. Mean
prompt lengths are 505 to 659 tokens (303 without examples). Z3 was added later and has F3's prompts.

## 14. Deviation log

Starts at the freeze. Append-only, dated, written before the affected results are read.
