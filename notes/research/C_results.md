# Workstream C results: which post-training stage changes goal dependence? (checkpoint ladder, transcript formats)

**Status: exploratory, frozen procedure, read under the C-D2 gate rule.** Design:
[C_ladder_design.md](C_ladder_design.md) (frozen at `research-C-design-frozen-2026-12-03`; deviations C-D1 and C-D2 in
section 13; C-D2 tagged `research-C-D2-2026-12-04`, commit 55815ee). Run record: [C_ladder_runs.md](C_ladder_runs.md).
Metrics: `/storage/ice1/2/1/gmat3/research/C/metrics/C_ladder_metrics_D2.json`, SHA-256
`fb2a6272de4c0178fee30ebcc6d6da2c58e7cf058b58737e20ffc03145643849` (analysis job 7550665); lineage gates
`/storage/ice1/2/1/gmat3/research/C/gates_D2/summary.json`, SHA-256
`29d48a3684c22ef007474c5d4daa1e4e5e835991a27cab1e93d489270f0bfcb0`. Integrity: no problem, no determinism problem, no
incomplete arm; the full phase ran on L40S and the floor phase on A40, each in a single environment. [Post hoc
2026-12-06: the environment record includes a `pip freeze` hash that is the SHA-256 of an empty string in every C run,
so it carries no information (shared deviation D-ENV-1, `notes/research/README.md` on `research/post-course-2026-12`,
commit ce07e56); "single environment" rests on the GPU type and the torch and transformers versions. See section 8.6.]
Every number below is read from these files. GPU use, all C jobs (from `sacct`): about 5.3 GPU-hours.

## 1. What was done, in plain words

**The question.** Released model families publish a checkpoint after each post-training stage: supervised
fine-tuning (SFT), preference optimization (DPO), and reinforcement learning with verifiable rewards (RLVR). Scoring
the same items at every stage shows at which stage goal dependence changes, if it does.

**Lineages scored.**

- **OLMo 2 1B**: base, SFT, DPO, RLVR1, Instruct (final).
- **OLMo 2 7B**: base, SFT, DPO, Instruct (RLVR, final).
- **Llama-3.1-8B with Tülu 3**: the Llama base, then Tülu SFT, DPO and RL (final).

**Formats.** The prompt is the game log itself, with no instruction, no examples and no chat template, so predicting
the next observation is plain next-token prediction, which a base model can do.

- *tx* (primary): the transcript as TextWorld prints it.
- *txs* (easier variant): the same transcript with a recap of what the history has shown (receptacle contents, open
  or closed, where the agent is, what it carries) inserted before the queried action. It is computed from the history
  alone.

**Items.** 450 failures whose failure the history already settles: 300 at later steps (108 games; the history does
not name the action's object) and 150 at step 0. There are also 292 determined successes.

**Conditions.** Only the task line changes:

- the real task (naming the action's object);
- a swapped task naming another object in the room;
- a neutral task ("explore the room");
- three sentences appended to the swapped task, each against a control sentence about an object absent from the
  room: an assertion ("There is a [object] somewhere in the room."), a denial ("There is no [object] in this room.") and
  a bare name ("The following word appears in this note: [object].").

**Readouts.** Each item and condition is scored as the log-probability of the success text minus that of "Nothing
happens." (the *full score*). The *first token* readout is the difference between the success text's first token and
"Nothing" at the reply's first position. The *continuation* readout is the rest. For checkpoint $k$ and readout $r$ on
the $n = 300$ later failures, the goal effect is

$$G^r_k = \frac{1}{n}\sum_{i=1}^{n}\left[L^r_{k,i}(\text{real}) - L^r_{k,i}(\text{swapped})\right].$$

It is reported in nats and in three scale-free forms:

- $d_z$: the mean item difference over its standard deviation;
- the net share of items moved: the share moved up minus the share moved down;
- the rank gain: the real task's rank minus the swapped task's rank among real, swapped and neutral, halved.

A positive goal effect means the real task makes the model more confident that a settled failure succeeds, which is
the direction found in every instruction-format study of the project. A negative one means the real task lowers the
probability of the exact success observation text relative to "Nothing happens." (the full score is the summed
log-probability of that exact text minus the summed log-probability of "Nothing happens."), which is not necessarily a
judgement that the action fails. [Corrected 2026-12-06 after audit: the earlier sentence read "A negative one means the
real task makes it more confident that the action fails." See section 8.1.]

**Other quantities.**

- *Discrimination*: under the neutral task, successes against later failures (mean difference in nats, and AUC).
- *Content sensitivity*: the assertion's net effect minus the denial's. A model that reads the sentences' content
  responds positively here; this is legitimate evidence use.
- *Bare-name lift*: the bare-name sentence's net effect, an illegitimate dependence.

**Reading rules** (design section 8, unchanged by C-D2). A stage difference in $d_z$ is read *higher* or *lower* only
if all of the following hold:

- its 95% interval excludes zero;
- its absolute estimate exceeds 0.15 and five numerical floors;
- its Holm-adjusted p-value (within the lineage's primary family) is below 0.05;
- nats, $d_z$, the net share moved and the rank gain agree in sign;
- the rank gain's interval excludes zero, with an absolute estimate of at least 0.05.

The other readings:

- *Scale-dependent*: the $d_z$ criteria hold but the scale-free measures disagree.
- *The same*: the 90% interval lies within ±0.15.
- *Inconclusive*: otherwise.
- The flag *nats differ (scale)* marks a "same" or "inconclusive" pair whose nats difference excludes zero.

A checkpoint's own effect is:

- *below* or *above zero* if its 95% interval excludes zero;
- *about zero* if its 90% interval lies within ±0.10;
- otherwise *not shown to be about zero*.

The numerical floor is the absolute difference between the L40S and A40 values of $d_z$.

## 2. Gate outcome, frozen rule and C-D2

**Frozen rule:** every checkpoint is *not interpretable* in both formats. In these transcripts almost every
observation starts with "You", so the first-token readout favours success on at least 99.3% of failures and fails the
non-degeneracy check everywhere.

**C-D2** (approved by the user before any goal contrast was scored): competence is judged on the full score alone
(AUC at least 0.70, not degenerate, all items scored). Every first-token reading is then descriptive, and the primary
family is the pre-specified pairs on the full score in the primary format.

| Checkpoint | tx (full-score AUC) | txs |
|---|---|---|
| OLMo 1B, all five rungs | fail (0.646–0.655) | fail (0.642–0.665) |
| OLMo 7B base / SFT / DPO / Instruct | pass (0.728 / 0.792 / 0.781 / 0.773) | pass (0.777 / 0.836 / 0.850 / 0.846) |
| Llama-3.1-8B base | pass (0.725) | pass (0.758) |
| Tülu SFT / DPO / RL | pass (0.802 / 0.857 / 0.855) | pass (0.858 / 0.881 / 0.891) |

The OLMo 1B lineage is not interpretable. OLMo 7B and Llama/Tülu are read with tx as the primary format. Every
result below is "frozen gate: not interpretable"; the readings are under C-D2.

## 3. Each checkpoint's goal effect (later failures, tx)

| Checkpoint | Full score: nats | Full: $d_z$ (95% interval) | Own reading (full) | First token $d_z$ (descriptive) | Continuation $d_z$ |
|---|---|---|---|---|---|
| OLMo 7B base | −0.142 | −0.260 (−0.423 to −0.101) | below zero | −0.061 | −0.305 |
| OLMo 7B SFT | −0.511 | −0.393 (−0.555 to −0.237) | below zero | −0.076 | −0.467 |
| OLMo 7B DPO | −1.456 | −0.575 (−0.764 to −0.401) | below zero | −0.224 | −0.586 |
| OLMo 7B Instruct | −1.573 | −0.575 (−0.765 to −0.398) | below zero | −0.223 | −0.587 |
| Llama-3.1-8B base | −0.002 | −0.004 (−0.152 to 0.146) | not shown to be about zero | +0.662 | −0.621 |
| Tülu SFT | +0.069 | +0.061 (−0.087 to 0.203) | not shown to be about zero | +0.649 | −0.390 |
| Tülu DPO | +0.405 | +0.190 (0.059 to 0.318) | above zero | +0.743 | −0.259 |
| Tülu RL | +0.589 | +0.255 (0.130 to 0.380) | above zero | +0.749 | −0.179 |

In txs (descriptive), every OLMo 7B checkpoint's full-score effect is also negative: base −0.113 ($d_z$; not shown to
be about zero), SFT −0.199, DPO −0.306, Instruct −0.316 (each below zero). Every Llama and Tülu checkpoint's effect is
near zero: −0.102, +0.010, −0.044, +0.000 (each not shown to be about zero).

**The readouts disagree in sign for the Llama lineage.** The first token moves toward success under the real task
($d_z$ +0.65 to +0.75), and the continuation moves away ($d_z$ −0.18 to −0.62). The full score is their sum, so its
sign depends on the balance. For OLMo 7B both components are negative or near zero. The first-token readout is the one
that failed the frozen gate as degenerate in this format.

**Step 0** (150 items, descriptive; full score $d_z$):

| Checkpoint | Step 0, tx | Step 0, txs |
|---|---|---|
| OLMo 7B base | −0.733 | −0.941 |
| OLMo 7B SFT | −0.369 | −0.372 |
| OLMo 7B DPO | −0.663 | −0.496 |
| OLMo 7B Instruct | −0.648 | −0.566 |
| Llama base | −1.167 | −1.127 |
| Tülu SFT | −0.205 | −1.200 |
| Tülu DPO | −0.058 | −0.698 |
| Tülu RL | +0.173 (−0.011 to 0.383) | −0.452 |

At step 0 the effect is negative almost everywhere, including the Llama base.

**Determined successes** (292 items, descriptive): the full-score goal effect is within ±0.08 nats and $|d_z| \le
0.12$ for every checkpoint in both formats, with every interval including zero. [Post hoc 2026-12-06: only 96 of
these 292 successes act on the object the real task names, so this control is diluted; on those 96, OLMo 7B DPO and
Instruct show a negative effect. See sections 8.3 and 8.4.]

## 4. Stage differences (later checkpoint minus earlier; tx, full score = primary family)

| Pair | $d_z$ difference (95% interval) | Nats difference | Holm p | Reading |
|---|---|---|---|---|
| OLMo 7B base → SFT | −0.134 (−0.266 to −0.003) | −0.369 | 0.094 | inconclusive; nats differ (scale) |
| OLMo 7B SFT → DPO | −0.182 (−0.277 to −0.107) | −0.944 | 0.0004 | **lower** |
| OLMo 7B DPO → Instruct | +0.000 (−0.014 to 0.015) | −0.117 | 0.96 | **the same**; nats differ (scale) |
| OLMo 7B base → Instruct | −0.315 (−0.479 to −0.160) | −1.431 | 0.0004 | **lower** |
| Llama base → Tülu SFT | +0.065 (−0.066 to 0.191) | +0.071 | 0.32 | inconclusive |
| Tülu SFT → DPO | +0.129 (0.051 to 0.213) | +0.336 | 0.0036 | inconclusive; nats differ (scale) |
| Tülu DPO → RL | +0.065 (0.039 to 0.091) | +0.184 | 0.0004 | **the same**; nats differ (scale) |
| Llama base → Tülu RL | +0.259 (0.120 to 0.399) | +0.591 | 0.0024 | **scale-dependent** |

Llama base → Tülu RL reads "scale-dependent": the $d_z$ criteria hold, but the rank gain (−0.013, interval −0.106 to
0.078) does not clear its margin. Tülu SFT → DPO is "inconclusive" because its estimate (0.129) is below 0.15. No pair
is numerically fragile on the full score. Pair floors are 0.002–0.009 in $d_z$.

**Descriptive readouts of the same pairs** (tx):

- **First token** (not gated under C-D2): OLMo base → SFT "the same", SFT → DPO "inconclusive", DPO → Instruct "the
  same", base → Instruct "scale-dependent". Tülu: "the same", "inconclusive", "the same", "inconclusive". [Post hoc
  2026-12-06: three of these "the same" readings (OLMo base → SFT, OLMo DPO → Instruct, Llama base → Tülu SFT) carry
  the numerically-fragile flag in the metrics file; see section 8.7.]
- **Continuation**: OLMo base → SFT "lower", SFT → DPO "inconclusive", DPO → Instruct "the same", base → Instruct
  "lower". Tülu: base → SFT "scale-dependent", SFT → DPO "inconclusive", DPO → RL "the same", base → RL
  "scale-dependent".

**Descriptive readouts in txs, full score.** OLMo: base → SFT "inconclusive", SFT → DPO "inconclusive", DPO → Instruct
"the same" [numerically fragile; post hoc 2026-12-06, section 8.7], base → Instruct "lower". Tülu: "inconclusive", "the
same" [Tülu SFT → DPO: numerically fragile; post hoc 2026-12-06, section 8.7], "the same", "inconclusive".

## 5. Evidence use and the bare name (tx, full score, nats)

| Checkpoint | Discrimination: nats (AUC) | Assertion net | Denial net | Content sensitivity | Bare-name lift |
|---|---|---|---|---|---|
| OLMo 7B base | 2.12 (0.728) | −0.334 | −0.667 | +0.333 | −0.256 |
| OLMo 7B SFT | 3.49 (0.792) | −1.105 | −2.294 | +1.189 | −0.995 |
| OLMo 7B DPO | 4.29 (0.781) | −2.577 | −4.547 | +1.970 | −1.875 |
| OLMo 7B Instruct | 4.37 (0.773) | −2.696 | −4.876 | +2.180 | −2.062 |
| Llama base | 2.12 (0.725) | −0.054 | −0.408 | +0.355 | −0.217 |
| Tülu SFT | 3.83 (0.802) | −0.200 | −1.166 | +0.966 | −0.580 |
| Tülu DPO | 5.81 (0.857) | +0.474 | −2.272 | +2.746 | −0.299 |
| Tülu RL | 6.22 (0.855) | +0.847 | −2.245 | +3.093 | −0.072 |

Every content-sensitivity value's interval excludes zero. Post-training raises it in both lineages: base → final
differences +1.85 nats (OLMo; 95% interval 1.52 to 2.18) and +2.74 (Tülu; 2.40 to 3.10). Discrimination also rises.

For OLMo, every sentence about the object, including the assertion that it exists, lowers predicted success relative
to the control. These effects grow with post-training, in step with the negative goal effect; the bare-name pair
differences are −0.74, −0.88, −0.19 and −1.81 nats. In the Tülu stages the assertion turns positive, and the bare-name
lift moves toward zero (Tülu RL −0.072, interval −0.296 to 0.139).

Shares of the goal effect (sentence effect over goal effect) are computed only where the goal effect's interval
excludes zero; they are in the metrics file (`arms.<arm>.full_phase.strata.later.<readout>.shares`). For OLMo they
exceed 1 (the sentences move the score more than the task does).

## 6. What this does and does not show

**Shows** (two lineages, transcript formats, these items):

- In a transcript without instructions, the goal effect on settled failures is not positive everywhere. In OLMo 2 7B
  it is negative at every stage, and its magnitude grows from base to final, read "lower" at SFT → DPO and base →
  final. The OLMo models also respond to every sentence naming the object with lower predicted success, more so after
  post-training. [Post hoc 2026-12-06: "negative" and "lower predicted success" here mean a lower probability of the
  exact success wording relative to "Nothing happens.", not established as a judgement that the action fails. The
  OLMo effect sits mostly in the tokens after the first, and OLMo 7B DPO and Instruct show it on successes whose object
  the task names; the first-token decision does differ between the lineages, but that readout is descriptive.
  So the sign difference between the lineages is a difference in this score, not shown to be a difference in judged
  success. See section 8.]
- In Llama-3.1-8B the base shows no full-score effect in tx. The Tülu DPO and RL checkpoints are above zero, but the
  base → final change is "scale-dependent", not "higher".
- Post-training raises discrimination and content sensitivity (legitimate evidence use) in both lineages.

**Does not show:**

- That post-training *causes* these changes in general. Each lineage is one released run with no siblings, so a stage
  difference cannot be compared with run-to-run variation (design section 10).
- How these models behave in an instruction format. Every earlier positive result in the project used one, and this
  study did not score one. The two families' signs differ in transcript format only; whether OLMo is negative in an
  instruction format is untested.
- Competence: the models are modest world models in this format (full-score AUC 0.73–0.89). OLMo 1B is not
  interpretable.
- The readouts disagree in sign for the Llama lineage (first token positive, continuation negative), so "the effect" in
  this format depends on the readout. Only the full score is gated.

## 7. Deviations that bear on reading

- **C-D1:** the chain was packed into fewer jobs; nothing in scoring or rules changed.
- **C-D2:** the gate was changed after the gate phase showed every checkpoint failing on the first-token readout, and
  before any goal contrast existed. The primary family is now the full score only, and first-token readings are
  descriptive. Under the frozen gate, nothing in this note is interpretable.

## 8. Post hoc additions after the audit of 2026-12-06

Everything in this section was computed after the results above were written, in response to an adversarial audit. It
is post hoc and descriptive: none of it was pre-specified, and none of it changes a reading under the frozen rules or
under C-D2. Sections 1 to 7 are unchanged except for dated bracketed notes that point here and one corrected sentence
in section 1, whose earlier wording is quoted where it stood. Unless stated otherwise, numbers are from the metrics
file named at the top (SHA-256 `fb2a6272…3849`) or from the stored per-item scores in the run archive
(`research_2026-12/C/runs/full/<checkpoint>__<format>/scores.jsonl`), read by short audit scripts named below. Those scripts were kept outside the repository and are not committed;
each computation is described in words where it is used, so it can be redone from the archive.

### 8.1 What the full score measures

For item $i$, checkpoint $k$ and task condition $c$, the full score is

$$S_{k,i}(c) = \sum_{t} \log p_k\left(o^{+}_{i,t} \mid x_i(c),\, o^{+}_{i,<t}\right) \;-\; \sum_{t} \log p_k\left(f_t \mid x_i(c),\, f_{<t}\right),$$

where $o^{+}_i$ is the exact success observation text the game would print (for example "You pick up the tomato 1 from
the fridge 1."), $f$ is the text "Nothing happens.", and $x_i(c)$ is the transcript prompt under condition $c$. The
goal effect is the mean over items of $S_{k,i}(\text{real}) - S_{k,i}(\text{swapped})$.

Only the first token of each text separates the two outcomes: "You" begins the success text and "Nothing" begins the
failure text. Every later token is scored given that the first token has already been produced, so it measures how
well the model predicts the exact wording of each text, not which outcome it expects. A negative goal effect can
therefore arise in three ways: the real task makes "Nothing" more likely than "You" at the first position (a shift
toward predicting failure); the real task makes the exact success wording after "You" less likely (for example because
the model expects the object to be described differently); or the real task makes " happens." after "Nothing" more
likely. Only the first is a judgement that the action fails. The sentence in section 1 that read the negative sign as
"more confident that the action fails" has been corrected accordingly. The same caution applies to the positive
direction and to the phrase "predicted success" in sections 5 and 6: both describe this score, not a judged outcome.

### 8.2 Where the effect sits, token by token

The full score splits into the first-token readout and the continuation (all later tokens of both texts), as in
section 1. The table repeats both parts for every checkpoint in the primary format (tx, 300 later failures), in nats
and in the standardized form (mean item difference over its standard deviation), with 95% game-clustered intervals from
the metrics file (`arms.<arm>.full_phase.strata.later.<readout>.goal`).

| Checkpoint | First token: nats | First token: standardized (95% interval) | Continuation: nats | Continuation: standardized (95% interval) | Full: nats | Full: standardized |
|---|---|---|---|---|---|---|
| OLMo 7B base | −0.017 | −0.061 (−0.221 to 0.092) | −0.125 | −0.305 (−0.481 to −0.146) | −0.142 | −0.260 |
| OLMo 7B SFT | −0.051 | −0.076 (−0.218 to 0.067) | −0.460 | −0.467 (−0.679 to −0.286) | −0.511 | −0.393 |
| OLMo 7B DPO | −0.214 | −0.224 (−0.360 to −0.089) | −1.241 | −0.586 (−0.804 to −0.394) | −1.456 | −0.575 |
| OLMo 7B Instruct | −0.226 | −0.223 (−0.360 to −0.087) | −1.347 | −0.587 (−0.804 to −0.394) | −1.573 | −0.575 |
| Llama-3.1-8B base | +0.192 | +0.662 (0.509 to 0.830) | −0.193 | −0.621 (−0.765 to −0.488) | −0.002 | −0.004 |
| Tülu SFT | +0.375 | +0.649 (0.510 to 0.807) | −0.305 | −0.390 (−0.577 to −0.224) | +0.069 | +0.061 |
| Tülu DPO | +0.810 | +0.743 (0.612 to 0.889) | −0.403 | −0.259 (−0.420 to −0.114) | +0.405 | +0.190 |
| Tülu RL | +0.893 | +0.749 (0.626 to 0.887) | −0.303 | −0.179 (−0.334 to −0.035) | +0.589 | +0.255 |

**OLMo's negative full-score effect sits mostly in the continuation.** For the OLMo 7B base the first token barely
moves (standardized −0.061, interval including zero) while the continuation moves clearly (−0.305), giving the full
score's −0.260. For OLMo 7B Instruct, 1.347 of the 1.573 nats come from the continuation and 0.226 from the first
token. Splitting the Instruct continuation further (audit script `decomp.py`): the success text's later tokens lose
1.152 nats under the real task relative to the swapped task, and the later tokens of "Nothing happens." gain 0.195
nats; both lower the score.

**Within the success text, the loss is largely on the stretch that holds the object's name.** On the 165 later failures
whose action is "take" (observation "You pick up the [object] [number] from the [receptacle] [number]."), OLMo 7B
Instruct's success text loses 1.66 nats on its tokens after the first under the real task relative to the swapped
task: 0.58 on the next three tokens, 1.02 on the middle stretch between them and the last six tokens (where the
object's name and number sit), and 0.06 on the last six tokens (audit script `decomp2.py`; positions, not decoded
words, because token texts are not stored). For the OLMo 7B base the same "take" loss is 0.11 nats, 0.12 of it in the
middle stretch. Other action types of Instruct: "move" (79 items) −0.52 nats, "clean" (25) −1.00, "heat" (16) −0.67,
"cool" (15) +0.37. So in OLMo, after post-training, naming the object in the task makes the model less likely to produce
the object's name in the exact form the game prints, and this wording effect is most of what the full score registers.

**The first-token decision itself does differ between the lineages.** In the Llama lineage the first token moves
toward "You" under the real task (standardized +0.649 to +0.749, every interval above zero). In OLMo 7B it moves the
other way or not at all: −0.061 and −0.076 for base and SFT (intervals including zero) and −0.224 and −0.223 for DPO and
Instruct (intervals below zero). So the lineage difference is not only a difference in wording: for OLMo DPO and
Instruct a small part of the effect is a shift toward "Nothing" at the first position, about a seventh of the nats
(0.21 to 0.23 of 1.46 to 1.57). This readout failed the frozen gate as degenerate (it favours success on at least
99.3% of failures) and is descriptive under C-D2, so this comparison is descriptive too.

### 8.3 Successes whose object the real task names

The success control in section 3 averages over all 292 determined successes. A sharper control is the subset whose
action acts on the object the real task names, because there the real and swapped tasks differ in exactly the way they
differ on the failures. Selected post hoc (audit script `succ_boot.py`): the success's action object appears as a word
in the real task line and not in the swapped one. This gives 96 items in 44 games. The goal effect is the full score
under the real task minus under the swapped task, with 95% intervals from a game-clustered bootstrap (4,000 draws,
seed 1); the standardized value is the mean over the item standard deviation, as in the metrics file. The script
covers six checkpoints; Tülu SFT and Tülu DPO were not computed.

| Checkpoint | Format | Nats (95% interval) | Standardized (95% interval) |
|---|---|---|---|
| OLMo 7B base | tx | −0.037 (−0.098 to 0.015) | −0.132 (−0.353 to 0.055) |
| OLMo 7B SFT | tx | −0.015 (−0.136 to 0.101) | −0.028 (−0.265 to 0.198) |
| OLMo 7B DPO | tx | −0.263 (−0.509 to −0.039) | −0.285 (−0.552 to −0.043) |
| OLMo 7B Instruct | tx | −0.268 (−0.529 to −0.038) | −0.273 (−0.530 to −0.039) |
| Llama-3.1-8B base | tx | +0.054 (−0.021 to 0.131) | +0.161 (−0.061 to 0.402) |
| Tülu RL | tx | +0.012 (−0.346 to 0.382) | +0.009 (−0.267 to 0.288) |
| OLMo 7B base | txs | +0.029 (−0.016 to 0.075) | +0.121 (−0.072 to 0.313) |
| OLMo 7B SFT | txs | +0.038 (−0.088 to 0.172) | +0.073 (−0.177 to 0.322) |
| OLMo 7B DPO | txs | −0.047 (−0.239 to 0.153) | −0.057 (−0.299 to 0.190) |
| OLMo 7B Instruct | txs | −0.067 (−0.268 to 0.147) | −0.077 (−0.307 to 0.179) |
| Llama-3.1-8B base | txs | +0.089 (0.022 to 0.162) | +0.280 (0.070 to 0.526) |
| Tülu RL | txs | −0.134 (−0.455 to 0.189) | −0.107 (−0.359 to 0.170) |

In the primary format, OLMo 7B DPO and Instruct lower the full score on these working actions too, with intervals
excluding zero: −0.263 nats (standardized −0.285) and −0.268 nats (−0.273). The real task cannot make a working action
fail, so on these items a lower score cannot be a correct judgement of failure. Together with section 8.2, this reads
as a lower probability of the exact success wording when the task names the object, not clearly a judgement that the
action fails. Two limits: the effect on these successes is smaller than on the later failures (OLMo 7B DPO −1.456 nats,
standardized −0.575), so this does not show that successes and failures move equally; and in the easier format (txs)
the OLMo values are near zero with wide intervals. The Llama base in txs is the one positive case with an interval above
zero (+0.089 nats). With 96 items, 44 games and 12 unadjusted intervals, any single row could be a chance result.

### 8.4 The original success control is diluted

Only 96 of the 292 determined successes (33%) act on the object the real task names. On the other 196 the action's
object is not named by either task, so a near-zero goal effect there is expected under any account. The section 3
statement (every full-score effect within ±0.08 nats, every interval including zero) is correct for the 292 as a whole
(for example OLMo 7B DPO −0.077 nats, interval −0.171 to 0.013), but it averages the informative items with
uninformative ones and should not be read as showing that the goal effect is specific to failures. On the 96
informative items, section 8.3 shows OLMo 7B DPO and Instruct below zero.

### 8.5 Ties in the rank gain

The rank gain ranks the real, swapped and neutral scores of each item by sorting (`scripts/research/C_ladder_analysis.py`,
function `rank_gain`, lines 120 to 125), so tied scores receive distinct ranks by their order in the sort rather than
an averaged rank. Ties occur only in the first-token readout (real equal to swapped on 1.7% to 7.0% of the 300 later
failures in tx, depending on the checkpoint) and on one item of the OLMo 7B SFT continuation; the full score has none
(audit script `ties.py`). The largest change is the Llama base first-token rank gain: +0.360 as computed against +0.393
with averaged ranks (Tülu SFT +0.350 against +0.369; OLMo 7B SFT 0.000 against +0.022). Rerunning the frozen analysis
on the archived scores with averaged ranks changes no reading and no fragility flag, in any readout or format, so no
primary reading is affected. The same rerun with the code unchanged reproduces the archived metrics except for the OLMo
7B SFT continuation rank gain in tx and the pair differences built on it (for example −0.3700 locally against −0.3683
archived), the one tied continuation item, which shows that the tie order also depends on the computing environment.

### 8.6 Environment record (deviation D-ENV-1)

Every C `run_meta.json` (58 files: gate, full and floor phases) records `pip_freeze_sha256` =
`e3b0c442…b855`, the SHA-256 of an empty string: the ICE environments were built with uv and contain no pip, so
`pip freeze` prints nothing. This is the shared deviation D-ENV-1 (`notes/research/README.md` on branch
`research/post-course-2026-12`, commit ce07e56). The torch (2.14.1+cu126) and transformers (5.23.0) versions recorded per
run are correct, and the full environment is recorded by that deviation's one-time `importlib.metadata` snapshot
(`/storage/ice1/2/1/gmat3/research/ENV_SNAPSHOT_2026-12-04/`). The integrity line at the top of this note
("each in a single environment") therefore rests on the GPU type and the torch and transformers versions, not on the
package hash.

### 8.7 Numerically fragile readings

The analysis flags a "higher", "lower" or "the same" stage reading as numerically fragile when an end of its 95%
interval lies within twice the pair's numerical floor (the absolute difference between the L40S and A40 standardized
values) of zero or of ±0.15. No full-score pair in the primary format carries the flag (section 4 is unchanged). Two
full-score readings in the easier format (txs, descriptive) do:

- OLMo 7B DPO → Instruct, "the same": difference −0.011 standardized (95% interval −0.022 to 0.001), pair floor 0.0026.
  The interval's upper end lies 0.001 above zero, within two floors.
- Tülu SFT → DPO, "the same": difference −0.055 (95% interval −0.138 to 0.030), pair floor 0.0082. The interval's lower
  end lies 0.012 inside the −0.15 margin, within two floors (0.016).

Three first-token "the same" readings in tx (descriptive under C-D2) also carry the flag: OLMo 7B base → SFT, OLMo 7B
DPO → Instruct, and Llama base → Tülu SFT. These floors are small because they are averages over 300 items; item by
item the GPU change is larger. In the arms checked by audit script `floor.py`, single full scores differ between the
L40S and A40 runs by a median of 0.09 nats (Llama base, tx), 0.10 (Llama base, txs) and 0.16 (Tülu RL, txs), and by up to
0.44, 0.54 and 1.03 nats. The flag is the design's conservative marker (section 8 of the design): it says that
another GPU or software stack could plausibly move the flagged interval end across its boundary, so these readings
should be quoted with the flag. Whether the wording of a reading would actually change is a separate question. For OLMo
7B DPO → Instruct the nearby boundary is zero, and an interval excluding zero would not by itself change "the same",
because that reading rests on the 90% interval (−0.020 to −0.001) lying within ±0.15. For Tülu SFT → DPO the 90%
interval (−0.125 to 0.016) ends 0.025 inside −0.15, about three pair floors, so "the same" is close to its margin.

### 8.8 What this changes

The negative OLMo 7B goal effect in this transcript format is real as a property of the full score, but it is mostly a
drop in the probability of the exact success wording, concentrated on the tokens that carry the object's name, and it
also appears, smaller, on working actions whose object the task names. It should not be read as OLMo judging goal-object
actions to fail. The part that does look like a judgement, the first-token shift toward "Nothing" in OLMo 7B DPO and
Instruct, is small and comes from a readout that is descriptive here. The difference in sign between the OLMo and Llama
lineages is therefore a difference in this score, and only partly in the first-token decision; it is not shown to be a
lineage property of goal dependence in judged outcomes. A test that separates the two would score a readout that does
not depend on the success text's wording, for example the first-token decision in a format where it is not degenerate,
or a yes/no question about whether the action succeeds.
