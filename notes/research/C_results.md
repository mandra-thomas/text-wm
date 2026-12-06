# Workstream C results: which post-training stage changes goal dependence? (checkpoint ladder, transcript formats)

**Status: exploratory, frozen procedure, read under the C-D2 gate rule.** Design:
[C_ladder_design.md](C_ladder_design.md) (frozen at `research-C-design-frozen-2026-12-03`; deviations C-D1 and C-D2 in
section 13; C-D2 tagged `research-C-D2-2026-12-04`, commit 55815ee). Run record: [C_ladder_runs.md](C_ladder_runs.md).
Metrics: `/storage/ice1/2/1/gmat3/research/C/metrics/C_ladder_metrics_D2.json`, SHA-256
`fb2a6272de4c0178fee30ebcc6d6da2c58e7cf058b58737e20ffc03145643849` (analysis job 7550665); lineage gates
`/storage/ice1/2/1/gmat3/research/C/gates_D2/summary.json`, SHA-256
`29d48a3684c22ef007474c5d4daa1e4e5e835991a27cab1e93d489270f0bfcb0`. Integrity: no problem, no determinism problem, no
incomplete arm; the full phase ran on L40S and the floor phase on A40, each in a single environment. Every number
below is read from these files. GPU use, all C jobs (from `sacct`): about 5.3 GPU-hours.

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
the direction found in every instruction-format study of the project. A negative one means the real task makes it
more confident that the action fails.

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
0.12$ for every checkpoint in both formats, with every interval including zero.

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
  same", base → Instruct "scale-dependent". Tülu: "the same", "inconclusive", "the same", "inconclusive".
- **Continuation**: OLMo base → SFT "lower", SFT → DPO "inconclusive", DPO → Instruct "the same", base → Instruct
  "lower". Tülu: base → SFT "scale-dependent", SFT → DPO "inconclusive", DPO → RL "the same", base → RL
  "scale-dependent".

**Descriptive readouts in txs, full score.** OLMo: base → SFT "inconclusive", SFT → DPO "inconclusive", DPO → Instruct
"the same", base → Instruct "lower". Tülu: "inconclusive", "the same", "the same", "inconclusive".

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
  post-training.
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
