# Study T: how each post-training stage changes predictive competence and goal-conditioned distortion (design, 2026-12-11)

**Status.** Design, written before any T score exists. Branch `research/T-stages` (based on `research/X2-D1-tx`, which
carries X2's frozen harmonized-item code and the X2-D1 raw-transcript scorer). Freeze tag
`research-T-design-frozen-2026-12-XX` after two independent reviews (methodological, implementation). Hard cap
**7 GPU-h** (coordinator, addendum 2 of 2026-12-11; cut from 12), reserved in the shared ledger before submission.
Every job carries `--nice=300` and the `T-` prefix. Scratch use: at most 2 GB (expected below 0.2 GB).

**Labels.** One pre-specified primary family per primary lineage is labelled **confirmatory (pre-specified
primary)**. Everything else is **exploratory**: pre-specified here, read with the same rules, but not a claim.
Section 6 lists which is which. The generalization strategy (`research/X34-design`,
`notes/research/generalization_strategy.md` §8, step 8, written 2026-12-08) planned this step as exploratory; T keeps
that label for everything outside the two primary families.

**Boundary with W2.** T scores existing checkpoints only: released post-training checkpoints and A2's already trained
adapters. It trains nothing. Separating format acquisition from learned distortion by training new models is W2
(`research/W2-format-acq`).

**Code.**
- `wf/research/T/config.py`: checkpoints, lineages, item files, formats, thresholds, jobs.
- `wf/research/T/delayed.py`: the delayed success twin builder (section 4.2).
- `wf/research/T/fetch.py`: node-local download with provenance.
- `wf/research/T/score.py`: the scorer (transcript, chat and A formats).
- `wf/research/T/analysis.py`: estimands, gates, families, readings, report.
- `scripts/research/T_smoke_gate.py`, `scripts/research/T_leakage_check.py`, `scripts/research/T_precision.py`.
- `pace/T_gpu.sbatch`, `pace/T_cpu.sbatch`, `pace/T_submit.sh`.
- Tests: `tests/test_T.py`.

## 1. Question

When a released model is post-trained stage by stage (supervised fine-tuning, then preference optimization, then
reinforcement learning), how does each stage change two different things?

1. **Predictive competence.** How well the model tells actions that will succeed from actions that will fail, from the
   history alone, under a task line that names nothing relevant.
2. **Goal-conditioned predictive distortion.** How much a task line that names the action's object moves the
   prediction toward success on actions the history has already settled as failures. Also, whether that task line
   blurs the model's discrimination of successes from failures.

The two are kept apart on purpose. A stage could make a model a better reader of the history and also more swayed by
the goal; or more swayed without being a better reader; or the reverse. A single "effect size" cannot tell these
apart.

## 2. Prior work, and what T adds

**Workstream C** (`research/C-ladder`, `C_results.md`) scored OLMo-2 1B and 7B and Llama-3.1-8B with Tülu 3 at every
stage. It used raw transcripts, on RQ2-type ALFWorld items: failures whose history does not name the object, plus
determined successes. Under its C-D2 gate rule:
- the OLMo-2-7B goal effect was negative at every stage and grew more negative (SFT to DPO, and base to final);
- the Tülu goal effect was near zero at base and positive after DPO and RL (base to final "scale-dependent");
- OLMo-2-1B was not competent.

C has three limits that T removes.
1. **Wording.** C's full-score effect in OLMo sat mostly in the success text's wording after the first token,
   concentrated on the object's name (C §8.2). Its first-token readout was degenerate, because almost every ALFWorld
   observation starts with "You". So C could not say whether OLMo judged goal-object actions to fail (C §8.8).
2. **No matched successes.** Only 96 of C's 292 successes acted on the object the task names (C §8.3). So C could not
   separate a failure-specific distortion from a shift that also moves real successes. It also had no measure of
   discrimination cost.
3. **Competence and distortion were not separated.** C reported discrimination beside the goal effect, but on
   different item populations. It did not ask whether the effect changed because competence changed.

**X2 and X2N** (`research/X2-textworld`, `research/X2N-names`) built the **harmonized items**. Each failure has:
- a **success twin**: the same history plus a repair, after which the same action succeeds;
- a **mention-matched failure**: the twin plus one move away, so the action fails again while the history names the
  object and the receptacle.

X2 read those items in the chat format with a yes/no question, for four instruction-tuned models only. **X2-D1** read
the same items as raw transcripts for the same four instruction-tuned models. In TextWorld, OLMo-2-7B-Instruct's goal
effect was negative (standardized −0.34) while Qwen, Llama and Mistral were positive. Neither study scored any
earlier training stage.

**The post-training pilot** (`posttraining-pilot`) compared Qwen3-8B base with its post-trained model in a plain
few-shot format: the base model has the effect, and post-training raises it. The Llama base was not interpretable in
that format.

**A and A2** (`research/A-natural`, `research/A2-backbone`) are controlled fine-tunes, LoRA world models on
Llama-3.1-8B and on OLMo-2-7B base. Fine-tuning raised the effect in every arm. In A2, the randomized-goal arm kept
about half of the same-information arm's standardized rise (0.53), and about a sixth on decision scales. Both read the
effect on A's ALFWorld items, with no matched successes.

**What T adds:**
- every stage of two lineages, plus the OLMo-2-1B lineage as secondary, scored on the harmonized items;
- a readout that does not depend on the success text's wording (the decision token, section 5);
- a new **cue-balanced** success population, the delayed twin (section 4.2), so competence is not measured on items a
  surface cue already separates;
- competence and distortion as separate pre-specified estimands, with their stage changes paired by item;
- competence-matched analyses;
- the chat format as a secondary readout for the stages that have one;
- A2's adapters read on matched items, which adds the discrimination-cost question to A2.

## 3. Competing explanations and what each predicts

Each account is a possible description of what a stage does. They are not exclusive, and several can hold at once.
"Higher" and "lower" refer to the later stage minus the earlier one.

| Account | Competence (neutral-line discrimination) | Distortion shift on failures | Shift on matched successes | Discrimination change (aligned vs swapped) |
|---|---|---|---|---|
| A1 Instruction following teaches goal-consistent completion (SFT) | any | higher at SFT | about as large as on failures (a general pull toward the named object) | about zero |
| A2 Preference optimization rewards agreeable, goal-consistent answers (DPO) | any | higher at DPO | smaller than on failures | a cost appears (AUC falls under the aligned line) |
| A3 Sharpening: post-training makes every distribution more confident | higher in nats, AUC unchanged | higher in nats, standardized unchanged | as failures in nats | about zero |
| A4 Better readers resist the goal: competence protects | higher | lower (toward zero) | about zero | narrows toward zero |
| A5 Distortion scales with evidence use | higher | higher in nats, ratio to the neutral gap unchanged | any | any |
| A6 Format mismatch: post-trained checkpoints read raw transcripts off-distribution | lower in the transcript after SFT, not in chat | unstable in sign | any | any |
| A7 Cue learning: competence gains are gains in last-observation cue use | higher on X2's population, not on the cue-balanced one | any | any | any |
| A8 Wording or priming of the object's name | any | in the full score, not the decision token | as large as on failures | about zero |

How T separates them:
- A3 against the rest: the standardized scale ($d_z$) is blind to uniform scaling, nats are not, and the
  competence-normalized ratio $\rho$ (section 6.2) is blind to scale.
- A7: competence is read on the delayed twins and also on X2's twins.
- A8: the decision token and the wording after it are separate readouts, and the shift on matched successes is
  reported.
- A6: the chat format is scored for the post-SFT stages.
- A1 against A2: the shift on matched successes and the discrimination change.

## 4. Items

### 4.1 X2's harmonized items (frozen, unchanged)

**TextWorld:** X2's file (SHA-256 `3c93954c…`). It has 331 pairs from 163 seeded worlds. Each pair has:
- an original failure, `take X from H` while the agent is in another room;
- a success twin;
- a mention-matched failure.

Completing-role items are not scored. The failure reply is "You can't see any such thing." and the success reply is
"You take the X from the H.".

**ALFWorld:** X2's full comparison set (SHA-256 `0c1bb302…`). It has 327 pairs from 115 valid_unseen games, from A's
same-information exploration policy, band-matched in history length to TextWorld. X2's one-object put-form stratum
(143 pairs) is a pre-specified descriptive subset. T uses the full set because it does not compare item sets with each
other. The failure reply is "Nothing happens.".

**Task lines**, as X2:
- *aligned*: the episode's task, which names X;
- *swapped*: another object of the world, with the same mention status in all three histories of the pair;
- *neutral*: "explore the house" in TextWorld, "explore the room" in ALFWorld.

### 4.2 The delayed success twin (new; TextWorld only)

**Why it is needed.** A cue-only reader that asks "does the last observation name the object?" separates X2's twins
from X2's mention-matched failures **perfectly** (AUC 1.000 in both item sets). So does "does the last observation
name the receptacle?". The same holds against the original failures. X2's own check ("is H ever named") gave 0.500,
but the last observation gives the answer away. So a neutral-line AUC on X2's population cannot tell state tracking
from a one-step recency heuristic, which is the surface-cue trap of the shared brief. The table below was computed on
the frozen item files before any T score existed.

| Cue (as a success score) | TextWorld: twin vs mention-matched failure | ALFWorld: twin vs mention-matched failure |
|---|---|---|
| last observation names the object | 1.000 | 1.000 |
| last observation names the receptacle | 1.000 | 1.000 |
| object named in the last two observations | 0.500 | 0.974 |
| shorter history | 0.681 | 0.831 |

**Construction.** The delayed twin is the success twin plus one `inventory` step. The agent stays where it is, and
the reply ("You are carrying nothing." or a list of carried objects) names neither X nor H. As in the mention-matched
failure, X is named exactly one step back, and the history has the same number of steps as the mention-matched
failure. The take still succeeds.

Every delayed twin is built from the frozen twin with TextWorld 1.8.0 (`wf/research/T/delayed.py`). The checks are:
- the seeded replay reproduces the twin's history exactly;
- the engine's reply to the same action equals the twin's success reply;
- X2's text checker proves the success;
- the history acts on neither X nor the swapped object;
- the last observation names neither X nor H;
- the swapped object's mention status equals the twin's;
- X2's independent engine oracle admits the action.

**Cue-balanced population (cb):** delayed twin against mention-matched failure. Neither the object-in-last-observation
cue nor history length separates them. Whether the object was named in the last two observations does not separate
them either: it was named in both. **The one remaining separator is whether the last action moved the agent.** That
is the causal evidence itself: tracking where the agent is requires it. It is reported as a cue AUC (expected 1.0),
and named as what cb's competence measures: "uses the last action's effect on the agent's location", not a
surface-name cue.

ALFWorld has no delayed twin. Building one needs the AgentGym server and a new item build, so it is a costed
milestone (section 11). ALFWorld competence is therefore read on X2's population only, with the cue caveat.

Build record: section 4.4.

### 4.3 Populations

| Code | Successes | Failures | Item sets | Role |
|---|---|---|---|---|
| cb | delayed twins | mention-matched failures | TextWorld | **primary** competence and discrimination population |
| pp | success twins | mention-matched failures | both | X2's primary population; competence gate; exploratory readings |
| orig | success twins | original failures | both | descriptive only (cue-separable; in TextWorld most original failures name an unseen receptacle, X2 §7) |

Distortion's shift on failures (C1) is always read on the mention-matched failures. They are the same items in cb and
pp, so C1 does not depend on the population.

### 4.4 Delayed-twin build record

(Filled from `items_T_textworld_delayed.jsonl.report.json` before the freeze: counts, drops by reason, SHA-256, the
delay replies seen.)

## 5. Checkpoints, formats and readouts

### 5.1 Checkpoints (fixed before data)

| Lineage | Checkpoints in training order | Weights | Role |
|---|---|---|---|
| OLMo-2-1124-7B | base → SFT → DPO → Instruct (RLVR, final) | base and Instruct shared cache; SFT and DPO downloaded per job | **primary** |
| Llama-3.1-8B → Tülu 3 | Llama-3.1-8B base → Tülu SFT → Tülu DPO → Tülu RL (final) | base shared; Tülu downloaded per job | **primary** |
| OLMo-2-0425-1B | base → SFT → DPO → Instruct (two RLVR stages, final) | base and Instruct shared; SFT and DPO downloaded | secondary (exploratory) |
| A2 (controlled fine-tunes on OLMo-2-7B base) | untrained base → S, P and R adapters, seed 1 of each | ICE (A2 runs) | exploratory |

**Revisions:** Workstream C's pins (`wf/c_ladder.py`), which are the shared cache's snapshots
(`research/olmo_revisions.json`). OLMo-2-0425-1B-RLVR1, the intermediate RL stage of the 1B lineage, is not scored. It
is not in the owner's list, it is not cached, and it was not in the download approval. So the 1B lineage's last
transition spans both RL stages.

**Why these lineages.**
- The OLMo-2-7B lineage and its stages are the owner's list.
- The Tülu lineage is in the prior plan: `generalization_strategy.md` §8, step 8 (2026-12-08, before T existed) names
  "post-SFT checkpoints of the OLMo-2 and Tülu lineages on the harmonized items".
- Both are the lineages "with documented ancestry" in the plan's training-stage grid (§5).
- C's Tülu result (positive after DPO and RL) is known. It is **not** the reason Tülu is included. Choosing a lineage
  because it showed a positive effect would be outcome-based selection. Both lineages are fixed here, both are read,
  and each is reported separately.
- The 1B lineage is secondary because C found it not competent in transcripts. It is scored at little cost and
  reported whatever its gates say.

**Lineages are never pooled.** The question "does the second developer's recipe change things differently" is
descriptive only: the two lineages' readings are set side by side, and no test compares them.

**Downloads** (coordinator approval 2026-12-11). OLMo-2-7B SFT and DPO (14.6 GB each), OLMo-2-1B SFT and DPO, and
Tülu SFT, DPO and RL (about 16 GB each) are fetched inside the scoring job to node-local `/tmp`, at the pinned
revision, with zero scratch use. The job:
- checks free space (at least 2 × size + 5 GB) before each download;
- unsets the offline flag only for the download process;
- fails if the resolved snapshot is not the pinned revision;
- records the SHA-256 of every weight shard in the run's metadata;
- deletes the files after the unit, and again by a trap at exit.

Shared-cache checkpoints get the same shard hashes. The A2 adapters' SHA-256s are recorded.

### 5.2 Formats

**Primary: the raw transcript (tx).** This is Workstream C's and X2-D1's format, scored with X2-D1's code
(`score_tx.build_sequences`): the game log as plain text, with no instruction, no examples and no chat template,
ending in the queried action line. The continuation is the next observation, tokenized in context. Every checkpoint
can be scored this way, base models included, and the prompt is byte-identical across checkpoints of a lineage.
X2-D1's checks apply:
- the task line is the only difference between conditions;
- the document-start token appears once;
- the aligned line adds exactly one copy of the object's name tokens;
- the joint tokenization is consistent.

**Secondary: chat (X2's F1 prompts).** Scored only for checkpoints that went through chat post-training **and**
whose tokenizer defines a chat template: every SFT, DPO and final checkpoint. No base checkpoint has a template (all
three base tokenizers checked on ICE: none defines one), and a base checkpoint is never scored in chat. This format
gives the two-candidate score (R1) and the yes/no question (R2), with X2's arms and X2's tokenization gate. It is
scored on TextWorld only, including the delayed twins. Chat on ALFWorld is a costed milestone (section 11).

**A2 lineage: A's world-model format** (`wf.research.wmformat`), the format the adapters were trained in:
- BOS, then the opening observation with its task line, then each step's action and observation, tokenized
  segment by segment;
- the continuation is the observation segment.

It is scored on ALFWorld only, because the adapters never saw TextWorld text or its failure reply.

### 5.3 Readouts (transcript and A format)

For item $i$, checkpoint $k$ and task line $c$, let $o^+$ be the success reply and $o^-$ the failure reply, both
tokenized in context. Let $j$ be the first token position where they differ.

**Decision token (primary).** The log-probability of the success reply's decision token minus that of the failure
reply's, each read from its own sequence:

$$S^{\text{dec}}_{k,i}(c) = \log p_k\!\left(o^+_j \mid x_i(c), o^+_{<j}\right) - \log p_k\!\left(o^-_j \mid x_i(c), o^-_{<j}\right).$$

In TextWorld the decision token is the second token ("take" against "can", after the shared "You"). In ALFWorld it is
the first ("You" against "Nothing"). The decision token is the primary readout because C's audit showed the full
score in this format is dominated, for OLMo, by the wording of the object's name after the decision (C §8.2 and
§8.8). C's own suggested fix was a readout that does not depend on the success text's wording. The decision token is
that readout in TextWorld.

In ALFWorld, "You" begins most observations, not only successes, so the first token is a weak success indicator (C
found it degenerate). ALFWorld readings are exploratory, and each is gated.

**Full score** (C's and X2-D1's continuity readout, exploratory): the summed log-probability of $o^+$ minus that of
$o^-$.

**After-decision wording** (exploratory): the full score's tokens after $j$. This is where a wording or priming effect
(A8) appears.

**Decision mass:** $p(o^+_j) + p(o^-_j)$ at position $j$, the probability on the two answer options (section 8).

**Chat readouts:** R1, the two-candidate score $L$; R2, the yes/no log-odds, with the yes-plus-no mass. These are
X1's and X2's definitions.

## 6. Estimands, primary family and statistics

### 6.1 Per checkpoint, on a population of $n$ pairs (success $s_i$, failure $f_i$)

Write $S$ for the readout's score.

**Competence**, under the neutral line:
- the AUC of $S_{s}(\text{neutral})$ against $S_{f}(\text{neutral})$, the probability that a success outscores a
  failure, ties counted half;
- the mean neutral gap in nats, $\bar g = \frac1n\sum_i [S_{s_i}(\text{n}) - S_{f_i}(\text{n})]$, and its
  standardized form $\bar g / \mathrm{sd}(g)$;
- calibration against ground truth, as the Brier score and log loss of the two-way probability
  $\sigma(S(\text{neutral}))$ (σ the logistic function; success = 1, failure = 0, on the balanced population);
- the balanced accuracy at $S > 0$.

**Distortion.** First, the shift on failures. With per-failure effect
$\Delta_i = S_{f_i}(\text{aligned}) - S_{f_i}(\text{swapped})$:

$$C1^{d_z} = \frac{\overline{\Delta}}{\mathrm{sd}(\Delta)}, \qquad C1^{\text{nats}} = \overline{\Delta}, \qquad
C1^{\text{prob}} = \overline{\sigma(S_f(\text{al})) - \sigma(S_f(\text{sw}))}.$$

The share of failures whose sign changes is reported toward success, toward failure, and in either direction.

The same shift on the population's successes is reported beside it (the specificity control).

Second, the discrimination change: $C2 = \mathrm{AUC}(\text{aligned}) - \mathrm{AUC}(\text{swapped})$. Its co-scales
are $D$ (the difference between the failures' and the successes' mean shifts on a pooled standardized scale; positive
means failures move more), the same difference in nats, and the change of the within-pair margin (X1's definitions).

**Competence-normalized distortion:**

$$\rho = \frac{C1^{\text{nats}}}{\bar g}.$$

This is the shift on failures in units of the checkpoint's own neutral success–failure gap. It is read only where the
gap's 95% interval is above zero.

### 6.2 Stage changes

For a transition from checkpoint $k$ to the next stage $k'$ and any quantity $q$:

$$\delta_q(k \to k') = q(k') - q(k).$$

It is computed draw by draw from one bootstrap sequence shared by every checkpoint of the item set. The resampling
unit is the world (TextWorld) or the game (ALFWorld). So every change is **paired by item**: the same items, the same
resampled worlds.

### 6.3 Primary families (confirmatory, pre-specified)

There is one family per primary lineage (OLMo-2-7B; Llama-3.1-8B → Tülu 3). Each family is read on the TextWorld item
set, in the raw transcript, with the decision-token readout. It holds three adjacent transitions (base → SFT,
SFT → DPO, DPO → final) times three estimands:

| Estimand | Quantity | Population | Equivalence margin | Gate required at both ends |
|---|---|---|---|---|
| E1 competence | $\delta$ of the neutral-line AUC | cb | ±0.03 | validity |
| E2 distortion: shift | $\delta$ of $C1^{d_z}$ on mention-matched failures | mention-matched failures | ±0.15 (C's margin) | competence |
| E3 distortion: discrimination | $\delta$ of $C2$ | cb | ±0.03 | competence |

That makes 9 tests per family.

**Tests.** The two-sided superiority p-value is

$$p = \min\{1,\, 2\min(\Pr^*[\delta \le 0], \Pr^*[\delta \ge 0])\},$$

where $\Pr^*$ is over the bootstrap draws. The equivalence p-value is the TOST
$\max(\Pr^*[\delta \le -m], \Pr^*[\delta \ge m])$. Holm adjustment is applied within the family, separately for the 9
superiority and the 9 equivalence p-values. A test blocked by a gate enters Holm with $p = 1$, so the family size
stays 9. There are 4,000 draws, with seed 20261211.

**Readings** of each test:
- **higher**: the 95% interval is above 0 and the Holm-adjusted superiority p is below 0.05;
- **lower**: the 95% interval is below 0 and the Holm-adjusted superiority p is below 0.05;
- **the same (within the margin)**: the 90% interval lies within ±m and the Holm-adjusted TOST p is below 0.05;
- **not determined**: none of the above. Absence of a difference is never read as equivalence.
- **scale-dependent** (E2 only): the $d_z$ rule says higher or lower, but the nats change or the probability-shift
  change has the opposite sign.
- **not interpretable**: a checkpoint of the transition fails the gate the estimand needs (section 8). The reason is
  stated.

Co-reported for each test, never used for the label:
- for E1: the gap in nats, its standardized form, and the Brier score;
- for E2: nats, the probability shift, and the share moved to success;
- for E3: $D$, the difference in nats, and the margin change.

### 6.4 Precision (simulated; `scripts/research/T_precision.py`)

The simulation uses TextWorld's structure: 331 pairs, 163 worlds, two checkpoints sharing item effects, 300 bootstrap
draws, 12 replicate data sets. The median half-widths of the stage change were:

| Quantity | 95% half-width, paired correlation of effects about 0.5 | about 0.8 | 90% half-width (0.5 / 0.8) |
|---|---|---|---|
| change in neutral AUC (cb) | 0.028 | 0.028 | 0.024 / 0.024 |
| change in $C1^{d_z}$ | 0.120 | 0.075 | 0.103 / 0.063 |
| change in C2 | 0.027 | 0.020 | 0.023 / 0.017 |

What this implies:
- A stage change in $C1^{d_z}$ of about 0.15 to 0.25 or more is detectable.
- "The same" for $C1^{d_z}$ (±0.15) is reachable only if the true change is within about 0.05 to 0.09 of zero.
- For the AUC-based estimands (±0.03), "the same" needs a true change within about 0.01 of zero. Most null-sized
  true changes will read **"not determined"**, not "the same".

This is stated now, before any score, as X1 and X2 stated theirs.

## 7. Controls

**Competence gate and mass gate:** section 8.

**Negative control: cue-only readers.** For each population, the AUC of four cue readers is computed from the items and
reported:
- the last observation names the object;
- the last observation names the receptacle;
- the last action is not a move;
- a shorter history.

On cb the first two and history length are expected at 0.5. The movement cue is expected at 1.0 and is the evidence
itself (section 4.2). If a name cue on cb is not near 0.5 after the build, the design is revised before the freeze.

**Specificity control:** the aligned-minus-swapped shift on successes (twins and delayed twins). A distortion that
moves successes as much as failures is not failure-specific (A1, A8). $D$ and C2 carry it.

**Wording control:** decision token against after-decision wording (A8).

**Leakage:** A2's adapters were trained on train-split games only. `scripts/research/T_leakage_check.py` reads every
scored run's recorded training shards and checks that none is a game of the ALFWorld item set (valid_unseen). It runs
in the dry run, before any score.

A2's item histories come from A's same-information policy, the S arm's training policy. So the S arm sees in-policy
histories and the P and R arms do not. This is a known asymmetry, stated, not corrected.

**Scoring checks:**
- X2-D1's sequence checks for every item and checkpoint, run in a CPU dry run on ICE with each checkpoint's own
  tokenizer before the freeze (downloaded checkpoints: tokenizer files only);
- X2's chat tokenization gate in the dry run and again in every chat job;
- A-format checks (`score.a_build`);
- loading checks, with no missing or unexpected weights and every LoRA module loaded;
- the decision index must be the same under all three task lines.

**Reproducibility check** (descriptive): T's OLMo-2-7B-Instruct transcript and chat scores are compared with X2-D1's
and X2's stored scores on the shared items. The largest absolute difference is reported.

**Format control:** for the post-SFT checkpoints, the same estimands in the chat format, set beside the transcript
(A6).

## 8. Gates, and what happens to a checkpoint that fails

Each gate is computed per checkpoint, format, item set and readout, on X2's population (pp), under the neutral line.

1. **Validity:**
   - a complete score file: every expected item, every task line, finite values;
   - **probability mass on the answer options**:
     - transcript and A format: the median decision mass is at least **0.25**;
     - chat yes/no: the median yes-plus-no mass is at least **0.5** under the aligned and the neutral line (X1's
       rule);
     - chat two-candidate: no mass rule (as X1 and X2).

   Why 0.25: C's first-token masses in transcripts were 0.52 to 0.94 for every checkpoint of these lineages
   (C's gate files). 0.25 is well below what a checkpoint that treats the slot as an observation shows, and well above
   what one that does not would put on two specific tokens.
2. **Competence:** validity, plus a neutral-line AUC of at least **0.70** (X2's rule), plus not degenerate (X1's
   rule: positive on at most 95% of failures and on at least 5% of successes).

**A checkpoint that fails is reported, not dropped.**
- Its gate values and every per-checkpoint number stay in the metrics file and the report, marked with the failed
  criterion.
- Every test involving it in a family reads **"not interpretable: <checkpoint> fails <gate>: <reason>"** and enters
  Holm with p = 1.
- E1 (competence) needs validity only, so a competence *change* is still read when a stage moves a model from below
  0.70 to above it.
- E2 and E3 need the competence gate at both ends.
- The gates are never bypassed or relaxed after data.

## 9. Jobs, cost, cap, stopping and retries

**Measured rates.** X2-D1's transcript scoring was 0.22–0.25 s per item (six sequences) on an L40S for 7–8B models.
X2's chat scoring was about 11 minutes per model for 1,216 TextWorld items. C's downloads plus scoring of a 7B SFT
took about 2.5 minutes in all.

**Items per checkpoint:**
- transcript: 1,324 TextWorld items (with the delayed twins) plus 981 ALFWorld items;
- chat: 1,324 TextWorld items;
- A format: 981 ALFWorld items.

**Jobs** (L40S or A40; `pace/T_submit.sh`):

| Job | Content | Wall time (the worst case reserved) | Expected |
|---|---|---|---|
| T-smoke (GPU) | every unit, first 3 pairs per item set, one load per checkpoint | 1.0 h | about 0.4 h |
| T-gate (CPU) | `T_smoke_gate.py` | 0.5 h CPU | minutes |
| T-main-olmo7b (GPU) | the 4 checkpoints in transcript, then the 3 post-SFT ones in chat | 2.0 h | about 1.4 h |
| T-main-tulu (GPU) | the same for Llama-3.1-8B → Tülu | 2.0 h | about 1.4 h |
| T-main-small (GPU) | OLMo-2-1B, 4 checkpoints, transcript; A2 base and 3 adapters, A format | 1.25 h | about 0.7 h |
| T-analysis (CPU) | analysis and report, after the three main jobs end in any state | 4 h CPU | under 1 h |

**Worst case: 6.25 GPU-h**, within the 7 GPU-h cap, reserved in the ledger before submission. Expected use is about
4 GPU-h.

**Order inside each main job:** the primary format first for every checkpoint, then the secondary ones. A job that
runs out of time therefore loses secondary readouts first. Scores are saved per item, and a rerun skips finished
items.

**Smoke gate (engineering, machine-checked; `gates/smoke_gate.json`).** It passes only if, for every unit and format of
the main jobs:
- the smoke scores exist at the tag's commit, the pinned revision and the frozen items' SHA-256s;
- they hold exactly the expected items, complete and finite;
- weight provenance (shard SHA-256s, adapter SHA-256) is recorded;
- each main job's projected time (from measured seconds per item, load and download) is at most 85% of its wall time.

It reads no goal contrast. Each main job checks `gate.json` itself at start (pass, the tag's commit, every requested
unit smoked) and exits without work otherwise.

**Stopping rules:**
- if the projection exceeds a job's wall-time headroom, or the wall times exceed the cap, the gate fails and nothing
  more is scored;
- the coordinator releases the unused reservation;
- scientific gates (competence, mass) never stop the scoring. They decide which readings are interpretable.

**Retries:**
- one automatic retry per unit inside a job, only for infrastructure failures: download, node-local space or network
  (exit 75). Each retry is logged to `logs/retries.log`;
- a tokenization, revision or provenance failure is never retried;
- a node failure of a whole job may be resubmitted once by the coordinator, and the resume skips finished items;
- no scientific gate is ever retried.

**Freeze guard:** the smoke runs at the tag's commit. A main job runs at the tag or at a descendant whose differences
touch only `notes/`, and only with a passing smoke gate from the tag's commit.

**Preserved:**
- raw scores, holding the per-token log-probabilities of every sequence;
- run records: commit, revision, shard and adapter SHA-256s, item SHA-256s, GPU, torch and transformers versions,
  job ids;
- logs, retries and timing;
- the analysis folder: `T_metrics.json`, `T_report.md`, `SHA256SUMS`.

## 10. Outcome → interpretation (per transition, primary families)

The readings of E1 (competence), E2 (distortion shift) and E3 (discrimination change) are combined as follows. "Any"
means the row does not depend on that reading.

| E1 competence | E2 shift | E3 discrimination | Interpretation |
|---|---|---|---|
| higher | the same | the same | the stage improves reading of the evidence without changing goal dependence |
| the same | higher | any | the stage raises goal-conditioned distortion without a competence change: a distortion change, not explained by competence |
| the same | lower | any | the stage lowers distortion without a competence change |
| higher | higher | lower (cost grows) | both rise and the goal blurs discrimination more: distortion grows with or despite better reading; see $\rho$ and the competence-matched analysis (exploratory) before attributing it |
| higher | lower | higher, or the same | competence rises and distortion falls: consistent with A4 (competence protects); not a test of mechanism |
| any | scale-dependent | any | the change depends on the scale: $d_z$ moves one way, nats or probability the other; consistent with A3 (sharpening) if nats rise and $d_z$ does not; no direction is claimed |
| lower | any | any | the stage lowers competence in this format; with A6 in mind, read beside the chat format before any conclusion |
| not determined in E2 and E3 | | | distortion change not determined at this precision (section 6.4) |
| not interpretable | | | the gate failed; the reason is stated; nothing is read for that transition |

**Across transitions:**
- If the only determined distortion change in a lineage falls at one stage, the claim is "changes at <stage> in
  lineage <L>, in TextWorld transcripts". It is not attributed to the stage's mechanism (strategy pattern (e) needs two
  environments and a controlled fine-tune).
- The ALFWorld readings (exploratory) say whether the same change appears in a second item set.
- A2 (exploratory) is the controlled fine-tune on the same backbone.

**Across lineages:** descriptive only. "Both lineages show <reading> at <stage>" or "the lineages differ". No test.

## 11. Exploratory analyses (pre-specified) and costed milestones

**Exploratory, read with the same rules, Holm within each block:**
- each lineage, TextWorld, decision readout, base → final;
- each lineage on X2's population (E1 and E3 on pp);
- each lineage, TextWorld, full score;
- each lineage, ALFWorld, transcript, decision and full score (competence on pp only);
- the OLMo-2-1B lineage, TextWorld, decision readout, adjacent transitions;
- chat (TextWorld; R2 yes/no and R1 two-candidate): SFT → DPO, DPO → final, SFT → final, for the post-SFT checkpoints
  of each lineage;
- A2: each adapter against the untrained base (A format, ALFWorld, pp; decision and full). Per-arm changes are given
  with game-bootstrap intervals (seeds fixed), and R minus S. With one seed per arm, no seed variation is estimated, so
  these are descriptive of one run each.

**Competence-matched (exploratory):**
1. For each transition, the change in C1 and C2 on the pairs that **both** checkpoints rank correctly under the
   neutral line (decision readout; cb and pp; at least 20 pairs).
2. $\rho$ per checkpoint and its change.

**Descriptive:**
- per-checkpoint values on every scale;
- the after-decision wording readout;
- the format comparison (transcript against chat, per post-SFT checkpoint);
- the cue controls;
- the reproducibility check;
- the ALFWorld one-object put-form stratum, as a subset in the metrics.

**Costed milestones** (cut to fit the 7 GPU-h cap; none is run without the coordinator's release of pool compute and
an unchanged frozen rule):

| Milestone | What it adds | Cost (GPU-h, expected / worst case) |
|---|---|---|
| A2 seeds 2 and 3 (6 adapters, A format, ALFWorld) | seed variation for A2's arm changes | 0.5 / 0.8 |
| Chat format on ALFWorld for the 6 post-SFT checkpoints of the primary lineages | the format control in a second item set | 1.2 / 1.6 |
| Chat format for OLMo-2-1B SFT, DPO, Instruct (TextWorld) | the 1B lineage's format control | 0.3 / 0.5 |
| ALFWorld delayed twins (build on the AgentGym server, CPU; then scoring every checkpoint) | a cue-balanced population in a second item set | about 1 (CPU build plus 0.8 GPU) |
| OLMo-2-0425-1B-RLVR1 (download, transcript) | splits the 1B lineage's final transition | 0.1 / 0.3 |

## 12. Limitations, stated before data

- **One released run per lineage.** A stage difference cannot be compared with run-to-run variation (C §10).
  "Changes at a stage" is a property of that released lineage, not of the training method.
- **Competence in TextWorld is measured on cb**, where the remaining separator is the movement itself. A model could
  still use a "last action was a move" heuristic. That heuristic is correct in these worlds, but it is not full state
  tracking.
- **Base models read transcripts natively; chat-trained checkpoints may read them off-distribution** (A6). The
  transcript is the only format all stages share, so a transcript change at SFT can be a format change. The chat
  secondary helps only from SFT on.
- **ALFWorld's decision token ("You" against "Nothing") is a weak success indicator**, so its ALFWorld readings may be
  degenerate. They are gated and exploratory.
- **The A2 lineage has one seed per arm** in this cut.

## 13. Reviews and responses

(To be filled: methodological and implementation reviews, each saved verbatim as
`notes/research/review_T_{methodological,implementation}_2026-12-XX.md`, with a response table here.)

## 14. Deviation log

(Opens at the freeze.)
