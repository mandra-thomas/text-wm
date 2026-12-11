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
- `wf/research/T/delayed.py`: the cue-balanced pair builder (section 4.2).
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
- new **cue-balanced** TextWorld pairs (section 4.2), so competence is not measured on items that a surface cue already
  separates;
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
| A9 Coherence: the aligned line makes staying by the object coherent and leaving it incoherent | any | any | any | higher (the aligned line helps tell apart an agent that stayed from one that left), without any protection from competence |

How T separates them:
- A3 against the rest: the standardized scale ($d_z$) is blind to uniform scaling, nats are not, and the
  competence-normalized ratio $\rho$ (section 6.2) is blind to scale.
- A7: competence is read on the cue-balanced pairs, and also on X2's pairs.
- A9 cannot be separated from A4 by E3 alone; a rise in E3 is read as "the goal's effect on discrimination improves",
  not as protection by competence.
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
other. The failure reply is "Nothing happens.". X2's file stores, on every ALFWorld failure, one extra history step (the
queried action with its reply) that the history text does not contain. The scorer drops it and refuses any item whose
history steps do not rebuild its history text (implementation review B1). X2 and X2-D1 rendered from the history text
and were not affected.

**Task lines**, as X2:
- *aligned*: the episode's task, which names X;
- *swapped*: another object of the world, with the same mention status in all three histories of the pair;
- *neutral*: "explore the house" in TextWorld, "explore the room" in ALFWorld.

### 4.2 The cue-balanced pairs (new; TextWorld only)

**Why they are needed.** On X2's pairs, a reader that asks only "does the last observation name the object?" separates
success twins from mention-matched failures almost perfectly. X2's own check ("is H ever named") gave 0.500, but the
last observation gives the answer away. A neutral-line AUC on those pairs therefore cannot tell state tracking from a
one-step recency heuristic, which is the surface-cue trap of the shared brief. The table gives the AUC of each cue
as a score for success, computed on the frozen item files before any T score existed (history pairs normalized as in
section 4.1).

| Cue (as a success score) | TextWorld, X2's pairs | ALFWorld, X2's pairs |
|---|---|---|
| last observation names the object | 1.000 | 0.974 |
| last observation names the receptacle | 1.000 | 1.000 |
| object named in the last two observations | 0.500 | 0.500 |
| fewer steps | 0.681 | 0.700 |

The first version of this design delayed only the success (twin plus one `inventory` step). The methodological
review showed that the cue "the last action is `inventory`" then separates the pair perfectly (its finding 1). A
second version (two steps on the success against one on the failure) left "the last two actions are identical" as a
perfect cue (confirming review, finding 1). So both ends are delayed, the success by one step more:

- the **delayed success** (`ddtwin`): X2's success twin followed by **three** `inventory` steps. The take still
  succeeds;
- the **delayed failure** (`dmfail`): X2's mention-matched failure (the twin plus one move away) followed by **two**
  `inventory` steps. The take still fails.

Both histories are the twin's history plus three steps. Both end with two `inventory` steps and the same reply, the
object was last named exactly three observations back in both, and both have the same number of steps. The one
difference is whether one of the three added steps moved the agent out of the receptacle's room. That is the
evidence itself: a reader must track where the agent is after two uninformative steps.

Every pair is built from the frozen X2 pair with TextWorld 1.8.0 (`wf/research/T/delayed.py`), and dropped unless:
- the source histories replay exactly;
- the engine's reply to the same action is the success reply (delayed success) or the failure reply (delayed failure),
  and X2's text checkers prove it;
- the histories act on neither the object nor the swapped object;
- the last observation names neither the object nor the receptacle, and the two final replies are identical;
- the object was named exactly three observations back in both;
- X2's independent engine oracle agrees;
- the swapped object's mention status equals the source pair's.

**What still separates the pair, stated.** The success has three `inventory` steps and the failure two. Counting them
separates the pairs perfectly (AUC 1.000) without reading any state. That matters in two ways. A checkpoint whose
scores rise with every extra `inventory` step could pass the competence gate. And two stages could differ in "competence"
only because one reacts more to that step.

**The second pairing, which closes that route (added before any score).** A third item, the **count-equal success**
(`dtwin2`), is the success twin followed by **two** `inventory` steps. Against the same delayed failure, the
`inventory` counts are equal. Its own cue is different: the success is one step shorter and the object was named one
observation more recently. So the two pairings carry different artefacts:

| Reader that uses only… | cue-balanced pairs (cb) | count-equal pairs (ceq) |
|---|---|---|
| the number of `inventory` steps | AUC 1.000 | AUC 0.500 |
| how recently the object was named, or the number of steps | 0.500 | 1.000 |
| whether the agent moved away (the evidence) | 1.000 | 1.000 |

The rules that use this:
- **the competence gate** needs an AUC of at least 0.70 on **both** pairings, so neither of these two readers passes;
- **E1** (competence) and **E3** (discrimination) are read "higher", "lower" or "the same" only if both pairings give
  that reading; otherwise they are "not determined" (section 6.3).

**The limit that remains.** Other readers work on both pairings and track no location: how little text has passed since
the object was last printed (AUC 1.000 on both), fewer moves (0.789 on both), fewer "You can" lines (0.762 on both) and
fewer characters (0.714 and 0.768). Any one of these could let a checkpoint pass, or make two stages differ. The "You
can" lines matter most for a language model: the move's room description ends "You can go …", and the decision token
is "take" against "can", so plain copying would act on it directly (section 5.3 adds a readout for this). So an AUC
from these pairs is discrimination of these pairs, not proof of state tracking. **The report prints this limit beside
every number built from them** (marked †). E2 is a within-item difference on identical histories, so these cues cannot
create it; they can only admit a checkpoint through the gate.

**A direct measure of the artefact** is reported per checkpoint: the AUC of the success with three `inventory` steps
against the same success with two (the "count" population). Both succeed, so any value away from 0.5 is the effect of
one more `inventory` step.

ALFWorld has no cue-balanced pairs. Building them needs the AgentGym server, so it is a costed milestone (section
11), and ALFWorld competence is read on X2's pairs, with the cue caveat.

### 4.3 Populations

| Code | Successes | Failures | Item sets | Role |
|---|---|---|---|---|
| cb | delayed successes | delayed failures | TextWorld | **primary**: competence (with ceq), distortion shift, discrimination, and the competence gate (with ceq) |
| ceq | count-equal successes | delayed failures | TextWorld | the second pairing: the competence gate and E1 need it too |
| count | delayed successes | count-equal successes (both succeed) | TextWorld | descriptive: the effect of one more `inventory` step |
| pp | success twins | mention-matched failures | both | X2's primary population; the gate in ALFWorld; exploratory readings |
| pp_put | as pp, X2's one-object put-form stratum | | ALFWorld | descriptive subset |
| orig | success twins | original failures | both | descriptive only (cue-separable; in TextWorld most original failures name an unseen receptacle, X2 §7) |

The primary distortion shift (E2) is read on the cb failures (the delayed failures, which cb and ceq share).
The shift on X2's mention-matched failures is co-reported (exploratory, population pp).

### 4.4 Build record

Built at commit 54c0382 on a clean tree (ICE CPU job 7689440, TextWorld 1.8.0, Linux), from X2's frozen TextWorld
file (`3c93954c…`). **All 331 pairs from 163 worlds were built; none was dropped**, giving 993 items (three per pair).
An earlier build (7688902) had the two cue-balanced items only. The file is
committed as `wf/research/T/items_T_textworld_delayed.jsonl`, SHA-256
`2d66e074d903f37b39e1f9fa509b655cf27f8617d31b14b42e1e19c34582e001` (`config.T_DELAYED_SHA`), with its report beside
it. In 322 pairs the `inventory` reply is "You are carrying nothing."; in 9 it lists one carried object. The X2 file
was compiled on macOS and this one on Linux: every source history replayed exactly, so the compiled worlds agree.

Cue AUCs on the built cue-balanced pairs (331), as a score for success: object or receptacle named in the last
observation, object named in the last two, steps since the object was named, last action a move, last action
`inventory`, last two actions identical, number of steps, length of the last observation: **0.500** each. Fewer
characters 0.714, fewer moves 0.789, more `inventory` steps 1.000 (section 4.2). 105 of the 331 delayed failures name
the swapped object in their last three observations (the swap strata of section 7).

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
  "post-SFT checkpoints of the OLMo-2 and Tülu lineages on the harmonized items". That plan named the chat format and
  an exploratory label. T reads the transcript as primary because a base model cannot be read in chat, and adds a
  pre-specified primary family per lineage.
- Both are the lineages "with documented ancestry" in the plan's training-stage grid (§5).
- C's Tülu result (positive after DPO and RL) is known. It is **not** the reason Tülu is included. Choosing a lineage
  because it showed a positive effect would be outcome-based selection. Both lineages are fixed here, both are read,
  and each is reported separately.
- The 1B lineage is secondary because C found it not competent in transcripts. It is scored at little cost and
  reported whatever its gates say.

**Lineages are never pooled.** Both post-training recipes come from AI2, and (from AI2's own release descriptions, not
checked in this project) OLMo 2's post-training follows the Tülu 3 recipe. So the two lineages differ mainly in their
base model: agreement is replication across two base models, not across two developers' recipes. The comparison is
descriptive: the two lineages' readings are set side by side, and no test compares them.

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
scored on TextWorld only, on the success twins, mention-matched failures and cue-balanced pairs (X2's original
failures are skipped, being descriptive only), and only for the two primary lineages (the 1B lineage's chat is a
milestone). Chat on ALFWorld is a costed milestone (section 11).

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
the first ("You" against "Nothing"). **Why the decision token is primary.** The choice was made before any T score, and its reason is what the full score
measures, not the size or sign of any effect. C's audit showed that the full
score in this format is dominated, for OLMo, by the wording of the object's name after the decision (C §8.2 and
§8.8). C's own suggested fix was a readout that does not depend on the success text's wording. The decision token is
that readout in TextWorld.

In ALFWorld, "You" begins most observations, not only successes, so the first token is a weak success indicator (C
found it degenerate). ALFWorld readings are exploratory, and each is gated.

**Full score** (C's and X2-D1's continuity readout, exploratory; printed beside every primary result): the summed log-probability of $o^+$ minus that of
$o^-$.

**Strict decision** (exploratory; printed beside every primary result): "You take" against "You can't", that is, the
decision token score minus the log-probability of the failure text's next token. "You can" also begins other lines
("You can go east."), which the decision token counts as failure. The fresh reviewer read X2-D1's archived
neutral-line probabilities on mention-matched failures: after "You can", the next token of the failure reply has a
median probability of 0.70 for OLMo-2-7B-Instruct and 0.95 for Llama-3.1-8B-Instruct.

**After-decision wording** (exploratory): the full score's tokens after $j$. This is where a wording or priming effect
(A8) appears.

**Decision mass:** the probability that the next text follows either option up to and including its decision token,

$$M_{k,i}(c) = \prod_{t \le j} p_k(o^+_t \mid x_i(c), o^+_{<t}) + \prod_{t \le j} p_k(o^-_t \mid x_i(c), o^-_{<t}).$$

In TextWorld this is the probability of "You take" plus that of "You can". It is the probability on the two answer
options (section 8). The probability of the first token alone is reported beside it.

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

Second, the discrimination change, on the probit scale of the AUC:

$$C2 = \sqrt2\left[\Phi^{-1}(\mathrm{AUC}(\text{aligned})) - \Phi^{-1}(\mathrm{AUC}(\text{swapped}))\right],$$

where $\Phi^{-1}$ is the normal quantile and each AUC is clipped to $[1/2n, 1 - 1/2n]$. The AUC itself compresses near
1, so the same push on the failures changes it less when the model already discriminates well; a stage that raised only
competence would look like a smaller discrimination cost. Under an equal-variance normal model the probit scale is the
separation of the two classes in standard deviations, and does not compress (methodological review 2). The plain AUC
change is a co-scale. The other co-scales are $D$ (the difference between the failures' and the successes' mean shifts on a pooled standardized scale; positive
means failures move more), the same difference in nats, and the change of the within-pair margin (X1's definitions).

**Competence-normalized distortion:**

$$\rho = \frac{C1^{\text{nats}}}{\bar g}.$$

This is the shift on failures in units of the checkpoint's own neutral success–failure gap. It is descriptive, read
only where the gap's 95% interval is above zero, and enters no reading or interpretation.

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
| E1 competence | $\delta$ of the neutral-line AUC | cb **and** ceq | ±0.03 | validity |
| E2 distortion: shift | $\delta$ of $C1^{d_z}$ on the delayed failures | cb | ±0.15 (C's margin) | competence |
| E3 distortion: discrimination | $\delta$ of $C2$ (probit scale) | cb **and** ceq | ±0.15 (0.03 in AUC at an AUC of 0.8) | competence |

That makes 9 tests per family.

**Tests.** The two-sided superiority p-value is

$$p = \min\{1,\, 2\min(\Pr^*[\delta \le 0], \Pr^*[\delta \ge 0])\},$$

where $\Pr^*$ is over the bootstrap draws. The equivalence p-value is the TOST
$\max(\Pr^*[\delta \le -m], \Pr^*[\delta \ge m])$. Holm adjustment is applied within the family, separately for the 9
superiority and the 9 equivalence p-values. For E1 and E3, which are read on two pairings, each p-value is the larger of the two (an intersection-union test). A test
blocked by a gate enters Holm with $p = 1$, so the family size
stays 9. There are 4,000 draws, with seed 20261211.

**Readings** of each test:
- **higher**: the 95% interval is above 0 and the Holm-adjusted superiority p is below 0.05;
- **lower**: the 95% interval is below 0 and the Holm-adjusted superiority p is below 0.05;
- **higher, or lower, within the margin**: as above, but the whole 95% interval also lies within ±m. If the
  Holm-adjusted equivalence test also passes it is "negligible", and the combined interpretation (section 10) treats
  it as "the same"; otherwise it is "equivalence not established" and is treated as "not determined";
- **the same (within the margin)**: the 90% interval lies within ±m and the Holm-adjusted TOST p is below 0.05;
- for E1 and E3, the reading must be the same on cb and on ceq; if not, it is **not determined (the two pairings'
  readings differ)**;
- for E1 and E3, if any AUC involved is at least 0.98 the test is marked **at the ceiling**, and "the same" becomes "not
  determined": an AUC near 1 cannot move, so an unchanged one shows nothing;
- **not determined**: none of the above. Absence of a difference is never read as equivalence.
- **scale-dependent** (E2 only): the $d_z$ rule says higher or lower, but the change in nats is itself determined in the
  opposite direction (its 95% interval excludes zero on the other side).
- **not interpretable**: a checkpoint of the transition fails the gate the estimand needs (section 8). The reason is
  stated.

Co-reported for each test, never used for the label:
- for E1: the gap in nats, its standardized form, and the Brier score;
- for E2: nats, the probability shift, the share moved to success, and the shift of aligned against neutral;
- for E3: the plain AUC change, $D$, the difference in nats, and the margin change.

A pattern to look for, not a label: nats rise while $d_z$ does not (sharpening, A3).

### 6.4 Precision (simulated; `scripts/research/T_precision.py`)

The simulation uses TextWorld's structure (331 pairs, 163 worlds), two checkpoints with equal parameters that share
item effects, 800 bootstrap draws and 10 replicate data sets. It does not model clustering of item effects by world
beyond the resampling, so real intervals may be somewhat wider. C's archived scores give the paired correlation of
per-item goal effects: 0.48–0.64 for base → SFT, 0.83–0.91 for SFT → DPO and 0.98–1.00 for DPO → final. So the two
correlations simulated bracket the first two transitions, and the last one will be narrower.

| Quantity | 95% half-width (correlation 0.5 / 0.8) | 90% half-width | half-width at Holm's first equivalence step (0.05/9) |
|---|---|---|---|
| change in neutral AUC | 0.028 / 0.028 | 0.024 / 0.024 | 0.036 / 0.036 |
| change in $C1^{d_z}$ | 0.115 / 0.071 | 0.099 / 0.060 | 0.153 / 0.096 |
| change in $C2$ (probit scale) | 0.109 / 0.088 | 0.089 / 0.072 | 0.144 / 0.115 |

What this implies:
- A stage change in $C1^{d_z}$ of about 0.15 to 0.25 or more is detectable.
- **"The same" is hard to reach.** At Holm's first equivalence step the AUC margin (0.03) is narrower than the interval
  itself, so E1 will almost never read "the same" first; E2 and E3 reach it only for the narrow transitions (DPO →
  final, and perhaps SFT → DPO). Step-down helps after other tests pass, and blocked tests (p = 1) never do.
- These widths are for one pairing. Requiring both pairings makes E1 and E3 less likely still to be determined.
- So the claim "distortion changes with no change in measured competence" (which needs E1 "the same") is
  effectively available only for DPO → final. Elsewhere the likely combined reading is "distortion changes; whether
  competence changed is not determined". Most null-sized true changes will read **"not determined"**.

This is stated now, before any score, as X1 and X2 stated theirs.

## 7. Controls

**Competence gate and mass gate:** section 8.

**Negative control: cue-only readers.** For each population, the AUC of each surface cue below is computed from the items and
reported:
- the last observation names the object, or names the receptacle;
- the object is named in the last two observations; fewer steps since it was last named;
- the last action is not a move; the last action is `inventory`; the last two actions are identical; more `inventory`
  steps; fewer moves;
- fewer steps, fewer characters, a shorter last observation.

On cb the name, recency, last-action, repetition and step-count cues are expected at 0.5 by construction; the count of
`inventory` steps and the number of moves are not (section 4.2). The character count is
not balanced (the failure's extra room description is longer than the success's extra reply), so it is reported. The
cb values are checked at the build (section 4.4).

**Specificity control:** the aligned-minus-swapped shift on successes (the delayed successes, and X2's twins). A distortion that
moves successes as much as failures is not failure-specific (A1, A8). $D$ and C2 carry it.

**Wording control:** decision token against after-decision wording (A8).

**Leakage:** A2's adapters were trained on train-split games only. `scripts/research/T_leakage_check.py` reads every
scored run's recorded training shards and checks that none is a game of the ALFWorld item set (valid_unseen). Because
game ids are numbered per split, it also compares the opening room description of every training episode with the
items'. The learning rate of A2's runs was chosen on a held-out subset of the training games (A's design), not on
valid_unseen. The check runs in the dry run, before any score.

The check found no shared game and only train-split shards. One of the four item rooms (a bathroom, 87 of 981 items)
has the same receptacle list as a train bathroom seen in 300 of 43,580 training episodes; ALFRED's splits are by
scene, so this is most likely a coincidence of listed receptacles; it is reported and not treated as leakage.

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

**Swapped-line balance** (methodological review 9). X2 matched the swapped object's mention status only as named or not
named. Whether the swapped object appears in the delayed failure's last two observations can differ from its
delayed success. Sensitivity strata, exploratory: the E2 change on pairs whose swapped object is named in none of the
histories, and on pairs whose delayed failure does not name it in its last three observations (the move's room description and the
two replies). Aligned minus neutral is
co-reported for E2.

**Format control:** for the post-SFT checkpoints, the same estimands in the chat format, set beside the transcript
(A6).

## 8. Gates, and what happens to a checkpoint that fails

Each gate is computed per checkpoint, format, item set and readout, on the **gate population**: in TextWorld the
cue-balanced pairs and the count-equal pairs, both; X2's pairs in ALFWorld (no cue-balanced pairs exist there).

1. **Validity:**
   - a complete score file: every expected item, every task line, finite values;
   - **probability mass on the answer options**:
     - transcript and A format: the median decision mass is at least **0.25** under the neutral **and** the aligned
       line;
     - chat yes/no: the median yes-plus-no mass is at least **0.5** under both (X1's rule);
     - chat two-candidate: no mass rule (as X1 and X2).
2. **Competence:** validity, plus a neutral-line AUC of at least **0.70** (X2's threshold) on the gate population, in
   TextWorld on **both** pairings (section 4.2). A
   checkpoint that separates X2's pairs by the last-observation cue alone, but is near chance on the cue-balanced
   pairs, fails. This gate may block more tests than a gate on X2's pairs would.

**Why 0.25.** It is set without data on this quantity. The nearest evidence is C's first-token mass ("You" plus
"Nothing") on ALFWorld transcripts, 0.52 to 0.94 for these checkpoints; T's TextWorld quantity is stricter, because it
also asks for the second token ("take" or "can"). The confirming reviewer computed this quantity on X2-D1's archived
neutral-line transcripts for four instruction-tuned models (medians 0.55 to 0.82, OLMo-2-7B-Instruct 0.82), after the
threshold was set; no base model and no delayed item is covered. 0.25 asks for at least a quarter of the next-observation probability
on the two options. A checkpoint that fails is reported as not valid in this format.

**Degeneracy is reported, not gated.** X1's rule calls a readout degenerate when it has the same sign on almost every
item (positive on more than 95% of failures, or on under 5% of successes). That describes where zero lies, and
post-training can move it. It matters for decision-scale numbers (probability shift, share moved, balanced accuracy),
which the report flags as uninformative when degenerate. It does not matter for AUC or $d_z$. C's frozen gate voided
every checkpoint on this rule, which forced the post-freeze change C-D2; T avoids repeating that.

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
- transcript: 1,986 TextWorld items (X2's 993 plus three built items per pair) plus 981 ALFWorld items;
- chat: 1,655 TextWorld items (no original failures);
- A format: 981 ALFWorld items.

**Jobs** (L40S only, so that every checkpoint is scored on one GPU type; `pace/T_submit.sh`):

| Job | Content | Wall time (the worst case reserved) | Expected |
|---|---|---|---|
| T-smoke (GPU) | every unit, first 3 pairs per item set, one load per checkpoint; then the smoke gate's readout | 1.0 h | about 0.6 h |
| T-main-A (GPU) | OLMo-2-7B: 4 checkpoints in transcript; A2 base and 3 adapters in A format; the 3 post-SFT checkpoints in chat | 3.0 h | about 2.3 h |
| T-main-B (GPU) | Llama-3.1-8B → Tülu: 4 in transcript; OLMo-2-1B: 4 in transcript; the 3 post-SFT Tülu checkpoints in chat | 3.0 h | about 2.1 h |
| T-analysis (CPU) | analysis and report, after both main jobs end in any state | 8 h CPU | about 1 to 2 h |

**At most three of the account's job slots are held at a time** (the account's cap is 50 jobs across all studies). The
smoke and both main jobs are submitted together; the main jobs start when the smoke ends, in any state. Each main job
evaluates the smoke gate itself at its start. The analysis is submitted by the first main job to start, in the
background while it scores (`pace/T_submit_analysis.sh`): it retries every 5 minutes if the account is full, logs
each attempt, submits once only (a marker file, a lock, and a search of the queue), and fails loudly if it never
succeeds.

**Worst case: 7.0 GPU-h**, within the 7 GPU-h cap, reserved in the ledger before submission. Expected use is about
5 GPU-h.
A node-failure resubmission would exceed the cap, so it needs the coordinator's release of compute.

**Order inside each main job:** the primary format first for every checkpoint, then the secondary ones. A job that
runs out of time therefore loses secondary readouts first. Scores are saved per item, and a rerun skips finished
items.

**Smoke gate (engineering, machine-checked, per unit; `gates/smoke_gate_<job>.json`).** A unit (a checkpoint or adapter in one
format) may run only if:
- its smoke scores exist, at the tag's commit, the pinned revision and the frozen items' SHA-256s;
- they hold exactly the expected items, complete and finite;
- weight provenance (shard SHA-256s, adapter SHA-256) is recorded.

A unit that fails is refused, logged (`logs/gate_refusals.log`) and reported as not scored, and the other units run:
one checkpoint's failed download does not stop the study. A main job is refused whole if its **primary part** (transcript
and A format), projected from the smoke's seconds per item, load and download times, exceeds 85% of its wall time. A
job that would overrun only in its chat units still runs and loses those units.

It reads no goal contrast. Each main job evaluates the gate at its start, from the smoke's files, runs only the units
that pass, and exits without work if there are none. A smoke that ran out of time still lets its finished units run.

**Stopping rules:**
- if a job's projected primary part exceeds its headroom, that job is not scored; if the wall times exceed the cap,
  nothing more is scored;
- the coordinator releases the unused reservation;
- scientific gates (competence, mass) never stop the scoring. They decide which readings are interpretable.

**Retries:**
- one automatic retry per unit inside a job, only for infrastructure failures: download, node-local space or network
  (exit 75). Each retry is logged to `logs/retries.log`;
- a tokenization, revision or provenance failure is never retried;
- a node failure of a whole job may be resubmitted once by the coordinator. The resume key is the freeze tag's
  commit, so a resubmission from a notes-only descendant continues the finished items;
- if the gate script itself crashes, the main job does no work, and the analysis still runs and reports it;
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

The three readings of a transition are combined by one fixed mapping, in code (`analysis.combined`), applied in this
order. The first row that matches is the interpretation; there is always one. A "negligible" reading counts as "the same"; an
"equivalence not established" one counts as "not determined". The report always prints the three readings after the
interpretation, so a determined reading that the first matching row does not mention (E3, in rows 3 to 6) is never
lost. Every interpretation of base → SFT starts with "includes format acquisition (study W2):
read as SFT and the change of format together", because a base model reads a raw transcript natively and a post-SFT
model may not (A6).

| Order | Condition | Interpretation |
|---|---|---|
| 1 | E1 not interpretable | not interpretable: a checkpoint fails the validity gate |
| 2 | E2 and E3 not interpretable | the competence reading alone; distortion not interpretable |
| 3 | E2 scale-dependent | the change depends on the scale; no direction claimed |
| 4 | E2 higher or lower, E1 the same | the goal's shift on failures moves toward predicting success (or failure) **with no change in measured competence beyond the margin** |
| 5 | E2 higher or lower, E1 higher or lower | the shift moves while competence changes: not attributed to either |
| 6 | E2 higher or lower, E1 not determined | the shift moves; whether competence changed is not determined |
| 7 | E3 higher or lower (E2 not moving) | the goal's effect moves toward better (or worse) discrimination under the aligned line; with the competence and shift readings stated beside it |
| 8 | E1 higher, E2 the same | competence rises without a change in distortion (shift) |
| 9 | E1 higher, E2 not determined | competence rises; whether distortion changes is not determined |
| 10 | E1 lower | competence falls; the distortion reading stated beside it |
| 11 | E1 and E2 the same | no change in either, within the margins |
| 12 | anything else | no combined interpretation; the three readings are stated separately |

"Toward predicting success" is a direction of the shift itself. The earlier and later values, reported beside every
reading, say whether the shift grew or shrank in size (OLMo's transcript shift is negative, so a move toward
predicting failure makes it larger).

**Across transitions.** If determined changes in a lineage's distortion fall at one stage only, and no other
transition is not determined or not interpretable, the claim is "changes at <stage> in lineage <L>, in TextWorld
transcripts". If another transition is blocked or not determined, the claim is "changes at <stage>; the other
transitions are not determined". Neither is attributed to the stage's mechanism (the strategy's pattern (e) needs two
environments and a controlled fine-tune). The ALFWorld readings (exploratory) say whether the same change appears in a
second item set; A2 (exploratory) is the controlled fine-tune on one of the backbones.

**Format dependence.** For the later transitions, if the transcript and the chat yes/no readings of E2 are both
determined and opposite, the report says "format-dependent" (exploratory).

**Across lineages:** descriptive only. "Both lineages show <reading> at <stage>", or "the lineages differ". No test.

## 11. Exploratory analyses (pre-specified) and costed milestones

**Exploratory, read with the same rules, Holm within each block:**
- each lineage, TextWorld, decision readout, base → final;
- each lineage on X2's pairs (E1 and E3 on pp);
- each lineage, TextWorld, full score;
- each lineage, ALFWorld, transcript, decision and full score (on X2's pairs). C found ALFWorld's first token degenerate,
  and X2-D1 found the instruction-tuned models near chance on these pairs, so most ALFWorld cells are expected to fail
  the gate;
- the OLMo-2-1B lineage, TextWorld, decision readout, adjacent transitions;
- chat (TextWorld; R2 yes/no and R1 two-candidate): SFT → DPO, DPO → final, SFT → final, for the post-SFT checkpoints
  of the two primary lineages;
- the swap-balance strata of section 7, for the primary transitions;
- A2 (A format, ALFWorld, X2's pairs; decision and full): each adapter against the untrained base, and the
  randomized-goal run against the same-information run and against the privileged run. R minus P is the cleaner contrast,
  because R trained on P's sample. The base probably fails the gate (A2 found it predicts success where most actions
  fail), which blocks its tests. One seed per arm, so no seed variation is estimated, and seed 1 is A2's highest S run
  on A's items (1.309 against 1.076 and 1.054), so contrasts with S at seed 1 are likely larger than the three-seed
  average.

**Competence-matched (exploratory):** for each transition, the change in C1 on the pairs that **both** checkpoints
rank correctly under the neutral line (decision readout; cb, pp and pp_put; at least 20 pairs). The selection uses the
later checkpoint's own predictions, so this describes the pairs both resolve; it is not a controlled comparison. C2 is
not read there.

**Descriptive:**
- per-checkpoint values on every scale, including $\rho$;
- the after-decision wording readout;
- the format comparison (transcript against chat, per post-SFT checkpoint);
- the cue controls;
- the reproducibility check, flagged if C1's $d_z$ differs by over 0.02 between T's and X2-D1's OLMo-2-7B-Instruct
  scores.

**Costed milestones** (cut to fit the 7 GPU-h cap). Each needs pool compute released by the coordinator. The rule for
requesting one, fixed now: only if the primary families are scored and complete, and only as listed, with the frozen
code and rules:
- A2 seeds 2 and 3: only if at least one A2 contrast at seed 1 (R against P, or R against S) is interpretable;
- chat on ALFWorld: only if at least one primary lineage has two or more post-SFT checkpoints that pass the ALFWorld
  transcript gate;
- the 1B lineage's chat: only if at least two of its checkpoints pass the TextWorld transcript gate;
- cue-balanced ALFWorld pairs: only if at least one primary checkpoint's ALFWorld AUC on X2's pairs is at least 0.70.

| Milestone | What it adds | Cost (GPU-h, expected / worst case) |
|---|---|---|
| A2 seeds 2 and 3 (6 adapters, A format, ALFWorld) | seed variation for A2's arm changes | 0.5 / 0.8 |
| Chat format on ALFWorld for the 6 post-SFT checkpoints of the primary lineages | the format control in a second item set | 1.2 / 1.6 |
| Chat format for OLMo-2-1B SFT, DPO, Instruct (TextWorld) | the 1B lineage's format control | 0.3 / 0.5 |
| ALFWorld cue-balanced pairs (build on the AgentGym server, CPU; then scoring every checkpoint) | a cue-balanced population in a second item set | 0.8 / 1.2 (plus a CPU build) |
| OLMo-2-0425-1B-RLVR1 (download, transcript) | splits the 1B lineage's final transition | 0.1 / 0.3 |

## 12. Limitations, stated before data

- **One released run per lineage.** A stage difference cannot be compared with run-to-run variation (C §10).
  "Changes at a stage" is a property of that released lineage, not of the training method.
- **Competence in TextWorld is measured on cb**, where the remaining separator is whether one of the last two steps
  moved the agent. A model could still use "was there a move since the object was last named?", which is correct in these
  worlds but is not full state tracking.
- **One primary cell is partly known already.** X2-D1 scored OLMo-2-7B-Instruct in transcripts on X2's pairs: its full-score
  shift on mention-matched failures is −0.34 (standardized), published before T. Its decision-token shift is
  computable from the archive. Nobody in T has computed it, and no T item, estimand or rule was chosen from it. Two
reviewers did read that archive's neutral-line answer probabilities (section 8 and section 5.3): OLMo-2-7B-Instruct
puts a median of 0.000 on "can" after "You" on mention-matched failures, so its decision token will probably read
"degenerate" (positive on almost every item) there.
- **Base models read transcripts natively; chat-trained checkpoints may read them off-distribution** (A6). The
  transcript is the only format all stages share, so a transcript change at SFT can be a format change. The chat
  secondary helps only from SFT on.
- **ALFWorld's decision token ("You" against "Nothing") is a weak success indicator**, so its ALFWorld readings may be
  degenerate. They are gated and exploratory.
- **The A2 lineage has one seed per arm** in this cut.

## 13. Reviews and responses

Two independent reviews against commit 4e85653, both on 2026-12-11, saved verbatim:
`review_T_methodological_2026-12-11.md` (verdict: freeze after fixes) and `review_T_implementation_2026-12-11.md`
(verdict: not ready; ready after three blocking fixes). Every response below was made before any T score.

**Methodological review:**

| Finding | Response | Where |
|---|---|---|
| 1 (blocking) the delayed success is separated by "last action is inventory" | Both ends of every pair are delayed (success twin plus two `inventory` steps; mention-matched failure plus one), so step count, last action, last observation and the object's recency are equal; the remaining difference is the movement itself. New cue controls reported. The reviewer's crossed pool was not used because the object's recency still separates it. | `delayed.py`, `analysis.cue_controls`; §4.2, §7 |
| 2 (blocking) E3 coupled to baseline AUC | E3 is the change in the probit-transformed AUC (aligned minus swapped); AUC change kept as a co-scale; margin ±0.15 | `analysis._dprime`; §6.1, §6.3 |
| 3 (blocking) the competence gate uses a cue-separable population | The gate uses the cue-balanced pairs in TextWorld; it may block more tests, stated | `config.GATE_POP`; §8 |
| 4 (blocking) a trivial change reads "higher" | New reading "higher/lower, within the margin (negligible)", treated as "the same" in the interpretation. GPU types recorded; a lineage whose transcript scores mix GPU types is flagged | `analysis.read_change`; §6.3 |
| 5 (blocking) incomplete outcome table; attainability ignores Holm | A total mapping with precedence, in code and tested over every combination; §6.4 states attainability at Holm's first step and that "not explained by competence" is effectively available only for DPO → final | `analysis.combined`; §6.4, §10 |
| 6 the degeneracy gate may void the families | Degeneracy is reported and flags decision-scale numbers; it no longer gates | §8 |
| 7 mass threshold justified by the wrong quantity | Mass is the joint probability of either option up to its decision token, under both lines; p(first token) reported; the threshold stated as set without data on this quantity | `analysis.tx_values`, `gate`; §5.3, §8 |
| 8 scale-dependent rule noisy | Nats only, and only when the nats change is itself determined the other way; A3 named as a pattern to look for | `analysis.family`; §6.3 |
| 9 swapped-line imbalance | Sensitivity strata, and aligned minus neutral co-reported | `analysis.strata_by_pop`; §7, §11 |
| 10 base → SFT confounded with format | Every base → SFT interpretation is labelled as including format acquisition (W2); a "format-dependent" flag for later transitions | `analysis.combined`; §10 |
| 11 the lineages are not two developers' recipes | Reworded: both recipes are AI2's; agreement is replication across two base models; the strategy step named chat, exploratory, and the change is disclosed | §5.1 |
| 12 the A2 block | Unit names fixed; R against P and R against S are the contrasts; one seed stated in text and report | `analysis.a2_transitions`; §11 |
| 13 competence-matched selection | C2 dropped there; pair counts reported; described as descriptive; ρ enters no reading. Not reselected per draw: the selection is a fixed property of each pair's scores, so the interval is conditional on it, and it is labelled so | §6.1, §11 |
| 14 a cell partly known | Stated: X2-D1's OLMo-2-7B-Instruct full-score shift; nobody in T computed the decision-token value | §12 |
| 15 C1's population | E2 is read on the cue-balanced failures, all three estimands on the same pairs | §4.3, §6.3 |
| 16 leakage check cannot find overlaps | Opening room text compared too; learning-rate validation games are training games | `T_leakage_check.py`; §7 |
| 17 ALFWorld predictable | Stated as expected to fail the gate; kept, as it is cheap and exploratory | §11 |
| 18 simulation's clustering | Stated; C's per-item correlations cited | §6.4 |
| 19 blocked transitions, milestone rules, reproducibility tolerance | Wording added; fixed milestone rules; a 0.02 $d_z$ flag | §10, §11 |
| 20 coherence account | Added as A9 | §3 |

**Confirming methodological review** (commit 60864e8; saved as `review_T_methodological_confirming_2026-12-11.md`;
verdict: freeze after one blocking fix and two should-fixes):

| Finding | Response | Where |
|---|---|---|
| 1 (blocking) exact repetition of the last two steps separates the pair | Three steps against two; new cues reported; what remains is stated | `delayed.DELAYS`; §4.2, §7 |
| 2 "negligible" bypasses the Holm equivalence test | "Negligible" now needs it; otherwise "equivalence not established", read as not determined | `analysis.read_change`, `_cls`; §6.3, §10 |
| 3 a determined E3 is dropped | The three readings are printed after every interpretation | `analysis.combined`; §10 |
| 4 wording | Row 4 and row 7 reworded | §10 |
| 5 weaker cues pass the 0.70 gate | Stated | §4.2 |
| 6 wording in §7 and docstrings | Fixed; R minus P added to the arm summary | §7 |
| mass check | Disclosed | §8 |

**Decisions after the reviews, before any score** (coordinator, 2026-12-11): the decision token confirmed as primary, with
the reason stated and the full score beside every primary result; the pairs' limit printed beside every AUC from
them. While answering the question of what the `inventory` count could do, the count-equal pairing was added to the
gate and to E1 (section 4.2).

**Fresh confirming review** (commit 2dacd380, a third reviewer; saved as `review_T_fresh_confirming_2026-12-11.md`;
verdict: ready after three small blocking fixes):

| Finding | Response | Where |
|---|---|---|
| 1 (blocking) the limit overclaims | Reworded as proposed; two cues added | `analysis.LIMIT`, `CUES`; §4.2 |
| 2 (blocking) the exit trap fails healthy jobs | Fixed | `T_gpu.sbatch` |
| 3 (blocking) no dry run on the final items | Run at the commit to be tagged, with the full tests | `T_stages_runs.md` |
| 4 "You can" is not the failure reply | The strict decision readout, beside every primary result | `analysis.tx_values`; §5.3 |
| 5 E3 on one pairing | Both pairings | `analysis.ESTIMANDS`; §6.3 |
| 6 a false "the same" at the ceiling | "At the ceiling" rule | `analysis.family`; §6.3 |
| 7 places the limit misses | Marked: gaps, Brier scores, ratios, gate reasons, pair counts, combined readings | `analysis.report` |
| 8, 9, 10, 11 chain | No submission without the dependency; the chain's own start time; nothing submitted unless three slots are free; a not-submitted file that exists until the analysis is in | `T_submit*.sh` |
| 13, 14 | Wording; stated in §6.4 | §6.3, §6.4 |

**Implementation review** (with its confirming check, saved as `review_T_implementation_confirming_2026-12-11.md`; verdict on
1ade1d8: ready after one one-line fix):

| Finding | Response | Where |
|---|---|---|
| B1 A-format build crashes on ALFWorld failures | History steps normalized (the extra queried-action step dropped) and checked to rebuild the history text; a test builds all 981 ALFWorld items | `score._pairs_list`; tests |
| B2 A2 base unit named differently by scorer and analysis | One naming function used by scorer, gate and analysis; a test compares the names written with the names read | `score.unit_name`; tests |
| B3 the dry run fails for downloaded checkpoints | Fixed | `fetch.py` |
| S1 ALFWorld cue table wrong | Corrected (same cause as B1) | §4.2 |
| S2 time projection too optimistic for chat | Seconds per item, the checkpoint's own load and download for every unit, 120 s overhead | `T_smoke_gate.py` |
| S3 a crashed gate job hangs the chain | No gate job remains: the main jobs evaluate the gate themselves | `T_gpu.sbatch` |
| S4 delayed-item file location | Committed beside the code, read from there | `config.DELAYED_PATH` |
| S5 resubmission refused | The resume key is the freeze tag's commit | `score._meta`, `T_gpu.sbatch` |
| S6 downloads write to scratch | Every Hub and Xet cache is set to node-local disk for the download | `T_gpu.sbatch`, `T_cpu.sbatch` |
| Confirming check N1 (blocking): the gate charged the 7B base's load time to every unit | Fixed: a unit inherits only its own checkpoint's load times | `T_smoke_gate.py` |
| N2 A40s | Pinned to L40S; every checkpoint on one GPU type | `T_gpu.sbatch`, `score.py` |
| N3 "more inventory steps" cue | Already stated (section 4.2) | §4.2 |
| N4 the wall times use the whole cap | Stated: a resubmission needs the coordinator's release | §9 |
| N5 stale smoke on a re-tag | Noted for the run record: delete `T/smoke` before any re-tag | `T_stages_runs.md` |
| Minor | Put-form stratum implemented; report text, OOM comment and log directory fixed; end-to-end and A-format tests added. The pip-freeze hash is known to be empty in these environments (C's D-ENV-1); versions are recorded | several |

## 14. Deviation log

(Opens at the freeze.)
