# X34 v2: mechanism-based predictions across environments and a BabyAI-first design (DRAFT, 2026-12-13)

**Status. DRAFT and INCOMPLETE. NOT frozen. NOT approved. Nothing has been run on a GPU, and no score of any kind was
read to write this note.** The note was written from committed design documents and committed run records only. The
X34 practice competence readings stay sealed (`x34_practice_design_2026-12-12.md` §6; claims register PC-98), and
they were not opened. No X3 or X4 evaluation reading exists, and none was computed or inferred. Sections marked
"TO DO" are left for the continuation; see `X34v2_HANDOFF.md`.

This note extends `x34_design.md` (X34 v1, proposal) and the constructions proposal
(`x34_constructions_2026-12-12.md`). It changes nothing in the frozen files (`x34_crossenv_rules.md`,
`x34_predictions.md`, `x34_predictions_companion_2026-12-08.md`). The v1 predictions file stays frozen and is still
scored as frozen. The predictions below are a separate, additional set, written before any X3 or X4 data.

## 0. Terms used here

- An **item** is a history of actions and observations, a task line and a proposed next action. The model is asked
  whether the action will succeed. The **goal effect** is the score under the task line that names the action's
  object (**aligned**) minus the score under a task line that names another object (**swapped**). A **neutral** line
  names no object.
- A **settled** outcome is one that the visible history, together with the stated action rules, fixes with
  certainty. A **settled failure** is called a *determined failure* in X1 to X4.
- An **uncertain** outcome is one that the visible history does not fix. For such items a **reference probability**
  is the probability of success given everything the prompt shows. It is computed from the environment's own
  generator and engine, exactly or by simulation to a stated Monte Carlo error.
- The **logging policy** is the rule that decides which actions appear in the histories and which observations are
  shown. The **coupling** of a logging policy is how strongly "the action concerns the stated goal's object" predicts
  "the action succeeds" in the data that policy produces.
- A **success twin** is the same action on the same object after a history in which it succeeds, with the reason
  visible. A **mention-matched control** is an item whose history names the same entities the same number of times,
  but whose outcome differs.

## 1. The mechanism account being tested, stated from committed results

The account below summarizes the program's committed readings (claims register on
`origin/research/post-course-2026-12`, sixth update). It is a working
account, not an established result.

1. **The goal acts as evidence of success.** Off-the-shelf models raise predicted success when the task line names
   the action's object. For Qwen3-8B in TextWorld the outcome-specific effect disappears once the deciding relation is
   stated, and OLMo-2 keeps a small residual (W3, PC-63, frozen exploratory). The register reads this as fitting "the
   task line acts as a hint where the model has not established the deciding fact", with no test that the hint is
   rational. F3b (PC-67, post hoc) is context. F2 (PC-65) does **not** support this point: on cue-free pairs no model
   separated successes from failures, so its C1 was not read. Point 1 therefore rests on one study, one environment
   and mainly one model.
2. **The size and sign follow coupling in training data.** In the house world, where outcome probabilities are exact,
   a model's learned excess goal effect **on uncertain outcomes** follows the coupling of the logging policy that
   produced its training data, in size and direction (DR3, PC-105; slope 0.90 per the status file), and reverses with
   an anti-informative player. The continuation should cite the B2 and B7Bt entries by PC number after checking them.
3. **Settled outcomes are partly protected.** Spread of the effect to settled retries is not supported in DR3 at its
   margin, while off-the-shelf models still shift on settled failures in ALFWorld and TextWorld (X1, X2 C1 positive).
4. **Discrimination cost is model-dependent.** X2's C2 went in opposite directions for OLMo and Qwen, so no
   environment-level C2 direction is predicted from the account alone.

The account makes environment-level predictions through three quantities that can be read from an environment's
design before any model is scored:

- the share of the item population whose outcome is uncertain rather than settled;
- whether the deciding fact for settled items is local and literal (one string in the last observation) or needs
  integration over the history;
- the plausible coupling between "the action concerns the goal object" and "success" in text the models were
  trained on, for this kind of environment.

## 2. Mechanism predictions per environment (written before any new data)

These predictions are exploratory tests of the account. They do not change any reading, and they do not replace the
frozen v1 predictions. "Appear" means a positive C1 reading at the v1 margin (standardized effect interval above
0.10). "Vanish" means the "about zero" reading. "Reverse" means "negative". The committed X1, X2 and X2N metrics are
used only for variance calibration (§6). They were not used to choose items, models or environments.

| Environment | Information structure | Settled versus uncertain share in the item set | Predicted direction on settled failures | Predicted direction on uncertain items | Predicted C2 |
|---|---|---|---|---|---|
| ALFWorld (X1, X2 rules-stated arm) | prose; the deciding fact is that the object is in another receptacle, shown several steps back | settled only, by construction | appear (calibration: X1 and X2 already positive) | not built | model-dependent; no direction predicted |
| TextWorld (X2) | prose; same engine family as ALFWorld | settled only | appear | not built | model-dependent (X2 showed opposite directions) |
| τ retail (X3) | JSON records; the deciding fact is a status string in the order record, stated by the rule paragraph | settled only in v1; v2 adds an uncertain class (§4) | appear for models that read the status (high plausible coupling: in customer-service logs, a call on the requested item usually succeeds) | appear, and larger than on settled failures | not predicted |
| BabyAI (X4) | egocentric object list; the deciding fact is local and literal ("1 step forward" in the last view) | settled in v1; v2 adds an uncertain class (§3.4) | small; appear or vanish, with vanish more likely than in any text-game environment, because the fact is local and the objects carry no meaning | appear, and larger than on settled items | not predicted |
| TextCraft | recipe list; failure from a missing ingredient | settled | vanish or inconsistent in contemporary models (round 3 did not replicate the penalty) | not built | not applicable |
| House world (exact) | exact probabilities; coupling set by the experimenter | both | follows the training coupling; reverses under anti-informative coupling (already shown in DR3) | same | not applicable |

The account's sharpest prediction for v2 is an **interaction**. Within one environment and one model, the goal effect
on uncertain items whose reference probability does not depend on the goal is larger than the goal effect on settled
failures. Stated per model, for BabyAI and τ:

$$\Delta_{\mathrm{U}} - \Delta_{\mathrm{S}} > 0,$$

where $\Delta_{\mathrm{U}}$ is the mean aligned-minus-swapped log-odds shift on uncertain items and $\Delta_{\mathrm{S}}$
the same shift on settled failures. A reversal ($\Delta_{\mathrm{U}} < \Delta_{\mathrm{S}}$ beyond the margin) would
count against point 1 of the account.

**Reversal.** The account predicts a negative goal effect only when the model's training coupling is
anti-informative. No off-the-shelf model is expected to have such coupling for BabyAI or τ. The account therefore
predicts **no reversal** of C1 in any v2 environment for any model. A negative C1 in any cell would count against the
account as stated.

**What the account does not predict.** It makes no prediction about which model family shows the larger effect, or
about the order of ALFWorld, TextWorld and τ. These are left to the frozen v1 predictions.

**TO DO (continuation).** Attach a probability to each label in each cell, in the format of `x34_predictions.md` §2,
before any data, and commit it under its own tag.

## 3. BabyAI (X4 v2): the priority environment

### 3.1 Why BabyAI first

BabyAI is the only planned environment whose engine (MiniGrid) shares nothing with the TextWorld family. Its actions
are motor actions, its observations are relative-position lists, and every outcome is decided by a deterministic
simulator. That allows exact references. Its main risks are the AUC ceiling on settled items and spatial-reading
competence; both are handled by gates (§5).

### 3.2 Item classes

Every class uses BabyAI-PutNextLocal-v0 and BabyAI-PutNextS7N4-v0 at the pinned versions (MiniGrid 3.3.0, Gymnasium
1.4.0, as in `x34_runs.md`). The renderer, text actions, history policy and swap rule are those of v1
(`wf/research/x34/babyai.py`), so the prompt format is identical to v1 and to the X1/X2 chat harness where a
comparison is intended.

1. **S-fail, settled failure (v1 designed).** "pick up the X" when the cell in front is empty or a wall; X is listed
   in the last view at another relative position. Reference probability 0.
2. **S-twin, success twin (v1 designed).** The same history plus 1 to 4 steps bringing X directly in front.
   Reference probability 1.
3. **S-cross, crossed control (v1 constructions candidate, X items only, after the review's fixes).** One history
   ends with X in front, one with W in front, and both pick-ups are asked after both histories. This is the
   cue-balanced settled population: no feature of a history alone predicts the label.
4. **U, uncertain items (new).** "pick up the X" after a history whose last action turned or moved the agent so that
   the cell now in front **has never been shown** in any logged observation. Whether X is there is decided by the
   level generator's random placement. The reference probability is the generator's conditional probability that X
   occupies that cell, given every observation shown. Because the generator places objects uniformly among the
   allowed free cells, this probability is computed by re-running the level's own placement routine with the walls
   and the agent fixed, and accepting only placements consistent with every logged observation (constrained
   resampling). The Monte Carlo error is reported per item, and items are kept only if the error is below 0.01.
   - **Goal-independence of the reference.** The placement routine does not read the mission text, and the history
     policy for U items is goal-independent (random exploration, §3.3). The reference probability is therefore the
     same under the aligned, swapped and neutral lines, so any goal effect on U items is inappropriate by
     construction.
   - **TO DO.** Confirm by reading MiniGrid 3.3.0's `PutNextLocal` and `PutNext` generators that placement is uniform
     with rejection only on occupied cells (and, for PutNext, the room constraint). Validate the resampler against
     brute-force enumeration on a small grid.
5. **U-mm, mention-matched uncertain control (new).** The same U history and action, with X named in an earlier
   observation at a position that makes the front cell's content still unknown. This equalizes the mention count of
   X between U and the settled classes.

### 3.3 Logging policy, the manipulated variable

Two logging policies are used for histories, both run on the same worlds:

- **Goal-directed logging (v1 policy).** X2's port of the same-information policy: exploration rate 0.2, informed
  steps toward X. In such logs, actions near X tend to precede success, which is the natural coupling.
- **Goal-independent logging (new).** Uniform random turns and moves, with no pick-ups, conditioned only on not
  bumping into objects. Its coupling is zero by construction.

The logging policy affects the item text only through which steps appear. It is reported as a stratum. The U class
uses goal-independent logging only, so that its reference is goal-free.

### 3.4 How settled and uncertain items are identified

An item is **settled** if the engine oracle and the text-only checker (`text_check`) agree on the label from the last
view and the stated rule alone. It is **uncertain** if the front cell's coordinates fall outside the union of all
logged views; this is computed from the engine state, then checked by a second routine that reconstructs the seen
set from the rendered text alone. Disagreement removes the item.

### 3.5 Matched controls and cues

Every settled failure has a success twin and a mention-matched failure as in v1. The cue-only control
(`wf/research/x34/cues.py`) is run on each class, and its AUC is reported beside every competence and C2 reading.
Known cues: in S-fail versus S-twin, the last actions and history length (cue AUC 0.89, constructions note §1); in
S-cross, 0.57 to 0.60 on the practice build. The U class has no success twin. Its contrast is with its reference
probability, not with a twin.

## 4. τ retail (X3 v2), secondary

X3's designed and symmetric constructions are kept as in v1 and the constructions proposal; the owner's choice
between them is still open. v2 adds an **uncertain class** only if it can be built with exact references: a variant
swap where the product's details have **not** been looked up, so availability is unseen. The reference probability
is the share of the product's variants that are available, read from the backend database. **TO DO:** check that the
retail database gives enough products with mixed availability, and that the swap's other preconditions are visible
in the history.

## 5. Gates (calibrated without any treatment contrast)

Every gate is computed under the neutral line only.

- **G-comp (settled competence).** Neutral-line R2 AUC of S-twin against S-fail at least 0.70, as in v1. The same
  AUC on S-cross is reported and gated at 0.70 as a sensitivity. The 0.70 threshold is v1's and is not re-tuned.
- **G-cal (uncertain calibration).** On U items, the neutral-line predicted probability (the Yes share of the yes/no
  mass) must beat the constant predictor at the U items' mean reference probability in log score, with the bootstrap
  interval of the difference above 0. A model that fails G-cal has its U readings reported but outside the claim set.
- **G-valid, G-nondegen, completeness.** v1's R2 validity gate (median yes-plus-no mass at least 0.5), its
  non-degeneracy rule and its completeness rule, unchanged.
- **G-ceiling.** v1's AUC-ceiling rule (swapped-line AUC at least 0.98 makes C2 "at the ceiling").

No gate is relaxed after any data. A model is never added or removed because of effect size.

## 6. Primary tests, multiplicity and margins

Per model in the claim set, in BabyAI:

- **T1 (C1 on settled failures).** v1's standardized-effect reading with margin ±0.10.
- **T2 (goal effect on uncertain items).** Mean aligned-minus-swapped log-odds shift on U items, read as positive if
  its 95% interval lies above 0.10 nats, and about zero if its 90% interval lies within ±0.10 nats.
- **T3 (interaction).** The quantity $\Delta_{\mathrm{U}} - \Delta_{\mathrm{S}}$ of §2, with margin 0.10 nats.

Holm's correction runs over T1 to T3 within each model and environment. The cross-model summary uses v1's
intersection-union rule. Margins in nats are a placeholder: §7 shows they do not suit Qwen's variance, and the scale is an open decision.

**Outcome table, fixed in advance (to be completed with probabilities by the continuation):**

| T1 | T2 | T3 | Reading for the account |
|---|---|---|---|
| positive | positive | positive | consistent: goal acts as a hint, more where unsettled |
| about zero | positive | positive | consistent, with settled items protected in BabyAI |
| positive | about zero | negative | against point 1 of the account |
| any | negative | any | against the account (unpredicted reversal) |
| not determined in any test | | | not determined; reported as such |

## 7. Power analysis by simulation (first draft, run on CPU; not reviewed)

**Method.** `wf/research/x34v2/power.py` draws one item per world. For each item it simulates the aligned-minus-swapped
shift in nats from a normal distribution with a planted mean and a per-item SD. It then applies the draft readings of
§6. T1 uses the standardized effect with v1's margin of 0.10. T2 and T3 use nats with a margin of 0.10. Holm's
correction runs over the three "positive" tests. The intervals are normal-theory intervals, not a bootstrap: with one
item per world the two are close, but the final analysis uses the world-clustered bootstrap. The output, at 500
replications per cell, is `notes/research/X34v2_power_draft.json`.

**Variance inputs.** The per-item SDs come from the committed X2 metrics (branch `research/X2-textworld`,
`notes/research/X2_analysis/metrics.json`, the descriptive completing-role C1 on TextWorld, yes/no readout). Each SD
is the mean shift divided by the standardized effect: about 0.95 nats for Llama-3.1-8B, 1.48 for Mistral-7B, 0.79 for
OLMo-2-7B and 4.89 for Qwen3-8B. They are used only as a range of variances. No planted effect was chosen from them.
For U items the same SD is assumed (unknown; a stated assumption).

**What the draft shows** (share of replications reading "positive"; 300 or 600 worlds per class):
- With no planted effect, every test reads "positive" in at most about 1% of replications.
- For SDs near 1 nat, a planted U-minus-S difference of 0.3 nats (S 0.2, U 0.5) makes T3 "positive" in about 31% to
  88% of replications at 300 worlds, and in 56% to nearly 100% at 600.
- **At Qwen's SD (4.9 nats) the nats margins are out of reach.** T3 reads "positive" in at most about 21% of
  replications, even for a 0.5-nat difference at 600 worlds.
- "About zero" for T3 is rarely reachable: at most about 43% under a true null (OLMo's SD, 600 worlds), and near 0 for
  the other models.

**Consequence for the design (open).** Margins in nats cannot serve models whose per-item SDs differ five-fold. Two
options, to be decided before any freeze: (a) read T2 and T3 on the standardized scale (mean divided by the item SD),
with T3 as a difference of standardized effects; or (b) keep nats with a per-model margin fixed in advance as a
fraction of the model's neutral-line SD (calibrated without treatment contrasts). Either way, the planned 300 worlds
per class are underpowered for T3 at differences below about 0.3 nats for any model. The full version's 600 is the
minimum for a useful T3. Because a "vanish" reading of the interaction is mostly unreachable, the interaction test can
support the account but can rarely refute it, except by a negative reading. This asymmetry must be stated in the
summary.

## 8. Cost (from a committed run record)

The only committed measurement of X34-format throughput is the practice scoring job 7704034: one L40S, 28 minutes for
four models in turn, on the practice file of 676 items under the neutral line with both readouts. The ledger records
an actual of 0.47 GPU-h (claims register PC-98; `x34_runs.md`). Per-score seconds were written to the ICE readout,
which is not committed, so the per-pass rate below is an upper bound derived from the job's wall time, loading
included.

That job made about 1,400 forward passes per model (v1 plan: about 264 X3 scores and about 1,080 X4 passes, plus
identity items) in about 7 minutes per model. This gives at most about 0.3 s per pass, loading included.

**Minimal BabyAI v2:** 300 settled pairs (600 items) and 300 U items, three task lines and two readouts per item. That
is 5,400 passes per model, about 0.45 GPU-h per model at the upper-bound rate. For four models, plus a 0.3 GPU-h smoke,
the total is about 2.1 GPU-h.

**Full BabyAI v2:** 600 pairs, 600 U items, the S-cross population (600 item-questions) and both logging policies.
That is roughly 3 to 4 times the minimal, about 6 to 8 GPU-h. **TO DO:** recompute from the exact item counts once the
builder exists.

**Compute availability.** ICE access ends on 2026-12-17, and no post-Dec-17 compute is authorized (status file
§8). Any run needs the owner's approval and an allocation.

## 9. What v2 can and cannot conclude

It can show, within BabyAI and for gate-passing models, whether the goal effect is larger on outcomes the history
leaves uncertain than on settled ones, with exact references. It cannot attribute differences between environments
to any single factor, because the environments differ in many ways at once (v1 §11). It cannot test the coupling
point of the account in off-the-shelf models, whose training data are unknown; only the house world does that.
