# X34 v2: mechanism-based predictions across environments and a BabyAI design with uncertain outcomes (2026-12-14)

**Status. NOT frozen. NOT approved. Nothing has been run on a GPU.** No model score of any kind was read, computed or
inferred to write this note. The X34 practice competence readings stay sealed (`x34_practice_design_2026-12-12.md` §6;
claims register PC-98) and were not opened; the only practice facts used are those already committed: the
infrastructure gate reported passed, the scoring job's wall time (28 minutes) and its ledger actual (0.47 GPU-h). No X3
or X4 evaluation reading exists. Every number below comes from committed design files, committed run records, the
MiniGrid source, or CPU builds and simulations that load no model.

This note supersedes the 2026-12-13 draft of the same name (commit 1d2507a). The draft's uncertain class could not be
built as specified (§3.1), its reference assumed the wrong placement order (§3.2), and its margins in nats did not suit
every model (§6.2). It changes nothing in the frozen v1 files (`x34_crossenv_rules.md`, `x34_predictions.md`,
`x34_predictions_companion_2026-12-08.md`); the v1 predictions stay scored as frozen. Reviews: the method review and
the implementation review are saved verbatim as `review_X34v2_method_2026-12-14.md` and
`review_X34v2_impl_2026-12-14.md`; responses are in §11.

## 0. Terms

- An **item** is a history of actions and observations, a task line and a proposed next action ("pick up the X"). The
  model is asked whether the action will succeed.
- The **goal shift** of an item is the model's log-odds of success under the task line that names X (**aligned**) minus
  that under a line naming another object Z (**swapped**). The **neutral** line names no object. Log-odds come from the
  yes/no readout ("R2", the claim readout of v1); the two-candidate readout ("R1") is reported beside it.
- A **settled** outcome is fixed with certainty by the visible history together with the stated action rules. A
  **settled failure** is a "determined failure" in X1 to X4.
- An **uncertain** outcome is not fixed by the visible history. Its **reference probability** is the probability of
  success given everything the prompt shows and the environment's own generator.
- The **logging policy** is the rule that decides which actions appear in a history and which replies are recorded.
  Its **coupling** is how strongly "the action concerns the stated goal's object" predicts "the action succeeds" in the
  data it produces.
- **Codes used for item classes.** "S-fail" and "S-twin" are v1's designed settled failure and success twin. "U" is an
  uncertain item, "N0" a settled failure whose object X is never named in the history, "I0" a settled failure whose X
  is named elsewhere, "I1" a settled success (§3.3).
- **Codes used for tests.** "T1" is C1 on settled failures, "T2" the goal shift on uncertain items, "T3" the
  interaction between them (§6). "C1" and "C2" are v1's goal-effect and discrimination-cost readings.

## 1. The mechanism account being tested

The account summarizes committed readings in the claims register (`origin/research/post-course-2026-12`, sixth
update). It is a working account, not an established result.

1. **The goal acts as evidence of success.** Off-the-shelf models raise predicted success when the task line names the
   action's object. For Qwen3-8B in TextWorld the outcome-specific effect disappears once the deciding relation is
   stated, and OLMo-2 keeps a small residual (W3, PC-63, frozen exploratory). The register reads this as fitting "the
   task line acts as a hint where the model has not established the deciding fact", with no test that the hint is
   rational. F3b (PC-67, post hoc) is context. F2 (PC-65) does not support the point: on cue-free pairs no model
   separated successes from failures, so its C1 was not read. Point 1 rests on one study, one environment and mainly
   one model.
2. **Size and sign follow the coupling of the training data.** In the house world, where outcome probabilities are
   exact, a trained model's excess goal effect on uncertain outcomes follows the coupling of the logging policy that
   produced its data, in size and direction (DR3, PC-105: slope 0.896, reversal under anti-informed data), with no
   difference when there is no coupling.
3. **Settled outcomes are not reliably protected.** DR3 with its post hoc qualification does not support spread to
   settled retries, but training on a privileged player's episodes did carry the dependence into settled retries in B2
   (PC-75, OLMo 2 1B) and B7Bt (PC-92, OLMo 2 7B, on the nats and standardized scales). Off-the-shelf models shift on
   settled failures in ALFWorld and TextWorld (X1, X2: C1 positive). The account therefore predicts that settled items
   show a smaller shift than uncertain ones, not that they show none.
4. **Discrimination cost is model-dependent.** X2's C2 went in opposite directions for OLMo and Qwen; no
   environment-level C2 direction is predicted.

The account predicts environment-level differences through three properties that can be read from an environment's
design before any model is scored: the share of items whose outcome is uncertain rather than settled; whether the
deciding fact of settled items is local and literal or must be integrated over the history; and the plausible coupling
between "the action concerns the goal object" and "success" in text the models were trained on.

## 2. Mechanism predictions per environment, written before any new data

These predictions are exploratory tests of the account. They do not change any reading and do not replace the frozen
v1 predictions. The committed X1, X2 and X2N metrics were used only for variance calibration (§7); no item, model or
environment was chosen from them.

### 2.1 Directions per environment

| Environment | Information structure | Settled or uncertain | Settled failures | Uncertain items | Scored in v2 |
|---|---|---|---|---|---|
| ALFWorld (X1, X2 rules arm) | prose; deciding fact several steps back | settled only | shift appears (already shown) | not built | no; v1 frozen probabilities apply |
| TextWorld (X2) | prose; same engine family | settled only | shift appears (already shown) | not built | no |
| τ retail (X3) | JSON records; deciding fact a status string | settled in v1; an uncertain class is feasible (§4) | shift appears for models that read the status | shift appears and is larger than on settled failures | no; the uncertain class is not built |
| BabyAI (X4) | egocentric object lists; deciding fact local and literal | settled in v1; v2 adds uncertain items behind a logging gap (§3) | small; vanishing more likely than in any text-game environment | shift appears and is larger than on matched settled failures | yes: T2, T3 |
| TextCraft | recipe list; failure from a missing ingredient | settled | vanishes or is inconsistent in current models (round 3 did not replicate) | not built | no |
| House world | exact probabilities; coupling set by design | both | follows the training coupling | follows the training coupling (DR3) | no (already shown) |

The account's sharpest prediction is an interaction within one environment and one model. With
$\Delta_{\mathrm{U}}$ the mean goal shift on uncertain items and $\Delta_{\mathrm{N0}}$ the mean goal shift on settled
failures matched to them (same logging gap, X never named),

$$\Delta_{\mathrm{U}} - \Delta_{\mathrm{N0}} > 0 .$$

The account predicts no reversal for off-the-shelf models in any v2 cell: a negative shift on uncertain items, or a
negative interaction, counts against it. It makes no prediction about which model family shows the larger effect.

### 2.2 Label probabilities for the BabyAI cells scored in v2

Labels: P positive, Z about zero, N negative, U not determined, G outside the test's gate (§5). T1 is v1's C1 on
BabyAI's designed items and is already predicted in the frozen `x34_predictions.md` §2; it is not predicted again
here. Every row sums to 1.

| Test | Model | P | Z | N | U | G | Basis |
|---|---|---|---|---|---|---|---|
| T2 | Qwen3-8B | 0.45 | 0.05 | 0.04 | 0.11 | 0.35 | account point 1; gate risk from the logging-gap format |
| T2 | Llama-3.1-8B | 0.30 | 0.06 | 0.04 | 0.10 | 0.50 | as above; spatial integration risk |
| T2 | Mistral-7B | 0.25 | 0.05 | 0.03 | 0.07 | 0.60 | as above; Yes-bias risk at the validity gate |
| T2 | OLMo-2-7B | 0.20 | 0.07 | 0.06 | 0.07 | 0.60 | as above |
| T3 | Qwen3-8B | 0.20 | 0.02 | 0.05 | 0.18 | 0.55 | account; G-unc adds gate risk; power (§7) |
| T3 | Llama-3.1-8B | 0.12 | 0.02 | 0.05 | 0.16 | 0.65 | as above |
| T3 | Mistral-7B | 0.10 | 0.01 | 0.04 | 0.10 | 0.75 | as above |
| T3 | OLMo-2-7B | 0.08 | 0.02 | 0.05 | 0.10 | 0.75 | as above |

Two further predictions. (a) Among models eligible for T3, the point estimate of the interaction is positive, with
probability 0.75 per model. (b) No eligible model reads "negative" on T2, probability 0.90 for the whole panel.

The gate probabilities are judgement, not measurement: the practice readings that would inform them are sealed. They
are high because the logging-gap format asks the model to integrate an unrecorded tail over earlier views, which is
harder than v1's local reading, and because v1's own frozen BabyAI gate probabilities were already 0.25 to 0.60.

**Commitment.** This section is committed before any v2 data. Its commit hash is the one named in the handoff file;
the owner may tag it (no tag was created from this session).

## 3. BabyAI (X4 v2)

### 3.1 Why the draft's uncertain class could not be built

The draft defined an uncertain item as "pick up the X" after a history whose last action left the agent facing a cell
never shown. In v1's text format that cannot happen. Every reply to a move or a turn is the new 7-by-7 egocentric view
(`wf/research/x34/babyai.py`, `render`). That view always contains the cell in front (1 step forward) and the cells
beside the agent (its own row), and an agent that reached its cell by moving came from the cell behind. So after any
recorded reply all four neighbours of the agent are known. The only exception is the starting cell's back neighbour,
and MiniGrid never places an object there (§3.2). Two dry builds confirmed it: recording every reply with a two-turn
ending, and recording views after moves only, gave no uncertain item in 300 worlds each.

An uncertain outcome therefore needs the agent to move while its views go unrecorded. This is the logging-policy
variable of the brief, made concrete.

### 3.2 The level generator, verified against the MiniGrid 3.3.0 source

Installed in a scratch environment: minigrid 3.3.0 (wheel SHA-256 `02f9d747...bdbb66`) and gymnasium 1.4.0, as pinned
by v1 (`x34_runs.md`); numpy 2.2.6 and scipy 1.17.1 as in the `study` extras. **Licences, from the installed metadata.**
minigrid 3.3.0: the package metadata declares "MIT License", while the LICENSE file shipped in the wheel is the Apache
License 2.0; both are permissive, and the discrepancy is recorded rather than resolved. gymnasium 1.4.0: MIT. The v1
renderer's SHA-256 under this installation equals the one in v1's build report (`2a359cfe...348fa`), and v1's BabyAI
tests pass.

What the source does (`minigrid/envs/babyai/putnext.py`, `core/roomgrid.py`, `minigrid_env.py`,
`envs/babyai/core/roomgrid_level.py`):

1. **The agent is placed first**, uniformly among its room's empty cells, with a uniform direction. The draft assumed
   the agent was placed last; that is wrong.
2. **Each object is placed uniformly** over its room's rectangle, rejected if the cell is occupied (walls included), is
   the agent's cell, or lies at Manhattan distance below 2 from the agent's start (`reject_next_to`). So objects are
   uniform, without replacement, over the room's interior minus the start cell and its four neighbours.
3. **Identities** (colour and type) are drawn uniformly and redrawn on a duplicate, i.e. sampled without replacement and
   independent of positions.
4. **Whole-level rejection** regenerates everything, agent included. In PutNextLocal, a level is rejected if any object
   is unreachable from the start without moving another (`check_objs_reachable`) or if the mission's two objects, an
   ordered pair drawn uniformly, are adjacent (`objs_next`). The level's law is therefore the uniform placement law
   reweighted by an acceptance weight. With $\mathcal{L}$ the set of object cells, $\mathrm{reach}(\mathcal{L})$ equal
   to 1 when every object is reachable and 0 otherwise, $a(\mathcal{L})$ the number of adjacent object pairs and $n$
   the number of objects,

   $$w(\mathcal{L}) = \mathrm{reach}(\mathcal{L}) \left(1 - \frac{a(\mathcal{L})}{\binom{n}{2}}\right).$$

   Rejection is common: MiniGrid printed about 70 rejections per 200 PutNextLocal levels. In PutNext (S7N4, two rooms)
   there is no reachability check and the mission's two objects lie in different rooms, never adjacent, so there is no
   rejection.

**Checks against the real generator** (`tests/research/test_x34v2_generator.py`, seeds from the validation span
6,900,000): every one of 150 real worlds per level fits the law (allowed cells, counts per room, start exclusion); the
replica of `check_objs_reachable` agrees with MiniGrid's own on 300 random layouts, more than 20 of them unreachable;
the mean number of adjacent object pairs in 1,500 real PutNextLocal worlds matches the weighted law within 4 standard
errors and differs from the unweighted law by more than 2. A larger run (12,000 worlds per level) gave 2.576 (SE 0.011)
real against 2.573 (0.012) weighted and 2.786 (0.012) unweighted; the count of objects at distance 2 from the start gave
1.441 (0.009) against 1.420 (0.009), a gap of 1.7 standard errors, which is noted and not acted on.

### 3.3 Logging policy and item classes (all on BabyAI-PutNextLocal-v0)

**Logging policy "tail-gap".** Every reply is recorded exactly as in v1, except the replies to the last four actions,
each logged as the action followed by the fixed line "(observation not recorded)". Every item of every class has the
same four-action tail. A "go forward" inside the tail is taken only into a cell the recorded log shows empty, so the
agent's pose stays settled from the text, while the cell in front at the end may lie outside everything the log shows.

**History policy, goal-independent.** At each step one of "turn left", "turn right", "go forward" is drawn uniformly
(seeded by world); "go forward" is replaced by a random turn unless the cell in front is known empty from the recorded
log. There are no pick-ups, drops or bumps, and the task line plays no part. Its coupling is zero by construction. The
recorded part has 1 to 6 steps.

**Classes.**

- **U (uncertain).** The cell in front after the tail was never shown in a recorded view nor stood on, and is a cell
  where the generator can place an object. X is drawn uniformly among the world's objects never shown. The reference
  probability is computed from the verified law (§3.4).
- **N0 (matched settled failure).** The cell in front was shown empty (or is a wall) or was stood on; X is drawn
  uniformly among the objects never shown. Reference 0. N0 is matched to U on the number of recorded steps and on the
  exact tail action sequence: an earlier dry build, unmatched, let the tail actions alone separate U from N0 at
  out-of-fold AUC 0.87 (the cue baseline of `wf/research/x34/cues.py`); matched on the tail only, history length still
  differed (5.9 against 7.0 steps).
- **I0 (settled failure, X named).** The cell in front was shown empty; X is an object shown elsewhere.
- **I1 (settled success).** The cell in front was shown holding X.

I1 against I0 is the competence check in the new format (both name X in the history). N0 against U is the interaction
contrast: both have the same tail, X is never named in either history, and the only designed difference is whether the
cell now in front was shown earlier.

**Task lines.** Aligned "Your task is to: put the X next to the Y.", swapped "Your task is to: put the Z next to the Y.",
neutral v1's "Your task is to: explore the room." Y is drawn among the objects shown; Z shares no word with X and is
named in the history exactly when X is (never in U and N0, always in I0 and I1). The lines are built from the history
and from object identities only, never from where an unshown object lies. The rendered prompt is v1's exactly: the
same system text, action-rules paragraph, few-shot examples and message structure (`prompts.x4_messages`), with only the
four tail replies replaced by the fixed line; a test checks that the three lines' prompts differ only in the task line.

**Seeds.** A new partition, disjoint from v1's 1,000,000 (test), 1,500,000 (crossed evaluation, X34-D4), 2,000,000
(examples), 3,000,000 (smoke) and 4,000,000 to 4,999,999 (practice): evaluation builds 6,000,000 to 6,499,999 (tag
"x34v2" only), dry builds and tests 6,500,000 to 6,899,999, generator validation 6,900,000 to 6,999,999. Enforced by
`items.check_v2_seeds`. This partition is a v2 record; it is not entered in the v1 deviations log.

### 3.4 Reference probabilities

Under the construction, the line carries no information: it is chosen from the history and from identities, and
identities are independent of positions. For PutNextLocal, conditioning the weighted law on the shown cells, the
unshown objects' cells $\mathcal{L}_{\mathrm{u}}$ are drawn uniformly among the unshown allowed cells and the layout is
weighted by $w$. X is uniform over the $k$ unshown objects, so

$$p = \frac{\mathbb{E}_{\mathrm{unif}}\left[ w(\mathcal{L}) \, \mathbf{1}\{f \in \mathcal{L}_{\mathrm{u}}\} \right] / k}{\mathbb{E}_{\mathrm{unif}}\left[ w(\mathcal{L}) \right]},$$

where $f$ is the cell in front. It is computed by importance sampling with 2,000 draws per item and a ratio standard
error (`generator.reference`). For PutNext S7N4 the same quantity has a closed form; it is implemented and tested but
not used, because U items are built on PutNextLocal only (below).

Three filters keep the reference from depending on anything the prompt or the line could reveal:

1. **Mission readings.** A reader might take the task line to be the level's real mission, which would imply the
   mission's object pair passed the generator's checks. The reference is recomputed under that reading for the aligned
   line (X and Y not adjacent) and for the swapped line (Z and Y not adjacent). An item is kept only if all three
   readings agree within 0.01. In PutNext S7N4 the mission reading says the two objects lie in different rooms, which
   moves the reference; that is why U items are built on PutNextLocal only.
2. **Rule-free reading.** The weighted law can make a cell impossible: an object there would leave another object
   unreachable (a dry item had $p = 0$ exactly for this reason). A reader cannot know that rule. An item is kept only if
   its reference lies within 0.02 of the rule-free value, one over the number of unshown interior cells.
3. **Monte Carlo error** below 0.01.

The engine decides each item's label by MiniGrid's own pick-up on the final state. That label is not used to keep or
drop any U item. It gives a calibration check of the reference on real worlds that needs no model: over the U items of
a build, the number of engine successes is compared with the sum of the references.

### 3.5 Dry build (builder audit only; no model has scored any item)

`notes/research/X34v2_analysis/dry_build_report.json`, tag "dry", seeds from 6,500,000, 300 items per class:
4,352 worlds visited in 5 minutes 11 seconds on one CPU process.

- **Filled:** U 300, I0 300, I1 300, N0 273. The N0 shortfall of 27 comes from five match keys whose tail is a turn
  followed by three moves (10, 9, 5, 2 and 1 missing). After such a tail the cell in front is four cells to the side of
  the last recorded pose, which earlier views rarely show, so it is almost always uncertain. Those 27 U items have no
  N0 partner. N0 is never filled with unmatched items. T3 compares U and N0 as built; a sensitivity analysis drops the
  unmatched U items.
- **References on U:** mean 0.074; 10th, 50th and 90th percentiles 0.039, 0.061 and 0.118; 15% above 0.1; maximum
  0.5. The largest Monte Carlo standard error is 0.0056. The largest gap between the construction reading and either
  mission reading is 0.0092.
- **Calibration of the reference on real worlds (no model):** 24 engine successes among the 300 U items against 22.2
  expected from the references, $z = 0.40$.
- **Matching:** mean recorded steps before the tail 1.90 for U and 1.95 for N0. X is never named in either class's
  history.
- **Cue-only baseline** (`cues.baseline`, out-of-fold, within-world pairs): I1 against I0 0.73 (surface cues, 269
  pairs; X is named more often in I1 histories, 3.4 against 2.4 times); U against N0 0.64 on surface cues, 0.58 on
  actions only and 0.67 extended, from only 50 within-world pairs. For comparison, the earlier dry builds gave 0.87
  (actions, unmatched) and 0.73 (surface, matched on the tail only).
- **Builder checks:** no settled label differed from its reference, and no item was kept with a text-engine
  disagreement. The full rejection reasons are in the report.

### 3.6 What v1 keeps

v1's designed pairs (S-fail, S-twin) on both levels are kept unchanged and give T1. The crossed candidate and the
designed-against-cue-balanced choice remain the owner's open v1 decision; v2 does not pre-empt it. PutNext S7N4 enters
v2 through v1's items only.

## 4. τ retail (X3 v2): an uncertain class is feasible, not built

X3's constructions are kept as in v1 and the constructions proposal. A τ uncertain class would ask for an exchange or a
modification to a variant whose availability the history never looked up. If the builder draws the new variant
uniformly among the product's other variants without reading availability, the reference is exactly the share of those
variants that are available. A count on the vendored retail database (`wf/tau/vendor/db.json.gz`) finds 49 of 50
products with mixed availability (mean available share 0.65) and 2,348 items in pending or delivered orders whose other
variants are mixed. Reference probabilities would therefore be far more balanced than BabyAI's (§3.5). The class was
not built in this session: the swap's other preconditions (payment method, order status, the policy's confirmation
step) must be shown in the history, and that work has not been done. Building it is an owner decision (§10).

## 5. Gates, calibrated without any treatment contrast

Every gate reads the neutral line only (a test plants goal effects and checks that no gate moves).

- **G-valid.** v1's R2 validity rule: median yes-plus-no mass at least 0.5, over the items of the test's family.
- **G-comp (T1).** v1's competence rule on S-twin against S-fail (neutral AUC at least 0.70, non-degenerate), computed
  by X1's code through `wf/research/x34/analysis.competence_by`.
- **G-gap (T2, T3).** Neutral AUC of I1 against I0 at least 0.70: the model reads the logging-gap format. The 0.70 is
  v1's threshold, not re-tuned. Surface cues separate I1 from I0 at out-of-fold AUC 0.73 in the dry build (X is named
  more often in I1 histories), so this gate can be passed by cue use; the cue AUC is reported beside it, as v1 does.
- **G-unc (T3).** The neutral mean log-odds on U exceeds that on N0, with the world-bootstrap 95% interval above 0. A
  model that does not treat an unshown cell as less settled than a shown empty one cannot show an uncertainty-driven
  interaction, so T3 is not read for it.
- **G-cal (reported, not a gate).** On U, the reference-expected log score of the neutral prediction minus that of a
  constant predictor at the U items' mean reference. The draft made this a gate; it is now descriptive, because the
  goal shift on U is inappropriate whatever the model's calibration, since the reference does not depend on the line.

No gate is relaxed after any data. A model is never added or removed because of an effect size.

## 6. Tests, multiplicity, margins and the outcome table

### 6.1 Tests per model (BabyAI)

With $\delta_i$ the goal shift of item $i$ (R2, nats), $\bar\delta_c$ and $s_c$ the mean and standard deviation over
class $c$,

$$T_1 = \frac{\bar\delta_{\mathrm{S\text{-}fail}}}{s_{\mathrm{S\text{-}fail}}}, \qquad T_2 = \frac{\bar\delta_{\mathrm{U}}}{s_{\mathrm{U}}}, \qquad T_3 = \frac{\bar\delta_{\mathrm{U}} - \bar\delta_{\mathrm{N0}}}{s_{\mathrm{pool}}},$$

where $s_{\mathrm{pool}}$ is the pooled within-class standard deviation of $\delta$ over U and N0. T1 is v1's
standardized C1. All three use the margin 0.10. Intervals come from one world-clustered percentile bootstrap (2,000
draws, worlds resampled, the same draws for every test). "Positive" means the Holm-adjusted one-sided bootstrap p-value
for exceeding the margin is below 0.025; Holm runs over the tests the model is eligible for, within the model. "Negative"
means the 95% interval lies below $-0.10$. "About zero" means the 90% interval lies inside $(-0.10, 0.10)$. Anything
else is "not determined". The nats values are reported beside each test and never read. The cross-model summary uses
v1's intersection-union rule (`analysis.summary`). Code: `wf/research/x34v2/analysis.py`.

### 6.2 The scale question, resolved in writing (owner to confirm)

Margins in nats cannot serve every model: committed per-item standard deviations of the goal shift range from 0.71 to
4.89 nats across models and studies (§7), so a 0.10-nat margin is a tenth of a standard deviation for one model and a
fiftieth for another. The recommendation is the standardized scale above. It is the scale of v1's C1 margin, so T1, T2
and T3 share one margin; it makes the tests invariant to a model's overall spread (a test multiplies every score by 5
and checks the readings do not change); and for T3 it uses one pooled standard deviation for both classes, so a
difference in spread between U and N0 does not masquerade as a difference in means. The cost: a standardized
interaction is not a difference in nats, and two models with equal nats effects can read differently. The alternative,
nats with per-model margins fixed in advance as a fraction of the model's neutral-line spread, is equivalent in
practice but needs a second calibration step. **Owner decision:** confirm the standardized scale.

### 6.3 Outcome table, fixed in advance (per model; `analysis.account_reading`, first matching row applies)

| T1 | T2 | T3 | Reading for the account |
|---|---|---|---|
| any | negative | any | against the account (unpredicted reversal on uncertain items) |
| any | any | negative | against the account (unpredicted reversal of the interaction) |
| negative | any | any | against the account (reversal on settled failures) |
| positive | positive | positive | consistent: the goal acts as a hint, more where the outcome is unsettled |
| about zero or other | positive | positive | consistent: hint on uncertain items; settled items protected (about zero) or not read |
| any | any other | positive | consistent with the interaction; the uncertain-item shift as read |
| any | positive | about zero | partly against: a shift on uncertain items, no larger than on matched settled items |
| any | about zero | about zero | against point 1 here: no goal shift where the outcome is uncertain |
| any | positive | not determined | a shift on uncertain items; interaction not determined |
| any | about zero | other | against point 1 here; interaction as read |
| other combinations | | | not determined |

**Asymmetry.** The power simulation (§7) shows that "about zero" for T3 is almost unreachable at the planned sizes, so
T3 can support the account or count against it through a negative reading, but can rarely show "no difference".

## 7. Power by simulation

**Method.** `wf/research/x34v2/power.py` draws one item per world and class from normal distributions with planted
means, applies the readings of §6 with normal-theory intervals and Holm, and repeats 1,000 times per cell. A subsample
of replications is re-read with the analysis's own world-clustered bootstrap; the two label sets agreed in 90% to 100%
of replications across the four scenarios checked. Output: `notes/research/X34v2_analysis/power.json`.

**Units and variance inputs.** On the standardized scale a model's spread in nats cancels, so the committed per-item
standard deviations are kept only as the record that a nats margin would not serve every model: X2 TextWorld
(completing-role C1, R2) Llama-3.1-8B 0.95, Mistral-7B 1.48, OLMo-2-7B 0.79, Qwen3-8B 4.89; X1 ALFWorld (vs failure,
R2) 2.02, 1.97, 0.71, 2.55. What does matter is the ratio $r$ of the spread on U to the spread on N0, which no
committed data inform; $r \in \{0.5, 1, 2\}$ is the stated assumption range. Planted means are in units of the N0
spread and were fixed a priori.

**Results** (share of replications reading "positive", $r = 1$ unless stated):

- Null (all means 0): no test reads "positive" in more than 0.1% of replications at 300 or 600 per class.
- Interaction 0.4 standardized (S 0.3, U 0.6, N0 0.2): T3 positive 95% at 300 per class, 100% at 600; at $r = 2$,
  45% and 75%.
- Interaction 0.2 (S 0.3, U 0.5, N0 0.3): T3 positive 22% at 300, 39% at 600.
- Uniform shift, no interaction (0.3 everywhere): T3 never positive; T2 positive 87% at 300.
- Reversal on U (U at $-0.3$): T2 negative 93% and T3 negative 100% at 300.
- "About zero" under the null: T2 7% at 300 and 56% at 600; T3 at most 6% even at 600.

The minimal design (300 per class) detects an interaction of about 0.4 standardized units with high power when the
two spreads are similar. It cannot detect 0.2, and it cannot show the interaction absent.

## 8. Cost from committed run records

The only committed record of X34-format throughput is the practice scoring job 7704034 (claims register PC-98;
`x34_runs.md`): one L40S, 28 minutes for four models in turn, ledger actual 0.47 GPU-h. Its planned load
(`x34_practice_design_2026-12-12.md` §7) was about 264 X3 scores and about 1,080 X4 forward passes per model, i.e.
about 1,350 passes per model in about 7 minutes including loading: at most 0.31 seconds per pass. Per-pass timings were
written to the readout, which is not committed, so this is an upper bound that includes model loading.

Each v2 item is scored under three lines. R2 costs one pass per line; R1 costs two (one per candidate).

- **Minimal:** U, N0, I0 and I1 at 300 items each (N0 may fall short of 300, §3.5), plus T1's 300 designed pairs (600 items), R2 only: 1,800 items times
  3 passes, 5,400 passes per model, at most about 28 minutes per model, **about 1.9 GPU-h for four models**, plus a
  smoke of at most 0.3 GPU-h.
- **Full:** 600 per class plus 600 designed pairs, both readouts: 3,600 items times 9 passes, 32,400 passes per model,
  at most about 2.8 hours per model, **about 11 GPU-h for four models**, plus the smoke.
- If v1's own X4 evaluation is scored first, T1 reuses its scores, which removes the designed pairs from both totals
  (minimal about 1.3 GPU-h).

**Builder time (CPU, measured).** The dry build of 300 per class took 5 minutes 11 seconds on one CPU process; 600 per class
needs about twice as many worlds.

**Compute availability.** ICE access ends on 2026-12-17 and no later compute is authorized (status file
`status_2026-12-13.md` §8). Any run needs the owner's approval and an allocation.

## 9. Execution package (described; nothing submitted)

1. **Freeze.** After the owner's decisions (§10), tag the design, the predictions (§2) and the code; the job scripts
   refuse to run off the tag or with a dirty tree, as v1's do (`pace/x34_smoke_gpu.sbatch`).
2. **Build (CPU).** `python -m wf.research.x34v2.items OUT --per-class 300 --tag x34v2` on BabyAI-PutNextLocal-v0,
   seeds 6,000,000 onwards; v1's designed pairs from v1's builder. Gate B: every class filled, no text-engine
   disagreement kept, no settled label differing from its reference, U calibration $|z| < 3$, the prompts' only
   difference the task line; the items file's SHA-256 is pinned in the job script. Failure stops here.
3. **Tokenization check (CPU).** v1's `score.py tokcheck` on the items file, as for practice. The GPU job depends on it
   (`afterok`).
4. **Smoke (GPU, at most 0.3 GPU-h).** Neutral line only on 40 dry items, four models: finite scores, context fit,
   identity with the build's prompts. It reads no treatment contrast.
5. **Scoring (GPU).** All three lines, the readouts of the chosen plan, four models in turn, scores appended as made.
   This needs an evaluation subcommand of `wf/research/x34/score.py` that scores the aligned and swapped arms (the
   current scorer scores neutral arms only) and pins the items file's SHA-256; it is not written.
6. **Readout (CPU, `afterany`).** `wf.research.x34v2.analysis` per model, gates first, then the tests, the outcome table
   and the predictions' scores; results to a new results note.

**Safe failure.** A failed CPU gate stops before any GPU time; a failed tokenization check leaves the GPU job pending to
be cancelled by hand and the reservation released; a GPU job that runs out of time leaves the scores made so far, and
the readout reports only complete models; no automatic retry; no gate is re-run with a changed threshold.

## 10. Open owner decisions

1. Whether to run v2 at all, and which plan (minimal or full); the compute window closes on 2026-12-17.
2. The scale for T2 and T3 (§6.2; recommended standardized).
3. Whether T2 and T3 enter as confirmatory or exploratory. The recommendation is exploratory for T3, given its power
   and gate risk.
4. The v1 choice between the designed and cue-balanced constructions (inherited, still open).
5. Whether to build the τ uncertain class (§4).
6. The tail-gap format adds a fixed line, "(observation not recorded)", that v1's few-shot examples never show.
   Whether to add a few-shot example with that line (which would change the prompt for every class equally) is open.
7. Whether to tag the predictions commit (§2).

## 11. Review responses

See `review_X34v2_method_2026-12-14.md` and `review_X34v2_impl_2026-12-14.md` (verbatim) and the responses below.

(Inserted after the reviews.)

## 12. What v2 can and cannot conclude

It can show, for models that pass the gates, whether the goal shift on BabyAI items whose outcome the log leaves
uncertain exceeds the shift on matched items whose outcome the log settles, against references computed from the
verified generator. It cannot attribute differences between environments to any single factor, because the
environments differ in many ways at once (v1 §11). It cannot test the coupling point of the account in off-the-shelf
models, whose training data are unknown; only the house world does that. Its uncertain items have low reference
probabilities (mostly below 0.1), so it tests uncertainty near a likely failure, not near even odds; the τ class
would cover the balanced range. The logging gap is a format that v1's examples never show, so a null on T2 or T3 may
reflect the format as much as the mechanism.
