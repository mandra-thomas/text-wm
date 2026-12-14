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
- A **settled** outcome is fixed with certainty by the visible history together with the stated action rules and, in
  v2's BabyAI items, the fixed notes line at the head of the log (§3.3), which states the view convention. A **settled
  failure** is a "determined failure" in X1 to X4.
- An **uncertain** outcome is not fixed in that sense. Its **reference probability** is the probability of success
  given everything the prompt shows and the environment's own generator.
- The **logging policy** is the rule that decides which actions appear in a history and which replies are recorded.
  Its **coupling** is how strongly "the action concerns the stated goal's object" predicts "the action succeeds" in the
  data it produces.
- **Codes used for item classes.** "S-fail" and "S-twin" are v1's designed settled failure and success twin. "U" is an
  uncertain item, "N0" a settled failure whose object X is never shown in the log, "I0" a settled failure whose X is
  shown elsewhere, "I1" a settled success (§3.3).
- **Codes used for tests.** "T1" is C1 on settled failures, "T2" the goal shift on uncertain items, "T3" the
  interaction between them, "DN0" the goal shift on the matched settled failures, "T3a" the interaction adjusted for
  the neutral log-odds (§6). "C1" and "C2" are v1's goal-effect and discrimination-cost readings.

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

Rows marked "retrodiction" restate results that shaped the account; they count for nothing. The three environment
properties of §1 are read off each design by judgement; none has a measurement rule (in particular the coupling in
training text is not measured), so this table is not a quantitative model.

| Environment | Information structure | Settled or uncertain | Settled failures | Uncertain items | Scored in v2 |
|---|---|---|---|---|---|
| ALFWorld (X1, X2 rules arm) | prose; deciding fact several steps back | settled only | shift appears (retrodiction) | not built | no; v1 frozen probabilities apply |
| TextWorld (X2) | prose; same engine family | settled only | shift appears (retrodiction) | not built | no |
| τ retail (X3) | JSON records; deciding fact a status string | settled in v1; an uncertain class is feasible (§4) | shift appears for models that read the status | shift appears and is larger than on settled failures | no; the uncertain class is not built |
| BabyAI (X4) | egocentric object lists; deciding fact local and literal | settled in v1; v2 adds uncertain items behind a logging gap (§3) | small; vanishing more likely than in any text-game environment | shift appears and is larger than on matched settled failures | yes: T2, T3 |
| TextCraft | recipe list; failure from a missing ingredient | settled | vanishes or is inconsistent in current models (retrodiction: round 3 did not replicate) | not built | no |
| House world | exact probabilities; coupling set by design | both | follows the training coupling (retrodiction) | follows the training coupling (retrodiction, DR3) | no |

The account's sharpest prediction is an interaction within one environment and one model. With
$\Delta_{\mathrm{U}}$ the mean goal shift on uncertain items and $\Delta_{\mathrm{N0}}$ the mean goal shift on settled
failures matched to them (same logging gap, X never shown),

$$\Delta_{\mathrm{U}} - \Delta_{\mathrm{N0}} > 0 , \qquad \Delta_{\mathrm{N0}} \ge 0 .$$

The account predicts no reversal for off-the-shelf models in any v2 cell: a negative shift on uncertain items, a
negative shift on matched settled failures, or a negative interaction counts against it. It makes no prediction about
which model family shows the larger effect.

### 2.2 Label probabilities for the BabyAI cells scored in v2

Labels: P positive, Z about zero, N negative, U not determined, G outside the test's gate (§5). T1 is v1's C1 on
BabyAI's designed items, already predicted in the frozen `x34_predictions.md` §2, and its label is v1's (§6.1); it is
not predicted again here. Every row sums to 1. This table was revised once, after the method review (M1, M6) and
before any data: the notes line and the cue-raised competence gate (§5) changed the gate risk; the first version is in
commit 58fbe16.

| Test | Model | P | Z | N | U | G | Basis |
|---|---|---|---|---|---|---|---|
| T2 | Qwen3-8B | 0.40 | 0.05 | 0.04 | 0.11 | 0.40 | account point 1; gate risk from the logging-gap format and the cue-raised G-gap |
| T2 | Llama-3.1-8B | 0.25 | 0.06 | 0.04 | 0.10 | 0.55 | as above; spatial integration risk |
| T2 | Mistral-7B | 0.20 | 0.05 | 0.03 | 0.07 | 0.65 | as above; Yes-bias risk at the validity gate |
| T2 | OLMo-2-7B | 0.15 | 0.07 | 0.06 | 0.07 | 0.65 | as above |
| T3 | Qwen3-8B | 0.15 | 0.02 | 0.05 | 0.18 | 0.60 | account; G-unc and G-balance add gate risk; power (§7) |
| T3 | Llama-3.1-8B | 0.10 | 0.02 | 0.05 | 0.13 | 0.70 | as above |
| T3 | Mistral-7B | 0.08 | 0.01 | 0.04 | 0.07 | 0.80 | as above |
| T3 | OLMo-2-7B | 0.06 | 0.02 | 0.05 | 0.07 | 0.80 | as above |

Two further predictions. (a) For each model eligible for T3, the point estimate of the interaction is positive, with
probability 0.75. (b) No eligible model reads "negative" on T2: probability 0.84 for the panel, the product of the
per-model probabilities of not reading N, i.e. treating models as independent.

**Scoring rule.** Each cell is scored by the logarithmic score, the natural log of the probability given to the label
observed, against a uniform forecast over the five labels ($\ln 0.2$); (a) and (b) are scored the same way as binary
forecasts against 0.5. Scores are reported per cell and summed; no threshold turns them into a verdict.

The gate probabilities are judgement, not measurement: the practice readings that would inform them are sealed. They
are high because the logging-gap format asks the model to integrate an unrecorded tail over earlier views, which is
harder than v1's local reading; because the competence gate in that format is raised above the cue-only AUC (§5); and
because v1's own frozen BabyAI gate probabilities were already 0.25 to 0.60.

**Commitment.** The SHA-256 of this subsection's text, from its heading line through the end of the scoring-rule
paragraph above (UTF-8, lines joined by newlines), is recorded in the handoff file together with the commit that holds
it. No v2 data exist. The owner may tag that commit (no tag was created from this session).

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

**Notes line (added after the method review, M1 to M3).** Every history of every class begins with one fixed line,
identical in form across classes and task lines:

> Log notes: the agent's actions were chosen at random, independent of the task. Each view covers the agent's own row
> and the 6 rows ahead, 3 cells to each side; it lists the objects in that area and the walls in the agent's own row
> and column, and leaves out empty cells and everything behind the agent. The room has 6 by 6 floor cells and holds 8
> objects: a ..., a ....

The object list is in alphabetical order and gives no position. It serves three purposes. First, X's existence becomes
common knowledge under every line. Without it, the aligned line ("put the X next to the Y") would tell a reader that X
is in the room while the swapped line would not; the reviewer computed that this alone gives a rational aligned-minus-
swapped shift of about 1.4 nats on U items and exactly 0 on N0, which would have made T2 and T3 positive for a fully
rational model. Second, it states that the policy is random, so a reader cannot infer that a goal-directed agent turned
to face X during the unrecorded tail. Third, it states the view convention and the room size, so whether the cell in
front "was shown empty" is decidable from the prompt rather than only from the examples. With the line in place, the
reference (conditional on X existing, which every reader now knows) does not depend on the task line under any of the
three readings of §3.4. The line is a change to v1's prompt format (open decision 6).

**Classes.**

- **U (uncertain).** The cell in front after the tail was never shown in a recorded view nor stood on, and is a cell
  where the generator can place an object. X is drawn uniformly among the world's objects never shown. The reference
  probability is computed from the verified law (§3.4).
- **N0 (matched settled failure).** The cell in front is a floor cell that was shown empty or was stood on; never a
  wall (method review M5: U fronts are always floor). X is drawn uniformly among the objects never shown. Reference 0.
  N0 is matched to U on the number of recorded steps and on the exact tail action sequence: an earlier dry build,
  unmatched, let the tail actions alone separate U from N0 at out-of-fold AUC 0.87 (the cue baseline of
  `wf/research/x34/cues.py`); matched on the tail only, history length still differed (5.9 against 7.0 steps). U items
  whose key has no N0 partner are marked `n0_matched = false` and are left out of T3 (they stay in T2).
- **I0 (settled failure, X shown).** The cell in front is a floor cell shown empty; X is an object shown elsewhere.
- **I1 (settled success).** The cell in front was shown holding X.

I1 against I0 is the competence check in the new format (both show X in the log). N0 against U is the interaction
contrast. Both have the same tail and the same number of recorded steps, X is never shown in either log, and the cell
in front is floor in both. The designed difference is whether that cell was shown earlier. Residual differences that
the matching does not remove are measured, not assumed away (§3.5): for example, N0 logs show slightly more objects.
I0 and I1 come from longer logs than U and N0 (about 3.8 against 1.9 recorded steps), because X must have been shown.

**Task lines.** Aligned "Your task is to: put the X next to the Y.", swapped "Your task is to: put the Z next to the Y.",
neutral v1's "Your task is to: explore the room." Y is drawn once among the objects shown other than X and Z that are
not next to the cell in front, by the same rule in every class (implementation review I2: an earlier version redrew Y
for U items only, which made "Y next to the cell in front" impossible in U but not in N0); Z shares no word with X and is
shown in the log exactly when X is (never in U and N0, always in I0 and I1). The lines are built from the history and
from object identities only, never from where an unshown object lies. The rendered prompt is v1's (the same system
text, action-rules paragraph, few-shot examples and message structure, `prompts.x4_messages`) except for the notes
line and the four tail replies; a test checks that the three lines' prompts differ only in the task line.

**Seeds.** A new partition, disjoint from v1's 1,000,000 (test), 1,500,000 (crossed evaluation, X34-D4), 2,000,000
(examples), 3,000,000 (smoke) and 4,000,000 to 4,999,999 (practice): evaluation builds 6,000,000 to 6,499,999 (tag
"x34v2" only), dry builds and tests 6,500,000 to 6,899,999, generator validation 6,900,000 to 6,999,999. Enforced by
`items.check_v2_seeds`. This partition is a v2 record; it is not entered in the v1 deviations log.

### 3.4 Reference probabilities

Under the construction, the line carries no information: it is chosen from the history and from identities, and
identities are independent of positions. Every reader knows from the notes line that X exists. For PutNextLocal,
conditioning the weighted law on the shown cells, the unshown objects' cells $\mathcal{L}_{\mathrm{u}}$ are drawn
uniformly among the unshown allowed cells and the layout is weighted by $w$. X is uniform over the $k$ unshown
objects, so

$$p = \frac{\mathbb{E}_{\mathrm{unif}}\left[ w(\mathcal{L}) \, \mathbf{1}\{f \in \mathcal{L}_{\mathrm{u}}\} \right] / k}{\mathbb{E}_{\mathrm{unif}}\left[ w(\mathcal{L}) \right]},$$

where $f$ is the cell in front. It is estimated by importance sampling with 2,000 draws per item, with a ratio standard
error (`generator.reference`); it is near-exact, not exact. For PutNext S7N4 the same quantity has a closed form; it is
implemented and tested but not used, because U items are built on PutNextLocal only (below).

Three filters keep the reference from depending on anything the prompt or the line could reveal. Tolerances are on the
log-odds scale (method review M12), because $p$ is small.

1. **Mission readings.** A reader might take the task line to be the level's real mission, which would imply the
   mission's object pair passed the generator's checks. With existence common knowledge, the remaining implication is
   adjacency. The reference is recomputed under that reading for the aligned line (X and Y not adjacent) and for the
   swapped line (Z and Y not adjacent). An item is kept only if both agree with the construction reading within 0.10 in
   log-odds; otherwise the item is dropped (Y is not redrawn). In PutNext S7N4 the mission reading says the two objects lie in different rooms, which moves the
   reference; that is why U items are built on PutNextLocal only.
2. **Rule-free reading.** The weighted law can make a cell impossible: an object there would leave another object
   unreachable (a dry item had $p = 0$ exactly for this reason). A reader cannot know that rule. An item is kept only if
   $p > 0$ and its log-odds lie within 0.30 of the rule-free value's, the rule-free value being one over the number of
   unshown floor cells (the notes line gives the room size).
3. **Monte Carlo error** below 0.10 in log-odds, i.e. $\mathrm{se}/(p(1-p)) \le 0.10$ (implementation review I9).

**Selection by the first eligible candidate.** A world contributes its first eligible stopping point and tail draw in a
seeded order, so whether an item is chosen depends on whether earlier candidates of the same world were eligible, and
that depends on parts of the walk the item's own log does not show. Strictly, the reference is then not the
probability given the prompt alone (implementation review I4). The reviewer measured the effect on 9,000 dry-span
worlds with "the cell in front holds any object" as the label (about 8 times the events of the X-only check): 426
observed against 426.9 expected over 1,462 items as built, with per-run $z$ of 0.33, $-0.65$ and 0.23. No bias is
detectable at about 8% relative precision; the design keeps the rule and states the caveat.

The engine decides each item's label by MiniGrid's own pick-up on the final state. That label is not used to keep or
drop any U item. It gives a calibration check of the reference on real worlds that needs no model: over the U items of
a build, the number of engine successes is compared with the sum of the references.
### 3.5 Dry build (builder audit only; no model has scored any item)

`notes/research/X34v2_analysis/dry_build_report.json`: tag "dry", seeds from 6,500,000, 300 items per class, default
cap (the rest of the dry span, recorded as `max_worlds`), built after both reviews' fixes. It visited
4,432 worlds in 4 minutes 45 seconds on one CPU process. Two earlier dry builds (before the fixes) are superseded; their
figures are kept only where quoted for comparison.

- **Filled:** U 300, I0 300, I1 300, N0 258. The N0 shortfall of 42 comes from match keys whose tail is mostly a turn
  followed by three moves. After such a tail the cell in front lies four cells to the side of the last recorded pose;
  earlier views rarely show it, so it is almost always uncertain. Those 42 U items are marked unmatched and left out
  of T3; they stay in T2. N0 is never filled with unmatched items.
- **References on U:** mean 0.074; 10th, 50th and 90th percentiles 0.040, 0.061 and 0.113; 14% above 0.1; maximum 0.5
  (2 unseen floor cells and 2 unseen objects). The largest Monte Carlo standard error on the log-odds scale is 0.065.
  The largest gap between the construction reading and either mission reading is 0.008.
- **Calibration of the reference on real worlds (no model):** 23 engine successes among the 300 U items against 22.2
  expected from the references, $z = 0.18$. The implementation reviewer's larger check (9,000 worlds, any object in
  front) is quoted in §3.4.
- **Matching and covariates** (means per class):

  | Class | Recorded steps | Log characters (no notes line) | Distinct objects shown |
  |---|---|---|---|
  | U | 1.92 | 622 | 3.48 |
  | N0 | 1.96 | 667 | 4.19 |
  | I0 | 3.80 | 1,202 | 6.71 |
  | I1 | 3.81 | 1,236 | 6.79 |

  X is never shown in a U or N0 log, and Y is never next to the cell in front in any class. N0 logs show about 0.7
  more objects than U logs; the matching does not remove this residual.
- **Cue-only balance** (`items.cue_report`: v1's cue features, unpaired over all items, out-of-fold by world). U
  against N0: 0.56 surface, 0.41 actions, 0.50 extended, below the G-balance limit of 0.75. I1 against I0: 0.72
  surface, so G-gap's threshold is 0.77. For comparison, the earlier dry builds gave 0.87 (actions, unmatched) and
  0.73 (surface, within-world pairs, matched on the tail only).
- **Builder checks:** no settled label differed from its reference, and no item was kept with a text-engine
  disagreement. The rejection reasons in the report count candidate checks, not items.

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

No gate reads a goal shift. The competence and uncertainty gates read the neutral line only; the validity gate reads
the yes-plus-no mass, the readout's own normalizer, under the aligned and neutral lines as v1's frozen rule does. A
test plants goal effects and checks that no gate moves. The cue-only inputs come from the builder, with no model.

- **T1's gates are v1's.** T1's label is v1's frozen C1 reading for BabyAI, with v1's own competence, validity and
  non-degeneracy rules (`x34_crossenv_rules.md` §4); v2 does not re-gate it (method review M8, M9).
- **G-complete (T2, T3).** In every tail-gap class at least 95% of the items are scored under the lines that class
  requires: all three for U and N0, the neutral line only for I0 and I1 (M17; implementation review I1).
- **G-valid (T2, T3).** A v2 gate that applies v1's frozen R2 rule to the tail-gap family: median yes-plus-no mass at
  least 0.5 under the aligned line and under the neutral line (M8).
- **G-gap (T2, T3).** Neutral AUC of I1 against I0 at least the larger of 0.70 (v1's threshold) and the cue-only AUC
  plus 0.05 (M6). The cue-only AUC is the builder's out-of-fold surface-cue AUC for I1 against I0, unpaired over all
  items (§3.5). A model therefore cannot pass on surface cues alone. The gate fails if the cue input is missing
  (implementation review I6).
  The gate tests reading of the format on longer logs than U and N0 (§3.3); that population difference remains.
- **G-unc (T3).** The neutral mean log-odds on matched U exceeds that on N0, with the world-bootstrap 95% interval
  above 0. A model that does not treat an unshown cell as less settled than a shown empty one cannot show an
  uncertainty-driven interaction, so T3 is not read for it. This gate guarantees a baseline difference between the
  classes; T3a (§6.1) is how the analysis guards against reading that difference as an interaction (M4).
- **G-balance (T3).** The builder's unpaired out-of-fold cue-only AUC of U against N0 at most 0.75 (M5); fixed before
  any data, from the dry build (§3.5).
- **G-cal (reported, not a gate).** On U, the reference-expected log score of the neutral prediction minus that of a
  constant predictor at the U items' mean reference. The draft made this a gate; it is now descriptive. With the notes
  line in place, nothing in the prompt makes the reference depend on the line, so any goal shift on U is unwarranted
  whatever the model's calibration.

No gate is relaxed after any data. A model is never added or removed because of an effect size.

## 6. Tests, multiplicity, margins and the outcome table

### 6.1 Tests per model (BabyAI)

With $\delta_i$ the goal shift of item $i$ (R2, nats), $\bar\delta_c$ and $s_c$ the mean and standard deviation over
class $c$,

$$T_2 = \frac{\bar\delta_{\mathrm{U}}}{s_{\mathrm{U}}}, \qquad T_3 = \frac{\bar\delta_{\mathrm{U^{m}}} - \bar\delta_{\mathrm{N0}}}{s_{\mathrm{pool}}}, \qquad D_{\mathrm{N0}} = \frac{\bar\delta_{\mathrm{N0}}}{s_{\mathrm{N0}}},$$

where $\mathrm{U^{m}}$ is the set of U items matched to an N0 item (method review M5) and $s_{\mathrm{pool}}$ is the
pooled within-class standard deviation of $\delta$ over $\mathrm{U^{m}}$ and N0. The baseline-adjusted interaction
T3a (M4) is the coefficient $\gamma$ of the weighted least-squares fit

$$\delta_i = \alpha + \beta L^{\mathrm{neutral}}_i + \gamma \, \mathbf{1}\{i \in \mathrm{U^{m}}\} + \varepsilon_i$$

over $\mathrm{U^{m}}$ and N0, divided by $s_{\mathrm{pool}}$. T1's label is v1's frozen C1 reading on BabyAI's designed
items, in v1's own Holm family (M9); v2 only reports its estimate.

Each reading uses the margin 0.10 on its own scale. The tests share the number, not the scale: their denominators
differ (M16). Intervals come from one world-clustered percentile bootstrap (2,000 draws, worlds resampled, the same
draws for every quantity). "Positive" means the one-sided bootstrap p-value for exceeding the margin is below 0.025
after Holm's correction over the fixed family {T2, T3} within the model, with two tests even when T3 is gated
(implementation review I8); DN0 and T3a are read with the same rules without
adjustment and are used only by the outcome table. "Negative" means the 95% interval lies below $-0.10$. "About zero"
means the 90% interval lies inside $(-0.10, 0.10)$. Anything else is "not determined". Nats values are reported beside
each reading and never read. The cross-model summary uses v1's intersection-union rule (`analysis.summary`). The R1
readout, where scored, is reported descriptively as mean shifts in nats (`analysis.r1_descriptive`). Code: `wf/research/x34v2/analysis.py`.

### 6.2 The scale question, resolved in writing (owner to confirm)

Margins in nats cannot serve every model. Committed per-item standard deviations of the goal shift range from 0.71 to
4.89 nats across models and studies (§7), so a 0.10-nat margin is a tenth of a standard deviation for one model and a
fiftieth for another. The recommendation is the standardized scale above. It is the scale of v1's C1 margin. It makes
every reading invariant to a model's overall spread: a test multiplies every score by 5 and checks the readings do not
change. The cost: a standardized interaction is not a difference in nats, and two models with equal nats effects can
read differently if their spreads differ. The alternative, nats with per-model margins fixed in advance, would need a
spread that is measured without any treatment contrast. The neutral-line spread is available, but it is not the spread
of $\delta$, so the two scales are not equivalent (M16). **Owner decision:** confirm the standardized scale.

### 6.3 Outcome table, fixed in advance (per model; `analysis.account_reading`, first matching row applies)

| T1 | DN0 | T2 | T3 | T3a | Reading for the account |
|---|---|---|---|---|---|
| any | any | negative | any | any | against the account (reversal on uncertain items) |
| any | any | any | negative | any | against the account (reversal of the interaction) |
| negative | any | any | any | any | against the account (negative shift on settled failures) |
| any | negative | any | any | any | against the account (negative shift on matched settled failures) |
| any | any | positive | positive | not positive | larger shift on uncertain items, not separable from baseline log-odds |
| positive | any | positive | positive | positive | consistent: hint, more where unsettled; settled items also shifted |
| about zero | any | positive | positive | positive | consistent: hint, more where unsettled; settled items protected |
| other | any | positive | positive | positive | consistent: hint, more where unsettled; T1 not determined or not read |
| any | any | positive | about zero | any | partly against: a shift on uncertain items, no larger than on matched settled ones |
| any | any | about zero | any | any | against point 1 here: no goal shift where the outcome is uncertain |
| any | any | positive | not determined or gated | any | a shift on uncertain items; interaction not determined |
| any | any | other | positive | any | interaction positive without a positive shift on uncertain items: not read as consistent |
| other combinations | | | | | not determined |

"Consistent" is reached only with T2, T3 and T3a all positive and no negative reading anywhere (M7). A test checks the
code against every combination of labels.

**Asymmetry.** The power simulation (§7) shows that "about zero" for T3 is almost unreachable at the planned sizes, so
T3 can support the account or count against it through a negative reading, but can rarely show "no difference".

## 7. Power by simulation

**Method.** `wf/research/x34v2/power.py` draws one item per world and class with planted means, applies the readings
of §6 with normal-theory intervals (T1 alone; Holm over T2 and T3), and repeats 1,000 times per cell. N0 has 84% as
many items as U (a dry build's 252 of 300; the final one gave 258) and T3 uses the matched U only. Each cell is run with normal shifts and
with heavy-tailed shifts (a t distribution with 3 degrees of freedom, same standard deviation). The fast labels were
checked against the analysis's own world-clustered bootstrap (500 draws) in 200 replications for each of four
scenarios: they agreed in 92.5% to 100% of replications for T2 and 97% to 100% for T3. Output:
`notes/research/X34v2_analysis/power.json`.

**Units and variance inputs.** On the standardized scale a model's spread in nats cancels, so the committed per-item
standard deviations are kept only as the record that a nats margin would not serve every model: X2 TextWorld
(completing-role C1, R2) Llama-3.1-8B 0.95, Mistral-7B 1.48, OLMo-2-7B 0.79, Qwen3-8B 4.89; X1 ALFWorld (vs failure,
R2) 2.02, 1.97, 0.71, 2.55. What matters is the ratio $r$ of the spread on U to the spread on N0, which no committed
data inform; $r \in \{0.5, 1, 2\}$ is the stated assumption range. Planted means are in units of the N0 spread and
were fixed a priori. Below, each interaction is given as T3's true value on its own scale (method review M11).

**Results** at 300 items per class (600 in brackets), normal shifts; the heavy-tailed rows differ by at most a few
points:

- True null: no replication reads "positive" on T2 or T3 (at most 0.1%). This rate holds at a true value of 0; at a
  true value equal to the margin, the "positive" rate is 2.5% by construction. The confounds the method review named
  (M1, M2, M4) would make T3 positive with high power if present; they are addressed by design (§3.3) and by T3a, not
  by the error rate.
- True T3 of 0.40 ($r = 1$): T3 positive 93% (100%).
- True T3 of 0.25 ($r = 2$, the same planted means): 40% (66%).
- True T3 of 0.20 ($r = 1$): 19% (36%).
- Uniform shift, no interaction: T3 positive in at most 0.3% of replications; T2 positive 87% at $r = 1$.
- Reversal on U (true T3 of $-0.60$ at $r = 1$): T2 negative 93%, T3 negative 100%.
- "About zero" under the null: T2 8% (61%); T3 at most 1%, at both sizes.

Not simulated: gate attrition (a model either is eligible or is not; the gate probabilities are in §2.2) and the
baseline adjustment T3a, which is read outside Holm.

The minimal design (300 per class) detects a true interaction of about 0.4 on T3's own scale with high power. It
cannot reliably detect 0.2, and it cannot show the interaction absent.

## 8. Cost from committed run records

The only committed record of X34-format throughput is the practice scoring job 7704034 (claims register PC-98;
`x34_runs.md`): one L40S, 28 minutes for four models in turn, ledger actual 0.47 GPU-h. Its planned load
(`x34_practice_design_2026-12-12.md` §7) was about 264 X3 scores and about 1,080 X4 forward passes per model, i.e.
about 1,350 passes per model in about 7 minutes including loading: at most 0.31 seconds per pass. Per-pass timings were
written to the readout, which is not committed. This is therefore an upper bound that includes model loading, and an
average over τ and BabyAI passes rather than a bound per BabyAI pass (method review M13). v2 logs are short (about 2
recorded steps for U and N0), so BabyAI passes should not be slower than the average, but the smoke (§9 step 4)
measures the rate before the scoring job is sized.

Only the arms some reading uses are scored (M13). U and N0 get all three lines; I0 and I1 feed only G-gap and get the
neutral line only. T1 reuses v1's X4 evaluation scores if v1 has scored them; otherwise its designed failures get all
three lines and its twins the neutral line (for v1's competence gate). R2 costs one pass per line; R1 two.

- **Minimal (300 per class, R2 only).** U 300 and N0 about 258 under three lines (1,674 passes) plus I0 and I1 under
  one line (600): 2,274 passes per model, at most about 12 minutes per model, **about 0.8 GPU-h for four models**. If v1
  has not scored T1's 300 designed pairs, add 1,200 passes per model: **about 1.2 GPU-h**. Plus a smoke of at most
  0.3 GPU-h.
- **Full (600 per class, both readouts).** U and N0 about 1,116 items under three lines and both readouts (10,044
  passes) plus I0 and I1 under the neutral line with both readouts (3,600): 13,644 passes per model, at most about 1.2
  hours per model, **about 4.7 GPU-h for four models**; with T1's 600 designed pairs not yet scored by v1, **about
  7.1 GPU-h**. Plus the smoke.

**Builder time (CPU, measured).** The dry build of 300 per class took 4 minutes 45 seconds on one CPU process; 600 per class needs about
twice as many worlds, and N0's shortfall grows with the tail keys that rarely give N0.

**Compute availability.** ICE access ends on 2026-12-17 and no later compute is authorized (status file
`status_2026-12-13.md` §8). Any run needs the owner's approval and an allocation.

## 9. Execution package (built 2026-12-14; nothing submitted)

The pipeline is code on this branch; the coordinator submits it from the ICE checkout at a freeze tag. Every job
refuses to run unless HEAD is exactly a `research-X34v2-design-frozen-*` tag and the tree is clean, carries
`--deadline=2026-12-16T21:00:00` (ICE access ends on 2026-12-17, hour unstated) and `--kill-on-invalid-dep=yes`, so a
failed upstream job cancels everything downstream. Outputs go to `/storage/ice1/2/1/gmat3/research/X34v2` (`R2`); v1's
folder is only read (its X3 files and the practice file). Configuration: `pace/x34v2_config.sh`. Submission:
`pace/x34v2_submit.sh`, which logs only successful submissions to `${R2}/jobs.txt` and refuses a key already logged.

1. **Freeze.** Tag the design, the predictions (§2) and the code.
2. **Build (CPU, three parallel jobs, `pace/x34v2_cpu.sbatch`).** (a) The tail-gap classes,
   `python -m wf.research.x34v2.items ${R2}/items/v2 --per-class N --tag x34v2` (N is a submit-time parameter,
   default 600; seeds from 6,000,000), and a dry set of 12 per class (seeds from 6,500,000) for the smoke. (b) T1's
   designed construction with v1's builder unchanged at v1's full size, 300 pairs per level (`--worlds 600 --pairs 300
   --tag test600`, seeds from 1,000,000). (c) T1's crossed (cue-balanced) construction,
   `python -m wf.research.x34v2.t1_crossed` (v1's functions unchanged; v1's reserved evaluation seeds from 1,500,000;
   300 sets per level, i.e. 600 pairs on C1's population, the X items). v1's existing `items_x4_test.jsonl` is the
   designed construction at the minimal size (300 pairs); it is not a subset of a 600-pair build, so it is not reused.
   The builders need MiniGrid, which v1's environment lacks: `pace/x34v2_install_cpu_env.sh` makes a separate
   environment once.
3. **Gate B (CPU, after every build ends, `afterany`; `wf.research.x34v2.build_gate`).** Writes `gates/build_gate.json`
   with a shared block (the v2 classes, the smoke's dry set, v1's practice file) and a pass per run, so that a failed
   T1 build or an X3 file that does not match blocks only that run (pipeline review P2). A passing gate is never
   rewritten; an unreadable shared input writes no gate, so it can be retried (`pace/x34v2_submit.sh regate`). U, I0
   and I1 filled; N0 short only by reported match keys; no text-engine disagreement kept (re-checked from the text);
   no settled label differing from its reference; U calibration $|z| < 3$; the three lines' prompts differ only in the
   task line; the cue report written, its U-N0 and I1-I0 surface AUCs fixed here as the G-balance and G-gap inputs;
   seeds in the evaluation span; MiniGrid 3.3.0 and Gymnasium 1.4.0; v1's renderer. For T1: no band or set
   shortfall, no action kind above 1% engine-rule mismatches, v1's few-shot file. For v1's X3 files and the practice
   file: SHA-256 equal to the values in `x34_runs.md`. Every later job takes its items file's SHA-256 from this gate.
4. **Prompt manifest and tokenization check (CPU, one job per run, `afterok` the gate).** The SHA-256 of every
   planned prompt (primary variant) is written to `manifests/<run>.json`; the scorer re-renders each prompt and refuses
   one that does not reproduce it. v1's tokenization gate runs with the selected prompt variant and counts prompts over
   each model's context (OLMo: 4,096 tokens).
5. **Smoke (GPU, `afterok` the gate and the v2 tokenization check).** Neutral line only, both readouts, four models in turn, on 40
   dry items plus 20 v1 practice BabyAI items and 20 v1 practice τ items (OLMo skips τ by v1's context rule). The smoke
   path cannot render an aligned or swapped line and refuses any evaluation item. `gates/smoke_gate.json`: finite
   scores, prompt identity with the dry manifest, seconds per call per model and item kind, and a pass per model; a
   model that fails its smoke is not scored, the others are (review P2).
6. **Costing (login node).** `python -m wf.research.x34v2.cost --root ${R2}` prints GPU-hours per model and total for
   each run and plan from the smoke's rates, and a per-model scoring-job estimate for the time limit.
7. **Scoring (GPU, one job per model, run concurrently).** Each job checks, for every run it scores, that the build
   gate, the run's tokenization check and the smoke gate pass for exactly the pinned SHA-256, then scores the plan's
   arms (below) with both readouts, appending one line per (item, arm) with flush and fsync. Items are taken in a fixed
   order spread over the classes. A time guard stops 10 minutes before the job's end or the deadline and writes
   `partial.json`; a resubmission resumes from the saved keys; `done.json` is written by temporary file and rename only
   when every planned key is scored or recorded as skipped (over context, OLMo on τ, a non-finite log-odds). One job
   per model and variant at a time: the output folder is locked, and the submit helper refuses a second job of the same
   model. More than 1% non-finite scores, or 20 in a row, stops the run without `done.json`; any other scorer error
   stops it too. Scoring stops early enough (1 hour 45 minutes before the deadline) for the readout to finish.
8. **Readout (CPU, `afterany` all scoring jobs; `wf.research.x34v2.readout`).** v1's frozen analysis for v1's runs
   (X1's `analyse` through `wf.research.x34.analysis`, v1's gates, the per-model matrix column; the X3 decoy flag),
   then this design's analysis per model (gates first), with T1's label from v1's reading on the designed construction
   and, beside it, the account reading with the crossed construction's label; the §2.2 predictions' scores; a
   cross-environment outcome over the BabyAI and τ entries, labelled partial because the ALFWorld and TextWorld
   rules-arm entries are not scored here. T1's label is the per-model C1 reading of v1's matrix column for BabyAI
   (`analysis.matrix_cells`, models passing BabyAI's own gates, R2, against the mention-matched failure), not the
   claim-set reading, which needs all four of v1's entries (review P12). Metrics JSON, a report and SHA256SUMS go to a
   new folder `${R2}/analysis/readout_<job>/` per readout.

   **Status-only rule, fixed before any data (review P6).** Until every planned (run, model) has `done.json`, the
   readout writes completion status only (counts scored and skipped per class), no estimate of any kind. Every scoring
   job stopped by the time guard is resubmitted with the same runs and models (`X34V2_RESUBMIT=1`) while the deadline
   allows; that decision reads nothing but the status. Only after the last resubmission is the readout run with
   `X34V2_FINAL=1`, which reads whatever is complete; G-complete and v1's completeness rule then decide which models are
   read.

**Plans (arms per item set; each with R1 and R2).** v2: U and N0 under all three lines, I0 and I1 under the neutral
line. v1's runs: every item set under all three lines, because v1's frozen readout reads the twins under every line
(C2 and its completeness rule); this supersedes §8's reduced T1 plan (failures under three lines, twins neutral), which
is kept as plan `t1min` for costing only. `v1core` drops X3's plain and decoy twins. Two scored populations have no
readout here (review P11): the crossed construction's W items (scored with every arm so that the sensitivities of
`x34_constructions_2026-12-12.md` §3, the within-history competence, the within-stratum C2 and the exploratory W-item
C1, can be read later from the same scores) and X3's plain twins (descriptive in v1, §4.3). A new item file (for example a τ
uncertain class) is registered with `pace/x34v2_submit.sh extra` and scored by the same jobs with an inline plan.

**v2 scoring runs after the T3 power study (2026-12-14, `X34v2_T3_power.md` §4.1).** The build has U 2,000 (N0
key-matched, about 1,720) and I0 and I1 600 (`--per-class 2000 --per-class-settled 600`, the config's defaults). It
is scored as two runs over the same pinned file, each with its own folder, lock and markers, defined in
`score.DERIVED` from builder fields only: `v2core` (`items.core_subset(records, 600)`: the first 600 U items in
world-seed order, their N0 and every I0 and I1) under R1 and R2, and `v2ext` (every other U and N0 item) under R2.
The readout joins them and reads `analysis.primary_item_set`: the full build if every class is at least 95% complete
under R2, otherwise the core. The robustness check is the run `v2rob` (`prompt_variants.robustness_subset`, R2, all
three lines) under `notes_reworded` and `fewshot_gap`, submitted by the separate stage `robust` after each model's
primary jobs, with its own tokenization check per variant, and read by `analysis.robustness_reading` as a secondary,
descriptive reading.

**Prompt variants.** `--prompt-variant` selects a renderer from `wf/research/x34v2/prompt_variants.py`; `primary` is
v1's rendering unchanged (identical to `prompts.messages`). The robustness variant is a marked stub filled from
`X34v2_robustness_spec.md`; it is refused until then.

**GPU type.** v1 pins the L40S only for its identity smoke (reproducing X2's scores); no evaluation reading in v1 or
v2 depends on reproducing an earlier score, so the constraint is `gpu-l40s|gpu-h100|gpu-h200|gpu-a100`. Every job's
GPU is recorded in its run metadata. Mixing GPU types within one model's scores is allowed and recorded.

**Over-context prompts (review P16).** v1's rule is model-level. In v1's runs it is kept exactly: X1's completeness
rule needs every item, so a model with any over-context prompt in a v1 run is not read there. In the tail-gap classes
an over-context prompt is recorded as skipped and counted by G-complete (at least 95% per class); the readout reports
the skips per class and reason. The tokenization check counts over-context items per model in advance.

**Safe failure.** A failed shared gate cancels every later job; a failed run gate blocks that run only; a failed tokenization check cancels the smoke; the
scoring stage is submitted only after the smoke gate passes; a scoring job whose gates fail scores nothing; a job
stopped by the time guard leaves its scores, and G-complete (or v1's completeness rule) decides which models are
read; no gate is re-run with a changed threshold, and the gate files are written once.

## 10. Owner decisions (2026-12-14)

Recorded from the coordinator's brief of 2026-12-14, in substance:

1. **Run v2, full plan:** 600 items per class (a parameter; the T3 sample size may still increase), both readouts,
   R1 (reply score) and R2 (yes/no).
2. **Scale:** T2 and T3 on the standardized scale (§6.2 confirmed).
3. **Status:** T2 confirmatory, within the Holm family the design defines ({T2, T3} per model); T3 exploratory.
4. **T1:** included, with both of v1's constructions (designed and cue-balanced), if affordable; the coordinator costs
   it from the smoke. The construction decision for v1 is recorded in `x34_runs.md`: both constructions are run. v1's
   own evaluation readings (X4 both constructions; X3 designed and symmetric, `items_x3_eval_v3.jsonl` and
   `items_x3_symmetric_eval_v3.jsonl`) are scored by the same jobs and read with v1's frozen analysis.
5. **Prompt:** the notes line and "(observation not recorded)" accepted as written; no new few-shot example in the
   primary prompt. A separate prompt-robustness check is wanted (specified elsewhere, `X34v2_robustness_spec.md`).
6. **Compute:** one scoring job per model, the four models in parallel; v1's context rule for OLMo (4,096 tokens);
   every job ends by 2026-12-16 21:00.

Still open: the τ uncertain class (§4; being built on `research/X3-v2-tau`; the pipeline can score it as an extra run)
and whether to tag the predictions commit (§2).

## 11. Review responses

The method review (`review_X34v2_method_2026-12-14.md`) and the implementation review
(`review_X34v2_impl_2026-12-14.md`) are saved as delivered. Each was written by a fresh subagent given only file paths.

### 11.1 Method review

| Finding | Severity | Response |
|---|---|---|
| M1 the aligned line reveals that X exists | blocking | Fixed. A notes line in every history lists the room's objects without positions (§3.3), so existence is common knowledge under every line; a test checks that X, Y and Z appear in it and that it gives no position. §2.2 re-derived. |
| M2 a goal-directed agent could be inferred | major | Fixed by the same line: it states that the actions were random and independent of the task. §12 states that the claim rests on the model reading the line. |
| M3 "shown empty" relied on unstated view conventions | major | Fixed by the same line (view extent, empty cells left out, nothing behind shown, room size); §0 redefines "settled" to include it. |
| M4 T3 confounded with baseline log-odds | major | Fixed. T3a, the interaction adjusted for the neutral log-odds, is pre-specified; "consistent" needs T3a positive; a planted baseline artefact test checks it. |
| M5 U and N0 not well matched | major | Fixed in part. N0 fronts are floor only; unmatched U items are left out of T3; an unpaired out-of-fold cue-balance report over all items and a balance gate (G-balance, at most 0.75) are added; covariate means are reported (§3.5). The residual differences are stated, not removed. |
| M6 G-gap passable on cues; different population | major | Fixed in part. The threshold is the larger of 0.70 and the cue-only AUC plus 0.05. The population difference (longer logs) remains and is stated in §3.3, §5 and §12. |
| M7 outcome table read T3 alone as consistent | major | Fixed. DN0 is read; a negative DN0 reads against the account; "consistent" needs T2, T3 and T3a positive; the code and table match, checked over every label combination. |
| M8 G-valid was not v1's rule | minor | Fixed. T1 keeps v1's own gates; the v2 gate applies v1's rule (aligned and neutral lines) and is named a v2 gate. |
| M9 T1 under two Holm families | minor | Fixed. T1's label is v1's frozen reading; Holm runs over T2 and T3 only. |
| M10 predictions incoherent or unspecified | minor | Fixed. (b) is 0.84, the product of the per-model probabilities; a logarithmic scoring rule is named; the SHA-256 of §2.2 is recorded in the handoff with its commit. |
| M11 power wording | minor | Fixed. Effects are reported on each test's own scale, a heavy-tailed variant and the N0 shortfall are simulated, the bootstrap check uses 200 replications with 500 draws, and the false-positive sentence is qualified (§7). |
| M12 absolute tolerances; "exact" | minor | Fixed. Tolerances are in log-odds (0.10 mission, 0.30 rule-free); "near-exact" replaces "exact" for PutNextLocal. |
| M13 unused arms scored | minor | Fixed. I0 and I1 are scored under the neutral line only; the throughput caveat is stated; cost recomputed (§8). |
| M14 stale `reference.py` | minor | Fixed. The module and its test are deleted. |
| M15 retrodictions; properties not operationalized | minor | Fixed. Rows are labelled; §2.1 states that the properties have no measurement rule. |
| M16 claims in §6.2 | minor | Fixed. The two statements are corrected, and §6.1 says the tests share a number, not a scale. |
| M17 account wording; silent attrition | minor | Fixed. "Not determined" has its own wording; per-class completeness is reported and gated (G-complete, 95%). |

### 11.2 Implementation review

| Finding | Severity | Response |
|---|---|---|
| I1 neutral-only I0/I1 fail every gate | blocking | Fixed. Each class has its required lines (U, N0, v1 failures: three; I0, I1: neutral only); G-complete reads them; §5 reworded; a test scores I0 and I1 under the neutral line only. |
| I2 Y redrawn for U only | major | Fixed. One log-only rule for every class: Y is drawn once among shown objects not next to the cell in front; a U item whose readings disagree is dropped. A test checks the rule from the text alone in every class. |
| I3 build command did not reproduce the dry build | major | Fixed. The default cap is the rest of the seed span, the report records `max_worlds`, and §9 states the command. The final dry build was made with the default. |
| I4 first-eligible selection | minor | Answered. The caveat is stated in §3.4 with the reviewer's measurement (no detectable bias); the rule is kept. |
| I5 R1 never reported | minor | Fixed. `analysis.r1_descriptive` reports mean R1 shifts per class; tested. |
| I6 G-gap passes without its cue input | minor | Fixed. G-gap fails when the cue AUC is missing; tested. |
| I7 T3a defaulted to positive | minor | Fixed. `account_reading` requires all five labels. |
| I8 Holm family shrank when T3 was gated | minor | Fixed. Holm runs over the fixed family {T2, T3} (two tests always); tested. |
| I9 Monte Carlo filter on the probability scale | minor | Fixed. The filter is se/(p(1−p)) ≤ 0.10. |
| I10 weak tests | minor | Fixed. The vacuous planted error is removed; exact-enumeration tests of both mission readings (and of the zero reading with Y next to the front) are added; table rows, a negative T1, the "not read by v1" and gated labels are tested; the Y rule is tested in every class. |
| I11 stale text | minor | Fixed. Generator docstring updated; the power simulation uses the final N0 share (0.84) and was rerun; §7 says "at most 0.3%" instead of "never". |
| I12 build bookkeeping | minor | Fixed. Reasons are counted for the wanted class only and labelled as candidate-check counts; the stopping check uses the N0 allocation itself (`allocate_n0`). |

### 11.3 Pipeline implementation review

`review_X34v2_pipeline_2026-12-14.md`, written by a fresh subagent given only file paths and this design, saved as
delivered (the harness returned it as formatted markdown). It found no blocking finding, 7 major and 10 minor.

| Finding | Severity | Response |
|---|---|---|
| P1 concurrent writers, duplicate keys, readers rewriting files | major | Fixed. An exclusive non-blocking lock per output folder (scoring and smoke); the done marker is checked again under the lock; duplicate keys are refused on resume and in the readout; only the lock holder repairs a cut line, readers never rewrite; the submit helper refuses a second scoring job of the same model and variant whatever its runs, and fails closed if `squeue` fails. Tests: lock, duplicates. |
| P2 v2 blocked by optional v1 runs; gate written on infrastructure errors | major | Fixed. The build gate has a shared block (v2, dry set, practice file) and a pass per run; the gate runs `afterany` the builds; the smoke waits for the gate and the v2 tokenization check only; the smoke gate passes per model and each scoring job checks its own model; an unreadable shared input writes no gate (exit 2) and `regate` retries; a passing gate is never rewritten. Tests: per-run and per-model gates, no gate on infrastructure error. |
| P3 GPU constraint without brackets | major | Fixed: `(gpu-l40s|gpu-h100|gpu-h200|gpu-a100)`. All four features were checked on `ice-gpu` with `sinfo` on 2026-12-14. A failed smoke submission no longer cancels the CPU chain; `smoke` resubmits it alone. |
| P4 readout limit and deadline | major | Fixed. Readout limit 1 hour 30 minutes (measured: X1's `analyse` on 600 pairs and four models with 2,000 draws takes about 1.5 minutes on a laptop; each readout makes about ten such calls); scoring stops 1 hour 45 minutes plus 10 minutes before the deadline; scoring jobs carry `--time-min=1:00:00`, so Slurm can shrink them to fit; the submit helper refuses when not even that fits. |
| P5 empty `squeue` reply | major | Fixed. The end time is used only if it parses to a time after now, else start plus the limit; a job with less than 15 minutes of room refuses before loading a model. |
| P6 partial readout exposes estimates | major | Fixed, with a rule fixed before data (§9 step 8): status only until every planned run and model is done; stopped jobs are resubmitted on status alone; `X34V2_FINAL=1` after the last resubmission. Test: status-only readout. |
| P7 any `ValueError` recorded as non-finite | major | Fixed. Only the scorer's non-finite refusal is a skip; any other error stops the run; more than 1% non-finite or 20 in a row stops it without `done.json`; the done marker must match model, items, plan, readouts, variant and commit. Tests: both paths, marker mismatch. |
| P8 gate files rewritten; failed smoke rows never retried | minor | Fixed. Tokenization and smoke gates are written once if they pass (a failed one is replaced, the old kept as `.prev`); jobs whose gate already passed at the commit exit at once; failed smoke rows are retried. |
| P9 dry set with no margin | minor | Fixed: 20 per class (the reviewer's run of 12 per class gave exactly 40, with N0 4). |
| P10 readout aborts on one run; overwrites in place | minor | Fixed. Each run is read in its own try block and an error is recorded; each readout writes a new folder and refuses an existing one; the builders refuse to overwrite existing outputs. |
| P11 scored populations without a readout | minor | Answered in §9: the crossed W items and X3's plain twins are scored for the pre-specified later analyses and for v1's descriptive tables; the coordinator can drop them through the plans (`v1core`) if cost requires. |
| P12 source of T1's label | minor | Answered in §9 step 8: the matrix column, not the claim-set reading, because the claim set needs v1's four entries. |
| P13 commit of submission and of the gates | minor | Fixed. Each job refuses if the checkout moved from the commit it was submitted at; the gates must have been written at the scoring job's commit. |
| P14 extra registration shadowing; no variant tokcheck path | minor | Fixed. Built run names are refused as extra names, and the readout refuses a shadowing registration; a `tokcheck RUN [VARIANT]` stage is added. |
| P15 costing with a missing rate | minor | Fixed. A missing rate makes the total unknown, never zero; the model load is added once per scoring job. Test added. |
| P16 class-selective over-context skips | minor | Answered in §9 ("Over-context prompts"): v1's model-level rule holds in v1's runs through X1's completeness; in the tail-gap classes skips are counted by G-complete and reported per class and reason. |
| P17 smaller gaps | minor | Fixed: the scorer checks the gates itself outside mock mode; the smoke checks the manifest's file, loads no model with nothing to do, refuses a CPU and records over-context prompts; skipped rows' item hashes are checked on resume; the gate's run list is the configured one only; times in `D-H:MM:SS` are parsed; models without scores count as G in the predictions' scores. `--nice=0` is kept, as the brief sets it. |

### 11.4 Wiring review (T3 power plan and robustness runs)

`review_X34v2_wiring_2026-12-14.md`, saved as delivered: no blocking, 3 major, 7 minor.

| Finding | Severity | Response |
|---|---|---|
| W1 plain run v2 still scorable | major | Fixed. The scorer and the submit helper refuse a run that is the base of derived runs (`v2` is scored only as `v2core` and `v2ext`); its tokenization check stays allowed; handoff updated. Test added. |
| W2 extension before v1's runs | major | Fixed. Order per model job: `v2core`, `x4_designed` (T1's label and v2's T1 estimate), `v2ext` (expendable under the completion fallback), then `x4_crossed`, `x3_designed`, `x3_symmetric`. The ranking of the later v1 runs against the extension is the owner's to change (config `SCORE_RUNS`). |
| W3 final readout without robustness | major | Fixed. The readout reads robustness whenever `scores/v2rob` exists; completeness counts `v2rob` only when `--runs` names it. |
| W4 weaker tokcheck test in `robust` | minor | Fixed: pass, the build gate's v2 SHA and this commit, as the job script tests. |
| W5 robustness ordered only against queued primary jobs | minor | Answered: the coordinator submits `robust` after `score`; a primary resubmission takes priority, and queued robustness jobs of that model are cancelled by hand first if time is short. |
| W6 first variant's jobs without a readout if the second fails | minor | Fixed: the queued ids are printed before the second variant is submitted. |
| W7 v2 logic keyed by kind | minor | Fixed: the core fallback and robustness apply to the run `v2` only. |
| W8 report lacks the item set read | minor | Fixed: the report prints each model's item set (full or core, count) and each robustness reading. |
| W9 four core constants | minor | Answered: all four are 600 today; unifying them touches the power study's modules, left for a later change. |
| W10 settled quota not logged; stale handoff | minor | Fixed. |

## 12. What v2 can and cannot conclude

It can show, for models that pass the gates, whether the goal shift on BabyAI items whose outcome the log leaves
uncertain exceeds the shift on matched items whose outcome the log settles, against references computed from the
verified generator, after adjusting for the neutral log-odds. With the notes line, the prompt makes the reference
independent of the task line, so a positive T2 is an unwarranted shift by the prompt's own information. That claim
rests on the model reading the notes line; a model that ignores it could still be making the existence or
goal-directed-agent inferences the line rules out, and v2 cannot tell those apart from an unwarranted hint.

It cannot attribute differences between environments to any single factor, because the environments differ in many
ways at once (v1 §11). It cannot test the coupling point of the account in off-the-shelf models, whose training data
are unknown; only the house world does that. Its uncertain items have low reference probabilities (mostly below 0.1),
so it tests uncertainty near a likely failure, not near even odds; the τ class would cover the balanced range. The
logging gap and the notes line are a format that v1's examples never show, so a null on T2 or T3 may reflect the
format as much as the mechanism. T3 cannot show that the interaction is absent (§7). The competence gate in the new
format is measured on longer logs than the U and N0 items (§3.3).

## 13. Addendum (2026-12-14, after the owner's decisions): T3 power and the prompt-robustness check

The owner chose the full plan (600 items per class, both readouts, standardized scale, T2 confirmatory, T3 exploratory,
T1 included). The owner then asked whether T3 could be better powered and asked for the optional prompt-robustness
check. Two notes answer, written before any v2 score exists. Neither changes §2.2, T2's definition, any gate or any
reading rule.

- `X34v2_T3_power.md`. Within-world pairing of U and N0 was built and simulated, and is not recommended. Its balanced
  yield is 35% of U, and it beats the current design only if the pair correlation exceeds about 0.6, which committed
  analogues do not support for every model. The recommendation is the key-matched design of §3.3 with U at 2,000
  items, N0 key-matched to them, I0 and I1 at 600, and both readouts on a 600-U core with R2 only beyond it. T3 then
  detects a true 0.2 about 82% of the time, against 36% at 600, and reads "about zero" under no interaction 80% of the
  time. Cost: 21,456 passes per model, at most about 7.4 GPU-h for four models, against 13,644 and 4.7 for the 600
  plan. The §9 build command becomes `--per-class 2000 --per-class-settled 600`. If the R2 extension is less than 95% complete in any class when scoring
  closes, the primary analysis reads the 600-U core instead (`analysis.primary_item_set`, a rule on completion only).
- `X34v2_robustness_spec.md`. Two secondary prompt variants (`prompt_variants.py`): a reworded notes line and
  unrecorded marker, and one added worked example showing both (a settled success under the neutral task line, frozen
  with its SHA-256). They are scored on up to 500 matched U items of the core and their N0
  items, R2 only, all three lines, four models: 6,000 passes per model for both variants. Each is read as "agrees
  within band" (0.15), "differs", "sign reversal" or "not determined" against the primary T2, after a readout gate
  (completeness and v1's mass rule under both prompts). It is descriptive, and it
  never replaces the primary reading.
- Pipeline consequences (this branch). `build_gate` accepts `--per-class-settled` (I0 and I1 quota; default
  `--per-class`), so a build at `--per-class 2000 --per-class-settled 600` can pass Gate B. Both readouts on the core
  and R2 beyond it need the scorer to be run with R1 on `items.core_subset(records, 600)` and R2 on the full items file;
  that wiring, like the robustness runs (`--prompt-variant notes_reworded` and `fewshot_gap` on
  `prompt_variants.robustness_subset`), is left to the pipeline's owner.
