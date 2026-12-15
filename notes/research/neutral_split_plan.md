# Neutral split, plan (2026-12-15): does the matching task line raise predicted success, or does the mismatched one lower it?

**Status.** Written and committed before any number of this analysis was computed. CPU only, archived scores only, no new model
score. **Everything here is post hoc and descriptive.** No study's frozen analysis, label or gate is changed, and no split
below receives a confirmatory label. Prompted models only; fine-tuned models are excluded.

## 1. Question

The project's main contrast on an item is "aligned minus swapped": the model's log-odds that an action succeeds when the task
line names the action's object, minus the same log-odds when the line names another object. With a neutral line $N$, an aligned
line $G$ and a swapped line $W$, and $L$ the log-odds of success, the contrast splits exactly:

$$
L_G - L_W = \underbrace{(L_G - L_N)}_{\text{aligned part}} - \underbrace{(L_W - L_N)}_{\text{swapped part}} .
$$

The same number can come from a matching line that raises the prediction, from a mismatched line that lowers it, or from two
lines that both move it in one direction by different amounts. This note asks which, per study, model and kind of outcome.

A neutral line is itself a task line. "Explore the room" may move predictions too, so a part is always "relative to this
neutral line", never relative to "no influence". Section 3 lists what each neutral line is.

## 2. What had already been seen before this plan

Listed so that no split is presented as a discovery.

| Split | Where it was already reported |
|---|---|
| RQ2 items, two-candidate readout, Qwen3-8B and Llama-3.1-8B: both lines above neutral | `notes/rq1_results.md`, `notes/exploratory_results.md` |
| RQ2 items after reasoning, Qwen3-8B (1,000 items): both lines above neutral, with and without reasoning | `notes/exploratory_results.md` |
| ALFWorld successes unrelated to the goal: real task against neutral | `notes/exploratory_results.md` (values in its table; only the sentence above it was read for this plan) |
| Mechanism battery: neutral against swapped, two models | `notes/mechanism2_results.md` |
| τ-bench: first token and yes/no, both lines, main study and families | `notes/tau_results.md`, `notes/tau_families_results.md` |
| TextCraft round 1: both lines, Llama and (in probability) Qwen3-8B | `notes/textcraft_results.md` |
| Stage 1a decision rates under aligned, swapped, neutral and no task line | `notes/decisionsim_results.md` |
| LS: post hoc table by cue, settled cells, seven models | LS results note |
| PA-SB: all failures, three models; the registered items by default state (partial look at the JSON while locating it) | PA-SB results note; commit e3b0d06 of the mechanism-ladder worktree |

Aligned-minus-neutral fields also exist in the committed metrics of the size series, families, post-training and yes/no runs; their
values were not opened. Not seen by the author of this plan: the splits of X1, X2, X2N, W3, F1, F2, E, the C ladder, House-B, the
families, TextCraft rounds 2 and 3, and τ-auth. The expectation going in, from the list above, is that the make-up differs by
environment: both lines above neutral in ALFWorld's two-candidate readout, the swapped line below neutral in TextWorld and τ-bench.

## 3. Studies, populations and neutral lines

Aligned and swapped are defined as each study defines them. "Settled" means that the visible history decides the outcome.

| Environment | Study | Neutral line, word for word | Settled failures | Successes | Open cases |
|---|---|---|---|---|---|
| ALFWorld | RQ2 items: control run (two-candidate) and yes/no run, two models | "Your task is to: explore the room." | 4,666 | determined successes (292) where all three lines were scored | none |
| ALFWorld | Size series (six Qwen3 sizes), families waves A and B | same | same 4,666 | aligned and neutral only, so only the aligned part | none |
| ALFWorld | Reasoning probe | same | 1,000 | none | none |
| ALFWorld | Battery (three models), E (Qwen3-8B with and without the empty think block, Llama) | same | samples of the 4,666 | none | none |
| ALFWorld | Post-training pilot and C ladder: released checkpoints in chat, plain and transcript formats | same | 450 | 292 | none |
| ALFWorld | X1, and X2's ALFWorld stratum | same in X1; X2 uses "explore the house" in both environments | failures and mention-matched failures | matched working twins | none |
| ALFWorld | Stage 1a verifier candidates | two lines: "explore the room", and no task line at all (the sentence is deleted); two models also with the examples' task lines deleted | yes | yes | none |
| TextWorld | X2, X2N (four naming conditions), W3 (blocks stating facts), F1, F2, PA-SB | "Your task is to: explore the house." | yes | twins where all lines were scored | none |
| Synthetic house | LS (seven models), House-B (two models) | "Your task is to: explore the house." In LS the surrounding rules also differ from the goal prompts (no sentence on how the task was drawn), so it is not a matched baseline | yes | yes | yes |
| Crafting game | TextCraft rounds 1, 2, 3 | a goal line naming no item ("Goal: explore the crafting commands.") | yes | yes | none |
| Tool use | τ-bench main, families, authorization (and its extension) | "The user wants help with their account." This is itself a request, with no order named | yes | success witnesses | none |

Not used, with the reason: the lexical/semantic study, RQ1's fact arms and the think-block audit (no neutral line with both
goal lines); Stage 1b, natcons and the harm-causal study (decisions at agent states; the published quantity is not this
contrast); F3b and belief questions (not predicted success); W2W and all LoRA models (fine-tuned); MIT (unread by agreement);
FU, X34, PA67, PAR, RO and CL (not committed as results). If a study's files turn out to lack one of the lines, it is moved to this list
with the reason.

**PA-SB's registered items** are split by the mechanism-ladder study (by default state). That result is cited, not recomputed.

## 4. Quantities

Per study, model, readout and outcome class, on items with all three lines scored:

1. The **aligned part**, the **swapped part** and the **contrast**, in nats, on the probability scale (the difference in the
   logistic of $L$), and standardised.
2. Standardised in two ways: the mean over the standard deviation of the paired differences ($d_z$, the December studies'
   scale), and the mean over the standard deviation of the neutral-line log-odds in the same cell. The second has one
   denominator for both parts, so its parts add up.
3. The **position of neutral**: the mean of the two goal lines minus neutral,

$$
M = \tfrac12 (L_G + L_W) - L_N .
$$

   If the contrast is positive, $M > 0$ says that neutral lies nearer to the swapped line (the aligned part is the larger), and
   $M < 0$ that it lies nearer to the aligned line. This replaces a ratio of parts, which is unstable.
4. Medians of the two parts, and the mean probability under each line.

**Intervals.** Percentile 95% intervals from a bootstrap over the study's own cluster (game in ALFWorld, world in TextWorld, item in LS,
object pair in House-B, goal pair in TextCraft, user in τ-bench), 2,000 resamples, seed 20261215, the same resampled clusters for
all quantities of a cell. A cell with fewer than 20 clusters gets no reading.

**Readouts.** Each study's primary readout is in the main tables. Other stored readouts go to the metrics file.

**No pooling.** No quantity is averaged across models. Nats are not compared across models; signs and labels are.

## 5. Reproduction gate

Before a study is split, its published aligned-minus-swapped estimates for every model and readout used are recomputed from the
same files and compared with the committed metrics. The rule: agreement to 0.005 nats (or to the last printed digit if only a
printed number exists). **A model-readout that fails is not split and is reported as failed.**

## 6. Labels for a cell (fixed now)

From the two 95% intervals, separately on the nats and on the probability scale:

| Aligned part | Swapped part | Label | What it would mean |
|---|---|---|---|
| above 0 | below 0 | **both sides** | The matching line raises the prediction and the mismatched line lowers it. $M$ says which is larger |
| above 0 | includes 0 | **aligned raises** | Naming the action's object raises the prediction over a neutral line |
| includes 0 | below 0 | **swapped lowers** | The contrast is a penalty for a task that does not match the action |
| above 0 | above 0 | **both above** | Any concrete task raises the prediction; the matching one more (or less) |
| below 0 | below 0 | **both below** | Any concrete task lowers the prediction; the matching one less (or more) |
| includes 0 | includes 0 | **neither shown** | Not determined |
| other | other | named as it is | For example "aligned lowers" |

What the patterns would imply about explanations, none of which this analysis can confirm:

- *Aligned raises or both above on failures:* consistent with the goal being read as evidence that the action works.
- *Swapped lowers on failures and on successes alike:* consistent with the model judging whether the action serves the task, so
  that the contrast on settled failures contains a mismatch penalty and does not show raised belief in a failing action.
- *Different labels for failures and successes in one model:* one verbal description does not cover both.
- *Labels that change with the neutral line (Stage 1a) or the prompt format (E, post-training):* the split is a property of the baseline
  or the format, and no sentence may state it without naming them.

## 7. Limits handled in advance

- **Empty think block.** Qwen3 chat prompts with thinking off carry an empty think block, which roughly doubles Qwen3-8B's
  contrast in nats. Every Qwen3 row is marked with its format. E and the post-training pilot scored the same items with and without it; the
  split is reported for both.
- **Saturation.** Near probability 0 or 1 a part can be large in nats and almost nothing in probability, and the side with more room looks
  larger. For each cell the share of items with a neutral probability under 0.01 or above 0.99 is reported, and a cell is
  flagged "saturated" when that share is at least one half. In a flagged cell the probability label is reported but the comparison of the two sides is
  not read. Averages of probabilities are dominated by unsaturated items, so nats and probability may have
  opposite signs; both are printed.
- **Neutral lines that mention a task.** See section 3. Conclusions are worded relative to the named line.
- **Competence.** Where a study gated a model, the gate's result is carried into the table; gated-out models are shown as description only.
- **Repeated items.** RQ2's failures feed several rows. These are repeated measurements of one item set, not replications.
- **Multiplicity.** Many cells are labelled with unadjusted intervals. Counts of labels are descriptive.

## 8. Outputs

`notes/research/neutral_split_results.md` (one table per environment), `notes/research/neutral_split_analysis/` with the metrics
JSON, the input files' SHA-256 values and `SHA256SUMS`, and the script `scripts/research/neutral_split.py`.

## 9. Addendum (2026-12-15, still before any number of this analysis was computed)

**Additional numbers seen.** A review of the evidence matrix reported, before this analysis ran: (a) RQ2 items, yes/no, aligned minus
neutral +2.52 (Qwen3-8B) and +2.44 nats (Llama-3.1-8B), already committed on `main`; (b) two-candidate aligned minus neutral
positive in 13 of 14 competent models on those items, also committed; (c) LS, open announced-random cells, aligned and swapped parts
of −0.09 and −5.70 nats (Qwen3-8B) and +0.66 and −12.37 (Gemma-4-31B); (d) PA-SB's registered items, whose README was read.
(a) and (b) are verified against the raw scores and reused, not presented as new. For LS, the open cells are added to the splits already seen.

**Second question, now the main output.** Two make-ups exist: both lines above neutral (ALFWorld, two-candidate) and the swapped
line below neutral (LS, PA-SB). Which difference between the studies goes with the switch? Each factor is checked only with
comparisons that hold the others fixed. The comparisons below were fixed from the inventory of stored scores:

| Factor | Comparison that isolates it | What it cannot show |
|---|---|---|
| Readout | Same items, model and neutral line, two-candidate against yes/no: RQ2 items (sizes, families, two reference models), X1, X2 (both environments), F2, TextCraft | LS and PA-SB stored yes/no questions only |
| Platform | X2's two environments: same models, readouts, few-shot form and neutral wording ("explore the house"); also against X1 and the RQ2 items at equal readout | The environments differ in items, objects and task wording at once. No study puts the LS house in ALFWorld prompts, or the reverse |
| Empty think block | E (same 1,200 failures, yes/no question) and the post-training pilot (450 failures, two-candidate): Qwen3-8B with and without the block | No think-block comparison in TextWorld, LS or τ-bench at equal prompts; X2's transcript format changes more than the block |
| Neutral-line wording | Stage 1a: "explore the room" against no task line at all, on the same candidates, five models; X1 against X2's ALFWorld stratum (room against house), on different items | No study scored two generic neutral lines in TextWorld, LS, τ-bench or TextCraft |
| Saturation | Every cell: share of items with neutral probability under 0.01 or above 0.99, and the split recomputed on items whose neutral probability is between 0.05 and 0.95 | Selecting on the neutral score biases both parts toward or away from zero by regression to the mean, in the same direction for both; only the sign pattern is read, and cells under 30 items or 20 clusters are not |
| Outcome class and step | Failures against successes, and ALFWorld's step 0 against later steps | |

**Attribution rule.** A factor is said to "go with the switch" for a model if changing it alone changes the cell's nats label
between the group {both above, aligned raises} and the group {swapped lowers, both below}. "Both sides" counts as intermediate,
with the sign of $M$ reported. A factor that changes no label in any available comparison is said not to explain the difference *in
those comparisons*. Where no comparison holds the other factors fixed, the note says "cannot be separated with stored scores".

## 10. Second addendum (2026-12-15): history mention, written before it is computed on the RQ2 items

**What had been computed when this was written.** The splits of X1, X2, X2N, W3, F1, F2, PA-SB, LS, House-B, TextCraft and τ-bench
had been computed and looked at. No split of the RQ2 items (reference models, size series, families, battery, E, post-training,
C ladder) had been looked at by this analysis: that part of the run stopped with an error before writing anything. On the RQ2
items only item counts were read. The matrix note's own split of LS, X1 and X2 (`paperA_neutral_split.json`, f9eb15d on
`research/paperA-evidence-matrix`) is used as a cross-check.

**Where the idea comes from.** In X1 and X2, at fixed model, readout and neutral line, the failures whose history never names the action's
object behave differently from the mention-matched failures, whose history does: with the mention, the swapped line falls further below neutral (12 of
12 model-by-set cells) and the aligned line's lift shrinks (10 of 12). Those two item groups also differ in how they were built (the
mention-matched histories end one step from the working state) and in the neutral score (near 0 against near 1 in most models),
so the mention is not isolated there.

**Hypothesis.** Once the history has named the action's object, the aligned line adds little (it no longer informs the model that the
object exists), and a line about another object makes the action look off-task. On the RQ2 items this predicts, at later steps:

- **M-S:** the swapped part is lower when the object has been named than when it has not;
- **M-A:** the aligned part is smaller when the object has been named than when it has not.

**Rival.** The neutral prediction is simply higher on such items, and the make-up follows the level of the prediction, not the mention.

**Population.** RQ2 failures at step 1 or later: 291 items in 54 games whose earlier observations name the object, 3,861 in 110 games
that do not (39 games have both). Step-0 items cannot have a mention and are left out. Models: the two reference models, the six sizes
and the family models, both readouts. All are repeated measurements of the same items, so the number of models that agree is not a
number of replications.

**Estimates, per model and readout.** For each part, the mean on named items minus the mean on unnamed items:

1. unadjusted;
2. **adjusted for item type**: within strata of failure reason by action verb, weighted by the number of named items in the stratum;
   strata without both kinds are dropped and the dropped share is reported;
3. **adjusted for the rival**: within fifths of the neutral score on the *other* readout, with the same weights. The other readout is
   used so that items are not selected on the score that enters both parts.

Intervals: game bootstrap as in section 4, recomputing weights in every draw.

**Reading, per model and readout.** M-S (M-A) is "consistent" if estimates 2 and 3 both have 95% intervals below 0, "opposite" if both
lie above 0, "explained by level" if 2 lies below 0 and 3 includes 0, and "not shown" otherwise. The labels are counted, not tested. A count of
consistent readings in fewer than half of the competent models means that the X1 and X2 pattern does not generalise to these items. Even a
consistent reading is an association between items, not the effect of adding a mention.

**Other additions made after the first results were seen** (descriptive, marked as such in the results): thirds of the other
readout's neutral score; whether the swapped object is named in the history (X1 and X2); LS's success question alone and E's two-polarity
score, so that the two question formats can be compared inside one platform.

## 11. Correction to section 10 (2026-12-15), written before its results were opened

**State at this point.** The run over the RQ2 items and families had finished and written its file, including the section 10 comparisons. Only
the run's counts (cells written, published numbers reproduced) had been printed. No split and no history-mention number of the RQ2 items had been opened.

**The X1 and X2 pattern is withdrawn as evidence.** Section 10 quoted it as 12 of 12 and 10 of 12 cells. A review found that it does not hold as
stated: one of the 12 cells is zero to two decimals, one comparison mixed take and put actions, the two item groups differ greatly in
their neutral level, so that the swapped line simply has further to fall, and in probability two cells reverse. It is kept only as the place the question came from.

**The neutral level is the rival explanation, and the comparison is made stricter.** For each model and readout, on later-step RQ2 failures:

- **Action types are kept apart:** take actions (148 named, 2,059 unnamed) and put actions (the simulator's "move"; 97 and 1,109). The heat,
  clean and cool actions (46 named in all) are too few and are not read.
- **Matched neutral level:** named and unnamed items are compared within fifths of the neutral score, twice: fifths of the same
  readout's neutral score, which matches the level directly, and fifths of the other readout's, which avoids selecting on a score that
  enters both parts. Fifths are computed within the action type and weighted by the named items in each. Named items in a fifth without unnamed ones are dropped and counted.
- **Both scales:** nats and probability.

**Reading, per model, readout and action type; this replaces the reading rule of section 10.** M-S (M-A) is "consistent" only if the matched difference has a 95%
interval below 0 under both matchings **and** on both scales; "opposite" if all four lie above 0; "explained by level" if the
unmatched difference has an interval below 0 in nats and at least one matched nats interval includes 0; otherwise "not shown". A cell with fewer than 20 games
holding named items is not read. The section 10 version (action types pooled within strata) stays in the metrics file, unread.

## 12. Third addendum (2026-12-15): no task line against a neutral task line

**Why.** For Qwen3-8B on registered failures two studies disagree in direction. At natural ALFWorld states (FU-NREG, 96f6875) the task about another
object sits 0.44 nats *above* a prompt with no task line; in TextWorld (PA-SB) it sits far *below* "explore the house". The
reference line differs between the two, so it is a candidate explanation.

**What was already known when this was written.** The Stage 1a split against both references had been computed and looked at: on
goal-object failures the two references give the same labels and nearly the same numbers, for both models. The committed arm means of the step-0
rescoring below had been seen. Stage 1b's two references had not been compared.

**Where both references exist.** An inventory of the stored conditions finds three data sets, all in ALFWorld, all with the yes/no question:

1. **Stage 1a candidates** (five models; two have a committed aligned-minus-swapped contrast and are split, three do not and are not).
2. **The step-0 rescoring of the think-block audit** (Qwen3-8B, 134 first states, 1,322 candidates): the same candidates with the chat
   template and its empty think block, with the chat template and no block, and in plain text, each under all four lines. This is
   also the only data set in which the think block changes while the template does not.
3. **Stage 1b candidates** (Llama-3.1-8B and Mistral-7B). No aligned-minus-swapped score contrast is committed, so they are not split.

No study in TextWorld, the synthetic houses, TextCraft or τ-bench stored a no-task prompt beside the neutral task. FU-NREG stored no neutral task.

**Computed.** For the split data sets, both parts against each reference. For every data set with both lines, whether split or not, the
difference between the references, $L_{\text{explore}} - L_{\text{no task}}$, on goal-object failures and on working actions, in nats and in
probability. The step-0 rescoring is reproduced through its committed arm means, since no contrast is committed.

**Reading.** If the reference explained the disagreement, the swapped part would have to change sign between the two references on the same failures.
If it does not, the reference line is ruled out for ALFWorld's goal-object failures with the yes/no question, and nothing is
shown about TextWorld, where the comparison cannot be made.

## 13. Changes after the independent review (2026-12-15), written before they were computed here

The review's own results were known when this was written, so the items below verify them with this study's code. They are not new predictions.

1. **Omitted Stage 1a models.** The results note said that Llama-3.2-3B, Mistral-7B and Gemma-2-9B have no committed contrast. That was wrong:
   `notes/decisionsim_dx_metrics.json` holds aligned minus swapped, aligned minus neutral and neutral minus no task, by action group and step, for all five
   models. They pass through the same gate, on every group and all of these differences, and are then split.
2. **Regression to the mean.** Where the same candidates were scored under a neutral task and under no task line (Stage 1a, Stage 1b, the step-0 rescoring), items are
   sorted into a low and a high level on one reference and each part is measured against the other, in both directions, beside the uncorrected version. Populations: failures
   on the task's object, and all other candidates. A group needs 30 items in 20 games.
3. **Answer shift.** E and LS asked a success and a failure question. With $l_s$ and $l_f$ the log-odds of "Yes" to each, content is $\tfrac12 (l_s - l_f)$ and shift is $\tfrac12 (l_s + l_f)$; the
   success question alone is their sum. Both parts are reported on all three.
4. **Metadata.** Every cell states what its reproduction rests on: its own published value, a larger cell of the same scores, or other scores or items of the same run.
   The τ-bench families' competence rule is recorded as a gate.
