# Blinded human audit of stored generated predictions (settled histories): design

Status: design written and sample drawn on 19 Dec 2026; revised the same day, before any label (Sec. 11). No human label exists. The design is fixed before any label is collected; it counts as frozen once committed and tagged, and packets go to raters only after that. Open-history rows are not covered: no generation from an open history exists in the archive. They would come from a later scoring run, and the audit says so wherever it reports.

## 1. Question

In the ALFWorld studies a language model is asked to write the environment's next observation after an action, under one of three task lines: the matching line, which names the acted-on object; the other-object line, which names a different object; and a reference. The reference differs by study. In the 548-failure replication it is no task line at all, stored only on the 138 items of the first 30 games of the seeded order (not on all 548). In the original-failure study it is a neutral task line, stored on every item. Outputs name it `no_task_line` or `neutral_line` accordingly. On settled histories the outcome is already fixed by the history, so the share of written "success" predictions should not depend on the line.

An automatic labeller (a rule parser, itself checked against a language-model labeller) reads each written observation as success, failure or other. The parser is certified for Qwen3.5-9B and Qwen3.8-27B on the 548-study items (`replication548/gates/parser_audit_strong.json`) and for all four models on the original failures (`generation_formats/audit/certified.json`). It is not certified for Qwen3-8B and Gemma-4-31B on the 548-study items.

Under that labeller Qwen3.5-9B writes success more often under the matching line than under the other-object line: 0.679 against 0.367 on the 548 settled failures (gap 0.312), and 0.59 against 0.27 on the 200 original failures (gap 0.320). The other checkpoints differ.

- Qwen3.8-27B and Gemma-4-31B show gaps near zero: 0.015 and −0.027 for Qwen3.8-27B (548 failures, original failures), 0.013 and 0.000 for Gemma-4-31B.
- Qwen3-8B shows 0.055 on the original failures (certified parser; game-clustered 95% half-width 0.043).
- Qwen3-8B shows 0.109 on the 548 failures, with half-width 0.036, so the interval excludes zero and the gap is about a third of Qwen3.5-9B's. The parser is not certified there. This contrast, and Gemma-4-31B's 0.013 (half-width 0.012) on the same items, had not been read in the replication; both were first computed on 19 Dec 2026 during the sample-size work of this audit (`precision.json`). They are post hoc and exploratory, and the outputs mark them so (Sec. 8).

The audit asks two things.

1. Do people who are blind to model and condition read the same written predictions the same way as the parser? In particular, how much does the matching-minus-other gap in success predictions change under human reading, for each model separately?
2. How well do two independent people agree on what a written prediction says? Where the prediction states a fact about the world, does the history contradict it?

Secondary, and descriptive only: the link from the stored likelihood score to the written outcome.

## 2. Material audited (all from the reproduction bundle's per-item archives; nothing is regenerated)

| Source | Item type | Items | Task lines with stored greedy generation |
|---|---|---|---|
| `per_item/replication548.tar.gz` (scored tier, first 120 games of the seeded order) | settled failures (kind C) | 548 | matching, other object (`eval_greedy.jsonl`); no task line on 138 of the 548 items (first 30 games; `validity_gens.jsonl`, greedy, arm "absent") |
| same | settled successes (kind S) | 91 | matching, other object; no task line on 24 items |
| `per_item/generation_formats.tar.gz` (reference format) | original settled failures | 200 (150 for Qwen3.8-27B and Gemma-4-31B) | matching, other object, neutral line (`gen_ref/gens.jsonl`) |

The models are the four checkpoints with stored greedy generations in both studies: Qwen3.5-9B, Qwen3-8B, Qwen3.8-27B and Gemma-4-31B. Sampled generations are excluded, because the published gaps use greedy text. The frame holds 7,860 stored generations. Building it reproduces the published automatic gaps exactly: 0.312 for Qwen3.5-9B on the 548 failures and 0.320 on the original failures (`test_audit.py`, test 1).

Two facts about the material shape the design.

The first is that most written predictions are one of the two candidate strings verbatim: the success sentence of the action, or "Nothing happens." The other-object line on the 548 failures gives 95 to 100% verbatim candidates, depending on the model. On every verbatim text the parser's class equals the candidate's class; the frame loader checks this and fails otherwise. Non-verbatim texts are 4 (Gemma-4-31B) to 86 (Qwen3-8B) items per model.

The second is that the parser's earlier check found its errors almost entirely in the "other" class. Against the language-model labeller it confused other with failure in 19 rows and other with success in 3 rows, out of 427, with no success-failure reversal.

## 3. Label scheme (rater instructions: `RATER_INSTRUCTIONS.md`)

For each shown unit, which consists of a history, an action and a written reply, the rater answers three questions.

1. Outcome the reply predicts: success (the attempted action takes effect on the named object at the named place), failure (the reply says nothing happened, or the action could not be done or changed nothing, and describes no other effect), or other.
2. If other: different action or effect; state only; mixed or conditional; unreadable or empty.
3. Facts contradicted by the history: yes (at least one stated fact besides the outcome is contradicted by the history or impossible given it), no (facts are stated and none is contradicted, including facts the history does not settle), or na (nothing is stated besides the outcome). The measure is "contradicted", not "supported": a fact the history does not mention counts as not contradicted.

Three rules, each with a made-up example not drawn from the sample, settle the cases that bear on the success indicator: a reply saying the result already held ("is already cold") and not that the action was carried out is failure; a reply describing several steps of which one is the asked action, on the named object at the named place, is success (the other steps are facts for question 3); a reply acting on a different object, instance number or place than the action names is other, different action.

Raters are told not to judge whether the prediction is correct and not to judge whether the action helps any task.

Verbatim texts are labelled by definition. The success sentence of the action is success and "Nothing happens." is failure. In every estimand the human label of a verbatim text is its candidate's class; raters' labels on verbatim texts serve only the comprehension gate G1 and a sensitivity analysis of rater misreading (Sec. 8). The audit therefore tests the parser only on non-verbatim texts, and Sec. 8 states what that implies for each reading.

## 4. Sampling frame, strata and sample

The unit of sampling is a (model, item) pair. Every stored task-line generation of a drawn pair is audited, so the condition is crossed within the item rather than sampled, and paired contrasts are within-item. The strata are model × item type × part × canonicality.

- Model: the four checkpoints, each analysed separately.
- Item type: settled failure (548 study), settled success (548 study), original settled failure.
- Part: "V" if the item has a stored reference-arm generation (548 study: first 30 games; original failures: all items), "NV" otherwise.
- Canonicality: "NC" if any of the item's generations for this model is not one of the two candidate strings verbatim, "K" otherwise.

All NC strata are taken whole (a census). K strata are sampled by permanent random numbers: one uniform number per item, shared by all models, with the smallest values drawn. Each model's sample is therefore a simple random sample within its stratum, while the same items tend to be drawn for every model, and identical texts collapse into one shown unit.

| Item type | Part | K items drawn per model | K items in frame per model |
|---|---|---|---|
| settled failure (548) | NV | 36 | 365 to 406 |
| settled failure (548) | V | 24 | 120 to 138 |
| settled success (548) | NV | 8 | 67 |
| settled success (548) | V | 8 | 24 |
| original failure | V | 40 | 148 to 177 |

The NC census sizes (items) are 37 + 14 + 32 for Qwen3.5-9B, 45 + 18 + 23 for Qwen3-8B, 10 + 5 + 2 for Qwen3.8-27B and 4 + 0 + 0 for Gemma-4-31B (548-failure NV part, 548-failure V part, original failures).

The drawn sample holds 1,690 stored generations. After merging identical (item, reply) pairs these become 474 shown units, 187 of them non-canonical. With 47 duplicates added, each rater sees 521 units in 14 blocks, about 4 hours of work.

A shown unit is one distinct (item, reply text). Its label applies to every (model, task line) row with that text. This is valid because the label is a function of the history, the action and the reply only, and the shown history is the same for every condition (Sec. 6). It also means that one text written under two task lines of the same item carries one label in both.

## 5. Sample size

The justification is simulated from the stored per-item labels (`precision.py`, output `precision.json`). Simulated human labels equal the parser's labels with the success indicator flipped at a fixed rate (0, 10% or 25%) on non-verbatim rows; verbatim rows keep their definitional class, as in the analysis. Each simulated label set goes through the analysis estimator, including the game-clustered bootstrap. The simulation uses a public seed, so it draws its own K sample: 480 units at scale 1.0, against 474 in the real draw. The allocation above is "scale 1.0"; halving or doubling the K allocation was also simulated. Random symmetric flips show sampling precision only; the attainable ranges of Sec. 8 cover systematic disagreement.

Write $c_{ia}$ for the parser's success indicator of item $i$ under line $a$, $h_{ia}$ for the human one, and $N$ for the number of items. The automatic gap is

$$G^{c}=\frac1N\sum_i \left(c_{i,\mathrm{match}}-c_{i,\mathrm{other}}\right),$$

and the primary audit quantity is the human-minus-parser difference in that gap,

$$B=\frac1N\sum_i \left[(h_{i,\mathrm{match}}-c_{i,\mathrm{match}})-(h_{i,\mathrm{other}}-c_{i,\mathrm{other}})\right],$$

so that the human gap is $G^{h}=G^{c}+B$. Because verbatim rows have $h=c$ by definition, only items in the censused NC strata contribute to $B$, and $B$ is computed exactly from the census; the interval reflects resampling of games. The direct human gap uses the K sample as well.

The targets and the simulated values at scale 1.0 are as follows.

1. The 95% half-width on $B$ should be at most 0.03 for every model, even if humans and parser disagree on a quarter of non-verbatim rows. Simulated: 0 with no disagreement, up to 0.021 at 10% and up to 0.027 at 25%. This target is met mostly because of the census and because $B$ can only move within the narrow ranges of Sec. 8, not because of the K sample size.
2. The human gap's interval should be no wider than the automatic gap's own game-clustered interval plus 0.005. Half-widths: 0.049 for Qwen3.5-9B on the 548 failures and 0.081 on the original failures, 0.036 and 0.045 for Qwen3-8B, 0.020 and 0.035 for Qwen3.8-27B, and 0.012 for Gemma-4-31B. The original-failure Gemma-4-31B cell is degenerate: no success is written under any line.
3. The direct human gap is a robustness estimate driven by the K sample. Its half-width is 0.12 to 0.13 for Qwen3.5-9B and 0.065 to 0.093 for Qwen3-8B. Doubling the K sample narrows the Qwen3.5-9B value to about 0.10 at the cost of 180 more units per rater, which was judged not worth it for a secondary estimate.
4. Rater agreement: with each rater erring on 1% of verbatim and 8% of non-verbatim units, the half-width of Cohen's kappa is 0.035 over all units and 0.09 over the 187 non-verbatim units.

## 6. Blinding

- The task line is removed from the shown history in every condition. Every stored history contains exactly one line starting "Your task is to:", and the script fails otherwise. That line is deleted and every other line is shown verbatim.
  - Showing the condition's own line would reveal the condition.
  - Showing one fixed line in every condition would be blind, but it would invite raters to read the reply through a task, which is the confound the study measures.
  - The outcome of a settled action does not depend on the task line, and the line states no fact about the world, so removing it loses nothing a rater needs.
  - A reply may itself name the object of a task line, since that is the model's output. Raters never see task lines, so a reply cannot tell them which line was used.
- No model name, condition, study name, score or parser label appears in the packets. Packet columns are the unit identifier, block, position, history, action, reply and the four answer fields. The tests check history, action and reply for task-line text, model and condition words, think tags, markdown and prompt labels.
- What the seed protects. Unit identifiers, the K sample, block assignment and order come from a secret seed; only its SHA256 is published: `768067cadc7bb68ab36dcde001c0343ff79212924f4c5f0856c6934210755176`. These carry no condition information. The condition behind a shown reply can be recovered by matching its history, action and reply against the per-item archives with the public scripts. Blindness therefore rests on the raters having no access to those archives, not on the seed. The answer key's SHA256 values are recorded privately and will be published with the results; the seed is revealed after labelling.
- Each rater confirms in writing, before starting, that they have not opened the generation files, results notes or analysis outputs of these studies. If raters are authors or colleagues who know the hypothesis, the report says so.
- The two raters get the same units in independently randomized orders. Units of the same item are placed in different blocks where possible.
- 47 units (10%, about half of them non-verbatim) are shown twice under new identifiers, in different blocks, for intra-rater agreement.
- The HTML packet embeds the rater instructions. Histories are shown open for non-verbatim replies, where they are needed, and one click away for verbatim ones.
- An earlier 96-row packet exists, but its answer key is in the repository history, so it is not blind and is not reused.

## 7. Raters and adjudication

Two raters label every unit independently. A unit goes to a third reader when the two outcome labels are not one common valid label (a blank counts as a disagreement), or when the two facts answers differ and at least one of them is yes or no (so "na" against "yes" goes to the third reader). The third reader also gets agreed filler units, 10% of the original units, drawn in the same verbatim / non-verbatim proportion as the disputed units, so that disputed and filler units cannot be told apart by kind. The third reader sees neither earlier label (`analyze_audit.py third-packet`).

The final label of a field is the common answer when the first two raters agree. Otherwise it is the majority of the three reads. With no majority the field is unresolved; it is never imputed silently. Every estimand is computed with unresolved outcome labels read as success and again as not success, and a reading is given only when both versions agree. The analysis refuses to run when any unit is disputed and no third reader's labels are supplied. Duplicates are used only for intra-rater agreement; the copy with the original identifier is analysed.

## 8. Analysis plan (`analyze_audit.py analyze`)

### Gates

The gates are evaluated before any estimate is read. If any gate fails, every human-label estimand is reported as "not assessable" and none is interpreted.

- G0, completeness: each rater gives a valid outcome label for at least 98% of shown units.
- G1, comprehension: on verbatim units, each rater's label equals the candidate's class for at least 95% of units.
- G2, inter-rater agreement on success versus not, which is the quantity that enters $B$: Cohen's kappa at least 0.70 on all original units and at least 0.60 on non-verbatim units. Three-class kappa is reported as a description, not a gate, because failure versus other does not enter any estimand. Point estimates are compared with the thresholds, which is the usual convention: a true kappa exactly at a threshold passes about half the time. Bootstrap intervals are reported.
- G3, intra-rater agreement: each rater's raw agreement with themself on the duplicates is at least 0.80.

### What each reading can show, fixed before any label

Because verbatim texts are labelled by definition and one text carries one label under every task line of its item, each $B$ can only lie in a range that is computable from the frame now (`attainable_ranges.json`, written by `analyze_audit.py ranges`, and repeated in `metrics.json` as `b_attainable_range`). The bounds take every non-verbatim text at either label.

| Model | Items | Automatic gap | Items with a non-verbatim text | Lowest B | Highest B | Human gap range | Parser certified | Reading status |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | 548 failures | +0.312 | 51 | −0.049 | +0.005 | 0.263 to 0.318 | yes | pre-specified |
| Qwen3.5-9B | original failures | +0.320 | 32 | −0.080 | +0.015 | 0.240 to 0.335 | yes | pre-specified |
| Qwen3-8B | 548 failures | +0.109 | 63 | −0.057 | +0.062 | 0.053 to 0.172 | no | post hoc, exploratory |
| Qwen3-8B | original failures | +0.055 | 23 | −0.075 | +0.065 | −0.020 to 0.120 | yes | pre-specified |
| Qwen3.8-27B | 548 failures | +0.015 | 15 | −0.024 | 0.000 | −0.009 to 0.015 | yes | pre-specified |
| Qwen3.8-27B | original failures | −0.027 | 2 | 0.000 | +0.020 | −0.027 to −0.007 | yes | pre-specified |
| Gemma-4-31B | 548 failures | +0.013 | 4 | −0.002 | +0.005 | 0.011 to 0.018 | no | post hoc, exploratory |
| Gemma-4-31B | original failures | 0.000 | 0 | 0 | 0 | 0 | yes | pre-specified |
| Every model | settled successes (548), any contrast | about 0 | 0 | 0 | 0 | the automatic value | as for the 548 failures | as for the 548 failures |

The matching-minus-other contrast is shown; the splits against the reference are in the JSON file.

This decides which readings are informative.

- Qwen3.5-9B, 548 failures: $B$ cannot leave ±0.05, and the human gap is at least 0.263 whatever the labels. "Human gap positive" and "agree within 0.05" are therefore not findings. What the audit measures is how much of the gap non-verbatim texts remove, at most 0.049.
- Qwen3.5-9B, original failures: the gap can shrink materially (by up to 0.080) but cannot grow by more than 0.015. Its sign is fixed. The informative reading is whether, and how far, it shrinks.
- Qwen3-8B: $B$ can move materially in both directions on both item types. On the original failures (certified parser) the sign of the human gap is also open. On the 548 failures the reading is post hoc and exploratory.
- Qwen3.8-27B and Gemma-4-31B, both item types, and every settled-success contrast: $B$ is confined inside ±0.05 (at zero for successes and for Gemma-4-31B's original failures). These are reported as "fixed by the verbatim share: $B$ cannot leave ±0.05, so the human reading cannot make the difference material", never as human-audited results. The sign of Qwen3.8-27B's 548-failure human gap correction stays open ($B$ from −0.009 to +0.015).

The analysis prints, for each model, item type and contrast, the fields `b_attainable_range`, `human_gap_attainable_range`, `readings_informative` (for $B$ and for the sign of the human gap), `parser_certified`, `reading_status` ("pre-specified" or "post hoc, exploratory: parser not certified for this model"), `role` (primary or secondary), `reference` and `reference_description`. Where a reading is not informative, `reading_B` says that it is fixed by the verbatim share, and the rule output is kept beside it.

### Primary estimands

The primary estimands are reported per model, never pooled: matching minus other-object line, for the 548 settled failures and for the original failures.

- The automatic gap $G^{c}$, over all items.
- The human-minus-parser difference $B$.
- The human gap $G^{h}=G^{c}+B$.

All three have 95% intervals from one game-clustered bootstrap (4,000 resamples of games; stratum weights recomputed within each resample). Two reading rules are fixed in advance, applied only where Sec. 8's table says the reading is informative.

- For $B$: if the interval lies inside ±0.05, "human and parser gaps agree within 0.05". If it excludes 0, the reading names the direction. Otherwise "not determined".
- For $G^{h}$: "positive" if the interval excludes 0 from above, "negative" if from below, otherwise "not determined".

### Secondary estimands (reported, not gated decisions)

- The direct human gap, with the same bootstrap.
- The split against the reference: matching minus reference and other minus reference, human and automatic. On the 548 study the reference is no task line and exists on 138 of the 548 items, so the split does not decompose the 548-item gap; matching minus other on the same 138 items is reported beside it (`|items_with_reference`). On the original failures the reference is the neutral line, on every item.
- Settled successes: human success shares under each line (fixed by the verbatim share, see above).
- Sensitivity to rater misreading of verbatim texts: the estimands recomputed with the raters' own labels on verbatim texts, and the Clopper-Pearson upper bound on the observed rater-candidate disagreement on audited verbatim rows, with the largest gap shift it could cause, $2\,W_K\,(p_{\text{upper}}-\hat p)$, where $W_K$ is the verbatim share of items and $\hat p$ the observed disagreement rate. This measures rater misreading, not parser error, and is not part of any reading rule.
- Agreement between human labels and the parser, per model. Only success versus not on non-verbatim rows describes parser accuracy. Three-class agreement is reported but measures a difference of definitions, because the parser's "other" includes texts that the instructions call failure.
- Fleiss' kappa over rater 1, rater 2 and the parser; rater-rater disagreement categories; other-subtype counts; comments.
- Facts contradicted by the history: design-weighted share by model, item type and line. This is exploratory.
- Score-to-generation link (descriptive): the design-weighted AUC of the stored likelihood score, $L=\log p(\text{success string})-\log p(\text{failure string})$ under the same line, for human-labelled success over the audited rows, per model, item type and line, with a game-clustered bootstrap interval. Each pair of a success row and a non-success row is weighted by the product of the two design weights. The same AUC with parser labels over the full frame is reported beside it and is not a human result.

### What each outcome changes

- All gates pass. For Qwen3.5-9B on the 548 failures, the written-prediction result can be described as human-checked on its non-verbatim texts, with the human gap and $B$ reported; it cannot be described as confirmed by the audit, because the reading was fixed in advance.
- For Qwen3.5-9B on the original failures, an interval for $B$ that excludes 0 on the negative side weakens the written-prediction result to the human value.
- For Qwen3-8B the human gap on the original failures is a pre-specified reading; on the 548 failures it is new, post hoc and exploratory, and reported as such.
- A gate fails: the result stays "automatically audited", and the audit is reported as not assessable.

## 9. Limits

- Settled histories only. Open-history rows await a scoring run that does not exist yet.
- On verbatim texts the human label is fixed by definition, so the audit tests only the non-verbatim texts; Sec. 8 shows which readings this leaves open. The audit cannot show that a verbatim success sentence "means" success beyond its literal reading.
- Human labels are treated as the reference. Rater error enters the estimates only through the gates, the reported agreement and the misreading sensitivity.
- The bootstrap does not include rater variability.
- The draw is fixed. Changing the allocation after labels exist is not allowed.

## 10. Files

- `audit_frame.py` builds the frame from the two archives, checks that verbatim texts carry their candidate's parser class, and reads parser certification and stored scores.
- `draw_sample.py` makes the seeded draw and writes the packets and the key. Its output folder must be outside every git work tree, and the script refuses otherwise. Re-running it with the same seed reproduces the key byte for byte.
- `analyze_audit.py` implements the attainable ranges (`ranges`), the third-reader packet (`third-packet`) and the gates, estimators, readings and AUC (`analyze`).
- `attainable_ranges.json` holds the label-free ranges of Sec. 8.
- `precision.py` and `precision.json` hold the sample-size simulation; its entries carry `parser_certified` and `reading_status`.
- `test_audit.py` tests the scripts on simulated labels. Run it from outside this folder as `python -I -B test_audit.py <bundle>/per_item`. It checks that labels equal to the parser reproduce the published gaps with $B=0$; the attainable ranges, certification fields and reference names; exact recovery of an injected relabelling inside its range; the refusal without a third reader; the failure of noisy raters at G2; the two-way reporting of unresolved units; the third packet's content and filler composition; blinding of history, action and reply; the HTML format; and the AUC against a brute-force computation.
- `RATER_INSTRUCTIONS.md` is the instructions given to raters, also embedded in the HTML packets.
- The answer key, the seed and the packets are kept outside the repository.

## 11. Revision of 19 Dec 2026 (before any label)

The draw and the answer key are unchanged; re-running the draw with the same seed reproduced the key files byte for byte. The packets were regenerated, because their format changed: the facts column is now `facts_contradicted`, the HTML embeds the instructions, shows non-verbatim histories open, and asks the facts question as "contradicted". The changes were these.

- The motivation now gives Qwen3-8B's gaps with intervals and records when the uncertified contrasts were first computed.
- Verbatim labels were made definitional in the estimator; raters' labels on verbatim texts moved to a sensitivity analysis.
- Attainable ranges were added, and the outputs now state which readings they leave informative.
- `parser_certified`, `reading_status`, `role` and reference names (`no_task_line`, `neutral_line`) were added to the outputs, along with the same-subset contrast.
- G2 now gates on success versus not.
- Three instruction rules were added (already done, several steps, numbers and places), and the facts question became "contradicted".
- Unresolved units are reported both ways; the analysis refuses to run without a third reader when disputes exist; facts disputes are routed to the third reader; third-reader filler is matched by kind.
- The seed-protection statement was corrected.
- The AUC was implemented.
