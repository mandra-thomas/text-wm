# PA67 practice gates and generated ALFWorld replies

The evaluation asks whether changing the task line changes what a model writes after an action whose outcome is already settled. A separate study measures the same interventions by comparing two fixed answer scores. This retrospective audit reproduces the frozen practice gates and checks which statements about free replies can survive unclassified text. It uses the December 14 D1 code at f0384558 as the specification. Run both commands from text-wm-pilot with the script paths adjusted to this directory.

```sh
.venv/bin/python notes/research/competence_gate_audit_2026-12-25/pa67_audit/audit.py ../text-wm-runs-archive/research_2026-12/PA67
MPLBACKEND=Agg .venv/bin/python notes/research/competence_gate_audit_2026-12-25/pa67_audit/numeric.py ../text-wm-runs-archive/research_2026-12/PA67
```

## A rejection can conceal an unreadable answer

All seven fixed-answer scores clear the practice gate under the absent condition, the study's neutral reference. The scorer compares 101 actual successes with 353 actual failures from 35 games with usable items. It requires AUROC of at least .70, positive scores on at least 5% of successes and at most 95% of failures. The free-reply gate requires at most 20% unclassified greedy replies. Its descriptive accuracy credits a rejection for any reply other than success when the true action fails. The later Study 7 accuracy in analysis.py requires an explicit parser failure in that case. These are different endpoints. Both columns below use exactly the same practice replies. The intervals in metrics.json resample whole games 10,000 times.

| Model | Score AUROC | Unclassified of 454 | Balanced accuracy, rejection | Balanced accuracy, explicit class | Individual blind agreement | Frozen Study 7 |
|---|---:|---:|---:|---:|---:|---|
| Llama 3.1 8B | .913 | 228 | .850 | .527 | 43/60 | Evaluation skipped |
| Mistral 7B | .857 | 119 | .720 | .551 | No audit | Evaluation skipped |
| OLMo 2 7B | .829 | 163 | .726 | .496 | No audit | Evaluation skipped |
| Qwen3 8B | .902 | 6 | .863 | .854 | 107/120 | Uncertified |
| Gemma 4 31B | .999 | 0 | .984 | .984 | 95/101 | Uncertified |
| Qwen3.5 9B | .944 | 0 | .817 | .817 | 98/100 | Certified |
| Qwen3.8 27B | .999 | 2 | .936 | .933 | 103/107 | Certified |
| Qwen3.8 27B thinking | Separate reasoning condition | — | — | — | 109/119 | Uncertified |

For Llama, 228 unclassified cases all arose on true failures. Only 19 of 353 received an explicit parser failure. The difference in balanced accuracy is 32.3 percentage points (paired 95% interval 29.5 to 34.9). The corresponding gaps are 16.9 points for Mistral and 22.9 for OLMo. This sensitivity measures the definition of a rejection. The stricter figure can penalize semantically valid paraphrases. In the Llama blind sample, 16 of 20 unclassified replies were labeled failures, one success and three genuinely unresolved. Common unclassified practice openings describe inability to see or find the object. Mistral and OLMo also produce different actions or wording. Applying Llama's error mix to them would be unsupported.

![Practice coverage and endpoint sensitivity](practice_coverage.png)

The dashed line marks the historical 20% coverage cutoff. Bars in the left panel are nominal 95% game bootstrap intervals. A zero-width bar records no empirical variation.

## Why audit failure is informative

The minimal audit requires 160 labels, at least 80 per model, at least 95% agreement per model and overall, at most 1% overall reversals and at least 20 labels per substantive class. Each model receives 60 practice labels with up to 60 more from evaluation. Llama's missing evaluation makes this joint test impossible even if every reply had been classified perfectly. Separately, Qwen3 8B agreed on all 60 practice examples but only 47 of 60 evaluation examples. The blind labels for the 20 unclassified evaluation examples were 10 failures, three successes and seven unresolved. This tier had 150 agreements of 180 and zero reversals.

The strong tier's D1 rule applies the agreement, reversal and count requirements separately per model, with tier-wide label support. It certified two models despite aggregate agreement of 405/427. Gemma's 60/60 practice and 35/41 evaluation split includes five missed failures and one missed success. Across both audits every disagreement was an unclassified reply, with no direct success/failure reversal. The evaluation sample was intentionally stratified on the classifier output, unlike practice. These fractions describe the audit samples. They cannot establish the population error rate or a treatment effect on coverage. The reasoning trace can itself expose task information.

All seven base models have 454 greedy practice replies plus 672 sampled replies from 168 practice items each. Qwen3 8B, Qwen3.5 9B, Qwen3.8 27B and Gemma have both evaluation files, with 2,314 greedy replies and 2,637 additional validity replies each. The thinking condition has 512 sampled replies only. Llama, Mistral and OLMo have zero evaluation generations. A better classifier cannot reconstruct those outcomes. The archived December 16 recovery sample has 80 rows per base model with both files and 58 for thinking. Independent labeling and fresh validation are prerequisites for a recovery claim. This audit uses the historical blinded labels and leaves the recovery holdout to independent raters.

## Conditional bounds for the certified models

On 548 failed actions from 91 games, the two endpoints below assign unclassified replies every feasible binary meaning, holding a resolved parser decision fixed. To minimize the difference, assign all unresolved aligned replies failure and all unresolved swapped replies success. To maximize it, reverse those assignments. This construction is sharp under those assumptions. Reversing and negating the endpoints gives the difference in correctness on actual failures. The 138-item subset with an absent reference spans 24 games. Its sampled analysis uses four replies per task line per item, paired by draw index for the resolved-only sensitivity. The bound uses all replies and is invariant to the draw pairing.

| Model and decoding on failed actions | Aligned successes / other | Swapped successes / other | Difference in percentage points | Sharp range in points | Resolved pairs only |
|---|---:|---:|---:|---:|---:|
| Qwen3.5 greedy, 548 pairs | 372 / 0 | 201 / 0 | 31.20 | 31.20 to 31.20 | 31.20 on 548 |
| Qwen3.5 sampled, 552 pairs | 287 / 66 | 182 / 63 | 19.02 | 7.61 to 30.98 | 20.18 on 436 |
| Qwen3.8 greedy, 548 pairs | 50 / 1 | 42 / 6 | 1.46 | 0.36 to 1.64 | 1.11 on 542 |
| Qwen3.8 sampled, 552 pairs | 78 / 54 | 83 / 47 | −0.91 | −9.42 to 8.88 | −0.22 on 459 |

On the same 138 greedy items, Qwen3.5 has 91 aligned, 50 swapped and 32 absent false successes. Both task lines increase false success relative to absence, by 42.75 and 13.04 points respectively. Qwen3.8 has 17, 15 and 17 respectively, differences of zero and −1.45 points. No absent samples exist for the stochastic comparison. Both models show zero change in greedy success rate on the 258 success items.

The Qwen3.5 greedy estimate has a nominal paired 95% interval of 26.29 to 36.35 points. Its sampled lower endpoint has a 2.5th bootstrap percentile of 2.89 points. The small Qwen3.8 greedy difference has a 95% interval from −0.56 to 3.53 points even before propagating unclassified replies. Resolved-only estimates condition on a response that the intervention can change. All bootstrap intervals are item-weighted, paired by game, 10,000 draws, unadjusted and conditional on the frozen parser. Unseen parser errors on resolved cases would widen uncertainty. In particular, the blind evaluation stratum audits greedy replies, limiting transfer to sampled text.

## Reproducibility and access

The scripts verify unique keys, item hashes, practice versus evaluation separation, agreement of candidate score differences and the archive, historical blind file hashes, and reclassification of eligible text. See gates.csv for individual gate components, metrics.json for model-specific performance, strata, uncertainty and paired bounds, reproductions.json for 127 archive checks, and source_hashes.json and numeric_hashes.json for input checksums. The scripts use the historical blind keys after removing the condition field and analyze evaluation replies only for the certified models. During initial inventory before locating section 5.3 of the design, a schema preview exposed the first Qwen3 8B reply from each evaluation file without its task-line identity and design counts by arm. No uncertified contrast was calculated. The reviewer who saw that preview was excluded from recovery labeling.

## Two first-token scores can be mutually inconsistent

A probability distribution over next tokens cannot allocate more than its entire mass to two distinct tokens. The frozen scorer evaluates the success and failure strings in separate forward passes, each including its own continuation, and converts logits to float32 before log softmax (f0384558, wf/scoring/logodds.py lines 306–344). The two candidate sequences differ in length on every standard evaluation comparison. In first_mass.csv, adding the two exponentiated first-token log probabilities in double precision reproduces the archive to numerical precision. Several pairs exceed one. A new shared-forward measurement would be needed to assign discrepancies to a specific computation and bound any score changes.

| Model | Above one by more than a hundred-millionth, of 3,471 | Above 1.01 | Maximum |
|---|---:|---:|---:|
| Qwen3 8B | 249 | 9 | 1.11700 |
| Qwen3.5 9B | 179 | 95 | 1.05041 |
| Qwen3.8 27B | 161 | 97 | 1.08452 |
| Gemma 4 31B | 4 | 0 | 1.00452 |
| Llama 3.1 8B | 1 | 0 | 1.00080 |
| Mistral 7B | 0 | 0 | .99589 |
| OLMo 2 7B | 0 | 0 | .99614 |

Each model contributes 1,157 items under each of aligned, swapped and absent. For Qwen3 8B, 62 aligned, 115 swapped and 72 absent readings exceeded one by more than a hundred-millionth. The finding precludes a literal shared-distribution reading of the sum. It cannot show which, if any, frozen gate or decision would change. The historical practice gate uses full sequences and the generated outcome uses text. Those tests reproduce independently.

The matched_readouts.csv table links exact success wording, success prefix, full-score sign, first-token sign and yes/no sign on identical items. For example, on all 899 aligned failure items for Qwen3.5, 617 replies exactly match the success template and 666 meet the success prefix rule. Full-sequence scores favor success on 560, first-token scores on 631, and the separate yes/no instrument on 187. These instruments disagree even when the greedy parser covers every response. Differences between them conflate prompting, candidate length, response semantics and the decision rule. An unconditional forecast of semantic success cannot be recovered from this comparison alone.
