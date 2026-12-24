# Heterogeneous evidence: completed CPU investigation, 24 December 2026

## Scientific assessment

The completed analyses do not establish useful item-specific evidence recovery. They strengthen the case for a small, technically qualified experiment in which the warranted update varies while the ordinary history, message and action remain identical. That comparison is absent from the audited Paper A and Paper B studies. It is a specific gap in this research program, not a claim of global novelty.

All results below are exploratory reanalyses of existing predictions or programmed-control calculations. There are no new language-model predictions. Original gates and frozen readings remain unchanged. Independent design, implementation and results reviews are in `reviews/`.

## What Paper B already answers

Paper B studies how training on histories produced by different action-selection policies changes predictions, including interventions using exact propensity weights and comparisons with alternative correction strategies. Its informative house environments already contain varying warranted updates. It would therefore be incorrect to claim that heterogeneous evidence, or preservation of legitimate goal information, is entirely new to this project.

We verified 728 archived inputs and reproduced the original aggregate checks before evaluating the new diagnostics. The symbolic correction study contributes 26 seeds, 13 conditions, 600 uncertain takes and 400 uncertain looks; the Qwen3-1.7B-Base study contributes 16 paired seeds, three training conditions and 900 uncertain takes. Repeated histories retain their original weights.

However, conditioning exactly on neutral probability, action kind and history length leaves only one varying stratum among the examined panels. It contains four probes, and object identity and earlier history change together. It cannot isolate sensitivity to an issuer's reliability. Coarser probability bands provide more variation, but allow baseline differences to contribute. `PAPER_B_AUDIT.md` distinguishes these targets and inventories the overlapping studies.

The new preservation diagnostic asks whether a model's variation around a population response follows variation in the warranted response. It compares exact-weight training with ordinary predictions rescaled to match dependence separately by action kind using training folds. Here the population response is the empirical fixed-test-panel mean within action kind, history length and reference probability band. Test-panel centering is a retrospective diagnostic, not a deployed estimator. Gains are reductions in squared log-odds error; a negative gain against zero residual means that removing all within-band variation would do better.

| Panel, named task versus neutral | Weighted minus matched gain | Simultaneous 95% seed interval |
|---|---:|---:|
| Symbolic takes | −0.08259 | −0.11764 to −0.04753 |
| Symbolic looks | +0.14701 | +0.09423 to +0.19980 |
| Qwen3-1.7B-Base takes | −0.08297 | −0.10052 to −0.06542 |

Both methods lose to zero residual in all three panels. The positive relative result for symbolic looks comes from lower response variance despite worse alignment with truth and worse probability accuracy. It is not evidence of selective preservation. The matching factor can exceed one, so this comparator is rescaling, not necessarily shrinkage. Exact weighting also uses privileged training information.

Nested fitting favors mostly population averages. Whole-history resampling with refitting does not establish a stable gain over the mean. Improved update accuracy need not improve probability accuracy: an update can compensate for a mistaken neutral baseline. The independent reviews reconstructed the focal contrasts and all 128,880 saved decision fields. A floating-point tie error in initial decision counts was corrected; the focal error contrasts and payoff-0.65 results were unaffected. Seed intervals condition on the fixed probes; the separate history sensitivity conditions on the trained models. Neither is joint population coverage.

## What the settled-state decomposition establishes

The seven-model follow-up separates the neutral baseline, the ordinary versus projected update, and their calibration slopes. Both calibrated endpoints reproduce the earlier campaign. Comparing paths through these components reveals compensation and saturation; it does not identify a unique causal mechanism.

For Qwen3.5-9B, settled probability error is 0.075333 for calibrated neutral predictions, 0.022958 for ordinary predictions and 0.082906 for projected predictions. Most of the projected-versus-ordinary deterioration is loss of an ordinary response that compensates for neutral error. Because the state is settled, that compensation is not evidence supplied by the objective. This model also failed the original empty-state registration check, so overriding recognized evidence is not assessable.

Qwen3.8-27B supplies a different example. At the ordinary slope, substituting the projected update improves settled error by 0.00001717; subsequently changing to the projected slope worsens it by 0.00006204. Reversing the order gives very different intermediate contributions because probabilities saturate. The final deterioration is approximately 0.00004487. Gemma-4-31B and Qwen3.8-27B are the only two models passing every original gate. Neither changes a settled choice versus ordinary prediction across the five evaluated payoffs. Full model-specific results and failed gates are preserved in `LS_RESULTS.md`.

A parser of visible observations can leave every open prediction unchanged while removing projected movement on settled cases. It returns the calibrated neutral prediction, which can itself be inaccurate: four models remain worse than ordinary prediction. Confidence-based gating sometimes suppresses useful noisy evidence. Neither result supports a general deployable selectivity claim.

Nested shrinkage again assigns little weight to individual responses: direct-update weights range from zero to about 0.092, and probability-fitted weights from zero to about 0.13. Small probability improvements do not establish a stable advantage over the mean. Surface-feature analyses find systematic associations with carrier, polarity, history and announced reliability, but overlapping predictors, shared templates and single stored inference runs prevent identification of a latent evidence mechanism. The warranted update is constant within each original condition, so this benchmark cannot identify genuine item-specific recovery.

## The additional source-reliability question

The proposed experiment fixes model weights and supplies two sources' messages about independent earlier worlds, paired with verified outcomes. With an independent uniform reliability prior, the posterior predictive probability of a correct message is

$$
\rho_J = \frac{k_J+1}{n_J+2}.
$$

Here the numerator counts correct earlier messages plus the prior contribution, and the denominator counts all earlier messages plus both prior contributions. The current issuer is selected independently before its message is generated. The current action is externally chosen. Conditioning on the message is essential; forcing a message would define a different experiment.

For a fair unresolved world, a source correct in three of four earlier cases gives a posterior of two thirds after its positive message. A source correct in one of four gives one third. The matched comparison changes only the current issuer; the displayed record, current message and action remain fixed. Pooled agreement counts cannot distinguish the pair. Paper B's posterior over action-producing policies does not supply this objective-message likelihood.

The implemented generator and deterministic controls establish that this comparison has the intended information. On 16,384 base named development-fixture rows, the exact text parser has zero error by construction. On open cases, a cross-fitted coarse population mean has probability error 0.009213, while raw source frequency has 0.012565 despite getting every nonzero direction correct. Direction alone is therefore inadequate. These are programmed controls, not findings about a language model. The development fixture is unfrozen sizing work and needs additional shortcut controls before inference.

Source adaptation and corrective value are distinct tests. A model might respond correctly to learned reliability without symmetry correction improving it. Conversely, a correction might succeed entirely because its mathematical rule supplies the answer. Evaluation must compare the individual model response against training-only population and source-specific estimators, calibrated ordinary predictions, same-input analytic and empirical parsers, matched computational budgets, equal-record nulls and irrelevant-record changes. The exact parser is optimal under the declared law; beating it is not a sensible success criterion.

## Integration, resources and disposition

The existing source-role experiment specifies current message likelihoods explicitly; the evidence-processing work studies observations of the current world. Neither supplies the matched inferred-issuer comparison above. Reuse their scoring and admission interfaces. FACT's belief stage is the appropriate eventual insertion point, with ADR supplying action-dependent relevance tests. Exact signed transition-kernel composition is CPU-tested here, but there is no new native transition-propagation or episode-level finding. Those claims require admitted, released predictions and common-state comparisons under the existing protocols.

The technical screen contains exactly 192 unique prompts per pass and 576 forwards across baseline, independent repeat and full-forward precision sensitivity. The implementation reuses a pinned backend and validates code, inputs, model identity, normalized scores, numerical agreement and control comprehension. All 32 CPU tests pass. Technical success cannot authorize development automatically.

Exact tokenizer counts remain unavailable locally. Cluster access timed out, so live job ownership could not be rechecked. No GPU work was submitted. Historical short-prefix timing suggests roughly 14–16 seconds of scoring per bfloat16 pass, but these longer prompts, cold loading and float32 throughput are unmeasured. This is not a total GPU allocation estimate. The protocol specifies tokenization preflight, one H100 for each bfloat16 pass and one H200 for full-forward float32 sensitivity, with no multi-GPU requirement. Native timing and memory measurements must precede a larger budget.

| Destination | Defensible contribution | Claim not established |
|---|---|---|
| Paper A | Calibration/compensation decomposition, gate-preserving limitations of projection, population-mean and selective-gating controls | General selective mitigation or useful item-specific recovery |
| Paper B | One exploratory diagnostic of heterogeneous warranted-response preservation using existing trained predictors | Objective-source learning, or selective preservation inferred from aggregate bias reduction |
| Subsequent joint direction | Matched-issuer experiment pending technical qualification, then correction and action-propagation tests | Standalone-paper novelty, reliability adaptation, transfer or decision benefit |

The next decisive expenditure is the small technical screen after tokenization and campaign coordination. Before a development freeze, balance record order and recency, include equal nonneutral reliability and matched objective/notice roles, distinguish unseen reliability ratios from new record lengths, and settle calibration splits and multiplicity. Independent confirmation should follow a convincing development comparison against the strongest controls, not precede it. The targeted external literature audit in `LITERATURE_SCOPE.md` further limits any broad novelty claim.
