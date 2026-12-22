# PB-E3b-0: archived reanalysis of TLD's low-dose scores against two exact patterns (post hoc, descriptive)

**Status.** Post hoc and descriptive. Chosen after TLD's frozen reading and its post hoc section 5 were known. Git shows that this
note and its script were first committed (f983f56) after the E3.0 prediction record
([PB_E3_prediction_record.md](PB_E3_prediction_record.md), commit ef9ab79) was pushed; that the record was written
before this analysis was run rests on the author's account, and the record refers forward to this note. Revised after
the independent review ([review_PB_E3_2026-12-22.md](review_PB_E3_2026-12-22.md)); additions are marked. It does
not change TLD's frozen reading ("Proposition D supported" at both doses). No GPU, no new run; TLD's and B2's stored
files were read only, each checked against its archive manifest before use (96 of 96 score files match
`MANIFEST_TLD_2026-12-15_1459.sha256` and `MANIFEST_B2_2026-12-13_2105.sha256`).

## 1. Question and method

TLD trained OLMo 2 1B on data in which 5% (M05) or 10% (M10) of whole episodes came from the privileged player. Two
exact patterns, computed per probe in E3.0, describe what a perfect learner would show on each of B2's 900 uncertain
probes per world:

- the **episode pattern**: the exact excess of the episode mixture TLD actually trained on, in which the learner infers
  the likely source of the whole transcript (Proposition D);
- the **step-local pattern**: the exact excess of a step mixture with the same share, in which each choice is a one-in-ten
  (or one-in-twenty) draw from the privileged player and nothing persists across steps (E3.0 arm b). It stands for a
  learner that treats each choice locally and does no source inference across steps (the plan's H-local).

They are identical on empty histories, so only lengths 1 to 5 can separate them. The plan's rule for this reanalysis:
first report the two patterns' correlation on lengths 1 to 5; above 0.95 the archive cannot separate them and the
analysis stops. Otherwise, for each seed, the model's per-probe excess over B2's same-information run of the same seed
and world is regressed (ordinary least squares, with an intercept) on both patterns at once, and the slopes are
summarised over the 12 seeds (3 to 14) with 95% t intervals. Each world and dose is reported separately. Script:
`scripts/research/pb_e3b0_reanalysis.py`; output `PB_E3_analysis/e3b0_reanalysis.json`.

## 2. Can the archive separate the two patterns?

Correlation between the episode and the step-local pattern over probes with 1 to 5 actions of history:

| World, dose | Probes | Correlation, lengths 1 to 5 | Correlation, all lengths |
|---|---|---|---|
| LR1, 5% | 785 | 0.536 | 0.583 |
| LR1, 10% | 785 | 0.567 | 0.609 |
| LR9, 5% | 796 | 0.434 | 0.484 |
| LR9, 10% | 796 | 0.480 | 0.518 |

All four are far below 0.95, so the archive can separate them and the regression was run.

## 3. Which pattern do the models follow?

Per-seed regression on lengths 1 to 5, both patterns entered together (mean slope over 12 seeds, 95% interval, number of
seeds with a positive slope):

| World, dose | Slope on the episode pattern | Slope on the step-local pattern | Variance explained: both / episode alone / step-local alone |
|---|---|---|---|
| LR1, 5% | 0.32 (0.26 to 0.38), 12 of 12 | 0.06 (0.03 to 0.09), 11 of 12 | 0.50 / 0.48 / 0.23 |
| LR1, 10% | 0.53 (0.48 to 0.58), 12 of 12 | 0.04 (0.02 to 0.07), 11 of 12 | 0.66 / 0.65 / 0.27 |
| LR9, 5% | 0.46 (0.40 to 0.53), 12 of 12 | 0.05 (0.00 to 0.10), 8 of 12 | 0.41 / 0.38 / 0.14 |
| LR9, 10% | 0.59 (0.53 to 0.65), 12 of 12 | 0.01 (−0.03 to 0.05), 4 of 12 | 0.56 / 0.55 / 0.15 |

On all lengths (descriptive; the empty-history probes add a stratum where the two predictors coincide) the episode slopes
are 0.53, 0.67, 0.73 and 0.83 and the step-local slopes 0.05, 0.03, 0.03 and −0.02, in the same order.

The episode pattern carries the fit in every cell. The step-local pattern adds at most 0.03 of explained variance; its
slope is small and positive in LR1 (intervals exclude zero) and at or near zero in LR9 (the 5% interval's lower end is
+0.0003; the 10% interval spans zero). On the seed-averaged
excess, the correlation with the episode pattern is 0.83 to 0.90 and with the step-local pattern 0.45 to 0.57.

**By history length, in nats of excess over the same-information run** (12-seed mean; exact episode, exact step-local):

| Length | LR1, 10% | LR9, 10% |
|---|---|---|
| 0 | 2.35 (2.36, 2.36) | 2.47 (2.36, 2.36) |
| 1 | 1.25 (1.46, 1.87) | 0.73 (0.98, 1.89) |
| 2 | 0.73 (1.09, 1.50) | 0.34 (0.52, 1.53) |
| 3 | 0.39 (0.64, 1.17) | 0.19 (0.29, 1.26) |
| 4 | 0.28 (0.37, 1.08) | 0.18 (0.30, 1.22) |
| 5 | 0.24 (0.30, 0.99) | 0.13 (0.18, 0.89) |

These are levels: the privileged arm also falls short of its exact value in nats, so they mix the patterns with a
general shrinkage. The comparison that cancels a common shrinkage is R by length (revised after review finding 10;
ratio of seed means, observed, then exact episode and exact step-local in brackets):

| Length | LR1, 10% | LR9, 10% | LR1, 5% | LR9, 5% |
|---|---|---|---|---|
| 1 | 0.42 (0.42, 0.54) | 0.26 (0.30, 0.58) | 0.23 (0.31, 0.40) | 0.18 (0.21, 0.43) |
| 2 | 0.35 (0.39, 0.54) | 0.21 (0.23, 0.69) | 0.18 (0.29, 0.41) | 0.16 (0.16, 0.52) |
| 3 | 0.36 (0.40, 0.74) | 0.26 (0.21, 0.92) | 0.21 (0.29, 0.56) | 0.22 (0.14, 0.70) |
| 4 | 0.65 (0.69, 2.00) | 0.41 (0.38, 1.56) | 0.37 (0.49, 1.56) | 0.27 (0.26, 1.19) |

At every length from 1 the observed R is near or below the episode value and far below the step-local value, so TLD's
shortfalls at lengths 1 to 3 lie *away from* the step-local pattern, not toward it.

**Within-length regression** (added after review finding 10, descriptive). With history length entered as fixed
effects (one intercept per length, lengths 1 to 5), the per-seed slopes on the episode pattern are 0.28 (0.23 to 0.33),
0.47 (0.42 to 0.52), 0.44 (0.36 to 0.52) and 0.57 (0.51 to 0.63), positive in 12 of 12 seeds in every cell, and on the
step-local pattern 0.06, 0.04, 0.05 and 0.01 (order LR1 5%, LR1 10%, LR9 5%, LR9 10%). Variance explained by length
alone is 0.24, 0.27, 0.11 and 0.13; adding the episode pattern raises it to 0.54, 0.70, 0.41 and 0.56, adding the
step-local pattern only to 0.39, 0.44, 0.22 and 0.23. The variation between probes within each length follows the
episode pattern, which a shrinkage that depends on length alone cannot produce.

**The aggregate statistic** (TLD's own: per seed, mean of the two worlds; recomputed here and equal to TLD's results note):

| Dose, stratum | Observed R, 95% interval | Exact, episode mixture | Exact, step mixture |
|---|---|---|---|
| 10%, all lengths | 0.442 (0.392 to 0.493) | 0.428 | 0.781 |
| 10%, lengths 1 to 5 | 0.425 (0.327 to 0.524) | 0.391 | 0.895 |
| 5%, all lengths | 0.299 (0.255 to 0.343) | 0.308 | 0.592 |
| 5%, lengths 1 to 5 | 0.272 (0.198 to 0.347) | 0.277 | 0.682 |

Every interval excludes the step-local value by a wide margin.

## 4. Reading (post hoc)

In the plan's terms the episode pattern dominates: source inference across steps is supported *in sample*, and the step-local pattern (the plan's formalisation of H-local) is contradicted in sample by TLD's existing data, per probe, within lengths and in aggregate. Under the
plan's decision list for E3b-0, E3b's GPU arm becomes optional for this question.

What this does not show. It is post hoc and in sample: the step-local account was not a registered rival in TLD, and the
patterns were chosen after TLD's results were known (though computed without reading them). Slopes below 1 mean the
models learn only part of either exact pattern, so "follows the episode pattern" means its shape, not its size. A learner that does source inference imperfectly could produce the same profile; a shrinkage that depends on history length alone cannot (within-length regression above), and the step-local shape adds almost nothing. Nothing here
shows that the model represents the source.

What it changes for E3b. The plan's framing of E3b rested on a positive episode-minus-step difference and on the
shortfalls hinting at H-local; E3.0 reverses the sign and this reanalysis contradicts H-local in sample. A step-mixture
GPU arm would now test something else: whether a model trained on step-mixed data reaches the step mixture's higher exact
value (0.781 overall, 0.895 on lengths 1 to 5), against accounts in which R depends only on the share of privileged choices
(about TLD's 0.43). That is an owner decision; no design is written here.
