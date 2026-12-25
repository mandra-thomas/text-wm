# Does the objective still change the first action at equal operating rates?

**For Qwen3.5-9B, yes.** When both policies accepted half of the proposals, the first action failed on 67.8% of openings with the objective shown and 12.8% with it omitted. When both policies found a passing action on half of the menus, the first action failed on 78.1% and 51.1%, respectively. Every fallback failed on these openings. Equal coverage therefore removes the entire difference in failed defaults. The remaining 27.0 percentage points came from which actions passed first. This is direct evidence against a single score offset as the complete explanation on these menus. Other models gave different results.

## What was held fixed

We replayed the first decision on the original 180 paired games per checkpoint. All 1,019 proposals had scores in each of four prompt conditions, comprising 540 feasible prerequisites and 479 infeasible actions. The proposer always pursued the actual goal and listed its infeasible final craft first. The policy executed the earliest action strictly above the cutoff, defaulting to the first action if none passed. Simulating each possible opening action verified that a feasible action reduced optimal remaining cost by one and an infeasible action left it unchanged. Mean local regret in interactions therefore equals first-action failure probability on this panel. This identity need not hold on other menus.

At the original omission cutoff of 0.53125, Qwen3.5 failed 18 times under omission and 125 with the objective, including nine and zero defaults. At the shown-objective cutoff of 1.578125 it failed 166 and 140 times, including 166 and 88 defaults. Raising the common cutoff reverses the first-action comparison. At each prompt's own cutoff, failures rose by 67.8 points against omission. Relative to neutral exploration at its own cutoff, the changes were 59.4 points for shown and negative 8.3 for omission. These historical cutoffs came from separate development games with a different menu generator.

## Three questions about matching

Each comparison uses one global threshold policy per prompt or a random mixture of two global policies to reach the desired rate in expectation. No game receives a cutoff based on its outcome. Where several thresholds have the same matching rate, we retain the strictest policy at each attainable rate and repeat with the most permissive one. Matching rates one at a time does not equate the remaining rates or the identities of selected actions.

| Qwen3.5 matched condition | Omitted failure | Shown failure | Difference in points, pointwise 95% interval | Neutral failure |
|---|---:|---:|---:|---:|
| Half of all candidates pass | 12.78% | 67.78% | 55.00 [48.89, 61.11] | 19.44% |
| Ten percent of infeasible candidates pass | 26.61% | 79.44% | 52.83 [45.78, 58.00] | 26.61% |
| Half of menus have a passing action | 51.11% | 78.15% | 27.04 [22.22, 31.67] | 51.11% |

The routes to failure differ. At equal overall acceptance, the shown policy accepted 28.2% of infeasible proposals versus 4.8% under omission. Both covered more than 99% of menus. At equal ten-percent infeasible acceptance the shown policy accepted only 6.85% of feasible proposals, compared with 97.41% under omission. Failures after a pass were 26.61% of all menus in both arms, while failed defaults rose from zero to 52.83%. This equality in failures after a pass is specific to this operating point. At equal half coverage, defaults accounted for 50 points of failure in both arms. Failures after a pass were 28.15% of all menus with the objective versus 1.11% with omission. The underlying frequencies include fractional counts from randomization.

## Across operating rates and checkpoints

The table averages shown-minus-omitted failure differences in percentage points over all 91 equally weighted targets from 5% through 95%, inclusive, separately for each matching variable. Each bracket is an exploratory simultaneous 95% bootstrap interval for the mean, jointly covering all four models, three matching rules and both plateau conventions. The same 10,000 paired whole-game draws, stratified by recipe depth and observation mode, refit the operating points each time. The joint half-width is 4.385 points. The averages describe these target weights. They do not estimate a deployed policy's expected cost.

| Model | All proposals | Infeasible proposals | Menus with a pass |
|---|---:|---:|---:|
| Qwen3.5-9B | 28.85 [24.46, 33.23] | 9.51 [5.13, 13.90] | 27.32 [22.94, 31.71] |
| Qwen3-8B | −7.69 [−12.07, −3.30] | −4.41 [−8.79, −0.02] | −10.48 [−14.87, −6.10] |
| Mistral-7B | −14.83 [−19.22, −10.45] | −7.36 [−11.75, −2.98] | −18.24 [−22.62, −13.85] |
| Gemma-4-31B | 0.40 [−3.99, 4.78] | 0.65 [−3.73, 5.04] | 0.00 [−4.38, 4.38] |

The next table separates each prompt from neutral exploration for those same rates. Each cell lists shown minus neutral first and omission minus neutral second, in points. For Qwen3-8B, much of the apparent benefit over omission at matched overall acceptance arises from omission performing worse than neutral. Mistral shows an improvement over both references on these openings. Neither pattern establishes a benefit over interactive episodes.

| Model | All proposals | Infeasible proposals | Menus with a pass |
|---|---:|---:|---:|
| Qwen3.5-9B | 27.70, −1.14 | 10.73, 1.22 | 26.46, −0.86 |
| Qwen3-8B | −0.13, 7.56 | −1.59, 2.82 | −6.91, 3.58 |
| Mistral-7B | −11.65, 3.19 | −6.16, 1.20 | −15.88, 2.36 |
| Gemma-4-31B | −0.14, −0.54 | 0.29, −0.36 | 0.00, 0.00 |

The benefit or harm varies by rate. On Qwen3.5, the supplementary joint band over central grid points excludes zero in the harmful direction from 11% through 62% overall acceptance, 5% through 18% infeasible acceptance and 39% through 95% menu coverage with the strictest convention. These are descriptions of grid points under one exploratory band, not estimated boundaries for deployment. Near 90% infeasible acceptance both policies often execute the infeasible first proposal. At that rate the observed gap is zero for Qwen3.5. The full-grid simultaneous band is much wider, with a half-width of 55.18 points versus 19.47 on the central grid. The supplementary band was calculated after inspecting the full-grid band. Both are in differences.csv. The mean comparison above was specified before computing the curves.

The common support including mixtures is the entire unit interval. At zero overall acceptance every menu defaults and at full overall acceptance every menu executes rank one. Both fail on every opening. At full menu coverage, the strictest thresholds can still reject poor actions while the most permissive ones accept everything. The Qwen3.5 difference there is 56.67 points under the strictest convention and zero under the most permissive one. At zero infeasible acceptance the strictest policy rejects everything, even if lower cutoffs could accept useful proposals without admitting any infeasible ones. The two plateau choices change each central mean by less than 0.1 point, even though extremes can differ substantially. Gemma perfectly separates feasibility on these openings, yet a zero-infeasible-acceptance plateau spans the full failure range. A matched rate alone can leave the policy underdetermined.

## Which proposals moved in the ranking?

Each cell below gives omission, shown, then neutral exploration. Within-menu AUROC is the probability a uniformly drawn feasible proposal beats a uniformly drawn infeasible proposal in the same menu, averaging equally across games and giving half credit for ties. Pooled AUROC includes cross-menu pairs. Top feasibility breaks ties by proposal order. The last column uses strict wins, averaging each menu's feasible proposals equally before averaging games.

| Model | Within-menu AUROC | Pooled AUROC | Top feasible | Prerequisite beats final craft |
|---|---|---|---|---|
| Qwen3.5-9B | .984, .731, .976 | .981, .764, .969 | .989, .489, .967 | 1, 1, 1 |
| Qwen3-8B | .711, .821, .813 | .712, .798, .814 | .494, .756, .639 | .983, 1, .998 |
| Mistral-7B | .624, .851, .725 | .607, .796, .688 | .600, .894, .667 | .851, .831, .918 |
| Gemma-4-31B | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |

For Qwen3.5, within-menu AUROC fell by 0.253 with a pointwise paired 95% interval of 0.231 to 0.275. Top feasibility fell from 178 to 88 of 180, a drop of 50.0 points [43.9, 56.1]. Yet all 540 feasible actions outranked the infeasible final craft under both prompts. The additional top-ranked mistakes involved other unfinished crafts. This distinguishes mistaken ordering of intermediate actions from a policy that simply assigns its highest score to the named final goal. The final craft can still be executed through fallback.

## Scope

The original proposer-matched development metadata for all four models, seed 20261219, records ten games per stratum with no verifier, oracle and omission only. It contains no shown-objective arm for independent matching. The historical calibration used a different proposer, and the separate 552-menu replay and protected calibration outcomes were excluded. Consequently these new comparisons are retrospective. They cannot establish whether the episode penalty survives a shared cutoff or predict the effect of changing later actions. The per-model PDFs and all thresholds, mixture weights, failure routes, bootstrap bands, paired ranking intervals and neutral comparisons are indexed in README.md.
