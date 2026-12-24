# Correction can help one model without making cost forecasts reliable

This exploratory experiment asks two different questions. First, can a predictor forecast how adding a task line will change the cost of the selected action, before it sees the new task-conditioned scores? Second, after both scores are available, can a learned combination select a better action than either score alone? A useful correction would not by itself establish successful forecasting.

The experiment reused archived Qwen3.5-9B and Gemma-4-31B-IT scores. Each model saw the same 552 logged menus from 81 previously opened crafting games, with five candidate actions per menu. The task line either named the actual goal, named a different goal, gave a neutral instruction, or was omitted. The fitting population comprised 60 separate qualification games: 42 for learning and selecting fixed and gated controls, and 18 for probability calibration, failure thresholds and candidate gate quantiles. The 69 reserved games were excluded before row decoding. These were engineered menus on recorded visits, not new policy rollouts or a fresh confirmation population.

The source and protocol were frozen at `e15b4aa1` before empirical fitting. Prediction commitments were recorded in three separate processes: omission-reference forecasts, neutral-reference forecasts, then contemporaneous forecasts and correction choices. Each commitment covered both models and was externally recorded before the next view was released. Only afterward did the evaluator receive the evaluation outcomes. The [custody records](results/custody/), [predictions](results/locks/), [full metrics](results/analysis/metrics.json), [per-game statistics](results/analysis/per_game.json) and [checksums](results/SHA256SUMS) preserve this sequence. The projected input panels remain private; their hashes and source provenance are published.

## What correction changed

Local regret is the extra cost of selecting an action relative to optimal progress from that recorded state, with optimal continuation thereafter. The analysis gives every game equal weight and averages its menus within game. Lower values are better. The context comparator uses the true-task policy and transfers that same policy to the misleading task; the separately calibrated misleading-task comparator is also retained in the full metrics.

| Model and displayed task | Task omitted | Task-conditioned component | Learned combination | Combination minus omitted | Combination minus context |
|---|---:|---:|---:|---:|---:|
| Qwen, actual goal | 0.33697 | 0.35898 | 0.30870 | −0.02827 | −0.05028 |
| Qwen, different goal | 0.33697 | 0.41126 | 0.33666 | −0.00030 | −0.07459 |
| Gemma, actual goal | 0.29436 | 0.29822 | 0.29436 | 0.00000 | −0.00386 |
| Gemma, different goal | 0.29436 | 0.31941 | 0.29436 | 0.00000 | −0.02504 |

For Qwen with the actual goal, the paired 95 percent intervals for the combination's differences were −0.05036 to −0.00593 against omission and −0.08737 to −0.01373 against context. Thus this correction improved local cost relative to both of its components in this development replay. Its feasibility ranking also improved relative to both. Against omission, it changed 57 of the 552 choices: 28 became cheaper, 13 more expensive and 16 had equal cost. These are menu counts; the reported mean difference weights games equally. This does not establish superiority over all controls: the simple disagreement gate had mean regret 0.30431 and the neutral line 0.30781, both slightly below the learned combination's 0.30870. Those point estimates alone do not establish their paired superiority.

With a different goal, Qwen's combination improved over the transferred context component, but its difference from omission was effectively zero: the paired interval was −0.01802 to +0.01814. Its feasibility ranking was slightly worse than omission. The actual-goal result therefore cannot be generalized to reliable improvement under misleading goals.

For Gemma, the learned mixture converged at its prespecified near-omission boundary and produced exactly the omission component's local-cost result in both applications. It did not demonstrate a benefit beyond simply omitting the task. The comparison with the different-goal context component favored omission and the mixture, but that is not evidence of a useful adaptive combination. Constant paired contrasts have their intervals suppressed explicitly rather than presented as fresh statistical evidence.

## What forecasting did not establish

The prospective donor predictor transfers task-induced score changes from fitting games using only the reference scores and permitted visible features on an evaluation menu. It never receives that menu's target-conditioned scores or outcome labels. The structure-only comparator omits the richer score-change donor features; the zero comparator predicts no signed cost change. The contemporaneous predictor is a distinct, later-stage instrument that can see both score vectors.

There was no consistent improvement in prospective signed-cost forecasting. For Qwen, donor-minus-structure mean squared error was positive in all five directed comparisons. It was clearly positive in the actual-goal versus omission, different-goal versus omission, and actual-goal versus neutral comparisons under the registered pointwise intervals. For actual goal versus omission, the increase was 0.00953, with interval +0.00070 to +0.01791. It also exceeded the zero forecast by 0.02883, with interval +0.00752 to +0.04980.

Gemma gave mixed results. Donor features improved over structure for neutral versus omission, but not over the zero forecast under its interval. They worsened prediction for different goal versus omission and different goal versus neutral. Seeing both scores improved over the donor predictor for different goal versus omission, but that is contemporaneous information, not successful advance prediction.

These results support a limited correction finding for Qwen and a negative assessment of broad forecasting success for this particular frozen predictor. They do not show that cost is inherently unpredictable. Other predictors would require a new development specification; this evaluation set must not become an unacknowledged tuning set.

## Scope of the evidence

All intervals are pointwise, paired resamples of 81 games, using 4,000 draws and holding fitted models fixed. They do not include fitting-set uncertainty or correct for the many comparisons. Logged menu construction used privileged information, and the outcomes were previously opened. The experiment therefore supplies exploratory evidence about single decisions on this population. It establishes neither end-to-end episode gains, natural exposure, informative-goal selectivity, nor confirmatory generalization. The [independent results review](RESULTS_REVIEW.md) records the reproduction checks.
