# Cross-action covariance and harmful decisions on CED-Craft

We tested whether learning how score-shift errors move together across actions improves forecasts of which choices become more costly when the actual task line is shown. The policy selects the first of five proposals above its own calibrated cutoff, with rank one as fallback. The study used 18 calibration games, 42 learner games and 552 menus from 81 previously opened games.

Harm Brier loss rose by 0.000180 for Qwen3.5-9B and fell by 0.000003 for Gemma-4-31B-it when learned covariance replaced independent errors. Both simultaneous intervals span zero and exclude the prespecified 0.002 gain conditional on these fits. Gemma had only six harmful events. Covariance also failed to improve choice prediction or explain the difference in aggregate harm between the two models. These estimates describe local regret on fixed menus.

The [full analysis](cross_action_covariance_2026-12-25/report.md) reports the paired intervals, benefit and cost forecasts, stronger controls, calibration and numerical checks. The [study package](cross_action_covariance_2026-12-25/README.md) includes the frozen design, code, synthetic tests, aggregate results and reproduction instructions.
