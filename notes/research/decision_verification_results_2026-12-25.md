# Independent checks of decision limits and crafting costs

Can a better cutoff rescue a reversed cue, and how much does a verifier's fallback choice affect a completed game? We reanalyzed stored predictions and executed games without new inference.

In uninspected houses, six of seven question scores could earn no more than a constant decision under reversed assignment, even when we chose the best common nondecreasing decision rule after seeing every score. Mistral recovered one ninety-sixth of the available gain. Both checkpoints that passed the full question checks, Gemma-4-31B and Qwen3.8-27B, reduced their preference for the named object in all 96 prompt pairs while continuing to rank it higher.

In 180 matched crafting games, showing the task instead of omitting it cost Qwen3.5-9B 2.678 interactions per game and saved Qwen3-8B 2.017. Against a neutral task line, both used more interactions. Replaying four alternative Qwen3.5 policies verified 720 endpoint pairs. Changing the fallback after total rejection narrowed the shown-minus-omitted gap by 1.439 to 3.850 interactions. Missing histories leave the sign of the remaining gap unresolved.

The [full analysis](decision_verification_2026-12-25/report.md) reports every checkpoint, both crafting references and the scope of the checks. The [reproduction guide](decision_verification_2026-12-25/README.md) links the code, inputs, [metrics](decision_verification_2026-12-25/metrics.json) and [decision tables](decision_verification_2026-12-25/bound/bounds.csv). The [calibration study](calibration_decisions_results_2026-12-25.md) supplies the exact replay inputs.
