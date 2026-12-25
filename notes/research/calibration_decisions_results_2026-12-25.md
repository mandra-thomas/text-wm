# How calibration, fallback and proposal order affect decisions in text world models

What happens when a model predicting the outcome of an action sees the agent’s objective? A score shift can change how often the model approves an action. It can also change which action the agent takes even when approval rates match. We separate those possibilities using archived model scores, then measure how the agent’s response to rejection affects the cost of finishing a game.

The [offline package](calibration_decisions_2026-12-25/README.md) includes the input extracts, analyses, numerical results, tests, figures and checksums. These are retrospective comparisons on previously examined games. No new inference or human validation was performed.

## Can a different cutoff recover the value of a cue?

In the controlled house, attempting to take an object pays one for success and zero for failure. Declining pays half. Before inspection, the objective sometimes names the object precisely when it is less likely to be present. A useful score should then favor attempting when the objective names the other object.

Across 96 families, even the best common cutoff chosen with access to the entire panel earned only 0.500 under both reversed assignment rules for Gemma-4-31B, Qwen3.8-27B, Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B and OLMo-2-7B. The available utilities were 0.700 under the stronger reversal and 0.625 under the weaker one. Mistral-7B reached 0.50208 and 0.50521. Its gains disappeared when the cutoff was fitted on other verbs with overlapping objects excluded.

The [proof and per-model results](calibration_decisions_2026-12-25/house/REPORT.md) extend the cutoff calculation to any shared rule in which higher scores can only increase the chance of attempting. This is an exact result for the observed scores. Different questions or rules that can reverse the score ordering fall outside that claim. The [qualification record](calibration_decisions_2026-12-25/qualification/README.md) separates the checks for the original action score from those needed for other interpretations. Failed checks leave the affected comparisons **not assessable**.

## Which action passes first at equal coverage?

On 180 paired crafting games, the proposer always knows the goal. The verifier sees that goal, sees no task, or sees a neutral exploration instruction. The agent takes the first proposal scoring strictly above a cutoff and defaults to the first proposal if every action fails the test. All 1,019 opening proposals were scored per checkpoint and prompt.

For Qwen3.5-9B, matching the fraction of menus with a passing action at one half gave first-action failure rates of 78.15% with the goal shown, 51.11% with it omitted and 51.11% under neutral exploration. Every opening default failed, so the 27.04 percentage point difference came entirely from the choice among passing actions. A constant shift of every score cannot explain this result.

The pointwise 95% interval was 22.22 to 31.67 points. The simultaneous band over the full grid includes zero here. The narrower grid was examined after seeing the full grid. Averaging over 91 menu coverage targets from 5% through 95%, showing the goal raised failures by 27.32 points for Qwen3.5-9B, lowered them by 10.48 for Qwen3-8B and 18.24 for Mistral-7B, and made no average difference for Gemma-4-31B. The [four-model comparison](calibration_decisions_2026-12-25/curves/REPORT.md) shows how the result varies by checkpoint and by the rate being matched.

## How much does the response to rejection matter?

With the original separately fitted cutoffs, Qwen3.5-9B took 2.678 more interactions per game with the objective shown than omitted. Relative to neutral exploration, the two costs were higher by 2.872 and 0.194 interactions respectively. For each proposed change we followed the exact history until the first unavailable score, then bounded the remaining cost using every legal continuation. The [shared-cutoff analysis](calibration_decisions_2026-12-25/execution/README.md) leaves the sign of the full-game difference unresolved at either common cutoff.

Keeping the first passing action and changing only the fallback to the highest-scoring action reduced the gap by 1.439 to 3.850 interactions. The first changed action accounted for 0.267 and subsequent decisions accounted for 1.172 to 3.583. The [fallback analysis](calibration_decisions_2026-12-25/execution/FALLBACK.md) shows why this leaves the sign of the remaining gap open. These ranges describe missing histories. Sampling uncertainty for the endpoints is reported separately.

## Does the result depend on the proposal order?

One engineered proposer switched permanently to prerequisites first after two, five or nine observed failures depending on recipe depth. Settings were selected on 60 development games without model scores. On the 180 evaluation games it used 10.994 interactions on average without verification. Verification with the task omitted saved 2.261 to 2.294 interactions. Showing the goal cost 1.650 to 2.694 more than omission. Both scored trajectories were complete for only 80 games, but the bounds include all 180.

A second proposer mixed the two orders at each turn and achieved similar unverified cost. Its objective penalty could have either sign. The [order comparison](calibration_decisions_2026-12-25/orders/README.md) therefore supports a conclusion about the particular decision rule. Similar average cost alone does not establish that two proposers will respond alike to verification.
