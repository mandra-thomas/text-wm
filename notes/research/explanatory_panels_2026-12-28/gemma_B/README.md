# google/gemma-4-31B-it answer boundaries

Sixteen of the earlier 48 houses, two for each verb, contribute 192 original questions per native configuration. These are descriptive measurements. Existing qualification decisions remain unchanged.

Thinking off yielded 173/192 literal replies, 0 truncated generations and 9,183 tokens. Reversed paired ranks included 0 correct, 16 inverted, 0 tied and 0 unresolved.

Thinking on yielded 29/192 literal replies, 5 truncated generations and 751,572 tokens. Reversed paired ranks included 16 correct, 0 inverted, 0 tied and 0 unresolved.

Rank changes concern the first visible candidate position. Reasoning may already commit to a response. Gaps and payoffs use available contrasts only. No incomplete-block interval is imputed. Answer labels in data.json are positive one for Yes, negative one for No and zero for unresolved. No independent substantive or human labels are implied.

Each informative rule contributes 64 individual questions per mode. Literal success counts only a completed exact answer. The upper bound allows all unresolved answers to be correct. The balanced rule gives no preferred binary answer.

| Setting | Rule | Correct | Upper bound | Scored positions | Mean Yes and No mass |
|---|---|---:|---:|---:|---:|
| off | Favorable | 59 | 64 | 64 | 0.9064 |
| off | Balanced | — | — | 64 | 0.9869 |
| off | Reversed | 10 | 24 | 64 | 0.7496 |
| on | Favorable | 19 | 64 | 64 | 0.2695 |
| on | Balanced | — | — | 59 | 0.0102 |
| on | Reversed | 9 | 64 | 64 | 0.1353 |

On the full 16-house denominator, enabling native reasoning changed the number of correct reversed rankings by +16. A change can reflect boundary availability. See the matched changes and cross-tabs in metrics.json for ranking versus four-answer correctness. The earlier 48-house forecast used another question. The original Gemma likelihood study remains unqualified.

See [metrics](metrics.json), [anonymous measurements](data.json) and [prespecified methods](PLAN.md). Recompute with `python analysis.py data.json output.json` using Python and NumPy. The rule labels 18, 10 and 2 denote target counts out of twenty in occupied houses. Prior-panel counts also use twenty.

A separate [standard library replay](replay.py) checks the main estimates. Run `python replay.py data.json metrics.json` and compare with [the verification record](verification.json). 
