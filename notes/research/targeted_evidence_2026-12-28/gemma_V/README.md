# Gemma-4-31B-it third answer-position tranche

The same 16 houses receive the original questions in both settings. Strict replies require a bare Yes or No. Missing positions remain unresolved. Ties fail a strict ranking. Payoff uses a zero cutoff with pass on unresolved values. A generated rationale may already commit to an answer.

Thinking off yielded 171 literal replies out of 192, 192 scored positions and 9,804 generated tokens. Reversed paired rankings included 0 correct, 16 inverted, 0 tied and 0 unresolved. Reversed payoff was 0.4750.

Thinking on yielded 33 literal replies out of 192, 184 scored positions and 732,670 generated tokens. Reversed paired rankings included 16 correct, 0 inverted, 0 tied and 0 unresolved. Reversed payoff was 0.7000.

Answer labels use positive one for Yes, negative one for No and zero for unresolved. Null scores indicate unavailable positions. Native configurations alter the template. These are response measurements without human adjudication.

See [design](PLAN.md), [numerical observations](data.json) and [metrics](metrics.json). Reproduce with Python and NumPy using `python analysis.py data.json > reproduced.json`.
