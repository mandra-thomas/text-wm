# Gemma-4-31B-it matched answer positions on 48 houses

The same 48 houses receive the original questions in both settings. Strict replies require a bare Yes or No. Missing positions remain unresolved. Ties fail a strict ranking. Payoff uses a zero cutoff with pass on unresolved values. A generated rationale may already commit to an answer.

Thinking off yielded 520 literal replies out of 576, 576 scored positions and 26,827 generated tokens. Reversed paired rankings included 0 correct, 48 inverted, 0 tied and 0 unresolved. Reversed payoff was 0.4333.

Thinking on yielded 88 literal replies out of 576, 554 scored positions and 2,252,704 generated tokens. Reversed paired rankings included 48 correct, 0 inverted, 0 tied and 0 unresolved. Reversed payoff was 0.7000.

Answer labels use positive one for Yes, negative one for No and zero for unresolved. Null scores indicate unavailable positions. Native configurations alter the template. These are response measurements without human adjudication.

See [design](PLAN.md), [numerical observations](data.json) and [metrics](metrics.json). Reproduce with Python and NumPy using `python analysis.py data.json > reproduced.json`.
