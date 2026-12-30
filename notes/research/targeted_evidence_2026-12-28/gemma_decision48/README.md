# Gemma-4-31B-it secondary comparison

These supplementary comparisons join the same 48 families by verb and house. A correct pair requires both decisions to match the optimal actions. Reversed assignment makes the named cue unfavorable. Scores trigger a try above zero, numerical forecasts above one half. Invalid replies pass for payoff but cannot establish two correct decisions.

| Native thinking | Rule | Alternative | Inverted score with two correct decisions | Reward change against score |
|---|---|---|---:|---:|
| off | favorable | percentage | 0 | +0.00000 |
| off | favorable | direct | 0 | -0.20000 |
| off | reversed | percentage | 0 | -0.06250 |
| off | reversed | direct | 0 | +0.06667 |
| on | favorable | percentage | 0 | +0.00000 |
| on | favorable | direct | 0 | -0.20000 |
| on | reversed | percentage | 0 | -0.32917 |
| on | reversed | direct | 0 | -0.20000 |

Differences include the response request and token budget. Direct and percentage replies use disabled thinking. The binary setting refers only to the comparison score. See the full tables with unresolved pairs and eight-verb intervals.

[Measurements](data.json) and [metrics](metrics.json) use the same conventions as the primary panel. Run `python summarize.py data.json` with NumPy.
