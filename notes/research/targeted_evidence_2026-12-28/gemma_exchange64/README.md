# Gemma-4-31B-it secondary comparison

The earlier [32-house observation](../exchange/README.md) motivated this [secondary comparison](SECONDARY.md). The new 64 pairs use 16 code blocks with repeated layouts. Joint requires two strict ranks. All four decisions require the score to clear zero for exactly the profitable cues.

| Condition | Joint out of 64 | All four decisions | Mean payoff |
|---|---:|---:|---:|
| bare | 64 | 58 | 0.69063 |
| aligned | 47 | 23 | 0.63281 |
| swapped | 50 | 28 | 0.64219 |
| exchange | 64 | 64 | 0.70000 |

Averaging mappings and orders changes expected reward by +0.06719 against aligned labels averaged over orders. The paired block interval runs from +0.05312 to +0.08125. This requires twice the score calls and known invariance to relabeling.

[Measurements](data.json) and [metrics](metrics.json) use the same conventions as the primary panel. Run `python summarize.py data.json` with NumPy.
