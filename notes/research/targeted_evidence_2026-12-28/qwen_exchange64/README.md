# Qwen3.8-27B secondary comparison

The earlier [32-house observation](../exchange/README.md) motivated this [secondary comparison](SECONDARY.md). The new 64 pairs use 16 code blocks with repeated layouts. Joint requires two strict ranks. All four decisions require the score to clear zero for exactly the profitable cues.

| Condition | Joint out of 64 | All four decisions | Mean payoff |
|---|---:|---:|---:|
| bare | 62 | 5 | 0.52344 |
| aligned | 0 | 0 | 0.54219 |
| swapped | 0 | 0 | 0.53438 |
| exchange | 61 | 7 | 0.53438 |

Averaging mappings and orders changes expected reward by -0.00781 against aligned labels averaged over orders. The paired block interval runs from -0.03125 to +0.01719. This requires twice the score calls and known invariance to relabeling.

[Measurements](data.json) and [metrics](metrics.json) use the same conventions as the primary panel. Run `python summarize.py data.json` with NumPy.
