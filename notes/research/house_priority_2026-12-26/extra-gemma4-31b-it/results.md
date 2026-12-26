# Supplementary assignment descriptions for gemma4-31b-it

Five additional rule descriptions on 96 historical families, float32. Per-description signed response, joint order and increasing-cutoff payoffs are reported separately. Each original practice receipt was reused.

The gap is the signed preference for the first task cue over the second. A positive change from reversed to favorable shows responsiveness. Correct reversal requires the first cue to score lower under the reversed rule. Strict ties count as failures. The payoff columns use an increasing cutoff fitted within each rule on these same families. The metrics file also reports shared and held-out cutoffs.

| Description | Favorable minus reversed gap (nats) | Correct under reversal (of 96) | Correct under both (of 96) | Best favorable payoff | Best reversed payoff |
|---|---:|---:|---:|---:|---:|
| empty first | 14.962 | 38 | 38 | 0.700 | 0.506 |
| table | 12.279 | 3 | 3 | 0.700 | 0.500 |
| alternative | 4.748 | 9 | 9 | 0.692 | 0.502 |
| two ledgers | 3.207 | 14 | 14 | 0.677 | 0.500 |
| returned slips | 9.059 | 5 | 5 | 0.700 | 0.500 |

These five selected wordings reuse the original 96 families. The uncertainty intervals cover variation across these descriptions and groups of adjacent families. Independent human descriptions were unavailable.

The machine-readable results and qualification outcomes are in [metrics.json](metrics.json).
