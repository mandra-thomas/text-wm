# Gemma fresh count-instruction adjudicated results

48 matched families with two rules and both instructions. Each configuration answered 192 prompts with a common maximum of 16,384 generated tokens.

Reader controls: [32, 32] of 32. Qualification passed: True. Unresolved outputs remain in the denominator.

| Readout | Immediate correct / valid / total | Deliberative correct / valid / total | On minus off, missing as failures | Bounds on change |
|---|---|---|---:|---|
| strict | 116 / 192 / 192 | 164 / 164 / 192 | 0.250 | [0.25, 0.3958333333333333] |
| adjudicated | 116 / 192 / 192 | 192 / 192 / 192 | 0.396 | [0.3958333333333333, 0.3958333333333333] |
| consensus_only | 116 / 192 / 192 | 192 / 192 / 192 | 0.396 | [0.3958333333333333, 0.3958333333333333] |

See metrics.json for within-family bootstrap intervals, all-four-correct family bounds, results by rule and resource use. Changes include the native template change.
