# Qwen fresh count-instruction adjudicated results

48 matched families with two rules and both instructions. Each configuration answered 192 prompts with a common maximum of 16,384 generated tokens.

Reader controls: [32, 32] of 32. Qualification passed: True. Unresolved outputs remain in the denominator.

| Readout | Immediate correct / valid / total | Deliberative correct / valid / total | On minus off, missing as failures | Bounds on change |
|---|---|---|---:|---|
| strict | 15 / 16 / 192 | 190 / 191 / 192 | 0.911 | [-0.005208333333333333, 0.9166666666666666] |
| adjudicated | 184 / 192 / 192 | 191 / 192 / 192 | 0.036 | [0.036458333333333336, 0.036458333333333336] |
| consensus_only | 184 / 192 / 192 | 191 / 192 / 192 | 0.036 | [0.036458333333333336, 0.036458333333333336] |

See metrics.json for within-family bootstrap intervals, all-four-correct family bounds, results by rule and resource use. Changes include the native template change.
