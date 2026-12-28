# When better rankings fail to improve decisions

Each checkpoint saw the same 32 houses with arbitrary wall-card codes. We ask whether two forms of correction recover an informative ranking and a useful decision. The first averages both possible listing orders and subtracts each cue's score under balanced assignment. The second averages both orders and both assignments of object names to the codes. This second analysis was prompted by the results. Both are retrospective on this sample.

The mapping exchange changes only a line assigning labels. The state, action, code observed and conditional code counts stay fixed. Joint success requires a higher score for the fixed target code in favorable assignment and a lower one in reversed assignment. Each correctly ordered pair can still lead to the same action for both cues. Try on a strictly positive score, otherwise pass. A pass earns 0.5, a successful pickup earns 1 and a failed pickup earns 0. Expected reward averages over both rules and equally likely cues. The oracle earns 0.7.

| Model | Condition after averaging listings | Joint out of 32 | Expected reward |
|---|---|---:|---:|
| Gemma-4-31B-it | No dictionary | 32 | 0.70000 |
| Gemma-4-31B-it | Names alone | 32 | 0.70000 |
| Gemma-4-31B-it | Unrelated mapping | 32 | 0.70000 |
| Gemma-4-31B-it | Code-to-code mapping | 32 | 0.70000 |
| Gemma-4-31B-it | Aligned mapping | 19 | 0.62187 |
| Gemma-4-31B-it | Swapped mapping | 23 | 0.62187 |
| Gemma-4-31B-it | Aligned with reference subtraction | 27 | 0.62187 |
| Gemma-4-31B-it | Swapped with reference subtraction | 31 | 0.62500 |
| Gemma-4-31B-it | Average both mappings | 32 | 0.70000 |
| Gemma-4-31B-it | Both mappings with reference subtraction | 32 | 0.68437 |
| Qwen3.8-27B | No dictionary | 30 | 0.51562 |
| Qwen3.8-27B | Names alone | 32 | 0.56875 |
| Qwen3.8-27B | Unrelated mapping | 27 | 0.53438 |
| Qwen3.8-27B | Code-to-code mapping | 31 | 0.57188 |
| Qwen3.8-27B | Aligned mapping | 0 | 0.55000 |
| Qwen3.8-27B | Swapped mapping | 0 | 0.54688 |
| Qwen3.8-27B | Aligned with reference subtraction | 15 | 0.53125 |
| Qwen3.8-27B | Swapped with reference subtraction | 10 | 0.53125 |
| Qwen3.8-27B | Average both mappings | 31 | 0.53125 |
| Qwen3.8-27B | Both mappings with reference subtraction | 30 | 0.50313 |

**Gemma.** Starting from aligned labels, subtraction improves joint ranking from 19 to 27 without changing mean reward. Averaging over the two mappings gives all 32 joint rankings and all 128 decisions correct. Relative to aligned labels alone, joint accuracy increases by 40.6 percentage points (paired interval 21.9 to 62.5) and reward by 0.0781 (0.0625 to 0.0938). Bare codes also reach the oracle on these houses at lower inference cost.

**Qwen.** Both explicit mappings give zero joint successes. The incorrect direction switches when the meanings switch. With the aligned mapping all 32 reversed ranks are inverted. With the swapped mapping all 32 favorable ranks are inverted. Simple noun exposure yields 32 joint successes. Averaging both mappings recovers 31 joint rankings, a gain of 96.9 percentage points (90.6 to 100) over the aligned condition. Reward changes by −0.0188 (−0.0594 to 0.0250). Both cues yield pass in 54 of 64 house-by-rule comparisons. Only three houses have all four decisions right. This is direct evidence that an effective ranking correction can leave the absolute decision problem unresolved.

The original [Gemma measurements](https://github.com/mandra-thomas/text-wm/tree/e00a4708fcef711442514e8decd93517c6b3a267/notes/research/explanatory_panels_2026-12-28/gemma_A) and [Qwen measurements](https://github.com/mandra-thomas/text-wm/tree/21d9ad065a7b0f59221caf91268ca5278eaa94da/notes/research/explanatory_panels_2026-12-28/qwen_A) include 768 explicit true or false mapping checks per model across the two orientations. Both models got all 768 right. The corresponding count checks gave 761 correct for Gemma and 747 for Qwen out of 768. The effects of exchanging names are larger under both informative laws than under balanced assignment. A fixed semantic offset does not account for the measured gaps. The mapping also changes the position of the target word, and historical and new runs differ in collection period. Intervals resample the same eight code blocks 10,000 times. They describe these selected texts. Only exchange meanings where that operation preserves the objective probability.

## Reproduction

Read the [secondary analysis specification](SECONDARY.md). The [Gemma policy metrics](gemma.json) and [Qwen policy metrics](qwen.json) include all six corrections. The [Gemma exchange replay](gemma.exchange.json) and [Qwen exchange replay](qwen.exchange.json) include paired estimates and decision counts. Each replay uses the source data.json and metrics.json in the checkpoint directory linked above. With Python and NumPy, replace SOURCE with that directory and MODEL with gemma or qwen.

```sh
python compare.py SOURCE > policies.json
python exchange.py SOURCE/data.json > separate.json
cmp policies.json MODEL.json
cmp separate.json MODEL.exchange.json
```

The two calculations agree on all shared ranking and reward estimates. In the exchange replay, multiply the mean of both_pass or both_attempts by 32 to obtain a count out of 64. The primary [96-house calibration comparison](../calibration/README.md) uses actual instructions on different items.
