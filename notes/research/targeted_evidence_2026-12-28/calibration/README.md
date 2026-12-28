# Do two corrections improve rankings and decisions together?

On the same 96 original houses, average a cue's paired forecast over both listing orders and subtract its corresponding average under random instruction assignment. This removes any cue advantage that stays fixed across rules. The question is whether the correction retains enough evidence to order the two instructions correctly and make profitable decisions. This is a retrospective analysis. The households reuse nouns, so these are finite-panel results.

For each checkpoint the first three numeric columns count houses out of 96. Joint requires the correct strict ranking under both informative rules. Reversed ties count separately. Pass earns 0.5. Try earns 1 on success and 0 otherwise. We try only at a strictly positive corrected score and weight both cues and both informative rules equally. The oracle earns 0.7. Success alone uses the first listing, as does subtraction alone. All other methods pair complementary questions. First means that the instruction naming the proposed pickup is listed first.

| Checkpoint | Method | Joint | Reversed correct | Reversed ties | Reversed payoff | Mean payoff |
|---|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-it | Success alone | 0 | 0 | 0 | 0.4500 | 0.5750 |
| Gemma-4-31B-it | First | 0 | 0 | 0 | 0.4958 | 0.5979 |
| Gemma-4-31B-it | Second | 57 | 57 | 0 | 0.5625 | 0.6312 |
| Gemma-4-31B-it | Average listings | 21 | 21 | 0 | 0.4917 | 0.5958 |
| Gemma-4-31B-it | Subtract reference | 96 | 96 | 0 | 0.6354 | 0.5708 |
| Gemma-4-31B-it | Both corrections | 96 | 96 | 0 | 0.5979 | 0.5531 |
| Qwen3.8-27B | Success alone | 0 | 0 | 0 | 0.5000 | 0.5010 |
| Qwen3.8-27B | First | 0 | 0 | 0 | 0.3208 | 0.5104 |
| Qwen3.8-27B | Second | 0 | 0 | 0 | 0.3146 | 0.5052 |
| Qwen3.8-27B | Average listings | 0 | 0 | 0 | 0.3104 | 0.5052 |
| Qwen3.8-27B | Subtract reference | 8 | 8 | 15 | 0.4146 | 0.5479 |
| Qwen3.8-27B | Both corrections | 8 | 8 | 8 | 0.4667 | 0.5406 |

Gemma recovers every ranking under both forms of subtraction. Adding listing averaging to subtraction lowers mean reward. The relative ordering can be right when both scores place the action on the same side of the pass threshold. Qwen recovers only eight joint rankings with either form of subtraction. Both corrections together improve Qwen's reversed payoff over either alone, but it still falls below always passing. The extra calls produce no increase in the number of joint wins over subtraction alone for either model. Correct subtraction requires access to the matched random-assignment prompts. It does not follow that an agent can construct them in an unknown environment.

## Reproduction

The [4,608 anonymous measurements](data.json) combine historical first listings and archived exchanges across two checkpoints. Each row gives house index, target count per twenty occupied houses, first cue, observed cue, success or failure question, and Yes versus No log odds in millionths of a nat. A denotes the target cue throughout. Each occupied count is complemented in empty houses. We reconciled both listing directions and their average with archived sign counts and mean gaps. The historical and exchanged scores were collected in different runs. See [metrics](metrics.json) for all rule estimates and [the design](PLAN.md) for the prospective follow-up. This analysis uses no fitted thresholds.

Run the following with Python and NumPy.

```sh
python calibrate.py data.json > reproduced.json
cmp metrics.json reproduced.json
python replay.py data.json metrics.json
```
