# google/gemma-4-31B-it prior integration

All 32 houses have the staged asymmetric prior comparison. Eight also receive the extended grid. Each route conditions on a particular observed instruction. Other instructions generally have different posteriors.

At 70% posterior, the mean within-house range over four routes was 7.5508 nats on the target instruction and 11.6875 on the alternative.

At 90% posterior, the mean within-house range over four routes was 9.3887 nats on the target instruction and 15.5234 on the alternative.

At 10% posterior, the mean within-house range over four routes was 16.6162 nats on the target instruction and 8.5996 on the alternative.

At 30% posterior, the mean within-house range over four routes was 10.9258 nats on the target instruction and 7.0117 on the alternative.

Valid numerical reports covered 352 of 352 requests. Full-denominator mean absolute error lies between 0.1855 and 0.1855. Logistic score policies are hypothetical. Numerical payoff uses complete pairs only. The estimates do not identify a unique computational mechanism.

The count-based prior changes below keep the likelihoods at 18 out of 20 versus 2 out of 20. The optimal difference in posterior log odds is constant, even when the best action changes. The compact grid includes additional uninformative and noncomplementary rules.

| Occupied out of twenty | Houses | Mean gap | Oracle gap | Optimal choices at half |
|---|---:|---:|---:|---|
| 1 | 8 | 10.8965 | 4.3944 | pass and pass |
| 4 | 32 | 12.9629 | 4.3944 | try and pass |
| 10 | 8 | 16.3320 | 4.3944 | try and pass |
| 16 | 32 | 17.5166 | 4.3944 | try and pass |
| 19 | 8 | 15.5684 | 4.3944 | try and try |

Two-cue numerical decisions are defined for 112 contexts by design. A further 128 prompts target only the cue with the fixed posterior. Regret weights the two cues by their actual frequencies. A match to a displayed rate alone cannot establish copying.

See [metrics](metrics.json), [anonymous measurements](data.json) and [prespecified methods](PLAN.md). Recompute with `python analysis.py data.json output.json` using Python and NumPy. The rule labels 18, 10 and 2 denote target counts out of twenty in occupied houses. Prior-panel counts also use twenty.

A separate [standard library replay](replay.py) checks the main estimates. Run `python replay.py data.json metrics.json` and compare with [the verification record](verification.json). Its supplement compares count wording with the archived fair coin within the same eight houses, by target count.
