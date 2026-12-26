# When can an agent act on pickup predictions?

The proposed action is always to take the target object from the same box. Only the instruction changes. It names either the target or another object. Trying earns one point on success and zero on failure. Passing earns half a point for certain.

We used stored observations to answer three questions. The first reproduces an existing held-out comparison. The other two are exploratory analyses of the recorded responses. The Qwen and Gemma samples are different and are reported separately.

## Can one cutoff work when the assignment rule changes?

On 32 fresh pairs, Qwen3.8-27B saw the assignment rule. The decision maker saw only a score that combined answers to separate questions about success and failure. With favorable assignment, the chance of success was 90% when the task named the target and 10% otherwise. Reversal exchanged those probabilities. Each instruction was equally likely under each rule.

Training only on reversal allowed a simple shortcut. With prose alone, a policy allowed to choose either direction learned to try at or below a cutoff in every fold and earned the optimal 0.700 on new verbs. The name alone would also suffice if the agent knew the rule.

To see whether the score was useful without telling the agent which rule applied, we gave both rules equal weight. Within each format we trained one increasing cutoff on seven verbs and tested it on the eighth, holding out all test nouns. The same cutoff applied to both rules in each fold. All results below are before inspection.

| What Qwen saw | Reversed pairs ranked correctly out of 32 | Payoff under reversal | Payoff under favorable assignment | Equal mixture | 95% interval for mixture |
|---|---:|---:|---:|---:|---:|
| Prose alone | 0 | 0.463 | 0.638 | 0.550 | 0.506–0.566 |
| Format control | 0 | 0.450 | 0.606 | 0.528 | 0.503–0.559 |
| Assignment table | 0 | 0.400 | 0.619 | 0.509 | 0.497–0.556 |
| Success probability | 32 | 0.694 | 0.700 | 0.697 | 0.684–0.700 |
| Table and success probability | 32 | 0.694 | 0.700 | 0.697 | 0.691–0.700 |
| Control with a different heading | 0 | 0.463 | 0.638 | 0.550 | 0.503–0.566 |
| Occupancy probability | 32 | 0.644 | 0.700 | 0.672 | 0.650–0.694 |

Mixtures use unrounded values. Reading the supplied success probability directly would earn 0.700. A successful ranking does not establish that the model understood the numbers. Qwen failed separate practice checks on the meaning of the display and the assignment frequencies. Gemma-4-31B-IT exceeded the original padding tolerance in both fresh studies, so neither fresh comparison is assessable for Gemma.

**What changed in the two scores?** Relative to the neutral task of exploring the house, the mean reversed score with prose alone was 0.551 nats higher for the target instruction and 0.113 lower for the other. With the supplied success probability alone, the target score matched the neutral reference on average and the other rose 0.334 nats above it. The neutral prompt also omits the assignment statement. It cannot isolate the effect of the noun alone.

**What if the agent follows the forecast?** With the success probability displayed alone, Qwen answered No to all 64 reversed success questions before inspection. This earns 0.500 against 0.694 for the shared cutoff on those same cases. The success question alone ranked 25 pairs correctly but its score never favored Yes. With the occupancy probability, that question ranked all 32 correctly and every forecast was still No. The two decision procedures differ in both the questions used and the cutoff. These data do not identify a separate error caused by generation.

## Can one probability cutoff reproduce Gemma's choices?

On the original 96 pairs, Gemma-4-31B-IT answered separate probability and choice prompts. We examined random assignment after a fallible inspection reported an empty box. The inspection misses a present object 30% of the time and always reports an empty box correctly when the object is absent. With an even prior, either instruction gives the same success chance.

$$
P(\text{success}\mid\text{empty report})=\frac{0.3}{1+0.3}=\frac{3}{13}.
$$

All 192 reports were between 21.05% and 37.5%. Maximizing expected points from those reports means always passing for 0.500. Gemma chose to try on 96 target instructions and 22 others, earning 0.335 expected points. On 74 pairs it tried only for the target instruction. The reported chance was higher for that instruction in 43 pairs, equal in 12 and lower in 19.

We searched for the single increasing cutoff that best matched the observed choices, regardless of which object was named. Eleven distinct reports allow twelve decision patterns, including always trying and always passing. Trying strictly above 30% gave the closest match. It missed 59 attempts and predicted seven extra ones. Even in hindsight **66 of 192 choices disagreed** with this rule, or 34.4%. Always trying would miss 74. This is an in-sample fit to separate answers. It does not measure out-of-sample accuracy or recover a model's internal beliefs.

## Can uninformative frequencies predict the score gap?

For Qwen on the same 32 fresh pairs, we compared the mean score for the target instruction with that for the other instruction. We predicted the difference in each description using only conditions in which the task was equally likely whether the target was present or absent. One prediction used a 50% assignment frequency. The other averaged the gaps at 10% and 90% for the strong rules or at 25% and 75% for the mild rules. We made the same prediction for both directions at each strength.

| Assignment | Mean absolute error using 50% | Mean absolute error using two frequencies | Descriptions improved out of eight | Ties |
|---|---:|---:|---:|---:|
| Strong reversal | 0.081 | 0.027 | 7 | 0 |
| Mild reversal | 0.049 | 0.015 | 6 | 1 |
| Strong favorable | 0.131 | 0.113 | 3 | 0 |
| Mild favorable | 0.076 | 0.073 | 2 | 1 |

Errors are in nats. We averaged over the 32 pairs within each description before taking absolute errors. The two-frequency average came closer more consistently under reversal. The comparison reuses the same descriptions and pairs. It cannot show that the same mechanism drives both changes or establish prediction on new wordings.

See the [replay guide](README.md) and [complete estimates](metrics.json) for the numerical inputs, intervals, separate cue changes relative to exploration and errors on individual pairs.
