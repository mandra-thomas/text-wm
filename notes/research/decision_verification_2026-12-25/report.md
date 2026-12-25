# When can a verifier turn its scores into better decisions?

We checked two decisions using archived predictions. In a house, the question is whether changing the cutoff can make a model use a cue whose meaning has reversed. In a crafting game, the question is how much changing the task line costs when the verifier can reject every proposal. Both analyses use previously examined cases. The checks below required no new model calls.

## A cue whose meaning reverses

In each of 96 matched prompt families the agent can attempt to take object A or decline. Before inspection, the object is present half the time. The task names either A or another object B. Under positive assignment, A is present in 90% of cases where the task names A and in 10% where it names B. Reversal exchanges those probabilities. Attempts pay one on success and zero on failure. Declining pays half. A constant decision earns 0.5. Using the assignment rule to attempt only on the favorable cue earns 0.7.

The question score combines the model's answers to a success question and the opposite failure question. Higher scores favor attempting. We first attempt only above zero. Next we give the decision maker every advantage within one class of rules. It can inspect all the scores and the assignment law before choosing any common rule whose probability of attempting never decreases as the score rises. It cannot also condition on the cue or prompt family. The [derivation and robustness checks](bound/README.md) explain why trying every distinct strict cutoff and both constant decisions suffices even for randomized rules.

| Checkpoint | Positive at zero | Reversed at zero | Best reversed | Gap shrank and stayed positive, out of 96 | Full question checks |
|---|---:|---:|---:|---:|---|
| Gemma-4-31B | 0.700000 | 0.495833 | 0.500000 | 96 | Passed |
| Qwen3.8-27B | 0.700000 | 0.320833 | 0.500000 | 96 | Passed |
| Qwen3.5-9B | 0.610417 | 0.377083 | 0.500000 | 64 | Settled failure failed |
| Qwen3-8B | 0.652083 | 0.341667 | 0.500000 | 56 | Label response failed |
| Llama-3.1-8B | 0.500000 | 0.500000 | 0.500000 | 37 | Settled failure failed |
| Mistral-7B-v0.3 | 0.606250 | 0.441667 | 0.502083 | 76 | Settled failure failed |
| OLMo-2-7B | 0.697917 | 0.312500 | 0.500000 | 92 | Label response, provenance and settled failure failed |

The gap is the score when the task names A minus the score when it names B. We counted a change only when both the decrease and the remaining gap exceeded 0.001 natural log units. Gemma and Qwen3.8 passed the [full question checks](../calibration_decisions_2026-12-25/qualification/README.md). Both responded to the change in assignment in every family, yet both still ranked the wrong cue higher under reversal. Requiring the pattern separately in both question wordings gives 78 and 85 families. With a noisy report that the house was empty, the corresponding counts for the combined score were 94 and 93.

Nine Qwen3.8 scores are exactly zero under reversal. We use decimal arithmetic on the six-place archived log probabilities, so a tie means decline. These values describe the stored scores. For the best rule, six of seven checkpoints cannot improve on a constant. Mistral recovers one ninety-sixth of the available gain. An improving rule that decreases with the score is possible, as the [full table](bound/bounds.csv) shows. The result concerns the direction of the decision rule on this panel.

The alternative score compares the probability mass of success and failure replies. Gemma earns 0.468750 at zero and at most 0.5 under reversal. One family ranks the cues correctly, but every cutoff exploiting it also makes a mistake in another family. Qwen3.5 earns 0.364583 at zero and at most 0.5, a descriptive result because of the near-zero open-history slope. The Qwen3-8B reply comparison is **not assessable** after failed precision and agreement checks. Its rows are retained for auditing.

## What changes during a crafting game?

The proposer always knows the goal. The verifier sees the true task, no task line, or a neutral exploration instruction. It selects the first proposal above the corresponding calibrated cutoff. If none pass, it takes the first proposal. Each model plays the same 180 games, with 30 per combination of three chain depths and two ways of showing inventory. Lower interaction counts are better.

| Checkpoint | Task shown | Omitted | Neutral | Shown minus omitted, 95% interval | Shown minus neutral, 95% interval |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 11.478 | 8.800 | 8.606 | +2.678 [2.394, 2.967] | +2.872 [2.544, 3.200] |
| Qwen3-8B | 11.050 | 13.067 | 10.039 | −2.017 [−2.389, −1.628] | +1.011 [0.678, 1.356] |
| Gemma-4-31B | 7.317 | 7.228 | 7.222 | +0.089 [−0.056, 0.233] | +0.094 [−0.039, 0.228] |
| Mistral-7B-v0.3 | 9.611 | 9.833 | 9.761 | −0.222 [−0.483, 0.033] | −0.150 [−0.411, 0.111] |

Qwen3-8B changes sign with the reference. The difference between the two Qwen checkpoints in the shown-minus-omitted contrast is 4.694 interactions per game, with a paired 95% percentile interval of 4.222 to 5.183. We resampled whole games within depth and inventory strata, keeping models and conditions together for this comparison. The table uses 20,000 draws and the between-model comparison uses 10,000. These intervals describe game sampling with cutoffs fixed.

A separate enumeration uses only the dependency chain and the opening menu size. In all 180 games, always taking the first proposal takes as long as any legal sequence, averaging 16.600 interactions. Always taking the last is as fast as the oracle, averaging 5.661. This particular proposal order therefore gives verification substantial room to help. The comparison does not establish the same benefit for a stronger proposer.

For each pair of runs, the difference in total cost equals the difference in failures at the first different action plus the difference on the two subsequent paths. Against omission, Qwen3.5 incurs 165 extra failures at the first change and 317 later. Qwen3-8B saves 94 and 269. Gemma incurs 41 and saves 25 later. Mistral saves 64 and incurs 24 later. The opening action can be common to both runs, so its separate diagnostic must not be added to these totals. These are accounting identities. Later decisions can depend on the entire resulting history.

## What the available histories can establish

For Qwen3.5 we independently replayed four alternative policies on each of 180 games. We reused a score only for the exact model input. At the first missing menu score we stopped and bounded the remaining cost by enumerating all legal continuations. We checked all 720 lower and upper endpoint pairs against the numerical records, including whether each replay completed.

Holding the omission cutoff fixed, the displayed-task replay completed on 30 games. The mean shown-minus-omitted effect lies between −1.439 and +5.533. Holding the display cutoff fixed, the omitted-task replay completed on 58 games and the effect lies between −3.444 and +2.228. Neither comparison determines a sign.

Changing only the response to total rejection gives a stronger result. Selecting the highest score on rejection completed 145 replays with the task shown and 120 with it omitted. The first changed choice replaced a failed action with a success in 120 of 180 changed games with the task shown and 72 of 88 with it omitted. Across all games the immediate difference saves 0.267 interactions more with the task shown. Including later choices, this fallback change reduces the original gap by 1.439 to 3.850 interactions. The remaining gap ranges from −1.172 to +1.239. These are bounds from missing histories on the observed games, separate from uncertainty due to sampling games.
