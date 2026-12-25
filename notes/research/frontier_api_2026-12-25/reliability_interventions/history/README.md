# When a better ranking still gives the wrong decision

Switching from assigned objectives to box labels restored the correct ordering under both assignment laws for 71 of 96 Gemma families. **Only 22 of those 71 families gained payoff** under a strict zero cutoff on the reversed law. The other 49 kept the same payoff. On 50 of the 71, two ways of specifying the very same 90 percent chance of success led to different decisions. The ordering and the position of the decision threshold are distinct problems.

These retrospective comparisons use the [archived question scores](https://github.com/mandra-thomas/text-wm/tree/42fde255516e1ea0accd8c9e4ab8ec378ae271b1/notes/research/frontier_api_2026-12-25/selective_reasoning/history). Each score averages the success question’s Yes versus No log odds with the negated failure question’s log odds. All attempts here come from a score rule. There are no generated actions, reasoning-effort pairs or displayed-posterior interventions in this analysis.

## What changed with the words?

Before inspection, target presence has probability one half. Under favorable assignment a target name raises success probability to .9 and the other name lowers it to .1. Reversal swaps these probabilities. Let $D^+$ and $D^-$ be the corresponding target-minus-other score gaps. The persistent component is $B=(D^++D^-)/2$, the response to reversal is $R=(D^+-D^-)/2$, and the strict ordering margin is $M=R-|B|=\min(D^+,-D^-)$. A positive margin requires both orders to be correct. This extends the earlier odd-component projection. The projected target update in that calculation was $R/2$.

Each row below covers the original assigned objective before inspection. The first three columns are within-checkpoint means in nats. The range is the 10th through 90th percentile of the family margins. The three counts partition all 96 families. Ties take priority over errors on the other law. No order is unidentified. Raw magnitudes depend on checkpoint-specific score scales.

| Checkpoint | Persistent | Response | Margin | Margin range | Correct | Tied | Wrong |
|---|---:|---:|---:|---|---:|---:|---:|
| Gemma-4-31B | 11.624 | 6.663 | −4.961 | −7.13 to −2.64 | 0 | 0 | 96 |
| Qwen3.8-27B | .777 | .157 | −.620 | −.84 to −.38 | 0 | 0 | 96 |
| Qwen3.5-9B | .399 | .039 | −.359 | −.56 to −.13 | 0 | 2 | 94 |
| Qwen3-8B | 6.841 | .143 | −6.698 | −10.00 to −3.56 | 0 | 0 | 96 |
| Llama-3.1-8B | .170 | .019 | −.167 | −.38 to .00 | 6 | 15 | 75 |
| Mistral-7B | 2.685 | .349 | −2.454 | −4.44 to −.34 | 6 | 1 | 89 |
| OLMo-2-7B | 1.315 | .085 | −1.230 | −1.64 to −.88 | 0 | 0 | 96 |

For **Gemma**, switching to labels raised the response by 8.353 nats, with a paired 95 percent interval of 7.821 to 8.756. Mean absolute persistence increased by .556, with an interval from −.008 to 1.137. Of the 71 recovered pairs, 38 improved both components and 33 gained from higher responsiveness alone. Quoting the same instruction on a card recovered ten rankings, yet the reversed payoff fell by .081. The wording, position and semantic role differ together.

For **Qwen3.8**, labels reduced absolute persistence by .185 and raised responsiveness by .036. No pair crossed into correct ordering. Neither model had a positive margin with the original objective. The components show different functional changes under the presentation manipulation. They cannot determine whether either model understood the rule.

In the separate graded house, a take succeeds with probability .8 given presence. At the fair prior Gemma ranked all 64 state pairs correctly for both objectives and posters. Outcome rankings rose from 25 to 59 correct. Thirty-five recovered and one was lost. Both terms improved for 31 of those 35. We keep outcome and state separate because only state log odds have the additive normative form.

## What the graded curve predicts

The warranted contrast is $x=2\log(q/(1-q))$. We estimated the intercept, slope and departure from linearity on each observed grid. A new family’s gap was predicted using the training families’ fitted average curve. Holding out the carrier’s wording and both nouns, Gemma label prediction error fell from 22.45 squared nats for an affine curve to 13.60 for a quadratic and 7.03 for separate level means. The outer segments were flatter than the inner segments by 2.36 slope units. The affine slope over all five levels was 3.65, so a flatter edge alone does not establish inadequate responsiveness. Gemma objective error changed from 5.81 to 5.69 between affine and level means. For Qwen3.8, label error changed from .0163 to .0108, while all 96 curves stayed positive across the sampled range.

We interpolated zeros on the warranted log-odds scale within observed brackets only. Of Gemma’s label curves, 71 had one crossing or exact zero, with median reliability .315, 22 stayed positive, and three had ambiguous or multiple zeros. Every Gemma objective curve stayed positive. The [family file](families.csv.gz) and [summaries](summaries.csv) include the numerical random condition separately. The mean of the two extremes need not equal the score gap at random assignment.

**Could weaker laws forecast which families would recover?** We withheld the strong-law scores of every test family. Prediction targets were the change from objective to label in joint rank success, reversed regret and reversed score gap. The inputs used only the .25, .50 and .75 laws and neutral competence probes. Training excluded families sharing either test wording or either test noun. On Gemma, lower mean squared errors indicate better prediction.

| Held-out change | Competence and accuracy | Also raw weak gaps | Also fitted components in place of raw gaps |
|---|---:|---:|---:|
| Correct ordering under both laws | .17058 | .12647 | .12531 |
| Reversed regret | .00648 | .00612 | .00609 |
| Reversed score gap | 18.367 | 7.640 | 7.452 |

The [component model](prediction_loss.csv) reduced rank-change error by .04527 compared with competence and accuracy alone, with an interval of .01024 to .09708. Its small additional reduction versus the raw gaps was .00116, with an interval of −.00380 to .00798. The interval for regret-error reduction compared with competence and accuracy was −.00123 to .00189. The weak observations carried predictive information about ranking. Evidence for a special benefit from re-expressing those observations or for better payoff prediction is limited. Qwen3.8 had no variation in rank recovery to predict. Cards lack the two mild laws. The other checkpoints are reported separately in the loss table.

## Equal probabilities and decision value

A favorable target cue and a reversed alternative cue both imply success probability .9 before inspection. The opposite pair implies .1. These conditions change the cue and law together. The difference between the two matched score contrasts is exactly $2B$. This is an algebraic link, so the score contrast supplies no independent confirmation of the decomposition.

At .9, Gemma’s label policy switched from attempting to declining in 75 of 96 families, including 50 of the 71 with correct ordering. At .1 there were no switches. Allowing each paired score to move by one millionth of a nat still forces at least 74 switches and 49 switches jointly with correct ranking. This sensitivity concerns decimal storage only. In the original objective prompts the two switch counts were 96 and two. For Qwen3.8 labels the counts were 82 and 96. [All matched pairs](posterior_pairs.csv) separate exact-threshold cases and both directions. The [random comparison](posterior_contrasts.csv) also changes the posterior level, so it cannot isolate ordinary prompt variation. No causal interpretation separating the cue, law or lexical changes follows.

Trying pays one on success and zero on failure. Declining pays .5. The optimal expected value is .7 before inspection at the strong laws. Gemma’s strict zero policy earned .496 for reversed objectives and .544 for reversed labels, a paired gain of .048 with interval .029 to .067. Under labels the **increasing cutoff** earned .583 in hindsight and .558 on held-out wording and nouns. The held-out value was .596 among families with correct rank and .452 among the rest. This split uses realized ranks and is descriptive. Simply extrapolating the weak-law slope predicted correct ordering for all 96 label families. The [calibration table](calibration.csv) includes both cutoff directions. All increasing or decreasing cutoffs can move the decision boundary. Only a change of direction can reverse an existing strict order.

## Reproduction and limits

From this folder run the following with Python, NumPy and SciPy. If the archived inputs are outside the campaign checkout, append `--history PATH` to each command, pointing to the pinned `selective_reasoning/history` directory.

```sh
python3 -B extend.py
python3 -B matched.py
python3 -B verify.py
```

The scripts verify input hashes, reuse the original splits, bootstrap draws and threshold fitter, and match 175 earlier rank and payoff estimates. An independent augmented least-squares implementation reproduced the 6,048 component forecasts with maximum absolute difference below 0.00000000000005, and poisoning the test outcomes left predictions unchanged. [Methods and data dictionary](METHODS.md) gives the regression specification, grouping rules and interval scope.

Only Gemma and Qwen3.8 passed every original house question control. Llama, Mistral, OLMo and Qwen3.5 failed the settled-failure requirement. Qwen3-8B and OLMo failed label control, and OLMo also failed provenance. In the graded house only Gemma passed the graded-evidence requirement. All seven coherence interpretations remain blocked. Descriptive counts for those instruments do not repair their gates. These family splits reuse an already examined archive. No matched effort comparison, physical-world transfer or mechanism can be inferred from these data alone.
