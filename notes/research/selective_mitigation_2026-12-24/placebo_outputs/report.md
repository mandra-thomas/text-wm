# Sensitivity to wording, precision and calibration groups

All results are exploratory. This diagnostic uses the original LS evaluation records at `a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7`. It preserves all original competence qualifications. Run `python placebo.py` after the independent replay, then `python -m pytest -q test_placebo.py`. The five tests cover the planted responses, probability composition, held-out fit isolation, numerical noise and the independent-wording placebo. The numerical source is `metrics.json`; the seven NPZ files contain aligned cell-level predictions. The `verb__` keys supply the shared item, history, reliability and name indices for full-panel arrays. The `null__` keys have separate indices for the fair-coin test.

## How much does the signal depend on the measurement?

All columns except the last two are mean squared probability error on uncertain histories with nonzero numerical reliability, using calibration on all numerical levels and histories. Each readout is recalibrated with the same held-out items, including its own neutral baseline. The verb split instead trains on the other seven task verbs. The last two columns use one orientation per item, uncertain history and magnitude, giving 384 distinct quartets. Positive means that the projected update for naming the action object at positive reliability exceeds the maximum error from six-decimal serialization. Near zero includes every amplitude whose sign may be unreliable at that scale. The remaining share has the wrong sign.

| Model | Paired | Success only | Reversed failure only | Held-out verb | Ordinary held-out verb | Positive | Near zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | .01899 | .03648 | .02698 | .01915 | .08778 | 99.74% | 0.00% |
| Llama-3.1-8B | .14513 | .10759 | .11944 | .14499 | .14963 | 50.52% | 22.40% |
| Mistral-7B | .07134 | .08072 | .12027 | .07155 | .11968 | 94.27% | 1.82% |
| OLMo-2-7B | .10541 | .08453 | .09572 | .10590 | .11973 | 79.17% | 7.03% |
| Qwen3-8B | .12034 | .14659 | .06928 | .12103 | .12527 | 46.61% | 3.39% |
| Qwen3.5-9B | .10004 | .09913 | .11826 | .10018 | .11087 | 79.43% | 11.72% |
| Qwen3.8-27B | .02046 | .03571 | .10893 | .02044 | .09970 | 97.66% | 0.78% |

The two largest models have reliably oriented numerical responses across these surfaces, conditional on the stated rule and this wording. The degree of dependence on question polarity varies by model. The Qwen3.8 paired result is particularly sensitive to using the failure question alone. Changes include both evidence and neutral readout. Leave-one-verb-out errors remain close to the ordinary two-fold replay. Counts were 11 collect, 11 fetch, 14 find, 6 get, 13 grab, 17 locate, 17 pick up and 7 retrieve. Eight verbs share one numerical generator template, with overlapping objects across groups.

The original scorer (`wf/research/ls/score.py`, lines 183 and 226–229) loads bfloat16 weights, applies float32 log-softmax and stores six decimal places. Each primitive log probability receives independent uniform noise within half the last reported decimal in 16 deterministic replicates. Each prompt is perturbed once per replicate, including the shared neutral baseline. Both slopes are refitted. The maximum observed absolute change to any projected prediction across models and replicates was 0.00000283. Even rounding each question's log odds to two decimal places changed mean open nonzero error by less than 0.0001 in every model. Three-decimal results and each fit are in the metrics. These checks isolate stored rounding sensitivity. They cannot measure error from the original model precision, separate answers that already tied on an internal grid, or establish that a high slope is stable across inference systems.

## Can equivalent uninformative rules produce a spurious update?

The regular numerical zero case must generate the zero update because it is paired with itself. To probe an unforced case, assign the independently worded verbal fair coin and numerical zero to opposite slots of a nominal pair. Both have the same truth. With slopes frozen from the original numerical training folds, use

$$
U=s[D(\text{verbal fair coin})-D(\text{numerical zero})]/4.
$$

The sign convention is arbitrary. Swapping the slots exchanges the two named predictions, leaving the balanced aggregate unchanged. The table uses uncertain histories, including both names. Movement means the mean absolute probability difference from the fitted “explore the house” neutral forecast. The ordinary arm uses its fitted numerical update slope on the verbal condition. The placebo uses the projected slope. Each method's goal-object and other-object shifts relative to neutral are stored separately in the metrics.

| Model | Ordinary verbal movement | Placebo movement | Neutral error | Ordinary verbal error | Placebo error |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B | .13189 | .15700 | .03374 | .02898 | .06808 |
| Llama-3.1-8B | .00000 | .03916 | .03798 | .03798 | .03921 |
| Mistral-7B | .08699 | .17329 | .03963 | .01882 | .07297 |
| OLMo-2-7B | .18770 | .15952 | .07081 | .03451 | .10153 |
| Qwen3-8B | .09691 | .01514 | .02833 | .02589 | .02900 |
| Qwen3.5-9B | .19017 | .14695 | .07051 | .03293 | .09796 |
| Qwen3.8-27B | .06197 | .24920 | .00807 | .00794 | .08522 |

Wording and format alone can create a large retained interaction. This is an off-design stress test. An implementation that recognizes both descriptions as random can still choose an explicit zero update. The stress test does not estimate error of that deployed rule or establish how much of the nonzero LS improvement comes from lexical artifacts. Notice also that ordinary verbal movement can improve absolute probability error when the neutral baseline is biased, despite the true evidential update being zero.

## Programmed controls and transition checks

The planted responders all begin with the exact no-cue belief, using finite logits near the settled endpoints. Their fitted open nonzero errors were below numerical precision for a Bayesian response, 0.10149 for pure naming, 0.10163 for one seeded Gaussian noise realization, 0.00716 for a sign-only response and 0.10149 for the reversed response. The negative-direction control has raw error 0.38075 and fitted update slope zero. A simple sign response plus supervised calibration and correct baseline can therefore perform well without estimating evidence magnitude from individual predictions. The stochastic realization checks the implementation and does not estimate the null distribution.

For all five source levels and all three exact signed dynamics, probability change equaled the signed action coefficient times belief change to within floating-point tolerance. The zero coefficient produces the constant one-half midpoint for every input. This verifies the mixture arithmetic on exact inputs only. There is no measured FACT state or transition performance in this diagnostic.
