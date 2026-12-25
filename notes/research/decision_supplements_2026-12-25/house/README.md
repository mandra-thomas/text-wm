# Does a model use a task cue when its meaning reverses?

The agent can try to take object A in a house or decline. A successful attempt pays one, a failed attempt pays zero and declining normally pays half. Initially, half the houses contain A. The task names A or an alternative B. In the positive 90/10 condition, it names A in 90 percent of occupied houses and 10 percent of empty houses. The reversed condition swaps these frequencies. The reward for taking A stays the same.

Before inspection, a policy that reads the assignment rule can earn 0.700 under either sign by attempting only after the more favorable cue. Ignoring the cue earns 0.500. The measured neutral prompt asks the agent to explore and omits the rule. Its reward is also 0.500 here, although its decisions can differ from a constant policy. The analysis integrates the public assignment probabilities exactly for each family of matched prompts. It evaluates decisions made from previously recorded scores without generating new episodes.

## Results before inspection

The first three columns of numbers give mean reward with the original strict zero cutoff and a decline reward of one half. The final two use one fitted cutoff per checkpoint and training fold at the same payoff. See the [fixed decisions](results/primary84.csv) and [held-out decisions](results/held_out_threshold.csv).

| Checkpoint | Neutral | Positive | Reversed | Fitted positive | Fitted reversed |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-it | 0.50000 | 0.70000 | 0.49583 | 0.70000 | 0.50000 |
| Qwen3.8-27B | 0.50000 | 0.70000 | 0.32083 | 0.65208 | 0.41667 |
| Qwen3.5-9B | 0.50000 | 0.61042 | 0.37708 | 0.55833 | 0.44167 |
| Qwen3-8B | 0.50000 | 0.65208 | 0.34167 | 0.66458 | 0.32292 |
| Llama-3.1-8B | 0.50000 | 0.50000 | 0.50000 | 0.50833 | 0.50000 |
| Mistral-7B-v0.3 | 0.50000 | 0.60625 | 0.44167 | 0.62917 | 0.38125 |
| OLMo-2-7B-Instruct | 0.50000 | 0.69792 | 0.31250 | 0.65000 | 0.34583 |

Only Gemma and Qwen3.8 passed all practice checks. Both achieved 0.700 under positive assignment. Under reversal, Gemma declined after both cues in 94 of 96 families and averaged 0.49583, with a pointwise 95 percent interval of 0.48958 to 0.50000. Qwen3.8 attempted after A in 87 families and after B in one. Its mean of 0.32083 had an interval of 0.30833 to 0.33333. The [paired difference](results/matched_models.csv) favoring Gemma was 0.17500, with an interval of 0.16042 to 0.18750. Both checkpoints still put A above B in all 96 families under reversal. Raising a common cutoff can suppress attempts but cannot make these policies act only after B.

No checkpoint beat the cue-blind baseline on both signs at the original cutoff before inspection, either at 90/10 or at 75/25. This conclusion concerns the observed families and question scores. The simple baseline and the neutral prompt differ in other conditions. After a noisy empty observation, Gemma earned 0.41867 with the neutral prompt, 0.52452 with positive 90/10 and 0.50000 with reversal. Qwen3.8 earned 0.50000 in all three cases. The best constant policy then earned 0.50000 and the rule-aware optimum earned 0.56538.

## What is included

This analysis extends coverage beyond the [independent checks of the extreme assignment rules](https://github.com/mandra-thomas/text-wm/tree/30174c3e4c7107b8745f556dd94f7dd009608bc8/notes/research/decision_verification_2026-12-25). These studies reuse the same observations. The [original seven-checkpoint house study](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/LS_results_2026-12-15.md) describes the underlying predictions.

- [Main table](results/primary84.csv) covers seven checkpoints, two uncertain histories and six assignment conditions. [Sign comparisons](results/primary14.csv) pair the two directions at each strength before inspection.
- [All 504 conditions](results/cells.csv) and [paired comparisons](results/pairs.csv) add settled outcomes and decline rewards of one quarter and three quarters. The original action stays fixed as reward changes. The measured neutral, the best constant action, a cue shuffled independently of occupancy at its history-specific frequency and a policy that follows the declared sign are separate controls. The oracle chooses the better action for each cue given the history, rule and payoff.
- [Threshold curves](results/thresholds.csv.gz) contain 74,124 rows across [672 sweeps](results/threshold_summary.csv). Each includes all distinct observed cutoffs and an all-attempt policy just below the minimum. The two pooled levels, pair1 and pair2, average both signs equally with a common cutoff. The best cutoff on the evaluated observations measures hindsight performance.
- [Training cutoffs](results/fitted_thresholds.csv) and [their held-out values](results/held_out_threshold.csv) use the other seven verb groups for training and the remaining group for testing. Each checkpoint and payoff gets one cutoff per fold across 24 equally weighted history and assignment conditions. The largest cutoff within the numerical tie tolerance wins. Constant training policies remain constant in testing. The separate crossfit_utility column in cells.csv fits a nondecreasing success probability against score, using cue frequencies as weights. It interpolates linearly between fitted scores and holds the endpoints constant outside that range. An attempt requires a fitted probability above the decline reward.
- [Assignment laws](results/laws.csv) record joint counts and posterior probabilities. [Paired scores](results/paired_scores.csv) and [score order](results/ordering.csv) retain the correspondence between cues within each family. [Arithmetic checks](results/floating_decision_changes.csv) identify 28 decisions that change under ordinary floating-point subtraction.

## Scoring, uncertainty and limits

The compressed [inputs](inputs.json.gz) contain candidate log probabilities in Yes, No order, recorded to six decimals, together with verb and announcement groups. Each checkpoint has 12 practice families with 92 prompt types and 96 evaluation families with 356 prompt types. The common row order keeps the same families paired across checkpoints. Keys identify the arm, level, history, cue and question. Goal presents the task, neutral requests exploration, label is a positive control and card substitutes an external cue. Levels 2 and 1 denote 90/10 and 75/25. Negative levels reverse the rule. Zero and v indicate numerical and verbal random assignment. H0 denotes no inspection, Hn a noisy empty observation, Hf known absence and Hs known presence. A and B denote the tested and alternative objects. The last field uses s for the success question and f for the failure question.

The policy score is half the difference between the Yes versus No log odds for success and the corresponding log odds for failure. It attempts only above zero. Taking differences in integer millionths preserves exact ties at the recorded precision. In the reversed 90/10 case before inspection, three of Qwen3.8's nine exact A ties move slightly above zero under floating-point subtraction. This changes the apparent reward from 0.32083 to 0.31458. Arithmetic changes 11 of the 84 main reward estimates. Unrounded scores are unknown. The alternative tie rules and conservative rounding envelopes in cells.csv describe sensitivity to that uncertainty.

[Practice checks and original tests](results/qualification.json) reproduce the seven original estimates per model and Holm adjustments for eligible tests using [reference values](reference_tests.json). All checkpoints passed the candidate mass, question direction, noisy observation and settled success checks. Qwen3.5, Llama, Mistral and OLMo failed settled failure. Qwen3-8B and OLMo failed the label slope check. OLMo also failed the provenance check. Claims requiring a failed check are **not assessable**. Corresponding values are descriptive. Both learned policies use known outcome laws, including settled conditions even when those checks failed. Their comparisons are exploratory.

Utility intervals use 10,000 paired family bootstrap draws with seed 20261225. They are pointwise and conditional on the observed policies. Intervals for fitted predictions hold the fits fixed. A constant resample provides no assurance about new families. Columns marked cp give illustrative exact binomial limits under independent sampling, an assumption complicated by shared templates and overlapping objects. Omission ranges leave out one verb, one announcement template or one block of four consecutive families at a time. The original score tests use their own family-level t intervals.

## Reproduce offline

From this directory, use Python with NumPy and SciPy. The reference environment used Python 3.14.3, NumPy 2.4.6 and SciPy 1.18.1. No model or network access is required.

```sh
python -B verify.py
```

The verifier runs both scripts in a temporary directory and checks 13 tables and two JSON files. It allows absolute differences up to one trillionth in floating summaries and ignores library version strings. It checks row counts, cutoffs, tie traces and labels exactly. The reference run reproduced all 15 files byte for byte. To inspect fresh outputs separately, use an unused directory name.

```sh
python -B replay.py output
python -B fit_threshold.py output
```

The replay checks the input digest, reproduces qualifications and compares every threshold with direct decisions. The grouped cutoff fit reads the replay outputs. This package starts from the recorded candidate probabilities and does not rerun the original inference.
