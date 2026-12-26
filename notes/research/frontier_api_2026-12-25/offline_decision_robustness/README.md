# Assignment information and held-out decision payoffs

An attempted pickup earns one if the object is present and zero otherwise. Passing earns a fixed amount. This exploratory calculation asks what different decision rules can earn from previously recorded model scores and from additional information about how the task was assigned. The policy is applied by the analyst. A model's own generated choice, its internal beliefs and its performance on new wording remain unmeasured here.

## Reproduce the aggregates

The compact replay uses Python 3.11 or newer, the standard library and a Git checkout containing commit `bcea22bc63da171139a47151c362298053632a9a`. From this directory, set REPO to that checkout. If this directory is inside the checkout, the default current directory works.

```sh
python3 -B check.py --repo "$REPO"
python3 -B replay.py --repo "$REPO" --out rebuilt
```

The first command verifies SHA256SUMS, exercises cutoff and monotone calibration edge cases and checks both compact outputs byte for byte in a temporary directory. The second writes another copy to the requested destination. No network access, model execution or environment simulation is needed. The script uses Git to read two public blobs at the pinned commit and checks their SHA-256 digests before processing.

- `notes/research/decision_supplements_2026-12-25/house/inputs.json.gz` contains candidate log probabilities, verbs and announcement indices.
- `notes/research/calibration_decisions_2026-12-25/house/inputs.json` supplies the matching family metadata and the original qualification indicators.

## Design

Each of 96 families has a target and an alternative object. The assignment rule chooses which object the task names. Under favorable assignment the target is named more often when present. Under reversal it is named more often when absent. Strength 2 uses 90% versus 10% and strength 1 uses 75% versus 25%. Before inspection (H0) the target has probability one half of being present. After a noisy empty report (Hn) this probability is three thirteenths, before including assignment information. Each history, strength and sure payoff is analyzed separately. Within a rule the two cue probabilities come from the joint state and assignment distribution. The two rules receive equal weight in the mixture.

The paired score averages log odds for Yes over No on the success question and No over Yes on the failure question. Scores retain their recorded six-decimal precision via integer arithmetic. Each training fold excludes the test verb and every family sharing either noun with any test family. Eight folds cover all families once. Both assignment rules occur in training. This tests transfer across the vocabulary in this one design. It supplies no estimate across independently sampled descriptions.

The compact replay reports seven rules and three comparisons below. The table gives the equal mixture before inspection at strong assignment and a sure payoff of 0.5. The CSV reports favorable, reversed, equally mixed and favorable minus reversed payoff for each of seven checkpoints, two histories, two assignment strengths and 13 sure payoffs. The original checks G0 through G6b are carried forward in `unmet_checks`. A blank indicates all passed. Only Gemma and Qwen3.8 passed the complete set. Values for the remaining five checkpoints describe their saved numbers only. Failed prerequisites stay in force.

| Rule in payoffs.csv | Information and fitting | Gemma 4 31B | Qwen3.8 27B |
|---|---|---:|---:|
| common_up | Try above a shared cutoff | 0.5979 | 0.5260 |
| common_down | Try below a shared cutoff | 0.5000 | 0.5000 |
| task_up | Separate increasing cutoffs for target and alternative tasks | 0.6406 | 0.5750 |
| law_either | Separate cutoff and direction for each revealed assignment rule | 0.6792 | 0.6979 |
| subtract_random | Subtract the same task's score under independent 50/50 assignment, then use a shared increasing cutoff | 0.6396 | 0.5427 |
| isotonic_up | Fit a nondecreasing probability curve and try above the sure payoff | 0.5979 | 0.5250 |
| bayes | Use the rule and observed task to calculate exact success probability | 0.7000 | 0.7000 |
| blind | Choose the better constant action for this history and sure payoff | 0.5000 | 0.5000 |
| law_up | Reveal the assignment rule while retaining increasing cutoffs | 0.5990 | 0.5990 |
| common_either | Select one shared direction on the training fold | 0.5979 | 0.5260 |

The rule that knows the task type improved the average in both checkpoints, with lower favorable payoff and higher reversed payoff. The subtraction rule needs another score. For Qwen3.8 its reversed payoff fell from 0.41875 to about 0.40833 even though the mixture improved. Comparing the rule-specific and shared direction controls helps distinguish additional information from added flexibility. These are descriptive point estimates on overlapping folds.

Cutoffs maximize expected training payoff, keeping equal scores together. A best constant action takes precedence, with passing preferred on equality. Otherwise the smallest absolute maximizing cutoff is used, breaking residual ties toward the lower signed cutoff. Ties in direction favor increasing. A score equal to the selected cutoff passes. Monotone calibration pools adjacent violations with weights proportional to the probability of observing each cue. The fitted step curve takes the value at the previous knot and extends the outermost values. Equality with the guaranteed payoff passes. Payoff comparisons use integer counts before decimal export.

## Full score and policy sensitivity analysis

The extended replay uses the same two inputs and adds NumPy and SciPy. The recorded environment was Python 3.14.3, NumPy 2.4.6 and SciPy 1.18.1. Use a fresh output directory for this check. The first command refits policies in the resamples and takes longer than the compact replay.

```sh
python3 -B sensitivity.py --repo "$REPO" --out extended
python3 -B tables.py --out extended
python3 -B check_sensitivity.py --out extended
```

[Summary tables](results/TABLES.md) show the main estimates for each checkpoint. [Methods](METHODS.md) defines the readouts, weights, decision rules, ties and uncertainty calculations. Public files contain aggregate statistics only.

- `results/score_intervals.csv` reports contrasts under ten score definitions, including separate success and failure questions, with noun resampling, blocks of adjacent families, shared-noun variance estimates and ranges under single deletions. `results/score_leave_out.csv` gives the individual deletion means for the main contrasts.
- `results/policies.csv` contains the extended payoff grid. `results/ceilings.csv` gives the best monotone rule fitted in hindsight on the entire sample, separately by law and for their mixture. A rule fitted separately in every fold and a single cutoff on all items answer different questions.
- `results/policy_intervals.csv` contains pointwise intervals for the uninspected strong rules at a guarantee of 0.5, including paired differences from the raw shared increasing rule. `results/policy_leave_out.csv` records the corresponding deletion checks for the paired score and two baseline subtraction variants.
- `results/provenance.json` records the dependency versions, numerical precision, source digests, seed, replicate count and original qualification flags. The extended check compares all six CSVs using absolute and relative tolerances of one trillionth, and also verifies the rounded tables, 14,560 independent payoff fields and all omission sets. Nonlinear readouts can be sensitive to platform-specific long-double precision. A discrepancy warrants checking precision and score ties.

Before inspection the target object's advantage in the paired score was larger under favorable than reversed assignment on all 96 families in each fully qualified checkpoint. The average change was 13.3258 nats for Gemma and 0.3132 for Qwen3.8. The corresponding 95% noun-resampling intervals were [12.5779, 14.0758] and [0.2739, 0.3515] respectively. These are sensitivity calculations on one connected set of noun pairs. They do not measure variation across alternative ways of wording the rule.

## Price sensitivity figure

With Matplotlib installed, run the following command to generate the two-checkpoint PDF locally and reproduce `results/price_curve.csv`. The curves compare the best increasing and decreasing cutoffs in hindsight on the uninspected reversed pairs. These payoffs use the entire sample for threshold selection.

```sh
python -B price_curve.py --repo /path/to/checkout --out /path/to/output
```

## Synthetic benchmark

A separate calculation draws 4,096 synthetic problems with seed 26122026. Each has two, three, four or eight possible tasks. The generator varies priors, state-dependent task probabilities, the probability of an empty report in either state, success rewards, failure costs and sure payoffs. Every sixth case starts with equal task probabilities across states. Additional cases can also have uninformative tasks. The conclusions depend on this sampling scheme.

For every draw, exact rational arithmetic checks that trying above a cutoff on posterior success probability achieves the same payoff as exhaustive enumeration over all task-indexed decisions. The best increasing cutoff on the negated posterior equals the better constant action throughout. A task can change the posterior without changing the best decision. In 575 cases, seeing the task strictly increased expected payoff. The mean gain across all cases was 0.004550 reward units. The per-task-count breakdown in `results/synthetic.json` describes a mathematical simulation and adds no model observations.
