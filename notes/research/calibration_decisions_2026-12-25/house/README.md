# Common monotone decision rules in the controlled house

See [REPORT.md](REPORT.md) for the estimand, proof, statistical assumptions and results. The vector figure is [results/ceiling.pdf](results/ceiling.pdf). Each row in the input is a cue observation for one family. The reward is analytically integrated over the assignment process. There is no outcome sampling and no new model inference.

## Offline reproduction

Run from this directory with Python, NumPy, SciPy and Matplotlib. The reference environment used Python 3.14.3, NumPy 2.4.6, SciPy 1.18.1 and Matplotlib 3.11.2. No network access is needed. Use a fresh output path. Do not disable Python assertions.

```sh
python -B -m unittest -v
python -B analyze.py rerun
python -B figure.py rerun
for file in results/*.csv results/*.json; do cmp "$file" "rerun/${file##*/}"; done
```

CSV floating-point formatting may differ across software versions. Tests verify the utility calculation against an independently enumerated joint distribution on all 81 two-family panels over three score values for each of four assignment laws. They also test ties, disjoint intervals, constant and pooled policies, the separation of training and test objects, recorded precision, qualification and the panel results. The analysis checks all 180 maxima, including policies shared across assignment signs, against two independent calculations. It compares the net decision count to the difference of empirical cumulative counts and the optimum to a linear program on the ordered score support.

## Inputs and results

- `scores.csv.gz` contains the candidate log probabilities in integer millionths of a nat for both polarities, or the original environmental-reply log-mass difference at its stored precision. For the action readout, the success question is scored as Yes minus No and the failure question as No minus Yes. Their average is stored internally in half-millionths of a nat. The individual questions are also replayed as sensitivity checks. All reported cutoffs are in nats.
- `inputs.json` gives the SHA-256 digest of the compressed file, digests of source score files, original practice decisions and family groupings. A and B are the tested and alternative objects. Original prompt families, model versions, score records and qualification decisions are unchanged. The announcement identifier varies across families but its random-assignment text is absent from the numerical laws. Its folds test grouping sensitivity only.
- `results/utility.csv` gives attempted actions, ordering, strict-zero policy reward, the maximum with a common nondecreasing rule, recovered fraction, a maximizing cutoff, held-out rewards and uncertainty. Level 2 is informative 90/10 and level 1 is informative 75/25. Negative levels reverse each assignment. Useful ordering means the cue more predictive of success receives the larger score. Failed controls restrict interpretation as specified in the report. Empty cells denote calculations outside the specified scope.
- `results/thresholds.csv` gives all distinct strict cutoffs for the main action, environmental-reply and state questions. Negative infinity always attempts. The largest observed cutoff never attempts on the panel. A literal positive-infinity cutoff in the other files represents the constant never-attempt policy, including on future scores.
- `results/shared.csv` compares a cutoff shared across both signs to two optimized cutoffs. Both signs receive equal weight within a magnitude. The policy aware of the assignment rule uses the cue identity and the announced direction.
- `results/folds.csv` gives the fit, held-out performance, and maxima within and excluding each group. `results/groups.csv` summarizes their ranges. For numerical tasks, the verb is the active wording group. The alternative grouping is described above.
- `results/precision.csv` checks tie conventions, binary subtraction, coarser score precision and score perturbations permitted by six-place rounding. `results/verification.json` records the numerical checks and simulation settings. The row-specific statistical columns and simultaneous reference set are defined in the report.
