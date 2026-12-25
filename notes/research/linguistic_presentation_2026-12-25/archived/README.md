# Replaying the archived presentation analysis

Use Python 3.11 or newer with NumPy. A fresh copy of this directory is sufficient. From that copy, run the commands below in order, with assertions enabled. The scripts regenerate the family scores and aggregate tables beside the inputs.

```sh
python -B analyze.py
python -B sensitivity.py
python -B mass_check.py
```

The first script invokes `pair.py`, checks the joint-state formula and tests direct enumeration against cumulative distributions. The second adds alternative decline payoffs, precision envelopes and segment slopes. The last regenerates support, top-token and neutral-prompt comparisons. The input `inputs.csv.gz` stores four Yes/No log-probability pairs as signed integer millionths of a nat. The top-token file encodes Yes, No or other in family order for success and failure questions on the target, then the alternative. The neutral input uses the archive's decimal nats. The eligibility table records the original practice decisions.

## Reading the tables

`families.csv` has 40,320 rows. Each row holds a paired score and both question scores for the target and alternative. Uppercase S denotes the paired success score, lowercase s the success question and lowercase f the failure question sign-reversed toward success. Numerical levels run from strong reverse through random to strong positive. The objective also has verbal random v and unstated m. H0, Hn, Hf and Hs denote uninspected, noisy empty, sure empty and object seen. Family numbers start at zero. The variable room refers to box 3, while look1 and look2 identify the other boxes inspected. Card and announcement IDs index original generator frames. Announcement IDs change the verbal and matched announcements only.

`values.csv` gives each stated-law cell with a half-payoff outside option, including question-specific values. The column correct is blank where the true conditional probabilities coincide. The switch fraction is the proportion of families with different strict zero decisions for the two names. A blank recovery indicates zero available gain. `unstated.csv` gives scores and changes for the unspecified law. `neutral_comparison.csv` splits the named conditions relative to a separate neutral exploration prompt. The conditional blind optimum can differ from that prompt's measured score policy.

`geometry.csv` reports mean even and odd components, score midpoints and deviations of the even component from the numerical-random contrast. `segments.csv` divides changes between adjacent levels by the change in the assignment log likelihood contrast, even when comparing responses under settled histories. `penalties.csv` gives absolute performance and differences across assignment signs, then the objective penalty minus each control penalty. `shared.csv` fits a common rule with equal weights across each listed set of laws, separately by history. The increasing threshold attempts strictly above the listed cutoff. The decreasing threshold attempts at or below it. The first maximizing partition is printed, and the tie count gives the number of maximizing partitions including constants. `utilities.csv` covers paired scores at three decline payoffs and also pools the two signs at each strength. All ceilings describe the observed sample.

`mass.csv` summarizes candidate support separately by name and question. `coverage.csv` gives counts after exploratory minimum-mass filters for the uninspected strong reversal. Shared counts require all twelve prompts across the three presentations. `top_tokens.csv` gives first-token counts for the same condition. `precision.csv` gives one-millionth and one-thousandth perturbation envelopes for paired scores, and ordinary binary64 subtraction for comparison. Marginal tie counts include every cross-family combination of names. `rounded.csv` uses nearest-even rounding of paired and question scores at the stated number of decimals.

## Optional original-archive verification

The archive checks below require a Git checkout with the historical commits pinned in the scripts. Run them from the checkout, replacing the script paths with paths to this directory. Use a separate copy for this operation. The isolated mode for extraction prevents importing other versions of the prompt generator. Rerun the offline commands after extraction and before the external comparison.

```sh
python -I /path/to/extract.py
python -B /path/to/analyze.py
python -B /path/to/sensitivity.py
python -B /path/to/mass_check.py --from-git
python -B /path/to/compare.py
```

The last script verifies the historical overlaps and writes `verification.csv`. The frozen analysis and qualification decisions remain in the original release. `initial.sha256` records checksums before consulting derived decision work. The final set also includes subsequent sensitivity and comparison scripts.
