# Matching acceptance and rejection on crafting openings

See REPORT.md for findings and PLAN.md for the analysis choices set before computing curves. Run offline here using Python 3.11 or later, NumPy and Matplotlib. The recorded environment used NumPy 2.4.6 and Matplotlib 3.11.2. No model or network access is needed.

```sh
python -B curves.py
python -B -m unittest -v test_curves
python -B figures.py
```

The default run regenerates results for 10,000 paired draws. The script checks the SHA-256 of openings.json. Use an empty separate output folder and a reduced draw count only for diagnostics. The tests and figures use the default results folder.

## Data and custody

The anonymous input contains the original first proposals in their native order, game identifier, stratum, feasibility, local regret, rounded scores for every recorded prompt condition, cutoff, exact model revision and source checksums. Names in the tables map to the released scorer. “aware” displays the true objective, “blind” omits the task, “neutral” instructs exploration and “swapped” shows an alternative task. The proposer pursues the same actual goal throughout. Swapped is a separate diagnostic. The main contrast compares showing with omitting the objective.

The optional private source check is `python -B extract.py CRAFTING RUNS` where CRAFTING supplies the original audit and D3 simulator and RUNS contains dscl_depdag. It reopens only the 48 manifest-verified main execution artifacts, checks their metadata and panel, regenerates all opening menus and simulates each first action, verifies scores against the unconditional top-score arm and verifies earlier scalar cells in the parent replay. Neither directory is needed for the anonymous rerun. The original D3 source revision is 053dfafcfa64937a86d2fa7d487545a8331ac057. Only historical fitted cutoffs are read from its calibration artifact. The alternate 552-menu study is excluded.

## Reading the files

* results/thresholds.csv enumerates every distinct strict cutoff per model and prompt. Policy 0 sets the cutoff at the maximum and rejects all. The last policy is the always-accept limit, stored as -inf. The tied column counts candidates rejected at equality. Passing and fallback failures in plural are counts. All other outcome fields use rates except regret, the mean extra steps under optimal continuation. Candidate, feasible and infeasible rates pool candidates of that kind, and coverage and rejection count whole menus. The failure_pass and failure_default columns are joint probabilities over **all** openings. They sum to failure.
* results/anchors.csv crosses each historical cutoff with every prompt. An anchor need not equal an observed score. The decision is unchanged between neighboring observed scores until another tie is reached.
* results/mixtures.csv gives the two global policies bracketing each matched rate, the probability of the higher-rate policy, and all resulting rates. The high-rate cutoff is numerically lower. At exact knots the same policy appears twice. The strictest representative uses the first cutoff achieving each rate in descending score order. The permissive sensitivity uses the last. Mixtures connect adjacent distinct rates after selecting one representative, so a plateau can contain additional thresholds between representatives. These policies require no per-game labels. Retrospective false acceptance matching uses infeasible labels in aggregate.
* results/differences.csv gives paired contrasts, pointwise percentile limits, and simultaneous limits on the discrete grid. The joint columns cover one contrast across the three axes, both plateau choices and all 101 grid points within one model. The global columns cover shown minus omitted over all four models together. The central columns cover that same comparison jointly on the 91 interior points from 5 to 95 percent. This last band is a supplementary summary added after seeing the full-grid band. Both remain available. Blank cells mean outside the stated scope.
* results/metrics.json contains the checks, all ranking summaries, anchors and matched summaries. Triples list estimate, lower limit and upper limit of a pointwise paired percentile interval. The mean summary has equal weight on each percent from 5 through 95 inclusive. The global central mean half-width jointly covers the 24 such means across four models, three matching rules and two plateau choices. Failure contrasts are in probability units. Multiply by 100 for percentage points.
* figures/ contains vector PDFs. The first column marks the two historical cutoffs by dotted lines and displays the full score range. The other columns use matched rates. The upper row compares failures. The lower row shows all-rejection frequency on the left and shown minus omitted failure differences in points elsewhere. The shaded simultaneous band is for the central grid. Dotted purple lines show the permissive version. They can coincide with the solid lines.

## Sampling model and limits

Each draw independently samples 30 complete games with replacement in each of the six original depth and observation cells. The same game multiplicities are used for all candidates, prompts, models and operating points. Pooled denominators, rate knots and interpolation are recomputed inside every draw. Each simultaneous band uses the 95th percentile of the largest absolute centered bootstrap deviation in the stated family, applied symmetrically and clipped to the feasible probability-difference range. The mean family uses the same method after averaging over rates. Pointwise intervals do not adjust for multiple comparisons. The scalar bootstrap test independently reconstructs the support from the actual resampled games.

These are exploratory bootstrap estimates for variation across games of the original six-stratum design. They assume independent games within strata. Ties, flat rates, discontinuities and unobserved scores can make ordinary bootstrap coverage unreliable, particularly at extremes. No claim extends to all real-valued rates, other generators or models. This is a retrospective calibration diagnostic on previously inspected evaluation games. No per-menu policy is tuned, no future states are substituted and no deployment threshold is selected.
