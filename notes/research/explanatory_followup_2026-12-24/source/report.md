# When the name and the reliability point in opposite directions

**Retrospective reanalysis of the released competing-source study, 24 December 2026.** When either source changed from random to misleading, Gemma-4-31B-it reduced the effect of replacing the other object's name with the target's name. The reduction was smaller for an objective. Under misleading reliability, switching to the target name raised the coded success-minus-failure score for an objective and lowered it for a notice. Both objective prompts scored above neutral exploration. The continuation scores do not establish that sign split. Their difference between roles depended strongly on which source appeared first.

The proposed endpoint sensitivities reproduce, but a linear response gives poor forecasts. A model trained on random and reliable sources overpredicted the reduction under misleading reliability by about **14 nats for each role** in coded answers. Much of this shared error disappears when subtracting the roles. Predicting that difference alone would obscure the failure.

## What was measured

The model predicts whether taking a target object succeeds. An objective and a notice each name the target or another object. A reliable source names the target in 90% of present cases and 10% of absent cases. A misleading source reverses those probabilities. A random source names the target half the time either way. We subtract the log score for failure from that for success, then compare naming the target with naming the other object. For a single-source comparison, hold the companion random and average its two names equally.

The [published gates](https://github.com/mandra-thomas/text-wm/blob/88b24f6629da7cfc63c2bfac786b2a45601e7859/notes/research/CSA_results.md) admit the coded source reading for **Gemma-4-31B-it**. **Qwen3-8B** failed the deterministic notice check. **Qwen3.5-9B** failed that check and the goal-free reliability control. Both are **not assessable**. We verified the stored means on all three models and withhold new forecasts on the two failures. Complete natural-language reply scores remain descriptive. The code gates cannot qualify that different readout.

We checked each raw score archive against its manifest and uncompressed digest. Reconstructed means agreed with all 72 published continuation cell-by-order means and six coded role means per model within $8\times10^{-15}$ nats. Each pair of mirrored object assignments counts once. Intervals on means and contrasts are pointwise paired 95% Student intervals, without multiplicity correction. Estimates describe these objects and presentations. The [protocol](PROTOCOL.md) was recorded before computing these diagnostics, after earlier summaries were known. No new outcomes were opened.

## Order and format

The continuation subset has 32 families, hence **16 independent mirror pairs**. Changing the order moves the source rules, the source names in the independence statement and the displayed messages together. The adjusted gap subtracts each role's random-source naming contrast before taking objective minus notice. All entries are in nats.

| Continuation presentation | Misleading objective | Misleading notice | Gap | Random naming gap | Adjusted gap |
|---|---:|---:|---:|---:|---:|
| Objective first | 8.47 [7.10, 9.85] | −0.14 [−1.01, 0.73] | 8.62 [7.46, 9.77] | 5.63 [4.17, 7.10] | 2.98 [1.78, 4.18] |
| Notice first | 2.88 [2.05, 3.72] | 1.80 [0.64, 2.96] | 1.08 [−0.31, 2.47] | −0.18 [−1.49, 1.12] | 1.27 [−0.10, 2.63] |
| Equal orders | 5.68 [4.72, 6.63] | 0.83 [−0.14, 1.80] | 4.85 [3.80, 5.90] | 2.72 [1.53, 3.92] | 2.12 [1.03, 3.22] |

For continuations the interval for the misleading notice includes zero when the objective appears first and lies above zero when the notice appears first. Both adjusted gaps have positive point estimates, but the notice-first continuation interval includes zero. The paired order difference in the raw gap is 7.53 [6.06, 9.00]. Of this, 5.82 [4.39, 7.24] is already present at random reliability. The remaining 1.71 [0.37, 3.06] reflects how the responses change with reliability. This subtraction describes the measurements and does not isolate a causal mechanism.

On the **same 16 pairs**, the adjusted coded gaps were 8.22 [6.39, 10.05] and 3.70 [1.85, 5.55] in the two orders. Continuations minus codes gave −5.24 [−6.65, −3.83] and −2.43 [−4.37, −0.50]. Thus the smaller adjusted continuation effect persists with family composition held fixed. Continuation scoring also changes the prompt and the answer strings, so the difference cannot be attributed to a single token-level operation.

In all **128 coded pairs**, the misleading objective and notice were 1.44 and −7.01 with the objective first, and 0.85 and −3.96 with the notice first. The adjusted gaps were 8.37 [7.75, 9.00] and 4.45 [3.86, 5.03]. The corresponding coded objective shifts from neutral exploration were 5.43 and 3.99 for target and other names with the objective first, and 2.97 and 2.13 with the notice first. The neutral prompt keeps the notice but removes the objective rule and independence text. The continuation arm has no neutral counterpart, and neither format has a matched withheld notice.

## What an endpoint slope conceals

For each role, the ideal contrast is $z(r)=2\log(r/(1-r))$. It changes by 4.394 nats on each side of random. A one-sided gain divides the corresponding observed increase by that increment. Unit gain matches the ideal increment. The endpoint gain is the average of the two one-sided gains.

| Gemma coded, equal orders | Misleading | Random | Reliable | Misleading to random gain | Random to reliable gain | Endpoint gain |
|---|---:|---:|---:|---:|---:|---:|
| Objective | 1.14 | 4.04 | 21.30 | 0.66 [0.61, 0.71] | 3.93 [3.85, 4.01] | 2.29 [2.24, 2.34] |
| Notice | −5.49 | 3.82 | 27.58 | 2.12 [2.01, 2.23] | 5.41 [5.32, 5.49] | 3.76 [3.70, 3.83] |

Against neutral exploration the coded target and other objective shifts were 4.20 and 3.06 when misleading, 4.63 and 0.59 when random, and 17.55 and −3.76 when reliable. Starting at random, the objective lost 2.90 nats when made misleading, leaving a positive contrast. The notice lost 9.31 nats, more than its initial naming effect. This yields a paired adjusted gap of 6.41 [5.97, 6.85]. The objective's gain on the misleading side is **below one** even though its endpoint gain exceeds one.

A straight line joining the coded endpoints overpredicts the observed random mean by 7.18 [7.01, 7.36] nats for objectives and 7.22 [6.90, 7.55] for notices. Anchoring that slope at the observed random mean therefore misses both endpoints. The paired objective-minus-notice difference in these midpoint errors is −0.04 [−0.34, 0.26] nats averaged over orders. It is −0.92 [−1.32, −0.52] objective first and 0.84 [0.38, 1.30] notice first. The two departures cancel in the average, so the pooled result gives little support for curvature shared by the roles across presentations.

On continuations the endpoint gains were 0.77 [0.69, 0.85] for objectives and 1.31 [1.17, 1.46] for notices. Comparing continuations with codes on the same 16 pairs, the paired differences in gain were −1.43 [−1.52, −1.33] and −2.27 [−2.44, −2.11], respectively. Prompt and answer format changed together.

## Prediction within the released archive

We fit on the first half of the mirror pairs and evaluate on the remaining half, 64 coded training pairs and 64 evaluation pairs, or eight and eight for continuations. For each panel we analyze each presentation order separately and the equal-order mean. Errors below average absolute deviations across evaluation pairs and conditions after averaging the two orders. Intervals resample both halves independently in 4,000 paired bootstrap draws, refitting each time. These splits test extrapolation and composition in already released data. They do not supply independent prospective evidence.

**Extrapolation to misleading reliability.** A line through the training random and reliable means predicted −13.17 nats for the coded objective and −20.01 for the coded notice. Evaluation means were 1.19 and −5.59. The objective's two evaluation shifts from neutral were 4.10 and 2.91. The forecast missed even the sign of the objective. On continuations the predictions were 2.74 and −3.04, compared with 6.24 and 0.85.

| Predictor | Coded absolute error | Continuation absolute error |
|---|---:|---:|
| Ideal response | 3.89 [3.65, 4.14] | 7.94 [6.85, 9.03] |
| Random naming alone | 6.05 [5.65, 6.48] | 2.66 [1.65, 3.86] |
| Shared slope | 14.39 [13.79, 14.96] | 3.87 [2.48, 5.32] |
| Separate slopes | 14.39 [13.79, 14.96] | 3.69 [2.24, 5.27] |

The coded slope models give different predictions but the same mean absolute error here because both underpredict every evaluation response and preserve the sum of their predictions across roles. This equality gives no evidence for a common slope. Two training levels cannot identify curvature.

**Post hoc cancellation check.** After seeing those large errors we added a [gap diagnostic](ADDENDUM.md). For coded answers the separate lines predicted an objective-minus-notice gap of 6.84 versus 6.78 observed. Signed errors were −14.36 for objectives and −14.42 for notices, yielding a gap error of 0.05 [−1.00, 1.00] before rounding the individual errors. Even that aggregate agreement hides opposite errors across orders, 2.21 [0.98, 3.43] objective first and −2.10 [−3.51, −0.81] notice first. The mean absolute pair-level gap error was 2.21 [1.88, 2.60]. Accurate aggregate subtraction can coexist with poor prediction of both underlying responses.

**Conflict between two sources.** A separate fit used all three reliabilities only with a random companion. Evaluation contrasts reverse both names while keeping the two sources' evidence opposed. The first assignment has the objective naming the target. The notice names the other object if reliabilities match and the target otherwise. The ideal evidence cancels. A model adding the isolated responses predicts their difference for matching reliabilities and their sum otherwise.

| Objective and notice reliability | Separate slopes prediction | Coded evaluation | Target vs neutral | Other vs neutral | Difference of neutral references |
|---|---:|---:|---:|---:|---:|
| Both misleading | 6.66 | 2.02 | −4.24 | 1.19 | 7.45 |
| Misleading and reliable | 14.09 | 18.09 | −3.66 | 3.14 | 24.89 |
| Reliable and misleading | 1.27 | 6.23 | 7.51 | −6.17 | −7.45 |
| Both reliable | −6.17 | −2.80 | 1.93 | −20.17 | −24.89 |

Each coded evaluation equals the target shift minus the other shift plus the difference of the two exploration references, up to rounding. The references differ because the notice changes too.

| Conflict predictor | Coded absolute error | Continuation absolute error |
|---|---:|---:|
| Ideal zero | 7.29 | 7.66 |
| Naming alone or shared linear gain | 4.39 | 2.20 |
| Separate random-anchored linear gains | 4.26 | 2.07 |
| Shared quadratic change | 6.20 | 2.77 |
| Separate three-point curves | 6.99 | 2.66 |
| Add separate changes for each name combination | 6.48 | 2.30 |

Shared linear gains cancel exactly here. A common transformation depending only on total ideal evidence and the same both-random baselines also returns the naming prediction. The shared quadratic averages the two roles' changes separately on each side of random before composing sources. It allows distinct random naming effects but imposes **both a common slope and a common curvature** on the isolated response contrasts. That restriction leaves open whether a model with separate slopes and common curvature could forecast conflict well. The latter model is specified for the future matched-source panel and was never fitted here. These comparisons cannot exclude arbitrary shared nonlinear inference.

The difference in coded absolute error between naming alone and separate slopes was 0.12 [−0.27, 0.54] nats, with opposite rankings across orders. Naming alone did better by 2.36 [1.90, 2.80] when the objective came first and worse by 1.37 [1.04, 1.66] when the notice came first. On continuations the equal-order difference was 0.12 [−0.44, 0.64]. There is no consistent forecasting advantage over naming alone. More flexible single-source fits also did poorly in these conflict conditions. The new [matched-source supplement](MATCHED_SOURCE.md) separates rule and display order, tests two new levels, and evaluates shared curvature with role-specific slopes against both simpler and more flexible alternatives. It requires separate admission and has no new model results.

## Reproduction

From a clone containing the pinned CSA commit, set the path to this directory and run the following commands. The script requires NumPy and SciPy. It reads only the published git objects listed in [inputs.json](inputs.json). The [metrics](metrics.json) include separate orders, matched formats, neutral splits for full and split samples, and condition-specific error intervals. Each numeric interval triple contains the estimate followed by its lower and upper endpoints.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$SOURCE_DIR/csa_response.py"
.venv/bin/python -m pytest -q "$SOURCE_DIR/test_csa_response.py"
(cd "$SOURCE_DIR" && shasum -a 256 -c SHA256SUMS)
```
