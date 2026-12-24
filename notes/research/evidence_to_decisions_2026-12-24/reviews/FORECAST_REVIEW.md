# Independent review of the two-action forecast

**Verdict.** The synthetic examples establish that the choice-to-harm calculation works and that a favorable programmed effect is recoverable. They give no evidence of transfer to a language model. Retain the CPU controls. Before using the package on released scores, enforce the inventory independently of nonlinear support, preserve source mirror groups and establish a separately verified release path. Before an efficacy comparison, resolve the additional issues below.

This review covers the original implementation with SHA-256 prefixes `1acf1588e64e` for transfer.py, `1febe2e03028` for evaluate.py, `dbc1228df4f1` for inputs.py, `24617c310372` for paths.py and `8d66d26e5c4c` for resample.py. I checked the primary request, audit and implementation before the saved results. The scientific dependency was EPROC at `2165a7a3e4bbc18591b03fb06cfee9a9448853be`. All checks used formulas, design metadata or the public generator. No native scores, confirmation records or inference were involved.

## Ranked findings

### 1. High. Incomplete target inventories can change eligibility

In transfer.py lines 226–254, validation requires unique variants and valid fields. The only complete-mapping check lives inside support_masks, reached only if a fitted nonlinear model has a residual scale. With the null source's neutral channel replaced by zero and one mapping removed from the one-family target, forecast returned 158 predictions and empty coverage. The incomplete panel should fail regardless of whether the nonlinear method is available. A failed knot, offset or residual fit should also leave a reason in the forecast coverage record.

There is a second failure even with a good fit. Each cell uses the families present as the eligibility denominator. I retained one profile of the bias plant on 49 families, put candidate A's neutral logit outside support in the last 25 and observed failure in both goals. Deleting all five mappings of just the last unsupported family, with the group roster unchanged, produced two passing cells with 120 mappings each. This changes a 24-of-49 failure into a 24-of-48 pass. Bind every expected family, cell and mapping before examining scores. A rectangular-design check can catch partial omissions, but a completely absent family or cell requires a pre-existing inventory. A digest of whichever rows arrived is insufficient.

### 2. High before outcome release. The release boundary is external

The development adapter correctly transforms a complete stage-c frequency panel to 48 families, five mappings, five priors, five reports and three objective roles. The forecaster reads only the fitted source, visible design and neutral queries. No direct named-target or oracle use appeared in the predictor. Neither the prior nor report is secret. Together they determine the optimum, so function review and a separate public-rule benchmark remain useful. A bare model identifier and syntactically valid SHA-256 fields cannot establish eligibility.

The CLI disallows extra fields, duplicate JSON keys and overwritten outputs. Existing digests bind the fitted bytes, neutral view, coverage and resulting forecast. The separate named join checks model, path, split, prediction digest and complete pair-by-goal keys. Prompt digests are checked for shape, with no comparison to an expected prompt inventory. I replaced the four named hashes on a row with identical unrelated hashes and recomputed the input digest. The join succeeded. Fit checks that the development group list includes family IDs, while the source adapter also supplies nouns, boxes and a template. Target validation only requires family and template. Exclusions for other histories, nouns and previous paired development depend on a custodian. The evaluator checks no independent policy or prior signed selection. The forecast code seal covers transfer.py alone. The README acknowledges the external boundary. Enforce it with an independently pinned release manifest, full software identity, verified exporter, read isolation and pre-outcome commitment.

The technical joint fixture yields 80 neutral pairs from 320 projected question rows. The raw scoring sink emits a key, prompt hash and `L_raw`. Join to verified instrument rows by key and hash, then copy this un-oriented yes-minus-no value into `yes_log_odds`. Apply the failure sign once. Preserve A-success, A-failure, B-success, B-failure order. The same rule is needed for each goal in the separate evaluator export. The existing fixture demonstrates the projected schema using programmed values. It does not prove a native release bridge or authorize development.

### 3. High for validation claims. Residual and held-path folds separate IDs only

The modulo-four folds keep variants of one source ID together. Two of the three reciprocal development pairs cross folds, indices 5 and 46, and 18 and 21. All 16 object nouns occur in more than one fold. Six unordered object pairs and four unordered pair-plus-wording groups span folds. Both wordings span folds. No training feature uses a family identifier or noun, which limits direct memorization. Correlated lexical errors and mirror dependence remain possible. Keep mirrors together in residual fitting, held-path testing and bootstrap copies, and report any validation confined to the same vocabulary and template. Do not claim a noun-disjoint or template-disjoint test from this design. Stronger transfer needs independently constructed target splits.

In paths.py, both designated prior/report paths are excluded globally before each linear fit. Adding two units only to one role on one of the two withheld paths changed the differential plant's held-path mean squared error from numerical zero to one, exactly as expected when one quarter of held outcomes moves. This checks linear single-action shifts. The main models, knots and frequency use the full grid, so a held-combination ranking claim does not follow.

### 4. Medium. Test the residual dependence assumption on both sides of each comparison

The fitted interaction, common slope and common-slope-plus-prior models use the same rows and no tuning search. The latter matches the four fitted coefficients. Bias uses half-prior zero reports. Coarse means use report sign within role. Shuffling permutes report labels jointly across roles within family, mapping and prior. The nonlinear mapping matched the original knot implementation exactly in an independent adapter round trip. Latent offsets use zero reports, and both inversion and translation stay within the contiguous supported region. Both actions must be valid on common mappings, with three of five mappings per family, at least half the roster and at least 24 families in each split. The original predictor needing a named target zero-report intercept is appropriately excluded from strict deployment.

The probability model uses out-of-fold residual standard deviations by role and a centered Gaussian difference. The variance expression and zero-scale handling are correct under those assumptions. A pooled scale does not address systematic bias, cell-specific variance or within-prompt correlation. The nonlinear residual pool accepts any finite held-family residuals, even from cells failing per-family mapping thresholds, and checks only two finite entries per role. Report support by held-out family and cell, and justify or restrict the calibration pool before scoring. Absence of empirical joint calibration must remain explicit.

Only the role-specific model varies the assumed residual correlation. Apply the same grid to every score-based rival and report paired loss differences under common assumptions. The logistic, frequency and no-switch comparisons can remain fixed. A fixed naming effect can produce switches, and the saturation plant produces no harms, so this example cannot establish superiority over no switch. The label-swap plant reverses naming direction and is distinct from a token or polarity qualification.

I independently enumerated the cancellation plant over parity, profile, orientation and goal. For the original modulo-four folds, the role forecast and the bias forecast have identical mean shifts. The role residual scale is four thirds as large because holding out one parity-skewed fold changes the fitted slope. Using the same correlation for both predictors gives the following harm Brier losses.

| Correlation assumption | Naming | Role slopes |
|---|---:|---:|
| Perfectly negative | .20050 | .20769 |
| Negative one half | .19760 | .20396 |
| Independent | .19506 | .19923 |
| Positive one half | .19761 | .19479 |
| Perfectly positive | .28571 | .28571 |

The ordering reverses with correlation even though the mean forecasts coincide. This difference concerns residual calibration and fold composition. It is not evidence that the role slopes identify which items are vulnerable. Recompute these illustrative values if the folds change.

### 5. Medium. Separate paired comparator selection and conditional inference

The frequency and structure predictors use just three disjoint pseudo-dyads. Their many combinations do not add independent families. The structure model predicts the named winner using margin, curvature, confidence, prior and report descriptors. The two side and ordering columns that have no source analogue are fixed at zero by symmetry. A separately developed paired baseline could be stronger. The eight-way minimum on disjoint native development is a valid **paired-development choice of comparator** if locked in advance. It leaves the learned candidate coefficients strictly single-action. Avoid calling the entire selection single-action. The current planning entry point accepts a caller-supplied split and the refit routine accepts an arbitrary comparator. A future primary evaluator must bind those choices to independent records. A same-sample winner, chosen after inspecting the evaluation, is ineligible.

The fixed-fit intervals use paired family means. The sensitivity bootstrap jointly resamples reciprocal source blocks, separately resamples other source families and draws target families with every variant, refits the learned stages and reapplies support. An independent three-draw cancellation check on one complete profile yielded three valid draws and no interval, as designed. The bootstrap requires every originally supported cell to survive and ignores newly eligible cells, so its target is conditional on that original cell set and the selected comparator. It does not propagate selection uncertainty, guarantee robust inference with three dyads or simulate the full admission procedure. Its positional outcome lookup relies on the exact prediction ordering generated by predict. Prefer pair and goal keys or explicitly verify order.

The normal approximation for family loss and the binomial event screen are separate marginal screens. Taking the larger required count does not guarantee joint power. Event support can count a family with only fractional harm under a shared tie coin. Define that convention, calibration sensitivity, missing-support rule, selection lock, target gain and multiplicity before native evaluation. Use independent pilot inputs and simulate the full procedure, including reusable template effects. No native power or sample-size claim is supportable now.

### 6. Lower priority. Complete the planned summaries

The calculator supplies unconditional harmful-event Brier loss, conditional event rates, switch and choice losses, regret, calibration bins, margin and evidence slices, and simpler controls on all unique-optimum rows. Also report conditional harmful-event Brier loss among neutral-correct opportunities, family counts with any neutral-correct choice, harm and rescue, calibration conditional on opportunity and supported counts by goal and evidence. The unconditional loss includes structural zeros from neutral errors. For the same weights, dividing by the neutral-correct probability gives conditional loss when that probability is positive. Calibration currently bins coin-averaged forecasts while Brier loss averages coin-specific losses. Label those summaries distinctly and show sensitivity if ties matter. A query-free harm predictor would require a joint model for neutral and named decisions and is appropriately deferred.

## Independent checks and reproduction

All 12 original tests passed. I separately enumerated all 625 ordered prior/report combinations, three signs each for neutral and named margins and both goals. I formed reference probabilities from exact rational odds and integrated the two shared tie outcomes directly using different forecast probabilities for the two coins. Across 11,250 cases, maximum absolute discrepancy for switch, harm, rescue, signed regret, harmful-event loss and named-choice loss was below three times ten to the negative seventeenth. Equal truths carried no harm endpoint. A tie on both sides produced zero switches.

To rerun the original test suite from the package parent with the pinned EPROC checkout first on the import path, set `PYTHONPATH` as in the forecast README and run `python -m pytest -q forecasts/test_forecast.py`. The following synthetic reproducer should be rejected after the inventory fixes. Each case uses newly computed digests to test validation independently of digest mismatch.

```python
import numpy as np
from forecasts.controls import dev, targets
from forecasts.transfer import digest, fit, forecast

def exercise(d, n):
    f = fit(d, digest(d))
    return forecast(f, n, digest(f), digest(n))

d = dev("null")
x = np.asarray(d["scores"])
x[..., 2] = 0
d["scores"] = x.tolist()
n = targets("null", 1)
n["rows"].pop()
print(len(exercise(d, n)["rows"]))

d = dev("bias")
n = targets("bias", 49)
n["rows"] = [r for r in n["rows"] if r["k"] == [2, 0] and r["prior"] == [-1, 0]]
for row in n["rows"]:
    if int(row["family"][5:]) >= 24:
        row["neutral"][0] = 100
print([c["included"] for c in exercise(d, n)["coverage"]])
n["rows"] = [r for r in n["rows"] if r["family"] != "joint48"]
print([c["included"] for c in exercise(d, n)["coverage"]])
```

The original outputs were 158, then two zeros and then two counts of 120. Run the second case independently once the first correctly fails. Preserve a separate predeclared inventory for each case.
