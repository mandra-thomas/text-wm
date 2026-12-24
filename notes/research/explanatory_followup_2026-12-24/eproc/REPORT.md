# What would distinguish evidence use from naming preference?

**No native EPROC model results are available for this supplement.** The diagnostics below use programmed scores and the frozen generator. None establishes a response in Gemma-4-31B-IT, Qwen3-8B, OLMo-2-7B-Instruct or Qwen3.5-9B. Each model separately lacks a released, admitted development base and prior panel. The existing sequential study remains responsible for the independent-scan versus deterministic-copy comparison.

## What the controls establish

We applied the same decision rule to two single-box predictions. Each decision names the same object in both prompts. One box offers that object and the other offers a different object. Both attempts earn one unit for success. The neutral reference asks the agent to explore in both prompts. A strict switch changes the preferred box between exploration and the named task. Regret is the loss of true success probability relative to the better box, averaging a tie fairly. These numbers weight all 25 pairs of sensor reports and both named directions equally. They describe the constructed grid.

The table reports programmed test cases from `metrics.json`. Each forecast fits on 48 generated development families and is checked on a separate set of 240 generated families yielding 48 disjoint reciprocal pairs. This fixture size exercises support checks and has no bearing on the native sample size. The forecast columns give percentages of decisions for which the method incorrectly predicted whether the ranking would switch. Each comparison has full support in these cases.

| Programmed scores | Strict switches | Added regret | Constant bias error | Confidence error | Common map error | Task response error |
|---|---:|---:|---:|---:|---:|---:|
| Correct posterior | 0% | 0 | 0% | 0% | 0% | 0% |
| Fixed task offset | 28% | 0.084 | 0% | 0% | 0% | 0% |
| Shared nonlinear readout | 16% | 0.058 | 0% | 4% | 0% | 0% |
| Shared readout, doubled prior weight | 16% | 0.058 | 0% | 4% | 0% | 0% |
| Different task slopes | 24% | 0.064 | 24% | 0% | 24% | 0% |
| Extra task shift only at weak reports, plus baseline | 28% | 0.104 | 28% | 16% | 28% | 0% |

A fifth descriptive benchmark, added at review before any native scores, leaves the neutral margin unchanged. It predicts no strict switch, so its error equals the strict-switch percentage in every row. In the weak-report case this is 28%, compared with 16% for the fitted confidence predictor. The latter learns a correction from neutral score and absolute neutral score for each task. False positives and false negatives in the metrics are each fractions of **all decisions** on the reported support. They are not conditional rates. Conditional harmfulness in joint decisions remains unmeasured.

The fixed task offset and weak-report cases switch equally often. Only the second needs report-specific shifts to beat all three specified alternatives on this grid. For the different-slopes case, the confidence model also recovers switches perfectly. At a fixed starting probability, neutral confidence can itself encode evidence strength. Success at forecasting switches can coexist with inaccurate regret when ties change. For example, under the shared nonlinear readout the constant predictor gets every strict switch right and has mean absolute incremental regret error 0.016. These fixtures test specific recovery and failure patterns. They offer no estimate of real forecasting performance.

The equivalent-posterior analysis enumerates 30 unordered pairs within seven nonsingleton probability classes. It compares how the same family and sensor mapping respond to two ways of reaching the same true posterior. For each named task it subtracts the corresponding path difference under exploration. In the shared nonlinear control, the mean absolute paired difference was zero when the internal prior was correctly represented. Doubling the weight on the prior for every task raised it to 0.9625 nats, despite a common fixed task offset and unchanged evidence encoding. The original nonlinear knot predictor is a restricted comparator. Failure of that fit does not exclude shared inference with different encoding.

A separate control gives positive and negative average responses of 1.0491 and −0.6252 nats to the same weak positive report under matching and other-object tasks. Exactly zero matched items reverse. The common update changes sign across families, and the nonlinear readout amplifies different families under each task. This control fails nonlinear support and receives no nonlinear forecast comparison. In the different-slopes control every item reverses on this report. The ordering test rejects every item there, including when requiring score gaps above the original materiality margin.

## What the tests can resolve

The original six table rows apply identical programmed rules to every family and mapping. Repeated grid values make a successful unrestricted table fit possible by construction. Disjoint identifiers test the code path, without providing empirical evidence of generalization. The ordering certificates address supplied numerical scores. They do not certify model precision. The inverse never extrapolates. Even roundoff can leave a generating endpoint outside the fitted knots, as in the two singleton extremes of the oracle fixture.

The ordering procedure asks whether a single monotone transformation of report values shifted by task can generate the full half-prior score ordering on each item. The implementation verifies feasible solutions with integer witnesses. For rejection it verifies an exact rational nonnegative combination of required inequalities that cancels all latent terms, contradicting their required strict sign. Solver failures and unverified witnesses stop the calculation. A strict contradiction can be sensitive to tiny score gaps. The separated-gap analysis and checks across question orientations and symbol mappings belong beside it. Neither a failed restricted forecast nor a successful task-specific fit identifies an internal computation.

The frozen family generator yields just three eligible disjoint pairs among the 48 development families. They are indices 0 and 12, 5 and 46, and 18 and 21. The first 120 confirmation families would give 18 pairs, and 240 would give 48. The original design sets a minimum of 24 supported **families** for its nonlinear comparison. For each pair of required neutral-conditioned predictions we check joint support across all development families, then across all evaluation families including those without a partner. The supplement additionally applies that floor to the matched **dyads** in evaluation. Each check requires at least half of the units and at least three mappings per retained unit. The native observed-intercept comparison keeps its separate support verdict. These supplementary predictions cannot qualify a failed native comparison. Consequently even perfect mapping support at 120 families cannot qualify that comparison. Simpler predictions remain reportable. This is no reason to enlarge a native sample or change eligibility. Separate prompts do not test joint presentation, established state, informative objectives, or an agent rollout.

## Reproduction and release boundary

Use the project Python environment and set `PYTHONPATH` to the pinned EPROC checkout named in `PROTOCOL.md`. Run from this directory.

```sh
python -m pytest -q -p no:cacheprovider test_diagnostics.py
python controls.py
shasum -a 256 -c SHA256SUMS
```

The metrics contain source hashes, version information and detailed control comparisons. The development reader accepts only an externally trusted release manifest mapping each model tag and stage to the SHA256 of its original analysis seal. It checks the manifest, prerequisite gate files and trigger before reading scores, then verifies native report seals and regenerates every prompt key. It checks the sealed metrics against each immediate predecessor gate, enforces inherited precision limits and compares the reused half-prior records against the development seal. The derived gzip lacks original prompt hashes. Regeneration verifies the design keys while full checkpoint and input-token binding remain with native EPROC. Never derive release permission from a local directory. For a released stage run

```sh
python diagnostics.py "$ANALYSIS_ROOT" "$MODEL" "$STAGE" "$RELEASE_JSON" "$NEW_OUTPUT"
```

The base needs passed smoke and development gates including completeness, response mass, neutral direction, settled controls and numerical checks. The frequency extension additionally needs the frozen prior trigger, original base rows and passed prior checks. Explicit percentages need their own passed stage after the frequency panel. Use `dev`, `c` and `explicit` separately. Preserve any computation-specific precision limitation. A stopped or skipped extension does not invalidate the admitted base. Keep failed and pending models visible in the native report.

### Conditional forecast interface

This is a scoring interface for externally verified data. No confirmation runner or authority to open outcomes is supplied. The native custodian must authorize the exact common sample size, verify model, rendering, manifests, prompt and token identities, numerical path, prerequisite seals, eligible stages and all confirmation gates. Preserve the native predictors' isolation from informative confirmation scores. Authorize separate access for the supplementary neutral inputs only after freezing the fit. Keep records of the releases and their order.

1. Construct panels with `from_rows(rows, fs, stage)` on upstream-verified records. It requires the exact generated prompt inventory including prompt hashes and keeps the presentation. The frequency extension includes the original half-prior base. Percentage panels use only percentage prompts and require `base=False` in `analyze`. Only the frequency base supports ranking.
2. Before scoring confirmation, independently seal the bytes returned by `fit_lock(train, train_fs, identity)`. The identity includes `model`, `stage`, `n_confirm` and five lowercase SHA256 fields named `development_release_sha256`, `plan_sha256`, `manifest_sha256`, `numerical_path_sha256`, and `native_source_sha256`. The manifest digest binds the planned prompts. The externally verified development release binds the gate chain. The plan binds the exact common size. Add the result's digest as `fit_sha256`. A size below 120 or outside the required multiples of twelve is rejected. Only the custodian can authenticate the declared plan and digests.
3. With authorized neutral slices indexed by prior, independently seal and timestamp `forecast_lock(train, train_fs, neutral, fs, identity)` before opening named outcomes. The lock binds neutral inputs, opportunity shifts and pair indices. The API accepts only the declared number of canonical disjoint families and verifies that the fit reproduces.
4. After authorized release and all relevant native checks, call `analyze` with the corresponding evaluation and training panels, identity and `lock_sha256`. It recomputes the digest before reporting results. A matching digest alone proves neither chronology nor admission. The Python helpers are computational interfaces, not access controls. No code here schedules or releases scores.

Intervals condition on the trained predictor and the realized matching. Nonreuse of families does not turn the selected pairs into independent draws of opportunities from a broader population. These descriptive intervals omit selection and training uncertainty. The native simultaneous decisions and refit bootstrap remain separate.
