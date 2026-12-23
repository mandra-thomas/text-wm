# Independent review of the paired training forecast results

**Ready for publication with the scope below.** I found no blocking defect, gate failure or departure from the frozen analysis. The archived outputs can stand as sealed. The comparison asks whether a fixed simulator that chooses a player once per episode predicts how a trained model changes across exploration rates. The mixture share stays at 10% privileged episodes. At each rate the score increment subtracts training with the same information as the tester from mixture training. The interaction subtracts the 50% increment from the 20% increment. Both policies change exploration rates. The model is OLMo-2-0425-1B throughout.

## Findings by priority

1. **Important qualification for the synthesis.** The episode forecast beats an action-by-action mixture and additive zero for the full panel in both worlds. Its extra predictive value over its own mean at each history length remains unresolved in both worlds. The pooled result agrees. Neither conjunction passes. Avoid saying the model identifies the player or the exact forecast gets individual histories right. Conversely, the negative point estimates against the length control do not establish a loss or equivalence. The sentence in the generated report about what a loss would mean is conditional. State the actual unresolved decisions alongside it in any summary.
2. **Sensitivity that affects interpretation.** Most of the full-panel squared-error advantage over zero comes from empty histories. The advantage over the step forecast persists on nonempty histories. At length zero the two simulator forecasts coincide, and the length control ties them up to rounding. At length one the episode forecast beats the length control descriptively in each world. At lengths three through five its squared-error gains over both length and zero are negative in each world. Keep the frozen panel intact and describe the omissions as sensitivity checks. There are no extra subgroup tests.
3. **Figure and rounding, minor.** The four panels are readable. The scatterplots use the seed-mean outcome, length colors and identity lines. The interval panel correctly distinguishes ordinary and simultaneous intervals. Both learners' arm, increment and interaction biases use observed minus forecast. Several IDs share coordinates, and axes differ across worlds. Use the reported counts instead of visible dot counts. Read the LR1 empty-history length gain of approximately $-2.9\times10^{-17}$ squared nats as numerical zero. No figure or output change is needed.

## Independent checks

I reconstructed the analysis from the ordered probabilities and forecasts in the compressed metadata and the two task-minus-neutral shifts in each of the 24 world-by-seed blocks. I used separate calculations without importing the analysis code. I verified the exact 31-file set, all 30 entries in the seal, every internal checkpoint hash and its world, seed and input binding. The four code hashes agree with the pre-execution review and the input record. The allowlist has the prescribed 96 paths. The original published competence gate agrees with its pinned aggregate record, including all 72 completed runs and 24 valid and competent per arm. The 96 diagnostics each report 2,700 selected rows, totaling 259,200 with zero straddles. The smallest run median for candidate-pair mass is 0.99896, though the LR9 seed-eight 20% mixture contains a minimum of 0.33932. These are diagnostics. No new filtering was applied.

I checked 900 distinct IDs per world, length quotas and all three 300-ID bands using the aligned exact probability. I verified the hashes of the three pinned aggregate sources and matched the original 48 literal-seed arm means, eight 50% arm summaries and 12 simulator means directly. Maximum absolute discrepancies were $2.23\times10^{-16}$ nats or less for observed levels and $8.99\times10^{-12}$ nats or less for forecasts. The frozen tolerance was $10^{-8}$ nats.

I reconstructed all 56 movement quantities across 11 groups per world for each seed, the average seed summaries and the pattern of seed means. Checks included both neutral references, both learners' component errors, contribution identities, descriptive cutoffs, normalized ratios and suppression, quantiles and the two weighted cancellation decompositions. For all three task contrasts and both rates plus their difference, I verified net absolute-excess changes, gross increases and decreases, mean absolute movements, their seed intervals and the separate seed-mean pattern. I checked all five forecasts' losses and gains by group, the finer-control decomposition, covariance and amplitude, and invariance of squared gains under averaging seeds. All discrepancies in reconstructed movement and loss summaries were below $2\times10^{-14}$.

The nine tests use twelve paired seeds, with equal-world averaging inside each seed. I independently recomputed two-sided Student tests, both sets of intervals and half-widths, and Holm values by closed testing over all nonempty subsets with Bonferroni local tests. All nine labels, signed counts, twelve gains and seed omissions per comparison, six within-world-renormalized length omissions, reversals and corresponding absolute-error checks agree. No test was numerically constant. The largest absolute difference in inferential quantities was below $3\times10^{-16}$.

The checks start at exported numeric blocks and published aggregates. They do not re-read individual model scores, reconstruct private histories, independently identify the number of distinct history-query pairs or test upstream semantic labeling. Those steps rely on the reviewed input pipeline. Numerical agreement measures arithmetic reproducibility. It cannot bound low-precision model scoring errors or establish whether the original simulator's probability clipping ever bound.

## What the comparisons establish

The table gives mean reductions in squared error for the episode forecast, in squared nats. Brackets show simultaneous Bonferroni intervals. The decision uses the two-sided Holm adjustment across all nine comparisons.

| Prior condition | Against step | Against zero | Against length |
|---|---|---|---|
| LR1, task uninformative | 0.4233 [0.3313, 0.5152] | 0.2042 [0.0449, 0.3636] | −0.0232 [−0.1000, 0.0537] |
| LR9, task informative | 0.5859 [0.4819, 0.6899] | 0.1882 [0.1283, 0.2481] | −0.0029 [−0.0509, 0.0450] |
| Equal worlds | 0.5046 [0.4518, 0.5574] | 0.1962 [0.1014, 0.2911] | −0.0130 [−0.0614, 0.0353] |

All six wins survive Holm adjustment. The three length comparisons each have adjusted probability 0.9682. Restricting descriptively to nonempty histories gives gains against step, zero and length of 0.4853, 0.0233 and −0.0266 in LR1, and 0.6624, 0.0051 and −0.0033 in LR9. No single seed or length omission reverses a full-panel win's point sign. The length comparison reverses on omitting length five in LR1 and the pooled result, and on omitting length three, four or five or seed three or thirteen in LR9.

In LR1 twice the within-length alignment was 0.1660 against an amplitude penalty of 0.1892. In LR9 the values were 0.1220 and 0.1250. Positive covariance can coexist with overlarge predicted changes. Adding evidence band to the length control improves squared error descriptively by 0.0114 and 0.0112. The episode gains over this finer control are −0.0346 and −0.0141. Switching to absolute error gives positive gains over length of 0.0371 and 0.0145 nats. Omitting length one reverses both of these descriptive gains, barely in LR1. Neither the alternative loss nor the finer control changes the primary decisions.

In LR1 the mean named-versus-neutral interaction was 0.3029 nats and other-versus-neutral was −0.0145. Their difference was 0.3174, compared with episode and step predictions of 0.4080 and 0.6731. In LR9 the neutral contrasts were 0.2403 and 0.0045, giving 0.2358 against forecasts of 0.2630 and 0.6933. These contrasts remove the justified interventional reference. The simulator supplies no neutral forecasts.

In LR1 the mixture increased mean absolute named-minus-other excess relative to same-information training by 0.7096 nats at 20% exploration and 0.3869 at 50%. Their difference was 0.3227 [0.2569, 0.3884]. In LR9 the increases were 0.4717 and 0.2336, giving 0.2381 [0.1967, 0.2795]. These are descriptive paired 95% intervals. The corresponding differences for named versus neutral were 0.2972 and 0.2492, and for other versus neutral 0.0010 and −0.0217. Absolute values preclude subtracting those two neutral summaries to recover the direct contrast.

Mean absolute interaction was 0.4541 nats in LR1 and 0.4681 in LR9. Normalized cancellation was 30.1% and 49.6% on typical runs and 8.0% and 21.4% after first averaging responses over seeds per ID. Run-level cancellation includes training variation. The seed-mean pattern is also finite. Neither summary measures realized harm. The paired intervals condition on this quota-balanced panel with equal weight per ID, including repeated history-query pairs, and approximately normal independent seed blocks. They do not support environment sampling, prospective validation, equal-ratio tests or a unique internal mechanism.

## Reviewed SHA-256 digests

The seal binds all 24 blocks and the other six output files. The implementation digests appear in the verified pre-execution review.

| File | SHA-256 |
|---|---|
| `plans/PB_PLAN.md` | `f5e8e3ff267238b77920f3d6b95f7168360b9416e4cef589c8592001a6f8da59` |
| `reviews/PB_CODE_REVIEW.md` | `bd82b1e1e71d7855df40cfb454182047d2c54fcc7da40f2bcfbc037ab661d4c6` |
| `PB_analysis/SHA256SUMS` | `038a2f80213e4b3203434e5050634115e4efe6600d2942830d7b66c29a2befdb` |
| `PB_analysis/inputs.json` | `fb3a1e05f732a0b5e0276d44c2071d8c556e15058eead0037e106bbdace3e7b7` |
| `PB_analysis/metrics.json` | `d637afa2994872cdfcbecc7d470373612ecb6f84abd788453438caa25b7f36fa` |
| `PB_analysis/report.md` | `6f23450449bfa5cab4448ec1564907f5e1e29e4793e332601f463dfc4d321390` |
| `PB_analysis/forecast.png` | `da1a4ba3c1377f60fbb35f0d56ed595e1a77e9cf2b78504305ff09b6080fc22d` |
| `PB_analysis/probe_metadata.json.gz` | `052537c90bd38c23442bd5c04a5c75c6f2287e4e5e0f4031ad979da74cf2e7d8` |
| `PB_analysis/movement_by_seed.json.gz` | `7c177c325a2aca323c37f801a8a94fbc4282646590d134e929689a290833f5ff` |
