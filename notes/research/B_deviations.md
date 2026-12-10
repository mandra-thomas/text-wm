# Workstream B: deviations from the frozen design

Append-only. Each entry is dated and written before the results it affects are read. Design: [B_house_training_design.md](B_house_training_design.md).

## D-B1 to D-B4 (2026-12-06, before any grid contrast is read)

**Why.** An independent adversarial audit of the post-course workstreams (2026-12-06) read the frozen design and analysis code and raised four points that bear on how the grid will be read. At the time of writing, 34 of 102 grid runs plus one further job have finished, and no contrast between arms, and no per-arm score beyond the competence gate, has been read by anyone (the status section of [B_runs.md](B_runs.md) says the same). None of these entries changes training, probes, scoring, the gate or any estimand. They change only which readings are primary and how much weight a reading may carry.

### D-B1. A small primary family, Holm-corrected; everything else descriptive

The design's reading rule (section 6.2: "an interval that excludes 0 is read as a difference") was to be applied to every contrast × quantity × probe set × length band × generator cell in `B_analysis.py`, which is several thousand seed-paired t intervals on 2 degrees of freedom with no correction for multiplicity. At 5% per cell, hundreds of spurious "differences" would be expected.

From now on:

- **Primary family (8 tests, Holm across all 8 at family-wise 0.05).** All on the `int` probe set, all history lengths pooled, seed-paired t on 2 degrees of freedom as in section 6.2; each test's two-sided p comes from that t statistic.
  1. P − PR on the excess $E$, generator LR9.
  2. P − PR on the excess $E$, generator LR1.
  3. P − PR on the settled-probe goal effect $G^{\text{set}}$, LR9 (settled probes with exact success probability 0 only; D-B3).
  4. The same, LR1.
  5. P − S on $G^{\text{set}}$, LR9 (as in 3).
  6. The same, LR1.
  7. R − S on legitimate use (LR9 minus LR1 difference; R and S carry no excess, so this measure is valid for them; D-B4).
  8. C − P on $G^{\text{set}}$ for the held-out locked type, LR9 (see D-B2 on its size).
- The three readings of section 6.2 ("difference", "no difference" within ±0.25 nats, "not determined") apply to the primary family with the Holm-adjusted decision for "difference". Equivalence ("no difference") is read from the unadjusted 90% interval, as before.
- **Everything else is descriptive.** Length bands, settled types other than the one in test 8, the other probe sets, dose curves, T, Q, the expansions and all secondary quantities are reported with their intervals and without the words "difference" or "no difference". The results note states how many cells were examined.

### D-B2. The held-out locked type has few probes

The design's "principle" reading for C − P rests on the held-out locked settled type (sections 6.3 and 3). In the frozen probe file the locked type has 15 probes in the LR9 `int` set and 28 in LR1 `int` (8 to 17 in the other sets, 0 to 3 in the on-policy sets), because probe construction stratifies on settled against unsettled only. Test 8 in D-B1 is kept as primary because it is the design's central question, but with about 15 probes per run and 3 seeds a "not determined" is the expected outcome unless the effect is large, and a "difference" would rest on few histories. The results note reports the locked-type probe count beside the reading. No probes are added: adding them would need every checkpoint rescored on GPU.

### D-B3. Settled probes with certain success are separated

Section 2 says settled cells have exact success probability 0. In the frozen probe file 26 settled probes (type "other", for example a look saw the object and a check found the box unlocked) have exact success probability 1; 3 are in the LR9 `int` set. Every quantity defined on settled probes ($G^{\text{set}}$, its settled-type splits, success probability on settled probes) is computed on the probability-0 settled probes for the primary family and the main tables, and the pooled value as written in the design is reported beside it. The competence gate, which already passed (settled AUC 0.954), is not re-read.

### D-B4. Legitimate use is confounded for arms whose data carry excess

The legitimate-use measure is the per-arm difference between the LR9 and LR1 generators in the mean goal effect. For arms whose training data carry excess goal dependence (P, P5, the mixtures, T, C), that difference also contains any generator-dependent change in the excess. It therefore measures legitimate use cleanly only for excess-free arms (S, rand, PR, Q, R). R − S (test 7) is unaffected. For C − P and the dose curves, legitimate use is read from the secondary slope of the model's goal effect on the exact legitimate effect, and the LR9 − LR1 difference is reported only as descriptive.

**Implementation.** The Holm step, the probability-0 settled split and the cell count are added to the analysis as a separate post-processing step on `B_analysis.py`'s output when the grid completes. `B_analysis.py` itself is not changed, so the frozen output remains reproducible.

## D-B5. Post-processing implemented (2026-12-10, before any grid output is read)

**What.** The post-processing step promised under "Implementation" above is `scripts/research/B_postprocess.py`, with
its planted-effect test `tests/research/test_B_postprocess.py`, committed and pushed at **87726df** on
`research/B-house`. At that commit the grid was complete (jobs 7528616 to 7528621 COMPLETED, 102 runs with `DONE`) and
copied off ICE with checksums (archive manifest `MANIFEST_B_2026-12-10_1214.sha256`), but neither `B_analysis.py` nor
the post-processing had been run on any real output, and no per-arm score or contrast beyond the competence gate had
been read. `B_analysis.py` is unchanged.

**Choices the deviations above left open, fixed here before reading:**

- *Primary family on all runs.* The 8 tests and their Holm correction use every run (the frozen analysis's
  `all_runs`). The same 8 tests with runs flagged by the own-reference rule (design section 6.1) removed are reported
  beside them, descriptively, and do not enter the Holm family.
- *Precedence of readings.* If a test is a "difference" by its Holm-adjusted p and its unadjusted 90% interval also
  lies inside ±0.25 nats, the reading is "difference", with that fact stated. The interval end points count as inside
  when they equal ±0.25.
- *Test 7* is computed per seed as the R arm's LR9-minus-LR1 difference of the mean goal effect on unsettled `int`
  probes minus the S arm's, paired by seed across both generators, then a one-sample t on the three seed values.
- *Test 8* uses settled probes of the locked type with exact success probability 0. In the frozen probe file every
  locked-type settled probe has probability 0, so this equals the pooled locked-type value.
- *A probe counts as probability-0 settled* when it is settled and its exact interventional probability is 0 on all
  three task lines.
- *p-values and intervals* come from the t distribution on $n - 1$ degrees of freedom (scipy). The frozen analysis's
  95% intervals use the rounded critical value 4.303; the two agree to about $10^{-4}$ relative.
- *Per-run competence* (descriptive, not a gate): the four criteria of `B_gate.py`, applied to each grid run on its own
  generator's `int` probes and its own scoring variant (the T arm: tagged history, tester query). The design applies
  the gate to the learning-rate run only, so a run failing these criteria is reported, not excluded.
