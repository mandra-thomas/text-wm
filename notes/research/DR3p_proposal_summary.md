# DR3p proposal summary (for the owner's allocation; 2026-12-13)

**Question (addendum 6, item 2).** Do the direction and size of DR3's learned predictive distortion causally change a
planner's errors and regret? DR3's 138 Qwen3-1.7B-Base adapters were trained in five randomly assigned coupling arms,
from strongly anti-informed (rm1) through uncoupled (r0) to strongly informed (rp1), with identical visible behaviour.
DR3p puts them into W8c's value-of-information planner, unchanged. That planner is Bayes-optimal with exact
predictions, so its shortfall against the exact oracle is a true regret.

**Design** ([DR3p_design.md](DR3p_design.md); methodological review [review_DR3p_method_2026-12-13.md](review_DR3p_method_2026-12-13.md), all findings answered).

**Episodes.** Each seed's set is new and is stratified before any model sees it:
- stratum T: 50 episodes where the optimal planner takes at once;
- stratum L: 50 episodes where it looks or checks first.

Regret is re-weighted to the natural share of T (0.055, from 100,000 independent candidates). Every arm comparison is
paired by episode and seed, and every model is compared with and without its task line.

**Measures.**
- The line's shift of the first decision: premature commitments in L, and deferrals in T\*, the decision-bearing part
  of T.
- The exact expected success of each policy, from cached predictions: the same estimand as W8c's measure, about six
  times more precise.
- The line cost: the regret with the task line minus the regret without it.

**Primary family** (confirmatory, Holm over four; both versions):

| Test | What it compares | Predicted |
|---|---|---|
| H1 | rp1 minus r0, premature commitment | positive |
| H2 | rm1 minus r0, deferral (costless in this configuration) | negative |
| H3 | rp1 minus r0, line cost | positive |
| H4 | rm1 minus r0, line cost | no difference |

Every reading carries W8c's attribution rule and W8e's regret condition. The full version adds a dose family (four
slopes over the mild and strong arms) with shape readings: graded, step, saturating or not determined.

**Competence.** DR3's own per-run verdicts are reused unchanged. Seed 1400 is excluded in advance, because its r0 run is
DR3's only failure. Each model's scoring check must reproduce DR3's stored scores at W8's tolerance.

**Versions and cost.** Seeds 1401 to 1416, 50 + 50 episodes, both planners and both lines. The cost uses W8c's scorer,
because the faster packed scorer failed its pre-set agreement tolerance.

| Version | Arms | Models | GPU-h reserved | Answers |
|---|---|---|---|---|
| Minimal | rm1, r0, rp1 | 48 | **2.42** | direction (H1, H2); direction-specific cost at the strong arms (H3, H4) |
| Full | five coupling arms | 80 | **3.92** | the above, plus magnitude: dose slopes and shapes (graded or step) |

A 12-seed variant would cost 1.8 or 2.9 GPU-h, with lower power under small effects.

**Runtime evidence.**
- *Same code path, same model and GPU type.* Two contrast-blind timing smokes ran on an H200: jobs 7721714 and 7721794,
  0.123 GPU-h together. They used r0 only and the neutral line only, and ran no planner.
- *Scorer rate.* W8c's scorer ran at 854 sequences/s in bulk and 780 on the scoring check. The cost uses 700.
- *Adapter swap.* 0.52 s.
- *No hidden closed-loop slowdown.* Every query any policy can issue is pre-scored in one bulk call per model and line,
  and a test proves that the closed loop never calls the model again.
- *Model count.* A model needs 96,000 sequences, about 147 s with overhead.
- *Stop guard.* A seed starts only if all its models fit at the longest measured unit times 1.15.

**Power.** The simulation uses the frozen analysis code, with qualifiers simulated. Its SDs come from W8c's records,
split into between-seed and episode parts, and from the learners' exact per-episode SDs. At 16 × 50 + 50, under the
predicted effects:
- H1, H2 and H3 are each detected with probability 1.00;
- H4 reads "no difference" with probability 0.80;
- predictions are confirmed with probability 0.99, 0.96, 0.98 and 0.80.

If DR3's anti-informed models behave like W8c's symbolic ones, H2 reads "not determined" (deferral not shown) and H4
detects a pessimism cost with probability 0.49. With effects a third of the size, H1 is detected with probability 0.58,
H2 0.80 and H3 0.29.

**Decision gates.**
- *Prepare job* (tests; sets; references; `prep_ok.json`), then *GPU job* with gate part A (version, DR3 metrics hash
  and competence, every adapter's hash, episode-set hashes) and gate part B after the first model (scoring check, exact
  replay, measured rate).
- *CPU analysis*, after the GPU job ends, whatever its exit (afterany).
- A failed gate stops the job without work, and nothing is retried. `--deadline 2026-12-16T12:00`, three queue slots.

**What it cannot show.** Anything beyond B's house, LR1 and W8c's paired configuration. That deferral is costless is a
property of this configuration. Nothing about scale or mechanism.
