# DR3p perturbation check: is the size of rp1's premature commitment robust to scorer-sized changes in the predictions? (post hoc, CPU)

**Status.** Post hoc. Suggested by DR3p's results note (section 12, first bullet; register PC-109, sixth update D.3) and
listed as workstream 7's first deliverable. Not approved as a reading of DR3p: nothing here changes any frozen DR3p
reading, and nothing here is confirmatory. CPU only, on the archived DR3p outputs (read-only:
`text-wm-runs-archive/research_2026-12/DR3p/run_full/`), with DR3p's frozen planner code unchanged (merged into this
branch from `research/DR3p` at bc9a32a). Section 1 (the pre-specification) was committed before any perturbed value was
computed; sections 2 onward were written after.

## 1. Pre-specification (committed before computing)

### 1.1 Why

DR3p's fragility diagnostic found that, with the task line, 92% (0.919, 0.894 to 0.945) of the strongly informed arm's
(rp1's) first decisions under the value-of-information planner lie within a 0.25-nat shift of the best take's predicted
success of switching between taking and gathering. The run is deterministic and all 16 seeds agree in sign, but the
*size* of the premature-commitment share (H1, +0.379 of the episodes where looking first is optimal) and of the line
cost (H3, +2.50 points) may depend on prediction changes of the size a different scorer would make. The scorer's own
check against DR3's stored scores had median and 95th-percentile absolute differences of 0.0 nats and a largest single
difference of 0.250 nats (one bfloat16 step); the float32-head packed scorer differed from W8c's scorer with a 95th
percentile of about 0.16 nats (DR3p timing smoke 2). This check asks how far the primary estimates move under such
changes.

### 1.2 What is recomputed

For each of DR3p's 80 models (five coupling arms by 16 seeds, 1401 to 1416), both lines (aligned task line and neutral),
the value-of-information planner only, on each seed's frozen episode set (50 episodes in stratum T, 50 in L), from the
saved prediction caches, with DR3p's frozen code (`wf.research.dr3p.policy.episode_values`, the exact oracle, the
natural weight 0.05518, the T\* definition): the take-first share in T, T\* and L, and the natural-weighted regret. From
these, per seed: H1 (rp1's take-first shift in L minus r0's), H2 (rm1's shift in T\* minus r0's), H3 (rp1's line cost
minus r0's), H4 (rm1's line cost minus r0's), each read with DR3p's frozen `reading` function (Holm over the four, frozen
margins 0.05, 0.05, 0.8 and 1.0). Also rp1's aligned take-first share in L, on its own.

**Reproduction check (must pass before any perturbed number is used).** Unperturbed, every model's take-first shifts and
line cost and the four primary estimates must equal DR3p's stored values (`DR3p_metrics.json`, `per_model` and
`primary`) to within 1e-9. If they do not, the check stops and this note reports only the failure.

### 1.3 Perturbation schemes

**Scheme A, random scorer-sized noise.** Every cached distribution (goal and non-goal takes, checks and looks) is replaced
by

$$d'_j \propto d_j \, e^{\varepsilon_j}, \qquad \varepsilon_j \sim \mathcal N\!\left(0, \tfrac{\sigma^2}{2}\right) \text{ independently,}$$

so that every binary prediction's logit receives Gaussian noise with standard deviation $\sigma$ (and every pairwise
log-ratio of a look's outcomes the same). Noise is independent across queries, models and the two lines. Three levels:

- σ = 0.082 nats (95th percentile of the absolute logit change 0.16, the float32-head difference). **This level governs
  the summary sentence.**
- σ = 0.128 (95th percentile 0.25, one bfloat16 step at these magnitudes; a pessimistic rounding model).
- σ = 0.25 (stress; 95th percentile about 0.49).

Twenty replicates per level, each a fresh draw for all 80 models, with generator seeds fixed in the script
(`numpy.random.default_rng([20261214, level, replicate, arm, seed, line])`).

**Scheme B, a uniform change in the size of the line's effect on goal takes (descriptive).** With the aligned line only,
every goal-take prediction's logit is shifted by δ in every model (neutral-line predictions unchanged), for
δ ∈ {−0.5, −0.25, −0.125, +0.125, +0.25, +0.5} nats. This is not noise: it asks how steeply the 38% share and the cost
depend on the size of the line's distortion, which DR3p's note (section 10) described as "a steep curve".
**Scheme B′**, the same shifts applied to both lines (a scorer-wide calibration bias on goal takes), is reported beside B.

**Descriptive, unperturbed.** The fragility flag (DR3p's rule: the take-or-gather value margin is smaller than a 0.25-nat
shift of the best take would move it) restricted to rp1's premature commitments (aligned line, stratum L, first action a
take), which DR3p's note says was not computed; and the distribution of the margin in nat-equivalents,
$|m| / \bigl(p(1-p)\bigr)$, for rp1's committing and non-committing L episodes.

### 1.4 Readings (fixed now)

For scheme A at each σ, over the 20 replicates: the replicate mean and the 2.5th to 97.5th percentile range of each
estimate (H1 to H4 and rp1's aligned share in L), and the share of replicates in which each test keeps its frozen
reading.

- **"Size robust at σ"** for H1, H3 or rp1's share if the replicate mean lies within the frozen test margin of the frozen
  estimate (H1 and the share: ±0.05; H3: ±0.8 points) *and* at least 19 of 20 replicates lie within that band.
- **"Direction and reading robust at σ"** if at least 19 of 20 replicates keep the frozen reading ("difference
  (positive)" for H1 and H3; "no difference" or "not determined" as frozen for H4 and H2).
- Otherwise **"size fragile at σ"** (respectively "reading fragile at σ").

The summary sentence uses σ = 0.082. σ = 0.128 and 0.25 are sensitivities and are reported, not read. Scheme B, B′ and
the unperturbed descriptives are descriptive only (no reading); the note may quote the local change of rp1's share and
of H3 per 0.125 nat of δ.

**What this cannot show.** Independent noise is a model of a different scorer, not a rescoring: a real float32 rescoring
would change predictions in correlated ways (between lines and between neighbouring histories), which this check does
not reproduce. Neither scheme says anything about other seeds, recipes or planners. Nothing here is a test of DR3p's
hypotheses; the frozen readings stand whatever this finds.

### 1.5 Cost

About 0.2 s per model and line per evaluation (timed on rp1 seed 1407), so about 32 s per full pass over 80 models;
60 noise passes, 12 shift passes and the reproduction pass take about 40 minutes in one local process.
