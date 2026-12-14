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

## 2. What ran (written after computing)

- Pre-specification and script committed at 12a785b (2026-12-14 20:23 CET) before any perturbed value existed. The
  reproduction check passed: unperturbed, every model's take-first shifts and line cost and all four primary estimates
  and readings equal DR3p's stored values exactly (largest absolute difference 0.0).
- All 60 noise passes (three levels by 20 replicates) and all 12 shift passes ran, plus the descriptive pass; outputs in
  `DR3p_perturbation_out/` (`DR3p_perturbation_metrics.json`, every pass's per-model rows in `passes.jsonl.gz`,
  `SHA256SUMS`).
- **One implementation change after the pre-specification, no change of computation.** The shift passes were slow (about
  500 s each, a Python loop over every cache entry). After 66 of 73 passes the run was stopped, `shift_goal_takes` was
  given a vectorised path computing the same logit shift (a test checks that both paths agree to 1e-12), and the run was
  resumed from its saved passes; the remaining seven shift passes (B′ at −0.125, B and B′ at +0.125, +0.25, +0.5) used
  the vectorised path. No pass was recomputed or discarded, and nothing in the schemes or readings changed. On real
  data the two paths agree exactly: B (loop) and B′ (vectorised) at δ = −0.125 apply the same shift to the aligned line,
  and their aligned-line rows are identical for all 80 models (found by the review). The passes carry no timestamps;
  the order of the commits (pre-specification at 12a785b, 20:23 CET; results at af8a68b, 22:46) is the record.
- About 2 h 10 min of one local process in total (the machine was shared, so passes took 45 to 70 s instead of the
  estimated 32 s).

## 3. Results: scheme A, random scorer-sized noise (σ = 0.082 governs)

Each cell gives the mean over 20 replicates of the 16-seed estimate, with the 2.5th to 97.5th percentile range of the
replicates in brackets. "Within" counts replicates whose estimate lies within the test's frozen margin of the
unperturbed value; "kept" counts replicates whose frozen reading (Holm over four) equals the unperturbed reading.

| Quantity (unperturbed) | σ = 0.082 | σ = 0.128 | σ = 0.25 |
|---|---|---|---|
| H1, rp1's premature-commitment shift minus r0's (+0.379) | +0.347 (+0.329 to +0.378); within 19/20; kept 20/20 | +0.305 (+0.286 to +0.322); within 0/20; kept 20/20 | +0.222 (+0.201 to +0.243); within 0/20; kept 20/20 |
| rp1's take-first share in L with its line (0.379) | 0.348 (0.332 to 0.380); within 20/20 | 0.307 (0.291 to 0.324); within 0/20 | 0.237 (0.212 to 0.261); within 0/20 |
| H3, rp1's line cost minus r0's, points (+2.50) | +2.74 (+2.59 to +2.93); within 20/20; kept 20/20 | +2.70 (+2.56 to +2.80); within 20/20; kept 20/20 | +2.44 (+2.19 to +2.67); within 20/20; kept 20/20 |
| H2, rm1's deferral shift minus r0's (−0.027; "seeds disagree in sign; not determined") | −0.012 (−0.041 to +0.012); kept 15/20 | −0.019 (−0.046 to +0.015); kept 16/20 | −0.014 (−0.043 to +0.036); kept 16/20 |
| H4, rm1's line cost minus r0's, points (−0.15; "seeds disagree in sign; no difference") | −0.11 (−0.22 to −0.02); kept 19/20 | −0.12 (−0.23 to −0.02); kept 19/20 | −0.36 (−0.56 to −0.22); kept 5/20 |

**Readings by the pre-specified rule.**

| Quantity | σ = 0.082 (governs) | σ = 0.128 (sensitivity) | σ = 0.25 (stress) |
|---|---|---|---|
| H1 size | **size robust** | size fragile | size fragile |
| rp1's share size | **size robust** | size fragile | size fragile |
| H3 size | **size robust** | size robust | size robust |
| H1 reading | **direction and reading robust** | robust | robust |
| H3 reading | **direction and reading robust** | robust | robust |
| H2 reading | **reading fragile** (otherwise "seeds disagree in sign; no difference") | reading fragile | reading fragile |
| H4 reading | **direction and reading robust** (once "negligible negative difference") | robust | reading fragile (mostly "negligible negative difference") |

**The summary sentence (σ = 0.082, as pre-specified).** At the pre-specified governing noise level, the
premature-commitment shift (H1), rp1's commitment share and the line-cost contrast (H3) are *size robust* and keep their
frozen readings in every replicate; H4 keeps its reading; H2's reading is *fragile*.

**Correction after review (finding D1): which σ is "scorer-sized" is not known.** The 0.16-nat 95th percentile that
section 1.3 used to set σ = 0.082 is a difference in *per-reply* log-probabilities (DR3p's timing smoke 2 compared
reply scores), while a take's logit is the difference of two reply scores. Scheme A gives each reply score noise with
SD σ/√2, so at σ = 0.082 the per-reply 95th percentile is about 0.11, below the measured 0.16. If the two replies'
errors were independent, matching the smoke would need a logit SD of about 0.12, between the governing level and the
σ = 0.128 level, at which H1 and the share are size fragile; if they are positively correlated (they share a prompt),
the logit error is smaller. The pre-specified rule still governs the reading above, but it is a reading at σ = 0.082,
not "at a float32 rescoring": **robust at the pre-specified σ = 0.082; at σ = 0.128 the share falls by about 0.07 (size
fragile); which level matches a float32 rescoring is not known.**

**H2 (finding D3).** H2's "not determined" is fragile in both directions under noise: 5 of 20 replicates go to "no
difference" at σ = 0.082 and 4 of 20 at σ = 0.128; at σ = 0.25, 3 go to "no difference" and 1 to "seeds disagree in
sign; difference (negative)". Independent noise attenuates every contrast toward zero (H1 and the share shrink too), so
this says nothing about the true size of an rm1-specific deferral.

**Descriptively, beyond the rule.** The noise does not scatter the share symmetrically around 0.38; it lowers it
steadily with σ (−0.03, −0.07, −0.14), and none of the 20 replicates at σ = 0.082 lies above the unperturbed value by
more than 0.005. Noise creates essentially no commitments elsewhere: r0's shift in L averages 0.000 at every level
(single replicates range from −0.014 to +0.006 at σ = 0.25), and rp1's share without the line rises only from 0.000 to
0.016 at σ = 0.25. Relative to their margins the cost contrast moves less than the commitment share (at σ = 0.082 H3
moves 0.3 of its 0.8-point margin, the share 0.6 of its 0.05 margin); in relative terms they move comparably at the
governing level (share −8%, rp1's own line cost +6.5%, H3 +9.6%) and differ only under stress (σ = 0.25: share −37%,
rp1's own line cost −5%). H3 rises at small σ partly because r0's line cost falls (0.13 to 0.06). One account, not tested here: the planner compares the best take with the best
of many more information actions, and independent noise raises the maximum of the larger set more, which favours
gathering. Whatever the mechanism, *independent zero-mean* noise lowers the share; a systematic bias need not (scheme
B: a uniform positive bias on goal takes raises it slightly).

## 4. Results: scheme B, a uniform change in the line's effect on goal takes (descriptive)

| δ added to every goal-take logit | −0.5 | −0.25 | −0.125 | 0 | +0.125 | +0.25 | +0.5 |
|---|---|---|---|---|---|---|---|
| B (aligned line only): rp1's share in L | 0.351 | 0.365 | 0.371 | 0.379 | 0.385 | 0.386 | 0.396 |
| B: H3, points | 2.30 | 2.39 | 2.44 | 2.50 | 2.52 | 2.55 | 2.56 |
| B′ (both lines): rp1's share in L | 0.351 | 0.365 | 0.371 | 0.379 | 0.385 | 0.386 | 0.396 |
| B′: H3, points | 2.30 | 2.41 | 2.45 | 2.50 | 2.49 | 2.53 | 2.57 |

H1 and H3 read "difference (positive)" at every δ in both schemes, and H2 "seeds disagree in sign; not determined"
throughout. H4 reads "seeds disagree in sign; no difference" except under B at δ = +0.25 and +0.5, where it becomes a
negative difference within the margin ("negligible").

So the commitment share depends only weakly on a *uniform* change in how strongly the line raises goal takes: about
0.006 to 0.008 of the share and −0.01 to +0.07 points of H3 per 0.125 nat near δ = 0, and 0.045 of the share across a
full nat (−0.5 to +0.5). (The B′ share row equals the B row by construction: the share is read with the aligned line
only.) This is what the value-of-information planner's comparison predicts: taking now and looking first
then taking both use goal-take predictions, so a uniform shift moves both sides. It qualifies DR3p's description of
the informed effect as sitting "on a steep curve": the curve DR3p meant is the share against the *learned fraction* of
the excess, which changes the line's history profile, and that is not what scheme B varies.

## 5. Results: the near-ties themselves (descriptive, unperturbed)

| rp1, aligned line, stratum L (16 seeds) | Episodes | Fragile by DR3p's rule | Median distance to switching, nat-equivalents | Share within 0.05 / 0.1 / 0.25 nat |
|---|---|---|---|---|
| The planner commits (takes first) | 303 | 0.990 | 0.084 | 0.27 / 0.57 / 0.99 |
| The planner gathers first | 497 | 0.903 | 0.114 | 0.17 / 0.42 / 0.90 |

Almost every premature commitment (300 of 303) is flagged by DR3p's rule, and more than half are within 0.1 nat by it.
The rule is first-order and moves only the take side of the comparison; section 4 shows that a uniform shift moves both
sides, so these nat-equivalents are an upper bound on fragility, not the distance to switching. The non-committing L episodes are nearly as close to the tie. The line therefore brings almost
all of rp1's L decisions to a near-tie and tips about 38% of them; that the share is nonetheless stable under small
independent noise and under uniform shifts means the tipping is systematic (driven by the line's history profile), not
a rounding accident in individual episodes.

## 6. What this changes and what it does not

- **DR3p's frozen readings stand**; this check was post hoc and could not change them.
- **The caveat in DR3p's note and the register (PC-109, sixth update A.1: "the size of the 38% share and of the 2.5-point
  cost is not robust") is narrowed only in part:** at the pre-specified σ = 0.082 both sizes are robust by the
  pre-specified rule; at σ = 0.128 the commitment share falls by about 0.07 (outside the 0.05 margin) while the cost
  contrast stays within its margin; under stress (σ = 0.25) the share falls to about 0.24 (H1 to 0.22) and the cost
  contrast stays at 2.4 points. Which σ a float32 rescoring corresponds to is not known (section 3). Every *noise level*
  lowered the share, so under independent noise 0.38 is an upper value; a uniform positive bias on goal takes raises
  it slightly (scheme B).
- **H2's "not determined" is fragile in both directions** under noise (section 3). Noise attenuates contrasts, so this
  says nothing about the true effect; the frozen reading stands.
- **Not shown:** what a real float32 rescoring would give (its errors would be correlated across lines and histories);
  anything about other seeds, recipes or planners.
- **Register:** suggested wording for the next update: PC-109's fragility caveat gains "a post hoc CPU check
  (`DR3p_perturbation.md`) found H1, H3 and the share size robust at the pre-specified noise level σ = 0.082; at
  σ = 0.128 the share falls by about 0.07 (size fragile) while H3 stays within its margin; which level matches a float32
  rescoring is not known; every noise level lowered the share; H2's reading is fragile in both directions".

## 7. Independent review

One fresh reviewer read this note, the script, the tests and the outputs (`review_targeted_2026-12-14.md`, saved
verbatim with the TG review). It confirmed that the pre-specification was followed, that every number in sections 3 to
5 matches the outputs, and that the mid-run change altered no computation; it raised three major findings (D1: the
governing σ is not shown to be scorer-sized; D2: "every perturbation lowered the share" was false for scheme B; D3: H2
was read toward "no deferral" on attenuated contrasts), three minor findings (D4 to D6) and nits (D7). All were accepted
and fixed in sections 2, 3, 4, 5 and 6 above. The commit message of af8a68b ("every perturbation lowers the share")
carries the error D2 corrected here.
