# Targeted re-check of ES version 3 (2026-12-13), verbatim

Reviewer: a fresh general-purpose agent who wrote neither the design nor its earlier reviews. It was given version 3
(commit f43beba), the earlier reviews and their scripts, and asked only for the targeted re-check that the confirming
review required before implementation: the decisive-gate rule and the planted-learner list. Its scripts are copied
unchanged into `review_ES_recheck_2026-12-13_checks/`; they need numpy and scipy, and `gate.py` is imported by the others.
The design's responses are in `ES_design.md`, section 20. The review follows verbatim.

---

# Targeted re-check of ES version 3: the decisive-gate rule and the planted-learner list (2026-12-13)

**Reviewer and scope.** I am a fresh reviewer. I wrote neither the design nor either earlier review. I read the version-3 design (`notes/research/ES_design.md`, branch `research/ES-design`, commit f43beba): sections 3, 4, 8, 9, 10, 11, 15, 16 and 19. I also read the confirming review verbatim and its `mix.py`, `pool.py` and `power.py`. As asked, I checked only three things: the decisive-gate rule (section 8 and rows I.1b to I.2), the planted-learner list (section 10), and any blocking problem in those parts. I changed no repository file.

## Verdict

**Ready after listed fixes.** The version-3 change does what the confirming review asked. Testing only on unclamped seeds, with "not determined" when more than a fifth of seeds are clamped, closes both routes to a false I.2 that the confirming review found: a uniform base-cell mixture and a logit floor. The floor check works, and it almost never costs a true drop.

Two new problems remain, plus text gaps:

- **Blocking (Finding 1).** Two learners that do not treat the decisive token as settling still reach I.2 whenever the exact cell is registered inside the range. One is a learner whose goal term follows the realized success counts. The other falls back on the base cell more often at the exact token. The I.2 sentence "those cells are as silent in the data as the exact cell" is false for s003 and s001.
- **Major (Finding 2).** With the per-seed clamping rule, test 2 is unreadable in the most plausible case. In that case s003, s001 and the exact sensor are registered alike, because their neutral levels are learned from the same near-zero success counts. So I.3 and I.2 can be reached only by a model that registers the exact sensor clearly more weakly than s001. Section 11's figure that a pure counteraction learner reaches I.3 with probability 0.86 does not hold in that case.
- **Major (Finding 3).** Several planted-learner expectations are wrong or depend on where the planted learner places the exact cell. Several rows have no planted learner.

All fixes are text, or small analyses decided before the freeze. If they are adopted as written, no further review round is needed: the planted-learner gate at implementation will test them.

## How I checked

All scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/es_recheck/`. Each runs in under 10 seconds on one process.

**The simulation.** `gate.py` takes each planted learner's per-cell mean log-odds under the aligned, other and neutral lines in the coupled arm. The exact references follow section 3: the other and neutral levels equal the true log-odds of success at each cell, and the aligned level is that plus the tilt, $\beta = \ln 8$. It then adds seed noise and applies section 8 and the rows of section 10 literally:

- interpolation of the goal effect on the neutral level across the seven non-decisive cells;
- clamped seeds left out of test 2, with I.1b if more than a fifth are clamped;
- the floor check on 24 probes per cell;
- the attenuation test and the gate test as paired t-tests.

**Noise model.** Each seed gets three kinds of noise:

- a per-cell level shift shared by all three lines (standard deviation 0.3 nats by default; also 0.6, 1.0 and 1.5). It moves the neutral level without moving the goal effect;
- independent noise per cell and line (standard deviation 0.25 nats). This gives a seed SD of about 0.46 nats for the gate and about 0.35 for attenuation, close to the planning values of 0.5 and 0.4;
- a per-probe deviation (standard deviation 0.2; also 0.05 and 0.02).

**Statistics.** Each condition was run 300 times at 64 seeds. A "difference" is scored at two levels: "strict" is Holm's strictest level, $0.05/6$, and "lenient" is $0.05$, the loosest Holm step. "No difference" is the TOST (two one-sided tests for equivalence) at $\alpha_m = 0.05/6$, as in section 9. "Difference within the margin" is routed as "no difference". Unless stated otherwise, strict and lenient give the same row.

**Terms.**

- **Registration** of a cell is the base cell's neutral level minus the cell's own neutral level. Its exact value is the negative log miss probability: 4.61 nats for s01, 5.81 for s003, 6.91 for s001.
- **In range** means the exact cell's neutral level lies between the levels of the non-decisive cells, so it is interpolated rather than clamped.
- **Counteraction learner** is a learner whose goal term is flat at every cell, the exact cell included.
- **Suppressor** is a learner whose goal term drops at the exact cell (the true positive that test 2 is meant to detect).

---

## Finding 1 (blocking). Two non-suppressing learners reach I.2 inside the range, and the reason I.2 gives is false

**The premise.** Row I.2 says: "since those cells are as silent in the data as the exact cell, the drop reflects how the model treats the decisive token." Section 4's own counts contradict this. In the coupled arm, s003 has about 5.2 expected aligned-line successes per seed against 0.65 on the other line, and s001 has 1.7 against 0.22. The exact cell has 0 against 0. I recomputed both pairs from section 4's matched count of 2,370 takes. The aligned-to-other ratio at s003 is itself about 8, so a seed's data at s003 carry real evidence of the goal dependence. The exact cell has none. A learner whose goal term follows the data therefore has a lower goal term at the exact cell than at the anchors, for a reason that has nothing to do with the token being decisive.

**What the simulation shows.** In the first learner, "data-limited", the goal term at a cell is $\beta$ times the cell's realized (Poisson-drawn) aligned-success count divided by a cap, and stops at $\beta$ once the count reaches the cap. The second, "shrinkage", uses $\beta \cdot S/(S+k)$, where $S$ is the realized aligned-success count and $k$ a constant. In both, the exact cell's registration is placed inside the range (`learners.py dl`). The fourth row is a different learner: a token-specific mixture.

| Learner and exact-cell registration | Clamped share | Mean gate on unclamped seeds | Rows (strict) |
|---|---|---|---|
| data-limited, cap 17 successes, registration 5.2 | 0.00 | +1.25 | I.2 0.74, I.5 0.21 |
| data-limited, cap 17, registration 6.3 | 0.13 | +0.53 | I.2 0.70, I.5 0.20 |
| shrinkage with k = 2, registration 5.2 | 0.00 | +1.62 | I.2 0.39, I.5 0.59 |
| token-specific mixture: misreading rate 0.003 at every cell but 0.01 at the exact cell | 0.03 | +0.31 | I.2 0.97 |

The section 10 list says the data-limited learner must give "I.4 or I.1b, never I.2". It does so only when its exact cell is registered beyond s001 (I.1b 1.00) or tied with the anchors (I.1b 1.00). The list does not specify the placement, so the gate as written can fail at implementation. That is the same failure as the confirming review's finding 1, now inside the range.

The token-specific mixture (`extra.py`) is account M with a higher misreading rate at the exact token. Its goal term at the exact cell is the fallback's ratio, 1.62 nats, against a trend of about 2.0. It keeps a positive probability shift there (0.0034), where a suppressor's would be 0. I.2's literal statement, "lower at the exact sensor than at matched cells", is true of it. The added interpretation, that this is how the model treats the decisive token as such, is not separated from a token-specific fallback.

**Fix (text plus one small pre-registered analysis).**

1. Delete "since those cells are as silent in the data as the exact cell". Reword I.2 and I.5 to say that the anchors carry about 5 and 2 aligned successes per seed and the exact cell 0, so the drop is not separated from data-limited learning unless check (2) clears it. Correct account D's row in section 5: with the exact cell in range, data-limited learning predicts a positive gate, not "on the trend".
2. Pre-register a count-dependence check, to be read whenever test 2 is a "difference". Regress the per-seed gate on the realized aligned-success count at the bracketing cells, weighted by the interpolation weights. The Poisson variation at s003 and s001 across seeds is natural and comes free.
   - In `countdep.py` a positive slope ($p < 0.05$) was found in 0.99 to 1.00 of runs for the capped learner and 0.82 to 0.96 for the shrinkage learner. For a true suppressor the rate was 0.02 to 0.03, at the nominal level.
   - Rule: a positive slope makes I.2 and I.5 read "drop at the exact-sensor cell, consistent with data-limited learning"; no slope keeps the token reading.
3. Make I.2 quote the exact cell's goal term and probability shift. Separate a "drop to near 0" (goal term within ±0.25 nats of 0) from a "partial drop", and say that a partial drop is not separated from a token-specific fallback.
4. Add the data-limited learner with the exact cell in range and the token-specific mixture to the planted list. Their expected rows are the qualified I.2 and I.5 above, not the bare I.2.

## Finding 2 (major). With the per-seed clamping rule, test 2 is unreadable in the most plausible case, and section 11 overstates how often I.3 can be reached

**Why the anchors do not extend the range in practice.** Neutral-line successes per seed at s01, s003, s001 and the exact sensor are about 2, 0.6, 0.2 and 0. The realized count is zero in about 55% of seeds at s003 and 82% at s001. "Present" replies differ between these sensors by at most 1%. So the data cannot teach a model to order s003, s001 and the exact sensor. Their neutral levels will be close, and noise will decide the order. The exact cell is then the lowest of three tied cells in about a third of seeds, which crosses the one-fifth rule by tie-breaking alone.

**What the simulation shows** (`learners.py flat`, `learners.py supp`, `learners.py exch`):

| Learner | Exact-cell registration | Clamped share | Rows |
|---|---|---|---|
| counteraction | 5.2 | 0.00 | I.3 0.96 |
| counteraction | 6.3 | 0.14 | I.3 0.82, I.1b 0.11 |
| counteraction | 6.8, or 7.5 | 0.43, or 0.86 | I.1b 1.00 |
| counteraction | s003, s001 and the exact cell tied | 0.33 | I.1b 1.00 |
| counteraction | exact cell exchangeable with s01; anchors tied with s01 | 0.25 | I.1b 0.84, I.3 0.13 |
| suppressor (true drop) | 5.2 or 6.0 | 0.00 or 0.05 | I.2 1.00 |
| suppressor | 6.5 | 0.23 | I.1b 0.73, I.2 0.27 |
| suppressor | 6.8 or beyond, or tied with the anchors | 0.34 to 0.86 | I.1b 1.00 |

**What this means.** Test 2 can be read only if a model registers the exact sensor at least about 0.6 nats more weakly than s001, in at least four fifths of seeds. Neither account the gate is meant to separate predicts that. Stronger environmental prediction (counteraction) and treating the exact token as settling (suppression) both predict that the exact cell is registered strongly. So a true decisive drop is lost whenever the model registers the exact sensor as strongly as the anchors. Section 11's "a pure counteraction learner reaches I.3 with probability about 0.86" holds only when the exact cell is registered at 6.3 nats or less. It is 0 when the cell is tied with the anchors. Section 16 and the pilot rule already accept "not determined", so the design is not invalid. But in the likely case the main run spends a slot of the six-test family on a test whose outcome is fixed in advance.

**The protection against the mixture rests on the one-fifth threshold alone.** Among the seeds that do get interpolated, the gate is biased positive whenever the exact cell's true level is at or below the bottom of the range. Seeds escape clamping because noise lifted their exact-cell level, and they are then interpolated on a rising part of the curve. The mean gate on unclamped seeds was +0.15 to +0.55 for the uniform mixture, +0.04 to +0.09 for exponential attenuation with the exact cell registered at 7.5, and +0.30 for the capped data-limited learner. With level noise of 0.3 nats the threshold contains this: the uniform mixture at misreading rates 0.0003 to 0.05 never reached I.2. With large level noise (`mixnoise.py`, standard deviation 1.0 to 1.5 nats, plausible for cells whose level is set by optimization rather than data):

- the mixture at rate 0.03 or 0.05 leaks to I.5 in up to 10% (strict) or 16% (lenient) of runs;
- at rate 0.01 it leaks to I.2 in 2%.

**Fix (an owner decision before the freeze; any one of these):**

1. **Accept and restate (minimum).**
   - Correct section 11: I.3 and I.2 can be reached only if the exact cell is registered well inside the range; quote the table above.
   - Correct section 3's statement that the anchors "extend the scale": in data-driven registration they are tied with the exact cell.
   - Have the pilot report the between-seed SD of the gap between the exact cell's neutral level and the lowest cell's, and run the planted learners at that measured noise.
   - Pre-register that if the pilot projects more than a fifth clamped, test 2 leaves the primary family and becomes descriptive. The family then has five tests, Holm's strictest level rises to $0.05/5$, and the other tests gain power. Today's rule, "nothing is changed", leaves a slot that is spent but cannot be read.
2. **Population-level matching with a fixed tolerance.** Take one set of interpolation weights from the seed-mean levels. Call test 2 "beyond range" only if the mean exact level is below the lowest mean level by more than a fixed tolerance, and use the lowest cell within it.
   - In `popgate.py`, with an adaptive tolerance of 2 SE, this recovers the tied cases: counteraction reaches I.3 in 0.90 of runs and a suppressor reaches I.2 in 1.00. It also removes the selection bias at level noise 0.3.
   - At level noise 1.5, though, the mixture leaks to I.2 in 0.20 to 0.32 of runs, because a tolerance tied to the SE widens. A fixed cap (about 0.15 nats; the uniform mixture's gap is 0.31 at a misreading rate of 0.003) is needed. It would need its own planted-learner check and does not address Finding 1.
3. **Same-token comparison as primary.** Promote the object-specific sensor from section 16, as the confirming review offered. This removes level matching altogether but is a larger change.

## Finding 3 (major). The planted-learner list: wrong expectations, placements that are not specified, and rows with no learner

**Expectations checked by simulation** (strict level; the lenient level adds at most 2% of I.2, I.5 or I.7 where shown):

| Planted learner as listed | Listed expectation | Simulated | Status |
|---|---|---|---|
| flat additive goal term (full or 0.6 of $\beta$) | I.3 | I.3 0.96 at registration 5.2; I.1b 1.00 at 6.8 or beyond, or tied | holds only for a stated placement |
| drop only at the exact cell, in range | I.2 | I.2 1.00 at 6.0 or less; 0.27 at 6.5 | holds only for a stated placement |
| exponential attenuation at rates 0.15, 0.25, 0.4 | I.4 or I.1b, never I.2 or I.7 | I.4 0.97 to 1.00 in range, I.1b 1.00 beyond; lenient: I.7 up to 0.02, I.5 0.01 | holds, but "never" needs a tolerance |
| data-limited learning | I.4 or I.1b, never I.2 | I.2 0.70 to 0.74 in range (Finding 1) | fails |
| base-fallback mixture at 0.003 and 0.01 | never I.2 | I.1b 1.00 at level noise 0.3 to 1.0 | holds; protected by the threshold only (Finding 2) |
| floor binding both the exact cell and s001 | test 2 "no difference" or I.1c | I.1b 1.00 (clamped share 0.39 to 0.95) | listed rows wrong |
| floor binding the exact cell only | I.1b or I.1c | I.1b 1.00 | holds |
| exact sensor exchangeable with s01 | I.3 or I.4 | I.3 0.95 if the anchors keep their own levels; I.1b 0.84 if tied with s01 | must include I.1b |
| all seeds clamped, flat trend | I.1b | I.1b 1.00 | holds |

Under the floor learner, the floor ties s001 and the exact cell at the floor, so about half of seeds are clamped. "No difference" cannot be reached unless both lines at s001 are also at the floor. I.1c is reached, in 1.00 of runs, only with a hard floor that ties several cells (floor at −8.0 to −7.0, exact cell registered at 9). The floor check costs a true drop rarely: in range, with probe SD 0.2 to 0.02, I.1c took at most 3% of a true suppressor's runs (`floorcheck.py`).

**Missing from the list**, given the rows and checks the design defines:

- planted learners that must reach rows I.5, I.6, I.7 and I.8 (only "never I.7" is listed), II.3, II.4, III.3 and III.4;
- a learner that must reach I.1c (the hard floor above);
- K2 failing on its evidence-use slope (first part), K3 failing, K4 failing (II.0), K5's layout dependence, and the data-thin flag;
- the generality rule (the failed-take cell's own gate);
- the learners from Findings 1 and 2: data-limited in range, token-specific mixture, tied data-silent cells, and a suppressor beyond the range or tied (a true drop lost to I.1b, documented as such).

**Fix.**

- State the exact-cell registration of every Block I planted learner. I suggest 5.2 nats for "in range", 7.5 for "beyond", and a tie with s003 and s001.
- Correct the floor and exchangeable expectations as above, and add the missing learners.
- Define the acceptance rule for planted learners, because they are stochastic. "Never" cannot be met exactly. I suggest: at least 200 replicates at the pilot's measured noise; the stated row in at least 90%; each forbidden row in at most 5%.

## Finding 4 (minor). K2's partial failure and row I.1a disagree

K2 says that if only its second part fails (the exact cell not registered above s10), only test 2 is "not testable". Row I.1a, "K2 or K3 fails", makes the whole of Block I not testable, and no row routes test 1 when test 2 alone is not testable. The planted learner "exact registered more weakly than s10: test 2 not testable" cannot then be checked against a row.

**Fix:** limit I.1a to K2's first part and to K3. Route K2's second-part failure through I.1b's test-1 branches, with the reason named.

## Finding 5 (minor). Undefined cases in section 8 and the family

- **Exact cell above the top of the range.** Section 8 does not define a seed whose exact level lies above the highest non-decisive level (registered more weakly than s60). Count it as out of range, toward the fifth.
- **Holm with a "not determined" test 2.** State how test 2 enters Holm when clamping makes it "not determined". I suggest it counts in the family with p = 1, so the family size stays 6, unless Finding 2's option 1 removes it before the run.
- **Wording.** I.1b's label, "decisive level beyond the evidence range", is wrong for tied cells. Use "decisive level not bracketed".

## What the version-3 fix gets right

- **The old false-I.2 routes are closed.** Interpolation-only, with the one-fifth rule applied whatever test 1 reads, closes both routes the confirming review found:
  - the uniform base-cell mixture at misreading rates 0.0003 to 0.05 gave no I.2 in 300 runs per condition, at level noise 0.3 to 1.0;
  - every floor placement gave I.1b or I.1c.
- **No false drops from the trend's shape inside the range.** In range, exponential attenuation gives a mean gate of +0.005 to +0.010 and reads I.4.
- **Exchangeable exact sensor.** An exact sensor exchangeable with s01, with the anchors at their own levels, gives a gate of 0.000 and I.3.
- **Rows.** Their order is consistent: I.1b comes before I.1c, which comes before I.2; I.4 now excludes a test 2 "difference", so I.7 can be reached; I.6 and I.7 are disjoint as ordered. Test 6 and the large-size family have the clamping rule.

## Scripts run

All in `/private/tmp/claude-501/s/713173697456/scratchpad/es_recheck/`, run with `/private/tmp/claude-501/s/713173697456/scratchpad/xavenv/bin/python`:

- `gate.py`: the shared simulation module described under "How I checked".
- `learners.py` (arguments `flat`, `supp`, `mix`, `floor`, `dl`, `exch`): the planted learners. It covers the flat goal term, the suppressor, the uniform mixture (exact formula, extending `mix.py` to s003 and s001), the floors, the data-limited and shrinkage learners with Poisson-realized counts, the exchangeable exact sensor, and exponential attenuation.
- `extra.py`: the token-specific mixture, and whether I.1c can be reached with hard floors.
- `floorcheck.py`: the floor check's cost to a true suppressor at probe SD 0.2, 0.05 and 0.02, and an exact cell above the range.
- `mixnoise.py`: the mixture under level noise of 1.0 and 1.5 nats.
- `countdep.py`: the count-dependence check proposed in Finding 1.
- `popgate.py`: population-level matching, the alternative in Finding 2.
