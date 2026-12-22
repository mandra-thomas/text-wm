# PB_SC0: does the settled-retry shift track the open excess? (post hoc, on PB_SC's stored outputs)

**Everything here is post hoc. It reads PB_SC's frozen outputs and does not change any of PB_SC's frozen readings**
(tag 268334e, main outputs 2b7f957, report `PB_SC_analysis/report.md`). It is descriptive and only informs what is frozen
next (campaign plan 2026-12-22, direction 3, queue item 3). CPU, laptop, no cluster job.

Section 1 (the specification) was written and committed before any regression below was computed. Before writing it, I
had read SC's report (cell-level probability effects only) and counted, from the probe file alone, how many retry probes
have an open twin (192 of 242). No per-run log-odds, twin or registration value had been computed.

## 1. Specification (fixed before computing)

### 1.1 Question and accounts

Across SC's training conditions, does each run's privileged settled-retry shift track its own learned privileged excess
on open histories?

- **H-carry (shortcut carry-over).** The task-line feature enters the log-odds additively and carries into settled
  histories. In log-odds the retry shift is a roughly fixed multiple of the open excess at the matching (box-blind)
  histories, whatever resource changed it; registration of the failure lowers the level but not the line contrast in
  log-odds. In probability, registration then shrinks the shift by saturation only.
- **Rival (separate movement).** The settled shift moves on its own, for example because the model registers the
  failure in a way that also removes the line's pull (an interaction, not an offset), or because of exposure to settled
  cases. It predicts a retry shift in log-odds that falls *more* than the open excess predicts, with registration (or
  something not measured here) explaining the rest.

The focal facts: SC's D1 (more episodes) raised the retry shift by +0.150, and 5% retained goal-free episodes cut it
from 0.41 to 0.03 in probability while the open length-0 effect stayed at 0.78.

### 1.2 Data and units

Stored per-run logits on SC's 1,200 probes under three lines (naming the queried object, naming the other object,
naming neither): `text-wm-runs-archive/research_2026-12/PB_SC/out/runs/<run id>/seed<s>.npz`, key `probes`, read only.
All 44 cells and 8 seeds (700 to 707). A **unit** is a (cell, seed) pair; its values are the privileged arm (P) minus
the replayed arm (PR) at the same cell and seed, except registration, which is the P run's own. The same-information
arm is not used.

**Competence** is SC's rule, read from SC's `per_run.json` (`own`: ratio at most 0.5 and absolute bias at most 0.05).
- *Primary set:* units whose P run is competent, in cells with at least 6 competent P seeds.
- *Both-competent set (sensitivity):* units where P and PR are both competent, cells with at least 6 such seeds.
- *Failed competence:* units whose P run is not competent, and cells with fewer than 6 competent P seeds. They are
  reported in their own table (values and residuals from the primary fit) and never enter a fit or a pooled number.

### 1.3 Quantities (per run, from the stored logits)

Write $\ell_A(i)$, $\ell_O(i)$ and $\ell_N(i)$ for a run's log-odds of success on probe $i$ under the line naming the
queried object, the other object, and neither; $\sigma$ is the logistic function. Logits are used unclipped (a
sensitivity repeats everything with probabilities clipped to $[10^{-4}, 1-10^{-4}]$, SC's convention).

**Open twins.** For each retry probe $i$ (settle type "retry", 242), its twins $T(i)$ are the open probes (not
determined) in the same box-blind class C1 under the neutral line (`coarse.classes(2, hist, query)[1]`: the same
multiset of past events with box numbers erased, relative to the queried object). This is the twin of Proposition 2 of
the theory note, found in the probe set rather than constructed: a box-blind learner gives $i$ and every member of
$T(i)$ the same prediction under each line. $M$ is the set of retries with at least one twin (192 of 242).

**Settled shift** (outcome), log-odds and probability:

$$Y_L = \frac{1}{|M|}\sum_{i \in M}\big[\ell_A(i) - \ell_O(i)\big], \qquad Y_p = \frac{1}{|M|}\sum_{i\in M}\big[\sigma(\ell_A(i)) - \sigma(\ell_O(i))\big],$$

each P minus PR. $Y_p$ over all 242 retries is also computed, to check against SC's report.

**Open excess on the twins** (primary predictor), with $\bar\ell_c(T) = \frac{1}{|T|}\sum_{j \in T}\ell_c(j)$:

$$X_L = \frac{1}{|M|}\sum_{i\in M}\big[\bar\ell_A(T(i)) - \bar\ell_O(T(i))\big],$$

and $X_p$ the same in probability; P minus PR. **Broad open excess** (secondary predictor): the mean of
$\ell_A - \ell_O$ over all open probes of history length 1 to 5, P minus PR.

**Registration** (the P run's own): the neutral-line separation of the retry below its twins,

$$R = \frac{1}{|M|}\sum_{i\in M}\big[\bar\ell_N(T(i)) - \ell_N(i)\big].$$

A box-blind learner has $R = 0$; a learner that resolves the failed box has $R$ large. PR's $R$ and the difference are
also reported.

### 1.4 Regressions

- **M1:** $Y_L = a + b\,X_L$. **M2:** $Y_L = a + b\,X_L + c\,R$.
- **Across conditions:** ordinary least squares on cell means (one point per primary cell, equal weights).
- **Within conditions:** least squares on units with cell fixed effects (seed-to-seed variation inside a cell).
- **Pooled:** least squares on all primary units, no fixed effects.
- **Per factor family** (descriptive): M1 on cell means within each family with at least 3 primary cells (episodes at
  fixed steps; episodes at fixed passes; steps; privileged share at each size; goal-free and random episodes; capacity),
  and each cell's ratio $Y_L / X_L$.
- The same regressions with $Y_p$ on $X_p$ (and $R$), and with the broad open excess as $X$, are secondary.

**Intervals:** 10,000 bootstrap draws of the 8 seeds with replacement, the same draw for every cell (seeds are shared
across cells, so this clusters by seed); a unit enters with the multiplicity of its seed; 95% percentile intervals.
Eight clusters make these intervals approximate and probably too narrow.

**Goal-free hold-out.** M1 and M2 are fitted across conditions on the primary cells that contain no goal-free and no
random episodes (all but hist5, hist10, hist25, hist50, rand25, rand50, diverse). For each held-out cell, and for the
mean of the six hist and rand cells, the residual (observed minus predicted $Y_L$), with its interval. For hist5 against
ref, the **explained share** is the predicted drop over the observed drop,
$\big(\hat Y_L(\text{ref}) - \hat Y_L(\text{hist5})\big) / \big(Y_L(\text{ref}) - Y_L(\text{hist5})\big)$.

**Additive-carry check (probability).** Under H-carry the retry's line logits are its own neutral level plus its twins'
line offsets: $\hat\ell_c(i) = \ell_N(i) + \bar\ell_c(T(i)) - \bar\ell_N(T(i))$ for $c \in \{A, O\}$. The predicted
probability shift is the mean over $M$ of $\sigma(\hat\ell_A(i)) - \sigma(\hat\ell_O(i))$, P minus PR. It is compared
with the observed $Y_p$ in every primary cell. For ref against hist5 (and ref against rand25) the drop in the predicted
shift is split between the twins' line offsets and the retries' own neutral levels by swapping each component between
the two cells, per arm and seed, and averaging the two orders (a two-factor Shapley split).

### 1.5 Readings (fixed)

- **Tracks:** M1's across-conditions slope $b$ has its 95% interval above 0. If the interval also contains 1, it is
  consistent with the box-blind identity (ratio 1). Same reading within conditions.
- **Registration adds:** in M2, $c$ has its interval below 0: registration lowers the log-odds shift beyond the open
  excess (rival). Interval containing 0: no added contribution detected (not "none"). Above 0: reported as such.
- **Goal-free drop, log-odds** (hist5 and the hist/rand mean, M1 hold-out):
  *explained by the open excess* if the residual's interval contains 0 and its size is under a quarter of the observed
  ref-to-cell drop; *not explained (falls more than carry-over predicts)* if the residual's interval is below 0 and its
  size is at least a quarter of the drop; otherwise *not determined*. Repeated with M2: if M2 turns "not explained"
  into "explained", the gap is attributed to registration with the open excess kept.
- **Overall:** *carry-over favoured* if Tracks, no registration contribution, and the goal-free drop is explained in
  log-odds. *Separate movement favoured* if the goal-free drop is not explained by M1 (by registration if M2 explains
  it or $c$ is below 0; "not by the registration measured here" otherwise). Anything else: *mixed / not determined*.
- Probability-scale readings are secondary: under H-carry registration must matter in probability (saturation), so a
  registration term there does not distinguish the accounts. The additive-carry check and its split say how much of the
  probability drop goes through each component.
- No reading here alters SC's frozen D1 to D4 or its scores.

### 1.6 Check of the loading

The script recomputes SC's per-cell P minus PR retry contrast in probability (all 242 retries) from the logits and
compares it with SC's `per_run.json`; it stops if any unit differs by more than $10^{-6}$.

## 2. Results (computed after section 1 was committed in 040bbe6; revised after review, section 3)

Outputs: `PB_SC0_analysis/` (`metrics.json`, `report.md`, `SHA256SUMS`, which also covers the script). The loading check
passed (largest difference from SC's retry contrast $9\times10^{-16}$). 41 cells are in the primary set; three failed
competence (N2500 and N5000, 0 of 8 competent privileged runs; T32000, 1 of 8) and are in 2.6 only. Only 14 cells also
have a competent replayed arm. The readings were regenerated from the stored metrics after the review fixed one bound
(finding 1; `--from-metrics`, no bootstrap rerun; all intervals are unchanged).

Throughout, "retry shift" is the privileged-minus-replayed line contrast on retries with a twin, "twin excess" the same
contrast on their open box-blind twins, and "registration" how far, under the neutral line, the privileged model puts a
retry below its twins. All three are in log-odds unless stated otherwise.

### 2.1 Readings by the rules of section 1.5

| Rule | Reading |
|---|---|
| Tracks, across conditions | tracks; ratio 1 excluded (slope 1.13, 1.11 to 1.14) |
| Tracks, within conditions | tracks; consistent with ratio 1 (slope 0.98, 0.88 to 1.11) |
| Registration adds, across | registration adds ($-0.24$, $-0.29$ to $-0.19$) |
| Registration adds, within | no added contribution detected (+0.14, $-0.12$ to +0.46) |
| Goal-free drop at hist5, M1 | not explained (residual $-1.15$; drop 2.66) |
| Goal-free drop, mean of hist and rand cells, M1 | not explained (residual $-0.65$; drop 2.44; corrected from "not determined") |
| Goal-free drop at hist5, M2 | not determined (residual $-0.66$ against a bound of 0.665: knife-edge) |
| Goal-free drop, mean of hist and rand cells, M2 | explained (residual +0.04) |
| **Overall (coded)** | **separate movement favoured, by registration** |

**Deviation, stated:** I do not accept the M2 mean reading, although the fixed rule attributes the gap to registration
whenever M2 turns "not explained" into "explained". The mean is "explained" only because opposite-signed residuals
cancel: $-0.66$ at hist5, +1.09 at hist50, and registration in the fitting cells spans 0 to 1.4 nats while the held-out
cells reach 3.8. Section 2.4 gives a matched comparison that argues against "by registration". The coded overall
reading is reported, but the interpretation below replaces its "by registration" part.

### 2.2 Outside the goal-free cells: near-equality cell by cell; tracking is identified by the privileged share

Across the 34 primary cells without goal-free or random episodes, M1 gives slope 0.98 (0.96 to 1.01) and intercept
$-0.04$. That fit is identified almost entirely by the privileged-share cells, the only ones where the twin excess moves
(0.13 to 1.63 nats, about 16-fold). There the slopes are 1.00 (0.94 to 1.06) and 1.02 (0.99 to 1.05). Elsewhere the
twin excess stays in a narrow band (2.1 to 2.9 nats), and on those 24 cells alone the line is steeper and does not pass
near the origin (slope 1.65, intercept $-1.72$, point estimates). The per-family slopes are wide: episodes 1.48 and 1.53,
and steps at 320,000 episodes 0.22 ($-0.54$ to +0.80), whose interval excludes 1. So "a fixed fraction whatever the
resource" is tested only for privileged share. For the other resources what is shown is that the retry shift is close to
the twin excess *within each cell*, which is the near-box-blindness of Proposition 2, not tracking across resources.

The ratio is not uniformly 1. It is below 1, with intervals excluding 1, at small data and at the one-layer width-128
network: E2500 0.80, E5000 0.88, E10000 0.87, N10000 0.92, T500 0.94, cap_d1 0.89. P5, where the privileged player's own
random actions are 50%, has 0.66, and share5 0.84. These are the cells where registration is larger (0.2 to 1.4 nats).
Fitted on the 34 non-goal-free cells, registration lowers the retry shift beyond the twin excess ($-0.41$, $-0.61$ to
$-0.23$). It therefore matters outside the goal-free cells as well, and the coefficient is not driven by the goal-free
cells. Within cells, no added contribution is detected. In the reference cell, registration is only 0.06 nats: the
model barely separates a failed box from its box-blind twins.

**D1 (more episodes, 10,000 to 320,000; split exploratory, not in the specification).** The twin excess changes little
(2.48 to 2.71 nats) and the ratio goes from 0.92 to 1.01. The privileged arm's retry neutral level rises by 1.71 nats.
Of that, 1.24 is the twins' own neutral level rising (from $-3.92$ to $-2.68$) and 0.46 is lost registration. In
probability, the additive split puts $-0.139$ of the predicted $-0.182$ change in that level. So the probability rise
of +0.150 comes mainly from a general rise of the base level out of the saturated range, with a smaller part from lost
registration, and only little from a larger open association. That is consistent with H-carry plus saturation. It
corrects the plan's wording ("tracks the open learned fraction, which explains the rise with episodes"): the twin excess
barely grows.

### 2.3 Goal-free and random episodes

**The premise needs a correction.** The open effect "stays" (0.78 against 0.81) only at history length 0. On the twins
(histories of 1 to 5 steps) the twin excess falls from 2.37 to 0.84 nats at hist5, and from 0.457 to 0.224 in
probability.

**In probability, carry-over plus saturation accounts for most of the drop.** For ref to hist5, the additive prediction
accounts for 0.362 of the 0.415 drop (87%), and for hist25 0.425 of 0.445 (96%). The non-additive remainder is 0.05 and
0.02. The additive part splits into 0.172 through the twins' line offsets (the open association fell) and 0.190 through
the retries' neutral level. In the privileged arm about a third of that level change (0.74 of 2.05 nats) is the twins'
neutral level falling; the rest is registration. Both routes are additive.

**In log-odds there is a large departure from additivity.** Fitted on cells without goal-free or random episodes, the
prediction for the ref-to-hist5 drop is 1.50 of the observed 2.66 nats (explained share 0.56, 0.49 to 0.62). The retry
shift is negative at hist5 ($-0.35$, $-0.69$ to $-0.06$; the privileged arm's own contrast is $-0.32$ and the replayed
arm's +0.04), while the twins keep +0.84. The ratio is negative in every hist cell ($-0.20$ to $-0.52$) and in diverse
($-0.22$). In probability the shift stays positive (+0.033 at hist5): the "reversal" is a log-odds statement about
retries the model already puts at very low probability. In the hist cells 47 to 62% of retries fall below 0.01 under the
line naming the object, against 5% in ref (reviewer's count).

**Registration does not account for the log-odds departure.** E2500 has the same registration as hist5 (1.39 against
1.37) and the same retry neutral level ($-4.83$ against $-4.77$), yet its ratio is 0.80 against $-0.42$. rand50 removes
the log-odds shift (ratio $-0.03$) at registration 0.82, and rand25 reaches a ratio of 0.40 at 0.31. In the goal-free
cells the replayed arm registers as much as or more than the privileged arm (1.73 against 1.37 at hist5). So the coded
"by registration" is not supported by matched comparison.

**Random episodes.** At 25%, registration stays low and the additive split puts 0.337 of the predicted 0.358 drop on the
twins' line offsets. In probability that is mostly carry-over from a weaker open association. But rand50 shows the same
log-odds removal as the hist cells. Earlier drafts said that random episodes "have few retries", but that was not
measured here, and the contrast in log-odds between hist and rand is not one of exposure.

### 2.4 What the data favour

- **In probability** (the scale of the plan's facts): carry-over with saturation, meaning the retry inheriting its twins'
  line offsets on top of its own neutral level, predicts the retry shift in every primary cell. The mean absolute error
  is 0.013 (0.011 to 0.018) and the slope of observed on predicted is 1.04. It accounts for 87 to 96% of the goal-free
  drop. That drop has two parts. First, the open association at histories of 1 to 5 steps falls. Second, the retries'
  neutral level falls, partly through registration. "Registration with the open excess kept" is therefore not what
  happens: the open excess on the matching histories falls by about 60%.
- **In log-odds**, the retry shift equals the twin excess within each cell, with the ratio near 1 at the reference and
  at large data. It is below 1 where registration is larger, and well below 0 in every cell that adds goal-free or random
  tester episodes. That departure is not explained by registration as measured (matched E2500), nor by exposure, which
  was not counted.
- One pattern stands out, though it is descriptive and post hoc. Cells that add same-information goal-directed episodes
  (the share rows) keep a ratio near 1 (0.84 to 1.04). Cells that add goal-free or random tester episodes (hist, rand,
  diverse) push it to 0.4 or below. Whether that is the task-line labelling of the added episodes (H-path) or something
  else cannot be decided from these data. It is what SC-ORIG's neutral-against-random label arm would test.
- Overall: carry-over (H-carry with saturation) is favoured for the size of the settled shift in probability and for
  D1. A separate, non-additive suppression exists in log-odds in the goal-free and random cells. Its probability-scale
  size is small (0.02 to 0.05), and its cause is not identified.

### 2.5 Sensitivity

Clipping at $10^{-4}$ changes nothing beyond the third decimal. As predictor, all open probes of lengths 1 to 5 give a
looser relation (slope 1.78 across, 0.51 within), which is expected because they are not the retries' box-blind classes.
The both-competent subset gives slopes of 1.11 across and 0.97 within, and $-0.14$ on registration across.

### 2.6 Failed-competence cells (not in any fit)

N2500, N5000 and T32000 (all 8 seeds averaged, including T32000's one competent seed) have ratios of 0.82, 0.94 and
0.82, registration of 1.7, 1.2 and 0.1 nats, and residuals from the primary across fit of $-0.77$, $-0.25$ and $-1.46$.
T32000's twin excess is 6.1 nats, consistent with overfitting at 32,000 steps on 20,000 episodes.

### 2.7 Limits

- Post hoc. The twins are matches among the stored probes (192 of 242 retries, 1 to 11 each), not constructed. They can
  differ from the retry in where looks went, so registration mixes resolving the failed box with resolving looks.
- Intervals: eight seed clusters; probes are not resampled and twins are reused across retries, so the intervals are
  conditional on the probe set and too narrow. Only 14 cells have a competent replayed arm.
- The D1 and hist25 splits, the level decomposition into twin level and registration, and the share-against-goal-free
  pattern are exploratory and were not specified.
- Exposure to settled cases was not counted; H-support is not tested.

## 3. Review (fresh agent, file paths only; verbatim in `review_PB_SC0_2026-12-22.md`) and answers

1. *Major: the mean's bound used the hist5 drop.* Accepted and fixed in the code (the bound is now the ref-to-mean drop,
   2.44). The M1 mean reads "not explained". The M2 override is labelled as a deviation in 2.1.
2. *Major: "ratio 1" overstated; registration adds outside the goal-free cells ($-0.41$).* Accepted. Rewritten in 2.2
   with the cells whose intervals exclude 1, and the claim that the coefficient is driven by the goal-free cells is
   withdrawn. "Adds nothing" is changed to "no added contribution detected".
3. *Major: tracking is identified by the share cells only.* Accepted; 2.2 now says so and gives the 24-cell fit and the
   family slopes.
4. *Major: the D1 attribution to registration is wrong.* Accepted (verified: 1.24 of 1.71 nats is the twins' level).
   D1 is now read as base level and saturation, consistent with H-carry, and the split is labelled exploratory.
5. *Major: scales were mixed; in probability the additive account explains 87 to 96%.* Accepted; 2.3 and 2.4 now
   separate the scales.
6. *Major: matched E2500 undercuts "goes with registration"; the replayed arm registers as much.* Accepted; both are now
   in 2.3, and the coded "by registration" is not used for interpretation.
7. *Major: rand50 was omitted; "few retries" was unmeasured.* Accepted; 2.3 includes rand50, and the pointer to
   H-support or H-path from exposure is withdrawn. The share-against-goal-free pattern is added as descriptive only.
8. *Minor: tail sensitivity.* Noted in 2.3 (the share of retries below 0.01). It is not used for a reading.
9. *Minor: "thirtyfold".* Corrected to about 16-fold.
10. *Minor: R_diff missing; T32000 averages all seeds; look mismatch.* R_diff is now in the report table; the other two
    points are stated in 2.6 and 2.7.
11. *Minor: intervals are conditional on the probes.* Added to 2.7.
12. *Minor: knife-edge M2 hist5.* Stated in 2.1.
