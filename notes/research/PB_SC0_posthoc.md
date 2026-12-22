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

## 2. Results (computed after section 1 was committed in 040bbe6)

Outputs: `PB_SC0_analysis/` (`metrics.json`, `report.md`, `SHA256SUMS`, which also covers the script). The loading check
passed (largest difference from SC's retry contrast $9\times10^{-16}$). 41 cells are in the primary set; three cells failed
competence (N2500 and N5000 with 0 of 8 competent privileged runs, T32000 with 1 of 8) and are reported separately in
2.6. No incompetent privileged run sits inside a primary cell. Only 14 cells have a competent replayed arm as well. The
run took 65 minutes on the laptop, mostly spent reading the archive.

### 2.1 Readings by the rules of section 1.5

| Rule | Reading |
|---|---|
| Tracks, across conditions | tracks; ratio 1 excluded (slope 1.13) |
| Tracks, within conditions | tracks; consistent with ratio 1 (slope 0.98) |
| Registration adds, across | registration adds (coefficient below 0) |
| Registration adds, within | no added contribution detected |
| Goal-free drop at hist5, M1 | not explained (falls more than carry-over predicts) |
| Goal-free drop, mean of hist and rand cells, M1 | not determined |
| Goal-free drop at hist5, M2 | not determined (residual 0.66, just under the 0.665 quarter-of-drop bound) |
| Goal-free drop, mean of hist and rand cells, M2 | explained (but see 2.3: opposite-signed residuals cancel) |
| **Overall** | **separate movement favoured, by registration** (qualified below) |

### 2.2 Outside the goal-free cells, the settled shift equals the twins' open excess in log-odds

Here the outcome is the privileged retry shift in log-odds (the line naming the object against the line naming the other
object, privileged minus replayed). The predictor is the same contrast on the retries' open box-blind twins. Fitted
across the 34 primary cells that contain no goal-free or random episodes, the slope is 0.98 (0.96 to 1.01) and the
intercept $-0.04$, so the ratio is 1, which is the box-blind identity of Proposition 2. The per-cell ratios are 0.92 to
1.05 along the episode, step, capacity and privileged-share rows. Privileged share changes the open excess thirtyfold
(0.13 to 2.12 nats) and the ratio stays near 1 (slope 1.00, 0.94 to 1.06). Inside cells the slope is 0.98 (0.88 to
1.11), and registration adds nothing there (+0.14, $-0.12$ to +0.46). On this part of the design the carry-over reading
fits: the retry inherits its twins' line contrast in log-odds, whatever resource changed it.

The registration measure in these cells is small. In the reference cell the privileged model puts retries only 0.06 nats
below their twins under the neutral line, so it barely resolves which box failed. The measure is larger only at small
data (0.4 to 1.4 nats at 10,000 episodes or fewer), and there the ratio dips to 0.80 to 0.92.

**D1 (more episodes).** From 10,000 to 320,000 episodes the twins' open excess barely moves (2.48 to 2.71 nats; the cell
intervals overlap), the ratio goes from 0.92 to 1.01, and registration falls from 0.47 to 0.01. In probability, the
additive split puts $-0.139$ of the predicted $-0.182$ change in the retries' own neutral level and only $-0.043$
($-0.086$ to +0.007) in the twins' line offsets. So the D1 rise of +0.150 is mostly the model losing its (already weak)
registration as data grow, which removes the saturation that had damped the carried contrast. It is not a growing open
association. That corrects the plan's H-carry account of D1 ("tracks the open learned fraction, which explains the rise
with episodes"). The log-odds carry-over itself is unchanged.

### 2.3 Goal-free episodes: about half carry-over, the rest a non-additive suppression that goes with registration

**The premise needs a correction first.** The open effect "stays" (0.78 against 0.81) only at history length 0. On the
retries' twins (histories of 1 to 5 steps) the open excess falls from 2.37 to 0.84 nats at hist5, and from 0.457 to
0.224 in probability. So part of the goal-free drop is carry-over from a smaller open association.

How much? The fit on cells without goal-free or random episodes predicts a drop of 1.50 nats from ref to hist5. The
observed drop is 2.66, so the explained share is 0.56 (0.49 to 0.62), and 0.57 in probability. The rest is not
carry-over: at hist5 the retry contrast is *negative* in log-odds ($-0.35$, $-0.69$ to $-0.06$) while the twins keep
+0.84. Every hist cell shows this (ratios $-0.20$ to $-0.52$). The line's pull does not just get smaller on retries; it is
removed or reversed, so it is not an additive offset. In the same cells registration rises sharply, to 1.4, 2.0, 2.8 and
3.8 nats for 5, 10, 25 and 50% goal-free episodes, against 0.06 in the reference.

The additive probability split for ref to hist5 is 0.172 via the twins' line offsets and 0.190 via the retries' own
neutral level, of a predicted 0.362 and an observed 0.415. For hist25 it is 0.198 and 0.227. In probability, then, the
goal-free effect divides about evenly between "the open excess fell" and "the retry is registered as settled". The
log-odds reversal accounts for the remaining 0.05 that the additive model misses.

The M2 fit (registration added) does not describe this well. Registration in the training cells spans only 0 to 1.4
nats, and the held-out hist cells reach 3.8, so the linear term extrapolates. Its residuals run from $-0.66$ (hist5) to
+1.09 (hist50). The mean over the hist and rand cells is "explained" only because those opposite-signed residuals cancel,
and that reading should not be used. The across-conditions coefficient on registration is driven by the goal-free cells:
it is $-0.24$ ($-0.29$ to $-0.19$) on all primary cells and $-0.14$ on the 14 both-competent cells, but within cells it is
+0.14 ($-0.12$ to +0.46).

**Random episodes behave differently.** At 25% random episodes, registration stays low (0.31) and the additive split
puts 0.337 of the predicted 0.358 drop on the twins' line offsets: the open excess on the twins falls to 0.55 nats. That
is mostly carry-over from a weaker open association. A smaller log-odds residual remains ($-0.28$, ratio 0.40). The two
kinds of added data therefore remove the settled shift by different routes. Random episodes mostly dilute the open
association. Goal-free episodes of the stage-1 kind (many retries) also teach the failure, and on retries that removes the
line's pull altogether.

### 2.4 What the data favour

The data favour neither pure account. In log-odds, carry-over holds with a ratio of 1 across every resource that only
changes estimation or composition (episodes, steps, network, privileged share, the player's exploration rate apart; P5's
ratio is 0.66). D1's rise is consistent with it, but in probability it comes through lost registration, not a larger open
excess. The goal-free effect is about half carry-over (the open excess on the twins does fall). The other half is a
departure from additivity that coincides with strong registration and with retry-rich training data. Since random
episodes, which have few retries, act mostly through the open excess, the departure points towards H-support or H-path
(exposure to settled cases, or a history pathway) rather than to a learner-wide shrinkage. This analysis cannot separate
those two, because exposure was not counted.

The coded overall reading ("separate movement favoured, by registration") applies to the goal-free part only. Even
there, registration as a single linear term does not reproduce the pattern.

### 2.5 Sensitivity

Clipping the probabilities at $10^{-4}$ changes nothing beyond the third decimal. Using all open probes of lengths 1 to 5
as the predictor instead of the twins gives a looser relation (slope 1.78 across, 0.51 within). That is expected,
because those probes are not the retries' box-blind classes. The both-competent subset gives a slope of 1.11 across and
0.97 within.

### 2.6 Failed-competence cells (not in any fit)

N2500, N5000 and T32000 have log-odds ratios of 0.82, 0.94 and 0.82, registration of 1.7, 1.2 and 0.1 nats, and
residuals from the primary across fit of $-0.77$, $-0.25$ and $-1.46$. T32000 has very large contrasts (twin excess 6.1
nats), consistent with overfitting at 32,000 steps on 20,000 episodes.

### 2.7 Limits

- Post hoc throughout. The twins are matches found among the stored probes (192 of 242 retries, 180 distinct open
  probes, 1 to 11 twins each), not constructed counterparts.
- The intervals come from eight seed clusters and are approximate, probably too narrow. Most cells lack a competent
  replayed arm (only 14 cells have one).
- Registration is a neutral-line, mean-over-items measure. The W6c per-item rule (named-line gap kept) was not applied.
- Exposure to settled cases in training was not counted, so H-support is not tested.
- The log-odds of very small probabilities in the hist cells are model logits far below $-5$. Their contrast is
  well-defined, but in probability it is tiny.
