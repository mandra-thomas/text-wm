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

## 2. Results

(Written after computing; see below.)
