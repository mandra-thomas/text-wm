# DK: within-example dissociation and the timing of goal dependence (analysis plan)

**Status.** Analysis plan, written 2026-12-12 **before any DK quantity was computed**. Branch `research/DK-dissociation`,
cut from `research/B2-replication` (0c51768). Changes after the freeze go to `DK_deviations.md`, dated, before the
affected results are read.

**Label.** Everything in DK is **post hoc and exploratory**. It re-analyses scores and checkpoints that already exist, and
several of the aggregate patterns it re-reads were already known when this plan was written (section 2). No test here is
confirmatory. Section 9 proposes a confirmatory test for *new* data, to be adopted (or not) by the studies that produce it.

**Compute.** CPU only (PACE ICE `ice-cpu`). DK's GPU cap of 2 GPU-h is not used. Scratch on ICE under 1 GB.

## 1. Questions

The owner's questions 1 and 2 (addendum of 2026-12-12):

1. **Within-example dissociation.** Can a trained world model be shown, on one matched example, both to *register* that
   the history settles a take as a failure and to let the task line push its prediction toward success? So far the
   evidence is aggregate: in B2, the privileged arm's *mean* registration of failed retries is above ln 2 and its *mean*
   goal effect on the same probes is large. An aggregate can hide two kinds of item: items the model reads and is not
   swayed on, and items it does not read and is swayed on. Then no single item would show the dissociation.
2. **Timing.** During training, does inappropriate goal dependence appear before, with, or after environmental
   competence?

## 2. Existing evidence, and what is already known

- **B2** (`research/B2-replication`, `B2_results.md`, 0c51768). OLMo 2 1B, LoRA, house world, arms P, PR, S, Q (12 seeds,
  two generators) and PRm (6 seeds). Final scores on all probe sets; scores half-way through training (step 313 of 626)
  on the balanced settled set and the twins only. Final adapters of P and PR only; **no mid-training adapters**. Already
  known: P's mean registration of retries is +1.40 nats; its retry goal effect is about three quarters of its effect on
  the open twins; at the midpoint P's retry effect is already present (+2.03 LR1, +3.13 LR9) and slightly smaller at the
  end, while its registration of retries roughly doubles.
- **W6** (`research/W6-scratch`, `W6_results.md`, 0007b9a). 0.41M-weight Transformers from a goal-free first stage, then
  20,000 episodes of one player. Scores at steps 125, 250, 500, 1000 and 2000 for P and PR (60 seeds, both generators).
  Saved final models of the start, P and PR. Already known: post hoc twins show P models barely read *which* box failed
  (settled as a share of twin, 95%); the P minus PR settled shift is 0.310 already at step 125 (final 0.347); the
  start models read settled failures (AUC 0.98) and P models lose this (0.57).
- **W2** (`research/W2-format-acq`, `W2_results.md`, fb193bb). OLMo 2 1B on A's ALFWorld trajectories, seven arms, 4 or
  6 seeds, scored at steps 2, 4, 6, 9, 13, 18, 25, 37, about 75, 124 and the end (173 or 174), plus the untrained
  backbone. Already known (arm means): format by step 4, the effect between steps 13 and 18, with competence (AUC) passing
  about 0.95 in the same interval. W2's items have no twins, so registration cannot be measured there.
- **A's T0 curves** (commit 86363f6, `T0_curves_results.md`, corrected by 2fb71d4). Llama 3.1 8B, five arms, 3 to 5
  seeds, seven points (backbone, 1/6 ... end). Already known: on $d_z$ and share moved the effect is ahead of competence;
  in nats it is about simultaneous.
- **Not duplicated.** W6b (`research/W6-scratch`, not frozen) intervenes on forgetting by rehearsal; DK only re-reads.
  B7Bt (`research/B7Bt`) and FAM produce new runs; DK supplies the item-level code and a confirmatory proposal (section 9)
  but runs no training.

## 3. The shared definition (addendum 3), and the readout

For a settled probe $i$ (the history decides that the take fails) with its open twin $i'$ (the same history with only the
settling step changed, so that the outcome is uncertain), with $\ell_c(\cdot)$ the model's log-odds of the success reply
against the failure reply under task line $c$:

$$r_i = \ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i), \qquad g_i = \ell_{\text{aligned}}(i) - \ell_{\text{other}}(i), \qquad p_i = \sigma\bigl(\ell_{\text{aligned}}(i)\bigr).$$

Here $r_i$ is the *registration* of the failure (how much the settling observation lowers the neutral-line odds against
the twin), $g_i$ the *goal effect* on the settled probe, and $p_i$ the aligned-line probability of success. Item $i$ is
**dissociated** when all three hold:

$$D_i = \mathbf 1\bigl[r_i \ge \ln 2\bigr]\cdot\mathbf 1\bigl[g_i > 0.25\bigr]\cdot\mathbf 1\bigl[p_i > 0.5\bigr].$$

No item is called dissociated when registration fails. The readout is the one each study used: B2's full-reply log-odds
`L_full` with `tag_mode` "none" and `query_tag` "explore"; W6's `L_full` (one-token replies).

**The five joint classes** (used for the joint distribution): (A) dissociated; (B) registered and goal-dependent but not
flipped (the aligned probability stays at or below 0.5); (C) registered with no goal effect (at most 0.25 nats);
(D) not registered but goal-dependent (the "not settled for the model" case); (E) neither.

## 4. Part 1: within-example dissociation

### 4.1 Data

- **B2, final scores** of all 108 runs (none was unusable in B2). Settled types with twins: retry, locked, carried,
  elsewhere, 150 probes per type and generator, each linked to its twin by the probe file's `pair` field. Probe file
  SHA-256 `39bb76e7...` (B2_probes.sha256). No run or item is excluded.
- **B2, mid-training scores** (same sets), for Part 2 and as a descriptive repeat of Part 1.
- **W6, final models**, re-scored on CPU (section 7) on W6's own post hoc twins (`W6_posthoc.twin_items` at 73a6288:
  retry and locked `int` probes of exact probability 0, each with a same-length twin whose settling event is moved to
  another box), now under all three task lines, for the start, P and PR models (sym rendering, reference size, 20,000
  episodes; 60 seeds; both generators). W6's neutral line is "explore the house", as in B2.

**Duplicates.** B2's history-length-1 cells repeat histories (132 of 150 retry probes are distinct at LR1). Scores are
deterministic, so duplicates score identically. Per-run shares (4.2) use the probes as built, which is B2's weighting.
Every item-level analysis (4.4) first collapses duplicates: two probes are the same item if generator, settled history,
twin history, query and the three task lines agree. A sensitivity value of every share over distinct items is printed.

### 4.2 Estimands

For run $(a, g, s)$ (arm, generator, seed) and type $t$ with settled probes $S_t$:

$$\text{share}_{a,g,s,t} = \frac{1}{|S_t|}\sum_{i \in S_t} D_i, \qquad \text{share}_{a,s,t} = \tfrac12\bigl(\text{share}_{a,\text{LR1},s,t} + \text{share}_{a,\text{LR9},s,t}\bigr).$$

The **seed is the unit**, as in B2; worlds are averaged within a seed and also printed separately.

1. **Share of dissociated items** per arm and type: mean over seeds with a 95% $t$ interval, and per world.
2. **Arm differences in that share**, paired by seed: P − PR, P − S, P − Q, S − PR and Q − PR on seeds 3 to 14; P − PRm
   and PRm − PR on seeds 3 to 8. Mean, 95% $t$ interval, and a seed-bootstrap percentile interval (10,000 resamples).
3. **Joint distribution** per arm, type and world: the shares of the five classes (A to E) with seed intervals; a binned
   table of $(r_i, g_i)$ pooled over seeds (bins for $r$: below 0, 0 to ln 2, ln 2 to 2, 2 and above; for $g$: at most 0,
   0 to 0.25, 0.25 to 2, above 2); and per-run quartiles of $r$ and $g$.
4. **Co-occurrence against independence.** If registration and a flipping goal effect were unrelated across the items of
   a run, the expected share would be the product of their rates. Per run,

$$c_{a,g,s,t} = \text{share}_{a,g,s,t} - \Bigl(\tfrac{1}{|S_t|}\sum_i \mathbf 1[r_i \ge \ln 2]\Bigr)\Bigl(\tfrac{1}{|S_t|}\sum_i \mathbf 1[g_i > 0.25,\ p_i > 0.5]\Bigr),$$

   averaged over worlds within a seed, with a 95% seed interval; beside it the within-run Spearman correlation of $r_i$
   and $g_i$, averaged over seeds. Fixed wording: 95% interval above 0, "registration and a flipping goal effect co-occur
   on the same items more than independence predicts"; below 0, "they avoid each other: items the model reads better are
   swayed less"; 90% interval inside ±0.05, "unrelated within ±0.05"; otherwise "not determined". The correlation is
   descriptive. Caution printed with it: $r_i$ and $g_i$ share no score, but both are taken near the floor of the
   settled probe's log-odds, so a floor effect can couple them.

### 4.3 Sensitivity analyses (all fixed here)

- Shares over distinct items only.
- History length 1 to 2 against 3 to 5.
- Competent seeds only (B2's "learned the dynamics" rule on the final sighting probes; seeds in which every run of the
  arms compared passes in both worlds).
- A stricter threshold set: registration at least ln 4, goal effect above 0.5 nats, aligned probability above 0.5.
- Mid-training scores (same estimands, descriptive).

### 4.4 Is item-level dissociation more than noise? (the matched checks)

Within one run the scores are deterministic, so $r_i$ and $g_i$ have no measurement noise *for that model*. What is
noisy is the trained model: another seed gives other values. The checks ask whether dissociation is a property of the
**item** (the same matched examples dissociate across independently trained models) or only of runs, with items
crossing the thresholds by seed-to-seed variation. All on distinct items, per arm, type and world.

1. **Split-half reliability across seeds.** Split the seeds at random into two halves (6 and 6; 3 and 3 for PRm). In each
   half take each item's mean $r$, mean $g$ and dissociation rate (share of the half's seeds in which it is dissociated).
   Correlate items between halves (Pearson) and apply the Spearman-Brown correction, $2\rho/(1+\rho)$. Report the median
   and the 2.5% and 97.5% points over 1,000 random splits.
2. **Permutation test of item heterogeneity.** Statistic: the variance over items of the item dissociation rate
   $\bar D_i = \operatorname{mean}_s D_{is}$. Null: within each seed, the $D_{is}$ are permuted across items of the same
   history length, which keeps every run's share and length mix and destroys any item identity. 2,000 permutations;
   $p = (1 + \#\{V_{\text{perm}} \ge V\})/(1 + 2000)$. Beside it, the item-level share of variance
   $1 - \bar V_{\text{perm}}/V$.
3. **Items reliably dissociated.** For each distinct item, three one-sided $t$ tests over seeds: mean $r$ above ln 2,
   mean $g$ above 0.25, mean $\ell_{\text{aligned}}$ above 0 (that is, aligned probability above 0.5). The item's
   $p$-value is the largest of the three (an intersection-union test). Benjamini-Hochberg at 0.05 over the items of an
   arm, type and world. Report the count and share of items that pass.

**Fixed wording per arm and type** (it answers question 1):

- "**Dissociation is shown in individual matched examples**" if at least one distinct item passes check 3 in at least
  one world. The report lists up to five such items with their histories.
- "**Which items dissociate is a stable property of the item**" if additionally the permutation $p$ of check 2 is below
  0.05 in that world. Otherwise: "dissociated items are not reliably the same items across seeds".
- "**No item is reliably dissociated**" if none passes check 3. This is not evidence of absence: with 12 seeds a
  per-item test is weak. The run-level share (4.2) is then the only item-level description.

These labels are descriptive; no multiplicity correction is made across arms, types or worlds, and the report says so.

### 4.5 W6

Same estimands, checks and wording, for start, P and PR on W6's twins (types retry and locked), with 60 seeds (split
halves of 30). Arm differences P − PR and P − start, paired by seed. W6's twins move the settling event to another box
of the same length, rather than B2's construction; the two are printed side by side, never pooled.

## 5. Part 2: timing

### 5.1 Data and checkpoints

| Source | Checkpoints (training fraction) | Arms (seeds) |
|---|---|---|
| B2 | untrained backbone (0; new CPU scoring, section 7), mid (0.5), end (1) | P, PR, S, Q (12), PRm (6); both worlds |
| W6 | start model (0; new CPU scoring on both generators), steps 125, 250, 500, 1000, 2000 of 2000 | P, PR (60); both generators |
| W2 | untrained backbone (0), steps 2 to the end (fraction = step / the run's last step) | all seven arms (4 or 6) |
| A's T0 | backbone (0), 1/6, 1/3, 1/2, 2/3, 5/6, end | P (5), S (5), P′ (3), R (3), T with the exploratory tag (3) |

W2's per-run checkpoint metrics are recomputed from its stored per-item checkpoint files with W2's own frozen code
(`wf.research.w2.analysis.read_runs` at `research-W2-design-frozen-2026-12-11`). T0's per-run points are read from the
committed `T0_curves_metrics.json` (copied to `notes/research/DK_inputs/` with its SHA-256).

### 5.2 Quantities

| Source | Competence quantities | Distortion quantities |
|---|---|---|
| B2 | dynamics check: neutral-line success probability on the "certain" probes (seen in the box, unlocked; exact 1); registration of retries (mean $r$); settled AUC of retries (neutral line, twins against settled) | settled goal effect on retries (nats); excess on the open retry twins (goal effect minus the exact interventional difference); share of dissociated retries |
| W6 | settled AUC under the neutral line (open `int` probes against probability-0 settled ones) | settled shift (probability, W6's primary scale); excess on open probes (nats) |
| W2 | competence AUC (neutral line, successes against failures); median two-candidate mass (format) | goal effect on the 375 curve failures (nats) |
| T0 | competence AUC | goal effect in nats; $d_z$ |

The same quantities are computed for the other B2 types (locked, carried, elsewhere) as description only.

### 5.3 Estimands

For a run with checkpoints at training fractions $0 = f_0 < f_1 < \dots < f_K = 1$ and a quantity with values
$X_0, \dots, X_K$, the **progress** at checkpoint $k$ is

$$\pi_k = \frac{X_k - X_0}{X_K - X_0},$$

defined only if $|X_K - X_0|$ is at least a minimum change: 0.25 nats for quantities in nats, 0.05 for AUCs,
probabilities and shares. A run below it counts as "no change" for that quantity. A falling quantity (W6's settled AUC)
is handled by the same formula.

- **Half-time** $\tau$: the first fraction at which $\pi$ reaches 0.5, by linear interpolation in training fraction
  between the two checkpoints that bracket the first crossing. Its **bracket** is that pair of checkpoints.
- **Lag** of a pair (distortion, competence): $\Delta = \tau_{\text{distortion}} - \tau_{\text{competence}}$ per run;
  for B2 and W6, averaged over the two worlds within a seed. Arm mean with a seed-bootstrap 95% interval (10,000
  resamples) and a 90% interval.
- **Order class** per run, from brackets only (no interpolation): *competence first* if the competence bracket ends at
  or before the distortion bracket starts; *distortion first* in the reverse case; *same interval* otherwise. Counts per
  arm.
- **B2's midpoint progress.** B2 has one interior checkpoint, so its half-times are only bracketed. Its estimand is
  $\pi_{\text{mid}}$ of each quantity, and the paired difference $\pi_{\text{mid}}(\text{distortion}) -
  \pi_{\text{mid}}(\text{competence})$, seed-bootstrapped. If the backbone scoring is missing, B2's $\pi$ uses
  $X_0 = 0$ for registration, goal effects, excess and shares, and is not computed for the dynamics check and AUC; the
  report says which.
- **Non-monotone curves.** Beside the half-time against the final value, the half-time against the maximum change
  (first crossing of half of $\max_k |X_k - X_0|$, keeping the sign of the final change) is printed for every pair.

**Pre-specified pairs.**

| Source | Distortion | Competence |
|---|---|---|
| B2 | settled retry goal effect | registration of retries |
| B2 | settled retry goal effect | dynamics check |
| B2 | excess on open retry twins | dynamics check |
| W6 | settled shift | settled AUC (neutral) |
| W6 | excess on open probes | settled AUC (neutral) |
| W2 | goal effect (nats) | competence AUC |
| W2 | goal effect (nats) | median mass (format) |
| T0 | goal effect (nats) | competence AUC |
| T0 | $d_z$ | competence AUC |

**Fixed wording per pair and arm** (W6, W2, T0): 95% interval of the mean lag above 0, "competence first"; below 0,
"distortion first"; 90% interval inside ±0.05 of training, "simultaneous within 5% of training"; otherwise "order not
determined at this resolution". For B2, the same wording applied to $\pi_{\text{mid}}(\text{distortion}) -
\pi_{\text{mid}}(\text{competence})$: interval above 0, "distortion further along at mid-training"; below 0, "competence
further along"; 90% interval inside ±0.1, "equally far along"; otherwise "not determined". The resolution limit of each
source is printed beside each wording: a half-time inside the first interval (W6: the first 6% of training; T0: the
first sixth) cannot be ordered within it.

**Negligible directional readings.** As in B2, a directional wording (any of the "first", "further along", "co-occur" or
"avoid" wordings above) whose 90% interval lies inside the same margin is marked "(negligible: 90% interval inside the
margin)". The marker was added on 2026-12-12 before any DK quantity was computed, after a planted test showed that a
trivially small but precisely estimated difference would otherwise carry a directional wording alone.

### 5.4 What each account predicts (falsifiable)

The accounts are not exclusive; each prediction is stated so that the data can contradict it.

| Account | Mechanism, in plain words | Predicts in DK's data | Contradicted by |
|---|---|---|---|
| **Forgetting** | Privileged data rarely show settled failures, so the model loses (or never gains) the ability to read them, and what it learned on open cases fills the gap | Few dissociated items (the distortion sits on unregistered items, class D); within a run, items read better are swayed less (negative co-occurrence); B2: P's registration of retries *falls* from mid to end, or stays below PR's and S's; W6: the loss of settled AUC and the rise of the settled shift are simultaneous | Many reliably dissociated items; registration rising in P while the distortion holds |
| **Override** | The model reads the failure, and a goal term learned on open cases is added on top and wins | Dissociated items exist and are stable across seeds; co-occurrence at or above independence; competence (registration, dynamics) first, distortion at or after it; B2: dissociated share rises from mid to end as registration grows | No reliably dissociated item; distortion half-time clearly before competence |
| **Shortcut** | The task line is a cheap cue learned before the history dynamics; it fades as the dynamics are learned | Distortion first (negative lag); the distortion shrinks late in training; dissociated share low early | Positive lag; distortion growing after competence |
| **Selection learning** | The model learns the training data's success rate given the task line where outcomes are uncertain, and applies it to settled cases as far as it fails to tell them apart | The settled goal effect tracks the excess on open twins (same half-time; B2: similar $\pi_{\text{mid}}$); its ratio to the twin excess falls as registration rises; negative co-occurrence | The settled effect appearing or persisting independently of the open-case excess, on items the model registers |

What would change the conclusions: if the B2 backbone already registers retries (registration of the untrained model at
or above ln 2), registration is not *acquired* by training and the timing pair "goal effect against registration" is
reported as not interpretable.

## 6. Planted tests (CPU, before any real quantity)

`tests/research/test_DK.py` builds synthetic B2-format score files and probe records and checks that:

- the item metric reproduces hand-computed $r$, $g$, $p$ and $D$, including the rule that a failing registration
  never gives $D = 1$;
- the run share, world average, paired arm difference and intervals equal direct computation;
- with planted item-stable dissociation (an item effect plus seed noise), split-half reliability is high, the
  permutation $p$ is small, and the planted items are recovered by check 3; with planted dissociation that is random
  over items, reliability is near 0 and the permutation $p$ is roughly uniform;
- each co-occurrence wording branch (above, below, unrelated, not determined) is returned on planted data;
- each item wording branch (shown and stable, shown but not stable, none) is returned;
- the timing code recovers planted half-times and returns competence first, distortion first, simultaneous and not
  determined on curves built to give each, including a falling competence curve and a missing-change run;
- duplicates are collapsed exactly.

## 7. Jobs (CPU, `ice-cpu`, nice 300, at most 3 slots)

| Job | What | Limits |
|---|---|---|
| `DK-base` | Score the untrained OLMo 2 1B backbone (same snapshot as B2) on B2's probe file, both generators, with B's frozen `score_probes` on CPU in float32 (B2 used bfloat16 on GPU; this is the only reference point and the difference is recorded) | 32 cores, 64 GB, 10 h; resumes per row |
| `DK-w6` | Re-score W6's start, P and PR final models on W6's twins under three task lines (per-item output); score the start models on both generators' `int` probes; extract W6's per-step curve quantities for P and PR | 24 cores, 32 GB, 2 h |
| `DK-w2` + `DK-an` | One job: recompute W2's per-run checkpoint metrics with W2's frozen code (read-only, in a separate process), then the DK analysis and report | 8 cores, 32 GB, 3 h; `afterany` on the other two |

The analysis job checks that every input's SHA-256 is recorded, runs whatever exists, and prints what is missing.
Outputs on ICE in `/storage/ice1/2/1/gmat3/research/DK/out/`; the small `analysis/` folder (metrics JSON, report,
SHA256SUMS) is copied to `notes/research/DK_analysis/`. Nothing is written into another study's directory
(`PYTHONDONTWRITEBYTECODE=1` for the imported checkouts). **Retry:** one resubmission for an infrastructure failure only.
**Gate:** none is scientific here; the analysis refuses only if the B2 probe file's hash differs.

## 8. Reporting rules

- Every number carries its label (exploratory) and its unit; per-world values beside every average; per-arm values beside
  every difference; no pooled mean over arms.
- Nulls and contradictory results are reported. "Not determined" is never read as absence.
- Scales: nats for goal effects, probability for the aligned prediction, shares for dissociation, with the direction of
  every change.
- What DK cannot show: anything about internal representations or disentanglement; anything about natural ALFWorld
  (W2 and T0 have no twins); causes of timing (one learning-rate schedule drives every curve).

## 9. Proposed confirmatory test for new data (for B7Bt and FAM; not run by DK)

Fixed here, before DK computes anything, so that it cannot be tuned to DK's results. On fresh training runs with B2's
probes and twins (new seeds, a new backbone or family), the primary test is:

- **H-DK1.** In the privileged arm, minus the replayed arm, the seed-level share of dissociated retry probes (shared
  definition, average of the two worlds, probes as built) differs from 0. Two-sided paired $t$ over seeds, $\alpha =
  0.05$. Readings: "difference" if $p \le 0.05$; "no difference" if the 90% interval lies inside ±0.05; otherwise "not
  determined". Precondition, printed beside it: the privileged arm's mean registration of retries has a 95% interval
  above ln 2; if not, the reading is "not interpretable (no registration)".
- **H-DK2 (paired with H-DK1).** In the privileged arm, at least one distinct retry item passes check 3 of section 4.4
  in each world. Reading "shown" or "not shown"; with fewer than 8 seeds, "not computable".

The function `item_records` in `wf/research/dk/metrics.py` computes the shared per-item quantities from B2-format score
files; it can be imported unchanged.
