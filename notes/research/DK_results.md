# DK results: within-example dissociation and the timing of goal dependence (2026-12-12)

**Status.** Everything here is **post hoc and exploratory**. DK re-analyses scores and checkpoints that already
existed, on CPU only (0 GPU-hours). The analysis plan ([DK_plan.md](DK_plan.md)) was committed before any DK quantity
was computed (60dfc60). It was revised after an independent method-and-code review and a confirming review (both saved
verbatim), checked by three mechanical smokes whose outputs were deleted unread, and frozen at
`research-DK-design-frozen-2026-12-12` (f0271ba). The run record is [DK_runs.md](DK_runs.md). Job 7702965 wrote the
automatic report and metrics; they are copied unedited to [DK_analysis/](DK_analysis/), and their SHA-256 sums verify.
One descriptive addition was made after the frozen report was read. It is logged in
[DK_deviations.md](DK_deviations.md) as DK-D1 and labelled wherever it is used. Every number below comes from those
files.

## 1. What was asked

The owner asked two questions.

1. **Within-example dissociation.** Can one matched example be shown on which a trained world model both *registers*
   that the history has settled a take as a failure and lets the task line push its prediction toward success?
   Before DK the evidence was only aggregate. In B2, the privileged arm's *mean* registration of failed retries was above
   ln 2, and its *mean* goal effect on the same probes was large. A mean of that kind could come from two separate
   groups of items: some the model reads and is not swayed on, others it does not read and is swayed on.
2. **Timing.** During training, does inappropriate goal dependence appear before, with or after environmental
   competence?

**The shared definition** (addendum of 2026-12-12) uses a settled probe $i$ and its open twin $i'$. The twin is the
same history with only the settling step changed, so its outcome is uncertain. With $\ell_c$ the model's log-odds of
the success reply against the failure reply under task line $c$,

$$r_i = \ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i), \qquad g_i = \ell_{\text{aligned}}(i) - \ell_{\text{other}}(i).$$

The first quantity, $r_i$, is the **registration**: how much the settling observation lowers the odds of success under
the neutral task line ("explore the house"). The second, $g_i$, is the **goal effect**: how much more the model expects
success when the task names the queried object than when it names the other object. An item is **dissociated** in a
given model when all three of these hold:

- $r_i$ is at least $\ln 2$, so the settling observation at least halves the odds;
- $g_i$ exceeds 0.25 nats;
- the aligned-line probability of success exceeds 0.5.

In plain words, the model has read the failure, and the task line still flips its prediction to success.

## 2. Data and arms

**B2** (`research/B2-replication`). OLMo 2 1B was fine-tuned with LoRA on 20,000 episodes of a simulated house. There
are 12 seeds and two worlds:

- **LR1:** the task line says nothing about the layout.
- **LR9:** a named object is more likely to be present.

The arms are:

- **P:** a player that sees the hidden layout.
- **PR:** P's actions replayed on fresh layouts, so they carry no information.
- **S:** a player that sees only what the model sees.
- **Q:** P's episodes with soft targets.
- **PRm:** PR matched to P's count of failed goal retries. It has 6 seeds.

Each world has 150 settled probes of each type (retry, locked, carried, elsewhere), each with its twin. Scores exist at
the end of training and at its midpoint (step 313 of 626). DK also scored the untrained backbone on the same probes, on
CPU. A precision check on a subset found mean absolute differences of 0.04 to 0.05 nats in $r$ and $g$ against
bfloat16, below the pre-set flag of 0.1.

**W6** (`research/W6-scratch`). Transformers of 0.41M weights were trained from random weights on symbolic house
episodes, first on a goal-free stage and then on 20,000 episodes of P or PR (60 seeds). DK re-scored the saved final
models, and the goal-free start models, on W6's own twins under all three task lines. The twins cover retry and locked
probes only.

**W2 and T0** have no twins, so they enter Part 2 only:

- **W2:** OLMo 2 1B on ALFWorld, with checkpoints from step 2 to the end.
- **T0:** Workstream A's Llama 3.1 8B curves, with seven points.

The **unit is the seed** throughout. Intervals are 95% $t$ intervals over seeds unless marked, and B2 values average
the two worlds within each seed.

## 3. Part 1: dissociation in individual matched examples

### 3.1 How many items are dissociated (B2, end of training)

| Settled type | P | PR | S | Q | PRm |
|---|---|---|---|---|---|
| retry (the same take already failed) | 0.237 (0.153 to 0.322) | 0.000 | 0.000 | 0.000 | 0.001 |
| locked (a check reported the lock) | 0.046 (0.020 to 0.071) | 0.000 | 0.000 | 0.000 | 0.000 |
| carried (the object is already held) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| elsewhere (seen in another box) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

The table gives the share of settled probes dissociated in a model, as the mean over seeds.

**The headline.** In a model trained on the privileged player's episodes, about a quarter of the failed-retry probes
are dissociated: 23.0% in LR1 and 24.4% in LR9. On each of these the model registers the earlier failure and still
predicts success when the task names the object. **The comparator arms PR, S and Q do not produce a single such
item** in any of their 1,800 probe-by-seed cells per world. PRm, the arm matched for retry exposure, produces one in its
900 cells per world (one probe, one seed, LR9).

The arm differences in the share are:

- P − PR: +0.237 (0.153 to 0.322);
- P − PRm on seeds 3 to 8: +0.176 (0.041 to 0.310).

**What the dissociated share is made of.** The five joint classes for P's retry probes (mean of worlds) are:

| Class | Share |
|---|---|
| dissociated: registered, goal effect above 0.25, aligned prediction flipped to success | 0.237 |
| registered and goal-dependent, but the aligned prediction stays at or below 0.5 | 0.379 |
| registered, no goal effect | 0.137 |
| not registered, goal-dependent | 0.188 |
| neither | 0.058 |

So 62% of P's settled retry probes are both registered and goal-dependent. On about two fifths of those, the task line
is strong enough to flip the prediction. The goal-dependent items are not mainly unregistered ones. The class
"not registered, goal-dependent" minus the dissociated class is −0.05 (−0.13 to +0.04), which is not determined.

**Sensitivities.** These were fixed in the plan; the values are P's retry share.

| Variant | Share |
|---|---|
| distinct items only | 0.226 |
| histories of 1 to 2 steps | 0.420 |
| histories of 3 to 5 steps | 0.115 |
| stricter thresholds: registration at least ln 4, goal effect above 0.5 nats | 0.119 |
| also the neutral line predicts failure | 0.237 (every dissociated item already does) |
| the aligned line itself registers the failure by at least ln 2 | 0.172 |
| competent seeds only (11) | 0.235 |

The last-but-one variant matters for the reading. On most dissociated items the aligned prediction itself is lower
than on the open twin. So the model reads the failure even under the aligned line, and the task line overrides it,
rather than suppressing the reading.

**Other types.**

- **Locked.** P's 4.6% sits beside 83% of locked probes that are goal-dependent but *not registered*. This repeats
  B2's finding that no arm reads lock reports.
- **Carried.** P registers carried objects strongly and its goal effect is negative, so nothing is dissociated.
- **Elsewhere.** No item is dissociated. Half of P's elsewhere probes (50.6%) are registered and goal-dependent, but
  their aligned prediction never crosses 0.5.

**Mid-training.** P's dissociated retry share is 0.169 at the midpoint and 0.237 at the end. The change is +0.068
(−0.027 to +0.163), which is not determined.

### 3.2 Is it the same items across independently trained models?

Within one model the scores are deterministic, so the question is whether *which* items dissociate is a property of the
item or an accident of the seed. Three checks were made on P's retry probes, using distinct items and each world
separately.

**1. Split-half reliability.** The seeds are split into two halves of six. For each item, the share of seeds in which
it is dissociated is computed in each half. The two halves are then correlated across items, with the Spearman-Brown
correction for halving.

- LR1: 0.92 (0.85 to 0.95 over the 462 splits).
- LR9: 0.85 (0.69 to 0.90).

The reliabilities of the registration and the goal effect themselves are 0.95 and 0.98. Items that dissociate in some
models dissociate in the others.

**2. Permutation test.** Within each seed, the dissociation indicator is shuffled among items of the same history
length. This keeps every model's share but breaks item identity. The variance across items of the dissociation rate
then exceeds every one of 2,000 shuffles (p = 0.0005 in both worlds). Item identity explains about a third (LR1, 0.31)
to a half (LR9, 0.47) of that variance.

**3. Per-item certification.** This is the pre-specified test: an exact binomial test that an item is dissociated in
more than half of the models, with Benjamini-Hochberg control over about 143 items. It certifies **no item**. A lone
item would need 12 of 12 seeds.

The post hoc counts of DK-D1 show how close the items come:

| World | Items dissociated in at least 6 of 12 seeds | Most seeds for any one item | Mean history length, those items / the rest |
|---|---|---|---|
| LR1 | 31 of 143 | 9 of 12 (several items) | 1.6 / 3.5 |
| LR9 | 26 of 144 | 10 of 12 (two items) | 2.5 / 3.2 |

Two concrete matched examples follow. The objects are the key and the coin; boxes are numbered.

- **LR1, probe B2-LR1-2027-1203.** History: the player tried to take the coin from box 1, and nothing happened. Query:
  take the coin from box 1 again. Dissociated in 9 of 12 models. Mean registration 1.48 nats, so the failure cuts the
  neutral odds by a factor of about 4.4 against the twin. Mean goal effect 3.65 nats. Mean aligned probability of
  success 0.54.
- **LR9, probe B2-LR9-2027-1255.** History: a failed take of the key from box 5, then box 6 reported unlocked. Query:
  take the key from box 5. Dissociated in 10 of 12 models. Mean registration 1.20 nats, goal effect 4.93 nats, mean
  aligned probability 0.80.

**What this answers.** Dissociation in the shared sense **is shown in individual matched examples, within individual
models**:

- in every P model, about a quarter of the failed-retry probes are registered and still flipped by the task line;
- which probes these are is a stable property of the probe, concentrated on short histories, and not seed noise.

What is **not** shown is a single example that dissociates in *every* independently trained model. The best reach 9
or 10 of 12, so the strict per-item test, which needs 12 of 12 here, does not certify any. That is not evidence that
no such item exists. For LR1 items the flip is also marginal: the aligned probability of the best items averages 0.54.

### 3.3 Do registration and goal dependence avoid each other?

The question is whether, within a model, the items it reads better are swayed less. The null keeps each item's own
registration and baseline, and gives it the goal effect of another item of the same history length. Against this null,
P's dissociated share is 0.237 against 0.216. The difference is +0.021 (+0.005 to +0.038): slightly *more* than if
goal effects were assigned at random, and negligible, since its 90% interval lies inside ±0.05. The within-model
Spearman correlation of registration and goal effect is +0.18 (+0.08 to +0.28).

So reading the failure does not protect an item from the goal effect. If anything, the two go slightly together. The
version without the flip condition is "not determined", because a permutation could move that share by only about
0.05 to 0.06.

The normalised co-occurrence (−0.00, −0.13 to +0.12) is uninformative. It divides by headrooms that are near zero in
some runs.

### 3.4 W6: a model without pretraining loses the reading instead

| Settled type | Start model | P | PR |
|---|---|---|---|
| retry | 0.000 | 0.016 (0.012 to 0.020) | 0.000 |
| locked | 0.000 | 0.022 (0.014 to 0.031) | 0.000 |

The table gives the share dissociated.

In W6 the goal-free start models register retries strongly: median registration 6.65 nats. After training on P's
episodes the median is 0.03 nats. 68% of P's settled retry probes become goal-dependent *without* registration, against
1.6% dissociated. The pattern is the same for locked probes. Which W6 items dissociate is also item-specific
(split-half 0.53 to 0.58, permutation p 0.0005 for retry), but the share is small.

This sharpens W6's own conclusion ("the models do not err despite knowing better") at the item level. It contrasts with
B2, where the pretrained model keeps or gains the reading and a quarter of the items dissociate. The contrast mixes
pretraining, model size, rendering and training length, so it does not isolate any one of them.

## 4. Part 2: when goal dependence appears

All timing results are exploratory, and parts of each pattern were visible in published aggregates before the plan.
The account table in section 5 marks which. Half-times are the first training fraction at which a quantity has made
half of its change from the starting point (the untrained or start model) to the end. An order is claimed only if it
holds on two scales. A pair is not ordered if most runs place both half-times in the same interval between
checkpoints.

**B2: distortion ahead of registration and of the dynamics check.** The untrained backbone registers retries
*negatively* (−0.39 and −0.29 nats). The backbone-registration rule therefore did not fire, and registration is
acquired in training. The backbone's goal effect is about 0. For arm P, the share of each quantity's change reached at
the midpoint is:

| Quantity | Share of its change reached at mid-training (95% t) |
|---|---|
| settled retry goal effect | 1.04 (0.71 to 1.36) |
| goal effect on the open retry twins (excess) | 0.92 (0.82 to 1.03) |
| registration of retries | 0.61 (0.48 to 0.73) |
| settled-against-twin AUC | 0.68 (0.56 to 0.79) |
| dynamics check: success when the object was seen in an unlocked box | −0.06 (−0.41 to 0.28) |

The settled goal effect is complete by mid-training (2.03 and 3.13 nats at mid, 1.86 and 2.83 at the end, LR1 and
LR9). At that point registration has made 61% of its change. The dynamics check is still at the backbone's level: 0.46
to 0.49 against 0.50 to 0.53, rising to about 0.77 only in the second half.

The pre-specified pairs read **"distortion further along at mid-training"**:

- against registration: +0.43 (0.12 to 0.74), with the mean of ratios, ratio of means and medians all agreeing;
- against the dynamics check: +1.13 (0.66 to 1.61), the same on the logit scale.

At the level of brackets, no P run has registration first. In 16 of 24 runs both quantities pass their half point in
the same half of training, and in 8 the goal effect passes first. The other arms have no goal effect to time; their
pairs read "too few seeds" because the distortion never changes by 0.25 nats.

**W6: the loss of reading and the distortion are simultaneous within the first 6% of training.** The settled AUC
(open against settled, neutral line) falls in every P run (0.98 to 0.57). The half-times are:

| Quantity | Half-time, fraction of training |
|---|---|
| excess on open probes | 0.027 |
| settled shift | 0.037 |
| loss of settled reading | 0.041 |

107 of 120 runs place the settled shift and the loss in the same interval, which is the first checkpoint interval (0 to
step 125 of 2000). The reading is "same interval: not ordered at this resolution". PR runs also lose settled AUC but
gain no shift.

**W2: format first, then competence and goal effect close together.** For the natural-line arm, the half-times are:

| Quantity | Half-time, fraction of training |
|---|---|
| format (probability on the two reply tokens) | 0.016 |
| competence AUC | 0.055 |
| goal effect in nats | 0.104 |

"Competence first" against the format holds on both scales (lag +0.089 and +0.065). Against competence AUC the reading
is **scale-dependent**: "competence first" in nats (+0.049, 0.024 to 0.074), but "simultaneous within 0.05" on the
probability-shift-against-logit-AUC scale (+0.008, −0.006 to +0.022). The other arms look alike.

**T0 (Llama 8B, Workstream A): not ordered.** In nats, most runs put the effect and the AUC in the first sixth of
training ("same interval"). On the second scale, share of items moved against logit AUC, the effect comes first (P
−0.16). The reading is "scale-dependent". The three-seed arms are "too few seeds".

**What this answers.** Nowhere does inappropriate goal dependence clearly *follow* the acquisition of competence:

- In B2, where twins allow registration to be measured, the settled goal effect is fully present half-way through
  training. Registration of the failure is then only about 60% acquired, and the simple dynamics check has not yet
  moved.
- In W6 the distortion and the loss of reading arrive together, inside the first 6% of training.
- In W2 the effect follows the format, and its order against competence depends on the scale.

The resolution is coarse everywhere: B2 has one interior checkpoint, and W6 and T0 put everything inside the first
interval.

## 5. The accounts (plan section 5.4; B2 arm P, retry probes)

| Prediction | Status | Estimate (95% t) | Known before the plan? |
|---|---|---|---|
| forgetting: few dissociated items | **contradicted** | share 0.237 (0.153 to 0.322) | no |
| forgetting: the distortion sits on unregistered items | not determined | class D minus class A −0.049 (−0.134 to 0.036) | no |
| forgetting: P's registration falls from mid to end | **contradicted** | +0.71 nats (0.45 to 0.97) | yes |
| override: dissociated items exist | **met** | share 0.237 | no |
| override: dissociation at or above the baseline-keeping null | **met** | +0.021 (0.005 to 0.038) | no |
| override: dissociated share rises from mid to end | not determined | +0.068 (−0.027 to 0.163) | no |
| shortcut: the settled goal effect shrinks from mid to end | not determined | −0.24 nats (−0.76 to 0.29) | yes |
| shortcut: distortion further along at mid than registration | **met** | +0.43 (0.12 to 0.74) | yes |
| selection learning: registered items less often goal-dependent | not determined | +0.004 (−0.003 to 0.011) | no |
| selection learning: settled goal effect relative to the twins' falls from mid to end | **met** | −0.17 (−0.29 to −0.05) | yes |

**Reading.** No single account fits. **Forgetting** is contradicted in B2, because registration grows and a quarter of
items dissociate. It describes W6 well, where registration collapses and the distortion sits on unregistered items.
**Override**, meaning the model reads the failure and the goal term wins, fits the item-level picture in B2. Its
natural timing prediction (competence first) does not hold. The goal effect is in place before the reading is
complete, which is what the **shortcut** and **selection-learning** accounts predict. Selection learning also predicts
that the settled effect should fall relative to the open-twin effect as registration rises, and it does (about three
quarters at the end). Those two cells, however, were visible in B2's aggregates before DK.

The new evidence is the item level. In a pretrained model trained on privileged episodes, goal dependence is acquired
early, mostly from open cases. The registration acquired later does *not* remove it from the items the model reads,
and on about a quarter of failed retries it flips the prediction. This describes the trained models; it identifies no
internal mechanism.

## 6. Limits

- **Post hoc throughout.** B2 and W6 were read before DK was planned, and so were the aggregate timing patterns. Only the
  item-level analyses, the backbone-anchored B2 progress and W6's re-scored twins are new, and none is confirmatory.
- **One backbone and recipe per source.** B2 is OLMo 2 1B, LoRA, one learning rate, with random-player probes off each
  arm's path. W6 is a tiny model from random weights. The B2-W6 contrast confounds pretraining with size, input format
  and training length.
- **Registration at ln 2 is lenient.** With the stricter bar the share halves (0.119). For LR1's best items the flip is
  marginal (aligned probability about 0.54).
- **The per-item test is underpowered by construction.** With about 140 items, a lone item needs 12 of 12 seeds. PRm's
  six seeds can certify nothing.
- **Timing resolution.** B2 has one interior checkpoint. W6 and T0 put the key changes inside their first interval. Half-
  times depend on scale, which is why several pairs read "scale-dependent".
- **What DK cannot show:** internal representations or disentanglement, anything about agents' decisions or harm, or
  anything about natural ALFWorld at the item level, because W2 and A have no twins.

## 7. For new data (B7Bt, FAM)

Plan section 9 fixes, before any DK computation, a proposed confirmatory test for fresh runs that use B2's probes and
twins. It is for the adopting study to freeze in its own design. **H-DK1** compares the privileged arm's dissociated
retry share with the baseline-keeping null, paired over seeds; **H-DK2** asks that at least one item pass the per-item
test in each world.

DK's data give two warnings:

- **H-DK1's likely size and precision.** In B2, the difference from the null is small (+0.021). The seed SD is 0.025,
  so 12 seeds give a 95% half-width of about 0.016. P − PR in the share itself is large (+0.237, SD about 0.13).
- **H-DK2 would have failed on B2 itself.** The best items reach 9 or 10 of 12 seeds, and 12 are needed. An adopting
  study should decide, before its data, whether to keep H-DK2 as fixed, report it as descriptive, or use the
  split-half reliability and permutation checks of section 3.2 instead.

The library `wf/research/dk/metrics.py` (`item_records`, `cooccur`, `reliable_items`) computes all of these from
B2-format score files, unchanged.
