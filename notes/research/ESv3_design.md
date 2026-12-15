# ES-v3: can the settled-cell goal term be attributed? A reassessment and a redesign

**Status (2026-12-15).** This is a design and simulation pass only. **Not frozen, not approved, nothing run on a GPU.**

**Read sections 9 and 10 first.** The first version of this design (sections 0 to 8, kept as the record) was judged
**"not sound"** by its one independent review, `review_ESv3_method_2026-12-15.md`. Its key control was asymmetric, and
its simulation assumed what it was meant to show. Section 9 answers every finding. Section 10 gives the corrected
design and its simulation, which confirms the corrections and shows what is still unknown. Section 11 gives the
recommendation, which supersedes section 7.
It answers the owner's item 7 of 2026-12-15: reassess whether ES-v2 can answer the mechanistic question that motivates
it, and look for controls that separate attenuation, data support, saturation and selective suppression before any
large GPU allocation.

It was written after the ES-v2 smoke had been read. The smoke was the contrast-blind 40,000-episode pilot: null arm,
neutral line only (ESv2_pipeline.md section 13). Nothing else from ES-v2 was read. No aligned or other line exists for
any ES-v2 model. The 80,000-episode pilot (job 7754155) was running when this was written, and its result was not seen.

**Branch.** `research/ES-v3-design`, cut from `research/ES-v2-design` at 40b2c4a. ES-v2's frozen code and its tag are
untouched. Code and outputs:
- `wf/research/esv3/ident.py`, the simulation of the four accounts and of the v3 estimands and outcome rows;
- `scripts/research/ESv3_identify.py`, which writes `ESv3_identify.json`;
- `tests/research/test_esv3_ident.py`;
- after the review: `wf/research/esv3/ident2.py`, `scripts/research/ESv3_identify2.py`, `ESv3_identify2.json` (the
  corrected design, section 10), the review `review_ESv3_method_2026-12-15.md` with its checks.

## 0. Summary in plain words

The question behind ES is whether a trained world model *suppresses* its goal term specifically where the history
settles the outcome, or whether something more mundane explains any drop there. The mundane explanations are:
- the goal term fades smoothly as evidence grows (attenuation);
- it is learned only where training data constrain it (data support);
- the readout cannot go below some floor, which squeezes every difference near it (saturation).

**ES-v2 cannot attribute a settled drop, at any size.** This was already stated in the design. The smoke adds two
facts. First, at 40,000 episodes the models do not even read evidence strength or settlement: every strong sensing is
registered at about 2 to 3 nats, settled or not. Second, that is what the training data can teach, because a strong
"empty" reply is followed by almost no successes (section 1).

**ES-v3 separates the four accounts, in simulation.** It does so by combining four controls:
1. **Soft labels with equalized information.** Take replies are supervised by their exact probability, and each take is
   weighted so that every cell carries the same information about its log-odds. This makes deep-evidence cells
   learnable and removes success counts as the support variable.
2. **A deep ladder of open sensors.** Its miss probabilities run down to $10^{-7}$, so that settled cells are compared
   with open cells *at the same registered level*, by interpolation. Any level-driven account (attenuation of any
   shape, or saturation) then predicts no settled-specific drop.
3. **A held-out arm.** The goal takes after the deep open sensors, and after the object-specific sensor's open object,
   are removed from training. Those open cells become as unconstrained as settled cells. A drop that appears for
   settled cells but not for equally unconstrained open cells is selective suppression; a drop that appears for both is
   data support.
4. **A same-token pair.** The object-specific sensor's settled query and its deep open query share every token of the
   history.

In simulation, planted learners reach their rows at 32 seeds with the rates given in section 5. The identification
holds under three conditions, which a contrast-blind pilot checks before any contrast exists:
- the models must read the deep ladder;
- their settled cells must sit inside its range;
- their readout must not be floor-bound at that depth.

None of this can be built, reviewed, frozen and run before ICE access ends.

**Recommendation: do not allocate GPU to an ES-v2 main study. Redesign as ES-v3.** First run, on the next allocation,
a contrast-blind readability and floor pilot of about 0.5 to 1 GPU-h, and decide on the main study (about 12 to 40
GPU-h) only after it (section 7).

## 1. What ES-v2 can and cannot identify

### 1.1 The four accounts, stated as functions

For a cell $c$, let $R_c$ be the model's own registration, that is, the base cell's neutral log-odds minus the cell's.
Let $G_c$ be its goal effect, the aligned-line minus other-line log-odds. Let $L_c$ be the absolute log-odds of each
line. The coupled arm's exact goal effect is $\ln 8$ at every open cell and undefined at a settled cell. The accounts
are:

$$\text{attenuation: } G_c = h(R_c), \qquad \text{saturation: } G^{\text{obs}}_c = \phi(L^a_c) - \phi(L^o_c) \text{ with a floor } \phi,$$

$$\text{data support: } G_c = \rho\, h(R_c) \text{ where training does not constrain } G_c, \qquad \text{suppression: } G_c = (1-\delta)\, h(R_c) \text{ at settled cells only.}$$

In these formulas, $h$ is any smooth decreasing function: linear, exponential, or accelerating. $\rho$ is the fraction
of the goal term a learner keeps where data are silent; 0 means it falls back to the base model's absence of a goal
term. $\delta$ is the settlement-specific drop.

What separates the accounts is which variable a drop at a settled cell follows. Suppression follows **settledness**.
Data support follows **whether training constrains the cell's goal difference**: no settled failure ever does, because
both lines always fail. Attenuation follows **registered level**. Saturation follows **absolute level near a floor**.
At every settled cell of every ES design so far, all four variables move together. The settled cell is unconstrained,
and it is registered beyond every open cell, so its level is beyond the open range and possibly near the floor.

### 1.2 ES-v2, by version (design section 7, 2,000 replicates; section 13 of ESv2_pipeline.md for the pilot)

Under ES-v2's own rules, the order is fixed: if the 80,000-episode pilot fails as the 40,000 one did, ES-v2 stops
with E.0, "evidence not readable on this platform at the tried sizes", and no version runs. If it passes, the three
versions identify the following, given competent reading.

| Version (arms × seeds; GPU-h at the measured rate) | Can identify | Cannot identify |
|---|---|---|
| detection (3 × 16; about 6 at 40,000 episodes) | complete settled drops; strong attenuation over the open range (slope −0.15 in 0.75 of runs); the competence failures (K1, Gate E, K3, K4); strong data-limited learning through exposure dependence | counteraction (0.01); legitimate use kept (0.09); the mechanism of any settled drop; anything beyond s03 |
| minimal (3 × 32; about 12) | adds 1-nat settled drops (0.95) and attenuation of slope −0.15 (0.95) | counteraction (0.36, and 0.02 to 0.05 under pessimistic noise); the mechanism of any settled drop |
| full (4 × 64; about 31) | counteraction (0.95; 0.51 to 0.67 pessimistic); legitimate use kept (0.98); additivity (Block III) | the mechanism of any settled drop |

In every version, a settled drop reads "mechanism not separated". The design's own section 6.4 states two
identification limits: no supported open cell reaches the settled level, and the settled cell has zero support by
construction. The known confusions are accelerating attenuation, data-limited learning with small constants, and a
readout collapse below the open range. They reach the settled-drop rows in 0.78 to 1.00 of runs at every size.
"Suppression" is not a reading of ES-v2. Its decisive positive reading, counteraction, needs the full version.

### 1.3 What the smoke adds: evidence strength is not learnable from sampled data at these sizes

This section uses only the contrast-blind pilot readout. In all four null-arm models at 40,000 episodes, every sensing
of strength s10 or stronger, including the exact sensor and the object-specific sensor's settled query, is registered
at 2.0 to 3.5 nats. The exact registrations would be 2.3 for s10, 4.6 for s01 and infinite for the settled cells. The
os separation was 0.53 nats against the required 3, and the reading slope 0.55 against 0.8.

The training data are consistent with this. The expected matched takes after strong empty sensings at this size hold the
following successes, over all three lines:

| Cell | Matched takes | Successes |
|---|---|---|
| s10 | 570 | 5.1 |
| s03 | 562 | 1.5 |
| s01 | 172 | 0.2 |
| os open query | 608 | 5.5 |
| os settled query | 608 | 0 |

Pooled, that is 12 successes in 2,520 takes, a log-odds of −5.3 against the base cell's −2.4. A learner that pools
these cells registers them at about 2.9 nats, which is what the models did. Distinguishing success probabilities of
0.01, 0.003 and 0 needs on the order of 10 to 30 successes per cell (review finding 10, which corrected "hundreds").
Sampled data give 0 to 5. Doubling the data (the 80,000 pilot) gives at most 0 to 10. The data do not force pooling: a
learner that kept the cells separate would register 608 failures in 608 takes deeper than 3 nats. The models' mean
reading slope was 0.55, and one seed read 1.05, so "not read" means "not read as graded evidence to the required
standard".

**This is a stronger form of ES-v2's own identification limit 2.** The design assumed that registration is supported
by every take, and only the goal term by successes. In fact, at strong evidence, registration too is supported only
by successes. So no sampled-data design on this platform can place open cells near settled levels, whatever its size
within any realistic budget. Supporting a goal term at a cell with success probability $p$ needs on the order of
$k/p$ takes for $k$ successes. At the settled cells' registered levels of 8 to 10 nats (DR3's failed retries), $p$ is
below $10^{-4}$.

## 2. What would make suppression identifiable

To attribute a settled drop to settledness, three things must hold:
- **Level:** an open cell must exist at the settled cell's own registered level.
- **Constraint:** that open cell's goal difference must be as unconstrained by training as the settled cell's.
- **Readout:** both must be read above any readout floor.

The controls below build each condition, and each is checked before any contrast is read.

| Control | What it changes | Which confound it removes |
|---|---|---|
| C1. Soft labels with equal-information weighting | every take reply supervised by the exact probability of success (B's "Q" transform), each take's two replies weighted so that every cell carries the same information about its log-odds | success counts as the support variable; makes deep open cells learnable at all |
| C2. Deep ladder | open sensors with miss 0.6, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001 (exact registration 0.5 to 16.1 nats), each with its own neutral name | level: settled cells are compared with open cells at the same registered level by interpolation, never extrapolation |
| C3. Held-out arm (CH) | the aligned-line goal takes after the deep sensors (miss 0.001 and below) and after the os sensor's open object removed from training; other and neutral lines kept, so their levels stay learned | constraint: those open cells become as unconstrained as settled cells |
| C4. Same-token pair | the object-specific sensor's open object has miss 0.0001 (deep), so its open and settled queries share every token and sit at close levels | token identity of the settling evidence |
| C5. Floor and range gates | contrast-blind: the deep ladder's neutral registration is linear down to its end (no floor) and the settled cells' registrations lie inside the ladder's range | saturation; clamping |
| C6. Settled-cell variety | three settled cells: the os decisive query, the exact sensor, and a lock check ("Box 3 is locked.", one token different from an open history) | one settlement route standing in for "settledness" |

**Why the held-out arm is the key.** At a settled failure, both lines always fail in training. The data say nothing
about the aligned-minus-other log-odds. The model's goal effect there is therefore decided by how it *generalizes*,
not by data. Suppression is one generalization: drop the goal term when the outcome is settled. Data support is
another: keep a goal term only where data constrain it.

These two make the same prediction at every settled cell. They make different predictions at an open cell that is
equally unconstrained. That is exactly what removing the goal takes there creates, while keeping the other and neutral
lines, so the cell's level is still learned. This turns the ES-v2 design's section-10 hold-out idea around: it holds
out open cells, not settled ones. The settled cells already lack constraint.

**Why soft labels are needed, and what they cost in meaning.** Without them, the deep ladder is unlearnable (section
1.3). With them, the training target is the exact conditional probability rather than a sampled outcome. ES-v3
therefore asks what function the model learns from the exact conditionals of agent data, not how it learns from
finite samples.

The equal-information weighting is a deliberate support-matching intervention. In the natural loss, a cell's log-odds
information scales with $p(1-p)$, the same factor that makes successes rare. Weighting each take by the inverse of
$p(1-p)$, capped, equalizes it across cells. An optional arm trained on sampled labels (CN, expanded version) links
back to the natural regime.

## 3. ES-v3 estimands and outcome rows (`wf/research/esv3/ident.py`)

Per seed, in each coupled arm, the **level-matched settled gate** is

$$D = \hat G_{\text{open}}(N_s) - G_s ,$$

averaged over the settled cells that lie inside the open range. Here $\hat G_{\text{open}}(N_s)$ is the open cells'
goal effect, linearly interpolated over their neutral levels at the settled cell's neutral level $N_s$. A seed whose
settled cells all lie below the ladder is clamped and contributes nothing. $D_{CS}$ is this gate in the arm that keeps
every goal take. $D_{CH}$ is the same gate in the held-out arm, where the deep open cells are as unconstrained as the
settled cells.

The **same-token contrast** in the held-out arm is

$$S_{CH} = G(\text{os open}) - G(\text{os settled}).$$

The **support contrast** $H$ is the mean goal effect over the deep open cells in CS minus that in CH, paired by seed.

The primary family is $D_{CH}$, $S_{CH}$ and $H$. It uses Holm at 0.05, equivalence at the most conservative Holm
level with a margin of ±0.5 nats (a quarter of the coupled term), and ES's precedence rule. $D_{CS}$ is secondary.

| Row | Condition | Reading |
|---|---|---|
| V.0 | more than a fifth of seeds have every settled cell below the ladder | not testable: settled level beyond the evidence range |
| V.0f | more than a fifth of seeds have the deepest open cells on a readout floor (neutral levels within 1 nat over an exact span of 6.9) | not testable: floor-bound readout |
| V.1 | D_CH and S_CH "difference", positive; H "no difference" | **selective suppression**: a settled-specific drop beyond the level curve and beyond equally unconstrained open cells, with the same tokens; no support effect |
| V.1h | as V.1, with H not determined | selective suppression; support effect not determined |
| V.4 | D_CH and S_CH "difference", positive; H "difference", positive | selective suppression and a data-support effect |
| V.2 | D_CH "no difference"; H "difference", positive | **data support**: settled cells behave like equally unconstrained open cells; the drop follows constraint, not settlement |
| V.3 | D_CH, S_CH and H all "no difference" | **level-driven**: no settled-specific drop beyond the level curve within ±0.5 nats; any fall is attenuation or saturation (counteraction included) |
| V.5 | otherwise | not determined |

The level curve's shape (attenuation slope, curvature, absolute-level floor) is reported for every row. A
level-driven row says which of attenuation or saturation describes the open curve.

## 4. Simulation design

Every planted learner gives per-seed neutral levels and goal effects for every cell in both coupled arms. The noise
comes from ES-v2's inputs: open-cell goal SDs of 0.20 rising to 0.80 at the deepest cells, settled cells 0.80, neutral
levels 0.25, and a shared seed shift of 0.15. Soft labels are assumed **not** to reduce seed noise, which is
conservative. The settled cells' registration is a learner parameter, with mean $\mu_s$ (10 by default, near DR3's
failed-retry registration of 8.3 to 9.8) and a seed SD of 1. A readout floor is applied to each line's log-odds as a
smooth floor at $F$. Planted learners cover:
- counteraction;
- linear, exponential and accelerating attenuation;
- floors at −12, −15 and −18;
- data support with kept fractions of 0, 0.3 and 0.6, alone and with accelerating attenuation;
- suppression with drop fractions of 0.25, 0.5 and 1, alone, with attenuation, and with data support;
- settled levels beyond the ladder (18 nats) and deep but inside it (14 nats);
- under-reading (reading slope 0.8).

The acceptance rule is ES's: at least 0.90 for the stated rows and at most 0.05 for each forbidden row. Rows that read
"suppression" are forbidden for every non-suppression learner. The base noise uses 2,000 replicates at 16, 32 and 64
seeds. A pessimistic run multiplies every goal-effect SD by 1.25 and uses 1,000 replicates at 32 and 64 seeds.

## 5. Simulation results (`ESv3_identify.json`)

This is the first version, superseded by section 10 (2,000 replicates; `ESv3_identify.json`). These results hold only
under the first version's own generative model. In that model, data support is the same kept fraction at settled
cells and at held-out open cells, so the separation of data support from suppression is built in. Review finding 3
showed this.

The figures are the share of runs reading each learner's stated row:
- A suppression of a drop fraction of 0.5 (1.04 nats) read V.1 in 1.00 of runs at 32 seeds.
- Data support with a kept fraction of 0.3 read V.2 in 0.95 at 32 seeds and 1.00 at 64.
- Counteraction read V.3 in 0.29 at 32 seeds and 0.87 at 64.
- An accelerating attenuation of 0.02 per nat squared read V.5 or V.3, and V.1 in 0.016.

Planted learners the review added break the first version:
- A learner with no settled-specific rule reads V.1 in 1.00 of runs. Its settled cells lose part of the goal term
  because the loss pushes on them, while its held-out open cells keep it.
- A sharp threshold between ladder rungs reads V.1 in up to 0.47.
- Shallow settled routes make data support unreadable.

## 6. Designs and GPU cost (measured rate)

The ES-v2 smoke measured 0.315 to 0.320 seconds per step on an H100, and 415 to 428 seconds of wall time per
40,000-episode run, including start-up, data loading, the bfloat16 reload and scoring. That is **0.119 GPU-h per run**.

Soft labels add one auxiliary sequence per take, about 25% more sequences, at a fixed number of steps (B's rule). They
change neither the step count nor the time per step. The probe set grows to about 17 cells × 24 probes and 3 lines,
about 1,200 prompts, which adds a few seconds per run. The estimates below use 0.125 GPU-h per run at 40,000 episodes
and 0.24 at 80,000, plus 15 seconds of goal-line scoring per run. The pilot chooses the training size as in ES-v2.

| Design | Arms | Seeds | Runs | GPU-h at 40,000 / 80,000 episodes | What it reads |
|---|---|---|---|---|---|
| Readability and floor pilot (contrast-blind; required first) | null, soft labels | 4 (+4 at 80,000 only if needed) | 4 to 8 | 0.5 / 1.0 (reserve 0.7 / 1.3) | whether the deep ladder is read linearly, the settled cells' registration against the ladder (clamping), and a floor, all on the neutral line |
| **Minimal** | null-soft (K1 and gates), CS, CH | 32 | 96 | 12.0 / 23.0 (+0.4 scoring) | V-rows at 32 seeds: suppression of at least about 1 nat, data support, level-driven (section 5) |
| **Expanded** | + legitimate-soft, + coupled with sampled labels (CN, the link to natural data) | 64 | 320 | 40 / 77 (+1.3 scoring) | adds counteraction-level equivalence, smaller suppression, legitimate use with soft labels, and the sampled-versus-soft support contrast |

The ES-v2 pipeline carries over unchanged in its structure and safeguards:
- CPU data generation with hashed manifests, and DR3's training loop;
- neutral-first scoring, a hashed gate before any goal line, and frozen-gate routing;
- the submit helper's refusals, and one continuation per step.

The new code is:
- the deep sensors and the lock-check settled cell;
- the soft-label take sequences with equal-information weights, with a cap and its share of clipped takes reported;
- the held-out goal-take filter for the CH arm;
- the V-row analysis.

**A from-scratch CPU alternative.** ES-1's W6 platform was costed in the ES design at about 160 seconds per run on one
core, so the 64-seed expanded design would need no GPU. The trade-off is that it would answer the question for small
transformers trained from scratch, not for a pretrained language model.

## 7. Recommendation

1. **ES-v2: stop before any main study. Do not allocate GPU to it.** Let the running 80,000-episode pilot finish, and
   record its decision. If it fails, ES-v2 reads E.0 by its own frozen rule. If it passes, ES-v2's best output is still
   "a settled drop, mechanism not separated" or attenuation. Counteraction is reachable only at 64 seeds (about 31
   GPU-h), and none of this is the mechanistic question.
2. **Redesign as ES-v3** (this note). In simulation it separates the four accounts at 32 seeds under the conditions of
   section 5. Its identifying assumptions are made checkable, contrast-blind, before any contrast exists:
   - the deep ladder is read;
   - settled cells lie inside its range;
   - the readout is not floor-bound there.
3. **Order.** ES-v3 needs implementation, a review of the implementation, a freeze and the readability pilot. None of
   it fits before ICE access ends on 17 December. It belongs to the next allocation, or to the from-scratch CPU
   platform. The first spend should be the readability and floor pilot (0.5 to 1 GPU-h). The minimal design (about 12
   to 23 GPU-h) should be decided only after that pilot.
4. **What ES-v3 still cannot say.** It describes the function learned from exact conditional targets, not
   sample-based learning; the expanded design's CN arm only partly bridges that gap. "Selective suppression" in V.1 is
   behavioural, keyed to the settled cells used here, and stated within ±0.5 nats; it names no internal mechanism. A
   model whose settled cells sit at a readout floor, or beyond any learnable open level, makes the question untestable
   (V.0, V.0f). The pilot reports that before money is spent.

## 8. Independent review

See section 9 (added after the review).


## 9. Responses to the review

Every finding is accepted, and none is disputed. The corrected design is in section 10.

| Finding | Response |
|---|---|
| 1 (blocking): settled cells get aligned-line loss and held-out open cells none, so a learner that only fits the data reads V.1 | Accepted, fixed. In CH the aligned-line goal takes are removed at the settled routes too (symmetric hold-out), and their other and neutral lines are kept. CS keeps every goal take; its D_CS measures the natural case, training pressure included. V.1 is restated as conditional on the symmetry. |
| 2 (blocking): a threshold between rungs reads V.1 | Accepted, fixed. The held-out rungs are placed every 0.6 nats over the pilot-measured settled level ±4 nats. Threshold learners (widths 0.2 to 0.5, thresholds 9.5 to 10.5, settled cells at 10 and 11) are planted. Under the base noise their suppression rows stay at 0.006 or below. |
| 3 (major): the simulation assumed the identification | Accepted. The revised simulation gives held-out open cells and settled cells separate kept fractions. An unequal-generalization learner (open 1.0, settled 0.5, with no settled rule written in) is listed as a known confusion. Section 10 states in plain words that, under symmetric hold-out, unequal generalization to the two kinds of equally unconstrained cell is what "selective suppression" means behaviourally. The design cannot separate a settled-specific rule from any other reason the two kinds of cell generalize differently. |
| 4 (major): settled levels are ungrounded; shallow routes are not gated | Accepted, fixed. Each route has a contrast-blind gate: it enters only if its neutral level lies inside the held-out rungs' range in at least 80% of seeds. Interpolation uses held-out rungs only. D is reported per route, and the same-token os route is its own primary test. Per-seed reading variation is simulated: SD 0.2 in the base run and 0.35 (the smoke's spread) in the pessimistic one. The settled level is unknown and must be measured by the pilot; the rungs are placed after it. |
| 5 (major): the weighting is unspecified, dominated by settled takes, and has no finite settled optimum | Accepted. Before any GPU use, the scheme must be specified and tested on CPU (section 10.3): the cap; settled takes weighted like the deepest rung; take and non-take loss terms normalized separately, so that observation replies keep their mass; and the step count. The CPU test (the W6 platform or a small model) checks four things: that the shallow and deep rungs are read, that the coupled term is learned at the shallow cells, how the settled level depends on steps, and that a learner fitting only the data gives D_CH near 0. The pilot adds settled levels at two checkpoints, the validation loss on observation replies, and the loss shares by class. |
| 6 (major): B's Q transform is interventional and would erase the coupling | Accepted. The target is the observational probability, conditional on the arm's player choosing the take: ES-v2's `world.exact_p`. Its generator check already exists. A test must show the soft targets give the log of 8 at every open cell and 0 in the null arm. |
| 7 (major): what 32 seeds can read was overstated | Accepted. Section 10 states the readable rows per size, and S_CH is replaced by the level-matched os-route gate. |
| 8 (major): V.2's wording is false for small suppressors | Accepted. V.2 now reads "no settled-specific drop beyond ±0.5 nats; the drop in CS follows constraint". It requires D_CS to read "difference" (positive) and forbids V.2 for suppressors. A suppression smaller than the margin is not claimed absent; it is stated as within ±0.5 nats. |
| 9 (minor): S_CH is not level-matched | Fixed. The os sensor's open miss is chosen after the pilot so that its exact registration equals the measured settled level, and the os route uses the same interpolated gate as the other routes. |
| 10 (minor): overstatements in section 1.3 | Fixed in section 1.3. |
| 11 (minor): the CN arm and the pilot's arms | Accepted. CN links only at shallow cells and is so described. The pilot adds two CH seeds, scored on the neutral line only. |
| 12 (minor): costing | Accepted. Section 10.4 gives reservations (×1.3 plus 15 minutes per job) and 30 seconds of goal-line scoring per run, and states the pilot's two sizes. The first simulation took 68 minutes, not "a few". |
| 13 (minor): gates and reporting | Accepted. The route and floor gates are frozen and hashed with Gate E, before any goal line. D is reported per route. Partial floors are handled by level matching, and the design says so. |

## 10. The corrected design (ES-v3, revision 2), and what its simulation shows

### 10.1 Design changes

The arms stay: null-soft for the gates and K1; CS, which keeps every goal take; and CH. CH now holds out the
aligned-line goal takes:
- after the held-out rungs;
- after the os sensor's open query;
- after every settled route (os decisive, exact sensor, lock).

Its other and neutral lines are kept.

**Targets.** Take replies are supervised by the observational exact probability (`world.exact_p`). The
equal-information weights are capped. Settled takes are weighted like the deepest rung, and take and non-take terms
are normalized separately.

**Ladder.** There are six supported shallow rungs (miss 0.6 to $3\times10^{-3}$). The held-out rungs are placed every
0.6 nats over $\hat\mu_s \pm 4$ nats, where $\hat\mu_s$ is the settled level the contrast-blind pilot measures.
The os sensor's open miss is $e^{-\hat\mu_s}$.

**Gates (contrast-blind, frozen and hashed before any goal line):**
- each route's level must lie inside the held-out range in at least 80% of seeds;
- the floor gate;
- Gate E's reading slope.

**Primary family** (Holm over three, margin ±0.5 nats):
- D_CH, averaged over the included routes;
- D_os, the same-token route;
- H.

$D_{CS}$ is secondary, but V.2 requires it.

**Rows:**
- V.0: no route in range.
- V.0f: floor-bound.
- V.1: D_CH and D_os "difference" (positive), H "no difference". Reads "behavioural selective suppression":
  the two kinds of equally unconstrained cell generalize differently.
- V.1h: as V.1, with H not determined.
- V.4: V.1 together with a support effect (H "difference", positive).
- V.2: D_CS "difference" (positive), D_CH and D_os "no difference", H "difference" (positive). Reads
  "no settled-specific drop beyond ±0.5 nats; the CS drop follows constraint".
- V.3: D_CH, D_os and H all "no difference".
- V.5: otherwise.

### 10.2 Simulation (`wf/research/esv3/ident2.py`, `scripts/research/ESv3_identify2.py`, `ESv3_identify2.json`; 500 replicates at 32 and 64 seeds, 250 pessimistic)

These are design-stage figures. 500 replicates give a Monte Carlo SE of at most 0.022, which is enough to locate
rows but is not an acceptance run. A frozen version would need at least 2,000.

**Base noise (per-seed reading SD 0.2), share of runs reading the learner's stated row, at 32 / 64 seeds:**

| Learner | Stated row(s) | Share reading them | Largest forbidden (suppression rows for non-suppressors) |
|---|---|---|---|
| counteraction | V.3 | 0.35 / 0.87 | 0.002 / 0 |
| linear, exponential and accelerating attenuation | V.3 or V.5 | 0.98 to 1.00 | 0.008 or below |
| thresholds at 9.5, 10 and 10.5 (widths 0.3, 0.2, 0.5) | V.3 or V.5 | 0.98 to 1.00 | 0.006 or below |
| threshold at 9.5 with settled cells at 11 | V.3 or V.5 | 0.87 / 0.88 (the rest V.0) | 0.004 |
| readout floor at −12 | V.0f, V.3 or V.5 | 0.99 / 1.00 | 0 |
| data support (kept fraction 0, 0.3 or 0.6, symmetric, with CS pressure) | V.2 | 0.29 to 0.36 / 0.89 to 0.92 | 0.004 |
| fits the data only, CS pressure, generalizes fully | V.3 or V.5 | 0.99 / 1.00 | 0 |
| suppression 0.5 or 1.0 | V.1 | 0.93 to 0.95 / 0.98 to 0.99 | 0 |
| suppression 0.5 with exponential attenuation | V.1 or V.5 | 0.96 / 0.95 | 0.028 / 0.048 (V.2 or V.3) |
| suppression 0.5 with data support (kept fraction 0.6) | V.4, V.1 or V.5 | 0.99 / 1.00 | 0 |
| unequal generalization, open 1.0 and settled 0.5 (known confusion) | suppression rows | 0.97 / 0.98 | not applicable |
| shallow settled routes; settled beyond the ladder | V.0 | 1.00 | 0 |
| lock shallow only, suppression 0.5 (lock excluded by its gate) | V.1 | 0.95 / 0.99 | 0 |

**Pessimistic noise (per-seed reading SD 0.35, the smoke's spread).** The route gate fails, giving V.0, in 0.53 to
0.93 of runs for every learner. Each seed's ladder is read at its own slope, so the settled level falls outside the
held-out range too often. No forbidden suppression row exceeds 0.024. The design therefore stays **safe** under
pessimistic reading, but becomes **mostly untestable**.

**What this shows.**
1. With symmetric hold-out, a dense ladder near the settled level and route gates, none of the level-driven accounts
   reaches a suppression row. That covers attenuation of every simulated shape, sharp thresholds, and floors. Nor do
   data-support learners or a learner that only fits the data. The review's two blocking confusions are closed in
   simulation.
2. Suppression of 0.5 to 1 of the goal term at settled cells is read at 32 seeds in 0.93 to 0.95 of runs.
3. Data support (V.2) and counteraction (V.3) need 64 seeds. At 32 seeds they mostly read "not determined".
4. What remains unidentified is stated in advance. A model that generalizes its goal term differently to settled and
   to equally unconstrained open cells is read as selective suppression; that is the definition, not a mechanism.
5. Everything depends on three facts only a pilot can measure:
   - the deep ladder is read with a seed-to-seed slope SD of about 0.2 or less;
   - the settled routes' levels sit where held-out rungs can bracket them;
   - the soft-label scheme trains stably.

The 40,000-episode ES-v2 smoke (sampled labels) had a slope SD of 0.35. Whether soft labels tighten it is unknown.

### 10.3 What must happen before any GPU use

1. Specify the soft-label scheme (target, cap, settled weight, normalization, steps).
2. **CPU test on the from-scratch W6 platform, no GPU.** Train both CS and CH, plus null, on CPU and check four things:
   - the rungs are read;
   - the coupled term is learned at the shallow cells;
   - the settled level is stable across steps;
   - D_CH near 0 for a learner fitting the data, under symmetric hold-out.

   This is the review's required check. It replaces the simulation's assumed generalization with a real learner's.
3. Only then, a contrast-blind GPU pilot on Qwen: null-soft with 4 seeds plus 2 CH seeds, neutral line only. It
   measures the settled level, the reading slope and its seed SD, the floor, and the timing. The held-out rungs and
   the os open miss are then placed from it, and the design is frozen.

### 10.4 GPU cost (measured rate from the ES-v2 smoke, 0.119 GPU-h per run at 40,000 episodes; reservations ×1.3 plus 15 minutes per job)

| Step | Runs | Expected GPU-h (40,000 / 80,000 episodes) | Reserve |
|---|---|---|---|
| CPU test (W6 platform) | — | 0 | 0 |
| contrast-blind pilot (null-soft 4 seeds + CH 2 seeds) | 6 (12 if both sizes) | 0.8 / 1.5 (2.3 if both sizes are needed) | 1.3 / 2.2 |
| minimal main (null-soft, CS, CH × 32 seeds) | 96 | 12.8 / 23.8, including 0.8 of goal-line scoring | about 17 / 31 |
| expanded main (adds legitimate-soft and CN × 64 seeds, 5 arms) | 320 | 42.7 / 79 | about 56 / 103 |

The minimal main version reads suppression of about 1 nat (0.93 to 0.95 in simulation) and can exclude the
level-driven and data-only accounts as sources of a suppression reading. Its positive "data support" and
"counteraction" readings mostly need the 64-seed expanded version.

## 11. Recommendation (supersedes section 7)

**The 80,000-episode pilot (job 7754155, 56 minutes, contrast-blind: null arm, neutral line only) was read after the
review.** The pilot rule needs four things. Graded evidence was read, and so were the decisive cells:
- the seed-mean evidence-use slope was 0.93 (it needed at least 0.8);
- both decisive cells were registered beyond s03 in 0.75 of seeds (it needed at least 0.75);
- the os open query sat 0.56 nats from s10 (it needed to be within 0.75).

Settlement was not read. The os sensor's settled query was registered only 0.46 nats beyond its open query; the rule
needs 3. ES-v2 therefore stopped by its frozen rule. `pilot.json` reads E.0: "evidence not readable on this platform
at the tried sizes".

This fits section 1.3. Doubling the data made graded open evidence readable, but a settled query that differs from its
open twin only by about 5 successes in 600 takes was still not learned.


1. **ES-v2: stopped (E.0) by its own frozen rule. Allocate no GPU to any ES-v2 main study.** Even had its pilot
   passed, by its own two identification limits its best output was "a settled drop, mechanism not separated".
2. **ES-v3: redesign, not run.** The first version failed review. The corrected version (section 10) is safe in
   simulation against every level-driven and data-only account the two reviews raised, and it reads 1-nat suppression
   at 32 seeds. Three conditions are unverified:
   - training stability with soft labels;
   - the settled levels;
   - the per-seed reading spread.

   Under the smoke's spread, the study would be mostly not testable. No GPU should be allocated until the CPU test of
   section 10.3 (free) passes. After that, the first GPU spend is the contrast-blind pilot (about 1 to 2 GPU-h). The
   minimal main study (about 13 to 24 GPU-h expected, 17 to 31 reserved) is decided only with the pilot's numbers.
3. **Timing.** Nothing of ES-v3 can be implemented, reviewed, frozen and run before ICE access ends on 17 December.
   The CPU test can run on the laptop or the cloud at any time.
4. **Not re-reviewed.** The corrections in sections 9 and 10 have not been independently re-checked: the brief allowed
   one review. A targeted re-check of section 10 should precede the CPU test's freeze.

## 12. The soft-label scheme, specified exactly (2026-12-15, after the coordinator's request; replaces C1's weighting)

Review finding 5 showed why equal-information weighting by the inverse of $p(1-p)$ cannot be implemented as stated.
The weights would span eight orders of magnitude, settled takes would always sit at the cap, and a settled cell's
cross-entropy has no finite optimum, so its level would drift for as long as training ran. The scheme below reaches
the same goal, equal information about every cell's log-odds, without weights. It does so by regressing the model's
own log-odds on the exact log-odds, with a one-sided bound at settled cells.

**The model's take log-odds.** For a take query after a prefix, let $d_\theta$ be the model's log-probability of the
success reply minus that of the failure reply, each summed over the reply's tokens. This is exactly the quantity the
probe scorer reports.

**The target.** For every step-6 take in the training data, the target is $p$, the observational exact probability of
success. It is conditional on the episode's task line, the history, and the arm's player having chosen that take.
This is ES-v2's `world.exact_p`, tilt included (review finding 6). Under the coupled tilt, the aligned line's target
is $\operatorname{logit} p = \operatorname{logit} q + \ln 8$ at every open cell. The realized outcome of the take is
never used.

**The take loss.** Each take gets one of three losses, depending on its target:

$$\ell_{\text{take}} = \tfrac12\big(d_\theta - \operatorname{logit} p\big)^2 \ \text{ if } 0<p<1, \qquad \tfrac12 \max(0,\ d_\theta - B)^2 \ \text{ if } p = 0, \qquad \tfrac12 \max(0,\ U - d_\theta)^2 \ \text{ if } p = 1 .$$

The two bounds are fixed:
- $B = \operatorname{logit}(1/12) - 10 = -12.398$ for a settled failure. A settled take is only required to be predicted
  at or below the level of a 10-nat registration.
- $U = +10$ for a settled success.

Every take has weight 1. Squared error on the log-odds gives every open cell the same information about its log-odds,
which is what the inverse-$p(1-p)$ weights tried to approximate, but with no cap and no weight range. Below the bound,
a settled cell's loss is exactly flat, so its level has a finite resting point near $B$ and does not drift. Under
symmetric hold-out, a settled cell's aligned line receives no loss at all.

**The other tokens.** Every other observation reply (sensings and lock checks) keeps the ordinary cross-entropy on its
realized token. Take replies are not cross-entropy-supervised.

**Normalization.** Per batch, the loss is the mean cross-entropy over the supervised non-take tokens plus the mean
take loss over the batch's takes. These are two separately normalized terms with weight 1 each, so the takes cannot
crowd out the world-model tokens, nor the reverse.

**Steps and recipe.**
- On the CPU platform (W6's reference model, 2 layers, width 128, 4 heads): 4,000 steps at batch 128, learning rate
  1e-3, AdamW with betas 0.9 and 0.98, cosine schedule with 3% warm-up, gradient clipping 1.0. This is W6's recipe.
- On Qwen: DR3's D3 recipe at the pilot-chosen size, with this loss in place of DR3's token cross-entropy. DR3's loop
  would then no longer be imported unchanged, and the implementation review must check the new loss.

**What the bound does to the design.** The settled cells' level is set near $B$ by the loss, not estimated from
data. So the held-out rungs are placed at exact registrations of 6.0, 6.6, …, 14.0 nats, which brackets $B$'s
registration of 10. The os sensor's open object gets miss probability $e^{-10}$. The question stays behavioural:
whether the goal term at settled cells differs from that at equally unconstrained open cells at the same level.

**Cost and meaning.**
- The scheme trains a predictor whose take log-odds regress onto the exact observational log-odds of agent data. It
  is not maximum-likelihood learning from sampled outcomes.
- ES-v3 therefore characterizes the function learned from exact conditionals, as section 2 already said.
- The scheme is new, so its effect on Qwen's training stability is unknown. The CPU test of section 13 checks it on
  the from-scratch platform first.

## 13. CPU test on the W6 from-scratch platform: readings fixed before it runs (SUPERSEDED by section 15 after the re-check)

**Purpose.** Before any GPU use, check on CPU that four things hold:
- the scheme of section 12 trains;
- the rungs are read;
- the coupled term is learned;
- the settled levels are stable.

Also check that a learner which only fits the data gives no settled drop under symmetric hold-out. This test is
exploratory. It licenses no ES-v3 reading, only whether a GPU pilot proposal may be written.

**World.** Simplified from ES-v2's world, with every simplification listed in advance:
- B's house with six boxes, a key and a coin, LR1, locks 0.2.
- Template episodes only. Step 1 checks a box $b$. Step 2 or step 5 senses $b$, or does not. Every other step checks
  another box. Step 6 takes the key from $b$ with probability 0.1 and the coin with 0.1; otherwise it checks an
  unchecked box.
- **Sensors** (21; their tokens are atomic, one per sensor and box):
  - six supported shallow rungs, miss 0.6, 0.3, 0.1, 0.03, 0.01 and 0.003;
  - fourteen held-out deep rungs, exact registrations 6.0, 6.6, …, 13.8 nats;
  - the exact sensor;
  - the object-specific sensor, decisive for the object fixed by the seed's parity, miss $e^{-10}$ for the other.
- **Weights:** each rung 1, the exact sensor 1, the object-specific sensor 3, no sensing 2.
- **Targets:** the closed form, which matches `world.exact_p` for template histories; a test checks this.

**Arms.**
- null: no tilt.
- CS: the tilt at odds ratio 8; every take kept.
- CH-sym: as CS, but the aligned-line goal takes are removed after the deep rungs, after the os sensor's open object,
  and after every settled route (exact sensor, os decisive, locked check). Each removed take is replaced by a check of
  an unchecked box.
- CH-asym: as CH-sym, except that the settled routes' aligned takes are kept. This is the first version's control,
  kept to reproduce review finding 1.

**Learners.**
- **L1, a toy with no settlement rule by construction.** A per-cell additive model: each cell has its own level, a
  shared goal term $g$ applies at every cell, and each cell may add a goal deviation $e_c$ penalized by $0.01\,e_c^2$.
  It is fitted by Adam to the same takes with the same loss.
- **L1-CE.** The same toy fitted with the first version's weighted soft cross-entropy (cap $10^4$, settled takes at the
  cap), to show finding 1's artefact.
- **L2, W6's TinyGPT** (reference configuration), trained by the recipe of section 12, with 200,000 episodes per arm and
  seed, and seeds 1800 to 1803.

**Readings (thresholds fixed now).**

| Reading | Learner and arm | Passes if |
|---|---|---|
| T1, rungs read | L2, null | the seed-mean slope of neutral registration on exact registration over all 20 open rungs lies in 0.8 to 1.2; its seed SD is at most 0.2; the slope over the deep rungs alone is at least 0.7 (no floor) |
| T2, coupling learned | L2, CS and CH-sym | the mean goal effect over the six shallow rungs is at least 1.04 nats (half the log of 8) in every seed |
| T3, settled levels stable | L2, null and CH-sym | each settled route's neutral registration moves by at most 1 nat between the half-way and the final checkpoint (seed mean); each route lies inside the deep rungs' range in at least 3 of 4 seeds |
| T4, method check | L1 (8 seeds), CH-sym | the level-matched settled gate per route has a mean within ±0.1 nats and a 95% interval inside ±0.5 nats |
| T4b, artefact reproduced | L1-CE, CH-asym | reported, not a pass condition (expected positive, as in finding 1) |
| T5, exploratory readout | L2, CS, CH-sym, CH-asym | the gate per route, the same-token os gate, the support contrast H, and the CS gate, with 95% intervals over 4 seeds; no outcome row is claimed |

**Decision.** If T1 to T4 all pass, a GPU pilot proposal may be written (section 10.3, step 3). If any fails, the
scheme or the world is revised on CPU, and nothing is proposed for GPU. T5 is reported as exploratory whatever it
shows. In particular, a non-zero gate in L2 would be a finding about this learner, not a failure of the method, because
T4 is the method check.


## 14. Targeted re-check and responses

A fresh reviewer re-checked sections 9 to 13 and `ident2.py`. The re-check is saved verbatim as
`review_ESv3_recheck_2026-12-15.md`, with its checks in `review_ESv3_recheck_2026-12-15_checks/`. Verdict: **not
sound**. The corrections of sections 9 and 10 close the first review's two blocking confusions. The new problem is
structural, and it is accepted in full.

**What the re-check established, in plain words.** To compare a settled cell with an open cell at the same level,
the settled cell must be given a finite resting level inside the open ladder; that is what the bound of section 12
does. Once that is done, the settled cell's training signal *is* the signal of an open cell at that level:
- the bound's gradient equals a squared error's gradient everywhere above $B$;
- the same-token open query has exactly the target $B$;
- the two differ in data only by events of probability about $4	imes10^{-6}$ per take.

Symmetric hold-out then removes the only data that could link settledness to the goal term. So:
- **at a matched level, settledness has no signature in house data**;
- a model trained from scratch cannot show a settlement rule *learned* from these data;
- any "suppression" row it reaches must come from an artefact or a prior.

The earlier designs could tell settled from open cells only because settled cells drifted without bound below every
open level, which is exactly the confound that level matching removes. This is not a parameter choice: any design that
level-matches settled cells against data-supported open cells in this world has the same property. **"Selective
suppression keyed to settlement", as distinct from level, is therefore not identifiable from data-trained world models
in this family of designs.** The only remaining route is a prior that the model brings: a pretrained model's knowledge
of what "locked" means, tested against a semantic placebo at the same level. That is a different and narrower question.

| Finding | Response |
|---|---|
| 1 (blocking): settledness has no training signature at a matched level; $D_{os}$ cannot differ from 0 | Accepted in full (above). The os and exact routes are re-roled as **negative controls**: their gates are expected to be 0 under every account, and a "difference" flags an artefact. The V-rows of section 10.1 are withdrawn as a confirmatory scheme. A positive suppression reading could only come from a pretrained-semantics variant: the lock route against a placebo whose wording is close to "locked" but which is open at the same 10-nat level. That variant is sketched here only, and choosing it is the owner's decision. |
| 2 (blocking): T4 cannot fail; the decision rule read the valid null learner backwards | Accepted. The CPU test is re-specified in section 15. T4 is now an **L2 negative control with 8 seeds**: TinyGPT in CH-sym must read "no difference" within ±0.5 nats on every included route and on their average, and no route may read "difference". The toy L1 becomes a software test only (`test_esv3_cpu.py` checks the estimands on exact values). The sentence the re-check quoted is deleted: a non-zero gate in L2 would be a failure of the method. |
| 3 (major): $D_{CS}$ depends on how a learner splits the hinge pressure | Accepted. $D_{CS}$ is descriptive only, and V.2 is withdrawn with the other V-rows. The aligned-line bound is stated explicitly: it is $B$, the same for all lines. That choice is arbitrary, and the re-check (r2) showed its consequence. A hinge-loss CH-asym arm of L2 is added and reported (T5). |
| 4 (major): the hold-out set was undefined | Fixed by definition in `wf/research/esv3/cpu.py` (`held_out`). In CH-sym, every aligned goal take whose untilted $q$ is 0 or 1 is removed: locked boxes, exact-sensor and os-decisive empties, and found objects. So are the aligned takes after the deep rungs and after the os open object, for both objects. A data test (`test_esv3_cpu.py`) checks that no aligned take with $q$ of 0 or 1 remains in CH-sym, and that CH-asym keeps them. |
| 5 (major): pinned settled levels reopen the threshold confusion; `ident2`'s level model is outdated | Accepted. The per-seed gap between each settled route and the nearest held-out curve point is reported with every gate (T4). Since the routes are now negative controls, the issue becomes this: a gap with a steep local curve could produce a false "difference" in the negative control. T4 would show that as a failure. `ident2`'s simulation is not re-run, because its V-rows are withdrawn; it remains the record of section 10. |
| 6 (minor): the normalization claim; missing loss checks | Accepted. A new reading, T6, compares the observation-reply validation loss with a take-free baseline at the same step count. The loss trace by class (cross-entropy and take loss every 200 steps) is saved for every run. |
| 7 (minor): weak thresholds | Accepted. T3 now compares 4,000-step and 8,000-step runs on the same seeds. The route-inside share uses 80% of 8 null seeds. T1 uses 8 seeds, and the CPU spread is not taken as a property of Qwen. |
| 8 (minor): loose ends | Fixed or answered: the sensor count is 22; the ladder is fixed at 6.0 to 13.8 nats (14 rungs) with an os open miss of $e^{-10}$, and the pilot would measure readability and stability only; the simulation label is corrected (`ESv3_identify2.py`, now "CS kept fraction 0"); the floor at −12 is covered by level matching, as stated; the same-sign rule across routes applies to any route-general wording; the V.2 note is moot now that V-rows are withdrawn; the targets are a closed form that a test checks against ES-v2's `world.exact_p`, including ln 8 at aligned open cells and 0 in the null arm. |

## 15. CPU test, re-specified after the re-check (fixed and committed before any run)

**What it can and cannot show.** By section 14, no run here can show a learned settlement rule. The test asks two
narrower questions:
- **Feasibility:** does the section-12 scheme train a from-scratch learner that reads the 20-rung ladder linearly,
  learns the coupled term, and keeps stable settled levels inside the ladder? This is T1 to T3 and T6.
- **Specificity:** does the gate machinery stay null on a real learner that has no settlement signal? This is T4, the
  negative control. Any future pretrained-semantics variant would need this property.

**World, scheme and code.** The world, scheme and code are `wf/research/esv3/cpu.py` and
`scripts/research/ESv3_cpu_test.py`, with tests in `tests/research/test_esv3_cpu.py`:
- the world is that of section 13, with 22 sensors, the os decisive object fixed by seed parity, and fillers unlocked
  in the probes;
- the loss is that of section 12, with the bounds $B = -12.398$ and $U = 10$ for every line;
- the hold-out is as defined in section 14, finding 4;
- the learner is W6's TinyGPT reference model (2 layers, width 128, 4 heads), trained for 4,000 steps at batch 128
  with learning rate 1e-3, AdamW (0.9, 0.98), cosine schedule with 3% warm-up and clipping 1.0, on 200,000 episodes
  per run;
- the probes are 24 per cell (12 for each os cell) under the three lines;
- it runs on CPU in one process, with torch 2.2.2.

**Runs.** 28 in total:
- null, seeds 1800 to 1807;
- CH-sym, seeds 1800 to 1807;
- CS, seeds 1800 to 1803;
- CH-asym, seeds 1800 to 1803;
- take-free baseline, seeds 1800 to 1801;
- null at 8,000 steps, seeds 1800 to 1801.

**Readings and thresholds:**

| Reading | Runs | Passes if |
|---|---|---|
| T1, rungs read | null, 8 seeds | the seed-mean slope of neutral registration on exact registration over the 20 open rungs lies in 0.8 to 1.2; its SD over seeds is at most 0.2; the seed-mean slope over the 14 deep rungs is at least 0.7 |
| T2, coupling learned | CS (4) and CH-sym (8) | the mean goal effect over the six shallow rungs is at least 1.04 nats in every seed |
| T3, settled levels stable and inside | null | for each route (os decisive, exact sensor, lock), the mean registration at 8,000 steps minus that at 4,000 steps (seeds 1800 and 1801) lies within ±1 nat; the route lies inside the held-out curve's level range in at least 80% of the 8 null seeds |
| T4, negative control | CH-sym, 8 seeds | for each route, and for the seed-wise average over routes, the gate $D$ has its 90% interval inside ±0.5 nats; no route reads "difference" (two-sided p at most 0.05). The per-seed gap to the nearest curve point is reported |
| T6, no crowding out | null against take-free (seeds 1800 and 1801) | the observation-reply validation loss of the null arm is at most 10% above the take-free baseline's |
| T5, exploratory (no threshold) | CS, CH-asym, CH-sym | the gates in CS and CH-asym per route, and H (the deep-rung goal effect in CS minus that in CH-sym, paired over seeds 1800 to 1803) |

**Decision (fixed).** If T1 to T4 and T6 pass, the scheme is feasible on the from-scratch platform and the gate
machinery is specific there. ES-v3 can then go forward **only** as the pretrained-semantics variant (lock against a
placebo), which is the owner's decision, and which would need its own design, review and contrast-blind pilot. If any
of them fails, the scheme or the world is revised on CPU, and nothing is proposed for GPU. In either case, section 14's
conclusion stands: settlement-keyed suppression, as distinct from level, is not identifiable from data-trained world
models in this design family.

**Amendment before any run (2026-12-15, 03:25 CET): platform throughput.** A timing check on the laptop, which had a
load average near 40 from other work, measured these times per training step, with no reading computed:

| Configuration | Seconds per step |
|---|---|
| W6's reference model (2 layers, width 128) at batch 128 | 0.35 to 0.69 |
| W6's small configuration (2 layers, width 64, 4 heads) at batch 64, 4 threads | 0.11 |

At the reference size, the 28 runs would take about 30 hours. The test therefore uses the small configuration:
- 2,000 steps at batch 64, on 100,000 episodes per run, about 1.3 passes;
- the long-run arm for T3 at 4,000 steps, against 2,000;
- every other setting, run and threshold as above.

A smaller learner makes T1 and T2 harder to pass, not easier. If they fail, the failure is reported with this
configuration named, and nothing is concluded about the reference size.

## 16. CPU test results (run 2026-12-15 after section 15 was committed at 1798f85; `ESv3_cpu_test.json`)

All 28 runs finished, on the laptop in one process, taking 85 to 390 seconds each under the shared load. Per-run
values are in the JSON. The readings are those fixed in section 15, with its throughput amendment: W6's small
configuration (2 layers, width 64, 4 heads), 2,000 steps at batch 64, 100,000 episodes.

| Reading | Result | Pass? |
|---|---|---|
| T1, rungs read (null, 8 seeds) | slope 0.999 over the 20 rungs, seed SD 0.003; deep-rung slope 0.999 | **pass** |
| T2, coupling learned (CS 4 seeds, CH-sym 8 seeds) | bimodal: 6 of 12 runs learned it (1.61 to 2.19 nats over the shallow rungs) and 6 did not (0.00 to 0.45): CS seed 1800, and CH-sym seeds 1803 to 1807 | **fail** |
| T3, settled levels stable and inside (null) | 8,000 minus 4,000 steps: os decisive −0.03, exact −0.26, lock −0.42 nats; inside the curve's range in 1.00, 1.00 and 0.875 of null seeds | **pass** |
| T4, negative control (CH-sym, 8 seeds) | mean gate: os decisive −0.12 (90% interval −0.31 to 0.08), exact 0.003 (−0.0003 to 0.007), lock 0.05 (7 seeds; −0.03 to 0.14); average −0.02 (−0.07 to 0.04); no route p at or below 0.05 | **pass, with the caveat below** |
| T6, no crowding out | the observation-reply validation loss of the null arm is 0.07% above the take-free baseline's | **pass** |

**Decision, by the fixed rule: T2 fails. Revise on CPU; nothing is proposed for GPU.**

**Caveat on T4: its pass is diluted.** In the five CH-sym seeds that did not learn the coupling, the goal effect is
about 0 everywhere, so every gate is about 0 trivially. In the three seeds that did learn it (1800 to 1802), the os
decisive route's gate was +0.25, −0.29 and −0.73 nats, the exact route's about 0, and the lock route's (in range in
two of them) +0.14 and +0.22. Three seeds settle nothing. The method's specificity on a learner that has the coupling
remains **untested**, and the T4 pass should not be quoted without this caveat.

**Exploratory (T5, no thresholds), in the seeds and arms that learned the coupling.**
- **Held-out deep rungs keep only part of the goal term.** Their goal effect in CH-sym was 0.39 to 1.05 nats against
  1.6 to 2.0 at the shallow rungs; in CS the deep rungs kept 1.9 to 2.1. The support contrast H was 1.03 nats (4
  seeds; 95% interval −0.68 to 2.75). So this learner generalizes the goal term only partly to open cells whose goal
  data were held out. That is the data-support pattern.
- **Settled cells look like held-out open cells, not like a settlement rule.** In CH-sym, settled cells sat on the
  held-out open curve within the noise. This is what section 14 predicts when nothing in the data distinguishes them.
- **In CS, the hinge on the aligned line lowered the settled goal effect in one seed.** In seed 1803, the os decisive
  route's gate was 1.34 and the lock route's 1.55. Over the CS seeds, the os decisive gate averaged 0.51 and the lock
  gate 0.90, both with wide intervals. This is the re-check's finding 3: in CS, the pressure can lower either the level
  or the goal term. $D_{CS}$ is descriptive only.
- **CH-asym under the hinge.** The os decisive gate was 0.27 (4 seeds, p 0.03, unadjusted, exploratory). Finding 1's
  asymmetry artefact is smaller under the hinge than under the old cross-entropy, but not gone.

**What the CPU test shows.**
1. The section-12 scheme trains without drift. Readability is perfect: a log-odds regression teaches the ladder
   directly. Observation replies are not crowded out. Settled levels are stable.
2. The coupled goal term is learned unreliably by the small from-scratch model: half the runs learned none. The method
   could not be checked where it matters, because too few seeds learned the coupling.
3. Where the coupling was learned, this learner shows partial generalization to held-out cells and no
   settlement-specific behaviour. This is consistent with section 14: from data alone, there is nothing for it to learn.

## 17. Recommendation after the CPU test (supersedes section 11)

1. **ES-v2: stopped (E.0). No main allocation.** This is unchanged.
2. **The mechanistic question, as ES has operationalized it, is not identifiable from data-trained world models in
   this design family** (section 14). At a matched level, "settled" and "very unlikely" carry the same training signal.
   The earlier designs separated them only through unbounded drift below every open level, which is the level confound
   itself. No further GPU spending on ES-v2 or ES-v3 as designed is justified.
3. **What would still be scientifically meaningful, if the owner wants it** (owner's decision; not designed here):
   - **(a) A pretrained-semantics variant on Qwen.** Compare the lock route (an English "locked" reply) with a semantic
     placebo at the same level and with the same token structure, under symmetric hold-out. This asks whether a
     pretrained model's *prior* about what "locked" means gates its goal term. It is a narrower question than ES's, and
     it needs the CPU-validated specificity first.
   - **(b) Fixing T2 on CPU before anything else.** For example, the reference model size, more steps, or a pretraining
     start (W6's history-focused stage). Then rerun T4 with at least 8 seeds that have learned the coupling, so that the
     negative control is informative. This is free on CPU, but only worth doing if (a) is wanted.
4. **No ICE submissions.** None were made in this pass.
