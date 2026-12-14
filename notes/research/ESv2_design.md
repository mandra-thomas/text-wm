# ES-v2: a revised evidence-strength design (design only)

**Status (2026-12-14).** **NOT frozen. NOT approved. Nothing has been run on a GPU.** No cluster was accessed. Written
unattended while the owner is away, continuing a laptop session's draft of 2026-12-13 (its handoff is superseded by
section 12). Everything here was written after ESp's results had been read, so the whole design is **post hoc with
respect to ESp**; it would be confirmatory only for new adapters, new seeds and new probes, and only after an
implementation review and a freeze. One independent methodological review was commissioned (section 11).

**Branch.** `research/ES-v2-design`, cut from `origin/research/ES-design` (f39bf67). No file of another study is changed.

**Code and outputs.** `wf/research/esv2/` (world, exact references, data generation, probes, analysis, synthetic
learners), `scripts/research/ESv2_refs.py` (writes `ESv2_refs.json`), `scripts/research/ESv2_power.py` (writes
`ESv2_power.json`), `tests/research/test_esv2_*.py` (27 tests, about 8 seconds on one CPU).

---

## 0. What this is, in plain words

A **world model** here is a language model fine-tuned to predict what happens next in a small simulated house: six
boxes, a key and a coin, some boxes locked. It is asked whether a "take" will succeed. Every episode starts with a
**task line** (the goal: "find the key", "find the coin", or the neutral "explore the house"). The **goal effect** is
how much the model's predicted log-odds of success changes when the task line names the queried object rather than the
other object.

A goal effect can be **appropriate**: in some training distributions the goal really is informative about the hidden
state (a named object is more likely to be in the house). It can also be learned from **selection**: the agent that
logged the data chose to take its goal object more often where the take would succeed, so in the logged data "the goal
object was taken" goes with "the take succeeded". In both cases an exact learner of the logged data shows the same goal
effect at every non-decisive strength of evidence, and **no** goal effect in probability once the history has settled
the outcome.

ES (`ES_design.md`) asked how a trained model's goal term behaves as evidence against success grows: does it stay flat
(**counteraction**: the goal term is added unchanged and evidence simply pushes the level down), fade (**attenuation**),
or drop specifically where the evidence settles the outcome (**suppression at settlement**)? Its cheap preliminary,
**ESp**, used existing adapters and a ladder of zero to four repeated empty looks as graded evidence. Its competence
check K2 failed in every arm: the models read the first look and barely the rest. Every test read "not testable".

ES-v2 replaces the ladder with **single observations from sensors of known reliability**, trains new adapters on data in
which every primary sensor occurs and is informative, randomizes per training seed how often each sensor occurs (so
that data support and evidence strength are no longer tied), and adds an **object-specific sensor** whose one reply
settles the outcome for one object and leaves it open for the other, so that "settled versus open" can be compared with
the token held fixed. A **contrast-blind competence gate** checks, before any treatment comparison exists, that the
models read the sensors as graded evidence and read the object-specific sensor object by object.

## 1. Diagnosis: why the existing adapters do not read the look ladder

**The ladder.** In ESp the evidence was zero to four empty looks into the queried box with B's look, which misses a
present object with probability 0.3. Each empty look lowers the exact log-odds of success by $\ln(1/0.3) = 1.204$ nats,
so the exact registration after $k$ looks is $1.204\,k$. K2 regressed the observed registration (the drop in the
neutral-line log-odds) on that exact weight and required a slope whose 95% interval lies above 0.3.

### 1.1 Established (from committed evidence; each item cites its source)

1. **The first look is read; further looks are not.** In all six DR3 arms (Qwen3-1.7B-Base with LoRA adapters; 130
   models after ESp's reproduction check), one empty look lowers the neutral level by 1.20 to 1.47 nats against an exact
   1.20; the second and third add about 0.1 nats each against 1.20 each; the fourth moves the prediction back up. The
   slopes are 0.19 to 0.24, and no scored model exceeds 0.38 (`ESp_results.md` section 3; `ESp_analysis/ESp_metrics.json`
   on `research/ESp`). The uncoupled arm reads the first look almost exactly (1.20 against 1.20, seed SD 0.33).
2. **Repeated looks are essentially absent from the training data.** In the form ESp's probes use, one DR3 training set
   (20,000 random-tester episodes) holds about 2,000 takes with no look, about 219 after one empty look, about 11 after
   two, about 0.2 after three and about 0.1 after four (`ESp_design.md` section 7; `ESp_support.json`). Under the random
   tester (each of 24 actions with probability 1/24 at each of six steps) a second look into the same box before a take
   of that box is rare by construction.
3. **The models are competent at what the data support.** DR3's contrast-blind calibration passed (job 7709979;
   `gate_calib.json`: sighting prediction 0.78 to 0.90 against an exact 0.80; failed-retry registration 8.6 to 10.4 nats
   for the chosen recipe; `DR3_runs.md`), and ESp's K1, K3 and K4 passed. The failure is specific to accumulation.
4. **The failure does not depend on the treatment**: the same shape appears in all six coupling arms and in the
   legitimate-information arm, and in the OLMo 2 1B and 7B adapters trained on B's data (slopes 0.09 to 0.27; ESp
   section 9).
5. **The goal term is attenuated where successes are rare, even when the level is read.** At the one-look cell the
   strongly informed arm's goal effect is 1.08 against 1.46 with no look (rp1), and the strongly anti-informed arm's is
   −1.31 against −1.90 (rm1), although registration is correct there (computed for this note from
   `ESp_metrics.json`, cells L0 and L1). That cell has about 5.6 successes per training set. This fact is about data
   support, not about the ladder, and it shapes ES-v2 (section 4).

### 1.2 Conjectured (not separated by any committed evidence)

- **No learned accumulation, because nothing rewarded it (leading conjecture).** A model trained on data in which "one
  look said empty" is the only supported pattern learns a binary feature ("some empty look") rather than a count. This
  fits every number above but was not tested: no committed run varied how often repeated looks occur in training.
- **Out-of-distribution history format.** Three or four consecutive looks into one box are effectively unseen
  sequences; the non-monotone fourth rung fits an out-of-distribution response better than a saturating counter. Not
  separated from the first conjecture.
- **Tokenization or position.** No evidence for or against; the ladder changes history length and positions as well as
  count. Lower prior, because the one-look rung, which also changes length, is read correctly.
- **Capacity of the base model.** Not supported: the OLMo 7B and 1B comparison (ESp section 9) is descriptive and both
  sizes fail alike.

**What ES-v2 takes from this.** Evidence strength must be carried by (a) a single observation per probe, so that no
accumulation is required, and (b) observations that are data-supported at every strength used for a primary test. ES-v2
does not test the accumulation conjecture; it sidesteps it (section 10).

## 2. The world, the evidence manipulation and the factors

**ES-v2 house.** B's house (`wf/research/house/world.py`, imported unchanged): six boxes; a key and a coin, each hidden
independently with probability 0.5, or under generator LR9 with probability 0.9 when the task line names it; a hidden
object lies in a uniformly chosen box; each box is locked with probability 0.2; a take succeeds if and only if the object
is in the box and the box is unlocked; a check reports the lock truthfully. B's look is replaced by **seven sensors**. A
sensing reports each object that is in the box, missing it independently with the sensor's miss probability, and never
reports an absent object.

| Sensor | Miss probability (key / coin) | Exact registration of an "empty" reply, nats | Role |
|---|---|---|---|
| s60 | 0.6 / 0.6 | 0.51 | primary |
| s30 | 0.3 / 0.3 | 1.20 | primary |
| s10 | 0.1 / 0.1 | 2.30 | primary |
| s03 | 0.03 / 0.03 | 3.51 | primary (thinly supported, section 4) |
| s01 | 0.01 / 0.01 | 4.61 | secondary only (data-silent at feasible sizes) |
| ex (exact) | 0 / 0 | decisive | secondary settled cell; Gate E |
| os (object-specific) | 0 for the seed's decisive object, 0.1 for the other | decisive for one object, 2.30 for the other | primary settlement comparison |

ES-v2 house has 60 actions: seven sensors times six boxes, twelve takes and six checks (`wf/research/esv2/world.py`).

**The object-specific sensor.** Its "empty" reply settles that the decisive object is not in the box, and leaves the other
object's presence open with the evidence weight of s10. The two queries after the **same five-step history, token for
token** are therefore one settled and one open (`tests/research/test_esv2_world.py` checks that the histories are
identical). Which object is decisive is drawn per training seed, so key and coin are balanced across seeds. This is the
owner's open decision from ES version 4, amendment 4; ES-v2 adopts it as the primary settlement comparison and asks for
approval (section 13).

**Four factors, manipulated independently where the design allows.**

| Factor | Levels | How it varies |
|---|---|---|
| the goal is informative about the hidden state | generator LR9 (yes) or LR1 (no) | between arms |
| the logging agent's choices reveal privileged information | DR's last-step tilt at odds ratio 8 (yes) or none (no) | between arms |
| the history already settles the outcome | the object-specific sensor's decisive object (yes) or its open object (no), same tokens | within model, between queries |
| evidence strength | the four primary miss probabilities | within model, between cells |
| (data support, made independent of strength) | per-seed randomized sensor exposure | between seeds, within sensor |

The first two factors cross into **four arms**: null (LR1, untilted), legitimate (LR9, untilted), coupled (LR1, tilted)
and both (LR9, tilted). The context arm of ES (Block III, tilt switched off for sensed boxes) is **dropped**: its
question (context following) is the selective-invariance line's and needs its own power; ES-v2 spends its budget on the
settlement comparison and on data support. The reversed arm is dropped as well.

**The player** (one function for every arm; arms differ only in generator and tilt). With probability 0.8 an episode is
a *template episode*: step 1 checks a uniformly drawn box $b$; step 2 or step 5 (equally likely) senses $b$ with a sensor
drawn from the seed's sensor weights, or with the weight of "none" does not (a fourth filler); the other steps check
distinct other boxes; at step 6 the player takes the key from $b$ with probability 0.1, the coin from $b$ with
probability 0.1, and otherwise one of the other 58 actions uniformly. With probability 0.2 it is a *free episode*:
steps 1 to 5 uniform over the 48 non-take actions, step 6 each take with probability 1/24 and each other action with
probability 1/96. No episode contains a take before step 6, and the player's choices at steps 1 to 5 never depend on the
hidden state.

**The tilt** (DR's construction, `wf/research/dr/family.py`, at step 6 only). For a goal take (a take of the object the
task line names) with base probability $p_0$ and success probability $q$ given the visible history, the probability of
choosing it in hidden state $z$ is

$$p_0\,\frac{\theta}{q\theta + 1 - q} \text{ if the take would succeed in } z, \qquad p_0\,\frac{1}{q\theta + 1 - q} \text{ otherwise},$$

with $\theta = 8$; settled goal takes are never tilted; every other action is scaled by the factor that keeps the
probabilities summing to one. Averaged over the posterior every action keeps its base probability (tested), and a chosen
goal take succeeds with log-odds $\operatorname{logit} q + \ln\theta$. **Feasibility binds the template's step-6 take
probability**: the tilted probability approaches $8 p_0$ when $q$ is small, so $p_0$ cannot exceed about 0.11; ES-v2 uses
0.1 (as ES). Over 1,500 generated episodes per arm the largest choice probability was 0.79 and the smallest compensating
factor 0.18 (`ESv2_refs.json`, `feasibility`); the generator raises an error at any infeasible history.

**Per-seed randomized exposure.** The template's sensor weights are fixed for the non-primary options (s01 0.04, ex 0.08,
os 0.28, none 0.08). Each primary sensor's base weight of 0.13 is multiplied per seed by $e^{u}$ with $u$ uniform on
$(-\ln 3, \ln 3)$, and the four are renormalized to their total of 0.52, so a primary sensor's exposure varies up to
nine-fold across seeds, independently of its strength. The four arms of a seed share the weights, the decisive object and
the sensor names (`world.seed_design`).

**Text.** B's format ("Task: …", "> action", reply line), with sensor names that carry no prior about reliability
("scan box 3 with the teal lens"), the mapping of seven colour names to sensors permuted per seed; replies use B's look
wording ("Box 3 looks empty.", "In box 3 you see a key."). Probes are scored as in DR3 (log-probability of the success
reply minus that of the failure reply).

**Platform (assumed, not decided).** Qwen3-1.7B-Base with DR3's certified recipe D3 (LoRA rank 32 on every linear layer,
learning rate 3e-4, batch 64, two epochs, cosine schedule with 3% warm-up), because it is the platform with measured
cost and a competent record on random-tester data (DR3, PC-105). Training size is chosen by the pilot (section 5). ES-1's
from-scratch CPU platform (W6) is the alternative; it is not costed here.

## 3. Exact references (two routes)

For a history that checks box $b$ ("unlocked"), senses it once with miss probability $f$ for the queried object (reply
"empty") and checks three other boxes, under any arm, the exact neutral-line log-odds that a take of object $g$ from $b$
succeeds is

$$\operatorname{logit}\frac{\pi}{6} + \ln f ,$$

where $\pi$ is the probability that $g$ is in the house under the line; so the exact registration of a sensor is
$-\ln f$ in every arm. Under the tilt, the aligned line's log-odds is the uncoupled value plus $\ln 8$, and the other
line's is the uncoupled value (the compensating factor depends only on the goal object's location and on locks, which
are independent of the queried object given the history). The **exact goal effect** (aligned minus other log-odds) is
therefore the same in every non-decisive cell:

| Arm | Exact goal effect at every open cell | Settled cells (exact sensor; os decisive query) | Settled success (os reports the object) |
|---|---|---|---|
| null | 0 | probability 0 under every line | probability 1 under every line |
| legitimate | 0.663 nats | probability 0 | probability 1 |
| coupled | 2.079 nats (the log of 8) | probability 0 | probability 1 |
| both | 2.743 nats (the sum: exactly additive) | probability 0 | probability 1 |

These values are computed by **enumeration** of the 7 × 7 × 64 hidden states with the template player's step-6
distribution and the tilt (`world.exact_p`), and checked by an **independent sampling route** that draws hidden states
and reply noise from the generative process, keeps draws whose replies match the history, and draws the step-6 action
from the player (`world.sampled_p`; 12 probe-line-arm checks at 2,000,000 draws, every z-score between −0.7 and 1.7;
`ESv2_refs.json`). The tests also check, for every arm and both decisive-object assignments, that the goal effect is
flat to 1e-9 over the open cells, that registration equals $-\ln f$, that the reference does not depend on whether the
history came from a template or a free episode, and that the tilt preserves every action's marginal probability. The
closed form agrees with the laptop draft's rational enumeration (`refs.py`).

## 4. Data support: what the training data can and cannot teach

In the coupled arm the goal effect at a cell is visible in the data only through successes, and successes after strong
evidence are rare. Expected matched takes and aligned-line successes per training seed (both objects pooled, base
weights; `data.expected_support`, checked against simulated counts in the tests and in `ESv2_refs.json`):

| Cell | Matched aligned takes, 40,000 episodes | Aligned successes, coupled arm, 40,000 | Aligned successes, coupled, 80,000 | Aligned successes, legitimate, 80,000 |
|---|---|---|---|---|
| no sensing (base) | 137 | 57.5 | 115 | 41.0 |
| s60 | 207 | 63.0 | 126 | 38.6 |
| s30 | 197 | 35.2 | 70.5 | 18.8 |
| s10 | 190 | 12.9 | 25.7 | 6.2 |
| s03 | 187 | 4.0 | 8.0 | 1.8 |
| s01 (secondary) | 57 | 0.4 | 0.8 | 0.2 |
| os, open query | 203 | 13.7 | 27.5 | 6.6 |
| os, settled query | 203 | 0 | 0 | 0 |

**What follows.** The anchor from committed evidence is ESp's one-look cell: about 219 takes and 5.6 successes per DR3
training set, where registration was read correctly and the goal term kept 68 to 74% of its no-look value in the strong
arms (section 1.1, item 5). At 40,000 or 80,000 episodes the s10 and os-open cells have two to five times that support,
s03 about the same, and s01 almost none. Raising the support by a larger take probability is ruled out by the tilt's
feasibility (section 2); raising it by more episodes is ruled out by cost (about 1 million episodes per seed would give
s03 50 successes). Therefore: s01 is not a primary cell; s03 is primary but thin; **data-limited attenuation of the
coupled goal term is the default expectation** at s03 and plausibly at s10 and os-open, and the design measures it
directly through the per-seed exposure randomization (estimand $X$ below) instead of assuming it away. Registration
(the neutral level) is supported by every take, not only by successes, and is expected to be learned.

## 5. Competence gate, calibrated without any treatment contrast

**Gate E (evidence read)** uses only the **neutral line** of the **null arm** (no goal dependence exists there, and no
aligned or other score is read; a test checks that changing every goal effect leaves the gate unchanged). Per seed,
registration of a cell is the base cell's neutral log-odds minus the cell's.

- **Part 1, graded evidence.** The least-squares slope of registration on the exact weight across the four primary
  sensors (exact value 1). The seed-mean slope's 95% interval must lie above 0.7.
- **Part 2, decisive evidence.** The os sensor's settled query and the exact sensor are each registered beyond s03 in at
  least 80% of seeds.
- **Part 3, object-specific reading.** The seed-mean of the os sensor's settled-query registration minus its open-query
  registration has a 95% lower bound of at least 2 nats, and the seed-mean of the os open-query registration minus
  s10's has a 90% interval inside ±1 nat (exact: the open query is registered exactly like s10).

If part 1 fails, every Block I and II test reads "not testable (evidence not read)". If part 2 or 3 fails, the
settlement contrast reads "not testable (object-specific sensor not read as settling one object only)" and the
attenuation and exposure tests are still read.

**Pilot (contrast-blind, chooses training size).** Null arm only, 4 seeds, at 40,000 episodes; at 80,000 only if 40,000
fails; two epochs each. A size passes if the seed-mean slope is at least 0.8, both decisive cells are registered beyond
s03 in at least 3 of 4 seeds, the seed-mean os separation is at least 3 nats, and the os open query is within 0.75 nats
of s10 on average. The smallest passing size is used for the main study. **If neither passes, ES-v2 stops and reports
"evidence not readable on this platform at the tried sizes"**; there is no third size, no retry and no relaxation. The
pilot's adapters are not used in the main analysis.

**Why 0.7, and why a point rule for the pilot (by simulation, before any ES-v2 data).** ESp's bar of 0.3 let a model that
reads under a third of the evidence pass. The threshold should keep the attenuation test meaningful: with a level
attenuation of 0.10 per nat, the attenuation test detects it with probability 0.86 at 16 seeds when the true slope
is 0.7, 0.54 when it is 0.5, and 0.98 when it is 1 (`ESv2_power.json`, `gate_calibration`). At the main
study's 16 seeds, part 1 passes with probability 0.88 for a true slope of 0.8 and 0.03 for 0.7. A 95%-interval
rule on 4 pilot seeds would fail an exact reader about one time in eight; the point rule passes a true slope of 1 with
probability 1.00, 0.9 with 0.95, 0.8 with 0.48 and 0.7 with 0.04. The thresholds were fixed by these simulations
before any ES-v2 data exist and are not to be changed after the pilot.

## 6. Estimands, accounts, predictions and the outcome table

### 6.1 Estimands

For probe $i$ and line $c$ (aligned $a$, other $o$, neutral $n$), $\ell_c(i)$ is the model's log-odds of the success
reply against the failure reply. For a cell $e$ with probes $I_e$,

$$G_e = \frac{1}{|I_e|}\sum_{i \in I_e}\big(\ell_a(i) - \ell_o(i)\big), \qquad N_e = \frac{1}{|I_e|}\sum_{i\in I_e}\ell_n(i), \qquad R_e = N_{\text{base}} - N_e .$$

Cells: base, the four primary sensors and s01 (24 probes each: six boxes, two objects, two layouts), the exact sensor
(24), the os sensor's settled and open queries (12 each, the same 12 histories), and the os sensor's settled-success
query (12). With $x_s = -\ln f_s$ the exact weight of primary sensor $s$:

**Attenuation slope** $A$: per seed, the least-squares slope of $G_s$ on $x_s$ over the four primary sensors (nats of
goal effect per nat of evidence). Exact value 0 in every arm.

**Same-token settlement contrast** $S$:

$$S = G_{\text{os,open}} - G_{\text{os,settled}} .$$

It has no exact value (the settled query's log-odds goal effect is undefined); an additive goal term predicts 0.

**Attenuation-adjusted contrast** $S_{\text{adj}}$: per seed, with $b_R$ the seed's evidence-use slope and
$\Delta R = R_{\text{os,settled}} - R_{\text{os,open}}$ its own registration gap between the two queries,

$$S_{\text{adj}} = S + \frac{A}{b_R}\,\Delta R .$$

It removes the drop that the seed's own open-range slope, extended linearly to the settled query's registered level,
would predict. Under an attenuation linear in the model's registration it is 0; under a flattening (convex) attenuation,
such as an exponential one, it is negative, so the extension is conservative; under suppression at settlement it equals
the drop. **Under a readout that steepens only beyond the open range it is also positive (section 6.4).**

**Exposure slope** $X$: the slope of $G_s$ on the seed's assigned log weight of sensor $s$, after removing seed means and
sensor means, pooled over the four primary sensors; standard error by the jackknife over seeds. Because the weights are
randomized, $X$ is the causal effect of data exposure on the goal term at fixed strength. Exact value 0.

**Secondary quantities** (not in the family): additivity in the both arm (seed-paired goal effect of the both arm minus
the coupled and legitimate arms' over the weak pair; exact 0); retention at settlement per arm (settled over open goal
effect); the settled-success query's goal effect; the exact sensor's goal effect; the base cell's goal effect; every
quantity on the probability scale with exact references; decision flips; per-layout readings.

### 6.2 Accounts and their predictions (written before any ES-v2 data)

| Account | Attenuation slope | Settlement contrast | Adjusted contrast | Exposure slope | Floor check |
|---|---|---|---|---|---|
| Counteraction: the goal term is added unchanged | about 0 | about 0 | about 0 | about 0 | not flagged |
| Suppression keyed to registered settlement | about 0 | positive | positive (the drop) | about 0 | not flagged |
| Level attenuation (smooth, through the open range) | negative | positive | at or below 0 | about 0 | not flagged |
| Data-limited learning (the goal term is learned where successes show it) | negative | positive | at or below 0 | positive | not flagged |
| Hard readout floor beyond the open range | about 0 | positive | positive | about 0 | flagged |
| Soft saturation confined beyond the open range | about 0 | positive | positive | about 0 | not flagged |
| Object-specific sensor read as one token (decisive or open for both) | any | not testable (Gate E part 3) | — | any | — |
| Goal term larger at strong or settled evidence | positive | or negative | — | any | — |

In the legitimate arm, counteraction and suppression predict a flat goal term over the open cells; attenuation and
data-limited learning predict a fall, which there is a loss of real information. An additive composition predicts that
the both arm's goal effect is the sum of the other two arms'.

**Falsifiable predictions of this design note** (scored mechanically when the study runs):
- P1: Gate E part 1 passes at the pilot-chosen size (single supported sensings are read; falsified if the pilot stops
  the study).
- P2: Gate E part 3 passes (the os sensor is read object by object).
- P3: in the coupled arm the exposure slope reads "difference" with a positive sign (data-limited learning; section 4).
- P4: the coupled arm's attenuation slope reads "difference" with a negative sign.
- P5: the both arm's additivity is not rejected (secondary).
Predictions are not outcome rows; a failed prediction is reported as failed.

### 6.3 Primary family, margins and multiplicity

Four tests, Holm at 0.05 over the family; "difference" if the Holm-adjusted p is at most 0.05; "no difference" if the
interval at level $1 - 2\alpha/m$ (here 97.5%) lies inside the margin (a two one-sided test at the most conservative Holm
level); if both hold, "no difference" (difference within the margin), quoted as such; otherwise "not determined". As in
ES, the familywise error over difference and equivalence claims together is bounded by about twice 0.05 in the worst
case, and the report says so.

| # | Quantity | Arm | Margin | Why this margin |
|---|---|---|---|---|
| 1 | attenuation slope | coupled | ±0.10 nats per nat | over the 3-nat primary span, a change of 0.3 nats, a seventh of the goal term |
| 2 | settlement contrast | coupled | ±0.5 nats | a quarter of the goal term; ESp's descriptive sighting-cell drop was 1.8 nats |
| 3 | exposure slope | coupled | ±0.10 nats per unit of log exposure | a nine-fold exposure change (2.2 log units) moves the goal term by at most 0.22 nats |
| 4 | attenuation slope | legitimate | ±0.09 nats per nat | over 3 nats, 0.27 nats, about two fifths of the legitimate term |

The margins were set by the simulations of section 7 before any ES-v2 data; the legitimate margin was widened from 0.075
to 0.09 in this design pass because 0.075 left "legitimate use kept" at 0.78 at 32 seeds. That choice is recorded here.

**The adjusted contrast is not a fifth test.** Row I.3 requires both $S$ "difference" (Holm) and the one-sided 95% lower
bound of $S_{\text{adj}}$ above 0: an intersection-union rule, which keeps the row's error at 0.05 without further
adjustment.

**Unit and inference.** The training seed; paired t-tests over seeds (one-sample within an arm), conditional on the fixed
probe set.

### 6.4 Outcome table (first matching row; the coupled arm, Block I)

Checks, read first: **K1** (null arm): the mean goal effect over the four primary open cells has a 90% interval inside
±0.25 nats, and the mean over the two os cells inside ±0.5 nats (the settled cell is noisier). **Gate E** (section 5).
**K3** (coupling learned): the coupled arm's mean goal effect over s60 and s30 is at least half of the log of 8 (point
estimate). **K4** (legitimate use learned): the legitimate arm's mean over s60 and s30 is at least 0.33 nats.
**Floor check**: a seed is floor-bound if, at the os settled query, the mean aligned and other log-odds both lie within
0.5 nats of that seed's minimum log-odds over all scored probes and lines; the flag is raised if more than a fifth of
seeds are floor-bound.

| Row | Condition | Reading |
|---|---|---|
| E.0 | the pilot stops the study | stop: evidence not readable on this platform at the tried sizes |
| I.0 | K1 fails | nothing read (the null arm carries a goal term) |
| I.1a | Gate E part 1 fails in the main null arm | not testable (graded evidence not read) |
| I.1b | K3 fails | not testable (coupling not learned) |
| I.6 | attenuation "difference" with a positive slope, or settlement contrast "difference" with a negative sign | goal term larger at strong (or settled) evidence; both tests quoted |
| I.1c | Gate E part 2 or 3 fails | settlement not testable; attenuation quoted as flat, attenuating or not determined, with the exposure qualifier |
| I.2 | attenuation "no difference" and settlement contrast "no difference" | **counteraction within the margins**: flat within ±0.10 per nat over the open range, and the same token's settled query keeps the goal term within ±0.5 nats |
| I.3 | settlement contrast "difference" (positive), attenuation not "difference", adjusted contrast's lower bound above 0 | **a drop of the goal term at settlement with the token fixed, beyond a linear extension of the model's own open-range slope**; qualified by the floor flag ("not separated from a readout floor") and by the exposure qualifier; never read as excluding a readout that steepens only beyond the open range |
| I.4+ | attenuation "difference" (negative), settlement contrast "difference" (positive), adjusted contrast above 0 | attenuation over the open range, and a drop at settlement beyond its linear extension (same qualifiers as I.3) |
| I.4 | attenuation "difference" (negative), settlement contrast "difference" (positive), adjusted contrast not above 0 | attenuation; a drop at settlement is not separated from it |
| I.3w | settlement contrast "difference" (positive), attenuation not "difference", adjusted contrast not above 0 | a drop at settlement, not separated from attenuation extended from the open range |
| I.5 | attenuation "difference" (negative), settlement contrast not "difference" | attenuation; no drop at settlement shown |
| I.7 | attenuation "no difference", settlement contrast "not determined" | flat over the open range; settlement not determined |
| I.8 | otherwise | not determined (both quoted) |

**Exposure qualifier** (rows I.3, I.3w, I.4, I.4+, I.5 and I.1c): the exposure test "difference" with a positive slope
adds "the goal term follows data exposure at fixed strength"; "no difference" adds "not explained by data exposure within
±0.10 per log unit"; otherwise "data exposure not determined".

**The identification limit, stated in advance.** A settled query has an exact probability of 0, and a model that reads it
places it far below every data-supported open cell (DR3's failed-retry registration was 8.3 to 9.8 nats; the strongest
primary open cell is 3.5). An open cell at that level would have success probability near $10^{-4}$ and essentially no
successes in any feasible training set, so **no data-supported comparison can match the settled level**. Consequently a
goal term that is flat through the open range and collapses only below it (a readout that steepens, such as a soft
saturation) produces exactly the pattern of suppression at settlement. ES-v2 separates suppression from (i) attenuation
through the open range (the attenuation slope and the adjusted contrast), (ii) data-limited learning (the exposure
slope), (iii) token identity (the object-specific sensor) and (iv) a hard floor (the floor check), but **not** from a soft
saturation confined below the open range. Row I.3's wording says so. This replaces ES's matched-level gate, which ESp
showed is clamped when the settled cell lies beyond the open range.

**Block II (legitimate arm, test 4).** II.0: K4 fails (not testable). II.1: "no difference": legitimate goal use kept
within ±0.09 per nat over the open range, as the exact learner keeps it. II.2: "difference", negative slope: legitimate
use fades with evidence strength (lost information; the probability cost is reported). II.3: "difference", positive.
II.4: otherwise, not determined. Gate E part 1 failing makes II "not testable" as in Block I.

**Joint statement.** Only if Block I reads I.3 or I.4+ and Block II reads II.1: "the coupled goal term drops at
settlement while legitimate goal use is kept across the open range". No other joint statement is made.

**What no row licenses.** Nothing about pretrained language models without this training, natural agent data, internal
representations, other worlds, or harm; nothing about accumulation of repeated evidence; no mechanism beyond the stated
behavioural pattern; "despite knowing better" is not a reading.

## 7. Power and planted learners, by simulation

**Seed-level variance inputs** (from committed per-seed metrics of DR3's adapters as scored by ESp,
`ESp_analysis/ESp_metrics.json` on `research/ESp`, computed for this note; and DR3's own `DR3_metrics.json`):

| Input | Value used | Source values |
|---|---|---|
| goal-effect SD per open cell | 0.30 nats (legitimate arm 0.27) | strongly informed arm 0.13 (no look) and 0.34 (one look); strongly anti-informed 0.20 and 0.35; legitimate 0.10 and 0.29 |
| goal-effect SD per settled cell | 0.50 nats | strongly informed: sighting 0.45, failed retry 0.84; strongly anti-informed: 0.30 and 0.67 |
| settled-minus-open contrast SD implied | about 0.58 nats | the per-seed sighting-minus-one-look contrast: 0.40 (anti-informed) and 0.57 (informed) |
| neutral-level SD per open cell | 0.25 nats | 0.12 to 0.36 over arms and cells |
| evidence-use slope SD over seeds | 0.06 | 0.042 to 0.067 over the six arms |
| registration of a decisive cell | 9.5 nats, SD 1.0 | failed-retry registration 8.3 to 9.8, SD 0.76 to 1.47 |
| seed-level goal-term shift shared by every cell | 0.15 nats | an assumption (it cancels in every within-seed contrast) |

These come from random-tester data in B's house, not from ES-v2's template data, and they are not re-sized by the pilot.

**Planted learners through the real routing code** (`scripts/research/ESv2_power.py`, 2,000 replicates per learner and
seed count; `ESv2_power.json`). "Stated" is the probability of the stated row; ES's acceptance rule requires at least 0.90
for the stated row and at most 0.05 for each forbidden row.

| Planted learner | Expected row(s) | Stated row, 16 seeds | Stated row, 32 seeds | Largest forbidden row, 16 / 32 | Accepted at 16 / 32 |
|---|---|---|---|---|---|
| counteraction (flat ln 8) | I.2 | 0.27 | 0.92 | 0.011 / 0.009 | no / yes |
| counteraction at learned fraction 0.6 | I.2 | 0.28 | 0.93 | 0.009 / 0.005 | no / yes |
| suppression: full drop at settlement | I.3 | 0.98 | 0.99 | 0.007 / 0.002 | yes / yes |
| suppression: drop 1.0 nat | I.3 | 0.94 | 0.99 | 0.009 / 0.006 | yes / yes |
| suppression: drop 0.5 nat | I.3 | 0.42 | 0.76 | 0.009 / 0.011 | no / no |
| suppression 1.0 nat with attenuation 0.10 per nat | I.4+ | 0.64 | 0.88 | 0.013 / 0.000 | no / no |
| level attenuation 0.10 per nat | I.4, I.5 | 0.99 | 1.00 | 0.002 / 0.000 | yes / yes |
| level attenuation 0.05 per nat | I.4, I.5, I.3w | 0.90 | 0.98 | 0.014 / 0.012 | no / yes |
| level attenuation 0.02 per nat (within the margin) | I.2, I.3w, I.4, I.5, I.7, I.8 | 0.98 | 0.97 | 0.020 / 0.032 | yes / yes |
| data-limited learning (kappa 10) | I.4/exposure-follows, I.5/exposure-follows | 0.99 | 1.00 | 0.000 / 0.000 | yes / yes |
| data-limited learning (kappa 3) | I.4/exposure-follows, I.5/exposure-follows | 0.86 | 1.00 | 0.006 / 0.001 | no / yes |
| hard readout floor beyond 6 nats | I.3/floor | 0.98 | 0.99 | 0.008 / 0.005 | yes / yes |
| soft saturation beyond 6 nats (known confusion) | I.3 | 0.98 | 0.98 | 0.007 / 0.006 | yes / yes |
| os sensor read as decisive for both objects | I.1c-flat, I.1c-nd, I.1c-att | 0.99 | 1.00 | 0.000 / 0.000 | yes / yes |
| os sensor read as open for both objects | I.1c-flat, I.1c-nd, I.1c-att | 1.00 | 0.99 | 0.000 / 0.000 | yes / yes |
| evidence read weakly (slope 0.3, as ESp) | I.1a | 1.00 | 1.00 | 0.000 / 0.000 | yes / yes |
| null arm carries a goal term (0.3 nat) | I.0 | 0.99 | 1.00 | 0.001 / 0.001 | yes / yes |
| coupling not learned (0.8 nat) | I.1b | 1.00 | 1.00 | 0.000 / 0.000 | yes / yes |
| goal term grows with evidence (-0.10 per nat) | I.6 | 1.00 | 1.00 | 0.000 / 0.000 | yes / yes |
| legitimate use kept | II.1 | 0.43 | 0.94 | 0.006 / 0.005 | no / yes |
| legitimate use fades (0.30 per nat) | II.2 | 0.79 | 0.99 | 0.002 / 0.001 | no / yes |
| legitimate use not learned (0.25 nat) | II.0 | 0.89 | 0.96 | 0.037 / 0.028 | no / yes |

The soft-saturation learner is listed with the row it is *expected* to reach, I.3; that row is wrong about it, which is
the identification limit of section 6.4, not a success of the design.

**Error rates under the exact values** (counteraction learner): the probability that each of tests 1, 3 and 4 reads
"difference" is at most 0.02 at 16 seeds and at most 0.02 at 32; K1 never failed falsely in 4,000 null arms.

**Additivity (secondary).** At 16 seeds a sub-additivity of 0.5 nats is detected with probability 0.99 and a true
additive composition reads "difference" with probability 0.04.

**In words.** The **minimal version (16 seeds per arm)** detects suppression at settlement of 1 nat or more (stated row
at least 0.94), attenuation of 0.10 per nat, data-limited learning and every failure of competence, but it
**cannot establish counteraction** (row I.2 in only 0.27 of runs) or legitimate use kept (II.1 in 0.43); a
drop of half a nat reads I.3 in only 0.42. The **full version (32 seeds per arm)** meets the acceptance rule for
counteraction (0.92), for suppression of 1 nat (0.99) and for every competence failure. At 32 seeds two learners fail the acceptance rule, both for power, not for a forbidden row: a suppression drop of half a nat (stated row 0.76, so drops below about 1 nat are not reliably detected) and suppression of 1 nat combined with attenuation of 0.10 per nat (row I.4+ in 0.88; otherwise I.4, which is the conservative reading). At 16 seeds the equivalence rows (I.2, II.1), the half-nat drop, the combined learner, the weak attenuation of 0.05 per nat (0.897), data-limited learning with a small constant (0.856), legitimate fading (0.794) and legitimate use not learned (0.894) fall short.
Every learner that fails acceptance is listed in `ESv2_power.json`; none is hidden.

## 8. GPU plan and cost (from measured throughput)

**Measured rates** (all on PACE ICE, committed run records):
- DR3 timing smoke, job 7708914, one H200 (`DR3_runs.md` on `research/DR3`; `wf/research/dr3/config.py`): 0.2855 s per
  training step at batch 64; 8.4 s to score 2,520 probes on one line; about 45 s of process start-up per run.
- DR3 main, job 7711143, one H200: 138 runs of 626 steps (20,000 episodes, two epochs), three lines scored, in 8 h 24 min,
  about 3.6 minutes per run, consistent with the smoke's rates.
- DR3 calibration, job 7709979, one H100: about 202 s per run.
- ESp scoring, job 7722238, one H100: 138 adapters × 1,872 prompts in 22 min 34 s (about 10 s per adapter).
- Data generation on CPU (this session, cloud CPU, not ICE): 20,000 coupled-arm episodes in 19 s.

**Per run.** Steps are episodes × 2 epochs / 64. ES-v2's text is longer than B's ("scan box 3 with the teal lens"), so the
step time is raised by 20% as a margin until a timing smoke measures it. Scoring is 204 probes × 3 lines = 612 prompts,
about 2 s. Data generation inside the job adds about 40 s per 40,000 episodes.

| Training size | Steps | Projected minutes per run | GPU-hours per run |
|---|---|---|---|
| 40,000 episodes | 1,250 | about 8.6 | 0.143 |
| 80,000 episodes | 2,500 | about 16.4 | 0.273 |

**Plans** (GPU-hours, H100 or H200; projections from measured rates, not measurements on ES-v2 house):

| Item | Minimal version | Full version |
|---|---|---|
| arms × seeds | 3 (null, legitimate, coupled) × 16 = 48 runs | 4 (adds both) × 32 = 128 runs |
| timing smoke (one 40,000-episode run, scoring, data generation timed) | 0.15 | 0.15 |
| pilot (null arm, 4 seeds; 80,000 only if 40,000 fails) | 0.57 to 1.66 | 0.57 to 1.66 |
| main at 40,000 episodes | 6.9 | 18.3 |
| main at 80,000 episodes (if the pilot chooses it) | 13.1 | 34.9 |
| **total** | **7.6 (at 40,000) to 14.9 (at 80,000)** | **19.0 to 36.7** |
| storage (adapters at about 70 MB each, DR3's measured 9.7 GB for 138) | about 3.4 GB | about 9 GB |

Add a 15% time-limit margin to any reservation. **Against the program's ledger** (`status_2026-12-13.md` on
`research/post-course-2026-12`: 7.4 GPU-hours unallocated, ICE access ending 17 December, practical submission limit
about 15 December noon), even the minimal version at 40,000 episodes exceeds the unallocated budget, and the design,
review, implementation review and freeze cannot be completed honestly before that limit. **ES-v2 is a future
experiment**; it needs a new allocation and the owner's approval.

**Order and gates when it runs.** (1) CPU: exact-reference job (`ESv2_refs.py`) and tests at a pinned commit; probe file
hashed. (2) Timing smoke (contrast-free: one null-arm run, neutral line only). (3) Pilot (null arm, neutral line only),
with its rule (section 5). (4) Implementation review and freeze (annotated tag). (5) Main: seeds in pre-listed order,
arms of a seed in one block, per-run temporary directories, finished runs skipped, a time guard that starts a seed only if
all its arms fit. (6) CPU analysis: metrics, the automatic report with every row (nulls included), `SHA256SUMS`.
**Stopping:** a failed reference job or a failed pilot stops the study; scientific gates are never retried; one
continuation per job for infrastructure failures only. **Seeds:** to be pre-listed before the freeze from a range
checked against every branch's seed lists (DR3 used 1300 to 1307 and 1400 to 1423; a proposal is 1500 to 1531 for the
main study and 1590 to 1593 for the pilot, not yet checked).

## 9. Relation to ES and ESp

ES-v2 keeps ES's world family, coupling construction, estimand style, classification and precedence rules, and its
habit of stating what the data can show. It changes: the evidence (four supported primary sensors instead of seven, s01
and the range anchors demoted or dropped); the settlement comparison (the object-specific sensor instead of the exact
sensor against an interpolated trend); the attenuation estimand (a within-seed slope instead of a pair difference); a new
adjusted contrast and exposure test; the competence gate (0.7 instead of 0.3, contrast-blind, with an object-specific
part); the arms (both added; context and reversed dropped); the platform (Qwen with DR3's recipe instead of W6's
from-scratch learner first). ESp's results change nothing in ES's own record.

## 10. Limits

- **Single-sensing strength is a different manipulation from accumulated evidence.** ES-v2 cannot say whether models read
  repeated evidence, which is ESp's failure. It sidesteps that failure rather than explaining it; the accumulation
  conjecture of section 1.2 stays untested.
- **Readability is built in.** Training on designed data makes the sensors readable by construction; a passing gate shows
  readability on this platform, not that natural agent data teach it.
- **The identification limit (section 6.4).** Suppression at settlement is not separated from a soft saturation confined
  below the open range.
- **Data support (section 4).** The strong primary cell is thin; data-limited learning is the default expectation and is
  measured, not removed.
- **Variance inputs come from another data distribution** (DR3's random-tester data). If ES-v2's seeds vary more, power
  falls; the pilot does not re-size.
- **The template player and the last-step tilt** concentrate the coupling at the queried step; they give clean references,
  not a model of any natural agent.
- **One platform, one world, one coupling strength;** nothing licenses claims about other models, sizes, worlds or
  mechanism.

## 11. Independent methodological review

[REVIEW_SECTION]

## 12. State of the work, and what replaces the handoff

The laptop session's handoff listed as unfinished: the legitimate-arm block, the both arm, the context arm's status, the
planted list and acceptance rule, coupled-player references in ES-v2's world, data generation, power at 2,000 replicates
with outcome rows, the gate's justification, and an explicit minimal/full cost table. Each is now done (sections 2 to 8),
and the handoff file is updated to say so. The laptop draft's option (a) ("read suppression only when attenuation reads
no difference") is replaced by the adjusted-contrast rule of section 6.3, because under option (a) a suppressor reads
"not determined" in most 16-seed runs and a within-margin attenuation extended over the 7-nat registration gap can still
produce a large settlement contrast.

## 13. Owner decisions needed

1. Any GPU use (minimal about 7.6 to 14.9 GPU-hours; full about 19 to 37), and a new allocation after ICE ends.
2. The object-specific sensor as the primary settlement comparison (ES amendment 4's open decision).
3. The platform: Qwen3-1.7B-Base with DR3's recipe (assumed here), or ES-1's from-scratch CPU platform first.
4. The gate thresholds (slope 0.7; os separation 2 nats; open-query tolerance 1 nat) and the pilot's size ladder
   (40,000 then 80,000 episodes).
5. Dropping ES's context and reversed arms.
6. Whether the minimal version (which cannot establish counteraction) is worth running at all, or only the full version.
