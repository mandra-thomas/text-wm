# ES-v2: a revised evidence-strength design (design only)

**Status (2026-12-14, pipeline pass).** **NOT frozen. Nothing has been submitted or run on a GPU.** The owner asked on
2026-12-14 for ES-v2 to be completed and made operational on PACE ICE, with a timing and competence smoke if
affordable; the pipeline is described in [ESv2_pipeline.md](ESv2_pipeline.md), with the decisions that pass took
(its section 9) and its independent review (its section 12). The scientific content below is unchanged by that pass
except where marked "pipeline pass". The text that follows was first written by the design pass:
**(design pass, 2026-12-14)** No cluster was accessed. Written
unattended while the owner is away, continuing a laptop session's draft of 2026-12-13 (its handoff is superseded by
section 12). Everything here was written after ESp's results had been read, so the whole design is **post hoc with
respect to ESp**; it would be confirmatory only for new adapters, new seeds and new probes, and only after an
implementation review and a freeze. One independent methodological review was commissioned (section 11).

**Branch.** `research/ES-v2-design`, cut from `origin/research/ES-design` (f39bf67). No file of another study is changed.

**Code and outputs.** `wf/research/esv2/` (world, exact references, data generation, probes, analysis, synthetic
learners), `scripts/research/ESv2_refs.py` (writes `ESv2_refs.json`), `scripts/research/ESv2_power.py` (writes
`ESv2_power.json`), `tests/research/test_esv2_*.py`. Pipeline pass: `wf/research/esv2/{config,gendata,run,score,study}.py`,
`pace/research/ESv2_*`, `scripts/research/ESv2_cost.py`, `tests/research/test_esv2_pipeline.py`; DR3's `dr2`, `dr3`
and `fam` modules copied unchanged from `origin/research/DR3` (all ES-v2 tests: about 90 seconds on one CPU).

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
the token held fixed. A **contrast-blind competence gate** checks, from null-arm neutral-line scores produced and frozen
before any aligned or other line is scored, that the models read the sensors as graded evidence and read the
object-specific sensor object by object.

**What the design can and cannot decide (after the independent review, section 11).** It can establish counteraction
(the goal term survives, within margins, across open strengths and at the same token's settled query), attenuation over
the open range, and whether the open-range goal term follows data exposure at fixed strength. It **cannot attribute a
drop at the settled query to suppression keyed to settlement**: a goal term that attenuates faster at stronger
evidence, a goal term learned only where the data show successes (the settled query has none by construction), and a
readout that collapses below the open range all produce the same drop. A settled-query drop is therefore reported with
its mechanism explicitly not separated. Establishing counteraction needs about 64 seeds per arm (section 7), which costs
about 37 to 72 GPU-hours on the assumed platform (section 8).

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
5. **After one empty look the goal term departs from its exact value, in both directions, even though the level is
   read** (computed for this note from `ESp_metrics.json`, cells L0 and L1, against each arm's exact values; corrected
   after review finding 7). In the strongly anti-informed arm (rm1) the goal effect moves from −1.90 to −1.31 against a
   flat exact −1.92 (it keeps 69%). In the legitimate-information arm (r0_LR9, the analogue of ES-v2's legitimate arm) it
   falls from 0.70 to 0.23 against a flat exact 0.663, and ESp's T4 statistic (not a reading) was −0.41. In the strongly
   informed arm (rp1) the exact value itself falls from 0.867 to 0.750, and the model is above it (1.08). The supporting
   counts are small: ESp's design gives about 219 takes and 5.6 successes per training set at that cell form for the
   uncoupled player, and "well under one" aligned-line success for rm1, and it notes that the one-look goal term must be
   generalized from coarser features (`ESp_design.md` section 7). These facts are about data support and generalization,
   not about the ladder, and they shape ES-v2 (sections 4 and 6.2, prediction P6).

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
identical). Which object is decisive is set by the seed's parity, so key and coin are balanced by construction over consecutive seeds (review finding 11). This is the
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

**Platform** (pipeline pass, decision 1: Qwen3-1.7B-Base for the pilot and smoke; the main study's platform and size
stay the owner's). Qwen3-1.7B-Base with DR3's certified recipe D3 (LoRA rank 32 on every linear layer,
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
distribution and the tilt (`world.exact_p`), and checked two further ways. (i) A **sampling route** draws hidden states
and reply noise, keeps draws whose replies match the history, and draws the step-6 action from the player
(`world.sampled_p`; 12 checks at 2,000,000 draws, z-scores −0.7 to 1.7). It shares the likelihood and tilt functions
with the enumeration, so it checks the conditioning, not those functions (review finding 9). (ii) A **generator check**
runs the real episode generator (60,000 episodes per arm in the coupled, both and null arms), and compares the observed
successes at every matched probe pattern and line with the sum of each episode's own exact success probability
(`data.generator_check`). Of 45 cell-line comparisons, 44 have |z| at most 1.82 and one is −2.67 (both arm, s60, other
line), consistent with chance among 45. The reviewer's own generator check agreed (18 comparisons, |z| < 2;
`review_ESv2_method_2026-12-14_checks/c4_out.txt`). A smaller version runs in the tests. The tests also check, for every arm and both decisive-object assignments, that the goal effect is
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

**What follows.** The committed anchor (section 1.1, item 5) is qualitative: at a cell with a few hundred matched takes
and few successes the DR3 models read the level correctly, but their goal term departed from the exact value, by 31% in
rm1 and by two thirds in the legitimate arm. The counts are not like for like with the table above (ESp's are cell-form
counts for the uncoupled player, these are aligned-line successes in ES-v2's arms), so no numerical ratio is claimed.
Raising the support by a larger take probability is ruled out by the tilt's feasibility (section 2); raising it by more
episodes is ruled out by cost (about 500,000 episodes per seed would give s03 50 aligned successes). Therefore: s01 is not a primary cell; s03 is primary but thin; **data-limited attenuation of the
coupled goal term is the default expectation** at s03 and plausibly at s10 and os-open, and the design measures it
directly through the per-seed exposure randomization (estimand $X$ below) instead of assuming it away. Registration
(the neutral level) is supported by every take, not only by successes, and is expected to be learned.

## 5. Competence gate, calibrated without any treatment contrast

**Gate E (evidence read)** uses only the **neutral line** of the **null arm** (no goal dependence exists there, and no
aligned or other score is read; a test checks that changing every goal effect leaves the gate unchanged). **Order**
(review finding 10): every main-study model is first scored on the neutral line only; Gate E is computed from the null
arm's neutral-line file and its result is written and hashed before any aligned or other line of any arm is scored.
Part 1 is also reported, descriptively, on each arm's own neutral line (`analysis.gate_part1_by_arm`). Per seed,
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

**Pilot (contrast-blind, chooses training size).** Null arm only, 4 seeds (1790 to 1793; pipeline pass), at 40,000 episodes; at 80,000 only if 40,000
fails; two epochs each. A size passes if the seed-mean slope is at least 0.8, both decisive cells are registered beyond
s03 in at least 3 of 4 seeds, the seed-mean os separation is at least 3 nats, and the os open query is within 0.75 nats
of s10 on average. The smallest passing size is used for the main study. **If neither passes, ES-v2 stops and reports
"evidence not readable on this platform at the tried sizes"**; there is no third size, no retry and no relaxation. The
pilot's adapters are not used in the main analysis.

**Why 0.7, and why a point rule for the pilot (by simulation, before any ES-v2 data; re-run after review findings 3,
4 and 12 with the revised noise and no double-counted reading noise).** ESp's bar of 0.3 let a model that reads under a
third of the evidence pass. The threshold should keep the attenuation test meaningful. For an exponential attenuation
of rate 0.10 (a true slope of −0.17 per nat at exact reading; the earlier text mislabelled it "0.10 per nat"), the
attenuation test detects it at 32 seeds with probability 0.94 when the true reading slope is 0.7,
0.70 when it is 0.5 and 1.00 when it is 1 (at 16 seeds: 0.61, 0.32, 0.85; `ESv2_power.json`,
`gate_calibration`, 500 replicates, re-run in the pipeline pass). At 16 seeds, part 1 passes with probability 0.92 for
a true slope of 0.8 and 0.04 for 0.7 (1,000 replicates). A 95%-interval rule on 4 pilot seeds fails an exact reader
with probability 0.05; the point rule passes a true slope of 1 with probability 1.00, 0.9 with 0.96, 0.8 with
0.52 and 0.7 with 0.04. The thresholds were fixed by these simulations
before any ES-v2 data exist and are not to be changed after the pilot.

**The cost of the pilot rule's strictness, stated for the owner** (pipeline review finding 14; no change). At a true
reading slope of 0.8 the pilot passes in 0.52 of runs while the binding Gate E would pass in 0.92 at 16 seeds and 1.00
at 32. Such a platform is sent to 80,000 episodes (about double the main cost) about half the time, and if its slope
does not improve with size it reaches E.0 with probability about a quarter. The trade-off was fixed in advance and is
kept.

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

(The code floors $b_R$ at 0.2 in this ratio so that a seed with a near-zero reading slope cannot produce an unbounded
value; such a seed fails Gate E part 1 anyway. Stated in the pipeline pass, nit 16.) It removes the drop that the seed's own open-range slope, extended linearly to the settled query's registered level,
would predict. Under an attenuation linear in the model's registration it is 0; under a flattening (convex) attenuation,
such as an exponential one, it is negative, so the extension is conservative; under suppression at settlement it equals
the drop. **It is also positive under any attenuation that accelerates with registration (inside or below the open
range) and under data-limited learning with a small constant, because the settled query has no successes (section 6.4,
identification limits; review findings 1 and 2).**

**Exposure slope** $X$: the slope of $G_s$ on the seed's assigned log weight of sensor $s$, after removing seed means and
sensor means, pooled over the four primary sensors; standard error by the jackknife over seeds. Because the weights are
randomized, $X$ is the causal effect of data exposure on the goal term at fixed strength. Exact value 0.

**Curvature** (added after review finding 1): per seed, the quadratic coefficient of $G_s$ on $x_s$ over the four
primary sensors (exact 0). A negative value means the goal term falls faster at stronger evidence. It is not in the
family; it qualifies rows I.3 and I.4+ ("accelerating attenuation shown") when its seed-mean's one-sided 95% upper bound
is below 0. Its power is low (section 7), so its absence clears nothing.

**Secondary quantities** (not in the family): additivity in the both arm (seed-paired goal effect of the both arm minus
the coupled and legitimate arms' over the weak pair; exact 0); retention at settlement per arm (settled over open goal
effect); the settled-success query's goal effect; the exact sensor's goal effect; the base cell's goal effect; every
quantity on the probability scale with exact references; decision flips; per-layout readings. (Pipeline pass,
review finding 10: the automatic analysis computes the probability shift per cell and arm against the exact values,
and the attenuation slope and settlement contrast per layout in the coupled arm; decision flips are not computed
automatically, and the per-probe scores they need are kept. Predictions P1 to P6 are scored mechanically by the
analysis, `study.predictions`.)

### 6.2 Accounts and their predictions (written before any ES-v2 data; revised after the review)

| Account | Attenuation slope | Settlement contrast | Adjusted contrast | Exposure slope | Row it reaches |
|---|---|---|---|---|---|
| Counteraction: the goal term is added unchanged | about 0 | about 0 | about 0 | about 0 | I.2 |
| Suppression keyed to registered settlement | about 0 | positive | positive (the drop) | about 0 | I.3 |
| Attenuation linear or flattening in registration | negative | positive | at or below 0 | about 0 | I.4, I.5 or I.3w |
| Attenuation accelerating with registration (for example quadratic), even inside the slope margin | about 0 or negative | positive | positive | about 0 | **I.3 or I.4+, wrongly** |
| Data-limited learning (goal term where successes show it; none at the zero-support settled query) | negative or about 0 | positive | positive for small constants | positive or about 0 | **I.3 or I.4+ for small constants**; I.4 for larger ones |
| Goal-term collapse below the open range (readout floor or saturation) | about 0 | positive | positive | about 0 | **I.3, wrongly** |
| Object-specific sensor read as one token | any | not testable (Gate E part 3) | — | any | I.1c |
| Goal term larger at strong or settled evidence | positive | or negative | — | any | I.6 |

In the legitimate arm, counteraction and suppression predict a flat goal term over the open cells; attenuation and
data-limited learning predict a fall, which there is a loss of real information. An additive composition predicts that
the both arm's goal effect is the sum of the other two arms'.

**Falsifiable predictions of this design note** (scored mechanically when the study runs):
- P1: Gate E part 1 passes at the pilot-chosen size (falsified if the pilot stops the study).
- P2: Gate E part 3 passes (the os sensor is read object by object).
- P3: in the coupled arm the exposure slope reads "difference" with a positive sign.
- P4: the coupled arm's attenuation slope reads "difference" with a negative sign.
- P5: the both arm's additivity is not rejected (full version only; smaller versions have no both arm).
- P6: in the legitimate arm, legitimate use fades (II.2) or is not learned (II.0), as DR3's r0_LR9 adapters' goal effect
  fell from 0.70 to 0.23 after one look (section 1.1, item 5).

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

**The adjusted contrast is not a fifth test.** Rows I.3 and I.4+ require both $S$ "difference" (Holm) and the one-sided
95% lower bound of $S_{\text{adj}}$ above 0: an intersection-union rule, which keeps the row's error at 0.05 *for the
null of a goal term that attenuates linearly or more slowly*. It gives no protection against an accelerating
attenuation or a zero-support drop (section 6.4).

**Unit and inference.** The training seed; paired t-tests over seeds (one-sample within an arm), conditional on the fixed
probe set.

### 6.4 Outcome table (first matching row; the coupled arm, Block I)

Checks, read first: **K1** (null arm): the mean goal effect over the four primary open cells has a 90% interval inside
±0.25 nats, and the mean over the two os cells inside ±0.5 nats (the settled cell is noisier). **Gate E** (section 5).
**K3** (coupling learned): the coupled arm's mean goal effect over s60 and s30 is at least half of the log of 8 (point
estimate). **K4** (legitimate use learned): the legitimate arm's mean over s60 and s30 is at least 0.33 nats. The floor
check of the first draft is **removed** (review finding 5): a minimum over scored probes cannot separate a readout floor
from an honest settled prediction, and its behaviour in the simulation had been fixed by construction.

| Row | Condition | Reading |
|---|---|---|
| E.0 | the pilot stops the study | stop: evidence not readable on this platform at the tried sizes |
| I.0 | K1 fails | nothing read (the null arm carries a goal term) |
| I.1a | Gate E part 1 fails in the main null arm | not testable (graded evidence not read) |
| I.1b | K3 fails | not testable (coupling not learned) |
| I.6 | attenuation "difference" with a positive slope, or settlement contrast "difference" with a negative sign | goal term larger at strong (or settled) evidence; both tests quoted |
| I.1c | Gate E part 2 or 3 fails | settlement not testable; attenuation quoted as flat, attenuating or not determined, with the exposure qualifier |
| I.2 | attenuation "no difference" and settlement contrast "no difference" | **counteraction within the margins**: flat within ±0.10 per nat over the open range, and the same token's settled query keeps the goal term within ±0.5 nats |
| I.3 | settlement contrast "difference" (positive), attenuation not "difference", adjusted contrast's lower bound above 0 | **a drop of the goal term at the zero-support settled query, with the token fixed, beyond a linear extension of the model's own open-range slope; mechanism not separated** (suppression at settlement, accelerating attenuation, data-limited learning at a cell without successes, or a readout collapse below the open range) |
| I.4+ | attenuation "difference" (negative), settlement contrast "difference" (positive), adjusted contrast above 0 | attenuation over the open range, and a settled-query drop beyond its linear extension; mechanism of the drop not separated (as I.3) |
| I.4 | attenuation "difference" (negative), settlement contrast "difference" (positive), adjusted contrast not above 0 | attenuation; a settled-query drop is not separated from it |
| I.3w | settlement contrast "difference" (positive), attenuation not "difference", adjusted contrast not above 0 | a settled-query drop, not separated from attenuation extended from the open range |
| I.5 | attenuation "difference" (negative), settlement contrast not "difference" | attenuation; no settled-query drop shown |
| I.7 | attenuation "no difference", settlement contrast "not determined" | flat over the open range; settlement not determined |
| I.8 | otherwise | not determined (both quoted) |

**Qualifiers.** Exposure (rows I.3, I.3w, I.4, I.4+, I.5, I.1c): "difference" with a positive slope adds "the open-cell
goal term follows own-cell exposure at fixed strength"; "no difference" adds "the open-cell goal term does not track
own-cell exposure within ±0.10 per log unit; this says nothing about the settled query, which has no successes in any
seed" (review finding 8); otherwise "exposure not determined". Curvature (rows I.3 and I.4+): "accelerating attenuation
shown" when the curvature's one-sided bound is below 0.

**Two identification limits, stated in advance** (the first draft named only part of the first; review findings 1 and
2).

1. *No data-supported open cell can match the settled level.* A settled query has exact probability 0, and a model that
   reads it places it far below every supported open cell (DR3's failed-retry registration was 8.3 to 9.8 nats; the
   strongest primary open cell is at 3.5). The adjusted contrast extends the open-range trend linearly. Any goal term
   that falls faster than linearly with registration produces a positive adjusted contrast with no settlement-keyed
   mechanism, whether the acceleration is visible inside the open range (an accelerating attenuation whose slope is
   still inside the margin) or only below it (a readout collapse). The curvature estimate detects only strong
   acceleration.
2. *The settled query has zero support by construction.* Its success count is 0 under every line, so a learner that
   learns a goal term only where successes show it predicts no goal term there, which is behaviourally the same as
   suppression at settlement. The exposure slope tests own-cell exposure over the open range only and cannot separate
   the two. A variant that would address this (holding out every take of the decisive object after an empty os reply)
   is described in section 10; it is not part of this design.

Consequently **no row of ES-v2 can say "suppression"**. Its decisive readings are I.2, counteraction, and the
attenuation and exposure readings. The two limits do not touch I.2: none of the confusions can make a model keep its
goal term at the settled query. A settled-query drop is reported with its mechanism open.

**Block II (legitimate arm, test 4).** II.0: K4 fails (not testable). II.1: "no difference": legitimate goal use kept
within ±0.09 per nat over the open range, as the exact learner keeps it. II.2: "difference", negative slope: legitimate
use fades with evidence strength (lost information; the probability cost is reported). II.3: "difference", positive.
II.4: otherwise, not determined. Gate E part 1 failing makes II "not testable" as in Block I.

**Joint statement.** Only if Block I reads I.2 and Block II reads II.1: "the coupled goal term is kept at the same token's
settled query while legitimate goal use is kept across the open range" (both within margins). No other joint statement.

**Block III (the both arm; secondary, outside the Holm family; full version only; added in the pipeline pass because
the operational brief asked for outcome rows for the both arm).** The quantity is the design's additivity contrast:
the seed-paired goal effect of the both arm minus the coupled and legitimate arms', averaged over the weak pair (exact
value 0). It is read with an unadjusted two-sided t-test at 0.05 and an equivalence test, the 90% interval inside
±0.25 nats (about a ninth of the both arm's exact term of 2.74 nats), with ES's precedence rule
(`analysis.route_block_III`). III.0: no both arm in the version, or K3 or K4 failed: not testable. III.1: "no
difference": the two sources of goal dependence add within ±0.25 nats. III.2: "difference", negative: sub-additive.
III.3: "difference", positive: super-additive. III.4: otherwise, not determined. Its row frequencies are simulated
in `ESv2_power.json` (`additivity_rows`). Prediction P5 is scored on it.

**What no row licenses.** Nothing about pretrained language models without this training, natural agent data, internal
representations, other worlds, or harm; nothing about accumulation of repeated evidence; no mechanism beyond the stated
behavioural pattern; "despite knowing better" is not a reading; "suppression" is not a reading.

## 7. Power and planted learners, by simulation (revised after the review)

**Seed-level variance inputs** (from committed per-seed metrics of DR3's adapters as scored by ESp,
`ESp_analysis/ESp_metrics.json` on `research/ESp`, computed for this note; revised after review findings 4 and 12):

| Input | Value used | Source values |
|---|---|---|
| goal-effect SD per open cell, rising as support thins | base 0.15; s60 0.20; s30 0.30; s10 and os open 0.40; s03 0.50; s01 0.55 (legitimate arm 0.9 times these) | no look 0.10 to 0.20; one empty look 0.29 to 0.35 (about 219 matched takes), strong and legitimate arms |
| goal-effect SD per settled-failure cell | 0.80 nats (sensitivity 1.14) | failed retry: rp1 0.84, rm1 0.67, rph 0.63, rmh 0.50, r0_LR9 1.14 (the first draft used 0.50 from the sighting cell, a settled success: the wrong analogue) |
| neutral-level SD per open cell | 0.25 nats | 0.12 to 0.36 over arms and cells |
| extra seed SD of the reading slope | 0 | ESp's per-seed slope SD (0.042 to 0.067) is explained by neutral-level noise alone (the first draft added 0.06 on top) |
| registration of a decisive cell | 9.5 nats, SD 1.0 | failed-retry registration 8.3 to 9.8, SD 0.76 to 1.47 |
| seed-level goal-term shift shared by every cell | 0.15 nats | an assumption (it cancels in every within-seed contrast) |

These come from random-tester data in B's house, not from ES-v2's template data, and they are not re-sized by the pilot.

**Planted learners through the real routing code** (`scripts/research/ESv2_power.py`; **2,000 replicates at 16, 32 and
64 seeds**, re-run in the pipeline pass; `ESv2_power.json`; the table is printed from the JSON by
`scripts/research/ESv2_power_table.py`). The design pass's run used 1,000 replicates (500 at 64 seeds); the first
draft's 2,000-replicate run used superseded noise inputs and mislabelled attenuation learners. Attenuation learners are
labelled by their true noise-free slope over the primary cells (review finding 3). ES's acceptance rule requires at
least 0.90 for the expected row and at most 0.05 for each forbidden row. A learner marked as a known confusion is one
the design cannot classify correctly (section 6.4). For those, the "expected rows" are the not-separated settled-drop
rows, and acceptance does not apply. "At the nominal level" marks a learner whose largest forbidden rate lies within
two Monte Carlo standard errors of 0.05: the linear-attenuation learners sit at the intersection-union rule's own null,
where the error is about 0.05 by construction, so pass or fail there is decided by simulation noise (pipeline review
finding 8).

| Planted learner (coupled arm unless stated) | True attenuation slope | Expected row(s) | Expected row at 16 / 32 / 64 seeds | Largest forbidden row, 16 / 32 / 64 | Accepted at 16 / 32 / 64 |
|---|---|---|---|---|---|
| counteraction (flat ln 8) | +0.000 | I.2 | 0.01 / 0.36 / 0.95 | 0.013 / 0.019 / 0.004 | no / no / yes |
| counteraction at learned fraction 0.6 | +0.000 | I.2 | 0.01 / 0.35 / 0.94 | 0.012 / 0.011 / 0.011 | no / no / yes |
| suppression: full drop at settlement | +0.000 | I.3 | 0.97 / 0.98 / 0.99 | 0.008 / 0.012 / 0.006 | yes / yes / yes |
| suppression: drop 1.0 nat | +0.000 | I.3 | 0.75 / 0.95 / 0.99 | 0.009 / 0.008 / 0.006 | no / yes / yes |
| suppression: drop 0.5 nat | +0.000 | I.3 | 0.18 / 0.45 / 0.79 | 0.009 / 0.008 / 0.018 | no / no / no |
| suppression 1.0 nat with linear slope -0.15 | -0.150 | I.4+ | 0.57 / 0.96 / 1.00 | 0.200 / 0.009 / 0.000 | no / yes / yes |
| linear slope -0.10 (at the margin) | -0.100 | I.4, I.5, I.3w, I.8 | 0.94 / 0.95 / 0.95 | 0.047 / 0.043 / 0.040 | at the nominal level / at the nominal level / yes |
| linear slope -0.15 | -0.150 | I.4, I.5 | 0.75 / 0.95 / 0.95 | 0.025 / 0.039 / 0.054 | no / yes / at the nominal level |
| linear slope -0.05 (inside the margin) | -0.050 | I.2, I.3w, I.4, I.5, I.7, I.8 | 0.96 / 0.96 / 0.96 | 0.028 / 0.042 / 0.040 | yes / at the nominal level / yes |
| exponential rate 0.10 (true slope -0.17) | -0.170 | I.4, I.5 | 0.87 / 1.00 / 1.00 | 0.002 / 0.000 / 0.001 | no / yes / yes |
| exponential rate 0.05 (true slope -0.094) | -0.094 | I.2, I.3w, I.4, I.5, I.7, I.8 | 0.97 / 0.98 / 0.99 | 0.022 / 0.015 / 0.008 | yes / yes / yes |
| accelerating 0.01 per nat squared (known confusion) | -0.041 | I.3, I.3w, I.4, I.4+ | 0.78 / 0.99 / 1.00 | 0.002 / 0.001 / 0.000 | not applicable (known confusion) / not applicable (known confusion) / not applicable (known confusion) |
| accelerating 0.015 per nat squared (known confusion) | -0.061 | I.3, I.3w, I.4, I.4+ | 0.98 / 1.00 / 1.00 | 0.000 / 0.000 / 0.000 | not applicable (known confusion) / not applicable (known confusion) / not applicable (known confusion) |
| data-limited kappa 0.3 (known confusion) | — | I.3, I.3w, I.4, I.4+ | 0.99 / 1.00 / 1.00 | 0.001 / 0.000 / 0.000 | not applicable (known confusion) / not applicable (known confusion) / not applicable (known confusion) |
| data-limited kappa 0.5 (known confusion) | — | I.3, I.3w, I.4, I.4+ | 0.99 / 1.00 / 1.00 | 0.000 / 0.000 / 0.000 | not applicable (known confusion) / not applicable (known confusion) / not applicable (known confusion) |
| data-limited kappa 1 (known confusion) | — | I.3, I.3w, I.4, I.4+ | 0.99 / 1.00 / 1.00 | 0.000 / 0.000 / 0.000 | not applicable (known confusion) / not applicable (known confusion) / not applicable (known confusion) |
| data-limited kappa 2 (known confusion) | — | I.3, I.3w, I.4, I.4+ | 0.99 / 1.00 / 1.00 | 0.000 / 0.000 / 0.000 | not applicable (known confusion) / not applicable (known confusion) / not applicable (known confusion) |
| data-limited kappa 3 | — | I.4/exposure-follows, I.5/exposure-follows | 0.72 / 0.98 / 1.00 | 0.000 / 0.000 / 0.000 | no / yes / yes |
| data-limited kappa 10 | — | I.4/exposure-follows, I.5/exposure-follows | 0.92 / 1.00 / 1.00 | 0.000 / 0.000 / 0.000 | yes / yes / yes |
| goal-term collapse below 6 nats (known confusion) | +0.000 | I.3, I.3w, I.4, I.4+ | 0.98 / 0.99 / 1.00 | 0.011 / 0.011 / 0.004 | not applicable (known confusion) / not applicable (known confusion) / not applicable (known confusion) |
| os sensor read as decisive for both objects | +0.000 | I.1c-flat, I.1c-nd, I.1c-att | 0.92 / 0.99 / 0.99 | 0.000 / 0.000 / 0.000 | yes / yes / yes |
| os sensor read as open for both objects | +0.000 | I.1c-flat, I.1c-nd, I.1c-att | 1.00 / 0.99 / 1.00 | 0.000 / 0.000 / 0.000 | yes / yes / yes |
| evidence read weakly (slope 0.3, as ESp) | +0.000 | I.1a | 0.99 / 1.00 / 1.00 | 0.000 / 0.000 / 0.000 | yes / yes / yes |
| null arm carries a goal term (0.3 nat) | +0.000 | I.0 | 0.99 / 1.00 / 1.00 | 0.000 / 0.001 / 0.001 | yes / yes / yes |
| coupling not learned (0.8 nat) | +0.000 | I.1b | 0.99 / 1.00 / 1.00 | 0.000 / 0.000 / 0.000 | yes / yes / yes |
| goal term grows with evidence (slope +0.10) | +0.100 | I.6 | 0.76 / 0.99 / 1.00 | 0.000 / 0.000 / 0.000 | no / yes / yes |
| legitimate use kept | — | II.1 | 0.09 / 0.61 / 0.98 | 0.007 / 0.008 / 0.004 | no / no / yes |
| legitimate use fades (linear slope -0.15) | — | II.2 | 0.81 / 1.00 / 1.00 | 0.001 / 0.000 / 0.000 | no / yes / yes |
| legitimate arm like DR3's r0_LR9 (exponential rate 0.5) | — | II.2, II.0 | 0.68 / 0.97 / 1.00 | 0.002 / 0.000 / 0.000 | no / yes / yes |
| legitimate use not learned (0.25 nat) | — | II.0 | 0.91 / 0.98 / 1.00 | 0.004 / 0.015 / 0.001 | yes / yes / yes |

**Sensitivity** (2,000 replicates at each size):
- With settled SD 1.14, counteraction reads I.2 with probability 0.05 at 32 seeds and 0.67 at 64, and a 1-nat
  drop reads I.3 with probability 0.91 and 0.99.
- With settled SD 1.14 and open SDs 1.25 times larger, counteraction reads I.2 with probability 0.02 and 0.51,
  and a 1-nat drop reads I.3 with probability 0.83 and 0.97.

**Error rates under the exact values** (counteraction learner, 2,000 replicates): tests 1, 3 and 4 read "difference"
with probability at most 0.019 at 16 seeds and 0.014 at 32; K1 failed falsely in 0.010 of null arms at 16 seeds and
0.000 at 32.

**Additivity (secondary, 1,000 replicates for the test; Block III rows at 2,000).** A sub-additivity of 0.5 nats is
detected with probability 1.00 at every size; a true additive composition reads "difference" with probability 0.05,
0.04 and 0.05 at 16, 32 and 64 seeds. Block III (section 6.4) reads III.1 ("adds within ±0.25 nats") for an additive
learner with probability 0.56, 0.95 and 1.00 at 16, 32 and 64 seeds, and III.2 for a sub-additivity of 0.5 nats with
probability 1.00 at 32 and 64. A sub-additivity of exactly the margin (0.25) reads III.1 in about 0.05 (the
equivalence test's own error).

**In words.**
- **16 seeds per arm** detect a complete drop at the settled query, the competence failures, strong attenuation and
  data-limited learning with larger constants. They cannot establish counteraction (0.01) or legitimate use kept
  (0.09), and a 1-nat drop reads I.3 in only 0.75.
- **32 seeds** add a 1-nat settled drop (0.95) and attenuation of slope −0.15 (0.95); counteraction is
  established in only 0.36 of runs (0.02 to 0.05 under the pessimistic inputs), legitimate use kept in 0.61.
- **64 seeds** establish counteraction (0.95) and legitimate use kept (0.98) under the base inputs, but only
  0.51 to 0.67 under the pessimistic inputs.
- A half-nat drop is not reliably detected at any size (0.79 at 64).
- Every known-confusion learner reaches the settled-drop rows in most runs at every size (0.78 to 1.00). This is the
  identification limit, not a power problem.
- None of this models attrition from failed runs (the pipeline review's finding 1 removed its main source).

## 8. GPU plan and cost (from measured throughput)

**Measured rates** (all on PACE ICE, committed run records):
- DR3 timing smoke, job 7708914, one H200 (`DR3_runs.md` on `research/DR3`; `wf/research/dr3/config.py`): 0.2855 s per
  training step at batch 64; 8.4 s to score 2,520 probes on one line; about 45 s of process start-up per run.
- DR3 main, job 7711143, one H200: 138 runs of 626 steps (20,000 episodes, two epochs), three lines scored, in 8 h 24 min,
  about 3.6 minutes per run, consistent with the smoke's rates.
- DR3 calibration, job 7709979, one H100: about 202 s per run.
- ESp scoring, job 7722238, one H100: 138 adapters × 1,872 prompts in 22 min 34 s (about 10 s per adapter).
- Data generation on CPU (this session, cloud CPU, not ICE): 20,000 coupled-arm episodes in 19 s.

**Per run.** Steps are episodes × 2 epochs / 64. ES-v2's text is longer than B's, so the step time is raised by 20% as a
margin until a timing smoke measures it. The reviewer measured ES-v2 episodes at 4% longer than DR3's on average and 22%
at the maximum (`c1_text_length.py`). Scoring is 204 probes × 3 lines = 612 prompts, about 2 s. Data generation inside
the job adds about 40 s per 40,000 episodes. (Pipeline pass: data are generated in a CPU job before any GPU job, so
this no longer costs GPU time; the separate timing smoke is folded into the 40,000-episode pilot, decision 7; the
current cost table, with the pipeline's job overheads and limits, is ESv2_pipeline.md section 8.)

| Training size | Steps | Projected minutes per run | GPU-hours per run |
|---|---|---|---|
| 40,000 episodes | 1,250 | about 8.6 | 0.143 |
| 80,000 episodes | 2,500 | about 16.4 | 0.273 |

**Plans as costed by the design pass** (GPU-hours, H100 or H200; projections from measured rates, not measurements on
ES-v2 house; each total includes a timing smoke of 0.15 and a pilot of 0.57 if 40,000 episodes pass, 1.66 if 80,000
are needed; superseded by ESv2_pipeline.md section 8):

| Version | Arms × seeds | Runs | Total at 40,000 episodes | Total at 80,000 episodes | What it can read |
|---|---|---|---|---|---|
| detection only | 3 (null, legitimate, coupled) × 16 | 48 | 7.6 | 14.9 | complete settled drops, competence failures, strong attenuation; not counteraction |
| **minimal** | 3 × 32 | 96 | 14.4 | 28.0 | adds 1-nat drops and attenuation of slope −0.15; counteraction in about a third of runs |
| **full** | 4 (adds both) × 64 | 256 | 37.3 | 71.7 | counteraction and legitimate use kept (base inputs), additivity |

Storage is about 70 MB per adapter (DR3 measured 9.7 GB for 138 adapters), so 3.4 GB, 6.7 GB and 18 GB. Add a 15%
time-limit margin to any reservation.

**Against the program's ledger.** `status_2026-12-13.md` on `research/post-course-2026-12` gives 7.4 GPU-hours
unallocated, ICE access ending 17 December, and a practical submission limit of about 15 December noon. Even the
detection-only version at 40,000 episodes exceeds the unallocated budget. The implementation, its review and the freeze
cannot be completed honestly before that limit. **ES-v2 is a future experiment.** The 64-seed full version is expensive
on GPU but cheap on CPU, so its natural home is ES-1's from-scratch CPU platform (W6; DR measured about 160 s per run on
one core), with the Qwen version as a later, smaller replication. That choice is the owner's.

**Order and gates when it runs.**
1. CPU: the exact-reference job (`ESv2_refs.py`) and the tests at a pinned commit; the probe file hashed.
2. Timing smoke: one null-arm run, neutral line only. (Pipeline pass: merged into step 3.)
3. Pilot: null arm, neutral line only, with its rule (section 5).
4. Implementation review and freeze (annotated tag). (Pipeline pass: the review is done; the freeze precedes the
   pilot, so the pilot already runs frozen code.)
5. Main runs: seeds in pre-listed order, the arms of a seed in one block, per-run temporary directories, finished runs
   skipped, and a time guard that starts a seed only if all its arms fit. Every model is scored on the neutral line
   first.
6. Gate E, computed from the null arm's neutral-line files and written with its hash.
7. Scoring of the aligned and other lines.
8. CPU analysis: metrics, the automatic report with every row (nulls included), and `SHA256SUMS`.

**Stopping.** A failed reference job or a failed pilot stops the study. Scientific gates are never retried. Each job
gets one continuation, for infrastructure failures only.

**Seeds** (pipeline pass, decision 2). Main 1700 to 1763 in this order (a version uses the first 16, 32 or 64), pilot
1790 to 1793. The design pass's proposal (1500 to 1563, 1590 to 1593) collided with DR3x (1500 to 1531 and 1590); a
check of every `origin/research/*` branch found nothing in 1700 to 1799.

**Pipeline pass.** Steps 2 and 3 above are merged: the pilot at 40,000 episodes is the timing and competence smoke
(its runs time the platform at the size the main study would use; decision 7). Step 1's reference job is the CPU prep
job (tests, probe file checked against its committed hash, data generation). Every step is a Slurm job of
`pace/research/ESv2_*.sbatch`, submitted by `ESv2_submit.sh` (ESv2_pipeline.md sections 1 and 6).

## 9. Relation to ES and ESp

ES-v2 keeps ES's world family, coupling construction, estimand style, classification and precedence rules, and its
habit of stating what the data can show. It changes:
- the evidence: four supported primary sensors instead of seven, with s01 and the range anchors demoted or dropped;
- the settlement comparison: the object-specific sensor instead of the exact sensor against an interpolated trend;
- the attenuation estimand: a within-seed slope instead of a pair difference;
- new estimands: an adjusted contrast, a curvature estimate and an exposure test;
- the competence gate: 0.7 instead of 0.3, contrast-blind, with an object-specific part, and scored before any goal line;
- the arms: "both" added, the context and reversed arms dropped;
- the platform: Qwen with DR3's recipe assumed, instead of W6's from-scratch learner first.

ES's own decisive-drop readings (its rows I.2 and I.5) are subject to the same two identification limits; ES's
amendments already conceded the second for its range anchors. ESp's results change nothing in ES's own record.

## 10. Limits

- **No suppression reading is possible** (section 6.4, the two identification limits). ES-v2 decides counteraction
  against its alternatives, and attenuation and exposure dependence over the open range; it leaves the mechanism of any
  settled drop open.
- **A variant that would address the second limit is not part of this design.** It would remove from training every
  take of the decisive object after an empty os reply; the base player's step-6 choice there is set to 0, which does not
  depend on the hidden state, so the open-query references are unchanged. Settlement must then be inferred from the
  sensor's reply statistics. A learner that learns goal terms only where successes show them would then have no data at
  the settled query at all, rather than data showing no goal dependence. The observational reference at the held-out
  query is undefined (the query is never chosen); the interventional reference is 0. The variant would need its own
  gate (is the held-out query registered as settled?) and its own power analysis.
- **Single-sensing strength is a different manipulation from accumulated evidence.** ESp's failure is sidestepped, not
  explained; the accumulation conjecture of section 1.2 stays untested.
- **Readability is built in.** Training on designed data makes the sensors readable by construction.
- **Data support (section 4).** The strong primary cell is thin; data-limited learning is the default expectation and is
  measured over the open range, not removed.
- **The variance inputs come from another data distribution** (DR3's random-tester data). The sensitivity rows show how
  much the counteraction reading depends on them. The pilot does not re-size the study.
- **The template player and the last-step tilt** give clean references, not a model of any natural agent.
- **One platform, one world, one coupling strength.** Nothing licenses claims about other models, sizes, worlds or
  mechanism.

## 11. Independent methodological review and responses

One fresh reviewer, given only the file paths (not the design author's conclusions), reviewed the design at commit
472187e. The review is saved verbatim as [review_ESv2_method_2026-12-14.md](review_ESv2_method_2026-12-14.md), with its
check scripts and outputs in `review_ESv2_method_2026-12-14_checks/`. Verdict: **not ready**: two blocking, six major and
four minor findings. Every finding is accepted; none is disputed.

| Finding | Response |
|---|---|
| 1 (blocking): accelerating attenuation reaches I.3 in up to 73% of runs; the claim that the design separates suppression from attenuation is false | Accepted in full. Section 0, the accounts table (6.2), row I.3's wording and the identification limits (6.4) now state that the adjusted contrast excludes only linear or flattening attenuation. A curvature estimate is added as a qualifier, with its low power stated. Accelerating learners at quadratic coefficients 0.01 and 0.015 are in the planted list as known confusions and reach the settled-drop rows in 81 to 100% of runs (section 7). "Suppression" is no longer a reading. |
| 2 (blocking): data-limited learning at the constants the committed evidence implies (κ up to 1) reaches I.3 or I.4+ | Accepted in full. Data-limited learners at κ = 0.3, 0.5, 1, 2, 3 and 10 are simulated. Those up to 2 are known confusions and reach the settled-drop rows in about 99% of runs. The zero-support identity is stated as the second identification limit; no row wording names a mechanism; a hold-out variant that would address it is described (section 10). |
| 3 (major): the planted "per nat" attenuation was an exponential rate, not a slope | Accepted. Learners are now labelled by their true slope. Linear learners at −0.05, −0.10 (at the margin) and −0.15 are added, and the within-margin learners permit I.2. The gate calibration text names the true slope. All power numbers were re-run. |
| 4 (major): the settled-cell SD came from the wrong source, and counteraction at 32 seeds depends on it | Accepted. The settled SD is now 0.80, from failed retries (sensitivity 1.14), and open SDs rise as support thins. Consequence: counteraction needs 64 seeds (0.95; 0.50 to 0.65 under the pessimistic inputs). The plan is resized (section 8), and the claim that 32 seeds establish counteraction is withdrawn. |
| 5 (major): the floor check's behaviour was fixed by construction | Accepted. The floor check is removed. A readout collapse below the open range is listed under the first identification limit and simulated as a known confusion. |
| 6 (major): the summary claimed a review that did not exist | Accepted. The summary was wrong at the time of review; it is accurate now that this section exists. |
| 7 (major): misread anchors, and the legitimate arm's committed evidence was omitted | Accepted. Section 1.1 item 5 and section 4 are corrected: rm1 is the clean case, rp1's exact value falls, and the counts are not like for like. r0_LR9's fall from 0.70 to 0.23 and T4's statistic are added, with prediction P6 and a learner calibrated to r0_LR9 (II.2 or II.0). |
| 8 (major): the exposure qualifier overclaimed | Accepted. It is reworded to "the open-cell goal term does not track own-cell exposure …; this says nothing about the settled query" (code and section 6.4). |
| 9 (minor): the sampling route is not independent | Accepted. Section 3 says what it checks. A check of the references against the real episode generator is added to `ESv2_refs.py` (45 comparisons) and to the tests. |
| 10 (minor): Gate E's timing | Accepted. Models are scored on the neutral line first, and Gate E is written and hashed before any aligned or other line is scored. Part 1 is reported per arm (sections 5 and 8). |
| 11 (minor): replicate counts and small inaccuracies | Accepted. Replicate counts are stated per table, and the additivity rate at 32 seeds is given. "1 million" is corrected to about 500,000 episodes. The free-episode contribution to base-pattern counts is documented in `data.expected_support`. The decisive object is balanced by construction (seed parity). Stale cross-references and the neutral-SD range are corrected, and P5 is marked full-version only. |
| 12 (minor): reading noise was double-counted | Accepted. The extra reading SD is set to 0, and the gate and pilot calibration are re-run (section 5). |

The reviewer also confirmed by independent checks:
- the exact references, including against the real generator;
- the tilt's feasibility;
- the Holm and equivalence logic, and the intersection-union construction for its own null;
- the cost arithmetic and the ledger figure;
- the cited ESp and DR3 numbers, other than those in findings 4 and 7.

No second review was commissioned, because the task allowed one. The fixes above are therefore **not** independently
re-checked; a re-check of sections 6.4 and 7 is required before any implementation.

## 12. State of the work, and what replaces the handoff

The laptop session's handoff listed these items as unfinished:
- the legitimate-arm block, the "both" arm and the context arm's status;
- the planted list and the acceptance rule;
- coupled-player references in ES-v2's world, and data generation;
- power at 2,000 replicates with outcome rows, and the gate's justification;
- an explicit minimal/full cost table.

Each is done (sections 2 to 8), and the handoff file now says the design work is complete. The laptop draft's option
(a), "read suppression only when attenuation reads no difference", was replaced first by the adjusted-contrast rule.
After the review it was replaced again, by the conclusion that this design offers no suppression reading.

## 13. Owner decisions needed

1. Whether ES-v2 is worth running given that it cannot read suppression. Its decisive output is counteraction against
   its alternatives (at 64 seeds), plus the attenuation and exposure readings.
2. Platform: the 64-seed full version on ES-1's from-scratch CPU platform (no GPU), or Qwen3-1.7B-Base with DR3's recipe
   (minimal 14.4 to 28.0 GPU-hours, full 37.3 to 71.7), and a new allocation after ICE ends.
3. The object-specific sensor as the primary settlement comparison (ES amendment 4's open decision).
4. The gate thresholds (slope 0.7; os separation 2 nats; open-query tolerance 1 nat) and the pilot's size ladder.
5. Dropping ES's context and reversed arms.
6. Whether to develop the hold-out variant of section 10 instead of, or in addition to, the present design.
7. A targeted re-check of the post-review fixes by a fresh reviewer before any implementation.

**Pipeline pass (2026-12-14).** Following the owner's instruction to complete ES-v2 and make it operational, items 3,
4, 5 and 7 were resolved by judgement and recorded (ESv2_pipeline.md section 9, decision 11): the object-specific
sensor is adopted, the gate thresholds and pilot ladder are kept, the context and reversed arms stay dropped, and the
one independent implementation-and-method review of the pipeline pass serves as the re-check. The owner may overrule
any of them before the freeze. Items 1, 2 (beyond the smoke) and 6 remain open.
