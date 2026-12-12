# SIcal: a reliably competent natural world model for later selective-invariance tests (design, version 2)

**Status.** Version 2, after two independent reviews and a confirming review (section 12). **Frozen** at the annotated
tag below, before any SIcal GPU job and any SIcal score; CPU dry runs 7704283 and 7704387 (`SIcal_runs.md`). Branch `research/SIcal`, from `research/SI2c` at 1fe47e5. ICE folder `research/SIcal`;
job prefix `SIcal-`; nice 300; ledger study `SIcal`, hard cap 3.0 GPU-hours; at most 3 queue slots; scratch cap 2 GB.
Freeze tag `research-SIcal-design-frozen-2026-12-12`.

**Post hoc, new question on new data.** SIcal was designed on 2026-12-12, after SI2 and SI2c stopped at SI2's
competence rule and after their numbers had been seen. Those published numbers motivated both the choice of the
candidate recipe and the sizing of the rule. The primary verdict is pre-specified here for a new question (is one
particular recipe reliably competent?) and is decided on new data only: fresh training seeds and fresh probe files.

**What SIcal does not do.** It does not relax, re-read or re-apply any earlier criterion. SI2's and SI2c's readings
stand as written ("not testable here"). SIcal does not claim that SI2c's descriptive support curve is confirmatory; it
is not. SIcal computes and persists no dependence of the prediction on the task line, no treatment effect, and nothing
about an intervention (section 8). The later intervention-and-transfer study is designed separately, as a post-ICE
milestone (`SI_next_milestone.md`), and is not run.

---

## 0. Summary in plain words

The selective-invariance studies train a small language model (OLMo-2 1B with a LoRA adapter) as a *world model* of
a toy house: it reads a task line and a history of actions and replies, and predicts whether the next "take" will
work. Before any intervention can be tested, the natural model has to pass a *competence* check. In SI2 and SI2c that
check failed on 4 of 12 seeds, by small amounts (AUCs of 0.898, 0.896, 0.889 and 0.848 against a threshold of 0.90).
A later study that needs three seeds to pass together would stop about two times in three.

SIcal asks two things. First, what makes the check unreliable: the learning rate, the training length, the data
mixture, seed-to-seed variation, or the way the probes are built? Second, is there a recipe that passes SI2's check,
unchanged, reliably on fresh seeds, where "reliably" is defined below before any data?

A look at the probes alone (no model) already says what the check measures. The AUC compares the model's predicted
success on *unsettled* takes (the outcome is still open) with its prediction on *settled failures* (the take cannot
work). A third of the unsettled probes have a true success probability of only about 2% under the line the check uses,
and another third about 6%. So the check passes only if the model's predictions on settled failures sit mostly below
its predictions on these 2% cases. That is a demand on how far training has driven the model's confidence on certain
failures, and it suggests the first suspect: too little training (or too little data). The candidate recipe therefore
doubles training: 40,000 episodes instead of 20,000, 1,250 optimizer steps instead of 626. Two diagnostic arms run beside
it: SI2's recipe unchanged, and SI2's recipe with the learning rate doubled.

---

## 1. Relation to existing evidence

| Source | What it showed | What SIcal does with it |
|---|---|---|
| SI pilot (`research/selective-invariance`, `SI_pilot_runs.md`) | Three natural seeds, all competent (AUCs 0.944, 0.931, 0.926), on another logging policy and another probe file; learning rate 1e-3 chosen as the best of 1e-4, 3e-4 and 1e-3 by validation loss, the largest value of its grid | The learning rate at the edge of its grid motivates the learning-rate arm |
| SI2 (`research/SI2`, `SI2_results.md`) | Stopped at its stage-1 gate: seed 1's AUC 0.898 (seeds 0 and 2: 0.947, 0.913); every other competence and readout check passed easily (KL 4% to 7% of the baseline's against a limit of 50%) | SI2's competence rule is the measure SIcal uses, unchanged; SI2's recipe is the reference arm |
| SI2c (`research/SI2c`, `SI2c_results.md`) | Natural arm at three logging mixtures: one seed below 0.90 at each (0.848, 0.889, 0.896); means about 0.92 at every mixture | Descriptive evidence that the lock-check part of the mixture is not the main driver; SIcal keeps SI2's mixture and does not re-run SI2c |
| SI2 options note (`SI2_options_2026-12-12.md`) | Options A (rerun unchanged) and E (transfer only) | Not approved by the owner; SIcal replaces them |

The twelve published natural-arm AUCs (SI2 and SI2c, all on SI2's probe file) have mean 0.920 and SD 0.033; 8 of 12 are
at or above 0.90. On the scale of the logarithm of 1 − AUC their SD is 0.40. Only six of them come from SI2's own recipe
(SI2's seeds 0 to 2 and SI2c's level L2, seeds 30 to 32): mean 0.922, log-scale SD 0.30. The twelve values are not
twelve independent seeds: SI2c's three levels share seeds 30 to 32 (seed 31 gives two of the four failures, at L0 and
L1; the others are SI2c's seed 32 at L2 and SI2's seed 1). SIcal uses
these numbers to choose and size its rule (section 5.2) and for one linkage check (E6). It reads no SI2 or SI2c score
file.

---

## 2. What the competence measure is

SI2's rule (`wf/research/si2/analysis2.py`, `competence`) is applied to one trained model and one probe file. It reads
the file's non-twin probes of SI2's supported set: 600 *settled failures* of the repeated-location kind (200 each of
*retry*: the same take already failed; *carried*: the object is already held; *elsewhere*: the object was seen in
another box) and 1,200 *unsettled* probes in three bands of exact success probability (*u_low*, *u_mid*, *u_high*, 400
each). A model is competent when both hold:

- its KL divergence from the exact answer, averaged over the six scored lines and these probes, is at most half of the
  KL of a history-blind baseline that predicts each line's average;
- the AUC for telling unsettled probes from settled failures, using the predicted success under the line that names no
  object in the uninformative template (the *neutral U line*), is at least 0.90.

With $p_i$ the predicted success of probe $i$ under the neutral U line, $\mathcal U$ the unsettled probes and
$\mathcal F$ the settled failures,

$$\mathrm{AUC} = \frac{1}{|\mathcal U|\,|\mathcal F|}\sum_{u\in\mathcal U}\sum_{f\in\mathcal F}\left(\mathbb 1[p_u>p_f]+\tfrac12\,\mathbb 1[p_u=p_f]\right).$$

**What the probes imply (CPU, exact oracle, no model).** On the fresh file F1, the exact success probability under
the neutral U line is 0.020 at the median of u_low (5% to 95%: 0.006 to 0.027), 0.062 at the median of u_mid and 0.70
at the median of u_high; the other two files agree to two decimals. A settled failure has exact probability 0, so the
exact answer has an AUC of 1. The log-odds of 0.02 is −3.9. Since u_mid and u_high pairs are almost always ordered
correctly, an AUC of 0.90 needs roughly 70% of the u_low-against-failure pairs ordered correctly.

A stylised model (`scripts/research/SIcal_measure_sim.py`, output `sical_measure_sim.json`) adds normal noise of SD $s$ to
every probe's log-odds, with unsettled probes centred on their exact log-odds and settled failures on a location $c$:

| Failures centred at | Noise SD 0.3 | Noise SD 0.6 | Noise SD 1.0 |
|---|---|---|---|
| −4.0 | 0.85 | 0.81 | 0.77 |
| −4.5 | 0.95 | 0.91 | 0.84 |
| −5.0 | 0.98 | 0.95 | 0.90 |
| −5.5 | 0.99 | 0.98 | 0.94 |
| −6.0 | 1.00 | 0.99 | 0.97 |

The observed AUCs (0.85 to 0.96) correspond to failures centred somewhere between about −4.0 and −5.6, depending on the
noise;
location and noise are not separately identified from the AUC. Either way the measure sits on the edge of the model's
confidence on certain failures relative to rare successes. The KL part is insensitive to this: predicting 1% for a
certain failure costs only 0.01 nats.

The training data contain these settled failures at different rates (SI2's logging mixture, per 20,000 episodes,
counted on 4,000 episodes at seed 777): about 925 *elsewhere*, 530 *carried* and 220 *retry*. Only about 5% of training
episodes carry the neutral U line itself, so under that line the model sees roughly 85 settled repeated-location
failures per 20,000 episodes (methods review, point 3).

---

## 3. Competing explanations and what each predicts

| Explanation | What it says | What it predicts here |
|---|---|---|
| **Under-training** | 626 steps do not drive confidence on certain failures far enough; seeds differ in how far they get | Twice the training raises the AUC; settled failures' log-odds fall, including their upper tail; the doubled learning rate also raises the AUC unless it destabilises training |
| **Thin support for the scored line** (data mixture) | The neutral U line is in about 5% of episodes, so the model has seen few settled failures under it | Twice the training raises the AUC (it doubles that support too). SIcal cannot tell this apart from under-training; the doubled learning rate does not add support, so a rise under RL favours under-training |
| **Thin support for one failure kind** (data mixture) | Retry failures are rare in training (about 220 per 20,000 episodes) | The shortfall sits disproportionately in retry failures (where it sits is shown, not why) |
| **Learning-rate noise** | 1e-3 is too high; the end point of training is noisy | The doubled learning rate lowers the AUC |
| **Probe construction** | The AUC depends on the particular probe file; SI2's file may be hard | AUCs of the same model differ between files by an amount comparable to the seed-to-seed spread; SI2's file scores below the fresh files for the same models; the same failure probes sit high in every seed |
| **Irreducible seed variation** | Seeds differ for reasons no simple setting fixes; a "seed" here bundles the episodes, names, LoRA initialisation and the prompt's code letter (A for odd seeds, B for even) | No recipe raises the mean; with these seed counts this account can be addressed only through the mean contrasts E1 and E2 |

These are not exclusive. With three or four seeds per diagnostic arm, the learning-rate-noise and irreducible-seed
accounts are tested only through the mean contrasts E1 and E2; spreads and correlations are reported but not read.

---

## 4. Conditions

**Recipes** (`wf/research/sical/recipes.py`). Every recipe is SI2's natural arm, run through SI2's own training path
(OLMo-2-0425-1B base; LoRA rank 32 on all linear layers; batch 64; two epochs; 3% warm-up then cosine decay to zero;
gradient clipping at 1; SI2's logging mixture, which is SI2c's level L2), with at most one setting changed:

| Recipe | In words | Role |
|---|---|---|
| R0 | SI2's natural arm unchanged: learning rate 0.001, 20,000 episodes, 626 steps | reference |
| RL | the learning rate doubled to 0.002; otherwise R0 | diagnostic: learning rate |
| RT | twice the training: 40,000 episodes and 1,250 steps at learning rate 0.001; the first 20,000 episodes are R0's own (tested) | **the candidate** whose reliability is judged |

RT changes training length, data amount and support for the scored line together (more steps on more episodes, the
same two epochs), so that the recipe keeps SI2's two-epoch structure for the auxiliary items of the later
interventions. These are not separated; every reading says so.

**Why RL rather than an arm that separates steps from data** (methods review, points 3 and 7). The owner named the
learning rate first among the suspects, the SI pilot chose 0.001 at the edge of its grid, and RL is the only arm that
could reveal a cheaper recipe (same cost as R0). An arm with R0's 20,000 episodes for four epochs would separate steps
from data but costs as much as RT and does not fit the cap beside RT's six seeds. It is a costed milestone (section 11).

**Seeds.** Fresh training seeds, never used in this code before: RT on 41 to 46 (three odd, three even), R0 on 41 to 44,
RL on 41 to 43. A seed fixes the episodes, the names, the task lines, the LoRA initialisation and the prompt's code
letter, so recipes at the same seed are paired (RT's episodes are a superset of R0's). The smoke runs use seed 941. The
milestone never reuses seeds 41 to 46 or their adapters (that would select seeds already known to pass).

**Probe files** (`wf/research/sical/probes_cal.py`, built by `scripts/research/SIcal_build_probes.py`, SHA-256 pinned in
`pace/research/probes_sical.expected.json`). SI2's own builder and quotas (`probes2.build_sup`), with the twins built
and then dropped, so that which history fills which stratum is SI2's process:

- F1, builder seed 3101: the primary file. The full competence rule is computed on it (six lines).
- F2, builder seed 3102: robustness. Only the AUC part (neutral U line).
- S, the non-twin supported probes of SI2's frozen file (seed 2027, SHA-256 7ce1205f…). Only the AUC part. It enters the
  verdict (section 5) and the linkage check.

Each file holds exactly 1,800 probes: 600 settled failures and 1,200 unsettled probes. The files are not fully
independent draws: about 14% of F1's probes share their history and query with F2 (and about 14% with S), and about 10%
repeat within a file, because short histories recur in a small house.

**The milestone's gate file is fixed now** (methods review, point 2): the milestone builds a fresh full probe file with
SI2's builder (`probes2.build_all`) at seed 3201, and gates on SI2's competence rule on that file's non-twin supported
probes, unchanged. This choice does not depend on anything SIcal measures.

---

## 5. The primary verdict (pre-specified)

### 5.1 The target and the rule

**Target.** "Reliable" is meant to guarantee that a fresh seed passes SI2's threshold of 0.90 with probability at least
0.95, so that a three-seed gate passes at least 86% of the time (the probability is cubed).

**Rule.** The candidate recipe RT is **reliable (certified)** if all of the following hold for its six fresh seeds:

1. every seed is competent by SI2's rule on F1 (KL ratio at most 0.5 and AUC at least 0.90), with median readout mass at
   least 0.90 (SI2's readout check);
2. every seed's AUC is at least 0.92, a margin of 0.02 above SI2's threshold, on F1 **and** on F2, and at least 0.90 on
   SI2's own file S;
3. the one-sided 90% prediction bound for a new seed's AUC on F1 is at least 0.90.

The prediction bound treats $z_k = \log(1-\mathrm{AUC}_k)$, for seeds $k = 1,\dots,n$, as normal (with $1-\mathrm{AUC}$
floored at $10^{-4}$), and requires

$$\bar z + t_{0.90,\,n-1}\; \max(s_z,\,0.30)\, \sqrt{1 + 1/n} \;\le\; \log(0.10),$$

where $\bar z$ and $s_z$ are the mean and SD of the $z_k$. The log scale is used because the AUC is bounded at 1. The SD
is floored at 0.30, the spread of the six published values of SI2's own recipe, because six values estimate a spread
poorly (methods review, point 1).

Readings, first match wins:

| Result | Reading |
|---|---|
| Any usable candidate seed fails part 1 | **Not certified: a fresh seed fails SI2's rule** (names the seeds and which part: KL, AUC or readout mass) |
| Fewer than six candidate runs usable | **Not determined** (names the missing runs and why) |
| Parts 2 and 3 hold | **Reliable (certified)** |
| Otherwise | **Competent by SI2's rule on F1 on every fresh seed, but not certified at the stated margin** (names which part failed) |

A run is *unusable*, and is listed rather than imputed, if it did not finish, a file it wrote cannot be read, its
configuration does not match its folder or the probe files analysed, a held-out settlement appeared in its training
text, a probe's score is missing, a score row under a line other than the neutral U line appears, a competence number
is missing, or its scorer failed or did not complete the equivalence check (section 9). A failed competence check is
never unusability: it is a result.

### 5.2 What the rule can and cannot tell apart

Simulated (`scripts/research/SIcal_oc.py`, output `sical_oc.json`). Each seed's $\log(1-\mathrm{AUC})$ on F1 is normal, or
a *bad-seed mixture*: good seeds plus a share of bad seeds near AUC 0.87, like SI2c's seed 31. F2 and S differ from F1
by independent file terms of SD 0.01 (about the probe-sampling SE of one AUC; 0.02 as a sensitivity). Columns: the
median AUC of a fresh seed or the mixture; the chance $q$ that a single seed passes 0.90; the chance a three-seed gate
passes; the chance the rule certifies.

| Seed model | One seed passes | Three-seed gate passes | Certified |
|---|---|---|---|
| Normal, median 0.92, published spread (SI2's recipe) | 0.71 | 0.36 | 0.006 |
| Normal, median 0.94, published spread | 0.90 | 0.73 | 0.12 |
| Normal, median 0.95, published spread ×1.5 | 0.88 | 0.67 | 0.16 |
| Normal, median 0.96, published spread ×1.5 | 0.94 | 0.82 | 0.36 |
| Normal, median 0.95, published spread | 0.96 | 0.88 | 0.35 |
| Normal, median 0.96, published spread | 0.99 | 0.97 | 0.68 |
| Normal, median 0.96, same-recipe spread | 1.00 | 1.00 | 0.88 |
| Normal, median 0.97, published spread | 1.00 | 1.00 | 0.92 |
| Mixture, good median 0.97, 5% bad seeds | 0.95 | 0.86 | 0.73 |
| Mixture, good median 0.97, 10% bad seeds | 0.90 | 0.74 | 0.53 |
| Mixture, good median 0.955, 20% bad seeds | 0.81 | 0.53 | 0.22 |

The published spread is 0.40 on the log scale, the same-recipe spread 0.30. With file SD 0.02 instead of 0.01,
certification at median 0.96 falls from 0.68 to 0.50 and at 0.97 from 0.92 to 0.81.

What this means:

- Under the normal model, a recipe like SI2's is certified with probability under 1%, and the largest chance of
  certifying a recipe below the target is about 0.35 (for recipes just below it); under the bad-seed mixtures it is 0.53.
- The simulation gives S and F2 independent file terms around F1, with no offset shared between them. If SI2's file S is
  systematically harder, the chance of certification is lower than shown.
- **Under a bad-seed mixture the rule is weak.** A recipe whose seeds fail one time in ten ($q = 0.90$) is certified about
  half the time, because six seeds miss a one-in-ten failure mode with probability $0.9^6 = 0.53$. Without the normal
  model, six passes in six support only a one-sided 90% lower bound on $q$ of $0.1^{1/6} = 0.68$.
- So **"reliable" means reliable under a normal model of $\log(1-\mathrm{AUC})$, with no failure mode common enough to
  show in six seeds.** It is not a guarantee. The milestone keeps SI2's gate on its own seeds unchanged.
- "Not certified" is not evidence that the recipe is bad: a recipe with $q \ge 0.99$ is certified only 17% to 100% of the
  time, depending on spread and file noise.

### 5.3 Label

The verdict is **confirmatory for the platform question**, pre-specified, single, and decided on new data. It is a
decision rule with stated operating characteristics, not a significance test, so there is no multiplicity correction.
Everything in section 6 is **exploratory**.

---

## 6. Exploratory diagnosis (pre-specified, not part of the verdict)

All on F1 unless stated. Intervals are 90% t intervals over seeds. "Useful size" for an AUC change is 0.02 (the margin).
Readings for a paired change: the interval above 0, "raises the AUC"; below 0, "lowers"; inside ±0.02, "no change of
useful size"; otherwise "not determined"; with fewer than two pairs, "not determined".

**Precision, stated in advance** (methods review, point 7). With a paired SD of about 0.04 (SI2c's levels at the same
seed), the 90% half-width is about 0.05 for E1 (four pairs) and about 0.07 for E2 (three pairs). E1 can show only
changes of about 0.05 or more, E2 about 0.07 or more, and E2 essentially never reads "no change of useful size".
**"Not determined" is the likeliest reading of E1 and E2.**

**E1, training length (with data amount and scored-line support).** The paired difference RT − R0 at seeds 41 to 44,

$$\Delta_T = \frac{1}{n}\sum_k \left[\mathrm{AUC}_{RT,k} - \mathrm{AUC}_{R0,k}\right],$$

with the same difference for F2, S, $\log(1-\mathrm{AUC})$, and, to see which side moves (methods review, point 9), the
mean log-odds of settled failures, their 90th percentile, and the mean log-odds of u_low probes.

**E2, learning rate.** The paired difference RL − R0 at seeds 41 to 43, on the same quantities.

**E3, seed spread.** The SD of the AUC over seeds for each recipe, and the lowest seed. Descriptive only.

**E4, probe files.** For every usable run, $\mathrm{AUC}_{F2} - \mathrm{AUC}_{F1}$ and $\mathrm{AUC}_{S} - \mathrm{AUC}_{F1}$.
Their mean over runs is the shared file effect. A single file's SD around a run's mean is estimated as the SD of
$\mathrm{AUC}_{F2} - \mathrm{AUC}_{F1}$ over runs divided by $\sqrt 2$, and compared with the pooled within-recipe SD of the
F1 AUC over seeds (ratio below 0.5: "small next to seed variation"; otherwise "comparable"; descriptive, point
estimates). Beside it: the mean over runs of a stratified bootstrap SD of each run's F1 AUC (200 resamples of probes
within strata), and the Hanley–McNeil SE. Because the files share some histories, both understate file-to-file
variation.

**E5, where the shortfall sits.** The AUC over all pairs is the pair-weighted mean of the AUCs of its nine cells (one
unsettled band against one failure kind), so with $w_{st}$ the share of pairs in cell $(s,t)$,

$$1-\mathrm{AUC} = \sum_{s,t} w_{st}\,\left(1-\mathrm{AUC}_{st}\right).$$

Reported per recipe: the share of the shortfall in each band and each failure kind; the part of u_low's share that comes
from u_low probes whose exact probability is below 0.01; and the *consistency* of the failures, the mean correlation over
pairs of seeds of the failures' log-odds probe by probe (high: the same probes sit high in every seed, a property of the
probes; low: it changes with the seed). u_low is expected to hold most of the shortfall for any model, so its share is
reported, not read. The retry reading says only where the shortfall sits ("retry failures hold at least half", against
their third of the failures), never why.

**E6, linkage.** R0's AUC on SI2's file S against the six published values of SI2's own recipe (Welch interval for the
difference of means; methods review, point 5). Readings: interval excluding 0, "differs"; inside ±0.02, "reproduces the
published values within 0.02"; otherwise "not determined". With four R0 seeds the interval's half-width is about 0.034,
wider than the margin, so "reproduces" is nearly unreachable and **"not determined" is the likeliest reading**. What establishes that SIcal measures what SI2's code measured
is the scorer equivalence check (section 9), not E6.

**E7, descriptive correlations.** Over all usable runs, the correlation of the AUC with the *gap* (mean log-odds of u_low
minus mean log-odds of settled failures; largely mechanical) and with the failures' mean log-odds; the within-seed
correlation of the AUC between recipes; and the mean AUC of odd seeds against even seeds (the prompt's code letter;
methods review, point 12). Not read.

Validation loss, the KL ratio, readout mass and whether a run was scored from its reloaded bfloat16 adapter are reported
per run.

---

## 7. Outcomes and interpretations (fixed before data)

| Pattern | Interpretation |
|---|---|
| Verdict "reliable"; E1 "raises" | Twice the training, with twice the data and twice the support for the scored line, makes SI2's competence check reliable under the normal model. Under-training and support are not separated. The milestone uses RT |
| Verdict "reliable"; E1 not "raises" | RT is reliable, but its cause is not isolated. The milestone still uses RT, since only RT is certified |
| Verdict "competent, not certified at the margin"; E1 "raises" | Longer training helps but not enough for the margin; the next candidate (longer still, or with RL's rate) needs its own certification |
| Verdict "competent, not certified" because a seed is below 0.90 on SI2's file S only | RT is not certified. SI2's file is harder for some seeds than fresh files; this changes no reading of SI2 or SI2c, and the milestone's gate file stays as fixed in section 4 |
| Verdict "not certified: a fresh seed fails SI2's rule" | RT is not a certified platform; no recipe is certified. One failure in six is consistent with $q$ near 0.9, so this does not show RT is no better than SI2's recipe; E1 says whether it helped |
| Verdict "not determined" | Too few usable candidate runs; nothing is certified |
| E2 "raises" | A larger learning rate also helps, and since RL adds no data, this favours under-training over support for the scored line. RL is a cheaper candidate that needs its own certification (never inferred from three seeds) |
| E2 "lowers" | The learning-rate-noise account; keep 0.001 |
| E2 "not determined" (the likeliest) | Nothing is said about the learning rate |
| E1 "raises the AUC", and the paired 90% interval of the failures' mean log-odds lies below 0 while that of u_low's does not lie below 0 | The shortfall closes from the failure side: the model becomes more confident on certain failures |
| E1 "raises the AUC", and the interval of u_low's mean log-odds lies above 0 while that of the failures' does not lie below 0 | The shortfall closes from the unsettled side: rare successes are predicted higher |
| E1 "raises the AUC", any other pattern of the two sides | Which side moves is not determined |
| E5 (descriptive): retry failures hold at least half of the shortfall | Where the shortfall sits (disproportionately in the thinly supported failure kind); the cause is not identified; the milestone may add a mixture arm (costed below) |
| E6 "differs" | SIcal's pipeline does not reproduce SI2's numbers on SI2's file; the verdict stands on its own terms, but the link to SI2 and SI2c is broken and is reported as such |
| E6 "not determined" (the likeliest) | The link is neither shown nor refuted at the margin; the equivalence check still ties the scorer to SI2's |

E3, E4, E5's consistency and E7 are descriptive and enter no row of this table (confirming review, point 2). If the
milestone wants to read the probe-file effect, it does so from its own design.

---

## 8. The firewall: no dependence, no treatment effect

The owner's instruction is that the calibration code be unable to compute dependence. What SIcal guarantees, and what
it does not:

1. **No probe that could show a dependence on the twin, held-out or near-miss families.** SIcal's files hold only the
   1,800 competence probes per file; `probes_cal.check_file` refuses any other probe, and every run and the analysis
   call it.
2. **Nothing persisted that could show any dependence.** On F1 the six lines are scored because SI2's KL part needs them.
   Those predictions include the settled failures under the aligned and other lines, from which SI2's
   repeated-location dependence could be formed; they exist only in process memory, are passed to SI2's `competence`
   function, and are discarded. A run writes only the neutral U line's log-odds (in its score file and in its
   equivalence file) and the competence numbers. The neutral U line names no object, so no contrast between task lines
   can be formed from what is written. The analysis refuses any score or equivalence row under another line.
3. **No code that computes it.** SIcal uses only `competence` and `masks` from SI2's analysis module (an allow-list,
   tested); it calls no dependence, task-gain, scaling, advantage, slope, divergence or twin function, and builds no
   twin, held-out or near-miss probe. SI2's consistency divergence on settled training steps is left out.
4. **No old score files.** SIcal reads no SI2 or SI2c score file. It uses only the published AUCs.
5. **Adapters.** Final adapters are kept, because the owner's standing rule is that trained adapters are archived before
   anything on ICE is deleted. They could in principle be scored on dependence probes. **Rule, frozen here:** SIcal's
   adapters are never scored on anything but the three competence files; their SHA-256 are recorded in each run's
   competence file and the report; and the milestone never uses them or their seeds.

So the accurate statement is: SIcal computes and persists no dependence; the six-line predictions on F1 exist only in
memory to compute SI2's KL; the adapters are ruled.

---

## 9. Controls and checks

- **Scorer equivalence.** SIcal scores with one forward pass per context instead of SI2's two
  (`wf/research/sical/score_cal.py`): the first-token log-odds read at the same position from the same tokens, so the
  value is SI2's by construction (both reviews confirmed this on reading). Every run re-scores 120 F1 probes (20 per
  stratum; the smoke runs 20) under the neutral U line with SI2's own scorer, unchanged, and requires the largest
  difference in log-odds and in readout mass to be at most 0.001. A run that fails is unusable, not re-scored: since the
  two scorers agree by construction, a failure means a fault whose reach is unknown (methods review, point 15).
- **SI2's rule itself.** The competence numbers come from SI2's `competence` function, called on an in-memory matrix;
  on a twin-dropped file it gives exactly what it gives on SI2's full supported set (tested).
- **Readout mass.** SIcal's median is over F1's six lines on its 1,800 probes; SI2's was over every row it scored, all
  sets. Both were at least 0.999 in every earlier run; the difference is stated in the report.
- **Leakage.** SI2's held-out exclusion and its independent reader run in every run; a run with a held-out settlement in
  its training text is refused.
- **Smoke gate, per worker.** A tiny run (300 episodes, five probes per stratum) on the worker's own node must finish
  with the tokenization check passed, no held-out leak, complete neutral-U rows only, finite competence numbers, and the
  equivalence check passed on 20 probes. A failed smoke gate ends that worker with no runs.
- **Logging mixture.** A run refuses to start unless the logging policy's constants are SI2's.
- **Probe files** are checked against their frozen hashes by each worker, and by the report job.
- **Linkage (E6)** to the published AUCs.

---

## 10. Cost, jobs, gates and stopping

**Measured rates** (SI2c, nine natural runs on an L40S): 321 s of training for 626 steps; 11 s to build the data;
337 s to score 21,600 two-pass rows (15.6 ms each). SIcal's scorer runs one pass per row, so about 8 ms per row:
about 84 s for F1's 10,800 rows and 14 s each for F2 and S. Estimated run times: R0 and RL about 8 minutes, RT about 14.
The float32 scoring is slow on A100 GPUs (a fifth of an L40S's float32 throughput), so jobs ask for L40S, H100 or H200
only.

| Job | Resources | Content | Expected | Limit |
|---|---|---|---|---|
| `SIcal-A` | 1 GPU | smoke run and its gate, then RT seeds 41 to 46, then a second pass for any run that crashed | about 88 min | 1 h 48 |
| `SIcal-B` | 1 GPU | smoke run and its gate, then R0 41, RL 41, R0 42, RL 42, R0 43, RL 43, R0 44, then a second pass | about 60 min | 1 h 10 |
| `SIcal-report` | CPU | after both workers end in any state: probe-file check, metrics, report, checksums | minutes | 0 h 30 |

**GPU-hours.** Expected about 2.4; worst case 1.80 + 1.17 = **2.97** (cap 3.0), reserved in the ledger before
submission. The two workers do not depend on each other, so they can run at the same time; each gates itself on its own
smoke run. The in-job guard (`scripts/research/SIcal_budget.py`, SI2's guard with prefix `SIcal-`; its log line still
says "SI2 GPU-hours") refuses to start a run that would take SIcal past 3.0 GPU-hours.

**Stopping.** A run starts only if its estimated time (RT 15 minutes, R0 and RL 9) plus 3 minutes remain within the
job's limit. Lists are ordered so that a time cut falls on the least important run: worker A's sixth RT seed is last,
and a cut there makes the verdict "not determined", never a false "reliable". A run that crashes gets one more try
inside the job, resuming from its saved adapter if training finished (recorded and reported). Gates are never retried.

**Resubmission** (implementation review, point 7; methods review, point 15). After an infrastructure failure the
coordinator may resubmit a worker once, decided on job state and logs only, without opening any competence file.
Finished runs are skipped. The resubmitted worker's time limit is at most 3.0 minus SIcal's GPU-hours already used minus
the other worker's remaining limit, and the ledger reservation is adjusted first.

**Timing.** Submission by 14 December. Deadlines: worker A 16 December 13:48, worker B 16 December 13:10, so neither can
start after noon that day.

**Scratch.** Final adapters only, in bfloat16 (about 47 MB each): about 0.7 GB with the smoke runs; scores and probe
files under 50 MB. Within the 2 GB cap.

---

## 11. What this cannot show, and milestones

- Nothing about dependence, selectivity or interventions.
- One backbone, one house, one logging mixture (SI2's). Certification at another mixture (for example SI2c's thin L0,
  where in-family dependence exists) is not shown; a study at another mixture needs its own competence check.
- SI2's gate also required the template code to be read and dependence to exist; neither is certified here (neither is
  computed). The milestone's own gate checks them.
- RT confounds training length with the number of episodes and with support for the scored line.
- RT doubles the cost of every training run in the milestone (about 0.23 instead of 0.13 GPU-hours per run on an L40S),
  and may change the dependence the milestone studies; the milestone measures that in its own natural arm.
- The diagnostic arms have three or four seeds; E1 and E2 will most likely read "not determined".
- The certification is weak against a rare failure mode (section 5.2).

Costed milestones, not run: an arm with R0's episodes for four epochs, separating steps from data (about 0.7 GPU-hours
for three seeds); a mixture arm with more retry failures, or more neutral-line episodes (about 0.4 each for three seeds);
separating the data seed from the initialisation seed (about 0.8); certifying RL if E2 suggests it (about 0.8 for six
seeds); certifying RT at SI2c's thin mixture L0 (about 1.4).

---

## 12. Reviews and responses

Two independent reviews of version 1 (3dbf839) and a confirming review of version 2 (f244e08), saved verbatim: `review_SIcal_method_2026-12-12.md` (methods, "fix
first", nothing fatal) and `review_SIcal_implementation_2026-12-12.md` (implementation, "fix first", no blocker or major
bug; both central claims, R0 equals SI2's natural arm step for step and the scorer equals SI2's by construction,
confirmed).

### 12.1 Methods review

| Point | Response |
|---|---|
| 1 No stated target; error rate depends on the seed model | Adopted: target $q \ge 0.95$ stated; SD floor 0.30 in the bound; section 5.2 re-simulated with spreads ×0.6, ×1, ×1.5 on two bases, two file SDs and bad-seed mixtures; the weakness under mixtures and the 0.68 distribution-free bound stated; wording now "reliable under the normal model" |
| 2 Milestone gate file not fixed | Adopted both: the milestone's gate file is fixed now (fresh, SI2's builder, seed 3201), and S enters part 2 of the rule (every seed at least 0.90 on S); outcome row added |
| 3 E1 confounded; missing explanation | Adopted: rows reworded; "thin support for the scored line" added. RL kept rather than replaced by a steps-against-data arm, for the reason in section 4; that arm is a costed milestone |
| 4 Undefined spread and correlation readings | Adopted: removed from section 7; spreads and correlations descriptive only; the two accounts are addressed only through E1 and E2 |
| 5 E6 reads absence as consistency; wrong reference set | Adopted: six same-recipe values; three-way reading with the 0.02 margin; equivalence check named as what ties the measures |
| 6 Firewall stops at the code | Adopted in part: allow-list test; equivalence rows checked; section 8 reworded. Adapters are kept (the owner's standing archive-before-delete rule forbids deleting them unarchived) under a frozen rule, with hashes recorded; the milestone never reuses seeds 41 to 46 |
| 7 Diagnostic arms too small, not said | Adopted: precision and "not determined is likeliest" stated in section 6 and the report; budget choice explained in section 4 |
| 8 E5 readings | Adopted: u_low share reported, not read; split by exact probability below 0.01; probe consistency across seeds; failures' upper tail; retry reading worded as location only. Bootstrap intervals for the shares not added (seed intervals given) |
| 9 E7 mechanical | Adopted: the account is read from which side moves under RT (paired failures' mean and upper tail, u_low); correlations descriptive |
| 10 E4 optimistic | Adopted: shared file effect reported separately; stratified bootstrap SD per run; overlap between files stated; ratio labelled descriptive |
| 11 Operating characteristics inputs | Adopted: wording corrected; file SD 0.02 and spread 0.30 rows added |
| 12 Seed parity | Adopted: stated in section 3; odd against even reported descriptively |
| 13 Section 2 simulation | Adopted: committed (`SIcal_measure_sim.py`), noise sensitivity tabled, wording softened |
| 14 Verdict wording and scope | Adopted: "not certified"; part 1 wording "competent by SI2's rule on F1"; template check, dependence existence and RT's cost stated in section 11 |
| 15 Outcome-dependent operations | Adopted: resubmission decided blind to outputs; equivalence failure kept as unusable, reason stated |
| Single candidate | Section 1 now says the published values motivated choosing RT |

### 12.2 Implementation review

| Point | Response |
|---|---|
| 1 Report crashes on malformed files | Fixed: unreadable files and missing numbers become problems; each run record is built inside a guard; the runner recomputes a truncated `val.json`; tested |
| 2 Mass and validation loss not reported | Fixed: per-run readout mass, validation loss and the failed parts (KL, AUC, readout mass) in the metrics, the table and the verdict |
| 3 Equivalence probes not stratified | Fixed: 20 per stratum |
| 4 1,250 steps | Fixed everywhere |
| 5 Reloaded adapter not flagged | Fixed: recorded in the competence file and shown in the report |
| 6 Readout mass over different rows | Stated in section 9 and the report |
| 7 Cap not hard under resubmission | Rule added (section 10) |
| 8 Perfect AUC read as "not concentrated" | Fixed: shares undefined without a shortfall; reading "not determined"; tested |
| 9 Missing checks | Fixed: probe hashes against each run's record; equivalence count; probe-file check in the report job |
| 10 E6 reference set | Fixed (methods point 5) |
| 11 Tests | Added: scorer contexts with a fake tokenizer (shared, straddling, reuse); equivalence with SI2's scorer patched (neutral line only, restored, failure detected); competence on the twin-dropped file against SI2's full set; crash paths; config and probe mismatch; the time-limit parser; limits parsed from the dry run; worker B's deadline; allow-list |
| 12 Nits | Docstring fixed; per-element GPU reads batched; the guard's "SI2" label is in frozen code and is stated in section 10 |

### 12.3 Confirming review (`review_SIcal_confirming_2026-12-12.md`, of f244e08: "fix first (text only)")

| Point | Response |
|---|---|
| 1 E1 side rows undefined | Adopted: interval rules; read only when E1 raises the AUC; equivalence wording removed |
| 2 E4 and E5 rows read point estimates | Adopted: rows removed from section 7, quantities descriptive; consistency now computed within failure kind |
| 3 Numbers | Fixed: seed 31 gives two failures; 0.35 normal and 0.53 mixtures; −4.0 to −5.6; E2 0.07; no shared S offset assumed, stated |
| 4 E6 precision | Stated: half-width about 0.034, "not determined" likeliest |
| 5 Report omissions | Fixed: bootstrap SD and share intervals printed; column relabelled; the report job's probe check recorded in the report |
| 6 Nits | Fixed: number formatting cannot crash, and the report is written even if formatting fails; a missing training record is labelled as such; seeds without a shortfall counted |
| 7 Dry-run header | Reworded |
| 8 Milestone power | Adopted: primary contrast now against the natural arm (transfer), control contrast read as specificity; three-part power replaced by a joint simulation with stated assumptions about the control; the 0.76 claim removed |
| 9 Milestone gaps | Adopted: SI2's full existence rule; Part F gets its own competence gate; the nats question flagged for the milestone's reviews |
