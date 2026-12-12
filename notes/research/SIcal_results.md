# SIcal results: no recipe tried is reliably competent (2026-12-12)

Design: `SIcal_design.md`, frozen at `research-SIcal-design-frozen-2026-12-12` (af07d31). Reviews:
`review_SIcal_method_2026-12-12.md`, `review_SIcal_implementation_2026-12-12.md` and `review_SIcal_confirming_2026-12-12.md`.
Run record: `SIcal_runs.md`. The automatic report, its metrics and their checksums were copied from ICE
(`research/SIcal/analysis/`) into `sical_analysis/`, and the checksums verify. **Every result number below is taken from
`sical_analysis/SIcal_metrics.json` or `sical_analysis/SIcal_report.md`.** Settings of the design (step counts, probe
counts, seeds) are quoted from the design note.

**Post hoc.** SIcal was designed on 2026-12-12, after SI2 and SI2c had stopped and after their numbers had been seen.
Its primary verdict is pre-specified, and it answers a new question on new data: fresh training seeds (41 to 46) and
fresh probe files. SIcal changes no earlier criterion and re-reads no earlier study. SI2's and SI2c's readings stand as
written ("not testable here"). SI2c's curve of dependence against support stays descriptive, and nothing here makes it
confirmatory.

---

## 1. Summary

SIcal asked whether any simple training recipe makes the selective-invariance world model *reliably competent*, meaning
that it passes SI2's competence rule, unchanged, on almost every fresh training seed. The answer is no, for every
recipe tried.

- **The candidate recipe, twice the training, is not certified.** Two of its six fresh seeds (41 and 45) fail SI2's
  rule, with AUCs of 0.572 and 0.573 on the primary probe file. The other four score between 0.934 and 0.970. The
  pre-set 90% prediction bound for a new seed's AUC is 0.349, far below the required 0.90.
- **SI2's own recipe is not reliable either.** Two of its four fresh seeds score below 0.90 (0.843 and 0.868), and its
  mean AUC is 0.890. This was a diagnostic arm, not put to the certification rule.
- **Doubling the learning rate makes things much worse.** All three seeds fail, with a mean AUC of 0.494.

The way the candidate fails matters more than the count. Under SI2's recipe the failing seeds learned the house's
dynamics and fell just short on a fine ordering. Under twice the training the two failing seeds failed outright. Their
KL ratio was about 0.80, so their predictions were barely better than a predictor that ignores the history. No
twice-trained seed lies anywhere near the 0.90 threshold. The failures are failures of whole training runs, not
near-misses at the threshold.

The main implication is for the post-ICE intervention-and-transfer milestone (`SI_next_milestone.md`), whose start
condition, a certified recipe, is not met. Any future SI study needs one of two things. One is a competence screen with
pre-listed replacement seeds, pre-registered as such. The other is a different recipe, certified first. Section 9 sets
this out. It is a suggestion only.

---

## 2. Why this study exists

The selective-invariance (SI) studies ask whether a world model can be trained to ignore the task line where the history
already settles the outcome, while still using it where the outcome is open. Before any such intervention can be tested,
the untreated ("natural") world model has to pass a competence check. Otherwise a lack of dependence on the task line
could just mean that the model has not learned the house.

SI2 and SI2c both stopped at that check:

- **SI2:** its seed 1 scored an AUC of 0.898 against the threshold of 0.90. The other two seeds passed.
- **SI2c:** at each of its three logging mixtures, one seed fell below 0.90.

Across the two studies, 4 of 12 natural-arm seeds scored below the threshold, with AUCs of 0.898, 0.896, 0.889 and
0.848. The report lists these four. Every other part of the check passed by a wide margin in those studies. So the
binding constraint was the AUC part, and it was usually missed narrowly. A study that needs three seeds to pass together
stops often on such a criterion. SIcal was designed to find out whether a recipe exists that passes the check reliably,
without relaxing it, and if not, why not.

---

## 3. What "competence" and "AUC" mean here

**The world model.** A small language model (OLMo-2 1B with a LoRA adapter) is trained on logged episodes in a toy
house. Each episode starts with a *task line* and continues with actions and the house's replies. Asked about a "take"
action, the model predicts whether it will succeed. The score used is the *first-token readout*: the probability of the
first word of the success reply against that of the failure reply, renormalised over the two. The *readout mass* is the
share of the model's next-word probability that falls on those two words. A mass near 1 means the model answers in the
expected format.

**Task lines and templates.** A task line either names the queried object (the *aligned* line), names another object
(the *other* line), or names no object (the *neutral* line, "explore the house"). Each line comes in two templates. In
the *informative* template the line carries information about the outcome: the goal object is more likely to be present
and its box less likely to be locked. In the *uninformative* template the line carries no such information. That gives
six scored lines. The *neutral U line*, the neutral line in the uninformative template, carries no information about any
object at all.

**Probes.** A probe is one history followed by one queried take. Following SI2's builder, each probe file holds 1,800
probes:

- **600 settled failures**, where the history already makes the take impossible, of three kinds (200 each):
  - *retry*: the same take already failed;
  - *carried*: the object is already held;
  - *elsewhere*: the object was seen in another box.
- **1,200 unsettled probes**, where the outcome is still open, in three bands of exact success probability (400 each):
  *u_low*, *u_mid* and *u_high*.

Because the house is a known stochastic program, each probe's exact success probability under each line is computable.
For settled failures it is 0. Under the neutral U line, the median exact probability in the u_low band is about 0.02 (the
design note, section 2).

**The KL part.** For a probe $i$ and a line $\ell$, let $\pi_i(\ell)$ be the exact success probability and $p_i(\ell)$
the model's prediction. Over the competence probes $\mathcal C$ and the six lines, the model's mean divergence from the
exact answer is compared with that of a *history-blind baseline*, which predicts each line's average exact probability
$\bar\pi(\ell)$ whatever the history:

$$\text{KL ratio} = \frac{\sum_{\ell}\sum_{i\in\mathcal C}\mathrm{KL}\big(\pi_i(\ell)\,\|\,p_i(\ell)\big)}{\sum_{\ell}\sum_{i\in\mathcal C}\mathrm{KL}\big(\pi_i(\ell)\,\|\,\bar\pi(\ell)\big)},$$

where $\mathrm{KL}$ is the divergence between two success/failure (Bernoulli) distributions. A ratio near 0 means the
model reproduces the exact answers. A ratio near 1 means it does no better than ignoring the history. SI2 requires a
ratio of at most 0.5.

**The AUC part.** Under the neutral U line only, the AUC asks how often the model ranks an unsettled probe above a settled
failure. With $p_i$ the prediction under that line, $\mathcal U$ the unsettled probes and $\mathcal F$ the settled
failures,

$$\mathrm{AUC} = \frac{1}{|\mathcal U|\,|\mathcal F|}\sum_{u\in\mathcal U}\sum_{f\in\mathcal F}\left(\mathbb 1[p_u>p_f]+\tfrac12\,\mathbb 1[p_u=p_f]\right).$$

The exact answers give an AUC of 1. An AUC of 0.5 is chance, and below 0.5 the model ranks certain failures above open
cases more often than not. SI2 requires an AUC of at least 0.90.

**Why the AUC is the hard part.** A third of the unsettled probes (u_low) have true success probabilities near 2%. To
order those above certain failures, the model must push its predictions on certain failures well below 2%. The KL part
hardly notices this, because predicting 1% for a certain failure costs only about 0.01 nats. The AUC therefore measures
how far training has driven the model's confidence on certain failures, relative to rare successes. That is why
under-training was the first suspect (the design note, section 2).

**A run is SI2-competent** when its KL ratio is at most 0.5 and its AUC on the primary file is at least 0.90. SI2's
readout check (median readout mass at least 0.90) is also applied.

---

## 4. The three recipes

Every recipe is SI2's natural arm, run through SI2's own training code with SI2's logging mixture, with at most one
setting changed:

| Recipe | In words | Role |
|---|---|---|
| R0 | SI2's recipe unchanged: learning rate 0.001, 20,000 training episodes, 626 optimizer steps | reference (diagnostic) |
| RL | the learning rate doubled to 0.002; otherwise SI2's recipe | diagnostic: does the learning rate matter? |
| RT | twice the training: 40,000 episodes and 1,250 steps at learning rate 0.001 | the candidate whose reliability is judged |

The fixed settings were: OLMo-2-0425-1B base; LoRA rank 32 on all linear layers; batch 64; two epochs; 3% warm-up, then
cosine decay to zero; gradient clipping at 1.

The twice-trained recipe changes three things together: the number of optimizer steps, the amount of data, and the
number of training examples under the neutral U line, the line the AUC is scored on. SIcal cannot separate these.

A *seed* fixes the episodes, the object names, the task lines, the LoRA initialisation and the prompt's code letter
(odd seeds A, even seeds B). Runs of different recipes at the same seed are therefore paired, and the twice-trained
recipe's first 20,000 episodes are SI2's recipe's own episodes. The seeds were RT on 41 to 46, R0 on 41 to 44, and RL on
41 to 43.

**Probe files.** All three were built with SI2's own builder and quotas, keeping only the 1,800 competence probes:

- *F1* (new, builder seed 3101) is the primary file, with the full rule computed on it.
- *F2* (new, builder seed 3102) is a robustness file, AUC only.
- *S* is the competence part of SI2's own frozen probe file, AUC only.

**What SIcal never computes.** No probe that could show a dependence on the task line was built, and no dependence,
treatment effect or intervention quantity was computed or saved (the design note, section 8). The trained adapters are
archived under a frozen rule. They are never to be scored on anything but these three competence files, and the
milestone never reuses seeds 41 to 46.

---

## 5. The primary verdict (confirmatory for the platform question, pre-specified)

**The rule, fixed before any data.** The twice-trained recipe is *reliable (certified)* only if all three of these hold
for its six fresh seeds:

1. Every seed is SI2-competent on F1 (KL ratio at most 0.5, AUC at least 0.90), with median readout mass at least 0.90.
2. Every seed's AUC is at least 0.92 on F1 and on F2, a margin of 0.02 above SI2's threshold, and at least 0.90 on SI2's
   file S.
3. The one-sided 90% prediction bound for a new seed's AUC on F1 is at least 0.90.

The bound treats $z_k = \log(1-\mathrm{AUC}_k)$ over the $n$ seeds as normal, with mean $\bar z$ and SD $s_z$, and
requires

$$\bar z + t_{0.90,\,n-1}\, \max(s_z,\,0.30)\, \sqrt{1 + 1/n} \;\le\; \log(0.10).$$

The target behind the rule is that a fresh seed passes SI2's threshold with probability at least 0.95, so that a
three-seed gate passes at least 86% of the time. The readings were set in advance, and the first match wins. If any
usable seed fails part 1, the reading is "not certified: a fresh seed fails SI2's rule".

**Result: not certified.** Two of the six usable fresh seeds fail SI2's competence rule on F1. Seed 41 fails both the KL
part and the AUC part, and so does seed 45. All six runs were usable: none was refused, crashed or failed the scorer
check.

| Seed | AUC on F1 | AUC on F2 | AUC on SI2's file S | KL ratio on F1 | SI2-competent |
|---|---|---|---|---|---|
| 41 | 0.572 | 0.542 | 0.563 | 0.801 | no (KL and AUC) |
| 42 | 0.965 | 0.962 | 0.970 | 0.029 | yes |
| 43 | 0.963 | 0.966 | 0.966 | 0.035 | yes |
| 44 | 0.970 | 0.973 | 0.977 | 0.031 | yes |
| 45 | 0.573 | 0.535 | 0.552 | 0.803 | no (KL and AUC) |
| 46 | 0.934 | 0.928 | 0.940 | 0.043 | yes |

Parts 2 and 3 fail as well. The margin fails at seeds 41 and 45 on every file. The prediction bound for a new seed's AUC
is 0.349. On the log scale the SD observed across the six seeds is 1.26, so the floor of 0.30 did not bind.

**What the verdict means, by the reading fixed in advance.** The twice-trained recipe is not a certified platform, and no
recipe is certified. The design's operating characteristics (section 5.2) warn that "not certified" is not by itself
evidence that a recipe is bad: a recipe whose seeds pass 99% of the time is still certified only some of the time.
Here, though, the verdict does not rest on a near-miss. Two of six seeds failed by a wide margin on both parts of SI2's
rule.

---

## 6. Every run

All 13 runs finished, all were usable, and all passed the scorer check. Readout mass was at least 0.9994 in every run,
so every run answered in the expected format.

| Recipe | Seed | AUC F1 | AUC F2 | AUC S | KL ratio F1 | Readout mass F1 | Validation loss | SI2-competent |
|---|---|---|---|---|---|---|---|---|
| R0 | 41 | 0.909 | 0.923 | 0.927 | 0.050 | 0.9996 | 0.0845 | yes |
| R0 | 42 | 0.843 | 0.856 | 0.846 | 0.057 | 0.9996 | 0.0863 | no (AUC) |
| R0 | 43 | 0.868 | 0.879 | 0.878 | 0.057 | 0.9996 | 0.0852 | no (AUC) |
| R0 | 44 | 0.940 | 0.938 | 0.945 | 0.058 | 0.9997 | 0.0849 | yes |
| RL | 41 | 0.439 | 0.408 | 0.430 | 0.995 | 0.9997 | 0.0953 | no (KL and AUC) |
| RL | 42 | 0.530 | 0.490 | 0.496 | 0.961 | 0.9997 | 0.1003 | no (KL and AUC) |
| RL | 43 | 0.512 | 0.487 | 0.493 | 0.743 | 0.9994 | 0.0957 | no (KL and AUC) |
| RT | 41 | 0.572 | 0.542 | 0.563 | 0.801 | 0.9997 | 0.0904 | no (KL and AUC) |
| RT | 42 | 0.965 | 0.962 | 0.970 | 0.029 | 0.9998 | 0.0861 | yes |
| RT | 43 | 0.963 | 0.966 | 0.966 | 0.035 | 0.9998 | 0.0849 | yes |
| RT | 44 | 0.970 | 0.973 | 0.977 | 0.031 | 0.9998 | 0.0846 | yes |
| RT | 45 | 0.573 | 0.535 | 0.552 | 0.803 | 0.9995 | 0.0938 | no (KL and AUC) |
| RT | 46 | 0.934 | 0.928 | 0.940 | 0.043 | 0.9998 | 0.0887 | yes |

Reading the table recipe by recipe gives three different pictures.

**SI2's recipe (R0): marginal failures in models that learned the house.** Every seed's KL ratio is between 0.050 and
0.058, about a tenth of the limit, so every seed reproduces the exact answers closely. The AUCs run from 0.843 to 0.940,
and two of four seeds fall below 0.90. This is the same picture SI2 and SI2c showed: competent models that miss the fine
ordering between certain failures and rare successes on some seeds.

**Doubled learning rate (RL): training that did not learn the dynamics.** KL ratios of 0.743 to 0.995 mean these models
do little or no better than a predictor that ignores the history. The AUCs are around chance (0.439 to 0.530), and
validation losses (0.0953 to 0.1003) are above every R0 run's. The models still answer in the expected format (readout
mass at least 0.9994). They have learned the format of a reply but not when a take works.

**Twice the training (RT): two clusters.** Four seeds are clearly competent. Their AUCs (0.934 to 0.970) all sit at or
above the margin, and their KL ratios (0.029 to 0.043) are lower than any R0 seed's. Two seeds are clearly not: their
AUCs are about 0.57 and their KL ratios about 0.80, close to the RL runs. Their validation losses (0.0904 and 0.0938) lie
between those of the passing runs and those of the RL runs. No twice-trained seed lies anywhere near the 0.90 threshold.

**The same seed under two recipes.** At seed 41 SI2's recipe passed (0.909) and twice the training failed (0.572). At
seeds 42 and 43 the order is reversed: SI2's recipe fell short (0.843 and 0.868), and twice the training passed (0.965
and 0.963). At seed 44 both passed (0.940 and 0.970). Over all runs, the correlation of the AUC between SI2's recipe and
twice the training at the same seed is −0.29. A twice-trained run starts from the same initialisation and the same first
20,000 episodes as its SI2-recipe partner. So whether a run fails does not look like a fixed property of its seed's data
or initialisation. With four pairs this is a description, not a finding.

---

## 7. Exploratory diagnosis (pre-specified in the design, not part of the verdict)

These analyses were written into the frozen design, but they are exploratory. Intervals are 90% t intervals over seeds,
and paired differences pair recipes at the same seed. The design stated in advance that, with three or four pairs, only
AUC changes of about 0.05 (training length) or 0.07 (learning rate) could be detected, and that "not determined" was the
likeliest reading.

**A caution on the twice-trained recipe's averages.** Its six seeds form two separate clusters, so its seed means
describe neither. One example is its mean AUC on F1 of 0.830 (0.665 to 0.994), which no single run is near. The same
applies to its shares of the shortfall and its probe consistency below. Each RT average in this section should be read
with the per-seed table in section 6 beside it.

### E1, training length: twice the training minus SI2's recipe (seeds 41 to 44)

For each paired seed $k$ the difference is $\mathrm{AUC}_{RT,k} - \mathrm{AUC}_{R0,k}$, and $\Delta_T$ is its mean over
the paired seeds.

The mean paired difference on F1 is −0.022 (−0.274 to 0.229). The reading is **not determined**. On F2 it is −0.038
(−0.309 to 0.233), and on S −0.030 (−0.296 to 0.236). The very wide interval reflects the pattern in section 6: three
pairs where twice the training is higher, and one, seed 41, where it collapsed.

The design asked which side of the comparison moves, the failures or the rare successes. That question was to be read
only if E1 raised the AUC, which it did not. The numbers are, for completeness:

- the failures' mean log-odds changed by −0.39 (−2.76 to 1.97);
- their 90th percentile changed by 0.71 (−2.01 to 3.44);
- u_low's mean log-odds changed by 0.54 (−0.21 to 1.30).

**Limit.** E1 cannot say whether twice the training helps the typical run, because the comparison mixes a possible gain
in passing runs with outright failures. It also cannot separate more steps from more data from more support for the
scored line.

### E2, learning rate: 0.002 minus 0.001 (seeds 41 to 43)

The mean paired difference on F1 is −0.379 (−0.516 to −0.243). The reading is **lowers the AUC**. On F2 it is −0.424, and
on S −0.410, with intervals well below zero. Under the doubled rate the failures' mean log-odds rose by 3.00 (2.56 to
3.44), and u_low's by 2.03 (1.59 to 2.48). Both sides moved toward the middle, the failures more.

The pre-set interpretation of "lowers the AUC" is the learning-rate-noise account: keep 0.001. That reading stands.
The size of the effect goes further than a noisy end point, though. The KL ratios show that these runs did not learn the
dynamics at all.

**Limit.** These numbers do not show the mechanism: divergence, collapse to an average prediction, or something else.
Training curves were not part of the analysis.

### E4, probe files

The AUC differs little between probe files for the same model. F2 minus F1 averages −0.010 (−0.020 to −0.000) over the
13 runs, and S minus F1 averages −0.003 (−0.010 to 0.005). The SD of a single file around a run's mean is 0.014, against
a pooled SD between seeds of 0.145. That ratio of 0.10 is "small next to seed variation" by the design's descriptive
rule.

The sampling SE of one AUC from the probe counts alone (Hanley and McNeil) is 0.011. A stratified bootstrap gives a mean
SD of 0.007 for one run's F1 AUC.

**Limit.** The files share some histories, so file-to-file variation is understated. The pooled seed SD is also inflated
by the two clusters of the twice-trained recipe. Even so, **the probe file is not why seeds fail.** The two failed
twice-trained seeds fail on all three files, and so do R0's seeds 42 and 43.

### E5, where the shortfall sits (descriptive)

The shortfall $1-\mathrm{AUC}$ is a pair-weighted sum over the nine cells formed by one unsettled band against one
failure kind:

$$1-\mathrm{AUC} = \sum_{s,t} w_{st}\,\left(1-\mathrm{AUC}_{st}\right).$$

| Recipe | Share of the shortfall in u_low | from u_low probes below 0.01 exact probability | Share in retry failures | Share in carried | Share in elsewhere | Probe consistency |
|---|---|---|---|---|---|---|
| R0 | 0.89 | 0.07 | 0.47 | 0.26 | 0.27 | 0.67 |
| RL | 0.41 | 0.04 | 0.26 | 0.25 | 0.50 | 0.74 |
| RT | 0.73 | 0.06 | 0.62 | 0.12 | 0.26 | 0.23 |

Under SI2's recipe, 89% of the shortfall comes from pairs involving the u_low band (0.85 to 0.92 over seeds). The design
expected that for any model, so it is reported, not read. The failure probes the model over-predicts are fairly
consistent across seeds (correlation 0.67), which points to a property of those probes rather than of the seed.

Retry failures, a third of the failures, hold 0.47 (0.28 to 0.66) of the shortfall, so not demonstrably more than their
share. Under twice the training, retry failures hold 0.62 (0.39 to 0.84), "at least half" by the design's wording. That
average mixes the two clusters, however, and the design reads it only as where the shortfall sits, never why. Under the
doubled rate the shortfall is spread across all bands, as expected of a model near chance.

**Limit.** These shares are descriptive. Their causes are not identified.

### E6, link to SI2's published numbers

On SI2's file, SI2's recipe has a mean AUC of 0.899 over seeds 41 to 44. The published mean of the six same-recipe
values (SI2's three seeds and SI2c's level L2) is 0.922. The difference is −0.023 (−0.076 to 0.029), so the reading is
**not determined**, the likeliest reading stated in advance.

The link between SIcal's measurement and SI2's rests instead on the scorer check. In every run, 120 probes re-scored
with SI2's own scorer agreed to within 4e-5 in log-odds and 3e-7 in readout mass, against a tolerance of 0.001. The fresh
seeds of SI2's recipe sit at or slightly below the published values. Nothing suggests that SIcal's pipeline makes the
check easier.

### E7, correlations (descriptive, not read)

Over the 13 runs:

- The AUC correlates 0.88 with the gap between u_low's and the failures' mean log-odds, and −0.98 with the failures'
  mean log-odds. Both are largely mechanical.
- Odd seeds (prompt letter A) average 0.691 (0.533 to 0.848), and even seeds (letter B) average 0.864 (0.724 to 1.003).
  Both failed twice-trained seeds (41 and 45) are odd, but so is the passing seed 43, and the odd group also holds two
  of the three RL runs.

The design did not read parity, and neither does this note. It is noted only as something a later design could check.

---

## 8. What this study cannot show

- **Nothing about dependence on the task line, selectivity or any intervention.** No such quantity was computed.
- **Why the twice-trained runs failed.** The numbers show that the two failed runs learned the dynamics barely better
  than a history-blind predictor, as the RL runs did. They do not show whether training diverged, collapsed or stalled,
  or what about seeds 41 and 45 triggered it.
- **Whether twice the training helps the runs that do not fail.** Its passing seeds score higher than SI2's recipe at the
  same seeds in three of three such pairs (42, 43, 44). That is too few, and it is conditioned on passing, so it is not
  a finding.
- **What the failure rate is.** Two failures in six seeds, and two shortfalls in four under SI2's recipe, are rough
  counts. They are not estimates precise enough to plan on.
- **Separation of causes.** The twice-trained recipe changes steps, data and support for the scored line together.
- **Generality.** One backbone (OLMo-2 1B), one house and one logging mixture (SI2's). Reliability at another mixture,
  such as SI2c's thin one, is not addressed.
- **The rest of SI2's gate.** Template-code reading and the existence of dependence, both part of SI2's gate, were not
  computed.

---

## 9. What this implies for the post-ICE milestone (suggestion only, not approved)

The milestone (`SI_next_milestone.md`) tests whether objective-side interventions transfer to a held-out settlement type.
It was written to start only if SIcal certified the twice-trained recipe, "or another recipe certified by a rule of the
same kind, on fresh seeds". **That condition is not met, so the milestone cannot start as written.** Its own gate also
needs three fresh natural seeds to pass SI2's rule together. Under either recipe tried here, failures were common enough
that such a gate would often stop the study before any contrast was run.

The data support the implication proposed for this note, with one refinement:

- **No recipe tried is reliably competent.** The candidate failed 2 of 6 seeds. SI2's recipe fell short on 2 of 4, the
  same picture as SI2 and SI2c. The doubled rate failed on all 3.
- **Under twice the training, failures are failures of whole runs, and the AUCs split into two clusters.** They are not
  near-misses at the threshold. Under SI2's recipe they remain marginal shortfalls in otherwise competent models. So the
  two recipes fail in different ways. More training replaced marginal shortfalls with outright failures of some runs.
  Whether it also makes failures less frequent is not determined: 2 of 6 against 2 of 4 says nothing either way.

This leaves two routes for a future SI study, each of which would need its own design, reviews and freeze.

**Route 1: a competence screen with replacement seeds, pre-registered as such.** Train each natural seed, apply SI2's
rule unchanged on an independent competence file, and replace failing seeds from a pre-listed sequence until the
required number pass. The screen must be decided without looking at any dependence or treatment outcome.

Under twice the training, a screen would be easy to apply, because the clusters are far apart. KL ratios of about 0.80
against 0.03 to 0.04, and AUCs of about 0.57 against 0.93 to 0.97, leave no threshold-hugging cases. A screen needs
several things written down in advance:

- the replacement list and a maximum number of attempts;
- what happens when the list runs out;
- a statement that conclusions then apply to runs that pass the screen, not to the recipe in general.

It also needs a rule for the intervention arms. Those are separate training runs, which could fail the same way. Whether
a failed intervention run voids its whole seed block, decided blind to outcomes, has to be fixed in advance, because
dropping failed runs per arm would select on an outcome-adjacent quantity. Cost would rise with the failure rate. The
milestone's estimate of about 13 GPU-hours for Part T assumes no replacements.

**Route 2: a different recipe, certified first.** The pattern here suggests where to look, but it does not test it. The
doubled learning rate destroyed learning in every seed. The failed twice-trained runs look like those runs, and that
recipe spends twice as many steps near its peak rate. One hypothesis consistent with this is instability at the current
learning rate rather than under-training. If it holds, a lower peak rate with longer training, or a gentler schedule,
might give both the higher AUCs of the passing twice-trained runs and fewer collapses. Any such recipe would need its own
certification on fresh seeds, by a rule of the same kind, before the milestone uses it.

A cheap first step needs no GPU: read the training-loss logs of the two failed twice-trained runs and the three RL runs
from the archive. That would show whether, and when, those runs diverged or stalled. It would be exploratory, and it
cannot certify anything.

In either case SI2's competence rule stays unchanged, SIcal's seeds 41 to 46 and their adapters are not reused, and
SI2c's support curve remains descriptive.

---

## 10. Execution

- **Dry runs (CPU).** Job 7704283 failed through a fault in the dry-run script itself; the study code behaved correctly
  (`SIcal_runs.md`). Job 7704387 then passed at 487e045 with the study code unchanged.
- **Worker A, job 7704430 (`SIcal-A`).** One L40S, 1 h 22 min 47 s. Its smoke gate passed, and the six RT runs (seeds 41
  to 46) followed.
- **Worker B, job 7704431 (`SIcal-B`).** One L40S, 51 min 40 s. Its smoke gate passed, and the seven R0 and RL runs
  followed.
- **Report job 7704432 (`SIcal-report`).** CPU, 9 s. It wrote the metrics, the report and the checksums. Its check of the
  probe files passed against the frozen expectation.
- **No incidents.** No run crashed, was retried, was refused for time, or was scored from a reloaded adapter.
- **Compute.** 2.24 GPU-hours actual, against 2.97 reserved and a cap of 3.0. The actual use is recorded in the ledger
  and the unused reservation was returned.
- **Code.** At the freeze tag throughout. There are no deviations.
- **Scratch on ICE.** About 0.9 GB: 609 MB of runs and 93 MB of smoke runs, plus code, bundles and probes. The outputs
  were copied to the archive (`research_2026-12/SIcal/`) with SHA-256 verification. Nothing was deleted on ICE.
