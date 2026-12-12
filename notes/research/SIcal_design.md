# SIcal: a reliably competent natural world model for later selective-invariance tests (design)

**Status.** Draft for review (2026-12-12). Not frozen; no SIcal job has run and no SIcal score exists. Branch
`research/SIcal`, from `research/SI2c` at 1fe47e5. ICE folder `research/SIcal`; job prefix `SIcal-`; nice 300; ledger
study `SIcal`, hard cap 3.0 GPU-hours; at most 3 queue slots; scratch cap 2 GB. Freeze tag
`research-SIcal-design-frozen-2026-12-XX`.

**Post hoc, new question on new data.** SIcal was designed on 2026-12-12, after SI2 and SI2c stopped at SI2's
competence rule and after their numbers had been seen. Its primary verdict is pre-specified here for a new question
(is one particular recipe reliably competent?) and is decided on new data only: fresh training seeds and fresh probe
files.

**What SIcal does not do.** It does not relax, re-read or re-apply any earlier criterion. SI2's and SI2c's readings
stand as written ("not testable here"). SIcal does not claim that SI2c's descriptive support curve is confirmatory; it
is not. SIcal never computes a dependence of the prediction on the task line, a treatment effect, or anything about an
intervention (section 8 says how this is enforced). The later intervention-and-transfer study is designed separately,
as a post-ICE milestone (`SI_next_milestone.md`), and is not run.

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
work). Two thirds of the unsettled probes have a true success probability of only about 2% to 6% under the line the
check uses. So the check passes only if the model pushes settled failures clearly below 2%. That is a demand on how
far training has driven the model's confidence on certain failures, and it suggests the first suspect: too little
training. The candidate recipe therefore doubles training (40,000 episodes instead of 20,000, 1,252 optimizer steps
instead of 626). Two diagnostic arms run beside it: SI2's recipe unchanged, and SI2's recipe with the learning rate
doubled.

---

## 1. Relation to existing evidence

| Source | What it showed | What SIcal does with it |
|---|---|---|
| SI pilot (`research/selective-invariance`, `SI_pilot_runs.md`) | Three natural seeds, all competent (AUCs 0.944, 0.931, 0.926), on another logging policy and another probe file; learning rate 1e-3 chosen as the best of 1e-4, 3e-4 and 1e-3 by validation loss, the largest value of its grid | The learning rate at the edge of its grid motivates the learning-rate arm |
| SI2 (`research/SI2`, `SI2_results.md`) | Stopped at its stage-1 gate: seed 1's AUC 0.898 (seeds 0 and 2: 0.947, 0.913); every other competence and readout check passed easily (KL 4% to 7% of the baseline's against a limit of 50%) | SI2's competence rule is the measure SIcal uses, unchanged; SI2's recipe is the reference arm |
| SI2c (`research/SI2c`, `SI2c_results.md`) | Natural arm at three logging mixtures: one seed below 0.90 at each (0.848, 0.889, 0.896); means about 0.92 at every mixture | Descriptive evidence that the lock-check part of the mixture is not the main driver; SIcal keeps SI2's mixture and does not re-run SI2c |
| SI2 options note (`SI2_options_2026-12-12.md`) | Options A (rerun unchanged) and E (transfer only) | Not approved by the owner; SIcal replaces them |

The twelve published natural-arm AUCs (SI2 and SI2c, all on SI2's probe file) have mean 0.920 and SD 0.033; 8 of 12 are
at or above 0.90. On the scale of the logarithm of 1 − AUC their mean is −2.60 and their SD 0.40. SIcal uses these
numbers only to size its rule (section 5.2) and for one linkage check (E6). It reads no SI2 or SI2c score file.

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
at the median of u_high; on SI2's own file it is the same to two decimals. A settled failure has exact probability 0.
The exact answer therefore has an AUC of 1, but a model reaches 0.90 only if its log-odds on settled failures sit well
below the log-odds of 0.02, which is −3.9. A simple simulation (exact log-odds plus normal noise of SD 0.6 on every
probe, settled failures placed at a fixed log-odds) gives an AUC of 0.81 with failures at −4, 0.95 at −5 and 0.99 at −6.
The observed AUCs (0.85 to 0.96) correspond to failures near −5: the measure sits on the edge of the model's
confidence on certain failures. The KL part, by contrast, is insensitive to this: predicting 1% for a certain failure
costs only 0.01 nats.

The training data contain these settled failures at different rates (SI2's logging mixture, per 20,000 episodes,
counted on 4,000 episodes at seed 777): about 925 *elsewhere*, 530 *carried* and 220 *retry*.

---

## 3. Competing explanations and what each predicts

| Explanation | What it says | What it predicts here |
|---|---|---|
| **Under-training** | 626 steps do not drive confidence on certain failures far enough; seeds differ in how far they get | Twice the training raises the AUC on average and shrinks its spread; settled failures' log-odds fall; the shortfall sits mostly in the pairs of u_low probes against failures; the doubled learning rate also raises the AUC unless it destabilises training |
| **Learning-rate noise** | 1e-3 is too high; the end point of training is noisy | The doubled learning rate widens the spread and lowers the lowest seed; twice the training helps little |
| **Thin support for one failure kind** (data mixture) | Retry failures are rare in training (about 220 per 20,000 episodes), so the model is unsure on them | The shortfall comes mostly from retry failures, out of proportion to their one-third share; twice the training (which doubles their count) helps there most |
| **Probe construction** | The AUC depends on the particular probe file; SI2's file may be hard | AUCs of the same model differ between independent files by an amount comparable to the seed-to-seed spread; SI2's file scores below the fresh files for the same models |
| **Irreducible seed variation** | Seeds differ for reasons no simple setting fixes | No recipe reduces the spread; a seed that is low under one recipe stays low under the others |

These are not exclusive. The design measures each prediction; section 7 maps the combinations to readings.

---

## 4. Conditions

**Recipes** (`wf/research/sical/recipes.py`). Every recipe is SI2's natural arm, run through SI2's own training path
(OLMo-2-0425-1B base; LoRA rank 32 on all linear layers; batch 64; two epochs; 3% warm-up then cosine decay to zero;
gradient clipping at 1; SI2's logging mixture, which is SI2c's level L2), with at most one setting changed:

| Recipe | In words | Role |
|---|---|---|
| R0 | SI2's natural arm unchanged: learning rate 0.001, 20,000 episodes, 626 steps | reference |
| RL | the learning rate doubled to 0.002; otherwise R0 | diagnostic: learning rate |
| RT | twice the training: 40,000 episodes and 1,252 steps at learning rate 0.001; the first 20,000 episodes are R0's own (tested) | **the candidate** whose reliability is judged |

RT changes training length and data amount together (more steps on more episodes, the same two epochs), so that the
recipe keeps SI2's two-epoch structure for the auxiliary items of the later interventions. Length and data amount are
not separated; that is stated in every reading.

**Seeds.** Fresh training seeds, never used in this code before: RT on 41 to 46, R0 on 41 to 44, RL on 41 to 43. A seed
fixes the episodes, the names, the task lines and the LoRA initialisation, so recipes at the same seed are paired (RT's
episodes are a superset of R0's). The smoke runs use seed 941.

**Probe files** (`wf/research/sical/probes_cal.py`, built by `scripts/research/SIcal_build_probes.py`, SHA-256 pinned in
`pace/research/probes_sical.expected.json`). SI2's own builder and quotas (`probes2.build_sup`), with the twins built
and then dropped, so that which history fills which stratum is SI2's process:

- F1, builder seed 3101: the primary file. The full competence rule is computed on it (six lines).
- F2, builder seed 3102: robustness. Only the AUC part (neutral U line).
- S, the non-twin supported probes of SI2's frozen file (seed 2027, SHA-256 7ce1205f…): linkage to the twelve
  published AUCs. Only the AUC part.

Each file holds exactly 1,800 probes: 600 settled failures and 1,200 unsettled probes.

---

## 5. The primary verdict (pre-specified)

### 5.1 The rule

The candidate recipe RT is **reliable** if all of the following hold for its six fresh seeds:

1. every seed is competent by SI2's rule on F1 (KL ratio at most 0.5 and AUC at least 0.90), with median readout mass at
   least 0.90 (SI2's readout check);
2. every seed's AUC is at least 0.92, a margin of 0.02 above SI2's threshold, on F1 **and** on F2;
3. the one-sided 90% prediction bound for a new seed's AUC on F1 is at least 0.90.

The prediction bound treats $z_k = \log(1-\mathrm{AUC}_k)$, for seeds $k = 1,\dots,n$, as normal (with $1-\mathrm{AUC}$
floored at $10^{-4}$), and requires

$$\bar z + t_{0.90,\,n-1}\, s_z \sqrt{1 + 1/n} \;\le\; \log(0.10),$$

where $\bar z$ and $s_z$ are the mean and SD of the $z_k$. The log scale is used because the AUC is bounded at 1.

Readings, first match wins:

| Result | Reading |
|---|---|
| Any usable candidate seed fails part 1 | **Not reliable** (names the seeds) |
| Fewer than six candidate runs usable | **Not determined** (names the missing runs and why) |
| Parts 2 and 3 hold | **Reliable** |
| Otherwise | **Competent on every fresh seed, but not reliable at the stated margin** (names which part failed) |

A run is *unusable*, and is listed rather than imputed, if it did not finish, its configuration does not match its
folder, a held-out settlement appeared in its training text, a probe's score is missing, a score row under a line
other than the neutral U line appears, or its scorer failed the equivalence check (section 9). A failed competence
check is never unusability: it is a result.

### 5.2 What the rule can and cannot tell apart

Simulated (`scripts/research/SIcal_oc.py`, output `sical_oc.json`) with each seed's $\log(1-\mathrm{AUC})$ normal, its
SD equal to the twelve published values' (0.40) or 0.6 times that, and F2 differing from F1 by a file term of SD 0.01.
Columns: the median AUC of a fresh seed; the chance a single seed passes 0.90; the chance a three-seed gate (as in SI2)
passes; the chance this rule certifies.

| Median AUC | Spread | One seed passes | Three-seed gate passes | Certified |
|---|---|---|---|---|
| 0.92 (SI2's recipe) | as published | 0.71 | 0.36 | 0.006 |
| 0.94 | as published | 0.90 | 0.73 | 0.13 |
| 0.94 | 0.6 times | 0.98 | 0.95 | 0.31 |
| 0.95 | as published | 0.96 | 0.88 | 0.36 |
| 0.96 | as published | 0.99 | 0.97 | 0.68 |
| 0.96 | 0.6 times | 1.00 | 1.00 | 0.96 |
| 0.97 | as published | 1.00 | 1.00 | 0.93 |

So a recipe like SI2's is certified with probability under 1%, and a recipe whose three-seed gate passes only three
times in four is certified about one time in eight. A recipe that passes a three-seed gate at least 97% of the time is
certified about two times in three or more. A "not reliable" or "competent, not reliable at the margin" verdict is
therefore not evidence that the recipe is bad; a "reliable" verdict is strong evidence that it is good.

### 5.3 Label

The verdict is **confirmatory for the platform question**, pre-specified, single, and decided on new data. It is a
decision rule with stated operating characteristics, not a significance test, so there is no multiplicity correction.
Everything in section 6 is **exploratory**.

---

## 6. Exploratory diagnosis (pre-specified, not part of the verdict)

All on F1 unless stated. Intervals are 90% t intervals over seeds. "Useful size" for an AUC change is 0.02 (the margin).
Readings for a paired change: the interval above 0, "raises the AUC"; below 0, "lowers"; inside ±0.02, "no change of
useful size"; otherwise "not determined"; with fewer than two pairs, "not determined".

**E1, training length.** The paired difference RT − R0 at seeds 41 to 44,

$$\Delta_T = \frac{1}{n}\sum_k \left[\mathrm{AUC}_{RT,k} - \mathrm{AUC}_{R0,k}\right],$$

with the same difference for F2, S, $\log(1-\mathrm{AUC})$, the mean log-odds on settled failures, and the *gap*
(below).

**E2, learning rate.** The paired difference RL − R0 at seeds 41 to 43, on the same quantities.

**E3, seed spread.** The SD of the AUC over seeds for each recipe, and the lowest seed. Descriptive.

**E4, probe files.** For every usable run, $\mathrm{AUC}_{F2} - \mathrm{AUC}_{F1}$ and $\mathrm{AUC}_{S} - \mathrm{AUC}_{F1}$.
A single file's SD around a run's mean is estimated as the SD of $\mathrm{AUC}_{F2} - \mathrm{AUC}_{F1}$ over runs
divided by $\sqrt 2$; it is compared with the pooled within-recipe SD of the F1 AUC over seeds. Reading: a ratio below
0.5, "probe-file variation is small next to seed variation"; otherwise "comparable". The sampling SE of one AUC from the
probe counts alone (Hanley and McNeil) is reported beside it. The S − F1 difference says whether SI2's file is harder
than fresh ones.

**E5, where the shortfall comes from.** The AUC over all pairs is the pair-weighted mean of the AUCs of its nine cells
(one unsettled band against one failure kind), so with $w_{st}$ the share of pairs in cell $(s,t)$,

$$1-\mathrm{AUC} = \sum_{s,t} w_{st}\,\left(1-\mathrm{AUC}_{st}\right).$$

The share of the shortfall in each unsettled band and in each failure kind is reported per recipe. Readings: "mainly
from u_low" if u_low's mean share is at least 0.5; "mainly from retry failures" if retry's share is at least 0.5 (retry
is a third of the failures).

**E6, linkage.** R0's AUC on SI2's file S against the twelve published values (Welch interval for the difference of
means). "Consistent" if the interval contains 0. This checks that SIcal's pipeline reproduces SI2's measure; it is not
part of the verdict.

**E7, the sharpening account directly.** The *gap* is the mean log-odds of u_low probes minus the mean log-odds of
settled failures, under the neutral U line. Reported per recipe, as a paired difference (E1, E2), and as a correlation
with the AUC over all runs. The within-seed correlation of the AUC between recipes (R0 with RT, R0 with RL) is reported
for E3's last prediction. All descriptive.

Validation loss, the KL ratio and readout mass are reported per run.

---

## 7. Outcomes and interpretations (fixed before data)

| Pattern | Interpretation |
|---|---|
| Verdict "reliable"; E1 "raises" | Twice the training (with twice the episodes) makes SI2's competence check reliable, and the under-training account is supported. The milestone uses RT |
| Verdict "reliable"; E1 not "raises" | RT is reliable, but its cause is not isolated (for example, R0 drew good seeds here). The milestone still uses RT, since only RT is certified |
| Verdict "competent, not reliable at the margin"; E1 "raises" | Longer training helps but not enough for the margin; the next candidate is longer still or combines length with RL (milestone, certified anew) |
| Verdict "not reliable" | RT is not a reliable platform; no recipe is certified. E1 to E7 say which account to pursue |
| Verdict "not determined" | Too few usable candidate runs; nothing is certified |
| E2 "raises" and RL's spread not larger than R0's | A larger learning rate also helps; RL is a cheaper candidate that needs its own certification (never inferred from three seeds) |
| E2 "lowers", or RL's spread clearly larger | The learning-rate-noise account; keep 0.001 |
| E5: shortfall mainly from u_low, not from retry | The check measures confidence on certain failures against probes at about 2%; probe construction makes the check demanding but not wrong; the support account is not supported |
| E5: shortfall mainly from retry | The thin-support account; the milestone adds a mixture arm with more retry failures (costed below) |
| E4: file variation comparable to seed variation | The probe file matters; the milestone must check competence on its own file and should report two files |
| E4: S below F1 and F2 by at least 0.02 | SI2's file was harder than typical. This changes no reading of SI2 or SI2c |
| E6 "differs" | SIcal's pipeline does not reproduce SI2's measure on SI2's file; the verdict still stands on its own terms, but the link to SI2 and SI2c is broken and is reported as such |
| E7: AUC rises with the gap across runs and RT widens the gap | Direct support for the sharpening account |
| Within-seed correlation high and no recipe narrows the spread | The irreducible-seed account; a reliable platform then needs either a seed screen with its own rule or more seeds per gate |

---

## 8. The firewall: no dependence, no treatment effect

The owner's instruction is that the calibration code be unable to compute dependence. It is enforced in four ways.

1. **No probe that could show it.** SIcal's files hold only the 1,800 competence probes per file. No supported twin,
   held-out twin, near-miss or on-policy probe is in any SIcal file; `probes_cal.check_file` refuses any other probe,
   and every run and the analysis call it.
2. **Nothing written that could show it.** On F1 the six lines are scored because SI2's KL part needs them. Their
   predictions are kept in memory, passed to SI2's `competence` function and discarded. A run writes only the neutral U
   line's log-odds and the competence numbers. The neutral U line names no object, so no contrast between task lines can
   be formed from what is written. The analysis refuses any score row under another line.
3. **No code that computes it.** SIcal's modules do not call SI2's dependence, task-gain, divergence or twin functions,
   and do not build twin, held-out or near-miss probes (a test checks the source). SI2's consistency divergence on
   settled training steps, which SI2's runner computes, is left out.
4. **No old score files.** SIcal reads no SI2 or SI2c score file. It uses only the twelve published AUCs.

---

## 9. Controls and checks

- **Scorer equivalence.** SIcal scores with one forward pass per context instead of SI2's two
  (`wf/research/sical/score_cal.py`): the first-token log-odds read at the same position from the same tokens, so the
  value is SI2's by construction. Every run re-scores 120 F1 probes (the smoke runs 20) under the neutral U line with
  SI2's own scorer, unchanged, and requires the largest difference in log-odds and in readout mass to be at most 0.001.
  A run that fails is unusable.
- **SI2's rule itself.** The competence numbers come from SI2's `competence` function, called on an in-memory matrix
  (tested against a direct call).
- **Leakage.** SI2's held-out exclusion and its independent reader run in every run; a run with a held-out settlement in
  its training text is refused.
- **Smoke gate, per worker.** A tiny run (300 episodes, five probes per stratum) on the worker's own node must finish
  with the tokenization check passed, no held-out leak, complete neutral-U rows only, finite competence numbers, and the
  equivalence check passed on 20 probes. A failed smoke gate ends that worker with no runs.
- **Logging mixture.** A run refuses to start unless the logging policy's constants are SI2's.
- **Readout.** Median readout mass is part of the verdict (SI2's check).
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
| `SIcal-report` | CPU | after both workers end in any state: metrics, report, checksums | minutes | 0 h 30 |

**GPU-hours.** Expected about 2.4; worst case 1.80 + 1.17 = **2.97** (cap 3.0), reserved in the ledger before
submission. The two workers do not depend on each other, so they can run at the same time; each gates itself on its own
smoke run. The in-job guard (`scripts/research/SIcal_budget.py`, SI2's guard with prefix `SIcal-`) refuses to start a
run that would take SIcal past 3.0 GPU-hours.

**Stopping.** A run starts only if its estimated time (RT 15 minutes, R0 and RL 9) plus 3 minutes remain within the
job's limit. Lists are ordered so that a time cut falls on the least important run: worker A's sixth RT seed is last,
and a cut there makes the verdict "not determined", never a false "reliable". A run that crashes gets one more try
inside the job, resuming from its saved adapter if training finished. Gates are never retried. After an
infrastructure failure the coordinator may resubmit a worker once; finished runs are skipped.

**Timing.** Submission by 14 December. Deadlines: worker A 16 December 13:48, worker B 16 December 13:10, so neither can
start after noon that day.

**Scratch.** Final adapters only, in bfloat16 (about 47 MB each): about 0.7 GB with the smoke runs; scores and probe
files under 50 MB. Within the 2 GB cap.

---

## 11. What this cannot show, and milestones

- Nothing about dependence, selectivity or interventions.
- One backbone, one house, one logging mixture (SI2's). Certification at another mixture (for example SI2c's thin L0,
  where in-family dependence exists) is not shown; a study at another mixture needs its own competence check.
- RT confounds training length with the number of episodes.
- The diagnostic arms have three or four seeds; E1 and E2 can detect only large changes (paired SD unknown; with
  SD 0.03 and four pairs the 90% interval half-width is about 0.035).

Costed milestones, not run: a mixture arm with more retry failures (about 0.5 GPU-hours for three seeds); separating
the data seed from the initialisation seed (about 0.8); certifying RL if E2 suggests it (about 0.8 for six seeds);
certifying RT at SI2c's thin mixture L0 (about 1.4).

---

## 12. Reviews

Pending: one methodological and one implementation review, independent, saved verbatim as
`review_SIcal_method_2026-12-12.md` and `review_SIcal_implementation_2026-12-12.md`, with a response table here.
