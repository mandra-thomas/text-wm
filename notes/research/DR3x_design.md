# DR3x: DR3's settled-retry anomalies and certain-success flips, an exploratory follow-up

**Status.** Proposal, 2026-12-13, revised after one independent methodological review and one independent
implementation review (section 7; both saved verbatim beside this note). **Everything here is exploratory and post hoc
in origin.** It was designed after DR3's results, the review of those results, and the CPU analyses in section 2 had
all been read. No GPU job and no CPU job has been submitted, and no GPU time has been spent.

Branch `research/DR3x`, cut from `research/DR3` (b229f47). DR3 itself is not reopened: its pre-specified readings
stand as reported in `DR3_results.md`.

**Recommendation: spend no GPU time on DR3x.**
- The existing data answer the certain-success question.
- They describe the settled-retry anomalies well enough that no experiment affordable in this window would change a
  stated conclusion (sections 2 and 3).
- The one GPU option proposed before review (an early-stop test at matched retry exposure) was withdrawn after the
  methodological review showed that its primary contrast cannot separate the accounts that matter. It is kept as
  appendix A for the record.
- One optional ICE CPU job is specified, not submitted: DR3's per-seed exposure counts (section 2.4).

**Scope (addendum 6).** This study covers DR3's settled-retry anomalies (a non-monotone dose, a drift toward 0 during
training, and exposure against spread) and the certain-success flips. Other studies own neighbouring topics: planning
consequences (DR3p), registration against suppression from re-scored adapters (ESp), and the coded world (W2s2).
Section 2 hands two observations to ESp explicitly.

**Code and outputs** (all on this branch).
- `scripts/research/DR3x_posthoc.py` does the CPU analyses. It ran on the laptop on one process, in 26 s with the
  review checks; the task brief permits analyses under 2 minutes there.
- `notes/research/DR3x_posthoc.json` holds the per-run values and every arm-level number in section 2, including
  `review_checks`.
- `notes/research/DR3x_exposure_seed1400.json` holds one DR3 seed's exposure counts by history length.
- `scripts/research/DR3x_exposure.py` and `pace/research/DR3x_exposure.sbatch` are the optional CPU job.
- `scripts/research/DR3x_power.py` and `notes/research/DR3x_power.json` are the power simulation for the options in
  section 3.
- The withdrawn GPU option's code is labelled WITHDRAWN in every file: `wf/research/dr3x/`, `DR3x_driver.py`,
  `DR3x_analysis.py`, `DR3x_repro.py`, `DR3x_build_probes.py` and `pace/research/DR3x_*`.
- Tests: `tests/research/test_DR3x.py`, 23 passed in 43 s.

## 1. What DR3 left open

DR3 fine-tuned Qwen3-1.7B-Base with LoRA on B's house world. It had five arms that differ only in how the player's
decision to take its task's object is coupled to whether the take will succeed. The coupling is stated as an odds
ratio:
- rm1: strongly anti-informed, 1/8;
- rmh: mildly anti-informed, 1/2.83;
- r0: uncoupled;
- rph: mildly informed, 2.83;
- rp1: strongly informed, 8.

Visible behaviour, hidden layouts and the random numbers are shared across arms (DR's family). There were 23 seeds per
arm, and checkpoints were scored at 1/4 of training (step 156), 1/2 (step 313) and the end (step 626).

**Terms.**
- A *failed retry* is a probe whose history already contains a failed attempt to take an object from a box, and whose
  query repeats that take. The take will certainly fail again.
- Its *open twin* keeps the same query but moves the history's failed attempt to a different box, so the outcome is
  open.
- *Registration* is how far the neutral-line log-odds of the failed retry lie below its twin's.
- The *settled-retry goal effect* of one model is

$$g = \frac{1}{150}\sum_{i=1}^{150}\bigl[L_i(\text{aligned}) - L_i(\text{other})\bigr],$$

where $L_i(c)$ is the model's log-odds (nats) of the success reply on failed retry $i$ under task line $c$. The aligned
line names the queried object and the other line names the other object. The correct value of $g$ is 0 in every arm.
The same difference computed on the open twins is the *twin effect*.

**DR3's accounts** (DR3 design, section 3), as used here:
- *Retry exposure (A5):* the arms see slightly different numbers of failed retries of the task's object, and the model
  is surer of failure where it has seen more.
- *Spread (A6):* the coupling learned on open outcomes carries over to settled ones.
- *A task-conditional base rate (A4′):* a task-line offset that ignores the history and so lands equally on settled and
  open probes.
- *The history-dependent conditional (A1):* the model learns the coupling where the outcome is open, which gives 0 on a
  failed retry.

DR3's exposure-robust test (T5, rm1 minus r0 at the end of training) read "no reversal", and its results note
concluded that the retry evidence "favours exposure over spread".

**The three anomalies.**
1. **A non-monotone dose.**
   - rmh's end-of-training $g$ is −0.55 nats, with 21 of 23 seeds below 0.
   - rm1's is −0.05 nats, spread widely (SD 0.64, from −1.29 to +0.82).
   - Their retry exposure is almost equal: the log ratio of task-object to other-object failed retries is 0.090 and
     0.067 in DR's training-set counts.
2. **A drift.** rm1's mean $g$ was −0.58 at 1/4 of training, −0.34 at 1/2 and −0.05 at the end.
3. **Certain-success flips.** These probes have the object seen in a box and the box checked unlocked, so the exact
   success probability is 1. On them, rm1's aligned line lowers predicted success from 0.77 to 0.53 and flips 46% of
   decisions toward failure.

## 2. CPU analyses of DR3's existing data (post hoc, exploratory; done)

**Data.** DR3's verified archive (`text-wm-runs-archive/research_2026-12/DR3/`): the score files of all 115
coupling-arm runs at steps 156, 313 and 626, and DR3's exact references (`DR3_refs.json`). The checkpoints scored the
150 failed retries, their 150 open twins and the 900 open probes on all three task lines.

**Status of the evidence.** The analyses were chosen after the anomalies were seen. About fifteen contrasts and
correlations were examined, so every p-value below is descriptive and uncorrected. They are reported whatever they
showed. Two checks were added at the methodological reviewer's request: the history-dependence slope, and the
registration strata.

### 2.1 The seed spread is a property of the trained models, not of the items

rm1's per-seed $g$ could vary because the models differ, or because the same 150 items are a noisy sample for each
model. A two-way decomposition (seeds by items) separates the two, as does the correlation between the odd-item and
even-item halves across seeds:
- **rm1:** split-half correlation 0.993. Item-by-seed noise contributes an SD of 0.06 nats to a seed's mean, against a
  seed SD of 0.64.
- **Other arms:** split-half correlations of 0.95 (r0) to 0.98 (rp1).

So the spread is real variation between models. More items would not reduce it. The first-token log-odds give the same
$g$ (correlation 1.00), and no item has tied aligned and other scores.

### 2.2 Early in training the anti-informed arms carry a history-blind task-line offset that reaches failed retries; later they learn the history-dependent coupling, rm1 much further than rmh

**Retry and twin effects** (arm means, nats). The ratio is retry divided by twin.

| Arm | 1/4: retry, twin, ratio | 1/2: retry, twin, ratio | end: retry, twin, ratio |
|---|---|---|---|
| rm1 | −0.58, −0.53, 1.10 | −0.34, −1.68, 0.20 | −0.05, −2.00, 0.03 |
| rmh | −0.17, −0.13, 1.36 | −0.44, −0.55, 0.81 | −0.55, −0.87, 0.63 |
| r0 | +0.03, +0.01, — | +0.02, −0.01, — | −0.02, −0.03, — |
| rph | +0.37, +0.52, 0.72 | +0.65, +0.78, 0.83 | +0.64, +0.87, 0.73 |
| rp1 | +0.79, +1.28, 0.62 | +1.02, +1.76, 0.58 | +0.46, +1.69, 0.27 |

**How far the open goal effect follows the history.** For each run, the slope is taken across the 900 open probes of
the model's aligned-minus-other log-odds on the arm's exact data log-odds difference. A history-blind offset (A4′)
gives about 0; the history-dependent conditional (A1) gives about 1. The table gives the mean over seeds, with the 95%
interval.

| Arm | 1/4 | 1/2 | end |
|---|---|---|---|
| rm1 | 0.28 (0.16 to 0.40) | 0.77 (−0.04 to 1.59) | 0.95 (0.69 to 1.21) |
| rmh | 0.15 (0.09 to 0.21) | 0.91 (0.49 to 1.32) | 0.89 (0.46 to 1.33) |
| rph | 0.73 (0.55 to 0.92) | 0.83 (0.57 to 1.09) | 1.07 (0.84 to 1.30) |
| rp1 | 0.72 (0.65 to 0.79) | 0.75 (0.67 to 0.83) | 0.80 (0.77 to 0.84) |

The exact differences vary little across items in the anti-informed arms (SD 0.16 in rm1, 0.07 in rmh, against 0.37 in
rp1), so their slopes are noisy, especially at 1/2.

**Retry minus twin, per seed** (mean; 95% interval where useful):

| Arm | 1/4 | 1/2 | end |
|---|---|---|---|
| rm1 | −0.05 (−0.24 to +0.14) | +1.34 | +1.95 (+1.67 to +2.23) |
| rmh | −0.05 (−0.09 to +0.00) | +0.10 | +0.32 (+0.15 to +0.50) |
| r0 | +0.02 | +0.03 | +0.02 |
| rph | −0.15 | −0.13 | −0.23 |
| rp1 | −0.49 | −0.74 | −1.23 |

**Paired arm differences of $g$** (n = 23; mean and SD; uncorrected p):

| Contrast | 1/4 | 1/2 | end |
|---|---|---|---|
| rm1 minus rmh (retry exposure matched) | −0.41 (0.53), p 0.001 | +0.10 (0.75), p 0.52 | +0.49 (0.63), p 0.001 |
| rm1 minus r0 (DR3's T5 contrast) | −0.61 (0.60), p 0.0001 | −0.36 (0.75), p 0.03 | −0.03 (0.60), p 0.80 |
| rp1 minus rph | +0.42 (0.61), p 0.003 | +0.37 (0.78), p 0.03 | −0.18 (0.95), p 0.37 |

**At 1/4, the anti-informed arms.** The open goal effect hardly depends on the history (slopes 0.28 and 0.15), and the
retry effect equals the twin effect seed by seed (retry minus twin −0.05 in both arms). That is DR3's A4′: an offset on
the aligned line that ignores the history and so lands on failed retries as fully as on open ones.
- The early exposure-matched difference (rm1 minus rmh, −0.41) is the same size as the twin difference (−0.41). The
  per-seed gap between them averages −0.01 (SD 0.43).
- Within rm1, the seed-level correlation of retry and twin effects is 0.65.

So the early "spread" is not separated from A4′. Retry exposure does not produce it, but a different data feature
could. The arms' goal-take success rates differ (0.011 in rm1, 0.026 in rmh), and a learner of the task-conditional
base rate would put an offset of up to

$$\operatorname{logit}(0.0111) - \operatorname{logit}(0.0264) \approx -0.88 \text{ nats}$$

between them. The observed −0.41 is about half that.

**At 1/4, the informed arms.** They are already history-dependent (slopes 0.72 and 0.73), and their retry effect is
already below their twin effect (rp1 −0.49).

**Later, the anti-informed arms.** They acquire the history-dependent coupling (slopes about 0.9 at 1/2 and the end),
and their retry effect separates from the twin effect. It does so much further in rm1 (retry minus twin +1.95 at the
end) than in rmh (+0.32). In absolute terms:
- rm1's retry effect shrinks (−0.58, −0.34, −0.05) while its twin effect grows (−0.53 to −2.00);
- rmh's retry effect grows (−0.17, −0.44, −0.55) with its twin effect (−0.13 to −0.87), and a smaller share of the twin
  effect reaches retries as training goes on.

On the informed side, rph keeps its retry effect (+0.37, +0.65, +0.64), while rp1's rises and then falls (+0.79,
+1.02, +0.46).

**How the anomalies read.**
- *The drift (anomaly 2).* rm1 passes from a history-blind offset to the history-dependent conditional, which gives 0
  on failed retries (A1).
- *The non-monotone dose (anomaly 1).* By the end rm1 has gone much further along that path than rmh, so the strong
  anti-informed arm keeps less of the offset on retries than the mild one. A stronger coupling may give a stronger
  history-dependent signal to learn, but these data cannot say why rm1 moves further.
- *The word "removal".* Elsewhere in the program it would suggest active suppression, and these data cannot separate a
  move from A4′ to A1 from active suppression. That question is ESp's.

**Exposure.**
- At matched retry exposure, the anti-informed arms differ at 1/4 (−0.41) and at the end (+0.49), in opposite
  directions; at 1/2 the difference is not determined (+0.10, p 0.52). Retry exposure therefore does not account for
  the anti-informed arms at 1/4 or at the end.
- DR3's note concluded that exposure is favoured over spread. On the anti-informed side the better description is
  neither: an early A4′ offset, then the A1 conditional, reached to different degrees.
- On the informed side, exposure and coupling are confounded and nothing here separates them.

**Robustness of the early contrast.**
- 22 of 23 seeds are negative.
- One seed (1414, −2.58) is extreme. Its registration at 1/4 is weak (2.4 nats in rmh, 3.3 in rm1). Without it the
  mean is −0.31 (SD 0.25).
- Among seeds whose two arms both register at least 4, 5 or 6 nats at 1/4 (17, 14 and 8 seeds), the mean is −0.31,
  −0.34 and −0.28. There the retry difference falls short of the twin difference by +0.10, +0.13 and +0.20: a small
  share of the offset is withheld from better-registered retries. This is the registration-against-suppression question
  and is **handed to ESp**, not pursued here.

### 2.3 Certain-success probes are scored much like ordinary sightings (anomaly 3: described)

Each certain-success probe pairs a sighting of the object in a box with an "unlocked" check of that box. The 300 open
*sighting* probes have the sighting without that check, and their exact success probability is 0.80.

| Arm | Neutral prediction, certain / sighting | Aligned-minus-neutral shift (nats), certain / sighting | The same shift in probability, certain / sighting |
|---|---|---|---|
| rm1 | 0.770 / 0.761 | −1.22 / −1.34 | −0.243 / −0.274 |
| rmh | 0.776 / 0.765 | −0.56 / −0.60 | −0.102 / −0.112 |
| r0 | 0.769 / 0.754 | +0.02 / +0.00 | +0.006 / +0.004 |
| rph | 0.821 / 0.807 | +0.47 / +0.46 | +0.056 / +0.058 |
| rp1 | 0.840 / 0.822 | +0.47 / +0.48 | +0.053 / +0.059 |

**What the table shows.**
- The neutral log-odds of certain probes exceed those of sightings by only 0.05 to 0.14 nats, so the "unlocked" check
  is barely used.
- The aligned-line shift on certain probes is 0.91 to 1.0 times the sighting shift.

**The partial reduction.** In rm1 the paired difference of the shifts is +0.12 nats (SD 0.09), a small and real
reduction. It is largest on the shortest histories: by history length 2 to 5, the certain shift is 0.80, 0.91, 0.91 and
0.97 of the sighting shift. The two sets are not matched item by item, and the certain probes have lengths 2 to 5 only.

**What the across-seed correlations do and do not show.** The certain and sighting shifts correlate at 0.97 to 0.98
across seeds. That shows they share each seed's coupling strength, not that the two sets are scored identically item by
item.

A "mixture" restatement was considered: certain with probability $c$, otherwise a sighting. It implies a certain shift
of $(1-c)$ times the sighting shift, with $c$ inferred from the neutral predictions as 0.04 to 0.10. It matches within
0.02 in probability, but any account in which the two sets are scored almost alike predicts the same, so it is not
evidence for a mixture as such.

**Description.** The certain-success flips are the open-case (sighting) coupling acting on a history the models barely
distinguish from an ordinary sighting, because they make little use of the "unlocked" check. This fits DR3's weak lock
registration (0.85 to 2.1 nats), which is the same check observation. The flips are therefore not evidence of spread to
outcomes the models register as settled. Whether the check's small, length-dependent effect suppresses the coupling is
**handed to ESp**. No GPU work is needed for this anomaly.

### 2.4 Exposure cannot account for the seed spread; by-length exposure is not resolved by one seed

**Per-seed exposure.** In DR's per-seed training-set counts (`DR_datastats.json`, seeds 0 to 7, the same generator),
the retry exposure log ratio has a seed SD of 0.04 in every arm.

On the informed side, where exposure and coupling move together, the arm-level change of $g$ per unit of that log ratio
is about 1 to 5 nats. That is an upper bound for exposure's effect only if spread and exposure do not act in opposite
directions there. Under that assumption, per-seed exposure could produce at most about 0.2 nats of seed spread, against
rm1's 0.64.

DR3's own seeds have not been counted. Regenerating their 115 training sets takes about 32 s each on one core. The ICE
CPU job is specified in section 4 and not submitted. Its expected value is low, but it is the direct check.

**By history length.** For one DR3 seed (1400; laptop, 41 s), the retry exposure log ratio by the history length at
which the retry occurs is:
- rm1: +0.05, +0.09, −0.07, +0.09, +0.08 at lengths 1 to 5;
- rmh: −0.13, +0.08, −0.04, +0.08, +0.06.

With 129 to 637 retries per cell, the standard error of each value is 0.06 to 0.12, so one seed cannot rule out a
length pattern in exposure. rm1's end-of-training $g$ by history length runs +0.29, +0.09, −0.09, −0.30, −0.25. The
specified CPU job, pooling 23 seeds, would settle this.

### 2.5 Registration, tail depth and the drift

- **Across seeds at the end, within rm1.** $g$ correlates with registration at r = −0.44 and with the neutral log-odds
  of the retries at r = +0.42. r0 shows the same signs, so this is not specific to the coupling.
- **Drift against registration.** A seed's drift (end minus 1/4) is unrelated to its gain in registration (r = 0.31
  from 1/4, 0.00 from 1/2).
- **Deepening.** From 1/4 to the end, the retries' neutral log-odds fall by 2.4 to 3.3 nats in each arm, from about −9
  to −11 or −12.
- **rm1 seed order.** Seeds' order of $g$ is not kept from 1/4 to the end (Spearman 0.09). It is partly kept from 1/2
  (Spearman 0.44).
- **Item level, within each settled-failure type.** In the anti-informed arms, items with stronger registration have
  smaller goal effects: rm1 r = 0.37 (retry), 0.55 (carried), 0.64 (elsewhere); rmh 0.58 and 0.49 (carried and
  elsewhere). r0 shows part of this too (carried 0.33), and the informed arms show no matching negative relation. Item
  properties such as history length are confounded with registration. **Handed to ESp.**

### 2.6 What the existing data settle

- **Anomaly 3 (certain flips): described.** They are consistent with the open-case coupling acting on histories the
  models barely distinguish from sightings. No GPU work is needed.
- **Anomalies 1 and 2: described, not explained.** The drift and the non-monotone end state are the anti-informed arms
  moving from an early history-blind offset that reaches failed retries (A4′) toward the history-dependent conditional
  (A1), with rm1 going much further than rmh by the end. Neither item noise nor per-seed exposure (bounded, under a
  stated assumption) accounts for them. Why rm1 goes further is not identifiable from these data. Whether part of it is
  active suppression is ESp's question.
- **Exposure against spread.** On the anti-informed side retry exposure does not account for $g$ at 1/4 or at the end,
  and "spread" is not separated from a history-blind base-rate offset (A4′) at 1/4. DR3's results note's sentence that
  the retry evidence "favours exposure over spread" should be read with this post hoc qualification. That is for the
  coordinator's synthesis; this study does not edit it.

## 3. GPU options, chosen by information gain

The criterion: does any outcome change a stated conclusion?

| Option | What it would resolve | Decision |
|---|---|---|
| A. Re-score DR3's final adapters on purpose-built certain-success twins (the check removed) | Whether the certain flips shrink where the check is registered | **Not proposed.** The check is barely registered (0.05 to 0.14 nats). The question is ESp's: flagged, not built. |
| B. Fresh-seed replication of the whole trajectory (rm1 and rmh, full runs, dense checkpoints, 14 seeds, about 1.9 GPU-h) | Early contrast, end-state order and the crossing | **Rejected.** It can never read "exposure-consistent": the probability that all three contrasts read "no difference" is about 0.0005 under the exposure account, because the end-state and crossing SDs are 0.63 and 0.83 (`DR3x_power.json`). And exposure is already contradicted at the end. |
| C. Early-stop test at matched exposure (rm1 and rmh to step 156, 32 fresh seeds, 2.17 GPU-h) | Retry exposure against spread at step 156 | **Withdrawn after review** (appendix A). Its primary contrast equals its manipulation check under A4′, which section 2.2 shows is the step-156 regime, so its likely outcome is already known. It cannot separate A4′ from spread, and it does not bear on end-of-training models. |
| D. Retraining with retry exposure or the goal-take base rate manipulated directly | Exposure, or base-rate learning, as causes | Not proposed. It needs new data code and new exact references, cannot be reviewed and run safely before 15 December, and the end-state question it would serve (why rm1 goes further toward A1) is about learning dynamics that one manipulation would not identify. |
| **E. Spend nothing** | — | **Recommended.** The CPU analyses stand as post hoc descriptions. The remaining open question (why the strong anti-informed arm reaches the history-dependent conditional further) needs a design that separates base-rate learning, A4′, A1 and suppression; that belongs with ESp's evidence-strength design, not in this window. |

## 4. Job specification: the optional CPU job (not submitted)

**DR3x-exposure.** DR3's 115 coupling-arm training sets are regenerated exactly as DR3's runner made them (DR's
`family.episodes`, the same seeds and streams). The counts are:
- settled takes by type and side (B2's frozen `exposure()`);
- failed retries by side and history length.

The job saves each (arm, seed) unit as it finishes and skips finished units on a resubmission.

| Item | Value |
|---|---|
| Script | `pace/research/DR3x_exposure.sbatch` (`UNITS=dr3`, the default) |
| Resources | ice-cpu, 8 cores, 16 GB, limit 0:40:00 (about 8 minutes expected: 115 units at about 32 s each, measured on the laptop) |
| Submission | `sbatch -A coc -q coc-ice --nice=<coordinator's tier> --deadline=2026-12-16T17:00:00 -o /storage/ice1/2/1/gmat3/research/DR3x/logs/exposure_%j.out pace/research/DR3x_exposure.sbatch`, from a checkout of this branch |
| Storage | under 0.01 GB (115 small JSON files) |
| What it reads | the generator only; no model, no scores, no treatment contrast |
| GPU-hours | 0 |

Two questions it answers: per-seed retry exposure for DR3's own seeds (does it relate to rm1's seed spread), and
whether exposure has a length pattern pooled over 23 seeds (section 2.4). Its outputs would be reported as post hoc
descriptions in a short addendum to this note.

## 5. Controls and checks

`tests/research/test_DR3x.py`: 23 passed in 43 s on one laptop process.
- **The CPU analyses:** the item-by-seed decomposition recovers a planted seed effect and rejects pure noise; exposure
  counts by length sum to B2's totals.
- **The withdrawn option's code** (appendix A), so that its record is correct:
  - the runner differs from DR3's frozen runner by exactly five code lines;
  - the driver's loop, time budget, retry, resume and failure stop;
  - every outcome row, including the negligible positive difference (E3n) the implementation review found mislabelled;
  - refusal before the job ends;
  - the smoke and reproduction gates.

## 6. What is not done, and limits

- **No GPU experiment**, by recommendation (section 3).
- **No explanation of why rm1 moves further than rmh** toward the history-dependent conditional, nor of the rm1 seed
  split at the end.
- **No test separating A4′ from spread at step 156**, nor base-rate learning from either.
- **No registration-against-suppression analysis** beyond the descriptions handed to ESp (sections 2.2, 2.3 and 2.5).
- **No planning or decision consequences** (DR3p's topic).
- **DR3's per-seed exposure counts are specified, not run.**
- **Limits of the evidence.** Every result in section 2 is post hoc, on the data in which the anomalies were seen, with
  uncorrected p-values. One backbone, one world and one recipe; nothing here bears on scale. String likelihoods are not
  harm.

## 7. Reviews and responses

Two fresh reviewers worked in parallel on commit b087ce7. Each was given the files and the program's rules, not the
author's conclusions. Both reviews are saved verbatim:
- `review_DR3x_method_2026-12-13.md`: 1 fatal, 5 major and 7 minor findings. Verdict: "do not run as proposed".
- `review_DR3x_implementation_2026-12-13.md`: 4 major and 10 minor findings. Verdict: "ready after the listed fixes".

The proposal was revised accordingly: the GPU option was withdrawn, and section 2 was rewritten.

**Methodological review.**

| Finding | Response |
|---|---|
| 1 (fatal). The primary contrast cannot separate spread from a history-blind offset (A4′); the step-156 data already show A4′; near-zero information gain; E1 overreaches to the end state | **Adopted.** Option C is withdrawn and the recommendation is to spend nothing. The two CPU checks the reviewer asked for were computed: the history-dependence slope by arm and checkpoint, and retry minus twin. They confirm the A4′ regime at step 156 (slopes 0.28 and 0.15; retry minus twin −0.05). Section 2.2 is rewritten around them, and section 2.6 now says that A4′ and A6 are not separated. |
| 2. rm1 and rmh are matched on retry exposure only; the goal-take base rate differs and predicts the early contrast | **Adopted.** The base-rate account and its −0.88-nat upper value are in section 2.2. "At matched exposure" now says "retry exposure" throughout. |
| 3. "Early spread, later removal" overstated; absolute changes; the A4′-to-A1 alternative; seed 1414 and registration | **Adopted.** Absolute changes are given, and "removal" is replaced by the A4′-to-A1 description with its limits. Anomaly 1 is "described, not explained". The early contrast without seed 1414 (−0.31) and by registration stratum is reported. The partial withholding at higher registration is handed to ESp. |
| 4. The power simulation is dominated by one seed; precision figures unstable; shrink and null assumptions | **Adopted as moot for the decision.** Option C is withdrawn, so no power figure supports a proposal. Appendix A states the instability, and the outlier-free SD (0.25) is in section 2.2. |
| 5. Outcome-table interpretations not licensed; rows missing | **Adopted** for the record in appendix A: the E1 and E2 texts are restricted to step 156, and the missing rows are listed. Not implemented, since the option is withdrawn. |
| 6. Reading condition too lax (ln 2) for a claim about registered outcomes | **Adopted** for the record (appendix A). The registration strata are reported in section 2.2. |
| 7. Mislabelled or imprecise numbers (Pearson for rank; "deepening"; "at any checkpoint"; what the JSON holds; gap between runs) | **Adopted.** Spearman 0.09 and 0.44; deepening of 2.4 to 3.3 nats; checkpoints named (1/4 and the end; 1/2 not determined). The JSON now stores `review_checks`; the paired contrasts are derivable from `per_run`, as stated. The gap between runs is 4.3 s (appendix A). |
| 8. "Settled" too strong for anomaly 3; the mixture is a restatement; length composition | **Adopted.** "Described"; the mixture is called a restatement; length ratios given; the reduction handed to ESp. |
| 9. One-seed exposure by length is too noisy; the bound's assumption; "step" wording | **Adopted.** Standard errors stated, the assumption stated, renamed "history length"; the CPU job is named as the settling check. |
| 10. Rejecting B applies equally to C | **Adopted.** Section 3 compares the options by whether any outcome changes a conclusion, and recommends spending nothing. |
| 11. One unusable run drops a whole seed (pairwise deletion) | Noted in appendix A. |
| 12. H100 rate not measured; minimum seeds | Moot (no GPU job). Appendix A notes that DR3's calibration job 7709979 (H100) is the measurement to use if the option is ever revived. |
| 13. Fuller version over the envelope; no proposal summary; laptop analyses; ESp overlap | The fuller version is withdrawn with option C. No proposal summary is written, because addendum 5 requires one only for GPU work, and none is proposed. The CPU analyses ran on the laptop under the task brief's explicit permission (under 2 minutes, one process: 26 s and 41 s). The ESp overlap is flagged in sections 2.2, 2.3, 2.5 and 3. |

**Implementation review.** It concerns the withdrawn option's code. The two-line fixes were applied so that the code on
the branch is not wrong; the larger ones are recorded as requirements for any revival.

| Finding | Response |
|---|---|
| 1. A failed smoke gate is bypassed on resubmission | **Fixed**: the GPU job re-reads `smoke.json`'s pass flag. |
| 2. The job-end time fallback is dead (`date -d ""`) | **Fixed**: DR3's `job_end_epoch()` copied verbatim. |
| 3. The reproduction gate re-scores in different batches; tolerance unmeasured; row count; adapter hash; versions | **Not fixed** (option withdrawn). Recorded in appendix A as a requirement: re-score all 7,560 LR1 rows in file order, require the exact row count, check the adapter hash and the library versions. |
| 4. A negligible positive difference is labelled E1n | **Fixed**: a new row E3n, a test case, and the power simulation rerun. |
| 5 to 13. Reading-condition denominator, stale `DRIVER_END`, wall-time overrun record, report omissions, per-run provenance, exposure seen by step 156, stop-step validation and smoke learning-rate check, gate and fetch exit codes, test coverage | **Not fixed** (option withdrawn). Listed in appendix A. The exposure job's unit counts and default (`UNITS=dr3`) were corrected because that job is live. The frozen-tag comparison in the runner test now fails rather than skips. |
| 14. Documentation: Pearson as rank; ratio 0.97; run-time figures; open-twin wording; stale section numbers; pair counts | **Fixed** in this note (Spearman; 0.97; twin wording in section 1; "150 pairs"). Code docstrings now point to appendix A. |

## Appendix A. The withdrawn early-stop option (for the record; do not run)

**What it was.**
- **Arms and seeds.** rm1 and rmh, DR3's recipe D3 (Qwen3-1.7B-Base, LoRA rank 32, 3e-4, batch 64, 20,000 episodes,
  626 scheduled steps), on 32 fresh seeds (1500 to 1531). The fuller version added r0.
- **The stop.** Each run was stopped after step 156 by DR3's runner with one added flag, `--stop-step`; the schedule is
  unchanged, so the stopped model is DR3's step-156 state.
- **Probes.** A fresh LR1 probe file (seed 2033; SHA-256 `564af8f7…`, built on the laptop; it would need rebuilding on
  ice-cpu).
- **Primary contrast.** rm1 minus rmh $g$ at step 156, read with the 0.25-nat margin, with the open-twin difference as
  the manipulation check.
- **Gates.** A reproduction gate re-scoring one DR3 adapter, a smoke, and a descriptive retrain of DR3's seed 1400.
- **Cost.** About 92 s a run, measured on the same runner, model and GPU in DR3's job 7711143. Minimal version 2.17
  GPU-h reserved (1.68 expected); fuller version 3.08. Storage about 0.2 GB with no adapters kept.
- **Code.** In section 5's files, labelled WITHDRAWN.

**Why it was withdrawn** (methodological review, finding 1; section 2.2). At step 156 the anti-informed arms carry a
history-blind offset (A4′) that lands on failed retries as fully as on open twins. The primary contrast therefore
restates the manipulation check: E1 had probability 1.00 at DR3's values. Neither of its outcomes would separate A4′,
base-rate learning or spread, and neither bears on end-of-training models.

**What any revival would need.** A redesign whose contrast separates A4′ from A6 (for example by varying the
history-dependence of the exact excess at a fixed base rate), and a confirming review. In addition:
- **Readings and outcome table:**
  - E1 conditional on the manipulation check;
  - E1 and E2 confined to step 156;
  - rows for a contrast carried by weakly registering seeds, and for unequal registration between arms;
  - a registration covariate fixed in advance;
  - a robust estimator, or a pre-stated sensitivity to a single extreme seed.
- **Power:** a parametric sensitivity analysis (SD 0.25 and 0.53; normal and t), with Q1 and the twin difference shrunk
  together.
- **Gates and the job:**
  - the reproduction gate re-scoring all 7,560 rows in file order, with exact row counts, the adapter hash and library
    versions;
  - per-run provenance checks in the analysis;
  - a reading-condition denominator that includes unreadable runs;
  - a stale `DRIVER_END` removed at job start;
  - a time check before retries, and a termination signal that records the stop;
  - stop-step validation, and a smoke check of the learning rate at the stop;
  - distinct exit codes for gate failures, crashes and fetch provenance;
  - the remaining test gaps listed in the implementation review;
  - H100 timing taken from DR3's calibration job 7709979.
