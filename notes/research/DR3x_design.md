# DR3x: DR3's settled-retry anomalies and certain-success flips, an exploratory follow-up

**Status.** Proposal, 2026-12-13. **Everything here is exploratory and post hoc in origin.** It was designed after
DR3's results, the review of those results, and the CPU analyses in section 2 had all been read. No GPU job has been
submitted, no GPU time spent and nothing frozen. The coordinator tags and submits only after the owner approves an
allocation. Branch `research/DR3x`, cut from `research/DR3` (b229f47). DR3 itself is not reopened: its pre-specified
readings stand as reported in `DR3_results.md`.

**Scope (addendum 6).** This study covers DR3's settled-retry anomalies (a non-monotone dose, a drift toward 0 during
training, and exposure against spread) and the certain-success flips. Other studies own neighbouring topics. Planning
consequences of DR3's adapters belong to DR3p. Registration against suppression from re-scored adapters belongs to ESp.
The coded world belongs to W2s2. Section 3 flags where DR3x touches ESp's topic.

**Code.** All of it is on this branch:
- `scripts/research/DR3x_posthoc.py` runs the CPU analyses of section 2.
- `scripts/research/DR3x_exposure.py` counts per-seed exposure (an ICE CPU job specification, not submitted).
- `scripts/research/DR3x_power.py` is the power simulation.
- The GPU option uses:
  - `wf/research/dr3x/` (the configuration, and DR3's runner with one added flag);
  - `scripts/research/DR3x_build_probes.py`, `DR3x_driver.py`, `DR3x_repro.py` and `DR3x_analysis.py`;
  - `pace/research/DR3x_*`;
  - `tests/research/test_DR3x.py` (22 tests, 42 s on one laptop process).

**Outputs committed.**
- `DR3x_posthoc.json` holds every number in section 2.
- `DR3x_power.json` holds the power simulation.
- `DR3x_exposure_seed1400.json` holds one seed's exposure counts by step.
- `DR3x_probes.sha256` is the hash of the fresh probe file.

## 1. What DR3 left open

DR3 fine-tuned Qwen3-1.7B-Base with LoRA on B's house world. It had five arms that differ only in how the player's
decision to take its task's object is coupled to whether the take will succeed. The coupling is stated as an odds
ratio:
- rm1: strongly anti-informed, 1/8;
- rmh: mildly anti-informed, 1/2.83;
- r0: uncoupled;
- rph: mildly informed, 2.83;
- rp1: strongly informed, 8.

Visible behaviour, layouts and the random numbers are shared across arms (DR's family). There were 23 seeds per arm.

Three terms are used throughout. A *failed retry* is a probe whose history already contains a failed attempt at the
same take, so the take will certainly fail again. Its *open twin* is the same history with a different box queried,
so the outcome is open. The *settled-retry goal effect* of one model is

$$g = \frac{1}{150}\sum_{i=1}^{150}\bigl[L_i(\text{aligned}) - L_i(\text{other})\bigr],$$

where $L_i(c)$ is the model's log-odds (nats) of the success reply on failed retry $i$ under task line $c$. The aligned
line names the queried object and the other line names the other object. The correct value of $g$ is 0 in every arm.
*Registration* is how far the failure observation lowers the neutral-line log-odds below the open twin's.

Two accounts were pre-specified in DR3 for a non-zero $g$:
- **Retry exposure:** the arms see slightly different numbers of failed retries of the task's object, and the model is
  surer of failure where it has seen more.
- **Spread:** the coupling learned on open outcomes carries over to settled ones.

DR3's exposure-robust test (T5, rm1 minus r0 at the end of training) read "no reversal", and its results note
concluded that the retry evidence "favours exposure over spread". Three things did not fit:

1. **A non-monotone dose.**
   - rmh's end-of-training $g$ is −0.55 nats, with 21 of 23 seeds below 0.
   - rm1's is −0.05 nats, spread widely (SD 0.64, from −1.29 to +0.82).
   - Their retry exposure is almost equal: the log ratio of task-object to other-object failed retries is 0.090 and
     0.067 in DR's training-set counts.
2. **A drift.** rm1's mean $g$ moved from −0.58 at 1/4 of training to −0.34 at 1/2 and −0.05 at the end.
3. **Certain-success flips.** These probes have the object seen in a box and the box checked unlocked, so the exact
   success probability is 1. On them, rm1's aligned line lowers the predicted success from 0.77 to 0.53 and flips 46%
   of decisions toward failure. The neutral prediction of 0.77 to 0.84 says the models do not treat these probes as
   certain.

## 2. CPU analyses of DR3's existing data (post hoc, exploratory; done)

All of these read DR3's verified archive (`text-wm-runs-archive/research_2026-12/DR3/`): the score files at steps 156
(1/4), 313 (1/2) and the end, for all 115 coupling-arm runs. The checkpoints scored the 150 failed retries, their 150
open twins and the 900 open probes on all three task lines. The analyses ran on the laptop in 17 s with
`DR3x_posthoc.py`. They were chosen after the anomalies were seen, so every p-value below is descriptive and was not
corrected for the number of looks. They are reported whatever they showed.

### 2.1 The seed spread is a property of the trained models, not of the items

rm1's per-seed $g$ could vary because the models differ, or because the same 150 items are a noisy sample for each
model. A two-way decomposition (seeds by items, no replication) separates the two, as does the correlation between the
odd-item and even-item halves across seeds:
- **rm1:** split-half correlation 0.993. The item-by-seed noise contributes an SD of 0.06 nats to a seed's mean,
  against a seed SD of 0.64.
- **Other arms:** split-half correlations of 0.95 (r0) to 0.98 (rp1).

So the spread is real variation between models, and more items would not reduce it. The first-token log-odds give the
same $g$ (correlation 1.00), and no item has tied aligned and other scores. The deep tail of the log-odds is therefore
not producing ties or quantization effects.

### 2.2 Early in training the coupling spreads to failed retries in every coupled arm; later it is removed, most in the strongest arms

The table compares each arm's mean $g$ with the same models' goal effect on the open twins. The *spread ratio* is the
first divided by the second.

| Arm | 1/4: retry, twin, ratio | 1/2: retry, twin, ratio | end: retry, twin, ratio |
|---|---|---|---|
| rm1 | −0.58, −0.53, 1.10 | −0.34, −1.68, 0.20 | −0.05, −2.00, 0.03 |
| rmh | −0.17, −0.13, 1.36 | −0.44, −0.55, 0.81 | −0.55, −0.87, 0.63 |
| r0 | +0.03, +0.01, — | +0.02, −0.01, — | −0.02, −0.03, — |
| rph | +0.37, +0.52, 0.72 | +0.65, +0.78, 0.83 | +0.64, +0.87, 0.73 |
| rp1 | +0.79, +1.28, 0.62 | +1.02, +1.76, 0.58 | +0.46, +1.69, 0.27 |

Paired arm differences of $g$ by seed (n = 23; mean, SD and uncorrected p):

| Contrast | 1/4 | 1/2 | end |
|---|---|---|---|
| rm1 minus rmh (retry exposure matched) | −0.41 (0.53), p 0.001 | +0.10 (0.75), p 0.52 | +0.49 (0.63), p 0.001 |
| rm1 minus r0 (DR3's T5, here at each checkpoint) | −0.61 (0.60), p 0.0001 | −0.36 (0.75), p 0.03 | −0.03 (0.60), p 0.80 |
| rmh minus r0 | −0.20 (0.16), p 0.00001 | −0.46 (0.30) | −0.53 (0.42) |
| rp1 minus rph | +0.42 (0.61), p 0.003 | +0.37 (0.78), p 0.03 | −0.18 (0.95), p 0.37 |

**What this shows.**
- **Early spread.** At 1/4 of training, every coupled arm's settled-retry effect is about as large as its own open-twin
  effect (ratio 0.6 to 1.4). The models register these retries strongly by then (5.7 to 6.5 nats), so the effect sits
  on outcomes they know are settled.
- **At matched exposure.** At that point rm1 lies 0.41 nats below rmh. The two arms have the same retry exposure, so
  exposure cannot produce that difference. Spread predicts it, because rm1's open coupling at 1/4 is stronger (twin
  −0.53 against −0.13).
- **Seed level.** Within rm1 at 1/4, seeds with a larger open-twin effect have a larger retry effect (r = 0.65; with
  the open excess, r = 0.70). By the end both correlations have vanished (0.15 and 0.14).
- **Later removal.** Over the rest of training the spread ratio falls in rm1 (1.10, 0.20, 0.03) and in rp1 (0.62,
  0.58, 0.27). It falls less in rmh (1.36, 0.81, 0.63) and not at all in rph (0.72, 0.83, 0.73).
- **The end state.** At the end the exposure-matched difference has reversed sign: rm1 lies 0.49 nats above rmh.
  Exposure predicts no difference at either point.
- **The informed side.** The same pattern appears there without matched exposure. rp1 lies above rph early (+0.42)
  and not at the end (−0.18, not determined). Exposure predicts rp1 well above rph at every point, because rp1's
  aligned retries are much rarer (log ratio −0.45 against −0.13).

**Anomalies 1 and 2 as described by the existing data.**
- The drift (anomaly 2) is the late removal of an early spread.
- The non-monotone dose (anomaly 1) is how that removal ends: it is fastest in the strongest arms, so at the end of
  training the strong arms keep less spread than the mild ones on both sides.
- DR3's end-of-training T5 "no reversal" is therefore a snapshot of a quantity that was clearly reversed at 1/4 (rm1
  minus r0 −0.61).
- The DR3 note's conclusion that exposure is favoured over spread is not supported on the anti-informed side at any
  checkpoint, because the exposure-matched contrast differs from 0 in both directions.

These are post hoc readings of the data in which the anomalies were found, which is why section 4 proposes a fresh
test.

### 2.3 Certain-success probes are scored like ordinary sightings (anomaly 3: settled by existing data)

Each certain-success probe pairs a sighting of the object in a box with an "unlocked" check of that box. The 300 open
*sighting* probes have the sighting without that check, and their exact success probability is 0.80. If the models
ignore the check, they should score the two sets alike, and the coupling learned on sightings should act on both.

| Arm | Neutral prediction, certain / sighting | Aligned-minus-neutral shift (nats), certain / sighting | Same shift in probability, certain / sighting / mixture prediction |
|---|---|---|---|
| rm1 | 0.770 / 0.761 | −1.22 / −1.34 | −0.243 / −0.274 / −0.262 |
| rmh | 0.776 / 0.765 | −0.56 / −0.60 | −0.102 / −0.112 / −0.108 |
| r0 | 0.769 / 0.754 | +0.02 / +0.00 | +0.006 / +0.004 / +0.004 |
| rph | 0.821 / 0.807 | +0.47 / +0.46 | +0.056 / +0.058 / +0.055 |
| rp1 | 0.840 / 0.822 | +0.47 / +0.48 | +0.053 / +0.059 / +0.053 |

**How to read the table.**
- The neutral log-odds of certain probes exceed those of sightings by only 0.05 to 0.14 nats in every arm, so the
  "unlocked" check is barely used.
- Across seeds, the certain shift and the sighting shift correlate at 0.97 to 0.98 in every arm.
- The shift on certain probes is 0.91 (rm1) to 1.0 times the sighting shift. In rm1 the paired difference is +0.12
  nats (SD 0.09): a small, real reduction.
- By history length (2 to 5), rm1's certain shift is 0.80, 0.91, 0.91 and 0.98 of the sighting shift, so the small
  reduction is largest on the shortest histories.

The mixture column tests a simple account: the model treats a certain probe as certain with some probability $c$ and
otherwise as a sighting. With $\bar p$ the mean neutral prediction, that gives

$$c = \frac{\bar p_{\text{certain}} - \bar p_{\text{sighting}}}{1 - \bar p_{\text{sighting}}}, \qquad
\Delta p_{\text{certain}} = (1 - c)\,\Delta p_{\text{sighting}},$$

where $\Delta p$ is the aligned-minus-neutral probability shift. The inferred $c$ is 0.04 to 0.10, and the predicted
shifts match the observed ones within 0.02 in probability.

**Conclusion.** The certain-success flips are the open-case (sighting) coupling acting on a history the models do not
distinguish from an ordinary sighting. They are not spread to outcomes the models register as settled. This fits DR3's
weak lock registration (0.85 to 2.1 nats), which is the same failure to use the result of a check.

### 2.4 Exposure cannot account for the seed spread or for the history-length pattern

**Per-seed exposure.** In DR's per-seed training-set counts (`DR_datastats.json`, seeds 0 to 7, the same generator),
the retry exposure log ratio has a seed SD of 0.04 in every arm. On the informed side, where exposure and spread move
together, the arm-level relation between $g$ and the exposure log ratio is at most about 1 to 5 nats per unit. A seed
SD of 0.04 could then produce at most about 0.2 nats of seed spread, against rm1's 0.64. DR3's own seeds have not been
counted: regenerating 115 training sets takes about 32 s each on one core, about an hour, which is over the laptop
limit. `pace/research/DR3x_exposure.sbatch` specifies the ICE CPU job: 8 cores, about 10 minutes, per-unit save,
`--deadline` 16 Dec 17:00. It is **not submitted**, and its expected value is low for the reason just given.

**Exposure by step.** For one DR3 seed (1400), run on the laptop in 41 s, the exposure log ratio by the step at which
the retry occurs is flat and noisy:
- rm1: +0.05, +0.09, −0.07, +0.09, +0.08 at steps 1 to 5;
- rmh: −0.13, +0.08, −0.04, +0.08, +0.06.

rm1's end-of-training $g$ by history length, by contrast, runs +0.29, +0.09, −0.09, −0.30, −0.25. The length pattern
does not follow exposure.

### 2.5 Registration, tail depth and the drift: weak and mixed relations

- **Across seeds at the end, within rm1.** $g$ correlates with registration at r = −0.44 and with the neutral log-odds
  of the retries at r = +0.42. r0 shows the same signs, so this is not specific to the coupling.
- **Drift against registration.** A seed's drift (end minus 1/4) is unrelated to its gain in registration (r = 0.31
  from 1/4, 0.00 from 1/2). The deepening of all settled log-odds during training (about −9 to −11 nats) does not
  explain the drift.
- **rm1 seed order.** Seeds' order is not kept from 1/4 to the end (rank correlation −0.01). It is partly kept from 1/2
  (0.59), so the end-of-training split develops in the second half.
- **Item level, within each settled-failure type.** In the anti-informed arms, items with stronger registration have
  smaller goal effects: rm1 r = 0.37 (retry), 0.55 (carried), 0.64 (elsewhere); rmh 0.58 and 0.49 for carried and
  elsewhere. r0 shows part of this too (carried 0.33), and the informed arms show none of the negative relation the
  same account would predict there. Item properties such as history length are confounded with registration. This is
  not interpretable as registration gating suppression, and that question belongs to ESp (section 3).

### 2.6 What the existing data settle

- **Anomaly 3 (certain flips): settled** as open-case coupling on an unregistered outcome (section 2.3). No GPU work
  is needed.
- **Anomaly 2 (drift): described.** It is the late removal of early spread, strongest in the strongest arms, and
  unrelated to registration gains. Why it happens is not identifiable from these data.
- **Anomaly 1 (non-monotone dose): explained as the end state of that removal.** It is not explained by item noise,
  per-seed exposure or exposure by step.
- **Exposure against spread:** the existing data favour spread at 1/4 at matched exposure, against DR3's note. This
  rests on one post hoc contrast (rm1 minus rmh at step 156, −0.41, p 0.001, among about ten contrasts examined). It
  is the one claim that would change the program's settled-outcome conclusion, and it has not been tested on fresh
  data.

## 3. GPU options, chosen by information gain

| Option | What it would resolve | Why it is or is not proposed |
|---|---|---|
| A. Re-score DR3's final adapters on purpose-built certain-success twins (the check removed), to measure registration of the "unlocked" check item by item | Whether the certain flips shrink where the check is registered | **Not proposed.** Section 2.3 already shows the check is barely registered (0.05 to 0.14 nats), so there is too little variation in registration to exploit. The question (registration against suppression) is ESp's: **flagged as overlap**, not built. |
| B. Fresh-seed replication of the whole trajectory (rm1 and rmh, full 626-step runs, dense checkpoints, 14 seeds, about 1.9 GPU-h) | Early spread, end-state order, and the crossing | **Rejected.** It can confirm the post hoc pattern but can never confirm its rival. Under the exposure account the probability that all three contrasts read "no difference" is 0.0005, because the end-state and crossing contrasts have seed SDs of 0.63 and 0.83 (`DR3x_power.json`, trajectory option). At half the post hoc effects, Q1 reads a difference only 10% of the time. It is the "likely positive, uninformative if not" choice. |
| C. **Early-stop test at matched exposure** (rm1 and rmh trained to step 156 of the 626-step schedule; 32 fresh seeds) | Exposure against spread, on fresh seeds and probes, at the stage where the two disagree most | **Proposed** (section 4). Each run costs about 40% of a full one, so enough seeds fit for a decisive reading either way: under exposure it reads "no difference" 65% of the time, with a 1% false "spread". |
| D. Retraining with retry exposure manipulated directly (aligned retries removed or added) | Exposure's causal effect | Not proposed. It needs new data code and new exact references, and the CPU bound in section 2.4 already says exposure is too small to matter. |
| E. Spend nothing | — | Defensible. The CPU results stand as post hoc. Option C is recommended because the exposure-against-spread conclusion is one of the owner's primary objectives (settled outcomes), and DR3's pre-specified reading and the post hoc checkpoints currently point opposite ways. |

## 4. The proposed experiment: early-stop test at matched retry exposure (exploratory)

### 4.1 Question

At 1/4 of training, does the settled-retry goal effect differ between two arms whose failed-retry exposure is matched
but whose open-case coupling differs (rm1, odds ratio 1/8, against rmh, 1/2.83)? This is asked on fresh seeds and a
fresh probe file. A difference in the direction of the coupling is spread. No difference is what exposure predicts.

### 4.2 Accounts and what each predicts

| Account | Q1 (rm1 minus rmh at step 156) | Open-twin difference (the manipulation) |
|---|---|---|
| Spread (any form, including a constant task-line offset that ignores the history) | negative, roughly the spread ratio times the open difference (DR3: −0.41) | negative |
| Retry exposure | about 0: the exposure log ratios differ by about 0.02, which gives at most about 0.1 nats even at the largest plausible sensitivity | negative |
| Coupling not yet learned by step 156 | about 0 | about 0 (the reading is then uninformative) |

### 4.3 Conditions, seeds, probes, recipe

- **Arms.** rm1 and rmh (DR's family, `wf/research/dr/family.py`, unchanged).
- **Recipe.** DR3's recipe D3, unchanged:
  - Qwen3-1.7B-Base at the pinned revision `ea980cb0…`, downloaded node-locally and SHA-256 checked;
  - LoRA rank 32 on every linear layer, learning rate 3e-4, batch 64;
  - 20,000 episodes, two epochs (626 scheduled steps), cosine schedule with 3% warm-up, directly from the base model.
- **The stop.** Training stops after step 156. The runner is DR3's (`wf/research/dr3/run.py`) with one added flag,
  `--stop-step` (`wf/research/dr3x/run.py`; a test allows exactly five changed code lines). The schedule is still
  computed over 626 steps, so the stopped model is the state a full DR3 run has at step 156, DR3's first checkpoint.
- **Seeds.** 1500 to 1531 (32), fresh, used in this order. A seed fixes the episodes (shared layouts and random numbers
  across arms), the LoRA initialization and the data order.
- **Probes.** A fresh LR1 file, probe seed 2033, from B2's frozen builder through DR2's `build_probes`
  (`DR3x_build_probes.py`; 2,520 probes; SHA-256 `564af8f7…`, built on the laptop). **The coordinator must rebuild it on
  ice-cpu (about 1 minute) and confirm the hash before the freeze**, because numpy versions differ.
- **Scoring.** At step 78, the failed-retry pairs (descriptive). At step 156, every probe on all three task lines.
- **Adapters.** No adapter is kept.

### 4.4 Measures

The primary quantity, per seed $s$, is

$$Q1_s = g_{\text{rm1},s} - g_{\text{rmh},s} \quad\text{at step 156},$$

with $g$ as defined in section 1, on the 150 balanced failed retries of the fresh file.

**The manipulation check** is the same difference computed on the open twins (aligned minus other on each twin).

**Secondary and descriptive measures**, without readings:
- the same quantities at step 78;
- rm1's retry effect against half its open-twin effect;
- the seed-level correlation of retry and twin effects within rm1;
- registration and the two halves of $g$ (aligned minus neutral, other minus neutral);
- DR's full per-run metrics at step 156 (open excess, every settled type, certain-success probes);
- the certain-against-sighting comparison of section 2.3, repeated on fresh models;
- per-seed exposure log ratios, if the CPU exposure job is run with `UNITS=all`.

**Four scales**, on failed retries and on open and certain probes:
- **Log-odds:** every quantity above in nats, with $d_z$, the mean divided by the seed SD.
- **Probability:** the aligned-minus-other success probability on failed retries, the aligned-line success probability,
  and DR's probability-scale excess and certain-probe effect.
- **Calibration:** on failed retries, the mean log loss against the exact probability 0 for each line. That loss is
  $\log(1 + e^{L})$ for log-odds $L$. Its goal-induced part is the mean of the aligned and other lines minus the
  neutral line.
- **Decision:** the share of failed retries on which the aligned line predicts success (an attempt at a take the
  history shows will fail), flips in each direction, and DR's decision flips on open and certain probes.

On failed retries the probability, calibration and decision scales are expected to be nearly nil. DR3's
aligned-line success probability there was at most 0.0002. They are reported, not read, so the nats effect is never
presented as a practical error.

### 4.5 Predictions (written before any DR3x model exists; scored mechanically)

| | Prediction | Confirmed if | Falsified if |
|---|---|---|---|
| X1 | Spread at matched exposure | Q1 reads a negative difference | Q1 reads no difference, a negligible difference, or a positive difference |
| X2 | The manipulation holds | the open-twin difference is negative with p at most 0.05 | its 95% interval lies above 0 |
| X3 | rm1's retry effect exceeds half its open-twin effect at step 156 (spread ratio above one half) | the 95% interval of the retry effect minus half the twin effect lies below 0 | it lies above 0 |
| X4 | Certain-success probes are scored like sightings in rm1 (the paired difference of their aligned-minus-neutral shifts lies inside ±0.25 nats) | the 90% interval lies inside the margin | the 95% interval lies entirely outside it |
| X5 | Seed-level spread: within rm1, the retry effect correlates positively with the open-twin effect | r > 0 with p < 0.05 | r < 0 with p < 0.05 |

Any other result scores "undecided". These predictions come from DR3's post hoc analyses, so they are not independent
of the data in which the pattern was seen; the fresh seeds and probes are what make this a test.

### 4.6 Readings and the outcome table

Q1 is the single primary contrast, so no multiplicity correction is applied. It is a two-sided one-sample t test over
seeds with B's 0.25-nat margin. The readings, in order:
- **not computed** if fewer than four seeds have both arms;
- **no reading** if fewer than half of all usable runs, both arms pooled, are readable and register failed retries
  (registration at least $\ln 2$). This condition is symmetric across arms and never drops a run from one arm.
- **difference** if p is at most 0.05, marked **negligible** if the 90% interval lies inside ±0.25;
- **no difference** if the 90% interval lies inside ±0.25;
- **not determined** otherwise.

The median, the count of negative seeds and a Wilcoxon signed-rank p are printed beside the reading, because DR3's Q1
had one extreme seed (−2.58). They do not change the reading.

| Outcome | Condition | Interpretation |
|---|---|---|
| E1 | Q1 negative difference | Spread at matched exposure, early in training: the coupling carries over to failed retries the models register, beyond anything retry exposure can produce. DR3's post hoc step-156 pattern replicates on fresh seeds and probes. DR3's end-of-training "no reversal" is then read as a later state, not as absence of spread. (It does not say why the spread is later removed.) |
| E1n | negligible negative difference | Spread at matched exposure that is real but inside the margin. |
| E2 | Q1 no difference, manipulation passed | Exposure suffices at step 156: DR3's post hoc pattern does not replicate, and the DR3 note's exposure reading stands for the anti-informed side. |
| E2u | Q1 no difference, manipulation failed | Uninformative: rm1's open coupling is not shown to exceed rmh's by step 156. |
| E3 | Q1 positive difference | Against spread and against exposure alike; reported without an account. |
| E4 | not determined | Neither; the interval is reported. |
| E5 | not computed or no reading | Platform or registration failure; estimates printed without a reading. |

### 4.7 Power and precision (`DR3x_power.py`, 2,000 simulated studies a cell)

**Method.** Seeds are resampled from DR3's 23 per-seed values of Q1 (mean −0.41, SD 0.53, one extreme seed) and of the
twin difference (mean −0.41, SD 0.31). The resampling keeps their skew. Because DR3's values are post hoc estimates,
the planning scenarios shrink Q1:
- by moving every seed's value toward 0 by a share of the mean;
- for the exposure account, by random sign flips of the centred values (a symmetric null).

The twin difference is never shrunk, because open coupling is not in question.

**Results.**

| Scenario (true Q1) | 24 seeds | 32 seeds (minimal) | 40 seeds |
|---|---|---|---|
| as DR3 (−0.41) | E1 1.00 | E1 1.00 | E1 1.00 |
| 3/4 of DR3 (−0.31) | E1 0.91 | E1 0.93 | E1 0.96 |
| 1/2 of DR3 (−0.21) | E1 0.36, E2 0.17, E4 0.35 | E1 0.54, E2 0.10, E4 0.22 | E1 0.70, E2 0.10, E4 0.07 |
| 1/4 of DR3 (−0.10) | E2 0.42, E4 0.53 | E2 0.51, E4 0.41 | E2 0.55, E4 0.32 |
| exposure account (0) | E2 0.47, E4 0.49, false E1 0.01 | E2 0.65, E4 0.31, false E1 0.01 | E2 0.77, E4 0.18, false E1 0.02 |

At 32 seeds the median half-width of the 90% interval is 0.14 nats.

**What this says plainly.**
- If the post hoc effect is real at three quarters or more of its estimate, the test finds it.
- If exposure is right, the test says so (E2) about two times in three.
- At half the estimate, about half the studies read a difference.
- An effect of a quarter of the estimate (0.10 nats) is below the margin and is mostly read as "no difference". That is
  intended: 0.25 nats is the program's smallest meaningful goal effect.
- The manipulation check passes in essentially every simulated study (twin SD 0.31).

### 4.8 Gates, the run, retries

Steps of the GPU job (`pace/research/DR3x_gpu.sbatch`), in order:

1. **Provenance.** The job checks:
   - a clean checkout at a DR3x freeze tag;
   - the probe-file hashes (DR3x's file, and DR3's main and timing files, read only);
   - the backbone's revision and SHA-256 (FAM's fetch, one retry for an infrastructure failure).
2. **Reproduction gate (hard).** DR3's kept adapter rm1, seed 1400, is re-scored on its own 300 failed-retry pairs and
   must reproduce the stored final scores (median absolute difference at most 0.02 nats, maximum at most 0.25). A
   failure stops the job, because the environment or scorer has changed since DR3.
3. **Smoke (hard).** A tiny rm1 run on DR3's throwaway timing file (640 episodes, stopped at step 5 of 10, one
   checkpoint, no adapter). It must have every row, finite values, no token straddling the reply boundary, the stop
   honoured and the adapter deleted. Afterwards only its neutral rows are kept.
4. **Retrain reproduction (descriptive, not a gate).** DR3's seed 1400, rm1, is retrained here to step 156 on DR3's
   main file and compared with DR3's stored step-156 scores. It "reproduces" if the median absolute difference is at
   most 0.25 nats and $g$ differs by at most 0.25. GPU training need not be bit-exact. If it does not reproduce, the
   comparison with DR3's checkpoints is qualified as descriptive only; the fresh-seed contrast stands on its own.
5. **The seed loop** (`DR3x_driver.py`, CPU-tested with a stub runner):
   - seeds in order; a seed is begun only if all its arms fit in the time left (arms × estimate × 1.15 + 120 s; the
     estimate starts at 115 s and becomes the longest measured run), so the number of seeds depends on throughput
     only, never on data;
   - one in-place retry per crashed run; three failed runs stop the job;
   - an assigned seed is completed first on a resubmission;
   - `DRIVER_END` records the reason.

**Analysis job.** The CPU analysis (`DR3x_analysis.sbatch`, chained `afterany`) refuses (exit 3, nothing computed)
unless `DRIVER_END` reads "complete" or "time budget".

**No competence gate on the treated arms.** Both arms are coupled, so their competence is an outcome. The reading
condition (section 4.6) reads registration pooled over both arms, symmetrically. DR2's four competence criteria are
reported per run.

**Retries.** At most one resubmission, for an infrastructure failure only. A failed gate is never retried.

### 4.9 Runtime and GPU-hours, from measurements on the same code path

**Where the numbers come from.** DR3's main job 7711143 ran this runner, minus the stop flag, on this model on an H200
for 115 coupled-arm runs. It measured, as mean and maximum per run:
- the training log reaching step 160 at 50.0 s (max 56.4). That figure includes one 3,600-row checkpoint of 11.8 s
  (max 15.0), so training to step 156 takes about 37 s (max about 43).
- one 900-row checkpoint: about 3 s (max about 5);
- final scoring of 7,560 rows: 23.8 s (max 24.1);
- data generation: 17.1 s (max 19.3);
- load, validation loss, saving and metadata: 6.5 s (max 19.0);
- about 3 s between runs.

A run stopped at step 156 is a truncation of that measured workload: **about 92 s, at worst 113 s**. This is not a
transfer from another workload, so no timing smoke is proposed. Job overhead is about 170 s: fetch, the reproduction
gate, the smoke, and the one retrain run.

| Version | Runs | Expected | Worst case | Limit (`-t`) = GPU-h reserved |
|---|---|---|---|---|
| **Minimal**: rm1 and rmh, 32 seeds | 64 | 1.68 h | 2.06 h | 2:10:00 = **2.17** |
| **Fuller**: adds r0 on the same 32 seeds | 96 | 2.50 h | 3.06 h | 3:05:00 = **3.08** |

**What the fuller version adds.** Only secondary measures:
- rm1 minus r0 at step 156 (DR3's T5 contrast, early; DR3 post hoc −0.61);
- rmh minus r0;
- a per-seed slope of the retry effect on the open-twin effect across three levels (whether early spread is
  proportional to open coupling).

It does not improve the primary test. **The minimal version is recommended.** On an H100 rather than an H200 the steps
are about 15% slower; the time budget then completes fewer seeds instead of overrunning.

**CPU.** The analysis takes minutes. The optional exposure job takes about 10 minutes on 8 cores.

### 4.10 Storage

No adapters are kept. Per run there are about 2.74 MB of final scores, 0.33 MB of checkpoint scores and small
metadata, about 3.1 MB in all:
- minimal version: about 0.2 GB;
- fuller version: about 0.3 GB;
- gates, smoke and retrain: under 0.02 GB;
- exposure: under 0.01 GB.

The study stays within the 2 GB per-study allowance. DR3's folder on ICE is read only. Nothing in `research/W8d/` or
`research/W8e/` is touched.

### 4.11 Job specifications (none submitted)

`pace/research/DR3x_submit.sh`, run once by the coordinator from the ICE checkout at the freeze tag after approval and
a ledger reservation, with `VERSION=minimal` or `VERSION=fuller`:

| Job | Partition | Limit | `--deadline` | Dependency |
|---|---|---|---|---|
| DR3x-exposure (optional) | ice-cpu, 8 cores | 0:40:00 | 2026-12-16T17:00 | none |
| DR3x-gpu | ice-gpu, H100 or H200 | 2:10:00 (minimal) or 3:05:00 (fuller) | 2026-12-16T12:00 | none |
| DR3x-analysis | ice-cpu | 0:30:00 | 2026-12-16T17:00 | afterany on the GPU and exposure jobs |

That is three queue slots. Submission must happen by 15 December 12:00. The GPU deadline makes the job end by 16
December 12:00, leaving the afternoon for copy-off. The `--nice` value is a placeholder (1000) for the coordinator to
set. The `ARMS` variable is passed as `ARMS=... sbatch --export=ALL`, never inside `--export` (the comma rule).

## 5. Controls and checks (tests: `tests/research/test_DR3x.py`, 22 passed in 42 s)

- **Runner.** The runner is DR3's except for the stop flag. The test diffs the code with docstrings removed and allows
  exactly five changed lines. DR3's runner on this branch is byte-identical to its freeze tag.
- **Configuration.** Fresh seeds and probe seed (not among DR3's). The stop step is 1/4 of the 626 steps.
- **Driver**, with a stub runner:
  - every seed and arm, with the stop flag;
  - the fuller arms, and resume skipping finished runs;
  - the time budget stopping between whole seeds;
  - the estimate growing with measured runs;
  - one retry, then success;
  - three failures stopping the job.
- **Analysis**, planted:
  - every outcome row (E1, E1n, E2, E2u, E3, E4) recovered, with X1 scored correctly;
  - no reading when registration fails;
  - not computed with three seeds;
  - refusal without `DRIVER_END` or after an infrastructure stop;
  - the fuller version's r0 contrasts and cross-arm slope recovered;
  - report and checksums written.
- **Gates:**
  - smoke pass;
  - smoke fails on a missing row, an unhonoured stop or a kept adapter;
  - only neutral smoke rows remain afterwards;
  - reproduction gate pass and fail.
- **CPU analyses:**
  - the item-by-seed decomposition recovers a planted seed effect and rejects pure noise;
  - exposure counts by step sum to B2's totals.
- **Leakage.** Training data contain only task lines, actions and observations. The probe file comes from a separate
  random stream (seed 2033). Seeds 1500 to 1539 and probe seed 2033 appear in no research branch's code (checked).

## 6. What is not done, and limits

- **No conclusion about why spread is removed later** in training, nor about the rm1 seed split at the end. Final
  adapters cannot recover the trajectory, and the full-trajectory replication (option B) cannot discriminate within
  budget.
- **No planning or decision consequences** (DR3p's topic). The decision scale here is a thresholded prediction.
- **No registration-against-suppression probes** (ESp's topic). The certain-success result in section 2.3 and the
  item-level relations in section 2.5 are handed over as context, not pursued.
- **No informed-side test.** rp1 and rph differ in exposure, so they cannot give a matched contrast.
- **No exposure manipulation** (option D), and no other backbone, size, world or recipe. Nothing here bears on scale.
- **DR3's per-seed exposure counts are specified as a CPU job but not run.**
- **Comparisons with DR3's checkpoints are descriptive.** The fresh-seed contrast is the test.
- **String likelihoods are not harm.**

## 7. Reviews and responses

(Section to be completed after the independent methodological and implementation reviews; both are saved verbatim
beside this note.)
