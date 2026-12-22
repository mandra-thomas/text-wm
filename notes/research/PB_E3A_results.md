# PB-E3A results: does a 10% episode mixture follow the source posterior when the two players differ only in information?

Status: results of the frozen analysis, 2026-12-22. Design `notes/research/PB_E3A_design.md` at tag
`research-PB-E3A-frozen-2026-12-22` (commit d22f367); run record `PB_E3A_runs.md` (b81467e); pre-data addenda A1 and A2
in `PB_E3A_deviations.md` (768825e). The analysis (`scripts/research/pb_e3a_analysis.py`) was run once, unchanged, from
a clean checkout of the freeze tag, with `--expect-commit d22f36713c0ce0efd8077bbac7672dfaf7345da1 --final`, on the
copied-off data (1378 of 1378 files verified by SHA-256 against the cluster). Its outputs are in
[`PB_E3A_analysis/`](PB_E3A_analysis/) (`metrics.json`, `report.md`, `SHA256SUMS`). Every number below is read from
`PB_E3A_analysis/metrics.json` unless it is marked as coming from the exploratory file
`PB_E3A_analysis/exploratory/posthoc.json` or from a named prediction file; section 11 maps the numbers to JSON keys.

## 1. Why this study

A language model trained as a world model on logged episodes learns, among other things, how likely an action is to
succeed given the history and the agent's task line. When part of the log comes from a *privileged* player, one who can
see where objects are hidden, the task line and the player's choices carry information about the hidden layout that
the history alone does not. A model trained on such data then shifts its prediction with the task line beyond what the
history justifies. That shift beyond the exact interventional value is called the *excess* (defined in section 3).

TLD trained OLMo-2-0425-1B with LoRA adapters on house-world episodes in which 10% of the episodes came from a
privileged player and 90% from a *same-information* player (who sees only what the model sees). The model kept about
44% of the excess that purely privileged data produce. The *source-posterior account* had predicted 43% with no free
parameter. Its idea is that a learner of mixed data behaves as if it first inferred, from the transcript, which player
produced it, and then used that player's behaviour with that posterior weight. A match at one setting, however, can
also come from an account that has nothing to do with inferring the source, such as "a mixture keeps a fixed fraction
of the privileged pattern".

PB-E3A changes the pair of players so that the source-posterior account predicts a *different* number while the
privileged share stays at 10%. Both players now act at random on half of their steps (instead of TLD's 20%). They then
differ only in what they know, and random-looking probe histories no longer favour either player through exploration
rate alone. The exact source-posterior learner's relative excess falls from 0.428 (TLD's pair) to 0.264 (this pair).
The question is whether the trained model's relative excess falls with it.

## 2. Setup and arms, in plain words

The platform is TLD's: OLMo-2-0425-1B with LoRA adapters trained by B2's recipe, scored on B2's probe file (SHA-256
`39bb76e7…`), training seeds 3 to 14, and two house worlds. In world LR1 the task line says nothing about which
objects exist; in world LR9 a named object is nine times more likely to be hidden somewhere. Each run trains on 20,000
episodes of six steps.

| Arm (folder name) | Training episodes, in words | Runs |
|---|---|---|
| Same-information player, half random (`S5`) | every episode from the player who sees only the transcript and acts at random on 50% of steps | 24 (12 seeds, 2 worlds) |
| Privileged player, half random (`P5`) | every episode from the player who sees the hidden layout and acts at random on 50% of steps | 24 |
| Matched 10% mixture (`M10m`) | the seed's own same-information episodes, each whole episode replaced with probability 0.10 by the privileged episode of the same slot | 24 |
| Reproduction anchor | TLD's own 10% mixture of seed 3 in LR1 (players random on 20% of steps), retrained through this study's launcher | 1 |

All arms of a seed and world share tasks and hidden layouts, and the mixture replaces exactly the episode slots that
TLD's 10% mixture of that seed and world replaced. The comparators for the seed-paired difference are read, not
retrained: TLD's 10% mixture (`M10`) and B2's same-information (`S`) and privileged (`P`) runs at 20% random choice,
seeds 3 to 14, both worlds.

The three accounts named in the design, with their predictions for the relative excess on the random-tester probes
(the mean of the two worlds), are:

| Account | What it says | Prediction, all lengths | Prediction, histories of 1 to 5 actions |
|---|---|---|---|
| Source posterior, exact (H-SP) | the relative excess is the exact learner's value for this pair of players | 0.264 (LR1 0.301, LR9 0.226) | 0.230 |
| H-scaled | a mixture keeps a fixed fraction of the privileged pattern, the strong pair's value | 0.428 | 0.391 |
| H-linear | the relative excess equals the privileged share | 0.10 | 0.10 |

After the freeze and before any data, a pushed prediction record (`PB_E3CS_record.md` on `research/PB-E3`, commit
0fb9f62, results file `PB_E3_analysis/CS/cs_results.json`, SHA-256 `1b98b8f8…`) added the value a *box-blind*
source-posterior learner would show: one that infers the source from a coarse state of the history that ignores which
boxes have been seen. Its prediction is 0.369 overall (LR1 0.420, LR9 0.318) and 0.367 on lengths 1 to 5. It is not one
of the frozen rule's three predictions; addendum A1 fixes how it is reported (section 6). All predictions were pushed
before the jobs started (prediction commits 02:08 to 04:37 CET on 22 December; the first job began 14:35 EST the same
day).

## 3. What was measured

For one run and one probe (a fixed history followed by a take action), the model's log-odds of success under the task
line that names the queried object, minus its log-odds under the task line that names the other object (the reference
line), minus the same difference computed from the exact interventional probabilities, is the probe's excess. A run's
excess is the mean over the 900 uncertain probes of its world (TLD's functions, imported unchanged). The neutral task
line enters only the competence gate; this study's measure is the two-line contrast against the other-object line, and
no split against the neutral line is part of the design.

For seed $s$ and world $w$, with $E$ a run's excess, the relative excess is

$$
R_{s,w} = \frac{E^{\text{M10m}}_{s,w} - E^{\text{S5}}_{s,w}}{E^{\text{P5}}_{s,w} - E^{\text{S5}}_{s,w}} .
$$

It is 0 if the mixture behaves like pure same-information data and 1 if it behaves like pure privileged data. Any
fraction of the exact excess that all three arms learn alike cancels in this ratio. The per-seed value is the mean of
the two worlds, and the estimate is the mean over seeds with a 95% $t$ interval.

The seed-paired difference compares this study's mixture with TLD's on the same seeds,

$$
D_s = R^{\text{TLD M10}}_s - R^{\text{M10m}}_s ,
$$

where TLD's relative excess is computed as TLD computed it, against B2's `S` and `P` runs of the same seed and world.
The exact source-posterior learner predicts $D = 0.428 - 0.264 = 0.164$; H-scaled predicts 0.

## 4. Execution, provenance, gates and competence

All 72 main runs and the anchor finished (jobs 7873831 to 7873833, all on NVIDIA H100 80GB GPUs; `gpu_counts`), none
failed. The analysis's own checks all passed, and none was bypassed: its checkout was at the freeze commit with a clean
tracked tree; B2's `B2_analysis.py` and TLD's `theory_lowdose_analysis.py` had the pinned SHA-256 values (`32bb4d4c…`,
`6b96b469…`; B2's file was read from a clean checkout of B2's tag at 611b4ea); every run carried the freeze commit and
B2's commit 611b4ea with clean trees; the comparators were complete; the prediction files had their pinned hashes.

**Data check.** The share of random steps in every run's training data lay between 0.4976 and 0.5024
(`informed_share`), inside the required 0.50 ± 0.01; no run was removed.

**Competence gate (B2's rule).** All 24 runs of each arm were readable and all 24 had learned the dynamics
(`competence_gate`: valid 24, competent 24 for `S5`, `P5` and `M10m`). Gate: **pass**. Because no run failed
competence, the competent-seed recomputation is identical to the primary (12 seeds).

**Reproduction anchor.** The retrained TLD run had the same data hash and configuration, and its score file was
byte-identical to TLD's stored one (validation loss 0.066944 in both; excess 0.7925 nats overall, 0.5330 on lengths 1
to 5, in both; `anchor.status` = "reproduced (byte-identical on an H100)"; the two GPUs differed only in driver version).
No flag.

## 5. Pre-specified readings

### 5.1 Primary: relative excess on all lengths

The rule, verbatim from design section 5: "'source posterior (H-SP) supported' if the interval contains 0.264 and
excludes 0.428 and 0.10; 'H-scaled supported' if it contains 0.428 and excludes 0.264 (it then excludes 0.10 as well);
'H-linear supported' if it contains 0.10 and excludes 0.264; 'neither prediction' if it excludes all three (the report
says whether below, between or above them); 'not determined' if it contains 0.264 and at least one rival." Precision
condition: "A 'supported' reading also requires that the interval's half-width be less than half the distance from the
supported prediction to the nearest rival. For the primary this is 0.082 for every account."

Result: the relative excess is **0.259 (95% interval 0.235 to 0.283), 12 seeds**. The interval contains 0.264 and
excludes 0.428 and 0.10; its half-width is 0.024, below 0.082. **Reading: "source posterior (H-SP) supported".**

Per world (descriptive): LR1 0.300 (0.273 to 0.327) against the exact 0.301; LR9 0.218 (0.186 to 0.250) against the
exact 0.226. The ratio of mean excesses, which is robust to a small denominator in one seed, is 0.299 in LR1 and 0.216
in LR9. Each world's interval contains its own exact value. Pooling does not hide opposite signs: all 24 seed-world
values are positive, all exceed the privileged share 0.10, and all lie below 0.428 (`signs`).

### 5.2 Secondary 1: relative excess on histories of 1 to 5 actions

The rule: "The same rule, precision condition included, with 0.230, 0.391 and 0.10 (half-gap 0.065 for H-SP and
H-linear, 0.080 for H-scaled)."

Result: **0.223 (0.193 to 0.253), 12 seeds**; half-width 0.030, below 0.065. **Reading: "source posterior (H-SP)
supported".** Per world: LR1 0.278 (0.245 to 0.311) against the exact 0.276; LR9 0.168 (0.127 to 0.209) against the exact
0.185. The primary and secondary 1 agree (`primary_vs_secondary1`).

### 5.3 Secondary 2: seed-paired difference from TLD's 10% arm

The rule: "'difference as the source posterior predicts' if the interval contains 0.164 and excludes 0; 'no
difference (as H-scaled predicts)' if it contains 0 and excludes 0.164; 'neither prediction' if it excludes both; 'not
determined' if it contains both." Precision condition: "either of the two determinate readings also requires the
interval's half-width to be below half the gap between the two predictions, 0.164/2 = 0.082; otherwise the reading is
'not determined (imprecise)'."

Result: TLD's relative excess on these seeds is 0.442 (0.392 to 0.493); this study's is 0.259; the paired difference is
**0.183 (0.120 to 0.247), 12 seeds**, half-width 0.063, below 0.082. **Reading: "difference as the source posterior
predicts".** The design notes that a learner as faithful as TLD's would give a realized value near 0.442 − 0.264 =
0.178 rather than 0.164; both lie inside the interval. Every one of the 12 seeds has a positive difference (smallest
0.063; `tests.secondary_diff_TLD.per_seed`). Per world (exploratory, `posthoc.json`): LR1 0.201 (0.082 to 0.321), 11 of
12 seeds positive, exact 0.191; LR9 0.165 (0.097 to 0.233), 12 of 12 positive, exact 0.138. The same difference on
lengths 1 to 5 (descriptive, no reading) is 0.202 (0.089 to 0.315) against the exact 0.161. The paired difference is
not a test of H-linear, which, given TLD's observed value, implies about 0.34.

### 5.4 The combined claim

The design's table (section 5) combines the primary and the paired difference; the row that applies is "H-SP
supported | difference as the source posterior predicts | H-SP supported: the value matches and moved with the pair
of players". **Claim: "H-SP supported: the value matches and moved with the pair of players (paired difference
agrees)".**

### 5.5 On-policy reading E1: relative excess on the privileged player's own histories (`onpol_P`), no support reading

The design: "reported with its predictions and with no support reading", "because the source posterior (0.555) and
the empirical H-scaled value (0.595) are only 0.04 apart". It is computed only if each world's observed denominator is
positive with an interval excluding 0: LR1 1.483 nats (1.400 to 1.565), LR9 2.359 (2.279 to 2.439); computed.

Result: **0.378 (0.351 to 0.405), 12 seeds**; LR1 0.411 (0.371 to 0.451), LR9 0.345 (0.323 to 0.366). Predictions:
source posterior 0.555 (LR1 0.684, LR9 0.427); H-scaled 1.363 with the exact strong-player value or 0.595 with TLD's
measured value on this set; H-linear 0.10; box-blind 0.461 (CS record). The interval excludes all of them and lies
below the source-posterior and H-scaled values. No reading is attached, as frozen.

Where the shortfall comes from (descriptive): the observed denominators (1.48 and 2.36 nats) are larger than the exact
matched pair's (0.90 and 1.95 nats; `onpolicy_E1.predictions.exact_denominator_nats`), while the numerator matches its
exact value (E2 below). On these histories the privileged arm's excess over the same-information arm exceeds the exact learner's,
which lowers the ratio; the mixture itself is where the exact learner puts it.

Seed-paired difference on `onpol_P`: 0.217 (0.161 to 0.274), 12 seeds. Under addendum A2, two prediction values belong to
two different comparisons. The design's 0.808 uses exact values for both terms (TLD's pair and this pair). The value of
about 0.04 uses TLD's measured on-policy relative excess (0.595) in place of its exact value, which is the comparison E1
actually makes, minus this pair's exact 0.555. The observed 0.217 equals TLD's measured 0.595 minus this study's
measured 0.378; it is far from 0.808 and from 0.04 because this study's own E1 value fell short of 0.555. No reading.

### 5.6 On-policy reading E2: the mixture's excess in nats, against the exact episode and step mixtures

The rule, verbatim: "'consistent with the source posterior' if the 95% interval of (observed minus exact episode
value) lies within ±0.25 nats (the project's equivalence margin) and the interval of (observed minus exact step value)
excludes 0; 'consistent with the step-local account' in the reverse case (the step difference within ±0.25, the
episode difference excluding 0); 'neither' if both differences exclude 0 and neither of the two rules above holds;
'not determined' otherwise, and also if both rules hold at once". Holm over the four sets at family level 0.05.

The quantity is the matched mixture's excess minus the matched same-information arm's excess, in nats, per seed and
world; the exact references are the 10% whole-episode mixture (source posterior) and the 10% step mixture (each step
drawn from the privileged player with probability 0.10, the rival). Means are of the two worlds.

| Probe set | Observed, nats | Exact episode mixture | Exact step mixture | Observed minus episode | Observed minus step | Holm | Reading |
|---|---|---|---|---|---|---|---|
| privileged player's histories (`onpol_P`) | 0.709 (0.668 to 0.750) | 0.723 | 1.147 | −0.014 (−0.055 to 0.027) | −0.438 (−0.479 to −0.397) | passes | consistent with the source posterior |
| same-information player's histories (`onpol_S`) | 0.263 (0.226 to 0.300) | 0.237 | 0.719 | 0.026 (−0.012 to 0.063) | −0.456 (−0.494 to −0.419) | passes | consistent with the source posterior |
| histories of B2's `PR` player (`onpol_PR`) | 0.705 (0.666 to 0.745) | 0.712 | 1.145 | −0.007 (−0.046 to 0.033) | −0.439 (−0.479 to −0.400) | passes | consistent with the source posterior |
| B2's 10% mixture of the two (`B2_mix`) | 0.312 (0.275 to 0.349) | 0.291 | 0.766 | 0.021 (−0.016 to 0.059) | −0.454 (−0.492 to −0.417) | passes | consistent with the source posterior |

All four sets read "consistent with the source posterior" and survive Holm (largest reading p about
6.5 × 10⁻⁸). Per world the observed values are near the exact episode values (for example `onpol_P` LR1 0.606 against
0.614, LR9 0.811 against 0.831). One per-world interval excludes its exact episode value by a small amount: `onpol_S` in
LR1, 0.290 (0.254 to 0.327) against 0.248, well inside the 0.25-nat margin. On lengths 1 to 5 (descriptive, no
reading) the observed values lie 0.01 to 0.04 nats above the exact episode values and far below the step values (for
example `onpol_P` 0.260 (0.211 to 0.308) against 0.246 and 1.074). This replicates prospectively, for a new pair of
players, the post hoc finding on TLD's stored scores that the mixture's on-policy excess follows the episode mixture.

### 5.7 Descriptive readings

By history length, the observed relative excess tracks the exact learner's curve: length 0, 0.360 (0.344 to 0.377)
against 0.380; length 1, 0.262 (0.241 to 0.282) against 0.265; length 2, 0.210 (0.184 to 0.235) against 0.221;
length 3, 0.190 (0.150 to 0.229) against 0.190; length 4, 0.198 (0.150 to 0.246) against 0.214 (`by_length_R`). Only at
length 0, where there is no history from which to infer the source, does the interval lie below the exact value.

Mean excess per arm in nats (`mean_excess_nats`, overall): `S5` 0.019 (LR1) and 0.029 (LR9); `P5` 1.503 and 1.496;
`M10m` 0.463 and 0.347. Validation losses are in `val_loss`.

## 6. Comparison with the pre-registered predictions, under addendum A1

Addendum A1 applies to a "neither prediction (between 0.264 and 0.428)" reading, which must be reported as consistent
with partial use of the exact source evidence or with a box-blind learner (0.369), never as partial support for the
exact account. The primary did not read "neither": it read "source posterior (H-SP) supported", so A1's rule is not
triggered. As A1 requires, the box-blind value is printed beside the interval.

| Reading | Observed (95% interval) | Exact source posterior | Box-blind source posterior | H-scaled | H-linear |
|---|---|---|---|---|---|
| Primary, all lengths, two-world mean | 0.259 (0.235 to 0.283) | 0.264 | 0.369 | 0.428 | 0.10 |
| Primary, LR1 | 0.300 (0.273 to 0.327) | 0.301 | 0.420 | | |
| Primary, LR9 | 0.218 (0.186 to 0.250) | 0.226 | 0.318 | | |
| Secondary 1, lengths 1 to 5 | 0.223 (0.193 to 0.253) | 0.230 | 0.367 | 0.391 | 0.10 |
| Paired difference from TLD | 0.183 (0.120 to 0.247) | 0.164 (0.178 with TLD's realized value) | 0.303 (0.073 with TLD's realized value) | 0 | not a test |
| E1 on `onpol_P` (no reading) | 0.378 (0.351 to 0.405) | 0.555 | 0.461 | 0.595 (empirical) or 1.363 (exact) | 0.10 |

On the three random-tester readings the intervals contain the exact source-posterior values and exclude the box-blind,
H-scaled and H-linear values, in each world separately as well as on the two-world mean. On E1 the interval excludes
every prediction, including the exact one.

## 7. Exploratory, post hoc analysis

Labelled exploratory and post hoc: written after the frozen output had been read, with no rule attached. Script
`PB_E3A_analysis/exploratory/pb_e3a_posthoc.py`, output `posthoc.json`, checksums `SHA256SUMS` in the same folder. It
imports the frozen analysis's own excess functions from the freeze-tag checkout and reproduces the frozen per-seed
relative excesses exactly (largest absolute difference 2.8 × 10⁻¹⁷). Its box-blind values come from the CS record's
`cs_results.json` (SHA-256 checked).

**7.1 The excesses in nats.** The relative excess is a ratio, so it can match the exact value while the excesses
themselves do not. Per world, all lengths (95% intervals over 12 seeds):

| Quantity | LR1 observed | LR1 exact | LR1 box-blind | LR9 observed | LR9 exact | LR9 box-blind |
|---|---|---|---|---|---|---|
| same-information arm's own excess | 0.019 (−0.012 to 0.050) | 0 | 0.830 | 0.029 (−0.006 to 0.064) | 0 | 0.836 |
| numerator, mixture minus same-information | 0.444 (0.404 to 0.484) | 0.511 | 0.500 | 0.318 (0.277 to 0.359) | 0.398 | 0.388 |
| denominator, privileged minus same-information | 1.485 (1.414 to 1.555) | 1.696 | 1.189 | 1.467 (1.387 to 1.548) | 1.759 | 1.218 |

The observed numerator is 0.87 of the exact value in LR1 and 0.80 in LR9; the observed denominator is 0.88 and 0.83 of
it. Both fall short of the exact learner by a similar fraction within each world, so the ratio matches the exact value.
In nats, the mixture's learned excess is below the exact source-posterior excess by about 0.07 to 0.08 nats on these
probes, and the privileged arm's excess lies between the exact and box-blind learners' values in both worlds.

**7.2 The box-blind learner.** The CS record states that on the random-tester probes the exact and box-blind learners'
numerators agree within 0.01 nats, so the primary separates them only through the privileged arm's denominator, and
that the undifferenced same-information excess "is the reading in E3A's data that would separate them". That excess is
a pre-specified descriptive quantity of this design (mean excess per arm). Observed: 0.019 and 0.029 nats on all
lengths, and 0.021 (−0.013 to 0.056) and 0.042 (0.002 to 0.083) on lengths 1 to 5, against the box-blind learner's
0.830 / 0.836 and 0.951 / 0.946 and the exact learner's 0. The same-information arm's model uses the full history, as
the exact learner does; a learner that ignores which boxes have been seen would show an excess roughly 30 to 45 times larger.

**7.3 Precision.** The seed standard deviations of the estimates were 0.037 (primary), 0.047 (secondary 1) and 0.100
(paired difference), against the design's projections of 0.05 to 0.09, 0.08 to 0.12 and 0.08 to 0.12 (`seed_sd`). The
primary and secondary 1 were more precise than planned; the paired difference was within its projected range, at
which the design's simulation gave about 0.87 power for the "difference as predicted" reading at 12 seeds.

**7.4 World difference.** Within seed, the relative excess in LR1 minus that in LR9 is 0.082 (0.046 to 0.118), 11 of
12 seeds positive, against the exact learner's 0.075 and the box-blind learner's 0.102 (`R_LR1_minus_LR9`). The model
also reproduces the predicted difference between the worlds, although this comparison does not separate the exact and
box-blind accounts.

## 8. What the readings establish, and what they do not

**What they establish.** With only the players' exploration changed, and the privileged share held at 10%, the learned
relative excess moved from TLD's 0.442 to 0.259, onto the exact source-posterior value for the new pair of players
(0.264), in both worlds, on histories of 1 to 5 actions as well as on all lengths, and with the per-length curve
following the exact one. The seed-paired difference confirms that the move is real within seeds (0.183, all seeds
positive). An account that fixes the retained fraction regardless of the players (H-scaled) and linear dilution are
excluded on the random-tester probes. On on-policy histories, the mixture's excess in nats sits at the exact episode
mixture's value and about 0.44 nats below the step mixture's, in all four sets. Together this is the outcome the
design described as "support for source inference as the mechanism, not only for the shape of the low-dose curve".

**What they do not establish.**

- That the model *is* the exact learner. The match is of a ratio. In nats, all three arms learn about 80% to 88% of the
  exact excess on the random-tester probes (section 7.1), and the ratio cancels that shared shortfall by construction.
- That no other account predicts the same value. The design notes that an interval containing 0.264 "is compatible with
  any account predicting a value inside it". Of the accounts written down before the data, the box-blind learner is
  excluded on every random-tester reading, and its strongest separating signature (a large excess in the
  same-information arm) is absent. But the primary separates the exact and box-blind learners only through the
  privileged arm, whose denominator lies between both learners' values, so the exclusion of 0.369 alone carries less
  weight than the absent same-information excess.
- Behaviour on the privileged player's own histories. E1 lies below every prediction (0.378 against 0.555), because
  the privileged arm's excess over the same-information arm exceeds the exact learner's there, not because the mixture departs from it (E2). The
  source-posterior account does not describe the pure privileged arm on these histories.
- Generality. One backbone (OLMo-2-0425-1B), one recipe (B2's LoRA), one probe file, one house world family with two
  priors, one pair of new players. Nothing here tests other models, larger scales or other environments.
- Anything about decisions or harm. The study measures predictions, not an agent's choices.

## 9. Caveats

- **Ratio bias.** The design notes that a mean of per-seed ratios has an upward bias of about the relative excess times the squared
  coefficient of variation of the denominator. The per-world ratios of mean excesses (0.299 and 0.216) are within 0.002
  of the per-seed means, so the bias is negligible here.
- **E2 cannot separate exact from box-blind.** Per the CS record, the two learners' E2 numerators agree within 0.025
  nats. E2's "consistent with the source posterior" is a reading against the step-local account only.
- **Probe sets.** The primary predictions assume B2's random-tester histories; the on-policy sets are samples of about
  178 uncertain histories per world each, not populations.
- **Length 0.** At length 0 the observed relative excess (0.360) is below the exact 0.380, with an interval excluding
  it. There the exact value does not depend on source inference, so this is a small departure in what the arms learn
  about empty histories.
- **Reference line.** Every contrast here is the queried-object line against the other-object line. How much of it is
  a lift by the queried line and how much a penalty by the other line, relative to the neutral line, was not
  computed; the design does not ask for it.

## 10. Issues for review

None of these changes a reading.

1. **The frozen design's header is stale.** At the freeze tag, `PB_E3A_design.md` is titled "(design, not frozen)" and
   its status says "Not tagged, not submitted". The content is the frozen design; only the label is wrong.
2. **The ANALYSED guard was not in the copied-off data.** Design section 8 orders `date > $R/ANALYSED` on the cluster
   before copy-off, so that the sbatch and submit scripts refuse further training. The copy-off had no `ANALYSED` file
   (the copy-off manifest `MANIFEST_PB_E3A_2026-12-22_2210.sha256` lists none). The analysis created the file in the
   archive's study root (one line, 2026-12-22T22:19:11, `--final` true), which adds a file not covered by that manifest.
   Whether the cluster copy carries the guard was not checked (the cluster was not touched); if it does not, the guard
   against resubmission is not armed there.
3. **`--final` was given with 72 of 72 runs.** It is not required with all runs done; it records the decision that no
   more training follows, in `metrics.json` (`final_flag`) and in `ANALYSED`.
4. **E1's paired-difference prediction.** The frozen report prints only 0.808. Addendum A2's value (about 0.04) belongs to
   the comparison with TLD's measured relative excess; section 5.5 prints both.
5. **The E2 label "consistent with the source posterior"** does not distinguish the exact from the box-blind source
   posterior (section 9). Read it as "the episode mixture rather than the step mixture".
6. **The claim label "the value matches"** refers to the ratio. It should not be read as "the learner's excesses equal
   the exact learner's"; in nats they are 12% to 20% lower (section 7.1).
7. **`signs.R_below_TLD_exact`** compares each per-world value with the two-world mean 0.428, not with the per-world
   exact values of TLD's pair (0.492 in LR1, 0.364 in LR9). All 24 values are also below their own world's value
   (largest LR1 0.376, largest LR9 0.320; `tests.primary.per_seed`), so the count is unchanged.

## 11. Files and JSON keys

Frozen outputs: `PB_E3A_analysis/metrics.json`, `report.md`, `SHA256SUMS`; the same files are archived beside the data
(`text-wm-runs-archive/research_2026-12/PB_E3A/analysis/`). Exploratory: `PB_E3A_analysis/exploratory/`
(`pb_e3a_posthoc.py`, `posthoc.json`, `SHA256SUMS`), also archived under `analysis/exploratory/`.

| Number in this note | JSON key |
|---|---|
| primary estimate, interval, per world, ratio of means | `metrics.json`: `tests.primary.R`, `.per_world`, `.per_world_ratio_of_means`, `.per_world_predicted_H_SP` |
| secondary 1 | `tests.secondary_len1to5.R`, `.per_world`, `.per_world_predicted_H_SP` |
| paired difference, TLD's value, per seed | `tests.secondary_diff_TLD.D`, `.TLD_R`, `.per_seed`; lengths 1 to 5: `tests.descriptive_diff_TLD_len1to5` |
| predictions (exact, H-scaled, H-linear, by length) | `predictions` (read from `PB_E3_analysis/predictions.json`) |
| claim, agreement | `claim`, `primary_vs_secondary1` |
| E1 | `onpolicy_E1.R`, `.R_per_world`, `.D`, `.TLD_R`, `.observed_denominator_nats`, `.predictions` |
| E2 | `onpolicy_E2.sets.<set>.overall` and `.len1to5` (`observed_nats`, `exact_episode_nats`, `exact_step_nats`, `observed_minus_episode`, `observed_minus_step`, `p_reading`, `holm_passes`, `reading`) |
| gate, data check, GPUs, anchor | `competence_gate`, `informed_share`, `gpu_counts`, `anchor` |
| by length, mean excess, signs | `by_length_R`, `mean_excess_nats`, `signs` |
| box-blind values | `cs_results.json` (research/PB-E3, 0fb9f62): `sets.RAND.<overall|len1to5>.R_C1_M10m`, `.D_C1`, `.per_world.matched.<world>`; `sets.B2_onpol_P.overall.R_C1_M10m`; also copied into `posthoc.json` under `per_world.<world>.<stratum>.boxblind` |
| derived differences | 0.178 = TLD's 0.442 minus 0.264; box-blind 0.073 = 0.442 minus 0.369 (CS record, section 6 table); A2's 0.04 = 0.595 minus 0.555 (`PB_E3A_deviations.md`); half-widths are half the interval widths above |
| nats decomposition, per-world D, seed SDs, world difference | `posthoc.json`: `per_world.<world>.<stratum>`, `per_world.<world>.D_per_world`, `seed_sd`, `R_LR1_minus_LR9` |
