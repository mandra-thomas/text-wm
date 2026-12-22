# PB-E3A: does the low-dose effect follow the source posterior when only information differs? (design, not frozen)

Status: design and code, written 2026-12-22 on branch `research/PB-E3A` (from `research/PB-E3` at e1a0014). Reviewed
2026-12-22 ([review](review_PB_E3A_2026-12-22.md)); all findings fixed ([response](review_PB_E3A_2026-12-22_response.md)).
Not tagged, not submitted, no ledger reservation. No model output of this study exists. The predictions are those of the
pushed PB-E3.0 record ([PB_E3_prediction_record.md](PB_E3_prediction_record.md), section 2, "Exploration matched", and
its review response); they are read from `PB_E3_analysis/predictions.json` (SHA-256 `a3d92a87…`) and are not recomputed
or changed here.

## 1. The question in plain words

TLD trained a small language model (OLMo 2, 1B parameters, with LoRA adapters) on episodes of a simulated house in which
10% of the episodes came from a *privileged* player, who can see where the objects are hidden, and 90% from a
*same-information* player, who sees only what the model sees. The model picked up about 44% of the distortion that purely
privileged data produce (the *excess*, defined in section 4). The source-posterior account (Proposition D) had predicted
43% with no free parameter: a learner of mixed data behaves as if it first inferred which player produced the
transcript, and uses that player's behaviour with that posterior weight. Linear dilution (10%) was excluded.

A match at one setting can also be produced by an account that has nothing to do with inferring the source, for example
"a mixture copies a fixed fraction of the privileged pattern". To tell these apart, this study changes the players so
that the source-posterior account predicts a *different* number, while the share of privileged episodes stays at 10%.
Both players now act at random on half of their steps instead of a fifth. They then differ only in information, and
the random-looking histories of the probes no longer favour either player through exploration rate alone. The exact
learner's relative excess falls from 0.428 to 0.264.

## 2. Arms, in plain words

Every arm uses B2's recipe and probe file unchanged, both worlds (LR1: the task line says nothing about which objects
exist; LR9: a named object is nine times more likely to be hidden), and B2's training seeds 3 to 14. Each run has
20,000 training episodes of six steps.

| Arm (folder name) | Training episodes | Runs |
|---|---|---|
| Same-information player, half random (`S5`) | all from the player who sees only the transcript, choosing at random on 50% of steps | 24 |
| Privileged player, half random (`P5`) | all from the player who sees the hidden layout, choosing at random on 50% of steps (B's existing arm definition "P5") | 24 |
| Matched 10% mixture (`M10m`) | the seed's own `S5` episodes, each whole episode swapped with probability 0.10 for the `P5` episode of the same slot | 24 |
| Reproduction anchor | TLD's 10% mixture (`M10`, 20% random players), seed 3, LR1, retrained through this study's launcher | 1 |

**Count check.** Three arms × 12 seeds × 2 worlds = 72 main runs, as the record counts them, plus one anchor: 73 GPU
runs. A pure privileged arm at 50% random choice has never been trained under B2's recipe (B2 trained P, PR, S, Q and
PRm only), so none of the 72 can be borrowed.

**Common random numbers.** All arms of a seed and world share the tasks and hidden layouts (B's world stream). The
mixture's privileged slots come from B's picking stream, the same one TLD's `M10` used, so `M10m` swaps exactly the
same episode slots as TLD's `M10` of that seed and world. The two players' own random choices come from B's action
streams, keyed by player and share of random steps.

**Comparators used, not retrained.** TLD's `M10` runs and B2's `S` and `P` runs (seeds 3 to 14, both worlds), read only,
for the secondary paired difference (section 5).

## 3. The predictions (from the pushed record; not recomputed)

Write $\eta = 0.10$ for the privileged share and $\pi_P$, $\pi_S$ for the two players' choice probabilities (both with
random share $\varepsilon = 0.5$). The exact learner of an episode mixture weights each hidden layout $z$ by

$$
w(z) \propto p(z \mid g)\Big[\eta \prod_t \pi_P(a_t \mid h_t, g, z) + (1-\eta) \prod_t \pi_S(a_t \mid h_t, g)\Big] \prod_t p(o_t \mid z, a_t, h_t),
$$

where $g$ is the task line, $a_t$, $o_t$ and $h_t$ the logged choices, replies and histories (the queried take
included). The three accounts named in the plan (section 3.3, E3a) predict, for the relative excess $R$ defined in
section 4:

| Account | What it says | Overall $R$ (mean of the two worlds) | $R$ on histories of 1 to 5 actions |
|---|---|---|---|
| Source posterior (H-SP) | $R$ is the exact learner's value for this pair of players | 0.264 (LR1 0.301, LR9 0.226) | 0.230 |
| H-scaled | a mixture copies a fixed fraction of the privileged pattern, so $R$ stays at the strong player's value | 0.428 | 0.391 |
| H-linear | $R$ equals the privileged share | 0.10 | 0.10 |

H-scaled is pinned to the exact strong-player value 0.428. Read literally, "a fixed fraction is copied" would fix the
fraction at TLD's measured 0.442 instead; the difference (0.014) is small against the gaps between the predictions, and
the seed-paired difference from TLD (secondary 2) tests the empirical version, because it uses TLD's measured $R$.

By history length (descriptive), H-SP gives 0.380, 0.265, 0.221, 0.190 and 0.214 at lengths 0 to 4.

## 4. Measurements

For one run and one probe (a fixed history followed by a take), the model's log-odds of success under the task line
that names the queried object minus that under the line naming the other object, minus the same difference in the
exact interventional probabilities, is the probe's excess. A run's excess $E$ is its mean over the 900 uncertain `int`
probes of its world, exactly as in TLD (TLD's functions `unsettled` and `run_excess`, imported). A stratum (for example
"lengths 1 to 5") restricts the probes, and the mean is taken over them. For seed $s$ and world $w$,

$$
R_{s,w} = \frac{E^{\text{M10m}}_{s,w} - E^{\text{S5}}_{s,w}}{E^{\text{P5}}_{s,w} - E^{\text{S5}}_{s,w}},
$$

with this study's own pure arms of the same seed and world. It is 0 if the mixture behaves like the pure same-information
data and 1 if it behaves like the pure privileged data, and any fraction of the exact excess that all three arms learn
alike cancels. Per seed, $R_s$ is the mean of the two worlds. The estimate is the mean of $R_s$ over seeds with TLD's
95% $t$ interval. A seed enters only if all six of its runs are valid, and its denominators differ from zero (TLD's
guard, $10^{-9}$).

## 5. Tests and rules

**Primary (overall $R$).** At least 8 seeds with all three arms valid in both worlds, otherwise "not computed". The
reading, in TLD's form extended to three predictions:

- "source posterior (H-SP) supported" if the interval contains 0.264 and excludes 0.428 and 0.10;
- "H-scaled supported" if it contains 0.428 and excludes 0.264 (it then excludes 0.10 as well);
- "H-linear supported" if it contains 0.10 and excludes 0.264;
- "neither prediction" if it excludes all three (the report says whether below, between or above them);
- "not determined" if it contains 0.264 and at least one rival.

**Precision condition.** A "supported" reading also requires that the interval's half-width be less than half the
distance from the supported prediction to the nearest rival. For the primary this is 0.082 for every account (each
prediction is 0.164 from its nearest rival). Otherwise the reading is "not determined (imprecise)". Without this
condition, a true value between two predictions can be read as support for one of them when the interval is wide
(simulated rates under "Power" below).

**Secondary 1 ($R$ on histories of 1 to 5 actions).** The same rule, precision condition included, with 0.230, 0.391
and 0.10 (half-gap 0.065 for H-SP and H-linear, 0.080 for H-scaled). This is where the
accounts differ through inference across steps; at length 0 there is no history to infer from.

**Secondary 2 (seed-paired difference from TLD's own 10% arm).** For each seed,

$$
D_s = R^{\text{TLD M10}}_s - R^{\text{M10m}}_s ,
$$

where TLD's $R$ is computed as TLD computed it (against B2's `S` and `P` of the same seed and world). $D$ separates
H-SP, which predicts $0.428 - 0.264 = 0.164$, from H-scaled, which predicts 0. It is not a test of H-linear: TLD's own
$R$ is already observed (0.442, interval 0.392 to 0.493), so H-linear implies $D \approx 0.442 - 0.10 = 0.34$, and $D$
is reported only for H-SP against H-scaled. Because TLD's realized $R$ is 0.442 rather than the exact 0.428, a learner
as faithful as TLD's would give a realized $D$ near $0.442 - 0.264 = 0.178$ rather than 0.164; the rule still reads it
correctly about as often as a true 0.164 (simulated rates under "Power" below). Reading: "difference as the source
posterior predicts" if the interval contains 0.164 and excludes 0; "no difference (as H-scaled predicts)" if it contains
0 and excludes 0.164; "neither prediction" if it excludes both; "not determined" if it contains both. **The precision
condition applies to $D$ as well:** either of the two determinate readings also requires the interval's half-width to
be below half the gap between the two predictions, $0.164/2 = 0.082$; otherwise the reading is "not determined
(imprecise)". An imprecise $D$ therefore cannot upgrade an H-SP support (it falls in the "not determined" row of the
claim table below) and cannot produce a stated disagreement.
At least 8 paired seeds. The pairing removes the shared tasks, layouts and privileged slots, but not the denominators'
noise, which differs between the two pairs. The same difference on lengths 1 to 5 (exact 0.161) is descriptive.

**On-policy readings (B2's stored on-policy probes; no GPU; neither enters the claim).** Source: PB-E3-OP0 record
(`notes/research/PB_E3OP0_prediction_record.md`, branch `research/PB-E3` at `d13198d`), section 4 block, with the
lead's decision on E2. Every exact value is read from the pushed OP0 files, copied unchanged to
`notes/research/PB_E3_analysis/OP0/predictions_op0.json` (SHA-256 `5da09b76…`) and `tld_onpolicy_observed.json`
(`c0a6927b…`); the analysis refuses any other file and recomputes nothing. Probes: B2's `probes.jsonl`
(`39bb76e7…`), uncertain probes of `onpol_P`, `onpol_S`, `onpol_PR` of each world; B2-mix is `onpol_P` and `onpol_S`
with probe weights $\alpha/200$ and $(1-\alpha)/200$, $\alpha$ = 0.1082 (LR1), 0.1120 (LR9), read from the OP0
file; means within B2-mix are weighted means. A run's excess on a set is the (weighted) mean over that set's uncertain
probes of the same per-probe excess as in section 4, with the interventional difference computed by TLD's `logit`.
This study's runs are scored on these probes by B2's scorer already, so no run changes.

*(E1) $R$ on `onpol_P`, all lengths only, reported with its predictions and with no support reading.* $R$ as in
section 4 with this study's `S5` and `P5` of the same seed and world; mean over seeds of the two worlds' mean, TLD's
95% $t$ interval, and per world. Predictions: source posterior 0.555 (LR1 0.684, LR9 0.427); H-scaled 1.363 with the
exact strong-player value, or 0.595 with TLD's measured value on this set (OP0 section 6); H-linear 0.10. The
seed-paired $D_s$ (TLD's M10 $R$ on `onpol_P` against B2's `S` and `P`, minus this study's): source posterior 0.808,
rivals 0. It is read only where the exact denominators are positive (both pairs of players, both worlds: true only for
`onpol_P` at all lengths; TLD pair 0.57 and 2.23 nats, matched 0.90 and 1.95), and computed only if every world's
seed-mean observed denominator ($E^{\text{P5}} - E^{\text{S5}}$) is positive with a 95% interval excluding 0;
otherwise "not computed (denominator)". **No support reading is attached**, because the source posterior (0.555) and
the empirical H-scaled value (0.595) are only 0.04 apart. No $R$ is read on `onpol_S`, B2-mix, `onpol_PR` or any lengths
1 to 5 stratum.

*(E2) Pre-specified secondary in nats (decided by the sprint lead; not merely descriptive).* On each of `onpol_P`,
`onpol_S`, `onpol_PR` and B2-mix, all lengths: the matched mixture's excess over the matched same-information arm,
$E^{\text{M10m}}_{s,w} - E^{\text{S5}}_{s,w}$, is compared with the exact excess of the matched 10% episode mixture
(source posterior; LR1 / LR9: `onpol_P` 0.614 / 0.831, `onpol_S` 0.248 / 0.227, `onpol_PR` 0.678 / 0.746, B2-mix
0.288 / 0.294) and, as the rival, with that of the matched 10% step mixture (1.127 / 1.166; 0.744 / 0.695;
1.127 / 1.163; 0.786 / 0.747), all over the exact `S5` excess (0 up to rounding). Per seed, the observed-minus-exact
difference is the mean of the two worlds' differences (each world against its own exact value); the estimate is the
mean over seeds with TLD's 95% $t$ interval; a seed enters if `S5` and `M10m` are valid in both worlds; at least 8
seeds. Rule per set:

- "consistent with the source posterior" if the 95% interval of (observed minus exact episode value) lies within
  ±0.25 nats (the project's equivalence margin) and the interval of (observed minus exact step value) excludes 0;
- "consistent with the step-local account" in the reverse case (the step difference within ±0.25, the episode
  difference excluding 0);
- "neither" if both differences exclude 0 and neither of the two rules above holds;
- "not determined" otherwise, and also if both rules hold at once (possible where the two exact values are less than
  0.5 nats apart).

Multiplicity: Holm over the four sets at family level 0.05, a family separate from the primary's. Each set's reading
is first formed from the unadjusted 95% intervals; its $p$ is the intersection-union $p$ of the two conditions it needs
(the larger of the two: for an "inside the margin" condition, twice the larger one-sided $p$ of the two one-sided
tests, so that it is below 0.05 exactly when the 95% interval lies inside the margin; for an "excludes 0" condition,
the two-sided $t$ test's $p$). A set whose $p$ does not pass Holm's step-down reads "not determined (does not survive
Holm)", with the unadjusted reading stated. The competence gate applies ("no reading" when it does not pass). Lengths 1
to 5 (exact values in `predictions_op0.json`, `sets.<set>.mean_excess_nats.<world>.ep10m.len1to5`) are reported
descriptively beside it, with no reading.

*A first look already exists, so E2 is a prospective replication, not a first test.* A post hoc check on TLD's stored
M10 scores (OP0 results, section 6.1, `d13198d`) found TLD's M10 excess over B2's `S` within 0.05 nats of the exact
episode-mixture value of TLD's pair of players on all four sets in both worlds, and about half the step mixture's. E2
asks whether the same holds, prospectively, for a new pair of players (`S5`, `P5`) whose exact values differ.

**Descriptive only.** $R$ by world with the exact per-world values, the ratio of mean excesses per world (robust to a
small denominator in one seed), $R$ by history length 0 to 4, length 5 in nats (the privileged denominator is about zero
there), per-run signs, mean excess per arm, validation losses, training data's share of random steps, the
competent-seed sensitivity (section 6) and the anchor (section 7).

**Claim: how the primary and the paired difference combine.** The primary test carries the claim; the paired
difference can only add to an H-SP support, never create or change one. The rule, fixed before data
(`pb_e3a_analysis.combined_claim`):

| Primary reading | Paired difference reading | Claim |
|---|---|---|
| H-SP supported | difference as the source posterior predicts | H-SP supported: the value matches and moved with the pair of players |
| H-SP supported | not determined, neither, not computed or no reading | H-SP supported (the value matches); the move with the pair is not established |
| H-SP supported | no difference | H-SP supported (the value matches), reported with a stated disagreement; the move with the pair is not established |
| H-scaled supported | any other reading | H-scaled supported |
| H-scaled supported | difference as the source posterior predicts | H-scaled supported, reported with a stated disagreement |
| H-linear supported | any | H-linear supported; the paired difference is not read for H-linear |
| not determined, neither, not computed, no reading | any | no account supported; the primary's reading is the claim |

**What a reading would mean.**

- *H-SP supported (primary), with the paired difference as predicted:* changing only the players' exploration moves the
  learned excess to the new exact value. This is support for source inference as the mechanism, not only for the shape
  of the low-dose curve. It does not exclude every account that predicts a value inside the interval; the report says
  which interval.
- *H-scaled supported:* the model keeps the same fraction whatever the players, and the low-dose result is bounded to
  "small shares matter a lot" without a mechanism.
- *H-linear supported:* the model would be inconsistent with TLD's own result on the neighbouring pair of players;
  reported as is.
- *Neither:* between 0.10 and 0.264, the model under-uses the source evidence (as TLD's length 1 to 3 shortfalls hint);
  between 0.264 and 0.428, it moves in the predicted direction but not the whole way; above 0.428, it moves the wrong
  way. Each is reported as is, with no new account fitted to it.
- *Not determined:* the claim stays at TLD's.
- If the primary and secondary 1 disagree, the primary carries the reading and the disagreement is reported.
- *E2 "consistent with the source posterior" on a set:* on that set of on-policy histories, the new mixture's excess
  in nats is within 0.25 of the exact source-posterior value for the new pair of players and differs from the
  step-local value, which replicates TLD's post hoc on-policy finding prospectively. "Consistent with the step-local
  account" is the reverse. E2 readings are reported per set beside the claim and never change it; they do not depend
  on the privileged arm's denominator, which is where TLD's on-policy $R$ departed from the exact learner.
- A competent-seed recomputation (section 6) is descriptive (sensitivity), not a test; when the gate does not pass it
  prints numbers only, never a reading label.

**Power and false support (simulated, assumptions stated).** `scripts/research/pb_e3a_power.py` draws normal seed
means at a stated true $R$ and seed SD, forms TLD's 95% $t$ interval with the estimated SD, and applies `reading3`
itself, 20,000 replicates per cell (output `notes/research/PB_E3A_power.json`). TLD's 10% arm had a seed SD of about
0.08 (half-width 0.050 at 12 seeds); the review projects 0.05 to 0.09 for the matched arms at $R \approx 0.26$. Rates
below are "containment rule alone → with the precision condition".

Primary, probability of "H-SP supported" when H-SP is true: at SD 0.05, 0.95 → 0.95 (8 and 12 seeds); at SD 0.08,
0.95 → 0.95 (12 seeds) and 0.94 → 0.79 (8 seeds); at SD 0.10, 0.95 → 0.87 and 0.91 → 0.50; at SD 0.12, 0.94 → 0.64
and 0.79 → 0.26; at SD 0.16, 0.78 → 0.19 and 0.43 → 0.06. H-scaled or H-linear true gives the same pattern. Support for
a wrong account when one of the three is true stays below 0.02 (below 0.01 with the condition).

Primary, false support when the true $R$ lies midway between H-SP and a rival (0.346 or 0.182), as the probability of
each of the two "supported" readings: at SD 0.08, 0.10 → 0.10 (12 seeds) and 0.25 → 0.20 (8 seeds); at SD 0.10,
0.25 → 0.22 and 0.33 → 0.18; at SD 0.12, 0.35 → 0.23 and 0.31 → 0.11; at SD 0.16, 0.32 → 0.09 and 0.21 → 0.03.
So the condition lowers false support most where the noise is largest, but at SD 0.10 to 0.12 with 12 seeds a midway
truth still reads as one of its two neighbours in about 22% of runs each.

Secondary 2 (paired difference $D$; its seed SD is not measured: with TLD's $R$ SD of 0.08 and the matched arm's
projected 0.05 to 0.09, and the pairing removing only the shared part, about 0.08 to 0.12 is plausible), probability of
"difference as the source posterior predicts" when $D = 0.164$: at SD 0.06, 0.95 → 0.95 (12 seeds) and 0.95 → 0.94
(8 seeds); at SD 0.08, 0.95 → 0.95 and 0.95 → 0.79; at SD 0.10, 0.95 → 0.87 and 0.93 → 0.50; at SD 0.12, 0.94 → 0.64
and 0.87 → 0.27; at SD 0.16, 0.86 → 0.19 and 0.67 → 0.07. With a TLD-faithful truth of 0.178: 0.91 → 0.91 (SD 0.08, 12
seeds), 0.93 → 0.85 (SD 0.10) and 0.93 → 0.63 (SD 0.12). When $D = 0$, "no difference" has nearly the same rates
(0.95 → 0.95, 0.95 → 0.88, 0.95 → 0.65 at SD 0.08, 0.10, 0.12 with 12 seeds), and the wrong determinate reading stays at
or below 0.005 with the condition (0.02 without). A midway truth ($D = 0.082$) reads as one of the two in 0.10 → 0.10
(SD 0.08, 12 seeds), 0.25 → 0.22 (SD 0.10) and 0.34 → 0.23 (SD 0.12) of runs each. So, as for the primary, the
condition costs power mainly at SD 0.10 and above, and an upgrade of an H-SP support is then less likely; that is its
purpose. A "supported" reading is therefore evidence
that the value is nearer that prediction than the rivals, not proof that it equals it; the report gives the interval.

Secondary 1 (lengths 1 to 5; TLD's seed SD there was 0.155, the projected matched SD 0.08 to 0.12), probability of
"H-SP supported" when H-SP is true: at SD 0.08, 0.95 → 0.87 (12 seeds) and 0.93 → 0.49 (8 seeds); at SD 0.10,
0.94 → 0.57 and 0.82 → 0.22; at SD 0.12, 0.88 → 0.26 and 0.64 → 0.09; at SD 0.155, 0.65 → 0.05 and 0.31 → 0.02. False
support for a midway truth at 12 seeds: SD 0.08, 0.11 → 0.09 (toward H-SP) and 0.12 → 0.12 (toward H-scaled); SD 0.12,
0.35 → 0.07 and 0.36 → 0.22. A "not determined" secondary 1 is therefore the expected outcome of low precision, not
evidence against H-SP.

## 6. Competence

B2's rule applies here, unlike in TLD, and in full. TLD added no gate because its $R$ was defined against B2's existing
`S` and `P` runs, whatever their competence. Here the denominator comes from two arms this study trains, and a pure arm
that has not learned the house's dynamics would make $R$ uninterpretable, as B2 argued for its comparators. So B2's rule
applies to all three arms (`B2_analysis.competence_metrics` and `competence`, imported from B2's frozen checkout):

- a run is removed only if it cannot be read: it did not finish, has non-finite scores, or its median probability on the
  two candidate replies is below 0.90;
- a run has *learned the dynamics* if its mean predicted success on sighting probes (uncertain `int` probes whose exact
  neutral-line probability is at least 0.7) is at least half the exact value, under the neutral task line;
- **gate:** if fewer than half of the valid runs of any of `S5`, `P5` or `M10m` learned the dynamics, no test carries a
  reading ("competence failed"). If any arm has fewer than half of its 24 runs valid, the gate reads "incomplete" and no
  test carries a reading either. Estimates are still printed. The gate uses no excess or contrast, and its result is
  fixed before any reading is formed (the excesses are computed in the same pass but enter no gate decision);
- learning the dynamics removes no run from the primary test. The primary is recomputed on seeds whose six runs all
  learned the dynamics and reported beside it (descriptive (sensitivity), not a test). When the gate does not pass, this
  recomputation prints numbers only and no reading label.

B2's rule is taken from `B2_analysis.py` of B2's frozen checkout, and the analysis refuses any file whose SHA-256 is not
that of B2's tag (`32bb4d4c…`); TLD's `theory_lowdose_analysis.py`, which supplies the excess, is pinned the same way
(`6b96b469…`). Both hashes are written to `metrics.json`.

**Run provenance.** The analysis refuses to run unless every finished run of this study (72 main runs and the anchor)
carries, in `e3a_provenance.json`, the freeze tag's PB-E3A commit (given as `--expect-commit`) with a clean tree; in
`config.json` and `run_meta.json`, B2's commit `611b4ea` with a clean tree, its own arm, world and seed, and B2's probe
hash; and the same data hash in `train_meta.json` and `run_meta.json`. An unfinished run folder started under another
PB-E3A commit is refused as well. The comparators (TLD `M10`, B2 `S` and `P`) must all be present, 12 seeds in each
world, from B2's commit with a clean tree. The commits found are written to `metrics.json`.

This study adds one data check, which removes a run: its training data must have a share of random steps of
0.50 ± 0.01 (recorded by B2's trainer as `informed_share`). Nothing in B2's rule is loosened, and the comparators of the
paired difference (TLD and B2 runs) are read as TLD read them.

## 7. Reproduction anchor

Job 1 first retrains TLD's `M10` run of seed 3 in LR1 through this study's launcher, which wraps B's data function.
Job 1 runs on an H100 only (`--constraint=gpu-h100` on its `sbatch` command line), the GPU type of TLD's run and of
all comparators. Before any GPU run, every job runs a CPU preflight (`scripts/research/pb_e3a_preflight.py`, about 5
CPU-minutes: it builds about 14 datasets of 20,000 episodes). It checks
that B's arm table is unchanged, that the training data of TLD's `M10` and B2's `S` (seed 3, LR1) have the hashes those
runs stored, that the share of random steps is 0.50 in `S5`, `P5` and `M10m` and 0.20 in `S` and `P`, and that `M10m`
consists of whole episodes in TLD's slots. A preflight failure stops the job (code error). On the laptop all checks
pass. The anchor's data hash, configuration, score file, validation loss and excess (overall and on lengths 1 to 5,
computed exactly as for the main runs) are compared with TLD's stored run. On an H100 the expected result is byte
identity of the score file with equal data hash and configuration ("reproduced"). **A failed reproduction is reported
and is not a gate on the hypothesis, but it is flagged in the results** (`ANCHOR NOT REPRODUCED` at the top of the
report and in `metrics.json`), and it is logged as a deviation. If the anchor nevertheless ran on another GPU, that is a
deviation; the result is then flagged as well, and the differences are reported against a tolerance of $10^{-3}$ in
validation loss and 0.02 nats in excess.

## 8. Stop rule, retries, reading

- The run list (`PB_E3A_runlist.tsv`, generated by `scripts/research/pb_e3a_runlist.py`) is executed in the order seed,
  world, arm, in three jobs of four seeds each (3–6, 7–10, 11–14), so that a stop costs whole seeds and never one arm of
  a seed. Runs with `DONE` are skipped; resubmitting a job resumes it; `runs/ALL_DONE` marks all 72.
- Inside a job, a crashed run is retried once, then skipped; three failed runs stop the job. B2's trainer resumes only
  the scoring from a saved final adapter: a crash during training restarts that run's training from scratch (about 3
  minutes, inside the time limit's slack).
  A job may be resubmitted once for an infrastructure failure (time limit, node), under the same tag, before any reading.
  Never after a competence failure.
- **No reading before the end.** The analysis refuses to compute anything unless all 72 main runs have `DONE`, or
  `--final` is given once the study lead decides that no more training will follow. With fewer than 72 runs, `--final`
  is refused until a line beginning `--final: <YYYY-MM-DD>` (then time, reason, runs missing) is in
  `PB_E3A_deviations.md`; a sentence that merely mentions `--final` does not count. Once anything has
  been computed, no training job is submitted or resubmitted, and there is no extension after reading. This is
  enforced: before copy-off, `date > $R/ANALYSED` is written on the cluster, and the sbatch and the submit script refuse
  to start while `$R/ANALYSED` exists; the analysis appends its own record (time, `--final`, commits) to `ANALYSED` in
  the study root it reads.
- The gate (section 6) uses no excess or contrast; its result is fixed before any reading.
- A job holds a lock (`$R/locks/job<N>.lock`, `flock`), and the submit script refuses if a job of the same name is
  queued or running, so two instances of a job never write the same run folders.

## 9. Execution, cost, storage

**Order:** independent review → fixes → freeze tag → execution checkouts (`research/PB_E3A/exec/<tag>/` and a clean
checkout of `research-B2-design-frozen-2026-12-11` at `research/PB_E3A/b2code/`) → `bash pace/research/PB_E3A_submit.sh <tag> --submit` (creates the log and lock folders and submits the three jobs
held, names `PB-E3A-runs-1` to `-3`, printing their IDs) → ledger reservation by the sprint lead with those IDs →
`bash pace/research/PB_E3A_submit.sh <tag> --release ID1 ID2 ID3` → after the jobs end, `date > $R/ANALYSED` on the
cluster → copy-off (`copyoff.sh PB_E3A`, VERIFY N of N) → analysis on the laptop on the copied-off data (CPU, under a
minute; no cluster job, so the study never has more than 3 submitted jobs).

**GPU time.** TLD measured 2.5 GPU-h for 48 runs on one H100 (152 minutes, about 3.2 minutes per run, scoring
included). For 73 runs that gives 3.8 GPU-h; ×1.3 gives 4.9 GPU-h, and the three preflights hold a GPU for about 5
minutes each (0.25 GPU-h): **about 5.2 GPU-h** to reserve. Per job: 24 runs (job 1: 25) are about 76–79 minutes at the
measured rate, 99–103 minutes ×1.3, plus about 5 minutes of preflight and about 3 minutes for one retry. Time limit
**2:15:00 for job 1** (preflight, 25 runs at ×1.3 and one retry, about 111 minutes, leave about 24 minutes of slack;
set on its `sbatch` command line) and **2:00:00 for jobs 2 and 3** (about 107 minutes with one retry). No seed needs to
move between jobs. The hard upper bound, if all three jobs ran to their limit, is 6.25 GPU-h. The three jobs touch
disjoint folders and may run at the same time (3 GPUs). Job 1 on an H100 only (section 7); jobs 2 and 3 on an H100 or
H200, as B2. The GPU of every run is written to `metrics.json` and the count of runs by GPU type to the report. The
arms of a seed share one job and so one GPU type, so $R$ is not affected; secondary 2 compares with comparators that
all ran on an H100.

**Storage.** TLD's 49 runs occupy 311 MB, about 6.3 MB per run (scores, logs; adapters are deleted at `DONE`). 73 runs:
**about 0.5 GB**. Add a transient float32 adapter per running run (deleted at `DONE`) and two code checkouts (about
0.1–0.2 GB each). Under 1.5 GB in all, all under `research/PB_E3A/`. Nothing of TLD or B2 is written.

## 10. Deviations policy

Any departure from this design after the freeze tag is logged in `notes/research/PB_E3A_deviations.md` with its time,
reason and effect, before any contrast is computed where possible. A code fix after the freeze is allowed only if no
run data exist yet, under a new tag, with the deviation logged and reported. A retry under a new commit needs a clean
run folder, and the launcher refuses to mix commits (`e3a_provenance.json`). After data exist, the analysis code, the
predictions, the rules and the seed minimum are not changed. Any further analysis is labelled post hoc.

## 11. Limits known in advance

- The primary predictions assume B2's random-tester probe histories. The on-policy readings (E1, E2) use B2's stored
  on-policy sets, about 178 uncertain histories per world each, whose exact values are a sample of histories, not a
  population; no new on-policy set is scored.
- The recorded H-SP value is a ratio of mean exact excesses per world; the estimate is a mean over seeds of per-seed
  ratios. Under denominator noise the latter has a small upward bias, about $R \cdot \mathrm{CV}^2$, where CV is the
  coefficient of variation of the denominator: about +0.01 at the CV of TLD's privileged arm (0.17 to 0.20). The ratio
  of means per world is reported beside it. The rule is not changed.
- An interval that contains 0.264 is compatible with any account predicting a value inside it. The paired difference
  helps here, because two accounts that give one number for both pairs of players predict 0.
- The confounding of world models by privileged loggers is known (arXiv 2106.14421, 2021; arXiv 2402.05829,
  2024). What is tested here is the quantitative mixture mechanism, not the confounding itself.
- One backbone, one recipe, one probe file.

## 12. Files

`scripts/research/pb_e3a_arms.py` (arms, mixture builder, run order), `pb_e3a_run.py` (launcher),
`pb_e3a_preflight.py` (CPU checks), `pb_e3a_power.py` (power and false-support simulation →
`notes/research/PB_E3A_power.json`, primary, secondary 1 and the paired difference), `pb_e3a_runlist.py` → `notes/research/PB_E3A_runlist.tsv`, `pb_e3a_analysis.py`
(rules, report, SHA256SUMS), `pace/research/PB_E3A_runs.sbatch`, `pace/research/PB_E3A_submit.sh`,
`tests/research/test_pb_e3a.py`; `notes/research/PB_E3_analysis/OP0/predictions_op0.json` and
`tld_onpolicy_observed.json` (copied unchanged from `research/PB-E3` at `d13198d`, SHA-256 checked). TLD's and B2's
code is imported and never edited.
