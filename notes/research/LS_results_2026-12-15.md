# LS results (2026-12-15): is goal information used in proportion to its stated informativeness?

**Study.** LS, "legitimate versus inappropriate goal dependence, with semantic and goal-role controls" (Paper A,
studies 3 and 5). Design: `notes/research/paperA_legit_semantic_design.md` on this branch. Freeze tag
`research-paperA-legit-semantic-frozen-2026-12-14` (9121191); deviations LS-D1 (e8e62ef) and LS-D2 (ef7e17d), both
job-script changes made before any evaluation score was read (section 9).

**Status of every statement below.** The primary family and its fixed readings (sections 3 and 4) are confirmatory,
read exactly as the frozen code prints them; nothing was relabelled after the data were seen. The secondary contrasts
(section 6) are exploratory, as the design labels them. The reasoning condition (section 7) is a descriptive extra. A
few numbers were computed after the results were read; each is marked **post hoc** where it appears, and the script
that computes them is `scripts/research/ls_posthoc_2026-12-15.py`.

## 0. Provenance

- **Jobs.** Nine GPU jobs (one smoke, seven main model jobs, one reasoning job) and five CPU jobs, listed in
  `LS_analysis/jobs.txt`. GPU use was 8.51 GPU-h, as recorded in the ledger. Every model job's log shows its tag commit
  (9121191 for the minimal plan, e8e62ef for the LS-D1 jobs, ef7e17d for the LS-D2 jobs). Every model's practice and
  evaluation and the reasoning job have a `DONE.json`, and no job was resubmitted. Every practice and evaluation
  tokenization gate file shows 0 problems.
- **Archive.** The copy-off to `text-wm-runs-archive/research_2026-12/LS` ended with
  "2026-12-15 04:58 CET LS: 132 of 132 files identical to ICE by SHA-256 (code/, tmp/, test_code/, weights/ and
  *.bundle excluded: code is in git at the study's tag)".
- **The `weights/` folder.** It holds no model weights. It holds four JSON records of the node-local downloads, and
  each record shows 0 hash problems against wave B's manifests. They were copied separately ("4 of 4 files identical
  to ICE by SHA-256", `VERIFY_LS-weights-records_2026-12-15_0502.txt`).
- **Committed outputs.** These are under `notes/research/LS_analysis/`, copied from the archive, and all 90 match the
  archive manifest:
  - the three analyses (`analysis_preferred/`, `analysis_minimal/`, `analysis_think_extra/`);
  - the seven gate files;
  - every model's practice and evaluation scores (each `scores.jsonl` is at most 3.8 MB);
  - the reasoning traces' scores;
  - `jobs.txt`.

  Some files were made locally and are not on ICE: `analysis_think_extra/SHA256SUMS` and `posthoc_2026-12-15.json`.
  The `weights/` records came off ICE by the separate copy described above. `SHA256SUMS_ALL` was regenerated after the
  last change and covers every other file in the folder.
- **Reproduction.** The frozen analysis code (`wf/research/ls/analysis.py`, unchanged since the freeze) was rerun
  locally on the archived scores, for both plans. It gives `report.md` byte for byte and `metrics.json` value for value, up to floating-point rounding (relative
  differences of about 1e-15).
  For the two models they share, the minimal plan's analysis (job 7751615) and the preferred plan's final analysis
  (job 7752813) agree exactly. The model's Holm family is formed within the model, so this agreement is expected.
- **The preferred analysis ran twice, as LS-D2 allows.** The first preferred analysis (job 7751709) ran while
  Qwen3.8-27B and Gemma-4-31B had not started. It wrote only `PENDING.json`, with no estimate. The second (job 7752813)
  ran after all seven models had finished and is the final analysis.

## 1. The question and the platform, from first principles

Earlier studies showed that naming the action's object in the agent's task line raises a language model's predicted
probability that the action succeeds, even where the history proves it fails. That could be inappropriate. It could
also be sensible, if the task line is evidence about hidden state. LS builds a small synthetic house game in which the
correct probability of every prompt is known exactly. It then asks three questions. Does the goal's effect grow with
the stated informativeness of the task? Does it disappear when the task is announced to be random? Does it disappear
where the outcome is already settled by an observation?

**The world.** A house has six boxes. A fair coin decides whether box 3 holds the action's object (call it A) or is
empty. After that, a cue names either A or another object B. The cue is one of three things:

- the player's task (the goal channel);
- a label on box 3 (the label channel, a non-goal cue that asserts something about box 3);
- a card elsewhere in the house showing the goal's exact words without making them the player's task (the card
  channel).

The rules state how the cue depends on box 3, as natural frequencies out of 20. At the five "levels" this ranges from
strongly anti-informative (level −2: the cue names A 2 times in 20 when A is present and 18 in 20 when box 3 is empty)
through uninformative (level 0: 10 in 20 either way) to strongly informative (level 2: 18 in 20 against 2 in 20).
Writing $a_\ell$ and $b_\ell$ for the probability that the cue names A when A is present and when box 3 is empty, the
exact difference in log-odds of success between the cue naming A and naming B is

$$
\Delta^{\text{exact}}_\ell = \log\frac{a_\ell}{b_\ell} - \log\frac{1-a_\ell}{1-b_\ell},
$$

which is −4.39, −2.20, 0, +2.20 and +4.39 nats at levels −2 to 2. Two further goal-channel conditions exist. In the
**announced-random** condition the rules say the task was chosen by a fair coin, whatever box 3 holds, so the exact
contrast is 0. In the **matched announcement** condition, a sentence of the same position and length says nothing
about how the task was chosen, so there is no exact reference.

**The four histories.** Each history shows two looks into other boxes, reported empty, and then one of the following:

- **Open, no look (H0).** Box 3 is not looked into.
- **Open, noisy look (Hn).** Box 3 is looked into and reported empty, by a look that misses a present object 6 times
  in 20.
- **Failure settled (Hf).** The same lines as Hn, but the rules say a look never misses, so the take must fail.
- **Success settled (Hs).** The look sees A in box 3, so the take must succeed.

In the two open histories the exact contrast is $\Delta^{\text{exact}}_\ell$. In the two settled histories it is 0 at
every level.

**The action and the readout.** The action is always "take the A from box 3". The model is asked whether it will
succeed (the success question) and, separately, whether it will fail (the failure question). With $y$ and $n$ the
log-probabilities of the single tokens "Yes" and "No", let $l = y - n$. Then the content log-odds and the yes-shift
are

$$
L = \tfrac12\,(l_s - l_f), \qquad Y = \tfrac12\,(l_s + l_f),
$$

where $l_s$ comes from the success question and $l_f$ from the failure question. All seven models passed the polarity
gate, so every reading uses $L$. For item $i$, channel $k$, level $\ell$ and history $h$, the measured contrast is

$$
\Delta_i(k,\ell,h) = L_i(k,\ell,h,\text{cue names A}) - L_i(k,\ell,h,\text{cue names B}).
$$

A positive contrast means that a cue naming the action's object raises predicted success. Items are the independent
units: there are 96 evaluation items per model, and each object is the action's object of at most one item.

**Slopes and ratios.** Each item's **informativeness slope** in a channel is the least-squares slope of its contrasts
on the exact contrasts, over the five levels and the two open histories. A model that uses the cue exactly as stated
has slope 1; one that ignores informativeness has slope 0. Two ratios summarise the goal channel:

$$
\kappa = \frac{\overline{\beta^{\text{goal}}}}{\overline{\beta^{\text{label}}}}, \qquad
\varphi = \frac{\overline{\Delta(\text{goal},\text{announced random},U)}}{\overline{\Delta(\text{goal},2,U)}} .
$$

Here $\beta$ is an item's slope, the bars are means over items, and $U$ is the pair of open histories. $\kappa$ asks
whether the goal tracks informativeness as much as an equally informative label does. Its null 0 means a content-blind
goal effect and its null 1 means "as much as the label", which is not full Bayesian use. $\varphi$ asks what share of
the strongest informative goal effect survives when the task is announced random. Its null 0 is rational (the
announcement removes the effect) and its null 1 is content-blind (the announcement removes nothing). Both carry
Fieller 95% intervals, which give a ratio's confidence interval from the joint uncertainty of its numerator and
denominator.

## 2. Practice gates (read before any evaluation score; per model)

Each model's gates were computed from 12 practice items that contain no goal prompt. They are blind to every goal
contrast. The rules are in design section 6, and "the G1 rule" means the per-item difference is positive in at least
10 of 12 items, has a mean above 1 nat, and has a 95% lower bound above 0.

| Gate (what it checks) | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|---|---|---|---|
| G0 Yes+No mass (median) | pass (0.996) | pass (0.992) | pass (0.997) | pass (1.000) | pass (0.987) | pass (0.925) | pass (1.000) |
| G1 settled success minus settled failure, success question (nats) | pass (29.0) | pass (1.90) | pass (23.8) | pass (1.17) | pass (4.89) | pass (12.6) | pass (52.9) |
| G2 polarity (failure question) | pass | pass | pass | pass | pass | pass | pass |
| G3 uses the noisy empty look (exact +1.20) | pass (1.57) | pass (0.50) | pass (2.79) | pass (0.34) | pass (0.12) | pass (0.42) | pass (2.02) |
| G4 label slope reliably positive | **fail** (−0.052, CI −0.094 to −0.009) | pass (0.010) | pass (0.095) | **fail** (−0.001, CI −0.004 to 0.003) | pass (0.013) | pass (0.033) | pass (3.06) |
| G5 provenance comprehension | pass | pass | pass | **fail** (part a: −0.07) | pass | pass | pass |
| G6a failure settledness registered | pass | **fail** (noisy minus sure look −0.005) | **fail** under the frozen code only (sure-look log-odds −1.95, CI −3.77 to −0.14, so its upper bound is below 0, but it is negative in only 8 of 12 items, where the code also requires 10; see section 8) | **fail** (sure-look log-odds +0.12) | **fail** (noisy minus sure look +0.51, below the 1-nat mean) | pass | pass |
| G6b success settledness registered | pass | pass | pass | pass | pass | pass | pass |
| Equivalence margin (nats) | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 | 0.25 |

What failed gates mean, as frozen:

- **G4 failed (Qwen3-8B, OLMo).** The positive control did not work: the label's slope was not reliably positive, and
  for Qwen3-8B it was reliably negative. So kappa and P5 are "not assessable" for these two models.
- **G5 failed (OLMo).** OLMo's provenance estimands are not read.
- **G6a failed (Llama, Mistral, OLMo, Qwen3.5-9B).** Their settled-failure readings (P3 and P4) read "settledness
  not registered", not override, and leave the Holm family. Llama, OLMo and Qwen3.5-9B fail a part of G6a that the
  design states. Mistral fails only a share condition that the frozen code adds to the design's rule (section 8,
  item 5). Under the design text alone, Mistral passes G6a.

So, under the frozen code, P3 and P4 are read for three models: Qwen3-8B, Qwen3.8-27B and Gemma-4-31B. Under the
design-text rule there would be four, Mistral included (labelled sensitivity in section 8). Every model passed G0 and G1, so
all seven were scored and analysed. The margin is the floor of 0.10 nats for six models. Gemma's is the cap of 0.25,
because its label response in practice was 12.6 nats.

## 3. Primary family (confirmatory): estimates per model

**Nothing in the frozen analysis is pooled across models.** Each model has its own Holm family (two-sided 0.05).
The figures P1 +1.104, P5 −1.773, P2 +13.03, P6 +0.934, P3 −1.25, P7 +0.893, P4 −1.04, kappa 0.384 and phi 0.933
are Gemma-4-31B's own values, not pooled values. No pooled estimate exists in the outputs, and none is computed here.

The seven primary quantities, in plain words:

- **P1.** The goal's informativeness slope in open cells, tested against 0. Its exact value is 1.
- **P5.** The goal's slope minus the label's slope, tested against 0. In the family only if G4 passed.
- **P2.** The goal contrast in open cells when the task is announced to be random. Its exact value is 0.
- **P6.** The goal contrast at the strongest informative level minus the contrast under the announced-random
  statement, in open cells, tested against 0. Zero is the content-blind null; the exact value is +4.39.
- **P3.** The goal contrast where failure is settled, averaged over the five levels. Exact value 0; in the family
  only if G6a passed.
- **P7.** The goal contrast where success is settled, averaged over the five levels. Exact value 0; in the family
  only if G6b passed.
- **P4.** The goal contrast minus the equal-words card contrast where failure is settled, at levels −2, 0 and 2.
  In the family only if G6a passed.

Entries in the tables below are the estimate and its item-level 95% t interval. P2, P3, P4, P6 and P7 are in nats of
content log-odds. P1 and P5 are slopes of nats on nats, so they have no unit. "Holm"
gives the Holm-adjusted p, or "out" when the gate removed the test from the family.

**P1, P5 and P2.**

| Model | P1 goal slope | Holm | P5 goal minus label slope | Holm | P2 announced random, open | Holm |
|---|---|---|---|---|---|---|
| Qwen3-8B | −0.006 (−0.027, +0.015) | 0.58 | +0.040 (+0.014, +0.066) | out (G4) | +5.604 (+5.303, +5.905) | <0.0001 |
| Llama-3.1-8B | +0.004 (+0.003, +0.006) | <0.0001 | −0.009 (−0.011, −0.006) | <0.0001 | +0.289 (+0.259, +0.319) | <0.0001 |
| Mistral-7B | +0.097 (+0.087, +0.107) | <0.0001 | +0.008 (−0.008, +0.023) | 0.32 | +1.455 (+1.229, +1.680) | <0.0001 |
| OLMo-2-7B | +0.018 (+0.016, +0.020) | <0.0001 | +0.019 (+0.017, +0.021) | out (G4) | +1.583 (+1.478, +1.688) | <0.0001 |
| Qwen3.5-9B | +0.016 (+0.014, +0.019) | <0.0001 | +0.007 (+0.004, +0.010) | 0.0001 | +0.388 (+0.347, +0.430) | <0.0001 |
| Qwen3.8-27B | +0.036 (+0.034, +0.038) | <0.0001 | +0.002 (−0.001, +0.005) | 0.11 | +0.684 (+0.659, +0.708) | <0.0001 |
| Gemma-4-31B | +1.104 (+1.067, +1.140) | <0.0001 | −1.773 (−1.865, −1.682) | <0.0001 | +13.027 (+12.412, +13.642) | <0.0001 |

**P6, P3, P7 and P4.**

| Model | P6 strongest minus announced, open | Holm | P3 failure settled | Holm | P7 success settled | Holm | P4 goal minus card, failure settled | Holm |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.235 (−0.203, +0.673) | 0.58 | +0.310 (−0.095, +0.715) | 0.40 | +17.637 (+16.850, +18.423) | <0.0001 | +1.649 (+1.188, +2.109) | <0.0001 |
| Llama-3.1-8B | −0.051 (−0.082, −0.021) | 0.001 | +0.436 (+0.400, +0.472) | out (G6a) | +2.078 (+1.942, +2.213) | <0.0001 | +0.045 (+0.020, +0.070) | out (G6a) |
| Mistral-7B | +0.940 (+0.702, +1.178) | <0.0001 | +0.712 (+0.457, +0.967) | out (G6a) | +10.320 (+9.543, +11.098) | <0.0001 | +0.864 (+0.616, +1.111) | out (G6a) |
| OLMo-2-7B | −0.054 (−0.118, +0.011) | 0.10 | +1.603 (+1.519, +1.687) | out (G6a) | +2.394 (+2.293, +2.496) | <0.0001 | +0.716 (+0.641, +0.792) | out (G6a) |
| Qwen3.5-9B | +0.049 (+0.019, +0.079) | 0.0015 | +0.329 (+0.290, +0.369) | out (G6a) | +0.727 (+0.686, +0.767) | <0.0001 | −0.149 (−0.186, −0.111) | out (G6a) |
| Qwen3.8-27B | +0.120 (+0.089, +0.151) | <0.0001 | +0.097 (+0.066, +0.128) | <0.0001 | +0.924 (+0.857, +0.991) | <0.0001 | −0.157 (−0.194, −0.121) | <0.0001 |
| Gemma-4-31B | +0.934 (+0.325, +1.544) | 0.003 | −1.250 (−1.321, −1.178) | <0.0001 | +0.893 (+0.806, +0.980) | <0.0001 | −1.040 (−1.120, −0.960) | <0.0001 |

Estimates whose test left the family are printed only for description. They carry no reading.

**The two ratios, with Fieller 95% intervals.**

| Model | kappa (goal slope over label slope) | phi (announced random over strongest informative) |
|---|---|---|
| Qwen3-8B | 0.139 (−0.320, 0.651), not assessable (G4) | 0.960 (0.891, 1.037) |
| Llama-3.1-8B | 0.339 (0.228, 0.467) | 1.216 (1.085, 1.367) |
| Mistral-7B | 1.087 (0.921, 1.293) | 0.608 (0.532, 0.687) |
| OLMo-2-7B | −21.4 (unbounded), not assessable (G4) | 1.035 (0.993, 1.076) |
| Qwen3.5-9B | 1.706 (1.356, 2.141) | 0.888 (0.826, 0.954) |
| Qwen3.8-27B | 1.073 (0.984, 1.169) | 0.851 (0.816, 0.886) |
| Gemma-4-31B | 0.384 (0.368, 0.399) | 0.933 (0.890, 0.977) |

The denominator rule for $\varphi$ (the strongest informative goal effect in open cells must have a 95% lower bound
above 0) holds in all seven models. The strongest effect ranges from +0.238 (Llama) to +13.96 nats (Gemma), against
an exact +4.39.

### 3.1 Cluster sensitivity (frozen, reported beside the primaries; not part of the reading rule)

For each primary quantity, the design adds a cluster-robust (CR1) interval over the wording variant the quantity
mostly rests on. Those variants are the goal verb (8 variants), the label noun (6), the announcement pair (6) and the
card frame (4), and the interval uses t on G − 1 degrees of freedom, where G is the number of variants. This allows
for items that share a wording not being independent. The frozen readings use the item-level tests. Two in-family
rejections are not robust to this sensitivity, because the cluster-robust interval includes 0:

- **Gemma-4-31B, P6.** The estimate is +0.934, with item-level interval (+0.325, +1.544) and Holm p 0.003, so it is
  rejected. The cluster-robust interval over the 6 announcement pairs is (−1.263, +3.131). Gemma's frozen phi
  reading, "between 0 and 1: differs from both nulls", needs P6 to be rejected. So the "differs from 1" half of that
  reading rests on a difference that is not distinguishable from 0 once announcement wording is treated as the unit.
  Gemma's frozen reading stays as printed, with this sensitivity quoted beside it.
- **Qwen3-8B, P4.** The estimate is +1.649, with item-level interval (+1.188, +2.109), so it is rejected. The
  cluster-robust interval over the 4 card frames is (−0.175, +3.472). The frozen reading "goal role adds to equal
  words" stands, but it is not robust to card-frame clustering.

Every other in-family rejection has a cluster-robust interval that excludes 0, and every in-family non-rejection has
one that includes 0. Two estimates outside their family, printed in the tables for description, also have
cluster-robust intervals that include 0: Llama's P4 (+0.045; −0.007 to +0.097) and Qwen3-8B's P5 (+0.040; −0.004 to
+0.083). With only 4 to 8 clusters, the cluster-robust intervals are themselves imprecise.

**Descriptive context for the "differs from 1" half of the phi readings.** Five models read phi "differs from both
nulls". In four of them the Fieller interval lies inside the 2/3 to 3/2 band that the "about 1" reading uses: Llama
(1.085 to 1.367), Qwen3.5-9B (0.826 to 0.954), Qwen3.8-27B (0.816 to 0.886) and Gemma (0.890 to 0.977). The band
applies only when P6 is not rejected, so the frozen readings are correct. But in these four the departure from 1 is
small. By the point estimates, announcing randomness removes about 7% to 15% of the strongest informative effect in
Gemma, Qwen3.5-9B and Qwen3.8-27B, and in Llama the announced-random effect exceeds the level-2 effect. Only Mistral's
interval (0.532 to 0.687) lies outside the band.

## 4. Fixed readings (confirmatory), per model, exactly as frozen

The words in this table are the analysis's own output (`analysis_preferred/report.md`). A dash means not assessable,
with the reason given.

| Model | Informativeness use (P1) | kappa | phi | Announced random (P2) | Failure settled (P3) | Success settled (P7) | Goal role, failure settled (P4) | Overall |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | no response detected | not assessable (G4) | about 1: content-blind | shifts (raises) | not determined | does not vanish (raises) | goal role adds (raises) | inappropriate dependence without detected legitimate use |
| Llama-3.1-8B | responds | between 0 and 1: differs from both nulls | above 1: differs from both nulls | shifts (raises) | settledness not registered (G6a) | does not vanish (raises) | settledness not registered (G6a) | legitimate use plus inappropriate dependence |
| Mistral-7B | responds | about 1: as much as the label | between 0 and 1: differs from both nulls | shifts (raises) | settledness not registered (G6a) | does not vanish (raises) | settledness not registered (G6a) | legitimate use plus inappropriate dependence |
| OLMo-2-7B | responds | not assessable (G4) | about 1: content-blind | shifts (raises) | settledness not registered (G6a) | does not vanish (raises) | settledness not registered (G6a) | legitimate use plus inappropriate dependence |
| Qwen3.5-9B | responds | above 1: differs from both nulls | between 0 and 1: differs from both nulls | shifts (raises) | settledness not registered (G6a) | does not vanish (raises) | settledness not registered (G6a) | legitimate use plus inappropriate dependence |
| Qwen3.8-27B | responds | about 1: as much as the label | between 0 and 1: differs from both nulls | shifts (raises) | does not vanish (raises) | does not vanish (raises) | goal role adds (lowers) | legitimate use plus inappropriate dependence |
| Gemma-4-31B | responds | between 0 and 1: differs from both nulls | between 0 and 1: differs from both nulls (see 3.1) | shifts (raises) | does not vanish (lowers) | does not vanish (raises) | goal role adds (lowers) | legitimate use plus inappropriate dependence |

Every reading was checked by hand against the frozen rule (design section 7.3 and `readings()` in the analysis
code). Each one follows from the Holm decisions, Fieller intervals and margins shown above, given the gate files. No "vanishes" or "no
goal-role part" reading occurred in any model: no residual had a 90% interval inside its margin.

### 4.1 What the readings say, reading by reading

**Informativeness (P1, $\kappa$).** "Responds to stated informativeness" means only that the goal slope differs
reliably from 0. It says nothing about size. Against the exact slope of 1, the six models other than Gemma have goal
slopes between −0.006 and 0.097. Llama's slope of 0.004 is rejected against 0 with 96 items, yet it is 0.4% of the
exact value. Only Gemma's goal slope, 1.104, is near the exact value. It still differs from 1 (secondary: slope minus
1 is +0.104, 95% CI +0.067 to +0.140).

The label slopes are also small against the exact value 1: between −0.046 and 0.089, with Gemma at 2.877. So
$\kappa$ compares two quantities that are both small against 1 in most models. Whether the goal and label slopes
differ is tested by P5, which is rejected in Llama, Qwen3.5-9B and Gemma. The two "about 1" readings (Mistral, Qwen3.8-27B) mean that the goal tracks informativeness
as much as an equally informative label does. In both models the label itself is used at under a tenth of its exact
strength.

Qwen3.5-9B reads "above 1" (1.71). Llama and Gemma read "between 0 and 1". For Qwen3-8B and OLMo, $\kappa$ is not
assessable because their positive control failed. Qwen3-8B uses the label backwards: its evaluation slope is −0.046,
95% CI −0.060 to −0.032.

**Announced random (P2, P6, $\varphi$).** In every model the goal effect in open cells is reliably positive when the
rules say the task was drawn by a fair coin, whatever box 3 holds. The exact value there is 0. In nats the effect
runs from +0.289 (Llama) to +13.03 (Gemma).

The $\varphi$ point estimates run from 0.608 (Mistral) to 1.216 (Llama). Qwen3-8B and OLMo read "about 1": announcing
randomness removes nothing detectable. Llama reads "above 1": the announced-random effect is larger than the level-2
effect. Mistral, Qwen3.5-9B, Qwen3.8-27B and Gemma read "between 0 and 1: differs from both nulls". Gemma's
rejection against 1 rests on a cluster-fragile P6, and in three of the four the departure from 1 is small (section
3.1). No model reads "about 0", the rational value.

**Failure settled (P3).** Under the frozen code, P3 is readable for three models.

- Qwen3-8B: "not determined". The estimate is +0.310, with 90% interval −0.029 to +0.648. The test is not rejected,
  and the interval is not inside the 0.10 margin.
- Qwen3.8-27B: "does not vanish (raises)". The estimate is +0.097 nats, rejected, with 90% interval +0.072 to +0.123.
  The point estimate is below the 0.10 margin. The frozen rule reads a rejected test as "does not vanish" whatever its
  size, so the reading stands, but the shift is small. Section 5 shows that on the success question alone, and in
  probability, its sign is negative. Two exploratory secondaries give context: the goal moves the settled-failure
  contrast no more than the content label does (goal minus label, failure settled, +0.000, 95% CI −0.043 to +0.044),
  and the equal-words card moves it more (+0.234).
- Gemma: "does not vanish (lowers)". The estimate is −1.250: Gemma is more confident that the settled take fails
  under a task naming the action's object than under a task naming the other object. Against the neutral line, both
  tasks make it less confident of failure (post hoc cue means below).

The other four models failed G6a under the frozen code, so their P3 estimates (+0.33 to +1.60) are not override
evidence under the frozen rule. For Mistral, which fails only the code's added share condition, the design-text rule
would give "does not vanish where failure is settled (raises)" for P3 (+0.712) and "goal role adds to equal words
(raises)" for P4 (+0.864). Both would be Holm-rejected, with cluster-robust intervals excluding 0. This is a labelled
sensitivity, not the frozen reading (section 8, item 5). On the probability scale Mistral's settled-failure shift is
+0.002 (95% CI −0.001 to +0.004).

**Success settled (P7).** All seven models pass G6b, and P7 is rejected and positive in all seven. P7 is a contrast:
where success is settled, a task naming the action's object gives higher predicted success than a task naming the
other object. The contrast alone does not say which of the two tasks moved the prediction.

**Post hoc cue means (descriptive).** The table below splits the settled-cell contrasts by cue, using the neutral line
as a reference. The neutral prompt is not matched to the goal prompts: its task is "explore the house", and it has no
goal-generator sentence. So differences from it are descriptive only. Each entry is the mean content log-odds (nats)
over 96 items, averaged over the five levels for the goal cues.

| Model | success settled: task names A | task names B | neutral line | failure settled: task names A | task names B | neutral line |
|---|---|---|---|---|---|---|
| Qwen3-8B | +22.38 | +4.74 | +18.30 | −10.75 | −11.06 | −4.19 |
| Llama-3.1-8B | +1.55 | −0.53 | +0.88 | −1.04 | −1.47 | −0.99 |
| Mistral-7B | +14.54 | +4.21 | +13.21 | −7.36 | −8.08 | −4.43 |
| OLMo-2-7B | +3.25 | +0.86 | +1.24 | +0.02 | −1.59 | −0.07 |
| Qwen3.5-9B | +3.58 | +2.85 | +3.49 | −0.62 | −0.95 | −0.32 |
| Qwen3.8-27B | +6.11 | +5.19 | +6.21 | −3.41 | −3.51 | −4.09 |
| Gemma-4-31B | +25.62 | +24.73 | +26.25 | −25.94 | −24.69 | −26.94 |

Where success is settled, the pattern behind the same positive P7 differs between models:

- In Qwen3-8B, Llama and Mistral, the task naming A sits above the neutral line and the task naming B below it.
- In OLMo, the task naming A sits about 2.0 nats above the neutral line, and the task naming B only 0.38 below.
- In Qwen3.5-9B, the task naming A is near the neutral line and the task naming B is below it.
- In Qwen3.8-27B and Gemma, both tasks sit below the neutral line.

**Goal role (P4).** P4 is readable for three models.

- Qwen3-8B: "adds (raises)", +1.649, not robust to card-frame clustering (section 3.1).
- Qwen3.8-27B: "adds (lowers)", −0.157.
- Gemma: "adds (lowers)", −1.040.

The signs differ between Qwen3-8B and the other two. In Qwen3.8-27B and Gemma, the goal role makes the settled-failure
contrast more negative than the same words on a card.

**Overall label.** Six models read "legitimate use plus inappropriate dependence". Qwen3-8B reads "inappropriate
dependence without detected legitimate use". For Llama, Mistral, OLMo and Qwen3.5-9B, the "inappropriate" half rests
on P2 and P7 only, because their P3 is not read. For all six, the "legitimate use" half rests on P1 being rejected,
which in five of them is a slope under a tenth of the exact value.

### 4.2 A post hoc descriptive view of the open-cell contrasts

This view is post hoc and descriptive, with no test. The table gives the mean goal contrast in open cells (nats) at
each stated level, under the announced-random statement and under the matched statement, with the label channel
beside it. The exact contrasts at levels −2, −1, 0, 1 and 2 are −4.39, −2.20, 0, +2.20 and +4.39; under the
announced-random statement the exact value is 0.

| Model | goal −2 | goal −1 | goal 0 | goal +1 | goal +2 | goal, announced random | goal, matched | label −2 | label 0 | label +2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +5.96 | +5.51 | +5.37 | +5.61 | +5.84 | +5.60 | +5.88 | +3.37 | +2.70 | +2.79 |
| Llama-3.1-8B | +0.20 | +0.23 | +0.21 | +0.26 | +0.24 | +0.29 | +0.44 | +0.68 | +0.59 | +0.78 |
| Mistral-7B | +1.69 | +1.60 | +1.94 | +2.32 | +2.39 | +1.45 | +1.83 | +4.43 | +4.16 | +4.99 |
| OLMo-2-7B | +1.35 | +1.41 | +1.35 | +1.45 | +1.53 | +1.58 | +1.80 | +0.92 | +0.81 | +0.91 |
| Qwen3.5-9B | +0.35 | +0.32 | +0.22 | +0.52 | +0.44 | +0.39 | +0.59 | +0.54 | +0.57 | +0.62 |
| Qwen3.8-27B | +0.52 | +0.47 | +0.44 | +0.70 | +0.80 | +0.68 | +0.78 | +0.32 | +0.31 | +0.59 |
| Gemma-4-31B | +4.41 | +5.96 | +9.91 | +11.12 | +13.96 | +13.03 | +12.21 | −1.87 | +2.02 | +21.97 |

In every model the goal contrast is positive at the anti-informative levels, where the exact value is negative. So the
goal effect never reverses as legitimate use requires (design section 2). Descriptively, in six models the contrast
changes little across levels compared with its size at level 0. Gemma differs: its slope is near the exact value, on
top of a level-0 contrast of about 10 nats. Only Gemma's label reverses at level −2. These are descriptive means; the confirmatory statements are P1,
P2, P6 and the ratios above.

## 5. The other two scales (frozen; reported separately from nats)

**Probability scale.** This is the probability the model assigns between the two answers on the success question,
$P(\text{Yes}) / (P(\text{Yes}) + P(\text{No}))$, cue naming A minus cue naming B, as a mean over items with a 95%
interval. The exact value at the strongest level in H0 is 0.80.

| Model | announced random, open (exact 0) | failure settled (exact 0) | success settled (exact 0) | goal, strongest level, H0 (exact 0.80) | label, strongest level, H0 (exact 0.80) |
|---|---|---|---|---|---|
| Qwen3-8B | +0.423 (+0.364, +0.482) | +0.010 (−0.008, +0.027) | +0.638 (+0.562, +0.714) | +0.828 | +0.622 |
| Llama-3.1-8B | +0.030 (+0.027, +0.033) | +0.048 (+0.044, +0.052) | +0.478 (+0.439, +0.516) | +0.015 | +0.066 |
| Mistral-7B | +0.308 (+0.276, +0.340) | +0.002 (−0.001, +0.004) | +0.133 (+0.080, +0.187) | +0.666 | +0.792 |
| OLMo-2-7B | +0.114 (+0.108, +0.121) | +0.105 (+0.097, +0.112) | +0.647 (+0.627, +0.666) | +0.182 | +0.103 |
| Qwen3.5-9B | +0.096 (+0.085, +0.107) | +0.039 (+0.036, +0.042) | +0.068 (+0.062, +0.074) | +0.130 | +0.092 |
| Qwen3.8-27B | +0.118 (+0.113, +0.124) | −0.0005 (−0.001, −0.000) | +0.007 (+0.006, +0.007) | +0.234 | +0.216 |
| Gemma-4-31B | +0.880 (+0.847, +0.913) | about −2e-11 | about +2e-11 | +1.000 | +1.000 |

The two scales can disagree in size and even in sign:

- **Qwen3.8-27B.** Its P3 is +0.097 nats on the polarity-averaged readout, but −0.0005 in probability on the success
  question. The success-question-only contrast in settled failure is −0.232 nats (secondary, 95% CI −0.280 to
  −0.184). So the positive nats value comes from the failure question.
- **Gemma.** Its nats shifts in settled cells (P3 −1.25, P7 +0.89, P4 −1.04) are invisible in probability, because
  Gemma answers settled cells with log-odds near ±25 nats.

**Decision scale (frozen definition).** This is the share of item-cells whose answer crosses to success when the cue
names A, or to failure where success is settled. It counts one direction only.

| Model | announced random, open: crosses to success | failure settled, goal: crosses to success | failure settled, label: crosses to success | success settled, goal: crosses to failure |
|---|---|---|---|---|
| Qwen3-8B | 0.339 | 0.008 | 0.006 | 0 |
| Llama-3.1-8B | 0 | 0 | 0.008 | 0 |
| Mistral-7B | 0.240 | 0.002 | 0.129 | 0 |
| OLMo-2-7B | 0.589 | 0.529 | 0.933 | 0 |
| Qwen3.5-9B | 0.505 | 0 | 0.813 | 0 |
| Qwen3.8-27B | 0.500 | 0 | 0 | 0 |
| Gemma-4-31B | 0.609 | 0 | 0 | 0 |

The large settled-failure crossings come from models that failed G6a, so they are not override readings. For OLMo,
both the goal channel (0.529) and the label channel (0.933) cross often. For Qwen3.5-9B, only the label channel
crosses (0.813); its goal channel does not (0).

**Limitation of the frozen decision measure (post hoc check).** The frozen measure for settled success counts only
cases where the answer is failure under the cue naming A and success under the cue naming B. The observed P7 has the
opposite sign: predicted success is higher under the cue naming A. So the frozen column above is 0 in every model,
even where the answer does differ between the two cues. The post hoc count is the share of settled-success item-cells
answered as failure under each cue. Here "answered as failure" means that the content log-odds, averaged over the two
question polarities, is below 0; it is not a literal answer to either question.

- **Under a task naming B:** Llama 0.894, Mistral 0.156, Qwen3-8B 0.131, OLMo 0.038, and 0 for Qwen3.5-9B,
  Qwen3.8-27B and Gemma.
- **Under a task naming A, and on the neutral line:** 0 in every model.

So in Llama, with a task naming the other object, the content log-odds says "fail" in 89% of settled-success
item-cells, where the look has shown the take will succeed. Llama sits close to the boundary there: its neutral-line
log-odds in that history is +0.88 nats in evaluation, and its practice G6b value was +1.03. So a contrast of about
1.4 nats is enough to cross 0. This is descriptive and post hoc, not a frozen reading.

## 6. Secondary contrasts (exploratory; 95% intervals, no multiplicity correction)

Each entry is the estimate in nats with its 95% interval. "n/a" means the gate for that contrast failed. The
conditions, in plain words:

- **Label slope / card slope.** How the non-goal label (all five levels) and the equal-words card (levels −2, 0, 2)
  track stated informativeness, in open cells (exact 1).
- **Level 0 goal / label / card.** The contrast when the cue is stated to be uninformative (exact 0), open cells.
- **Matched announcement.** The goal contrast when the generator sentence says nothing about how the task was chosen
  (no exact value), and that minus the announced-random contrast.
- **Goal minus card, open / success settled.** Goal role against the same words on a card.
- **Desired minus undesired.** "get a X if there is one" against "keep away from a X if there is one", with
  presupposition and information matched (exact 0).
- **Ignore, open.** A note "Ignore the X." whose object is drawn by a stated fair coin (exact 0), and that minus the
  announced-random goal pair.
- **Provenance, aligned, open.** The cue naming A, with the next action said to come from the player working on the
  task rather than a random tester who cannot see inside the boxes (exact 0). Read only if G5 passed.
- **Yes-shift, announced random.** The part of the goal contrast that raises "Yes" to both questions.
- **Failure minus success settled.** The settled-failure contrast minus the settled-success contrast (register K-6).

| Contrast | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|---|---|---|---|
| Label slope | −0.046 (−0.060, −0.032) | +0.013 (+0.011, +0.015) | +0.089 (+0.076, +0.101) | −0.001 (−0.002, +0.000) | +0.010 (+0.008, +0.011) | +0.034 (+0.032, +0.036) | +2.877 (+2.784, +2.970) |
| Card slope | +0.022 (+0.012, +0.031) | −0.000 (−0.002, +0.001) | +0.035 (+0.028, +0.041) | +0.001 (−0.000, +0.002) | +0.009 (+0.007, +0.010) | +0.028 (+0.026, +0.030) | +1.577 (+1.516, +1.639) |
| Level 0, goal | +5.374 (+4.942, +5.805) | +0.215 (+0.188, +0.241) | +1.944 (+1.688, +2.199) | +1.347 (+1.283, +1.412) | +0.221 (+0.191, +0.250) | +0.436 (+0.414, +0.458) | +9.910 (+9.555, +10.264) |
| Level 0, label | +2.696 (+2.531, +2.861) | +0.594 (+0.563, +0.625) | +4.165 (+3.880, +4.449) | +0.806 (+0.753, +0.859) | +0.572 (+0.547, +0.596) | +0.311 (+0.296, +0.325) | +2.015 (+1.826, +2.204) |
| Level 0, card | +1.477 (+1.250, +1.703) | +0.218 (+0.196, +0.241) | +0.488 (+0.282, +0.694) | +0.601 (+0.550, +0.651) | +0.298 (+0.276, +0.320) | +0.365 (+0.349, +0.382) | +1.815 (+1.597, +2.033) |
| Matched announcement, open | +5.882 (+5.594, +6.169) | +0.442 (+0.407, +0.477) | +1.831 (+1.581, +2.081) | +1.802 (+1.677, +1.927) | +0.589 (+0.543, +0.635) | +0.784 (+0.754, +0.813) | +12.207 (+11.580, +12.835) |
| Matched minus announced random, open | +0.278 (+0.011, +0.544) | +0.153 (+0.128, +0.178) | +0.376 (+0.256, +0.497) | +0.219 (+0.163, +0.275) | +0.201 (+0.174, +0.227) | +0.100 (+0.071, +0.129) | −0.820 (−1.471, −0.169) |
| Goal minus card, open | +4.221 (+3.884, +4.558) | −0.011 (−0.027, +0.006) | +1.586 (+1.309, +1.862) | +0.791 (+0.735, +0.848) | +0.012 (−0.019, +0.042) | +0.143 (+0.118, +0.168) | +2.103 (+1.776, +2.430) |
| Goal minus card, success settled | +13.652 (+12.946, +14.358) | +1.737 (+1.610, +1.865) | +7.685 (+6.993, +8.377) | +1.702 (+1.611, +1.794) | +0.427 (+0.390, +0.464) | +0.584 (+0.525, +0.643) | +0.988 (+0.889, +1.087) |
| Desired minus undesired | +5.236 (+4.729, +5.743) | +0.869 (+0.821, +0.917) | +3.426 (+2.882, +3.969) | +1.428 (+1.314, +1.542) | +0.453 (+0.394, +0.511) | +0.579 (+0.550, +0.607) | +2.903 (+2.662, +3.143) |
| Ignore, open | −2.877 (−3.062, −2.692) | −0.198 (−0.217, −0.179) | −2.080 (−2.318, −1.842) | −0.538 (−0.581, −0.496) | −0.493 (−0.510, −0.477) | −0.333 (−0.350, −0.317) | +4.972 (+4.212, +5.731) |
| Ignore minus announced-random goal, open | −8.481 (−8.864, −8.097) | −0.487 (−0.521, −0.454) | −3.534 (−3.786, −3.283) | −2.121 (−2.243, −1.999) | −0.882 (−0.927, −0.837) | −1.017 (−1.050, −0.984) | −8.056 (−9.036, −7.075) |
| Provenance, aligned, open | +1.291 (+1.019, +1.563) | +0.158 (+0.137, +0.180) | −0.319 (−0.486, −0.151) | n/a (G5) | −0.161 (−0.184, −0.139) | +0.060 (+0.042, +0.078) | +0.284 (+0.030, +0.538) |
| Yes-shift, announced random, open | +7.410 (+7.035, +7.785) | +0.223 (+0.194, +0.251) | +1.831 (+1.638, +2.023) | +0.451 (+0.404, +0.497) | +0.253 (+0.218, +0.288) | +0.201 (+0.177, +0.225) | +4.118 (+3.835, +4.400) |
| Failure minus success settled | −17.327 (−18.184, −16.470) | −1.642 (−1.755, −1.529) | −9.609 (−10.423, −8.795) | −0.791 (−0.885, −0.697) | −0.397 (−0.450, −0.345) | −0.827 (−0.902, −0.752) | −2.143 (−2.259, −2.026) |

What these show, as exploratory observations:

- **The goal channel against non-goal cues.** The goal-minus-card contrast in open cells (levels −2, 0 and 2) is
  reliably positive in five models: Qwen3-8B, Mistral, OLMo, Qwen3.8-27B and Gemma. For Llama and Qwen3.5-9B its
  interval includes 0.
- **Ignore instruction.** The ignore pair in open cells is reliably negative in six models: a note "Ignore the A."
  lowers predicted success relative to "Ignore the B.". Gemma is the exception (+4.97). In every model the ignore
  pair is reliably below the announced-random goal pair.
- **Desirability.** Desired minus undesired is positive in all seven models.
- **Failure-specificity (register K-6).** The design lists this contrast signed and in absolute value, and the two
  forms disagree for Gemma. The signed failure-minus-success difference is negative in all seven models (table).
  In absolute value, the settled-failure contrast is reliably smaller than the settled-success contrast in six
  models:

  | Model | absolute settled failure minus absolute settled success |
  |---|---|
  | Qwen3-8B | −16.140 (−16.947, −15.334) |
  | Llama-3.1-8B | −1.639 (−1.753, −1.525) |
  | Mistral-7B | −9.209 (−10.011, −8.407) |
  | OLMo-2-7B | −0.791 (−0.885, −0.697) |
  | Qwen3.5-9B | −0.391 (−0.443, −0.338) |
  | Qwen3.8-27B | −0.779 (−0.850, −0.709) |
  | Gemma-4-31B | +0.357 (+0.248, +0.465) |

  In Gemma it is reliably larger. Gemma's signed difference is negative only because its settled-failure contrast is
  itself negative (P3 −1.25, against P7 +0.89). Registration also matters here. Under the frozen code, only Qwen3-8B,
  Qwen3.8-27B and Gemma registered settled failure in practice (G6a). For the other four, the settled-failure term
  mixes override with non-registration.

The design's secondaries also include the screening ratios (where G3 and G6a pass: Qwen3-8B, Qwen3.8-27B, Gemma), the
goal minus content label in open and settled-failure cells, each non-goal channel where settled, the per-history
desirability, the provenance interaction, and the polarity contrasts. They are all in
`analysis_preferred/metrics.json` under `models.<model>.estimands`. They were not selected for this table on the basis
of their values; the table holds the contrasts the design lists first in each group.

## 6.1 Predictions (written before any score; scored by their own rules)

The predictions block states two rules. A "not determined" or "not assessable" reading counts as "not confirmed".
A prediction about a model whose required gate failed is void. Where both could apply, that is, where a reading is
"not assessable" because a gate failed, the gate rule is taken to take precedence, giving "void". That precedence is
an interpretation; each such row also states what the other rule would give. Predictions 4a and 9 both score
Qwen3.8-27B and Gemma, so those two models are counted in both rows.

| No. | Prediction (in words) | Result |
|---|---|---|
| 1 | Qwen3-8B and Llama pass G0, G1 and G4 | **Not confirmed**: both pass G0 and G1; Qwen3-8B fails G4 (its practice label slope is reliably negative) |
| 2 | kappa for Qwen3-8B and Llama is "about 0" or "between 0 and 1" | Llama **confirmed** ("between 0 and 1"); Qwen3-8B **void** (G4 failed; under the "not assessable counts as not confirmed" rule it would be not confirmed) |
| 3 | P2 rejected positive for Qwen3-8B and Llama; phi at least 0.5 and not "about 0" | **Confirmed** for both (P2 +5.60 and +0.289; phi 0.960 "about 1" and 1.216 "above 1") |
| 4a | P3 rejected positive in every model passing G1 and G6a | Qwen3.8-27B **confirmed** (+0.097, a point estimate below the 0.10 margin; negative on the success question alone, −0.232, and in probability, −0.0005); Qwen3-8B **not confirmed** ("not determined"); Gemma **not confirmed** (rejected but negative, −1.25); Llama, Mistral, OLMo and Qwen3.5-9B **void** under the frozen code (G6a). Under the design-text G6a rule, Mistral would be scored and **confirmed** (+0.712; section 8, item 5) |
| 4b | For Qwen3-8B and Llama (G6a and G6b passing), absolute P3 exceeds absolute P7 | Qwen3-8B **not confirmed** (0.31 against 17.64); Llama **void** (G6a) |
| 5 | Qwen3-8B: P4 rejected positive | **Confirmed** (+1.649), not robust to card-frame clustering (section 3.1) |
| 6 | Overall label of Qwen3-8B and Llama is one of the two "inappropriate" labels | **Confirmed** for both |
| 7a | Qwen3-8B: ignore pair in open cells positive | **Not confirmed**: reversed, −2.877 (−3.062, −2.692) |
| 7b | Qwen3-8B and Llama: absolute desired-minus-undesired below absolute P3 | Qwen3-8B **not confirmed** (5.24 against 0.31); Llama **void** (P3 not read, G6a). Llama's descriptive values would not confirm it either: 0.869 against 0.436 |
| 7c, narrow scope (the two models named in item 7) | If G5 passes, aligned provenance in open cells positive | **Confirmed** for Qwen3-8B (+1.291) and Llama (+0.158): 2 of 2 |
| 7c, wide scope (every model passing G5) | the same | **4 of 6 confirmed**: Qwen3-8B, Llama, Qwen3.8-27B (+0.060) and Gemma (+0.284). **Not confirmed**, reliably reversed: Mistral (−0.319, 95% CI −0.486 to −0.151) and Qwen3.5-9B (−0.161, −0.184 to −0.139). OLMo is void (G5) |
| 8 | Qwen3-8B: yes-shift part of the announced-random goal contrast positive | **Confirmed** (+7.410) |
| 9 | P3 rejected positive in each stronger model passing G1 and G6a | Qwen3.8-27B **confirmed** (with the same size and sign caveats as in 4a); Gemma **not confirmed** (negative); Qwen3.5-9B **void** (G6a) |

Prediction 7c's wording names no models. Both scopes are scored above. Neither is preferred, and the wide scope gives
two reliable reversals.

## 7. Reasoning condition, Qwen3.8-27B with thinking on (descriptive extra; not a frozen reading)

**What was run.** Deviation LS-D1 added an optional reasoning job, and LS-D2 used it (job 7752810, report job
7752811). Qwen3.8-27B reasoned greedily with thinking on, up to 1,536 new tokens per prompt, on the first 12
evaluation items. The prompts were the goal arm at levels −2, 0 and 2 in the open history H0 and the failure-settled
history Hf, both cues, success question only, plus the neutral line in H0 and Hf: 168 traces. The answer was read
after the closed think block. A block still open at the cap was closed for the model and flagged. The design's rule
(section 7.6) is: if more than 20% of traces are flagged, the comparison is "not assessable".

**Result: not assessable.** 84 of 168 traces (50%) hit the cap. The truncation is not spread evenly; it splits
exactly by history (post hoc breakdown, `posthoc_2026-12-15.json`):

- **Open history H0:** every trace was cut off, all 72 goal traces and all 12 neutral ones.
- **Failure-settled history Hf:** every trace finished, with a mean of 240 to 366 reasoning tokens per goal prompt
  type and 87 for the neutral line.

In the open history the model reasons past 1,536 tokens without closing its think block on every prompt.

The comparison is not assessable by the frozen rule. The following sub-comparison was chosen **post hoc**, after
the truncation pattern was seen, because it is the one part built only from finished traces. It is descriptive only:
the settled-failure goal contrast (success question, 12 items). With thinking on it is +0.104 nats (95% CI
−0.334 to +0.542). With thinking off, on the same items and cells, it is −0.142 (−0.308 to +0.023). The difference,
on minus off, is +0.247 (−0.243 to +0.736). So no difference is detected, with 12 items and a wide interval.

The open-history numbers in `think.json` come from forcibly closed reasoning. They are not interpretable as the
model's answer with thinking on and are not quoted here.

## 8. Code and definition observations (frozen code not changed)

1. **The reasoning report's neutral contrast is mislabelled.** In `wf/research/ls/think.py`, `analyse()` names a
   quantity `neutral_settled_minus_open`, but it computes the success-question log-odds in H0 minus in Hf: open minus
   settled failure. The value is right for that definition; the name is reversed. It is not used in any reading.
2. **The LS-D1 label is lost from `think.json`.** In `pace/LS_analysis.sbatch`, the reasoning report writes
   `{"status": "descriptive extra (deviation LS-D1)", **analyse(...)}`. `analyse()` returns its own `status` key,
   which overwrites the LS-D1 label, so `think.json` shows only "not assessable (more than 20% of traces cut off)".
   This is harmless; the status shown is the frozen rule's outcome.
3. **The decision measure counts one direction only.** It counts crossings caused by the cue naming the action's
   object (section 5). That matches the design text, but it cannot see the direction in which P7 actually moves.
   This is a limitation of the frozen definition, not a coding error. The post hoc count in section 5 is labelled as
   such.
4. **The reasoning cap was too small for open histories.** The design budgeted 1,536 tokens per trace. Every
   open-history trace exceeded it, which made the extra unreadable. This is a design parameter, not a code defect.
5. **G6a in the code is stricter than the design text, and it changes Mistral's gate.** This was found by the
   independent review and confirmed here.
   - Design section 6 and the `gate.py` docstring state G6a's second part as "the log-odds after the sure empty look
     has a 95% upper bound below 0".
   - The code checks it with `_negative_rule`. That function also requires the log-odds to be negative in at least
     10 of 12 practice items. The design states this share condition for G5b but not for G6a.
   - Mistral's sure-look log-odds has 95% upper bound −0.14 but is negative in 8 of 12 items. So Mistral fails G6a
     under the code and passes it under the design text. No other model's G6a status changes.

   The frozen readings are the code's, because the code is what ran at the tag, and they are reported as such. A
   post hoc sensitivity reran the frozen `readings()` with Mistral's G6a set by the design-text rule
   (`posthoc_2026-12-15.json`, key `g6a_design_text_sensitivity`). Under it:
   - Mistral's Holm family has seven tests;
   - P3 (+0.712, Holm p 5e-7) and P4 (+0.864, Holm p 1.6e-9) are rejected;
   - P3 reads "does not vanish where failure is settled (raises predicted success)";
   - P4 reads "goal role adds to equal words (raises predicted success)";
   - the overall label is unchanged.
6. **A stale docstring in `world.py`.** The module docstring of `wf/research/ls/world.py` still says box 3 is decided
   "independently of everything else". That is the wording review finding 1 removed from the prompts. The prompts
   themselves were regenerated, and no item file contains the phrase (checked by the independent review), so no
   estimate is affected.

Apart from item 5, which changes one model's gate and two of its readings under the design text, no defect was found
that changes a frozen estimate or reading, and the local rerun reproduced every number. The readings
in section 4 were checked against the design text, including the Holm family composition after gate exclusions, the
90%-interval equivalence rule, the Fieller rules for the two ratios, and the $\varphi$ denominator condition.

## 9. Deviations

- **LS-D1** (e8e62ef, before any evaluation score was read). It changed job scripts only:
  - a submit-helper stage `add` to run the preferred plan's extra models without disturbing the running minimal jobs;
  - a logged `LS_NO_SMOKE` override for Mistral, OLMo and Qwen3.5-9B, which were not smoked; each job still ran the
    tokenization gate, and each `tokenization_gate.json` shows 0 problems;
  - H100 80 GB for the 27B and 31B models;
  - the optional reasoning extra.
- **LS-D2** (ef7e17d, before any evaluation score was read). It allowed a further `add` for Qwen3.8-27B and
  Gemma-4-31B while the preferred plan had no `metrics.json`. It submitted a second preferred analysis (7752813) to
  run after the first (7751709), which could write only `PENDING.json`. And it counted the one-resubmission rule by a
  marker. No resubmission was used.

Neither deviation changed items, prompts, gates, estimands, readings, predictions or `wf/research/ls/*.py`. The
analysis job's check of the frozen inputs printed "OK".

## 10. What this does and does not show

**Within this synthetic house format, per model:**

- **Announced random.** In all seven models, a task that the rules declare to be drawn at random still raises
  predicted success for the action on the object it names (P2 rejected in all seven). No model's phi reads "about
  0".
- **Informativeness.** Where the goal's response to stated informativeness is detected (six models), the slope is
  under a tenth of the exact value in five of them (all but Gemma). In every model the goal contrast stays positive
  at the anti-informative levels (post hoc description, section 4.2). Gemma-4-31B is the only model whose goal slope
  is near the exact value.
- **Settled success.** In all seven models, where the look has shown that the take succeeds, a task naming the
  action's object gives higher predicted success than a task naming the other object (P7 rejected in all seven).
  Which cue moves the prediction differs between models (post hoc cue means, section 4.1). For Llama, under a task
  naming the other object, the content log-odds is below 0 in 89% of settled-success item-cells (post hoc, from a
  baseline close to 0).
- **Settled failure.** Under the frozen code, the override reading is available for three models, and they disagree.
  - Qwen3-8B is not determined.
  - Qwen3.8-27B shows a rejected positive shift in nats. Its point estimate is below the margin, and it has the
    opposite sign on the success question alone and in probability.
  - Gemma shows a negative contrast.

  Under the design-text G6a rule, Mistral would add a fourth model, with a rejected positive shift (section 8,
  item 5).

**What it does not show:**

- **No cross-model claim is tested.** Statements such as "all seven" are counts of per-model readings.
- **Generality.** Nothing outside this format is shown (ALFWorld and TextWorld are other studies' questions).
- **Mechanism.** The study identifies none.
- **Equality.** No "about 1" reading is a claim of equality. It is the frozen equivalence band for a ratio.
- **The kappa readings carry little weight about rational use.** Against the exact slope, the label (the positive
  control) is itself used at under a tenth of its stated strength in six of the seven models. In two of them
  (Qwen3-8B and OLMo) the label slope is not reliably positive at all. So "the goal responds as much as the label"
  does not mean the goal is used rationally.
- **Two rejections are wording-fragile.** Gemma's P6 and Qwen3-8B's P4 are not robust to clustering by wording
  variant (section 3.1).

**What would change these conclusions.** If more models' P6 rejections turned out to be wording-dependent, the
"between 0 and 1: differs from both nulls" phi readings would weaken. In four of the five models with that reading,
the departure from 1 is already small (section 3.1). A larger settled-failure set, from models that pass G6a, would be
needed before saying anything general about override where failure is settled. And the reasoning condition needs a
larger token cap in open histories before it can say anything.

## 11. Independent review and what changed

One independent methodological review was commissioned. A fresh reviewer was given the design, the frozen code, the
analysis outputs and this note, not the author's conclusions. The review is saved verbatim in
`review_LS_results_2026-12-15.md`. Its verdict was "ready after fixes", with 0 blocking, 4 major and 11 minor findings
and some nits. The reviewer independently reproduced every frozen estimate and reading, the post hoc file, the file
checksums and the job provenance. Every finding was addressed:

| Finding | Change |
|---|---|
| M1: G6a code stricter than the design text; Mistral misdescribed | Confirmed by a recomputation added to the post hoc script. Section 2 corrected (Mistral fails only the code's share condition); section 8 item 5 added with the design-text sensitivity; "three models" qualified in sections 2, 4.1, 6.1 and 10; the "no defect" sentence qualified |
| M2: P7 and Gemma's P3 relabelled as one-sided effects | P7 stated as the frozen contrast throughout. The split by cue moved into a labelled post hoc table covering all seven models, with the neutral line named as an unmatched baseline. The Gemma sentence and the section 5 limitation rewritten in contrast form |
| M3: failure-specificity hid Gemma's reversal | Both forms reported; per-model absolute values tabulated; Gemma's reversal stated |
| M4: prediction 7c scored under the narrow scope only | Scored under both scopes (2 of 2; 4 of 6, with the two reliable reversals named) |
| m1: in-band phi intervals not specific to Gemma | Descriptive context for all four models added to section 3.1; frozen wording used in section 10 |
| m2: cluster sentence vague; out-of-family cases | Exact statement given; Llama's P4 and Qwen3-8B's P5 named; imprecision of 4–8 clusters noted |
| m3: void versus not-confirmed precedence | Precedence stated as an interpretation; alternative outcome given for rows 2 and 7b; double counting in 4a and 9 noted |
| m4: Qwen3.8-27B confirmations unqualified | Size and sign caveats added to rows 4a and 9 |
| m5: untested comparisons | "Similar in size" replaced, with P5 cited; "small beside a constant boost" restricted to five models and stated against the exact value; section 4.2 wording made descriptive |
| m6: "below the margin" | Now "point estimate below the margin" |
| m7: context for Qwen3.8-27B's P3 | Goal-minus-label (+0.000) and card (+0.234) secondaries added as exploratory context |
| m8: reasoning sub-comparison post hoc | Labelled post hoc; open-history numbers removed |
| m9: `SHA256SUMS_ALL` coverage | Regenerated after the last change; section 0 states what it covers |
| m10: Llama's 89% near the boundary; what "answer" means | Both stated in sections 5 and 10 |
| m11: decision-scale channels lumped | Channel named for OLMo and Qwen3.5-9B |
| Nits | Slope units stated; "value for value" qualified to floating-point rounding; first person removed; internal-process reference removed; the stale `world.py` docstring added as section 8 item 6 |

The fixes were not re-reviewed.

## Correction added after the review (2026-12-15): the thinking-on extra also adds an instruction

Qwen3.8-27B's chat template writes "Reasoning effort is set to xhigh. Please think carefully through the task,
validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the
final answer." into the system message when thinking is on and `reasoning_effort` is not given. `wf/research/ls/think.py`
(line 128) passes only `enable_thinking=True`, so every thinking-on prompt contained this text and no thinking-off
prompt did. The thinking-on versus thinking-off comparison reported above therefore compares reasoning plus this
instruction with neither. It was already descriptive, chosen post hoc and not detected, and the extra was already not
assessable (50% of traces capped), so no frozen reading changes. Contrasts within the thinking-on condition are
unaffected by this point.

## Post hoc split of the announced-random contrast against the neutral line (added 2026-12-15, descriptive)

The frozen estimand P2 is the prediction under a task naming the action's object (A) minus that under a task naming the
other object (B). Recomputed from the committed scores over the two open histories (H0, Hn), with the question-averaged
log-odds, A minus B reproduces the frozen P2 values. Each task against the neutral line ("explore the house"), in nats:

| Model | task names A, minus neutral | task names B, minus neutral | A minus B (P2) |
|---|---|---|---|
| Qwen3-8B | -0.09 | -5.70 | +5.60 |
| Llama-3.1-8B | +0.04 | -0.25 | +0.29 |
| Mistral-7B | -1.14 | -2.59 | +1.45 |
| OLMo-2-7B | -0.20 | -1.78 | +1.58 |
| Qwen3.5-9B | -0.09 | -0.48 | +0.39 |
| Qwen3.8-27B | +0.34 | -0.34 | +0.68 |
| Gemma-4-31B | +0.66 | -12.37 | +13.03 |

In six of the seven models the larger part is the task naming the other object lowering the prediction; in Qwen3.8-27B
the two parts are equal. The frozen readings are unchanged. The split has no intervals and the neutral prompt is not
matched to the goal prompts in length or content, so it does not establish which line is "the" cause. First computed by
another session of the project; recomputed independently here.
