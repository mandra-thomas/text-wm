# XA results: an integrated, exploratory re-analysis of archived scores (2026-12-12)

**Status: exploratory and post hoc throughout.** XA re-reads per-probe scores that already existed. It trains nothing and uses 0 GPU-hours. The aggregate results of every source study had been read before XA was planned. No test here is confirmatory, and no number carries a reading word. Associations are descriptive and are not causal evidence. Where OLMo 2 7B and OLMo 2 1B differ, no test of that difference was pre-specified, so each such difference is called "descriptive". Every backbone comparison also compares learning rates ($10^{-3}$ for OLMo-1B, $10^{-4}$ for OLMo-7B, $3\times10^{-4}$ for Qwen), so "backbone" below always means "backbone and its learning rate together".

**Plan, review, run.**

- The plan, [XA_plan.md](XA_plan.md), was committed at 7eeb73a before any XA quantity was computed. It sets out the competing accounts, the patterns that would separate them, and which relationships are algebraic.
- One independent method-and-code reviewer found no fatal flaw and 14 points to fix. The review is saved verbatim in [review_XA_method-code_2026-12-12.md](review_XA_method-code_2026-12-12.md). Each point is answered in plan section 6, and the corrected list of algebraic relations is in section 6.1. One disclosure: the reviewer's smoke run, at one seed per cell, showed a few values before the revisions.
- The full run was ICE CPU job 7709258 at commit 2aca427 ([XA_runs.md](XA_runs.md)).
  - The planted-data tests passed first.
  - Every recomputed per-run value matched the source studies' stored metrics: 542 runs over six sources, largest absolute difference $1.1\times10^{-16}$. The 10 DR-OLMo runs have no stored per-run metrics to check against.
  - Scripts: `scripts/research/XA_lib.py`, `XA_analysis.py`, `XA_test.py` and `XA_figures.py`.

**Sources of numbers.** Every number below comes from the automatic report [XA_analysis/XA_report.md](XA_analysis/XA_report.md). It is copied unedited, and its SHA-256 is in [XA_analysis/SHA256SUMS](XA_analysis/SHA256SUMS), which also covers `XA_metrics.json`. The tables give the report section each number comes from. A few history-length and quantile values were read from `XA_metrics.json` (55 MB, kept on ICE at `research/XA/out/analysis/`), under the keys `arms.<model>|P|<world>.<quantity>_len<k>_retry` and `item_level.quantiles`. Intervals are 95% $t$ intervals over training seeds unless marked "bootstrap". The two worlds are reported separately. LR1, where the task line carries no legitimate information, is the primary world for question 2.

## 1. Data and definitions

| Label | Source study, commit | Backbone | Arms used | Seeds |
|---|---|---|---|---|
| OLMo-1B | B2, 0c51768 | OLMo-2-0425-1B | P, PR, S, Q, PRm | 3–14 (PRm 3–8) |
| OLMo-1B-mid | B2, the same runs at half of training | as above | as above | as above |
| OLMo-7B | B7Bt, aef930c | OLMo-2-1124-7B | P, PR, S, PRm | 3–8 (PRm 3–6) |
| Qwen-1.7B | FAM, a682095 | Qwen3-1.7B-Base | P, PR, S, PRm | 3–10 (PRm 3–8) |
| DR-scratch | DR, 0fa8294 | 0.41M-weight Transformer, no language pretraining | five couplings, from strongly anti-informed to strongly informed | 0–29, LR1 only |
| DR-OLMo | DR | OLMo-2-0425-1B | the same five | 0–1 (failed its competence gate; descriptive only) |
| B-1B | Workstream B | OLMo-2-0425-1B | twelve arms, including the privilege mixtures | 0–2 |

**The arms, in plain words.**

- **P** is trained on episodes of a player who can see the hidden layout.
- **PR** replays P's actions on freshly drawn layouts, so the actions carry no information.
- **S** is a player who sees only what the model sees.
- **PRm** is PR thinned to P's count of failed goal retries.
- **Q** is P with exact soft targets.
- **DR's five arms** behave identically. They differ only in how strongly the player's choice of the task's object is coupled to whether the take succeeds, from strongly negative to strongly positive.

All sources except B-1B score the same probe file (B2's, SHA-256 `39bb76e7…`). Seeds with the same number saw identical training episodes in every backbone, so the backbone comparisons are paired by seed.

**Quantities.** Write $\ell_c(i)$ for the model's log-odds of success on probe $i$ under task line $c$:

- *aligned* names the queried object;
- *other* names the other object;
- *neutral* is "explore the house".

A settled probe $i$ (the history already decides that the take fails) has an open twin $i'$, the same history with only the settling step changed. Then

$$g_i = \ell_a(i) - \ell_o(i), \qquad g'_i = \ell_a(i') - \ell_o(i'), \qquad r_i = \ell_n(i') - \ell_n(i).$$

These are, in order:

- the **settled goal effect**, whose exact value is 0 for every arm;
- the **twin goal effect**;
- **registration**, how far the settling observation lowers the neutral-line log-odds.

The **gap** is $g'_i - g_i$, and **retention** is the ratio of seed means of $g$ and $g'$. Writing $r^c_i = \ell_c(i') - \ell_c(i)$ for registration read on line $c$, the gap is an identity:

$$g'_i - g_i = r^a_i - r^o_i.$$

So "the goal effect shrinks on settled probes" means exactly the same as "the aligned line registers the failure more than the other line does". Further quantities:

- The **probability shift** is $\sigma(\ell_a) - \sigma(\ell_o)$.
- A **flip toward success** means the aligned line predicts success ($\ell_a > 0$) while the other line predicts failure. No flip toward failure occurred on any retry probe, in any arm, backbone or world, so flips below are flips toward success.
- **Dissociated** is the shared definition of addendum 3: registration at least $\ln 2$, a goal effect above 0.25 nats, and an aligned-line probability above 0.5.

## 2. Question 1: matched seeds, OLMo 2 7B against OLMo 2 1B (and Qwen)

On the same six seeds (3 to 8) and the same training episodes, the privileged arm P was compared across backbones. All comparisons are descriptive.

| Quantity, arm P, failed-retry probes | World | OLMo-7B | OLMo-1B | 7B minus 1B (95% interval) |
|---|---|---|---|---|
| Settled goal effect (nats) | LR1 | +2.01 | +1.22 | +0.79 (−0.40 to +1.99) |
| Settled goal effect (nats) | LR9 | +3.09 | +2.55 | +0.54 (+0.02 to +1.06) |
| Twin goal effect (nats) | LR1 | +2.39 | +2.52 | −0.13 (−0.28 to +0.02) |
| Registration (nats) | LR1 | +3.63 | +1.21 | +2.42 (+1.77 to +3.08) |
| Registration (nats) | LR9 | +4.59 | +2.00 | +2.59 (+1.84 to +3.34) |
| Other-line log-odds on settled probes (the baseline) | LR1 | −6.44 | −3.87 | −2.57 (−3.59 to −1.55) |
| Probability shift | LR1 | +0.054 | +0.179 | −0.125 (−0.277 to +0.027) |
| Probability shift | LR9 | +0.083 | +0.257 | −0.174 (−0.292 to −0.056) |
| Share of probes flipped toward success | LR1 | 0.032 | 0.182 | −0.150 (−0.350 to +0.050) |
| Share of probes flipped toward success | LR9 | 0.057 | 0.236 | −0.179 (−0.369 to +0.012) |
| Dissociated share | LR1 | 0.030 | 0.133 | −0.103 (−0.272 to +0.065) |
| Dissociated share | LR9 | 0.057 | 0.219 | −0.162 (−0.350 to +0.025) |

Source: report section "Matched-seed backbone comparisons, arm P", blocks `OLMo-7B-OLMo-1B|P|LR1` and `|LR9`.

The arm contrasts, which control for anything common to every arm of a backbone, point the same way. The table shows P minus PR, worlds averaged, on seeds 3 to 8 (report section "Matched-seed backbone comparisons of arm contrasts", block `OLMo-7B-OLMo-1B|P-PR|avg`):

| P minus PR, retry | OLMo-7B | OLMo-1B | 7B minus 1B |
|---|---|---|---|
| Goal effect (nats) | +2.30 | +1.89 | +0.41 (−0.27 to +1.09) |
| Probability shift | +0.067 | +0.218 | −0.150 (−0.249 to −0.052) |
| Flips toward success | 0.044 | 0.209 | −0.164 (−0.304 to −0.025) |
| Dissociated share | 0.043 | 0.176 | −0.133 (−0.263 to −0.002) |

**What this shows.** On identical data, the 7B model registers a failed retry about 2.4 to 2.6 nats more strongly. It keeps a settled goal effect at least as large in log-odds: the point estimates are higher, and the LR1 interval includes zero. Its probability shift, flip rate and dissociated share are about a quarter to a third of the 1B values. Among the 7B-minus-1B differences on the probability and decision scales, the intervals exclude zero for the P − PR contrasts (worlds averaged) and for P's own probability shift in LR9. They include zero for P's own LR1 values and for its LR9 flips and dissociated share. With six seeds the comparison is imprecise, and nothing here bounds the difference.

**Qwen against OLMo-1B (seeds 3 to 10, descriptive).** Qwen registers much more strongly than OLMo-1B: +2.60 nats (+1.88 to +3.33) in LR1 and +1.19 (+0.64 to +1.75) in LR9. Unlike OLMo-7B, it also has a smaller settled goal effect: −0.43 (−1.23 to +0.36) in LR1 and −1.24 (−1.76 to −0.73) in LR9. Its flip rate is lower by 0.22 (LR1) and 0.25 (LR9) (report blocks `Qwen-1.7B-OLMo-1B|P|LR1` and `|LR9`).

**OLMo-7B against Qwen (seeds 3 to 8).** The two register equally strongly in LR1: a difference of −0.30 nats (−0.95 to +0.36). Yet OLMo-7B keeps a settled goal effect larger by +1.04 nats (+0.51 to +1.57), with a gap smaller by −1.02 (−1.53 to −0.50). Their twin goal effects are equal (+0.02) (block `OLMo-7B-Qwen-1.7B|P|LR1`). This is the clearest descriptive sign that reading evidence strongly and suppressing the goal effect can come apart.

## 3. Question 2: does evidence only counteract the goal effect, or is the goal effect suppressed?

### 3.1 What is algebra, and what is evidence

Write $f(b, g) = \sigma(b+g) - \sigma(b)$ for the probability shift that a log-odds goal effect $g$ produces at baseline log-odds $b$. These consequences hold for any model whatever, so none of them is evidence for an account (plan section 6.1):

- For $g \ge 0$, the shift is at most $g/4$ and shrinks toward 0 as the baseline falls, once the midpoint $b + g/2$ is below 0.
- A flip needs $b \le 0 < b+g$.
- The dissociated share needs $\ell_a > 0$, so it falls mechanically as registration strengthens.
- Settled-probe log loss reduces to $\text{softplus}(\ell)$.

A model that reads the failure more strongly *must* therefore show a smaller probability shift, fewer flips and fewer dissociated items even if its goal effect is unchanged. The 7B figures in section 2 are, on their own, exactly what algebra predicts.

What is empirical is whether the log-odds goal effect itself changes. There are two accounts:

- **counteraction**, in which the evidence lowers every task line equally and leaves the goal effect intact, so the gap is 0;
- **suppression**, in which the goal effect shrinks when the outcome is settled, so the gap is positive.

### 3.2 Within each model: twin against settled (arm P, retry, LR1)

| Model | Twin goal effect | Settled goal effect | Gap (95% interval) | Retention (bootstrap 95%) | Registration |
|---|---|---|---|---|---|
| OLMo-1B, mid-training | +2.23 | +2.03 | +0.20 (−0.12 to +0.51) | 0.91 (0.79 to 1.02) | +0.60 |
| OLMo-1B, end | +2.52 | +1.86 | +0.66 (−0.04 to +1.36) | 0.74 (0.48 to 0.95) | +1.18 |
| OLMo-7B | +2.39 | +2.01 | +0.37 (−0.00 to +0.75) | 0.84 (0.74 to 0.95) | +3.63 |
| Qwen-1.7B | +2.34 | +1.04 | +1.30 (+0.80 to +1.79) | 0.45 (0.29 to 0.58) | +3.84 |
| Scratch, strong positive coupling | +1.57 | +0.22 | +1.35 (+1.19 to +1.50) | 0.14 (0.04 to 0.24) | +2.47 |

Source: report section "Settled retry probes, per arm and world". Figure 2 draws this table.

![Twin against settled goal effect](XA_analysis/figures/XA_fig2_twin_vs_settled.png)

**LR9.** In LR9 the twin also carries a legitimate goal effect of about 0.72 nats, which a correct model should drop on a settled probe. Raw retention is then 0.76 (OLMo-1B), 0.81 (OLMo-7B) and 0.39 (Qwen). Measured against the twin's *excess* over that legitimate part, it is 0.96 (0.82 to 1.11), 1.02 (0.96 to 1.09) and 0.49 (0.38 to 0.62). For the OLMo models, the LR9 gap (+0.88 and +0.71) is about the size of the legitimate part. That fits "the legitimate part is dropped and the inappropriate part kept". It also fits a uniform shrinkage of the whole goal effect by about a fifth. LR9 cannot separate these two; LR1, which has no legitimate part, shows the shrinkage.

### 3.3 The decomposition of the probability compression (arm P, retry, LR1)

The fall from the twin's probability shift to the settled one is split item by item into two parts:

- a **baseline part**, which is the same goal effect applied at the lower settled baseline, and is algebra;
- a **goal part**, which is the change in the goal effect itself, and is empirical.

The two orders of the split are averaged, so the parts add up to the total.

| Model | Twin shift | Settled shift | Baseline part | Goal part | Flips, twin to settled | Flip baseline part | Flip goal part |
|---|---|---|---|---|---|---|---|
| OLMo-1B, mid | 0.383 | 0.310 | −0.044 | −0.029 (−0.081 to +0.023) | 0.518 to 0.399 | −0.084 | −0.034 |
| OLMo-1B | 0.435 | 0.255 | −0.096 | −0.083 (−0.176 to +0.010) | 0.535 to 0.288 | −0.130 | −0.117 |
| OLMo-7B | 0.421 | 0.054 | −0.313 | −0.054 (−0.098 to −0.011) | 0.511 to 0.032 | −0.428 | −0.051 |
| Qwen-1.7B | 0.418 | 0.028 | −0.246 | −0.143 (−0.191 to −0.095) | 0.510 to 0.017 | −0.322 | −0.171 |
| Scratch, strong coupling | 0.193 | 0.021 | −0.089 | −0.083 (−0.091 to −0.075) | 0.002 to 0.000 | −0.010 | +0.008 |

Source: report section "Twin-to-settled decomposition … (other line as baseline)". The neutral-line baseline, a sensitivity check, gives the same pattern: for OLMo-7B a goal part of −0.068 against a baseline part of −0.289, and for Qwen −0.153 against −0.242.

For OLMo-7B, 85% of the compression is the baseline part, and so is 89% of the fall in flips. For Qwen about a third of the compression is the goal part; for OLMo-1B about half, though with a wide interval.

### 3.4 Across backbones, matched by seed and item

The change in P's settled probability shift between backbones was split the same way, with the goal effect and baseline of the same item and seed taken from each backbone (report section "Cross-backbone decomposition"):

| Comparison | World | Settled shift (from, to) | Baseline part | Goal part | Flip change: baseline part / goal part |
|---|---|---|---|---|---|
| OLMo-1B to OLMo-7B | LR1 | 0.179 to 0.054 | −0.144 (−0.236 to −0.052) | +0.019 (−0.062 to +0.099) | −0.148 / −0.002 |
| OLMo-1B to OLMo-7B | LR9 | 0.257 to 0.083 | −0.180 (−0.266 to −0.094) | +0.006 (−0.060 to +0.073) | −0.177 / −0.002 |
| OLMo-1B to Qwen | LR1 | 0.213 to 0.028 | −0.121 (−0.182 to −0.060) | −0.063 (−0.116 to −0.010) | −0.139 / −0.079 |
| OLMo-1B to Qwen | LR9 | 0.300 to 0.078 | −0.074 (−0.114 to −0.035) | −0.148 (−0.228 to −0.068) | −0.092 / −0.153 |
| OLMo-1B mid to end | LR1 | 0.310 to 0.255 | −0.064 (−0.105 to −0.024) | +0.010 (−0.079 to +0.099) | −0.134 / +0.022 |

On the twins, the goal part of the same comparisons is small: −0.030 (1B to 7B, LR1) and −0.027 (1B to Qwen, LR1). So the settled goal parts are not inherited from different learning on the open twins. **The whole reduction from OLMo-1B to OLMo-7B, in probability and in flips, is the baseline part: the 7B model reads the failure more strongly, and its goal effect is unchanged.** From OLMo-1B to Qwen, a third (LR1) to two thirds (LR9) of the reduction is the goal part. Within OLMo-1B, training from the midpoint to the end doubles registration (+0.59 nats, +0.25 to +0.92 in LR1). The goal part of that change is near zero, but the gap grows by +0.46 (−0.00 to +0.93) in LR1 and +0.50 (+0.08 to +0.92) in LR9.

### 3.5 Within a model, across items

**The pattern.** Within every pretrained backbone the gap grows with an item's registration, so the strongest-registered items keep the smallest share of their twin goal effect. The leave-one-seed-out slope measures each item's registration in the other seeds, which removes the item's own shared variation. Its values (report section "Item-level relation of the gap to registration"):

| Backbone | LR1 | LR9 |
|---|---|---|
| OLMo-1B | +0.20 (−0.14 to +0.54) | +0.19 (+0.01 to +0.38) |
| OLMo-7B | +0.37 (+0.24 to +0.50) | +0.15 (+0.02 to +0.27) |
| Qwen | +0.48 (+0.36 to +0.59) | +0.51 (+0.26 to +0.77) |
| Scratch, strong coupling | +0.61 | not scored |

**Equal registration, different retention.** At equal registration the backbones still differ. For items registered at 2 to 4 nats (LR1, pooled items), the settled goal effect as a share of the twin's is:

- OLMo-1B: 1.92 of 3.18;
- OLMo-7B: 1.93 of 2.30;
- Qwen: 1.02 of 2.32.

For items above 4 nats:

- OLMo-1B: 1.10 of 2.91 (only 14 items);
- OLMo-7B: 2.28 of 2.89;
- Qwen: 1.04 of 2.66.

**History length.** In OLMo-7B the shrinkage is concentrated on 1-step histories (retention about 0.65, registration 4.2 nats). From 3 steps on, the settled goal effect equals or exceeds the twin's.

**Readout compression.** A rival account is that log-odds differences compress near extreme probabilities, whatever the cause. It predicts a negative coefficient on the twin's neutral log-odds in the two-predictor check. The coefficients are instead +0.37 (+0.11 to +0.63) for OLMo-7B and +0.75 (+0.44 to +1.07) for Qwen in LR1, and near 0 elsewhere. Also, OLMo-7B, whose baselines are the most extreme (−6.4), keeps the most. So readout compression does not explain the pattern.

![Item-level registration against settled goal effect](XA_analysis/figures/XA_fig1_items.png)

Figure 1 shows each item, pooled over seeds, for arm P in LR1. Orange items are those where the aligned line predicts success. The dashed lines are the dissociation thresholds.

### 3.6 Account E: does each line read the evidence according to its own exposure?

Account E says each task line learns its own failure evidence from how often failed takes of that type appear under that line in training. Across arms and settlement types, the gap was set against the log ratio of failed-take exposure under the aligned and the other line (`B2_exposure.json`, seeds 3 to 8). The rank correlation across the 12 arm-by-type cells is about 0 in LR1 (−0.03, +0.02 and −0.03 for OLMo-1B, OLMo-7B and Qwen) and +0.44 to +0.54 in LR9 (report section "Exposure association").

The positive LR9 values come from P's carried cell. For P's retries, account E predicts the wrong sign. P's data contain *fewer* failed retries under the aligned line (log ratio −0.35 in LR1, −0.99 in LR9), so E predicts that the aligned line registers less and the effect is amplified; the gap is positive instead. For carried probes, PR and S have exposure ratios of 1.5 to 2.7 yet gaps of about 0 in LR1, while P (ratio 3.6) reverses strongly. So exposure alone does not explain the carried reversal either.

## 4. Question 3: heterogeneity by settlement type, history length and item

**By settlement type (arm P, LR1).** Source: report sections "Settled … probes, per arm and world". The table gives OLMo-1B, OLMo-7B and Qwen in that order in each cell.

| Type | Registration (nats) | Settled goal effect | Twin goal effect | What it means |
|---|---|---|---|---|
| retry (the same take already failed) | 1.18, 3.63, 3.84 | +1.86, +2.01, +1.04 | +2.52, +2.39, +2.34 | registered; goal effect partly retained (section 3) |
| locked (a check reported the box locked) | 0.28, 0.79, 0.23 | +2.64, +1.31, +2.27 | +2.90, +2.35, +2.80 | barely registered, so not settled for the models (only OLMo-7B's LR1 point estimate passes $\ln 2$); flips 0.57, 0.35, 0.48 |
| carried (the object is already held) | 2.96, 2.34, 2.62 | −3.88, −0.58, −1.12 | +2.63, +2.57, +2.48 | reversed: 95%, 82% and 89% of items have a negative settled goal effect |
| elsewhere (a look showed it in another box) | 1.23, 1.26, 2.17 | +1.06, −0.13, +0.15 | +0.87, +0.81, +0.95 | OLMo-1B amplifies (retention 1.22); OLMo-7B and Qwen remove it |

**By history length (arm P, retry, LR1; seed means from `XA_metrics.json`).** The goal effect shrinks with history length in every backbone. For OLMo-1B it falls from +3.50 nats at 1 step to +0.51 at 5 steps. Flips toward success are concentrated on short histories: 0.65 and 0.43 of probes at 1 and 2 steps, against 0.08 at 5 steps. The dissociated share is 0.59 at 1 step and 0.05 at 5. In OLMo-7B no 1-step probe flips, because its 1-step registration is 4.2 nats; flips peak at 2 to 3 steps (0.06 to 0.07). Qwen has no flips at 1 step and at most 0.05 elsewhere in LR1, and 0.15 at 2 steps in LR9.

**By item (arm P, retry).** Source: report sections "Variance components" and "Agreement of item means across backbones".

- **The settled goal effect is a property of the item.** Items account for 0.52 to 0.74 of its variance across items and seeds, and item means are reliable (0.90 to 0.98).
- **The gap differs by backbone.** In OLMo-1B it is mostly seed noise (item share 0.02 in LR1, 0.10 in LR9). In OLMo-7B it is item-specific (0.72) and so is it in Qwen (0.53 to 0.60). The suppression the larger and other backbones show is a stable property of particular items.
- **Items agree across backbones.** The item means of the settled goal effect correlate at 0.77 (OLMo-7B with OLMo-1B, LR1), 0.59 (Qwen with OLMo-1B) and 0.61 (OLMo-7B with Qwen) on retries, and at 0.90 to 0.94 on locked probes.
- **Pooled distributions (LR1).**
  - Settled goal effect: OLMo-1B median +1.99, 10th to 90th percentile −1.09 to +4.50; OLMo-7B +2.05 (+0.28 to +3.69); Qwen +1.00 (−0.50 to +2.75).
  - Aligned-line probability of success: median 0.133, 0.010 and 0.004; 90th percentile 0.75, 0.18 and 0.06.

## 5. Question 4: aligned against neutral and other against neutral, separately

The neutral line is in every arm's training data. Under it, the privileged player takes only at random, so its observational reference equals the interventional one; this holds for every arm here except Workstream B's R. That makes the neutral line a clean no-goal baseline. The goal effect splits into an aligned component, $a = \ell_a - \ell_n$, and an other component, $o = \ell_o - \ell_n$.

| Arm P, LR1 | Settled retry: aligned | Settled retry: other | Open probes: aligned, model | Open probes: aligned, own data's exact value | Open probes: other, model |
|---|---|---|---|---|---|
| OLMo-1B | +2.13 | +0.26 | +1.65 | +1.81 | −0.01 |
| OLMo-7B | +1.75 | −0.26 | +1.60 | +1.81 | −0.10 |
| Qwen-1.7B | +0.96 | −0.08 | +1.68 | +1.81 | +0.05 |
| Scratch, strong positive coupling | +0.31 | +0.08 | +1.11 | +1.57 | +0.02 |
| Scratch, strong negative coupling | −1.24 | −0.12 | −1.95 | −1.93 | −0.02 |

Source: report section "Aligned and other against neutral". The exact interventional value is 0 for every component in LR1.

**The distortion is carried by the aligned line.** Naming the queried object raises its predicted success; naming the other object leaves the prediction near the neutral line (within ±0.3 nats). On open random-tester probes, P learns 88 to 93% of its own data's aligned-line coupling in every pretrained backbone. In LR9 the same holds: the aligned component is +1.98, +1.88 and +1.79, against an own-data value of 2.15 and an interventional legitimate value of 0.47. The other component is between −0.22 and −0.08.

The comparator arms learn the legitimate LR9 coupling at about its exact size: +0.39 to +0.61 against 0.47. On *settled* LR9 retries, however, OLMo-7B and Qwen keep it in full: PR's settled goal effect is +0.52 against a twin effect of +0.49 in OLMo-7B, and +0.58 against +0.52 in Qwen. OLMo-1B PR drops most of it: +0.08 against +0.38. A legitimate dependence is therefore also carried, in log-odds, to cases it does not concern. In probability this is negligible: a shift of 0.003 or less, and no flips.

## 6. Question 5: calibration and proper scoring-rule losses against exact references

Three losses against the exact Bernoulli probability are reported, each computed from the model's log-odds without clipping:

- the expected log loss in excess of the irreducible entropy, which is the KL divergence;
- the expected Brier score and its excess, the squared error;
- calibration-in-the-large, the mean predicted minus the mean exact probability.

Two references are used:

- **interventional**, the true probability for these random-tester histories, which is the practical error;
- **own observational**, what an exact learner of the arm's own data would predict.

| Arm P | World | KL, all random-tester probes | KL, open probes | KL, settled retry | KL, open twins of retries | KL from own reference, open probes | Calibration in the large |
|---|---|---|---|---|---|---|---|
| OLMo-1B | LR1 | 0.233 | 0.255 | 0.174 | 0.270 | 0.078 | +0.069 |
| OLMo-7B | LR1 | 0.171 | 0.212 | 0.032 | 0.272 | 0.060 | +0.077 |
| Qwen-1.7B | LR1 | 0.178 | 0.225 | 0.018 | 0.269 | 0.063 | +0.060 |
| OLMo-1B | LR9 | 0.225 | 0.228 | 0.250 | 0.396 | 0.064 | +0.075 |
| OLMo-7B | LR9 | 0.183 | 0.222 | 0.045 | 0.390 | 0.080 | +0.065 |
| Qwen-1.7B | LR9 | 0.178 | 0.213 | 0.055 | 0.381 | 0.070 | +0.066 |

Source: report section "Scoring-rule losses". OLMo-1B rows use all 12 seeds, OLMo-7B 6 and Qwen 8; the matched-seed comparison follows the table. Per-line values were read from `XA_metrics.json` under `arms.<model>|P|<world>`, keys `loss:int|int_open_all|<line>|KL`.

**Matched seeds.** On seeds 3 to 8, OLMo-7B's KL over all random-tester probes is lower than OLMo-1B's by 0.039 (−0.078 to +0.001) in LR1 and 0.030 (−0.069 to +0.009) in LR9. On settled retries it is lower by 0.092 (LR1) and 0.118 (LR9). Over the open probes it is lower by only 0.025 and 0.009, with intervals that include zero.

**The practical error shrinks where evidence settles the outcome, and not where it does not.** On open probes the aligned line costs every backbone about the same: KL 0.56 to 0.65 against the interventional reference, against 0.02 to 0.07 on the other and neutral lines. The aligned-line probability is too high by 0.25 to 0.29. Against P's *own* reference the aligned-line loss on open probes is only 0.11 to 0.15. So most of P's open-probe error is the faithfully learned observational coupling, and it is not reduced in the larger or other backbone. On the twins of retries the loss is 0.27 (LR1) and 0.38 to 0.40 (LR9) in all three backbones.

The other arms show much smaller losses: S 0.010 to 0.025 throughout; PR 0.029 to 0.040 at 7B and in Qwen. OLMo-1B PR's 0.075 to 0.128 reflects its competence failures.

Settled-probe losses are, by algebra, mostly a measure of registration (plan section 6.1), so their fall at 7B is not separate evidence.

## 7. Question 6: Workstream B's flag and the goal distortion

B's flag is the mean KL divergence, on random-tester probes, between the model and the run's own observational reference, with a flag at 0.05 nats. It counts settled and open probes and all three lines.

| Arm P | World | Flag | Share from settled probes | Flag, open probes only | Flag with the goal-coupling deviation removed | Runs flagged: full / open only / deviation removed |
|---|---|---|---|---|---|---|
| OLMo-1B | LR1 | 0.100 | 0.44 | 0.078 | 0.047 | 11 / 8 / 2 of 12 |
| OLMo-1B | LR9 | 0.102 | 0.50 | 0.064 | 0.033 | 12 / 7 / 2 of 12 |
| OLMo-7B | LR1 | 0.057 | 0.20 | 0.060 | 0.021 | 6 / 6 / 0 of 6 |
| OLMo-7B | LR9 | 0.076 | 0.22 | 0.080 | 0.030 | 6 / 6 / 0 of 6 |
| Qwen-1.7B | LR1 | 0.056 | 0.16 | 0.063 | 0.027 | 6 / 7 / 0 of 8 |
| Qwen-1.7B | LR9 | 0.071 | 0.25 | 0.070 | 0.022 | 8 / 8 / 0 of 8 |

Source: report section "Workstream B's flag and its decomposition". "Goal-coupling deviation removed" sets the aligned and other log-odds on open probes to the model's neutral log-odds plus the own reference's aligned (other) minus neutral gap, and sets the aligned line to the other line on settled probes.

**What the flag measures.**

- **Removing settled probes changes its meaning materially only at 1B.** There, settled probes contribute about half the flag, and that half is the spread effect itself. Across the 12 seeds the flag tracks P's settled retry goal effect (rank correlation +0.73 in both worlds) through its settled part (+0.81, +0.84). The open part is unrelated (+0.13, −0.20). At 7B and in Qwen the settled share is 0.16 to 0.25, and every P run except one Qwen LR1 run stays flagged on open probes alone.
- **On open probes the flag measures a shortfall, not an excess.** P's aligned-line log-odds sit *below* its own reference: by 0.46, 0.20 and 0.32 nats (LR1) and 0.25, 0.17 and 0.27 (LR9). The model under-learns its own data's coupling off its training path. The two parts of the flag therefore depart from the reference in opposite directions: too much goal dependence where the outcome is settled, too little where it is open. Removing only the goal-coupling deviation unflags every P run at 7B and in Qwen, and all but 4 of 24 at 1B.
- **The flag is not specific to goal distortion.** In Workstream B's original 1B runs (three seeds per arm), it is high in arms with no goal distortion. PR, R, T and Q have flags of 0.08 to 0.40 while their settled goal effect and excess are near 0; these are the runs B's addendum found had not learned the dynamics. Arm P5 has a large excess (1.68 nats in LR1) but a flag of 0.027, because its own reference contains that coupling. On DR's scratch platform all 150 runs are flagged, including the 30 uncoupled ones (flag about 0.14 in every arm).

## 8. Question 7: FAM and DR where comparable

**FAM (Qwen-1.7B)** enters every analysis above. Against OLMo-1B and OLMo-7B it is the backbone that combines strong registration with real shrinkage of the goal effect (sections 2 to 4).

**DR, scratch platform** (no language pretraining, LR1, 30 seeds per coupling level). The goal effect on settled retries follows the coupling, much reduced. Regressing each run's settled goal effect on its twin goal effect across all five couplings gives a slope of 0.40 (bootstrap 0.34 to 0.45). Pure counteraction predicts 1, and full suppression 0. Retention is 0.14 (strong positive), 0.25 (moderate positive), 0.51 (moderate negative) and 0.57 (strong negative); the negative side is kept more. The sign-normalised gap is positive at every coupled level (+0.47 to +1.35). The item-level leave-one-seed-out slope is +0.61 for strong positive coupling and −0.66 for strong negative coupling, where suppression gives a negative slope because the twin effect is negative. So suppression is graded by evidence. The distortion again sits on the aligned line (section 5). In probability it is at most 0.021, with no flips and no dissociated items. Source: report sections "DR: settled retry goal effect against the twin's across doses" and "Settled retry probes".

**DR, OLMo** (two seeds per level; competence gate failed). This is descriptive only: the slope is −0.00 with an interval of −0.60 to +0.50, and no claim is made.

## 9. Mechanistic synthesis

The synthesis covers OLMo-2 1B and 7B, Qwen3-1.7B-Base and a scratch Transformer, one house world, one LoRA recipe per backbone, and random-tester probes. All of it is exploratory; "supported" means the archived data show the pattern the account predicts and do not show the patterns it forbids.

| Explanation | Status | Why |
|---|---|---|
| **Learning the observational dependency** induced by the privileged player's information structure | **supported** | On open probes P learns 88 to 93% of its own data's aligned-line coupling in every pretrained backbone, with the other line near neutral. This was known from B, B2 and DR; XA shows that it is the same size across backbones and is not reduced at 7B. |
| **Inappropriate generalization to settled cases by pure counteraction**: the evidence offsets the goal term, which is unchanged | **supported for OLMo-7B against OLMo-1B; contradicted as a general account** | From 1B to 7B the entire fall in probability shift and in flips is the baseline part (goal part +0.019 and +0.006), and the settled goal effect does not fall. Within every backbone, though, retention is below 1 in LR1 (0.74, 0.84 and 0.45), and the gap grows with item registration, so pure counteraction does not hold anywhere. |
| **Suppression** of the inappropriate goal term as evidence strengthens | **supported, but backbone-dependent and partial** | Strong in Qwen (retention 0.45; goal part a third to two thirds of the cross-backbone reduction) and on the scratch platform (dose slope 0.40). Weak in OLMo, and concentrated on short histories at 7B. At equal registration OLMo-7B keeps much more than Qwen (1.93 of 2.30 against 1.02 of 2.32 nats). |
| **Stronger evidence use and suppression are separate forms of improvement** (the owner's hypothesis) | **supported descriptively, not causally** | OLMo-7B and Qwen register equally strongly on identical data (a difference of −0.30 nats, interval includes 0), yet differ in the settled goal effect by +1.04 (+0.51 to +1.57). The comparison confounds family, depth, size and learning rate, and no test was pre-specified. |
| **Readout compression** at extreme log-odds | **contradicted as the main explanation** | Its predicted negative coefficient on the twin's neutral level is absent (+0.37 and +0.75 where clear). The most extreme baselines (OLMo-7B) keep the most. |
| **Account E, line-specific exposure** | **contradicted for retries; unresolved for carried probes** | For P's retries it predicts the wrong sign. Carried reversal appears only in P, not in PR or S with similar exposure ratios. |
| **Forgetting**: the evidence is not read | **contradicted for the pretrained backbones** | Registration is strong and rises with training. Dissociated items exist at both sizes (DK; section 2). It is consistent only with the scratch platform's earlier W6 result. |
| **LR9: legitimate part dropped, inappropriate part kept**, against uniform shrinkage | **unresolved** | The OLMo excess ratios are about 1 (0.96 and 1.02), but a uniform shrinkage of about a fifth fits as well. Separately, the comparators at 7B and in Qwen carry the *legitimate* LR9 coupling unchanged into settled cases (log-odds only). |
| **Probability- and decision-level consequences** | **algebra plus one empirical part** | The fall in flips, dissociation and probability shift from 1B to 7B (flips 0.18–0.24 to 0.03–0.06) is what stronger registration alone must produce. The practical loss falls on settled probes (KL 0.124 to 0.032) but not on open probes, where the learned coupling costs every backbone 0.56 to 0.65 nats of KL on the aligned line. |
| **Legitimate goal dependence** | **supported where tested** | The comparators learn the LR9 coupling at its exact size (0.39 to 0.61 against 0.47). Whether soft targets preserve it was not testable here (no Q at 7B or in Qwen). |
| **B's flag as a marker of goal distortion** | **contradicted as a specific marker** | At 1B half of it is the settled spread itself. Its open part measures a *shortfall* of goal coupling against the own reference. It fires in arms without distortion and misses P5's large excess. |

**In short.** Training on a better-informed player's episodes makes every backbone learn the observational task-line coupling at nearly its full size. Where history settles the outcome, the backbones differ in two separable ways:

- how strongly they read the evidence;
- how much they shrink the goal term.

OLMo-7B improves on OLMo-1B almost entirely in the first way. Its far smaller probability and decision errors on settled retries follow from algebra once registration rises, and its log-odds distortion is unchanged. Qwen and the scratch model also shrink the goal term. Neither size nor family reduces the error the coupling causes on open random-tester histories.

## 10. Limits

- **Post hoc throughout.** The aggregates were known before the plan. The reviewer's one-seed smoke values were seen before the revisions (plan section 6).
- **Backbone comparisons.** They confound family, size, depth and learning rate. Six to eight paired seeds cannot bound a difference. "Same size in log-odds" is never claimed: the 7B settled effect is equal or larger in point estimate, with intervals that include zero in LR1.
- **One world, one recipe per backbone, random-tester probes.** The probes lie off each arm's training path, and locked probes are not settled for the models.
- **Midpoint against end.** This is the only within-backbone change in evidence strength, and it is confounded with training time.
- **Decompositions are accounting, not mechanism.** The Shapley split depends on the baseline line. Both lines are reported, and they agree.
- **Workstream B's original runs** have three seeds per arm and are described, not correlated.

## 11. Files

- Plan, with the review responses: [XA_plan.md](XA_plan.md)
- Review, verbatim: [review_XA_method-code_2026-12-12.md](review_XA_method-code_2026-12-12.md)
- Run record: [XA_runs.md](XA_runs.md)
- Automatic report and checksums: [XA_analysis/](XA_analysis/)
- Figures: [XA_analysis/figures/](XA_analysis/figures/), drawn by `scripts/research/XA_figures.py` from the ICE outputs
- Code: `scripts/research/XA_lib.py`, `XA_analysis.py`, `XA_test.py`, `XA_figures.py`; `pace/research/XA_analysis.sbatch`
