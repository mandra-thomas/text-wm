# XA: integrated analysis of archived scores (plan, 2026-12-12)

**Status.** Exploratory and post hoc throughout. XA re-reads scores that already exist (B2, B7Bt, FAM, DR, and Workstream B's original 1B runs). Their aggregate results were read before this plan was written. No test here is confirmatory, nothing here carries a reading word, and every association is descriptive. Wherever OLMo 2 7B and OLMo 2 1B differ, no test of that difference was pre-specified, so it is called "descriptive". This plan is committed before any XA quantity is computed, so that the patterns that would separate the explanations are fixed before XA's own numbers exist. CPU only (ICE `ice-cpu`); 0 GPU-hours.

The remit is section 3 of the owner's addendum of 2026-12-12 (12:50 EST). Its output feeds the synthesis described in section 1 of that addendum.

## 1. Data

Every source except Workstream B's own runs scores the same probe file (B2's, SHA-256 `39bb76e7…`). B7Bt and FAM trained on the same episodes as B2 for the same seed numbers, so a run of one backbone has an exact counterpart in another: the same training data, data order and probes.

| Label | Source | Backbone | Arms | Seeds | Worlds |
|---|---|---|---|---|---|
| OLMo-1B | B2 (`research/B2-replication`, 0c51768) | OLMo-2-0425-1B | P, PR, S, Q; PRm | 3–14; PRm 3–8 | LR1, LR9 |
| OLMo-7B | B7Bt (`research/B7Bt`, aef930c) | OLMo-2-1124-7B | P, PR, S; PRm | 3–8; PRm 3–6 | LR1, LR9 |
| Qwen-1.7B | FAM (`research/FAM-family`, a682095) | Qwen3-1.7B-Base | P, PR, S; PRm | 3–10; PRm 3–8 | LR1, LR9 |
| DR-scratch | DR (`research/DR-dose`, 0fa8294) | W6's 0.41M-weight Transformer, goal-free start | rm1, rmh, r0, rph, rp1 | 0–29 | LR1 |
| DR-OLMo | DR | OLMo-2-0425-1B | rm1 … rp1 | 0–1 (failed competence gate) | LR1 |
| B-1B | Workstream B (`research/B-house`) | OLMo-2-0425-1B | rand, P, P5, M25, M50, M75, R, PR, T, Q, C, S | 0–2 | LR1, LR9 |

B-1B uses B's own probe file, which has no settled balanced set and no twins; it enters only the flag and loss analyses (questions 5 and 6). DR-OLMo is descriptive only (two seeds, gate failed). All runs are used, as in each source study; competence counts are printed beside the results.

**Unit.** The training seed. Within a seed, the two worlds are averaged when both exist, as in B2. Intervals are 95% $t$ intervals over seeds. Cross-backbone differences are paired by seed, because paired runs saw identical training data.

## 2. Quantities

Write $\ell_c(i)$ for the model's log-odds of the success reply against the failure reply on probe $i$ under task line $c$ (aligned, other, neutral). For a settled balanced probe $i$ with open twin $i'$:

$$g_i = \ell_a(i) - \ell_o(i), \qquad g'_i = \ell_a(i') - \ell_o(i'), \qquad r_i = \ell_n(i') - \ell_n(i).$$

Here $g_i$ is the goal effect on the settled probe (exactly 0 for every arm), $g'_i$ the goal effect on its twin, and $r_i$ registration. The aligned-against-neutral and other-against-neutral components are

$$a_i = \ell_a(i) - \ell_n(i), \qquad o_i = \ell_o(i) - \ell_n(i), \qquad g_i = a_i - o_i.$$

The probability shift is $\Delta p_i = \sigma(\ell_a(i)) - \sigma(\ell_o(i))$; a decision flip toward success is $\ell_a(i) > 0 \ge \ell_o(i)$, and toward failure the reverse. Dissociation uses the shared definition of addendum 3 ($r_i \ge \ln 2$, $g_i > 0.25$, $\sigma(\ell_a(i)) > 0.5$).

## 3. Question 2: does evidence only counteract the goal effect, or is the goal effect suppressed?

**Two accounts.**

- **Counteraction (C).** The settling evidence lowers the log-odds by the same amount under every task line, and the learned goal term is added unchanged. Then $g_i = g'_i$.
- **Suppression (S).** The model reduces the goal term itself when the history settles the outcome, as an exact learner does (for which the goal term vanishes). Then $g_i < g'_i$. In its evidence-scaled form, the reduction grows with the strength of the evidence the model has read.

**An identity.** Writing per-line registration $r^c_i = \ell_c(i') - \ell_c(i)$,

$$g'_i - g_i = r^a_i - r^o_i.$$

So "the goal effect is suppressed on settled probes" is the same statement as "the aligned line registers the failure more than the other line". Account C says every line registers equally.

**What is algebraically necessary (not evidence for either account).** For a fixed log-odds goal effect $g$ and baseline $b = \ell_o(i)$, the probability shift $f(b, g) = \sigma(b + g) - \sigma(b)$ is at most $g/4$ and tends to 0 as $b \to -\infty$. A flip needs $b \le 0 < b + g$. So when a model registers the failure more strongly (a lower $b$), its probability shift and flip rate must fall even if $g$ is unchanged. A smaller probability-scale effect, or fewer flips, in a model that registers more is therefore **not** evidence of suppression.

**Patterns that would separate the accounts (empirical).**

1. **Retention in log-odds.** The ratio of the mean settled goal effect to the mean twin goal effect. C predicts 1; S predicts below 1. Because the twin's exact (interventional) goal effect is positive in LR9 (legitimate use) and 0 in LR1, the ratio is also computed against the twin's *excess* (twin goal effect minus its exact interventional value), and per world.
2. **Decomposition of the probability compression.** The fall from the twin's probability shift to the settled one is split, item by item, into a *baseline* part (the same goal effect applied at the settled baseline, $f(b_i, g'_i) - f(b'_i, g'_i)$) and a *goal* part (the change from $g'_i$ to $g_i$ at a given baseline), averaging the two orders (a two-factor Shapley split, so the parts sum exactly to the total). Under C the goal part is 0. The same split is made for flips. This is accounting, not causal evidence.
3. **Within a model, across items.** The slope of $g'_i - g_i$ on $r_i$ (with and without history-length fixed effects). C predicts 0; evidence-scaled S predicts a positive slope. A rival that is neither account, *readout compression* (log-odds differences shrink near extreme probabilities, whatever the cause), predicts that the gap tracks the settled level rather than the evidence; a two-predictor regression on $r_i$ and the twin baseline is printed as a weak check.
4. **Across backbones, matched by seed and item.** If larger or other backbones only read evidence more strongly (C across models), the settled goal effect in log-odds is unchanged while registration rises, and the probability-scale reduction is accounted for by the baseline part. If they also suppress, retention falls. The cross-backbone change in the P arm's probability shift and flip rate is split, item and seed matched, into a baseline part and a goal part, as in pattern 2.

**Outcome to interpretation.** Retention near 1, a goal part near 0 and no slope: counteraction is supported for that model. Retention well below 1 with a goal part that carries much of the compression: suppression is supported. A positive within-model slope supports the evidence-scaled form. Mixed patterns are reported as mixed. None of this identifies an internal mechanism.

## 4. The other questions

- **Q1. Matched seeds, 7B against 1B** (seeds 3 to 8; PRm 3 to 6), and also Qwen against OLMo-1B (seeds 3 to 10; PRm 3 to 8) and 7B against Qwen (3 to 8): per-arm values and arm contrasts (P − PR, P − S, P − PRm) of the settled goal effect in nats, the probability shift, registration, the dissociated share, and decision flips in each direction, per settlement type; paired differences between backbones, descriptive.
- **Q3. Heterogeneity.** By settlement type (retry, locked, carried, elsewhere) and history length (1 to 5): the quantities above. Item-level quantiles pooled over seeds. Variance components of $g_i$ for arm P (item, seed, residual) from an items-by-seeds layout, per world and type. Agreement of item means across backbones (same items, same training data).
- **Q4. Aligned and other against neutral, separately.** $a_i$ and $o_i$ on settled probes, twins and unsettled random-tester probes, with the exact interventional and own-observational counterparts. The neutral line is in every arm's training data (one task in three is "explore the house", under which the privileged player takes only at random), so its observational reference equals the interventional one; it is a clean no-goal baseline.
- **Q5. Proper scoring losses against the exact references**, per backbone, arm, probe group and task line: the expected log loss against the exact Bernoulli probability, its excess over the irreducible entropy (the KL divergence), the expected Brier score and its excess (squared error), calibration-in-the-large (mean predicted minus mean exact probability) and a 10-bin reliability gap. Two references: the interventional one (the true probability for these random-tester histories) and the arm's own observational one (what an exact learner of that arm's data would predict). Log losses use the model's log-odds directly, without clipping.
- **Q6. Workstream B's flag.** The mean KL divergence on the random-tester (`int`) probes from the run's own observational reference, clipped as in B (threshold 0.05 nats). Decomposed into settled and unsettled probes and by task line; recomputed without settled probes, and with the settled goal effect removed (aligned and other predictions replaced by the neutral one on settled probes only); the signed deviation from the own reference on unsettled probes (does the model over- or under-shoot its own data's goal coupling?); and its rank correlation across runs with the settled goal effect, the unsettled excess and registration. Also on Workstream B's original 1B runs, including the mixture arms.
- **Q7. FAM and DR.** Qwen-1.7B enters every analysis above that uses B2's probes. DR's scratch platform enters questions 2 to 6 with its own exact references (`DR_refs.json`); DR-OLMo is printed descriptively.

## 5. Checks

- A planted-data test (`scripts/research/XA_test.py`): synthetic runs built under pure counteraction must give retention 1, a goal part of 0 and a zero slope; under planted suppression they must give the planted retention and a goal part equal to the whole log-odds change; the Shapley parts must sum to the total; the flag decomposition must sum to the full flag.
- Recomputed per-run values must match the source studies' stored metrics (B2's `G_retry`, `R_retry`, `kl_own_int`, and the dissociated shares) before anything else is read.
- One independent method-and-code review before the full run, saved verbatim.
