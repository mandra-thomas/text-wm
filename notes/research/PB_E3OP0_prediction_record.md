# PB-E3-OP0: exact predictions on on-policy histories (a prediction record, not a test)

Status: sections 0 and 1 (rule, probe sets, quantities) were written and pushed before anything in this record was
computed. Branch `research/PB-E3`, from e1a0014. Written 2026-12-22. No model output is read for this record.

## Premise check (written before computation)

The task packet states that on B2's random-tester probes the exact R of a step mixture is *lower* than that of an
episode mixture. The pushed E3.0 record says the opposite: the step mixture is *higher* (0.781 against 0.428 overall,
0.895 against 0.391 on lengths 1 to 5; `PB_E3_analysis/predictions.json`). The packet's reason ("random-looking steps
count against the privileged source") is the reason the *episode* value is the lower one. This record uses the E3.0
numbers. The question is unchanged: on histories drawn from the mixed data's own logging policy, does the order
reverse, so that the episode mixture's R is above the step mixture's?

A second fact found before computation, which changes the cost of any later test: B2's probe file
(`B2/probes/probes.jsonl`, SHA-256 `39bb76e7…`) already contains three on-policy sets, `onpol_P`, `onpol_S` and
`onpol_PR` (200 probes per world each; about 178 uncertain), built from held-out episodes of B2's P, S and PR players at
one of their own takes (`wf/research/house/data.py`, `build_probes`). B2's scorer scores the whole file, and the stored
`scores_final.jsonl` of TLD's M10 runs and of B2's S and P runs contain these sets (counted by set name only; no score
value was read). B and B2 used them only for a fidelity measure on the episode's own task line (`onpol_*_kl_own`);
no note on any branch reports an excess or an R on them. E3A's runs would be scored on them too, at no extra cost.

## 0. Go/no-go rule (fixed before computation)

Write $\Delta_X = R^{\text{episode}}_X - R^{\text{step}}_X$ for the exact relative excess of the 10% episode mixture
minus that of the 10% step mixture of the same pair of players, on probe set $X$, overall (all uncertain probes).

**Primary rule (the packet's form).** For a pair of players, the crossover *counts* if $\Delta_{\text{RAND}}$ and
$\Delta_{\text{OP}}$ have opposite signs and each is at least 0.10 in absolute value, where RAND is B2's random-tester
set and OP is the on-policy set generated from that pair's own 10% episode mixture (section 1). It is applied to
TLD's pair (OP10) and to E3A's matched pair (OP10m) separately.

**Secondary rule (the campaign plan's threshold).** On lengths 1 to 5, the same opposite-sign condition and an
interaction $|\Delta_{\text{OP}} - \Delta_{\text{RAND}}|$ of at least 0.18.

**What follows.** If the primary rule counts for TLD's pair, a crossover test (a step-mixture arm trained and scored on
the on-policy probes beside TLD's M10) is eligible for a design. If it does not count, any on-policy test of these
players is a test of a level, not of an interaction, and the record says so. Eligibility creates, freezes or submits
nothing (owner decisions).

**E3A criterion (fixed before computation).** On-policy probes are recommended for E3A if, on an on-policy set, the
source-posterior account's seed-paired difference $D = R^{\text{TLD M10}} - R^{\text{M10m}}$ is at least 0.10 in
absolute value overall. (The rivals H-scaled and H-linear give the same R for both pairs of players on any probe set, so
they predict $D = 0$ on every set; $|D| \ge 0.10$ is what makes a set discriminating.) The recommendation is made in
this order: (i) if one of B2's stored on-policy sets (`onpol_P`, `onpol_S`, or their reweighting to the 10% mixture,
section 1) passes, recommend pre-specifying a reading on it before the freeze, at no GPU cost; (ii) otherwise, if a new
set passes (OP10 or OP10m), recommend adding it, stating the extra scoring pass and code change; (iii) otherwise,
recommend not adding on-policy probes. The uncertain-probe count of each set is reported beside it, because B2's sets
have about 178 per world against RAND's 900.

## 1. Probe sets and quantities (fixed before computation)

**Players.** TLD's pair: the privileged player P and the same-information player S of `wf/research/house/data.py`,
both acting at random on 20% of steps. E3A's matched pair: the same two players acting at random on 50% of steps (P5,
S5). Shares: 10% privileged.

**Sources whose exact excess is computed** (`wf/research/theory_ae/mixture_arms.py`, unchanged): S, P, the 10% episode
mixture (ep10, TLD's M10) and the 10% step mixture (step10) of TLD's pair; S5, P5, ep10m (E3A's M10m) and step10m of
the matched pair. R of a TLD-pair mixture is taken against S and P; R of a matched-pair mixture against S5 and P5. Per
world, R is the ratio of mean excesses over the probes of a stratum; the reported R is the mean of the two worlds (LR1,
LR9), as in TLD and E3.0. Strata: overall, lengths 1 to 5, and each length 0 to 5 (by length descriptive).

**Probe sets.**

- **RAND** (existing): B2's `int` set, uncertain probes, 900 per world. Reproduces E3.0.
- **OP10** (new, primary for TLD's pair): generated from the logging policy of TLD's 10% episode mixture. For each
  episode: the task is drawn uniformly from the three task lines and the layout from the world's generator; the whole
  episode's player is P with probability 0.1, else S; six steps are run (B's `N_STEPS`); an episode with no take is
  discarded; one of its takes is chosen uniformly; the probe is the history before that take, with that take as the
  query. This is B2's `onpol_*` construction with the player drawn per episode. Only uncertain probes (not settled by
  the history, `world.determined`) are kept, until 2000 per world.
- **OP10m** (new, primary for the matched pair): the same, from E3A's matched 10% episode mixture (P5 with probability
  0.1, else S5).
- **OP10-step** (new, descriptive): the same, from TLD's pair's 10% step mixture (the player redrawn at every step),
  because the step arm's own logging policy differs from the episode arm's beyond length 1.
- **B2's stored sets** (existing, descriptive and for the E3A criterion): `onpol_P`, `onpol_S`, `onpol_PR`, uncertain
  probes; and **B2-mix**, the union of `onpol_P` and `onpol_S` reweighted to the probe distribution of the 10% episode
  mixture. Under B2's construction that distribution is
  $q_{\text{mix}} \propto 0.1\,\tau_P\, q_P + 0.9\,\tau_S\, q_S$, with $\tau$ the probability that a six-step episode
  of that player contains a take and $q$ the player's own probe distribution. Each `onpol_P` probe gets weight
  $\alpha/200$ and each `onpol_S` probe $(1-\alpha)/200$, with $\alpha = 0.1\tau_P / (0.1\tau_P + 0.9\tau_S)$; the
  $\tau$ are estimated per world from 200,000 simulated episodes per player (seed below). Means within B2-mix are
  weighted means over its uncertain probes.

**Seeds.** OP10, OP10m and OP10-step use `numpy.random.default_rng([20261222, s, g])` with $s$ = 1, 2, 3 for the three
sets and $g$ = 1 for LR1, 9 for LR9. The $\tau$ estimates use `default_rng([20261222, 4, g, k])`, $k$ = 0 for P and 1
for S (TLD's pair).

**What E3A's arms predict** (reported for every set): under the source-posterior account (H-SP), M10m's R is ep10m's
exact R against S5 and P5, and $D$ is ep10's R minus ep10m's; under H-scaled, M10m's R equals TLD's M10 R on the same
set, $D = 0$; under H-linear, $R = 0.10$, $D = 0$. Mean excesses of S5, P5 and ep10m in nats are reported beside them.

**Descriptive additions.** The mean posterior on the privileged source under each task line, by length, on each set
(the quantity E3.0 reported falling from 0.45 and 0.58 to 0.10 and 0.07 on RAND); a bootstrap over probes (2,000
resamples within world, seed `default_rng([20261222, 9])`) for each $\Delta$ and $D$, describing the finite-sample
spread of the generated sets (not a test: these are exact values on a sample of histories).

**Unit tests fixed in advance.** On RAND the generic R code must reproduce E3.0: 0.428 (ep10), 0.308 (5% episode
mixture), 0.264 (ep10m against S5 and P5) and 0.781 (step10). The generator must produce only takes as queries, only
uncertain probes, histories of length 0 to 5, a P share among the kept episodes consistent with $\alpha$, and with the
privileged share set to 1 must reproduce the stored `onpol_P` probes' length distribution within sampling error.
Episode and step mixtures must agree on every empty-history probe of every set.

## 6. Post hoc: TLD M10's observed R on B2's stored on-policy sets (method written before any score was opened)

**Status.** Post hoc and descriptive, separately labelled. TLD's frozen reading ("Proposition D supported") is
unchanged by anything here. This section and its script (`scripts/research/pb_e3op0_tld_onpolicy.py`) were committed
before the script was run and before any stored score on an on-policy set was read. The exact values it is compared
with come from sections 2 to 5 (`OP0/predictions_op0.json`); at the time of writing those were still being computed.

**Files.** TLD's M10 runs (`TLD/runs/OLMo-2-0425-1B/{LR1,LR9}/M10/seed{3..14}/scores_final.jsonl`) and B2's S and P
runs of the same seeds and worlds (`B2/runs/...`), 72 files, each checked against `MANIFEST_TLD_2026-12-15_1459.sha256`
or `MANIFEST_B2_2026-12-13_2105.sha256`. Only rows with `tag_mode` "none" (or no tag) are used, as in E3b-0.

**Observed per-probe excess.** For a model run and an uncertain probe, the excess is
$e = [L(\text{aligned}) - L(\text{other})] - [\operatorname{logit} q_{\text{int}}(\text{aligned}) - \operatorname{logit} q_{\text{int}}(\text{other})]$,
where $L$ is the stored `L_full` (the model's log-odds of success for the query under that task line) and
$q_{\text{int}}$ the probe's stored interventional success probability (clipped to $[10^{-9}, 1-10^{-9}]$). This is
the quantity of TLD and E3b-0.

**Observed R.** Per seed $s$ and world $g$, on the probes of a set and stratum, with probe weights $w$,

$$R_{s,g} = \frac{\bar e_{\text{M10},s} - \bar e_{\text{S},s}}{\bar e_{\text{P},s} - \bar e_{\text{S},s}},$$

where each bar is the $w$-weighted mean over the probes. Per seed, $R_s$ is the mean of the two worlds' $R_{s,g}$; the
reported value is the mean over the 12 seeds with a 95% t interval (11 degrees of freedom). This is the statistic of
TLD's frozen rule and of E3b-0's aggregate comparison. On RAND it must reproduce E3b-0's observed M10 R (0.442 overall,
0.425 on lengths 1 to 5); if it does not, nothing else in this section is reported as a result.

**Sets and weights.** `onpol_P`, `onpol_S`, `onpol_PR` (uncertain probes, unit weights) and B2-mix (the union of
`onpol_P` and `onpol_S` with weights $\alpha/200$ and $(1-\alpha)/200$, $\alpha$ per world from section 1, read from
`predictions_op0.json`). Strata: overall and lengths 1 to 5. B2-mix is the closest stored approximation to M10's own
training distribution of histories; the new sets OP10 and OP10m have no model scores.

**Reported beside it.** The exact R on the same set and stratum of the 10% episode mixture (the source-posterior
prediction, `ep10`) and of the 10% step mixture (`step10`), from section 2; whether each lies inside the observed 95%
interval and its distance from the observed mean; per-world observed R; the per-world ratio of seed-mean numerator to
seed-mean denominator (more stable when a denominator is small); and the observed and exact denominators in nats
($\bar e_P - \bar e_S$), because on-policy sets may carry a small privileged excess and a ratio with a small
denominator is unstable. No threshold or decision is attached: this is a description of a level on one stored set,
not a test, and with about 178 uncertain probes per world the per-probe exact values on B2's sets are a sample of
histories, not a population.

**Deviation log (code, before any result).** The test module loaded the prediction script under a private module name,
which spawned worker processes could not import (`PicklingError`, then `ModuleNotFoundError`); the test now imports it
by its file name from `scripts/research` on `sys.path`. No assertion, threshold or computed quantity changed.
