# PB-E3-OP0: exact predictions on on-policy histories (a prediction record, not a test)

Status: sections 0 and 1 (rule, probe sets, quantities) were written and pushed (e9a9f46) before anything in this record was
computed; sections 2 to 5 are results; section 6 is post hoc. Branch `research/PB-E3`, from e1a0014. Written 2026-12-22. No model output is read for this record.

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

## 2. Results (computed after sections 0 and 1 were pushed)

Script `scripts/research/pb_e3op0_predictions.py` at 243702c (test import fixed in dafab0d, no computed quantity
changed); outputs `PB_E3_analysis/OP0/predictions_op0.json`, `op0_probes.jsonl`, `op0_per_probe.jsonl`. All 5 unit
tests pass (RAND reproduces 0.428, 0.308, 0.264, 0.781, 0.391, 0.230). Episode and step mixtures agree on every
empty-history probe of every set (largest difference $2 \times 10^{-16}$). Take rates per six-step episode: LR1 P 0.613,
S 0.561; LR9 P 0.723, S 0.637; so $\alpha$ = 0.108 (LR1) and 0.112 (LR9) for B2-mix.

**The central fact: on on-policy histories the exact privileged excess is small or negative.** R divides by the exact
excess of P over S. On B2's random-tester probes that denominator is 1.8 to 1.9 nats in both worlds. On histories drawn
from the mixed data's own policy it is negative in most sets and strata (the privileged learner's aligned-minus-other
difference falls *below* the interventional one there), and where positive it is often small:

| Set (uncertain probes per world) | Exact P excess, nats, LR1 / LR9, overall | Same, lengths 1 to 5 |
|---|---|---|
| RAND (900) | 1.87 / 1.82 | 1.47 / 1.45 |
| OP10, TLD pair's 10% episode mixture (2000) | −1.48 / −0.98 | −2.64 / −2.15 |
| OP10m, matched pair's mixture (2000): P5 | 0.66 / 1.18 | 0.10 / 0.72 |
| OP10-step (2000) | −1.47 / −0.89 | −2.62 / −1.98 |
| B2 `onpol_P` (180 / 176) | 0.57 / 2.23 | −2.23 / −0.93 |
| B2 `onpol_S` (178 / 179) | −2.39 / −1.79 | −3.69 / −2.63 |
| B2 `onpol_PR` (183 / 183) | 1.09 / 2.24 | −1.80 / 0.21 |
| B2-mix (358 / 355) | −2.07 / −1.34 | −3.57 / −2.54 |

With a negative denominator, R is no longer a fraction between the same-information and the privileged learner, and
the order of two mixtures' R reverses whenever the denominator's sign does. The numerators do not reverse: on every set
and stratum the step mixture's exact excess in nats is larger than the episode mixture's (for example OP10, LR1:
episode 0.46, step 1.64; LR9: 0.52, 1.42; RAND, LR1: 0.92, 1.42).

**R, mean of the two worlds** (episode mixture ep10, step mixture step10, matched episode ep10m, matched step step10m):

| Set | ep10 | step10 | ep10m | step10m | $\Delta$ TLD pair | $\Delta$ matched pair |
|---|---|---|---|---|---|---|
| RAND, overall | 0.428 | 0.781 | 0.264 | 0.437 | −0.353 | −0.173 |
| RAND, lengths 1 to 5 | 0.391 | 0.895 | 0.230 | 0.453 | −0.503 | −0.223 |
| OP10, overall | −0.419 | −1.280 | 0.883 | 1.858 | +0.861 | −0.974 |
| OP10, lengths 1 to 5 | −0.048 | −0.569 | −0.127 | −0.926 | +0.521 | +0.799 |
| OP10m, overall | 5.472 | 16.601 | 0.475 | 1.214 | −11.13 | −0.739 |
| OP10m, lengths 1 to 5 | −1.634 | −8.384 | 1.182 | 5.620 | +6.75 | −4.438 |

The OP10m TLD-pair values are inflated by an LR1 denominator of 0.067 nats; the matched pair's OP10m overall values are
the only on-policy R of a pair on its own policy with positive denominators in both worlds (P5 excess 0.66 and 1.18
nats). Bootstrap over probes (descriptive): $\Delta$ TLD on OP10 overall 0.76 to 1.00; $\Delta$ matched on OP10m overall
−0.85 to −0.66; wherever a denominator is near zero the bootstrap interval is tens of units wide (for example $D$ on
B2 `onpol_P`, −8.7 to 8.6). The posterior on the privileged source falls faster with length on OP10 than on RAND
(aligned line, LR1: 0.45, 0.11, 0.06, 0.05, 0.05, 0.07 at lengths 0 to 5, against 0.45, 0.30, 0.23, 0.15, 0.11, 0.10).

## 3. The rule, applied mechanically

- **TLD's pair (RAND against OP10): the primary crossover counts.** $\Delta_{\text{RAND}} = -0.353$,
  $\Delta_{\text{OP10}} = +0.861$, opposite signs, both at least 0.10. The secondary also counts (lengths 1 to 5:
  −0.503 and +0.521; interaction 1.02, at least 0.18).
- **Matched pair (RAND against OP10m): neither counts.** $\Delta$ = −0.173 and −0.739, same sign; lengths 1 to 5:
  −0.223 and −4.438, same sign.

**What the counted crossover is.** It is produced by the sign of the denominator, not by a reversal of which mixture
carries more excess: on OP10 the exact P excess is negative in both worlds, so dividing two positive numerators (episode
0.46 / 0.52 nats, step 1.64 / 1.42) by it reverses their order. The rule, written before computation, assumed a
positive denominator and did not guard against this. Under the rule as written, a crossover test of TLD's pair is
*eligible for a design*; on the evidence of section 2, such a test would compare two ratios with a negative
denominator and would be a test of the denominator's sign, not of an episode-by-policy interaction. In nats, the
step mixture has the larger exact excess on every probe set computed here; no crossover of the numerators exists to
test. Eligibility creates nothing; any design is an owner decision, and this record recommends against one built on R.

## 4. E3A criterion and recommendation (from the rule)

The criterion ($|D| \ge 0.10$ overall, H-SP's $D = R^{\text{ep10}} - R^{\text{ep10m}}$) passes on every set: B2
`onpol_P` 0.808, `onpol_S` 0.256, B2-mix 1.385, `onpol_PR` 0.424, OP10 −1.302, OP10m 4.997. By the pushed order the
recommendation is **(i): pre-specify readings on B2's stored sets `onpol_P`, `onpol_S` and B2-mix before E3A's freeze,
at no GPU cost** (E3A's runs are scored on them automatically).

The criterion passes for the wrong reason on two of the three stored sets: on `onpol_S` and B2-mix the exact
denominators of both pairs are negative in both worlds, so their $D$ values are differences of ill-defined ratios. Only
`onpol_P`, overall, has positive exact denominators for both pairs in both worlds (TLD pair 0.57 and 2.23 nats; matched
0.90 and 1.95). The block for E3A therefore follows the rule's "yes", restricts any R reading to that one cell by a guard
stated on exact values (not on any model output), and adds a nats reading that does not divide. It is exploratory and
descriptive; it changes nothing in E3A's primary or secondary rules.

**Block for E3A's design (to be inserted by E3A's implementer before the freeze).**

> **Exploratory reading on B2's stored on-policy probes (no GPU; no support reading; does not change any rule above).**
> Source: PB-E3-OP0 record (branch `research/PB-E3`), sections 2 to 4. Probes: B2 `probes.jsonl` (SHA-256 `39bb76e7…`),
> uncertain probes of `onpol_P`, `onpol_S`, `onpol_PR`; B2-mix = `onpol_P` and `onpol_S` with weights
> $\alpha/200$ and $(1-\alpha)/200$, $\alpha$ = 0.1082 (LR1), 0.1120 (LR9). Excess and R exactly as in section 4,
> with this study's S5 and P5 of the same seed and world.
>
> (E1) **R on `onpol_P`, all lengths only.** Predictions: H-SP 0.555 (LR1 0.684, LR9 0.427); H-scaled, exact 1.363,
> empirical (TLD M10's observed R on this set, PB-E3-OP0 section 6) 0.595; H-linear 0.10. Seed-paired $D_s$: H-SP 0.808 with TLD's
> exact R; about 0.04 with TLD's measured R on this set (0.595, section 6.1), against 0 for the empirical H-scaled
> (corrected after review, M2). Reported as mean, 95% t interval, per world. Computed only if every world's seed-mean denominator
> ($E^{P5} - E^{S5}$) is positive with a 95% interval excluding 0; otherwise "not computed (denominator)". No
> support reading is attached, because H-SP (0.555) and the empirical H-scaled (0.595) are 0.04 apart.
>
> (E2) **Numerator in nats** ($E^{\text{M10m}} - E^{\text{S5}}$, mean over seeds, 95% t interval, per world) on
> `onpol_P`, `onpol_S`, `onpol_PR` and B2-mix, all lengths and lengths 1 to 5, beside the exact excess of the matched
> 10% episode mixture (H-SP, nats, LR1 / LR9, all lengths): `onpol_P` 0.614 / 0.831; `onpol_S` 0.248 / 0.227;
> `onpol_PR` 0.678 / 0.746; B2-mix 0.288 / 0.294; and the matched 10% step mixture's: 1.127 / 1.166; 0.744 / 0.695;
> 1.127 / 1.163; 0.786 / 0.747. Lengths 1 to 5 values are in `PB_E3_analysis/OP0/predictions_op0.json`
> (`sets.<set>.mean_excess_nats.<world>.ep10m.len1to5`). Descriptive; reported whatever its values.
>
> No R is read on `onpol_S`, B2-mix or any lengths 1 to 5 stratum: their exact denominators are negative in at least
> one world. `onpol_PR` has positive denominators overall but is not among the rule's stored sets (it comes from a
> third player); its nats are reported under E2 only.

## 5. Limits

**After review (2026-12-22, M2, m7, m8).** With TLD's measured R on `onpol_P` (0.595, section 6.1) in place of its
exact value, the realized D for that set is about 0.04, below the criterion's 0.10; recommendation (i) therefore rests
on TLD's exact value only, and the rule's mechanical outcome stays as reported. In section 2, "every set and stratum"
means every stratum with history: at length 0 the step and episode mixtures are equal by construction. The bootstrap
for B2-mix resamples the union of `onpol_P` and `onpol_S` without stratifying by component, so its ranges are
approximate (descriptive only; not rerun). E3A's design copied the 0.808 line and the phrase "only for `onpol_P`"
(also true of `onpol_PR` overall, which is outside the rule's stored sets); both are for E3A's implementer to correct.

The new sets are samples of 2000 uncertain histories per world, B2's of about 178; exact values on them are exact for
those histories only (bootstrap in `predictions_op0.json`). The R-based rule and criterion of section 0 were not
written to handle a non-positive denominator, and both are reported as they apply mechanically; the reading of them in
sections 3 and 4 is this record's, after the numbers were known.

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
by its file name from `scripts/research` on `sys.path`. No assertion, threshold or computed quantity changed. After the fix, `pytest -q tests/test_pb_e3op0.py::test_rand_reproduces_e3_values` was rerun once
(2026-12-22): passed (24 s).

### 6.1 Results (post hoc, descriptive)

Script run after the method above was pushed (dafab0d); output `OP0/tld_onpolicy_observed.json`; 72 of 72 score files
match their manifests. **RAND reproduces E3b-0 exactly** (0.442, 0.392 to 0.493; lengths 1 to 5: 0.425), so the rest is
reported.

| Set, stratum | TLD M10 observed R (95% interval) | Exact, episode (source posterior) | Exact, step |
|---|---|---|---|
| RAND, all lengths | 0.442 (0.392 to 0.493) | 0.428 | 0.781 |
| `onpol_P`, all lengths | 0.595 (0.551 to 0.639) | 1.363 | 2.491 |
| `onpol_PR`, all lengths | 0.569 (0.532 to 0.607) | 0.892 | 1.526 |
| `onpol_S`, all lengths | −0.485 (−5.44 to 4.47) | −0.211 | −0.713 |
| B2-mix, all lengths | 0.461 (−0.78 to 1.71) | −0.330 | −0.947 |

The lengths 1 to 5 strata, `onpol_S` and B2-mix have observed denominators near zero or negative (for example
`onpol_S` LR1: 0.04 nats, interval −0.22 to 0.30), so their R is not interpretable. On `onpol_P` and `onpol_PR` (all
lengths), the observed R excludes both exact predictions, lying below both.

**Why: the numerator matches the source posterior; the privileged run's denominator does not** (added after seeing the
table; nats, 12-seed means; exact in brackets, episode then step):

| Set, all lengths | M10 minus S, LR1 | M10 minus S, LR9 | P minus S, LR1 (exact P) | P minus S, LR9 (exact P) |
|---|---|---|---|---|
| RAND | 0.76 (0.92, 1.42) | 0.55 (0.66, 1.46) | 1.61 (1.87) | 1.50 (1.82) |
| `onpol_P` | 1.14 (1.15, 2.25) | 1.59 (1.57, 2.27) | 1.74 (0.57) | 3.06 (2.23) |
| `onpol_S` | 0.49 (0.46, 1.53) | 0.41 (0.41, 1.40) | 0.04 (−2.39) | 0.31 (−1.79) |
| `onpol_PR` | 1.25 (1.28, 2.24) | 1.42 (1.38, 2.26) | 2.00 (1.09) | 2.84 (2.24) |
| B2-mix | 0.56 (0.53, 1.61) | 0.54 (0.54, 1.50) | 0.23 (−2.07) | 0.62 (−1.34) |

On all four on-policy sets, TLD's M10 excess over the same-information run equals the exact episode-mixture excess
within 0.05 nats in both worlds as point estimates (95% intervals within 0.07 of the exact value; one, `onpol_S` LR1,
0.458 to 0.523, just excludes the exact 0.457). On lengths 1 to 5 the agreement is within 0.08 (for example `onpol_P`
0.30 and 0.42 against 0.30 and 0.50; the LR9 interval, 0.355 to 0.477, excludes the exact value). It is between a third
and 0.7 of the step mixture's (corrected after review, m1 to m3). On RAND it is about 0.83 of the exact value. B2's privileged run, by contrast,
shows a *larger* excess than an exact privileged learner on its own and on other on-policy histories (1.74 against 0.57
on `onpol_P`, LR1), and one that is positive or indistinguishable from zero where the exact value is strongly negative (m12). So TLD's on-policy R falls below
the source-posterior prediction because the denominator run departs from the exact learner, not because M10 departs
from it. This is post hoc and in sample; it describes levels on fixed stored sets of about 178 histories per world,
and does not change TLD's frozen reading. A coarse learner of the privileged data is one candidate for the P run's
departure (PB-E3-CS, which reports the coarse P pattern on these sets).
