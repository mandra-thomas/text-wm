# PB-E3-CS: the coarse-state (box-blind) learner's pattern beside the exact episode pattern (record)

Status: sections 0 to 3 (applicability, code and tests, quantities, the post hoc regression's method) were written and
pushed before anything in this record was computed and before any table of the generalised learner existed. Branch
`research/PB-E3`. Written 2026-12-22. The regression on TLD's stored scores is post hoc and descriptive; it does not
change TLD's frozen reading. The coarse predictions for E3A's arms are a prediction record, pushed before E3A's freeze.
Sections 4 to 7 (results, a separating test, the coarse predictions for E3A's arms, limits) were added after the
computation, in one commit pushed while no E3A job had been submitted (section 6).

## 0. Question and applicability

E3b-0 found that TLD's M10 per-probe excess follows the exact episode-mixture pattern (the source posterior of a
learner that conditions on the whole history), with slopes of about 0.5 to 0.6. A rival account from PB-SC: the model
conditions on a *coarse* state of the history. SC's box-blind state C1 keeps the goal relation (does the task line name
the queried object, the other object, or none) and the multiset of past events with box numbers erased (a look that
showed the queried object, the other one, both or neither; a take of either object that worked or failed; a check that
reported locked or not). A perfect learner of a data source that sees only C1 predicts, for a query in a class, the
class's success rate under that source. For a mixture of whole episodes, Proposition D still holds inside a class: with
$Z_\pi$ the probability that an episode from source $\pi$ reaches the class and logs the query, and $S_\pi$ the same with
the take succeeding,

$$p_{C1}(\text{mix}) = \frac{\eta\, S_P + (1-\eta)\, S_S}{\eta\, Z_P + (1-\eta)\, Z_S}.$$

So the coarse learner also does source inference, but on the class rather than on the full history, and its pattern
across probes differs from the exact one. A coarse learner of the same-information data alone also has an excess of its
own (SC, Proposition 3), because S's choices depend on the box numbers the class erases.

**Applicability of SC's code.** SC's `wf/research/pb_sc/coarse.py` uses the same world (`wf/research/house/world.py`
is byte-identical on both branches) and the same P and S players, but hard-codes the generator LR1 and the
same-information player's random rate 0.2, and always evaluates a goal-free tester that needs a module PB-E3 does not
have. It therefore applies to B2's LR1 probes as it stands, and to LR9 and to E3A's matched players (random on 50% of
steps) only after a one-parameter generalisation each. Both worlds' priors are symmetric under relabelling boxes and
under swapping the two objects together with the two naming lines, which is all SC's enumeration relies on; the
brute-force test below checks this rather than assuming it.

## 1. Code and tests (fixed before computation)

`wf/research/theory_ae/coarse_mix.py`: a copy of SC's module with the generator as an argument, the same-information
rate as a vector (0.2, 0.5) like SC's privileged rates, and SC's history-only sources (replays, goal-free tester)
dropped. Sources: P, P5, S, S5 and the uniform random tester. Every box-blind class of at most 5 events, for every goal
relation, is enumerated exactly per world (the probes have histories of 0 to 5 actions).

Tests (`tests/test_pb_e3cs.py`), all required to pass before any pattern is computed:

1. **SC's own outputs.** For LR1, the generalised table equals SC's frozen table `PB_SC/tables5.pkl` (SHA-256
   `789bb78b…`, SC's manifest `MANIFEST_PB_SC_2026-12-16_1222.sha256`) for the sources P, P5, S and rand on every
   box-aware class (same key set; relative tolerance $10^{-9}$). A small fixture of SC's values (classes of at most 2
   events) is committed in `tests/data/` so the test runs without the archive; the full comparison is run once against
   the archive and its result recorded in section 4.
2. **Brute force.** For LR1 and LR9 and every source including S5, the sums over every ordered concrete history of at
   most 2 events (all 24 actions, all observations, every task line) followed by the canonical query, computed from the
   frozen world's `posterior_weights` and `take_success_prob`, equal the enumeration's class sums.
3. **Single histories.** `raw` equals the frozen world's weight and success probability on random histories of up to 5
   actions, both worlds, all sources.
4. **Empty history.** On a probe with no history the coarse mixture equals the exact mixture (`mixture_arms`).

## 2. Quantities (fixed before computation)

For a probe (query: take object $o$ from box $b$; history $h$), the aligned line has relation A and the other line
relation O; each gives a C1 class. For a source or whole-episode mixture $X$, the coarse excess is

$$c_X = \operatorname{logit} p_{C1,X}(\text{A class}) - \operatorname{logit} p_{C1,X}(\text{O class}) - d_{\text{int}},$$

with $d_{\text{int}}$ the interventional difference used for the exact excess (it cancels in every contrast below). The
**coarse pattern** of TLD's 10% arm is $x_{C1} = c_{\text{ep10}} - c_S$, the coarse mixture's excess over the coarse
same-information learner, because the model quantity it is regressed against (E3b-0's $y$) is the M10 run's excess
over B2's S run. The exact episode pattern $x_{\text{ep}}$ and step-local pattern $x_{\text{step}}$ are E3b-0's
(`PB_E3_analysis/per_probe_patterns.jsonl`; exact S has zero excess, so they need no subtraction).

**Coarse R** (the prediction of an exact coarse learner, H-coarse): per world,
$R_{C1} = (\bar c_{\text{mix}} - \bar c_{S}) / (\bar c_{P} - \bar c_{S})$ over the probes of a stratum; the reported
value is the mean of the two worlds. For TLD's pair: mix = ep10, against S and P. For E3A's matched pair: mix = ep10m
(10% P5, 90% S5), against S5 and P5. $D_{C1} = R_{C1}(\text{TLD M10}) - R_{C1}(\text{M10m})$. Reported on RAND (B2's
900 uncertain random-tester probes per world) overall and on lengths 1 to 5, and on B2's stored on-policy sets and
B2-mix (weights from OP0 section 1) for comparison with OP0.

## 3. Post hoc regression on TLD's stored scores (method fixed before computation)

Data: as E3b-0 (TLD M10 and B2 S runs, seeds 3 to 14, both worlds, manifest-checked; RAND uncertain probes). Per world,
first the correlations of $x_{C1}$ with $x_{\text{ep}}$ and with $x_{\text{step}}$ on lengths 1 to 5. If the
correlation with $x_{\text{ep}}$ exceeds 0.95, the archive cannot separate the coarse and the exact pattern and the
regressions are not run for that world. Otherwise, per seed, on lengths 1 to 5, ordinary least squares of
$y_s = e_{\text{M10},s} - e_{S,s}$ on: (a) $x_{\text{ep}}$ and $x_{C1}$; (b) $x_{\text{ep}}$, $x_{\text{step}}$ and
$x_{C1}$; (c) as (a) with one intercept per length instead of a common intercept; and $x_{C1}$ alone. Reported: mean
slope over 12 seeds with a 95% t interval, the number of positive seeds, and the variance explained by each model
(and by $x_{\text{ep}}$ alone, for the increment). Descriptive addition: the same for B2's pure privileged run
($e_P - e_S$) against the exact P pattern and the coarse $c_P - c_S$. No threshold or decision is attached.

**What would count as informative (stated in advance, not a rule).** A coarse slope near zero with the episode slope
unchanged means the box-blind state adds nothing to the exact pattern in sample. A coarse slope that carries the fit
with the episode slope falling would mean TLD's pattern is better described by source inference on box-blind classes.
Both are in sample and post hoc.

**What is pushed for E3A.** $R_{C1}$ for M10m and for TLD's M10, and $D_{C1}$, on RAND (overall, lengths 1 to 5) and on
the stored on-policy sets, beside H-SP's values (0.264, 0.428, $D$ = 0.164 on RAND overall). If $R_{C1}$(M10m) lies
within 0.05 of H-SP's 0.264, E3A cannot tell the coarse learner from the exact one on its primary reading, and this
record says so.

## 4. Results (computed after sections 0 to 3 were pushed)

**Run.** `scripts/research/pb_e3cs_compute.py` as committed in ac8bff6, unchanged, run once (10 workers); it did not
crash and no code deviation was needed. Outputs: `PB_E3_analysis/CS/cs_results.json`, `cs_per_probe.jsonl` and the
run's log `compute.log` (copied from the archive). The two class tables stay in the archive
(`research_2026-12/PB_E3/CS/coarse_tables_{LR1,LR9}_le5.pkl`, about 12 MB each); their SHA-256 values are in
`cs_results.json` and in `CS/ARCHIVE_TABLES.sha256`, and were re-checked against the files on disk.

**Checks.** The seven tests of section 1 pass (rerun 2026-12-22 on this commit). The full comparison with SC's frozen
LR1 table (test 1 run against the archive): 75,012 box-aware classes in both tables, the same key set, largest
relative difference $1.3 \times 10^{-14}$. The generalised learner therefore reproduces SC's on everything SC computed.

### 4.1 Coarse R beside the exact (H-SP) values

$R_{C1}$ is the relative excess an exact learner of the box-blind classes would show, per world and then averaged
over the two worlds, as defined in section 2. "TLD pair" is TLD's 10% mixture of the privileged and same-information
players (20% random choice) against those two players; "matched pair" is E3A's 10% mixture of the two half-random
players against those two players. D is the TLD pair's value minus the matched pair's.

| Set, stratum | TLD pair, coarse | TLD pair, exact | Matched pair, coarse | Matched pair, exact | D, coarse | D, exact |
|---|---|---|---|---|---|---|
| RAND, all lengths | 0.672 | 0.428 | 0.369 | 0.264 | 0.303 | 0.164 |
| RAND, lengths 1 to 5 | 0.817 | 0.391 | 0.367 | 0.230 | 0.450 | 0.161 |
| `onpol_P`, all lengths | 1.008 | 1.363 | 0.461 | 0.555 | 0.547 | 0.808 |
| `onpol_PR`, all lengths | 0.787 | 0.892 | 0.420 | 0.468 | 0.367 | 0.424 |
| `onpol_S`, all lengths | −0.184 | −0.211 | −0.375 | −0.467 | 0.191 | 0.256 |
| B2-mix, all lengths | −0.289 | −0.330 | −0.947 | −1.715 | 0.658 | 1.385 |

The lengths 1 to 5 strata of the on-policy sets are in `cs_results.json`; their denominators are negative in at least
one world for both hypotheses (as OP0 found for the exact learner), so they are not read. On `onpol_S` and B2-mix the
coarse denominators are negative too, so those rows are differences of ill-defined ratios, as in OP0.

**The pre-stated statement on E3A's primary reading.** $R_{C1}$(M10m) on RAND, all lengths, is 0.369 against H-SP's
0.264: 0.105 apart, not within 0.05. The record's sentence "E3A cannot tell the coarse learner from the exact one on
its primary reading" is therefore **not** triggered. Where the coarse value falls relative to E3A's other predictions
matters, and section 6 states it.

**Where the difference comes from.** The numerators agree and the denominators do not. On RAND the coarse mixture's
excess over the coarse same-information learner is 0.912 (LR1) and 0.655 (LR9) nats against the exact 0.919 and 0.661;
the coarse privileged learner's excess over the coarse same-information learner is 1.215 and 1.104 against the exact
1.868 and 1.815. The coarse same-information learner has an excess of its own, 0.976 and 0.979 nats on RAND (section
0: S's choices depend on box numbers the class erases), which is subtracted from both numerator and denominator.
For the matched pair the same holds: numerators 0.500 / 0.388 coarse against 0.511 / 0.398 exact, denominators
1.189 / 1.218 against 1.696 / 1.759. On RAND the whole gap between the two learners' R is therefore a gap between
their privileged-minus-same-information excesses (revised after review, M1).

**TLD's own pair (added after review, M5).** TLD's realized R on RAND (0.442, 95% interval 0.392 to 0.493; E3b-0 and
OP0 6.1) excludes the box-blind prediction for its own pair (0.672) and contains the exact one (0.428). Because the two
learners' numerators agree, this is a statement about B2's privileged run's denominator, not about M10, and section
4.3 shows that this run fits neither learner. It is the only existing observation of R for this comparison; it points
to the exact learner, weakly.

### 4.2 The post hoc regression: the stop rule applied

Correlations per world on RAND, lengths 1 to 5 (785 probes in LR1, 796 in LR9), of the coarse pattern
$x_{C1} = c_{\text{ep10}} - c_S$ with the exact episode pattern $x_{\text{ep}}$ and the step-local pattern
$x_{\text{step}}$:

| World | coarse with episode | coarse with step | episode with step | mean nats: episode, step, coarse |
|---|---|---|---|---|
| LR1 | 0.988 | 0.555 | 0.567 | 0.707, 1.279, 0.700 |
| LR9 | 0.978 | 0.436 | 0.480 | 0.439, 1.339, 0.433 |

**Rule (section 3, as written):** "If the correlation with $x_{\text{ep}}$ exceeds 0.95, the archive cannot separate
the coarse and the exact pattern and the regressions are not run for that world." Both correlations exceed 0.95, so
**for both worlds the archive cannot separate the two patterns, and no regression was run** — neither the M10
regressions (a) to (c) nor the descriptive regressions of B2's privileged run, which section 3 lists as "the same" and
which the script places under the same condition. Nothing below is a regression result.

The script also printed, before the rule was checked, the correlation of the seed-mean observed $y$ (M10 minus S)
with each pattern: episode 0.886, coarse 0.897 (LR1); episode 0.901, coarse 0.914 (LR9); step 0.565 and 0.454. These
are descriptive and do not rank the two hypotheses: the two correlations differ by about 0.01, while the two
patterns correlate at 0.98 to 0.99 with each other. The privileged run's own patterns ($c_P - c_S$ against the exact
P pattern) correlate at 0.940 (LR1) and 0.907 (LR9), below 0.95; the descriptive P regressions were skipped because
section 3's sentence stops "the regressions" for the world and the script applies the M10 correlation to both, not
because the P patterns met the threshold (added after review, m4).

**Reading.** E3b-0's finding that TLD's M10 excess over the same-information run follows the exact episode-mixture
pattern is, on these probes, equally a finding that it follows the pattern of a source-posterior learner that does not
see box numbers. TLD's stored M10-minus-S scores, taken over all RAND probes as section 3 specified, cannot tell the two learners
apart. The reason is mainly structural: across the 785 (796) probes the per-probe difference between the two
differenced patterns has a standard deviation of 0.155 (0.162) nats against pattern standard deviations of about 1.0
(0.78), and its median is 0 (`CS/cs_separation.json`). Whatever goal dependence the box-blind classes add to the 10%
mixture, they add almost exactly as much to the same-information learner, which makes up 90% of the mixture, and the
subtraction removes most of it. The difference is concentrated in a small set of probes: in the tenth of probes where
it is largest in absolute value (79 in LR1, 81 in LR9) the mean absolute difference is 0.21 (0.25) nats, with both
signs (19 positive and 60 negative in LR1; 14 and 67 in LR9), and there the two patterns correlate at only 0.13 (0.22).
(The first version of this paragraph quoted that decile's signed mean, −0.07 and −0.05, and concluded that no selection
of probes could separate the patterns; that conclusion is withdrawn after review, M3.) A subset chosen on the
predictions alone could therefore separate them in principle; whether 80 probes per world give enough power against
the model's own misfit is open (section 5).

This reading is narrower than "TLD's stored scores cannot tell": it applies to the quantity E3b-0 analysed. The
undifferenced excess of the stored same-information runs is predicted to differ by about one nat between the two
learners (section 5) and has not been examined.

### 4.3 The privileged run beside the coarse privileged learner (added after OP0 section 6.1)

OP0 section 6.1 found that B2's privileged run shows a larger excess over the same-information run than an exact
privileged learner on on-policy histories, and named a coarse learner as one candidate. The coarse prediction for that
quantity is $c_P - c_S$. The observed values are those already reported in OP0 6.1 (no score was read for this
comparison). Nats, 12-seed means, all lengths:

| Set | LR1: observed (95% interval) | LR1: exact | LR1: coarse | LR9: observed (95% interval) | LR9: exact | LR9: coarse |
|---|---|---|---|---|---|---|
| RAND | 1.61 (1.39 to 1.83) | 1.87 | 1.22 | 1.50 (1.32 to 1.68) | 1.82 | 1.10 |
| `onpol_P` | 1.74 (1.57 to 1.92) | 0.57 | 0.84 | 3.06 (2.93 to 3.20) | 2.23 | 2.41 |
| `onpol_PR` | 2.00 (1.83 to 2.16) | 1.09 | 1.30 | 2.84 (2.70 to 2.99) | 2.24 | 2.31 |
| `onpol_S` | 0.04 (−0.22 to 0.30) | −2.39 | −2.34 | 0.31 (0.18 to 0.45) | −1.79 | −2.08 |
| B2-mix | 0.23 (−0.02 to 0.48) | −2.07 | −1.99 | 0.62 (0.48 to 0.75) | −1.34 | −1.59 |

The box-blind learner does not explain the privileged run's departure. On `onpol_P` and `onpol_PR` it moves an eighth
to a quarter of the way from the exact value toward the observed one (for example 0.27 of 1.17 nats on `onpol_P`,
LR1); on `onpol_S` and B2-mix it moves by at most 0.08 nats toward it in LR1 and away from it in LR9, while the
observed values lie two nats above both predictions. On RAND the observed value lies between the two, closer to the
exact. Every interval excludes both predictions. So the privileged run departs from both learners, and E3A's
denominator (its own P5 run) can be expected to do the same; this is a reason to read E3A's numerator in nats (OP0's
E2) and not only its ratio.

## 5. An experiment that could separate the two learners

Since the differenced quantities agree (section 4.2), separation has to come from a run's own, undifferenced excess.
The clearest case is the same-information learner. An exact learner of S's data has zero excess on every probe: S
chooses from the transcript alone, so once the whole history is known the task line says nothing more about the
outcome. A box-blind learner of the same data has excess $c_S$, because S's choices depended on box numbers the class
erases. Predictions on B2's RAND probes (`CS/cs_separation.json`; predictions only):

| World | coarse, all lengths | coarse, length 0 | coarse, lengths 1 to 5 | share of lengths 1 to 5 probes with coarse within 0.05 of zero | coarse, top tenth of probes | exact, every probe |
|---|---|---|---|---|---|---|
| LR1 (S, 20% random) | 0.976 | 0 | 1.119 | 0.62 | 3.26 | 0 |
| LR9 (S, 20% random) | 0.979 | 0 | 1.107 | 0.55 | 3.22 | 0 |
| LR1 (S5, 50% random) | 0.830 | 0 | 0.951 | 0.62 | 2.69 | 0 |
| LR9 (S5, 50% random) | 0.836 | 0 | 0.946 | 0.55 | 2.67 | 0 |

**Proposed test (archive only, no GPU, minutes of CPU; not run here).** For each of B2's same-information runs
(seeds 3 to 14, both worlds, manifest-checked, the files E3b-0 already uses), compute the per-probe own excess
$e_S$ exactly as in OP0 section 6 and, per seed, regress it on $c_S$ over RAND lengths 1 to 5 with one intercept per
length. An exact learner predicts slope 0; a perfect box-blind learner predicts slope 1. A history-independent naming
bias (a model that simply favours the task line that names the queried object) shifts the intercepts, and shows at
length 0 where both learners predict exactly 0, but does not produce a slope on $c_S$, because $c_S$ is within 0.05 of
zero on more than half the probes (exactly 0 on 60% in LR1) and about 3.2 nats on the top tenth.

**The test is clean in LR1 only (revised after review, M4).** The excess subtracts the interventional difference
$d_{\text{int}}$ between the two task lines. In LR1 that difference is 0 on every probe. In LR9 it has mean 0.45 and
standard deviation 0.36 on lengths 1 to 5 and correlates at −0.98 with $c_S$. A box-aware learner of S's data that
shrinks the task line's effect by a factor $\lambda$ has own excess

$$e_S = (\lambda - 1)\, d_{\text{int}},$$

so in LR9 a learner that ignores the task line entirely gives a slope on $c_S$ of 0.25 (0.30 for S5), and one with
$\lambda = 0.5$ about half that, with no box-blindness at all. Adding $d_{\text{int}}$ as a covariate leaves only about
3% of $c_S$'s variance (within lengths), so LR9 cannot carry the test; it is reported descriptively. In LR1 a slope
between 0 and 1 estimates a box-blind fraction. A further caution: on RAND lengths 1 to 5, $c_S$ correlates at −0.95
with the exact step-local pattern in both worlds, so $c_S$ is largely a function of probe structure; the LR1 slope
excludes the exact learner and history-independent biases, not every structure-dependent departure. The same test
applies to E3A's S5 runs once they exist (LR1: predicted slope 0 against 1, level 0 against 0.95 nats on lengths 1 to
5). The method should be pushed before any S-run excess is read; this record does not read it.

A second candidate is a subset regression on the differenced M10 pattern, restricted to the tenth of RAND probes where
the predicted coarse and exact patterns differ most (section 4.2; chosen from predictions only). Its power is unknown
and would have to be simulated before use.

The privileged run is a weaker second route: per probe, coarse and exact P-minus-S differ by about 3 nats on the tenth
of RAND probes where they differ most (LR1: coarse −2.96, exact +0.08; LR9: −1.79 against +1.51), but section 4.3
shows the stored privileged run departs from both learners, so a pattern test on it would be confounded with that
departure.

## 6. Coarse predictions for E3A's arms (pushed before any E3A score exists)

**E3A status at the time of this commit.** `squeue -u $USER -n PB-E3A-1,PB-E3A-2,PB-E3A-3` on ICE returned only its
header (no pending or running job; ICE clock 2026-12-21 22:15 EST), and `sacct` since 2026-12-18 lists no E3A job. E3A
is not submitted and no E3A score exists.

All values are for a box-blind exact learner of each arm's data (sources S5, P5, and the matched 10% whole-episode
mixture M10m), beside the exact (H-SP) values E3A's design and OP0 section 4 already state. Per world LR1 / LR9, then
the two-world mean where E3A's reading uses it.

| E3A reading | Box-blind learner | Exact learner (H-SP) | Other stated predictions |
|---|---|---|---|
| Primary: R of M10m on RAND, all lengths | 0.369 (0.420 / 0.318) | 0.264 (0.301 / 0.226) | H-scaled 0.428, H-linear 0.10 |
| R of M10m on RAND, lengths 1 to 5 | 0.367 (0.442 / 0.291) | 0.230 | |
| D on RAND, both pairs from the hypothesis | 0.303 | 0.164 | H-scaled 0 |
| D on RAND using TLD's realized R (0.442) | 0.073 | 0.178 | H-scaled 0 (E3A's definition) |
| E1: R of M10m on `onpol_P`, all lengths | 0.461 (0.527 / 0.396) | 0.555 (0.684 / 0.427) | empirical H-scaled 0.595 |
| E2: M10m minus S5, nats, `onpol_P` | 0.615 / 0.835 | 0.614 / 0.831 | |
| E2: same, `onpol_S` | 0.243 / 0.204 | 0.248 / 0.227 | |
| E2: same, `onpol_PR` | 0.669 / 0.764 | 0.678 / 0.746 | |
| E2: same, B2-mix | 0.284 / 0.274 | 0.288 / 0.294 | |
| S5's own excess on RAND, all lengths (not in E3A's rules) | 0.830 / 0.836 | 0 / 0 | |
| S5's own excess on RAND, lengths 1 to 5 (not in E3A's rules) | 0.951 / 0.946 | 0 / 0 | |
| P5 minus S5 on RAND, all lengths (E3A's denominator) | 1.189 / 1.218 | 1.696 / 1.759 | |
| M10m's own excess on RAND, all lengths (not in E3A's rules) | 1.330 / 1.224 | 0.511 / 0.398 | |

The "TLD's realized R" row takes E3A's paired D as TLD's observed M10 R (0.442, E3b-0) minus each hypothesis's M10m prediction.

**What these imply for reading E3A (stated before its data).**

**The primary separates the two learners only through the P5 run (revised after review, M1).** On RAND the numerators
of the two learners agree within 0.01 nats (section 4.1), so the gap between 0.369 and 0.264 is entirely a gap between
their P5-minus-S5 excesses (1.19 / 1.22 against 1.70 / 1.76 nats). E3A's primary therefore distinguishes them only if
its P5 run is itself one of the two learners, and section 4.3 shows that B2's privileged run is neither. E3A's
denominator in nats, beside both predictions above, is the more direct reading of where its R comes from.

**Where the box-blind value falls under E3A's rule (corrected after review, B1).** The box-blind value 0.369 lies 0.105
above H-SP's 0.264 and 0.059 below H-scaled's 0.428. E3A reads "H-scaled supported" if the interval contains 0.428
and excludes 0.264 and its half-width is below 0.082; "neither prediction, between 0.264 and 0.428" if it excludes all
three; and "not determined" otherwise. Centred on 0.369, the interval gives "H-scaled supported" for half-widths
between 0.059 and 0.082 (the first version said 0.105, ignoring the precision condition), "neither, between" below
0.059, and "not determined (imprecise)" or "not determined" above 0.082. With sampling error, the reviewer's
simulation of E3A's rule (12 seeds, seed standard deviation 0.08, true value 0.369) gives "neither, between" in 62% of
runs, "H-scaled supported" in 36% and "H-SP supported" in 1%; at standard deviation 0.10 the rates are 38%, 48% and
6%, and at 0.12 they are 19%, 40% and 10% (`review_PB_E3OP0_CS_2026-12-22.md`, B1; the 0.08 row was rechecked by a
normal approximation). E3A interprets "neither, between 0.264 and 0.428" as "moves in the predicted direction but not
the whole way". That reading, and "H-scaled supported", are both what a box-blind source-posterior learner predicts;
neither is evidence against source inference as such.

The same holds for E3A's seed-paired D with TLD's realized R: the box-blind value 0.442 − 0.369 = 0.073 lies almost
exactly midway between H-SP's 0.178 and H-scaled's 0, where E3A's power section expects frequent "not determined"
readings. That row mixes an observed value (TLD's 0.442) with a hypothetical one (the box-blind M10m).

The E2 numerators in nats are the same under the two learners to within 0.025 nats, so E2 cannot separate them; it
remains a test of the exact or coarse source posterior against the step mixture (whose values are about twice as
large). The undifferenced S5 excess, 0.95 nats against 0 on lengths 1 to 5, is the reading in E3A's data that would
separate them (section 5's test applied to E3A's S5 runs); it is not among E3A's frozen readings, so if used it must be
added as a labelled exploratory reading before the freeze, or as a post hoc analysis with its method pushed before
the S5 scores are read.

**Suggested sentence for E3A's design (for E3A's implementer to insert before the freeze, if accepted):**

> A source-posterior learner that does not condition on box numbers (PB-E3-CS record, section 6) predicts R = 0.369
> for M10m on RAND (LR1 0.420, LR9 0.318): 0.105 above H-SP's 0.264 and 0.059 below H-scaled's 0.428, with numerators
> equal to H-SP's within 0.01 nats, so the difference lies entirely in the P5-minus-S5 denominator (box-blind 1.19 /
> 1.22 nats against exact 1.70 / 1.76). Readings of "neither prediction, between 0.264 and 0.428" and of "H-scaled
> supported" are both also this learner's prediction and are reported with that sentence; so is a D with TLD's
> realized R near 0.073. Exploratory (not a rule): in LR1 only, the S5 runs' own excess on RAND lengths 1 to 5,
> regressed per seed on the coarse same-information excess $c_{S5}$ (`PB_E3_analysis/CS/cs_per_probe.jsonl`) with one
> intercept per length; exact learner slope 0, box-blind learner slope 1. In LR9 this slope is confounded with
> under-use of the task line (a line-ignoring box-aware learner gives 0.30) and is reported descriptively only.

## 7. Limits and deviations

The box-blind state C1 is one coarse state among many; a learner that keeps some box information (for example the
box of the last look) would lie between the two learners here, and none of these numbers bound it. All coarse values
are for a perfect learner of the class's success rate; a 1B model trained on 20,000 episodes need not be one, any more
than it is a perfect exact learner (E3b-0's slopes of about 0.5 to 0.6). Section 4.3 and the prediction file of
section 5 (`scripts/research/pb_e3cs_separation.py`, `CS/cs_separation.json`) were written after the section 4.1 and
4.2 numbers were seen; they read no model score except the OP0 6.1 values already reported there. The compute script
ran unchanged from ac8bff6.

**After review (2026-12-22).** The independent review (`review_PB_E3OP0_CS_2026-12-22.md`, answered in
`review_PB_E3OP0_CS_2026-12-22_response.md`) led to the revisions marked in sections 4.1, 4.2, 5 and 6 (B1, M1, M3,
M4, M5, m4, m5, m6, m9). No pre-pushed section, rule or computed table changed. Test 2's brute force was extended once
to histories of three events for LR9 with every source including S5 (`scripts/research/pb_e3cs_bruteforce3.py`,
log `CS/bruteforce3_LR9.log`), closing the gap that SC's frozen table covers LR1 only (m10).
