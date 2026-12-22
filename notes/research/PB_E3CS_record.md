# PB-E3-CS: the coarse-state (box-blind) learner's pattern beside the exact episode pattern (record)

Status: sections 0 to 3 (applicability, code and tests, quantities, the post hoc regression's method) were written and
pushed before anything in this record was computed and before any table of the generalised learner existed. Branch
`research/PB-E3`. Written 2026-12-22. The regression on TLD's stored scores is post hoc and descriptive; it does not
change TLD's frozen reading. The coarse predictions for E3A's arms are a prediction record, pushed before E3A's freeze.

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
