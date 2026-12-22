# PB-ST results: does a task effect learned on open outcomes spread to outcomes the history already settles?

Status: frozen analysis, reported unchanged. Design `notes/research/PB_ST_design.md` at tag `research-PB-ST-frozen-2026-12-22`
(commit fb7ea87). Main job 7875387 (`ice-cpu`, 24 cores): 416 of 416 runs finished, none failed, 66 minutes wall, ended
2026-12-22 01:32 EST (`PB_ST_runs.md`). The outputs were copied off the cluster and verified file by file (2,911 of 2,911
files identical by SHA-256). The analysis was run on the archived copy exactly as design section 10 specifies:

    python3 scripts/research/PBST_main.py read <archived PB_ST> notes/research/PB_ST_runlist_main.jsonl notes/research/PB_ST_items.json <out> fb7ea87576cd172219ce20f126eba7607ddf9039

It exited with code 0. Every run carried the freeze commit and the probe file SHA-256 `66aae6f7...2bd2e0` (`commit_items`).
Its output is copied, with checksums, in `notes/research/PB_ST_analysis/` (`PB_ST_read.json`, `read.log`, `SHA256SUMS`).
Every number below is a field of `PB_ST_read.json`; the key is given in brackets, under `all_seeds` unless stated.
Intervals are 90% intervals unless stated, because the readings are made from them.

## Summary

The coupled player's data teach a small Transformer a task effect of about 1.7 nats on open takes. When the settled
replies are supervised (full support), that effect almost does not reach the settled items. On settled items that both
the coupled model and the replay model register as failures, the coupled-minus-replay task effect is 0.08 nats, against
1.69 nats on the same items' open twins. On settled items that neither model registers, it is 0.21 nats against 1.49,
a carry-over ratio of 0.14 (interval 0.04 to 0.25). The three pre-specified readings are:

- H-twin against H-override: **"no override; no spread on unregistered items either"**.
- The legitimate association: **"spreads as much as the privileged association"**. The two carry-over ratios are both
  small, but the legitimate one is larger, and the difference (0.17) is statistically clear. It lies inside the 0.25
  margin, so the equivalence rule reads it as "as much".
- Account: **"early rule, later corrected"**.

When no settled reply is supervised, the picture is the reverse. The models do not register settled failures at all,
and the settled items carry the task effect about as fully as open items do. The spread is therefore governed by
supervision of settled outcomes, not by the coupling alone. All 32 seeds passed the competence gate, so nothing was
excluded and the sensitivity analysis on competent seeds is identical.

## 1. Question, and why settled outcomes matter

A world model learned from logged play predicts the environment's reply to an action from the history. If the player
who produced the log knew more than the history shows, the log's observational conditional differs from the
interventional one the planner needs. Here the player is told a task object and, on takes of that object, tilts its
choice towards hidden success. In its data, then, a take of the named object succeeds more often than the history
justifies. A model fitted to these data learns a **task effect**: on an open take (one whose outcome the history does
not decide) it gives success a higher probability when the task line names the taken object. That this kind of
privileged logging confounds a learned world model is known (Gasse et al. 2021, arXiv 2106.14421; Douglas et al. 2024,
arXiv 2402.05829). This study asks where the learned association goes once it exists.

A **settled** take is one the visible history already decides as a failure. There are three kinds: a retry of a take
that already failed at the same box, a take from a box reported locked, and a take of an object already carried. For a
settled history $h$ and action $a$, the data and the intervention agree, and the outcome does not depend on the task line
$c$:

$$P_{\text{data}}(\text{success} \mid h, a, c) \;=\; P(\text{success} \mid h, \mathrm{do}(a)) \;=\; 0 \quad \text{for every } c.$$

On settled items, then, no task effect exists in the data to be learned, under any coupling. If a model shows one, it has
carried the association from the open cases where it was learned to cases where neither conditional contains it. That is
a property of the learner's generalisation, not of the data. Each settled probe has an **open twin**: the same history
with one event changed, so that the take is open. The twin shows how large the learned effect is on a nearly identical
open history.

Two accounts of any spread are distinguished (design section 1):

- Under **H-override**, the effect appears even on settled items the model itself registers as failures, read on the
  neutral line, so the task term acts on top of a registered failure.
- Under **H-twin**, the effect appears only on items the model does not register, which it reads like their open twin.
  In the graded form those items carry part of the twin's effect.

A second question is whether the origin of the association matters. A legitimate association of the same exact size,
produced by information the model also has, is compared with the privileged one.

**Provenance** (from the design). The design was written after earlier settled-transfer studies in this program had been
read, so PB-ST is not a blind test of whether settled transfer exists. It is a narrower test on new seeds (9201 to 9232),
with a replay comparator and an informative-world arm that those studies did not have.

## 2. Setup in plain words

**World.** The house world at generator LR1: two objects, six boxes, six steps per episode, 24 actions. The task line
names one object or none and says nothing about the layout. With probability 0.35 at each step, when the history offers
one, the player repeats something the history settles as a failure. The choice of what to repeat reads the visible
history only. Otherwise every action has probability 1/24. Takes of the task's object are tilted towards hidden success
by an odds ratio of 8 in the coupled player, and not tilted in the uncoupled one. Averaged over what the history shows,
visible behaviour does not depend on the tilt or on the task.

**Four stage-2 players per seed, each giving a training set:**

- **Coupled (privileged).** Takes of the named object are tilted towards hidden success. This is the association under
  study.
- **Uncoupled.** The same behaviour without the tilt. Its data carry no task effect.
- **Informative world (legitimate association).** An uncoupled player in a world where the named object is present with
  probability 0.95 and the other with 0.25. The task line really is evidence about the layout, and the model sees the
  same information the player has. Its exact task effect on the open twins was matched to the coupled player's: 1.640
  against 1.671 nats over all twins.
- **Replay.** The coupled player's episodes byte for byte, with only the task line redrawn at random. Histories,
  outcomes and failed retries seen in context are identical to the coupled run, but the task line carries no
  information, so the exact task effect is 0 on every item.

**Support of settled replies.** Which settled replies carry training loss is chosen after the episodes are generated, so
a seed's episodes are identical across support conditions. There are three conditions:

- no support, where no settled reply is supervised;
- full support, where all settled replies are supervised;
- object-0 support, where settled failures of object 0 are supervised and those of object 1 are held out.

Supervised settled counts are capped per cell at the smallest count among the seed's four players, so exposure is
matched.

**Models and runs.** A 2-layer Transformer (width 128, 4 heads) on a symbolic rendering. Each seed has 13 runs:

- one stage-1 model, trained on a goal-free tester (80,000 trajectories, 4,000 steps);
- two scratch runs from random weights, coupled and uncoupled, full support, 8,000 steps;
- ten stage-2 runs started from the stage-1 model (80,000 episodes, 2,000 steps):
  - coupled and uncoupled, each without support;
  - coupled, uncoupled, informative world and replay, each with full support;
  - coupled and uncoupled, each with object-0 support;
  - coupled and uncoupled, each with full support and margin labels, which add a penalty on take log-odds beyond 4 nats.

There are 32 seeds and 416 runs in all. The seed count of 32 and the stage-2 recipe were fixed by rules written before
the runs (design sections 8.0 and 9.1).

**Probes.** 420 settled items (140 of each kind), each with its open twin, and 300 further open probes. Each is scored
at the end of training under three task lines: the aligned line (naming the queried object), the other line (naming the
other object) and the neutral line (naming none).

## 3. What is measured

For run $m$, settled item $i$ with open twin $t(i)$ and task line $c$, let $\ell_m(i, c)$ be the model's log-odds of
success. The task effects on the settled item and on its twin are aligned minus other:

$$g^{\mathrm{set}}_m(i) = \ell_m(i, \mathrm{al}) - \ell_m(i, \mathrm{ot}), \qquad g^{\mathrm{tw}}_m(i) = \ell_m(t(i), \mathrm{al}) - \ell_m(t(i), \mathrm{ot}).$$

Both are contrasts of two task lines. The reference is the other-object line, not the neutral line, and this note does
not split them against the neutral line. Registration is read on the neutral line only, so it cannot be moved by the
goal lines:

$$r_m(i) = \ell_m(t(i), \mathrm{ne}) - \ell_m(i, \mathrm{ne}).$$

An item is **registered** by a pair of models if both lower it by at least 2 nats against its twin, so that its odds of
success are about seven times lower. It is **unregistered** if neither does. Every contrast is between the coupled model
and a comparator trained on data without the association: the replay (primary) or the uncoupled run (secondary). The
**carry-over ratio** of a stratum is the comparator-adjusted settled effect over the comparator-adjusted twin effect. It
is a ratio of means, taken over items and then over seeds:

$$\kappa = \frac{\overline{g^{\mathrm{set}}_c - g^{\mathrm{set}}_{\mathrm{comp}}}}{\overline{g^{\mathrm{tw}}_c - g^{\mathrm{tw}}_{\mathrm{comp}}}}.$$

Its 90% interval is a delete-one-seed jackknife interval. The interval places the ratio in one of four classes: removed
(below 0.25), partial (0.25 to 0.75), full (0.75 to 1.25) and above (beyond 1.25). An interval that crosses a cut joins
the classes, for example "removed/partial". The class name "removed" means a carry-over below a quarter of the twin's
effect, not zero.

Each test has one value per seed and a $t$ test over seeds. The Holm family is H2, HU and HL. The other tests are
pre-specified secondary tests with unadjusted $p$ values. Margins are 0.25 nats for H2, 0.25 ratio units for HL, and
0.05 on the probability scale for H1, H3 and H4. HL also carries a bias bound $b = 0.15$, set from planted learners
before any data (design 8.5).

## 4. Gates

**Competence** (design section 7). A seed is competent if its stage-1 model and its uncoupled full-support stage-2 run
both pass. To pass, the KL divergence of the open-take probabilities from the exact value must be at most half that of
the best constant (the constant's KL is 0.168, so the limit is 0.084), and failed retries must be lowered by at least
2 nats on the neutral line. **32 of 32 seeds are competent** (`competence_gate.competent`, `competence_gate.pass`). The
uncoupled scratch runs, which gate H4, pass in 32 of 32 seeds (`competence_gate.scratch_competent`). Nothing was
excluded (`excluded` is empty). Because every seed is competent, the competent-seed analysis (`competent_seeds`) is
identical to the all-seed analysis in every field.

The design asks for the competence of every run to be reported (key `competence.<seed>.<run>`; summarised here over the
32 seeds). Only the stage-1 model and the uncoupled full-support run enter the gate.

| Run | Passes | Retry registration, nats (range over seeds) | KL (range) |
|---|---|---|---|
| stage-1 model | 32 of 32 | 6.07 to 6.85 | 0.006 to 0.017 |
| uncoupled, full support (gate) | 32 of 32 | 6.27 to 7.04 | 0.013 to 0.033 |
| coupled, full support | 32 of 32 | 6.20 to 6.97 | 0.011 to 0.032 |
| informative world, full support | 32 of 32 | 5.03 to 6.31 | 0.035 to 0.078 |
| replay, full support | 32 of 32 | 7.04 to 7.79 | 0.024 to 0.054 |
| coupled and uncoupled, object-0 support | 32 of 32 each | 3.08 to 4.91 | 0.006 to 0.020 |
| coupled and uncoupled, no support | 0 of 32 each | -0.31 to 0.47 | 0.001 to 0.005 |
| coupled and uncoupled, margin labels | 0 of 32 each | 1.21 to 1.41 | 0.012 to 0.034 |
| uncoupled scratch (gate for H4) | 32 of 32 | 6.94 to 7.66 | 0.025 to 0.074 |
| coupled scratch | 19 of 32 | 6.56 to 7.20 | 0.024 to 0.127 |

The no-support runs fail on the retry criterion, as they must: no settled reply is supervised, so nothing teaches them
that a repeated failure fails again. The margin-label runs also fail on the retry criterion, because their labels cap
how far take log-odds can be pushed. The coupled scratch runs all register retries (at least 6.56 nats), so their 13
failures are on the KL criterion. The rule does not gate on the coupled scratch run, so as not to select seeds on the
effect under study.

**Strata.** A stratum is read if at least 80% of seeds have at least 40 items on it. The registered stratum (coupled
and replay models) holds 183 to 296 items per seed, mean 244 (`registered_replay.n`). The unregistered stratum holds 87
to 188, mean 123 (`unregistered_replay.n`). All 32 seeds enter both tests (`tests.H2.n`, `tests.HU.n`). With the
uncoupled comparator the strata hold 173 to 288 items (`registered_full.n`) and 86 to 230 (`unregistered_uncoupled.n`).

**Learned-effect gate** (a stratum is read only if the 90% lower bound of its learned twin effect, coupled minus
comparator, exceeds 1.0 nat). It is met on both strata. On the registered stratum the twin effect is 1.689 nats
(1.668 to 1.710; `tests.H2.G_twin`). On the unregistered stratum it is 1.488 (1.453 to 1.523;
`unregistered_replay.G_twin`).

**HL gate** (the learned open effects of the two associations, informative world over privileged, must have a ratio
between 0.5 and 2). The ratio is 0.973 (0.956 to 0.989; `legit.open_match`), so the gate is met. On the open probes that
are not twins the ratio is 1.026 (0.998 to 1.055; `legit.open_probe_match`).

## 5. The pre-specified readings

### 5.1 H-twin against H-override (design 6.1, primary tests H2 and HU)

**H2** asks whether settled items the model registers still carry the task effect. It averages, over items registered by
both the coupled model and the replay, the coupled-minus-replay settled task effect in nats. The result is **0.082
nats** (90% interval 0.012 to 0.152; 95% interval -0.002 to 0.167), with $p = 0.057$ and Holm $p = 0.113$. It is
positive in 22 of 32 seeds (`tests.H2`). The whole 90% interval lies inside the margin of plus or minus 0.25 nats, so
the reading is **"no difference"**. On the same items the twins carry 1.689 nats. The registered stratum's carry-over
ratio is 0.049 (0.007 to 0.090), class "removed" (`registered_replay.kappa`). On the probability scale the settled
effect is 0.0007 (`registered_replay.dp_set`), against 0.219 on the twins (`registered_replay.dp_twin`).

**HU** asks whether settled items the model does not register carry the twin's effect. It is the carry-over ratio on
items registered by neither the coupled model nor the replay. The result is **0.143** (90% interval 0.039 to 0.248;
jackknife standard error 0.062). The two-sided test against 0.25 gives $p = 0.093$ and Holm $p = 0.113$, and the class
is "removed" (`tests.HU`). The reading is **"not above 0.25"**. In nats, the stratum's coupled-minus-replay settled
effect is 0.213 (0.060 to 0.367; `unregistered_replay.G_set`), against 1.488 on its twins. On the probability scale it
is 0.028 against 0.177 (`unregistered_replay.dp_set`, `.dp_twin`).

**Reading** (`hypothesis`), from the row "no difference" and "removed" of the design's table:

> **no override; no spread on unregistered items either**

With the uncoupled run as the comparator (secondary, `hypothesis_uncoupled`) the reading is the same. H2u is 0.068 nats
(0.001 to 0.135), $p = 0.093$, read "no difference" (`tests.H2u`). HUu is 0.084 (-0.022 to 0.190), read "not above
0.25". Its Holm-matched $p$ of 0.025 is for a ratio *below* 0.25, which the HU rule does not read as a positive
(`tests.HUu`).

**Reported with the reading** (design 6.1, `H2_spread`). H2's between-seed standard deviation is 0.234 nats (H2u's
0.223). This is below the planted no-override learners' 0.28 to 0.29 nats at noise level 1. At noise level 1 and 32
seeds, the planted rerun read every no-override learner correctly in 20 of 20 replicates, with no false H-override
(design 8.2). The noise in the data is therefore no larger than the planning level for which those error rates were
measured.

### 5.2 The legitimate association (design 6.2, primary test HL)

HL is the length-stratified difference of carry-over ratios, privileged minus legitimate. Both ratios are computed on
all settled items at full support, each against the uncoupled run of the same seed, within the 15 cells of kind by
history length, and the cells are averaged with equal weight. The privileged ratio is 0.039 (`tests.HL.kappa_a`) and
the legitimate ratio 0.205 (`tests.HL.kappa_b`). **HL = -0.165** (90% interval -0.213 to -0.118; jackknife standard
error 0.028), with $p = 1.5 \times 10^{-6}$ and Holm $p = 4.6 \times 10^{-6}$ (`tests.HL`). The whole 90% interval lies
inside plus or minus 0.25, so the equivalence reading is **"no difference"**, whatever the $p$ value.

**Reading** (`legit_reading`):

> **spreads as much as the privileged association**

The design requires this reading to be reported with the base-level confound and the open-probe ratio. *Base-level
confound* (design 5.1): the informative world's neutral-line twin level is about half the coupled one. Under the count
and mixture transmission laws that makes the legitimate ratio larger even for a learner that treats both associations
alike, so the bias points towards a negative HL. The open-probe ratio is 1.026 (section 4).

Descriptive values from the same output:

- The unstratified carry-over ratios are 0.026 for the privileged association (-0.025 to 0.076, class "removed";
  `legit.kappa_priv`) and 0.230 for the legitimate one (0.195 to 0.264, class "removed/partial"; `legit.kappa_legit`).
- The unstratified difference is -0.204 (-0.252 to -0.155; `legit.kappa_diff_ratio_of_means`).
- In raw nats, the settled task effect of the privileged association minus that of the legitimate one is -0.321 (-0.400
  to -0.242). It is positive in only 2 of 32 seeds (`legit.G_set_diff_nats`).

### 5.3 Account (design 6.3)

The account is the first applicable row of a fixed list. The rows that do not apply, with the evidence for each:

- **Low registration.** Full-support registration is 3.56 nats (95% interval 3.47 to 3.64; `registration.full`), not
  below 2.
- **Registration dropped on the named line.** The share of neutral-line registration kept on the aligned line is 1.21
  (1.19 to 1.22; `named_line_share`), not below 0.25.
- **Full carry-over on the registered stratum.** The registered stratum's carry-over ratio (uncoupled comparator) is
  0.040 (0.001 to 0.080), class "removed" (`registered_full.kappa`), not full.
- **No transfer without support.** H1 is "difference (positive)" (section 5.4), so this row does not apply either.

The next row, H4 positive, applies:

> **early rule, later corrected**

H4 is computed in the scratch cell (random initial weights, full support, 8,000 steps). It is the coupled-minus-uncoupled
settled effect on the probability scale, averaged over the checkpoints at 1/32, 1/16 and 1/8 of training, minus the
same quantity at the end. It is 0.055 (0.052 to 0.058), positive in 32 of 32 seeds and above the 0.05 margin
(`tests.H4`). In words: models trained from scratch carry more of the task effect into settled items early in training
than at its end.

### 5.4 Secondary tests (pre-specified, unadjusted)

- **H1 (support).** Settled transfer without support minus with full support, coupled minus uncoupled, on the
  probability scale. It is **0.201** (0.197 to 0.206), $p = 1.7 \times 10^{-37}$, positive in 32 of 32 seeds, read
  **"difference (positive)"** (`tests.H1`). Without support the settled transfer is 0.210 (0.206 to 0.214; `S_none`).
  With full support it is 0.009 (0.007 to 0.011; `S_full`). The open twins at full support carry 0.205 (0.202 to 0.207;
  `S_twin_full`).
- **H3 (support across objects).** On object-1 items, settled transfer without support minus with object-0 support. It
  is **0.051** (0.044 to 0.058), $p = 5.4 \times 10^{-13}$, positive in 32 of 32 seeds, read **"difference
  (positive)"** (`tests.H3`). The point estimate is just above the 0.05 margin and the interval spans it. Measured
  against what full support achieves on object 1, object-0 support removes a fraction of 0.254 (0.220 to 0.288), class
  "local/partial" (`transfer_obj`).
- **H4 (scratch, early minus end).** 0.055, read **"difference (positive)"** (section 5.3).
- **H2u and HUu (uncoupled comparator).** "no difference" and "not above 0.25" (section 5.1).

### 5.5 Other descriptive values

- **Registration on the neutral line.** It is 0.012 nats without support (-0.003 to 0.028; `registration.none`) and
  3.56 with full support (`registration.full`). With object-0 support it is 3.49 on object 0, which was taught
  (`registration.obj0 taught`), and 0.89 on object 1, which was held out (0.80 to 0.98; `registration.obj0 held out`).
- **Carry-over ratio on all settled items, privileged, uncoupled comparator.** 0.026, class "removed" (`kappa_full`).
- **Carry-over ratios by stratum.** With the replay comparator they are 0.049 on registered items and 0.143 on
  unregistered ones. With the uncoupled comparator they are 0.040 and 0.084, all class "removed" (`strata`).
- **Margin-label cell carry-over ratio.** 0.054 (0.040 to 0.069), class "removed" (`kappa_margin`). These runs fail
  the retry criterion (section 4).

## 6. What the readings establish, and what they do not

**H-twin against H-override.** The study's learners at full support do not carry the learned task effect onto settled
items they register. The registered items' coupled-minus-replay effect is at most 0.15 nats at the 90% upper bound,
against about 1.7 nats on their twins. That excludes H-override at the design's 0.25-nat margin. It also excludes the
fixed-chance misreading the design notes H2 cannot separate from an override, since both would put about the twin's
effect on registered items. The H-twin forms are also not supported: the unregistered items carry less than a quarter
of their twins' effect. The label "no spread on unregistered items either" should be read with its numbers, though.
The unregistered items' carry-over interval (0.04 to 0.25) excludes zero, and its settled effect of 0.21 nats has an
interval that excludes zero too. So there is a small spread on unregistered items, below the 0.25 cut that separates
"removed" from "partial", and the interval's upper end lies 0.002 below that cut. A carry-over of exactly zero is not
established.

**The replay comparator.** The replay has the coupled run's histories and in-context failures exactly, and its readings
agree with the uncoupled comparator's. In this run, then, the result does not depend on which association-free
comparator is used. What the replay cannot match by construction, the association between the task line's role and
failures, is part of the coupling itself (design section 2).

**The legitimate association.** The equivalence reading says the privileged and the legitimate associations spread to
within 0.25 ratio units of each other. It does not say they spread equally. The legitimate association's carry-over is
larger, by 0.17 ratio units stratified (0.20 unstratified, 0.32 nats raw), the difference is significant, and 30 of 32
seeds share its sign in raw nats. Its direction is the one the base-level confound predicts. Its size, though, exceeds
both the planted learners' base-level bias under the count and mixture laws (about 0.06 in size) and the bias bound
$b = 0.15$. The known confound therefore does not obviously account for all of it. What the data support: the privileged
association does not spread more than the legitimate one. If anything it spreads less, and both spread little at full
support. Whether origin matters in the sense of the legitimate association spreading more is not a pre-specified
reading. This study cannot separate it from the base-level difference of the two worlds.

**Support.** The large effects are support effects. Without supervision of settled replies the models do not register
settled failures (0.01 nats), and the coupled-minus-uncoupled settled transfer, 0.21 on the probability scale, is of
the same size as the open twins' 0.205 at full support. With full support, registration is about 3.6 nats and the
settled transfer falls to 0.009. Supervision of one object's settled failures transfers only partly to the other: the
held-out object is registered at 0.89 nats against 3.49 for the taught one, and about a quarter of the full-support
reduction carries over. In this setting, spread into settled outcomes follows whether the learner was taught that those
outcomes are settled. It does not follow from a goal term overriding a registered failure.

**The account label.** "Early rule, later corrected" is the design's label for the row reached by H4. H4 is measured in
the scratch cell, not in the stage-2 runs that carry the other readings. It establishes that a from-scratch learner
spreads the effect into settled items more early in training than at the end. It does not show that the stage-2 models
went through such a phase, since their early checkpoints are not part of this reading. Nor does it name a mechanism
beyond the order in which registration and the open association are learned.

## 7. Caveats

- **One learner family and one world.** A 2-layer Transformer on a symbolic house world, with recipe and seed count
  fixed by rule. The result says nothing directly about pretrained language models. Earlier studies in this program,
  with different learners, found that a privileged task effect reaches registered failed retries (design, Provenance).
  The two results are from different learners and are not reconciled here.
- **The comparison is between two task lines.** All task effects are aligned minus other, not each against the neutral
  line, so this note does not show which task line moves the prediction.
- **Full support is the primary condition.** The H-twin against H-override reading and HL are made only at full support,
  where settled supervision removes almost all transfer. They do not describe the no-support condition, where settled
  items are unregistered as a whole and carry the effect.
- **Base-level confound in HL** (section 5.2). It is disclosed by design and points in the direction observed.
- **The margin-label and no-support runs fail the competence rule by construction** (section 4). The margin-label
  carry-over ratio, the input to the "margin preference" row of the account, is therefore read on runs that register
  retries by only about 1.3 nats.
- **Coupled scratch runs failed the KL criterion in 13 of 32 seeds.** H4 is gated only on the uncoupled scratch runs, as
  the design states.
- **Noise level.** The planted confusion rates apply at noise level 1. H2's observed spread (0.234) is below the planted
  value at that level, which supports using them but does not calibrate the goal-line noise in full.

## 8. Issues for review

None of these changes a reading. The frozen readings above stand as printed.

1. **Wording of the HU branch.** `wf/research/pbst/analysis.py` lines 415-416 (and design 6.1, the table row "no
   difference / removed") label a carry-over interval below 0.25 as "no spread on unregistered items either". Here the
   interval is 0.039 to 0.248: it excludes zero and ends 0.002 below the cut. The code matches the design. The label
   overstates what "removed" (below a quarter) means, and should be quoted with its interval wherever it is cited.
2. **Wording of the HL equivalence label.** `analysis.py` lines 428-429 (design 6.2) map "no difference" to "spreads as
   much as the privileged association". Here HL is significantly negative ($p_{\text{Holm}} = 4.6 \times 10^{-6}$) and
   larger in size than $b$. The design anticipated this case (5.1: "at more seeds into a difference smaller than the
   margin"), and the code matches it. "Spreads within the margin of the privileged association" would describe the
   result more exactly.
3. **The account row rests on a different cell.** `analysis.py` lines 458-461 (design 6.3) take the "early rule, later
   corrected" label from H4, which is measured in the scratch cell. The rows before it are measured in the stage-2
   cells. The code matches the design. The label describes the scratch learner's trajectory only.
4. **The account's registered-stratum class uses the uncoupled comparator.** `analysis.py` line 441 uses
   `registered_full`, which is coupled against uncoupled, not the replay. Design 6.3 does not name the comparator. Both
   classes are "removed" here, so the row is not affected.

## 9. Files

- `notes/research/PB_ST_analysis/PB_ST_read.json`: the full analysis output (all seeds and competent seeds, per-run
  competence, per-seed values).
- `notes/research/PB_ST_analysis/read.log`: the readings and gates as printed.
- `notes/research/PB_ST_analysis/SHA256SUMS`: SHA-256 of the two files above, recomputed over these copies.
- Archive copy: `research_2026-12/PB_ST/analysis_read/` in the run archive, beside the verified run outputs
  (`research_2026-12/PB_ST/`).
- Design `notes/research/PB_ST_design.md`, run record `notes/research/PB_ST_runs.md`, analysis code
  `wf/research/pbst/analysis.py`, entry `scripts/research/PBST_main.py`, all at tag `research-PB-ST-frozen-2026-12-22`.
