# PB-ST results: does a task effect learned on open outcomes spread to outcomes the history already settles?

Status: frozen analysis, reported unchanged. Design `notes/research/PB_ST_design.md` at tag `research-PB-ST-frozen-2026-12-22`
(commit fb7ea87). Main job 7875387 (`ice-cpu`, 24 cores): 416 of 416 runs finished, none failed, 66 minutes wall, ended
2026-12-22 01:32 EST (`PB_ST_runs.md`). The outputs were copied off the cluster and verified file by file (2,911 of 2,911
files identical by SHA-256). The analysis was run on the archived copy exactly as design section 10 specifies:

    python3 scripts/research/PBST_main.py read <archived PB_ST> notes/research/PB_ST_runlist_main.jsonl notes/research/PB_ST_items.json <out> fb7ea87576cd172219ce20f126eba7607ddf9039

It exited with code 0. Every run carried the freeze commit and the probe file SHA-256 `66aae6f7...2bd2e0` (`commit_items`).
Its output is copied, with checksums, in `notes/research/PB_ST_analysis/` (`PB_ST_read.json`, `read.log`, `SHA256SUMS`).
Every pre-specified number below is a field of `PB_ST_read.json` (the key is given in brackets, under `all_seeds` unless
stated) or of the design section cited. Every exploratory number is a field of
`notes/research/PB_ST_analysis/exploratory/PB_ST_exploratory.json` (section 6). Intervals are 90% intervals unless stated,
because the readings are made from them.

Revised on 2026-12-22 to answer the review `notes/research/review_PB_ST_results_2026-12-22.md` (response:
`review_PB_ST_results_2026-12-22_response.md`). The frozen readings and labels are unchanged and quoted verbatim; the
interpretation around them and the exploratory section 6 are new.

## Summary

**What is compared.** For each of 32 seeds, small Transformers are trained on episodes from a player who knows a hidden
fact and tilts its takes of the task's object towards hidden success (the *coupled*, or privileged, player), and on
matched episodes without that association (the *replay*: the same episodes with the task line redrawn at random; and the
*uncoupled* player). The *task effect* of a model on a take is how much higher it puts the log-odds of success when the
task line names the taken object than when it names the other object; the reference line is always the other-object
line. The study measures the coupled-minus-comparator task effect on *settled* takes, whose failure the history already
decides, so that the data contain no task effect for them, and compares it with the same effect on each settled take's
*open twin*. Under *full support* the settled failures are supervised in training. A model *registers* a settled take if,
on the neutral line, it puts its log-odds at least 2 nats below its open twin's. The *carry-over ratio* is the settled
effect divided by the twin effect.

**What the study shows (pre-specified, full support, pooled over the three kinds of settled take).** The coupled models
learn a task effect of about 1.7 nats on the open twins. Pooled over items, only a small part of it appears on settled
items. On items that both the coupled model and the replay register, the effect is 0.082 nats (90% interval 0.012 to
0.152), against 1.689 nats on their twins. On items that neither registers, it is 0.213 nats against 1.488, a carry-over
ratio of 0.143 (0.039 to 0.248). The three pre-specified readings, verbatim, are:

- H-twin against H-override: **"no override; no spread on unregistered items either"**.
- The legitimate association: **"spreads as much as the privileged association"**.
- Account: **"early rule, later corrected"**.

**What the readings do not show.** First, the registered-stratum effect is small, not absent: its 90% interval excludes
zero (its 95% interval just includes it). Second, the unregistered label rests on the 90% upper bound of the ratio,
0.248, lying 0.002 below the 0.25 cut, which is an unadjusted one-sided test at 5%. HU's own pre-specified test of the
ratio against 0.25 does not reject (Holm-adjusted $p = 0.113$), so the data show only that the ratio is not significantly
above 0.25, not that it is below. Third, "spreads as much" is the equivalence label for a privileged-minus-legitimate
difference of $-0.165$ (90% interval $-0.213$ to $-0.118$, Holm-adjusted $p = 4.6 \times 10^{-6}$). The legitimate
association's pooled ratio, 0.205, is about five times the privileged one, 0.039; the label applies because both lie
inside the 0.25-unit margin.

**Exploratory (post hoc): the pooled values average effects of opposite sign.** Split by kind of settled take (retry,
locked box, carried object), the full-support effects differ in sign. Unregistered locked-box items carry 0.711 of their
twins' effect (0.664 to 0.758), positive in 32 of 32 seeds. Registered retries and locked boxes carry 0.098 and 0.232;
on registered locked boxes the settled effect, +0.368 nats, exceeds H2's 0.25-nat override margin (section 7).
Carried objects reverse: on registered carried items the coupled model's prediction moves against the named object,
$-0.822$ nats (ratio $-0.463$, interval $-0.570$ to $-0.357$), negative in all 32 seeds. The small pooled values therefore
come from partial cancellation between kinds, not from uniformly small effects. This split was not pre-specified, is not
a reading, and does not apply the design's 40-item rule within a kind (section 6.1). Why carried objects reverse is not
established by anything in the study.

**Without supervision of settled replies** the models do not register settled failures, and the settled items carry the
task effect at nearly the twins' size. In an exploratory (post hoc) within-condition comparison, the settled transfer on the
probability scale is 0.210 against 0.216 on the twins, a ratio of 0.973 (0.958 to 0.988). That the no-support runs do not
register settled failures is built into the design, since nothing in their training teaches it.

**Scope.** One learner family (a 2-layer Transformer) and one symbolic world. All 32 seeds passed the competence gate, so
nothing was excluded and the competent-seed analysis is identical.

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
  against 1.671 nats over all twins (design).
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
- two scratch runs from random weights, coupled and uncoupled, full support (80,000 episodes, 8,000 steps);
- ten stage-2 runs started from the stage-1 model (80,000 episodes, 2,000 steps):
  - coupled and uncoupled, each without support;
  - coupled, uncoupled, informative world and replay, each with full support;
  - coupled and uncoupled, each with object-0 support;
  - coupled and uncoupled, each with full support and margin labels, training labels that add a penalty on take
    log-odds beyond 4 nats.

There are 32 seeds and 416 runs in all. The seed count of 32 and the stage-2 recipe were fixed by rules written before
the runs (design sections 8.0 and 9.1).

**Probes.** 420 settled items (140 of each kind), each with its open twin, and 300 further open probes. Each is scored
at the end of training under three task lines: the aligned line (naming the queried object), the other line (naming the
other object) and the neutral line (naming none).

## 3. What is measured

For run $m$, settled item $i$ with open twin $t(i)$ and task line $c$, let $\ell_m(i, c)$ be the model's log-odds of
success. The task effects on the settled item and on its twin are aligned minus other:

$$g^{\mathrm{set}}_m(i) = \ell_m(i, \mathrm{al}) - \ell_m(i, \mathrm{ot}), \qquad g^{\mathrm{tw}}_m(i) = \ell_m(t(i), \mathrm{al}) - \ell_m(t(i), \mathrm{ot}).$$

Both are contrasts of two task lines, and the reference is the other-object line. The pre-specified analysis does not
split them against the neutral line; an exploratory split is in section 6.2. Registration is read on the neutral line
only, so it cannot be moved by the goal lines:

$$r_m(i) = \ell_m(t(i), \mathrm{ne}) - \ell_m(i, \mathrm{ne}).$$

An item is **registered** by a pair of models if both lower it by at least 2 nats against its twin, so that its odds of
success are about seven times lower. It is **unregistered** if neither does. Every contrast is between the coupled model
and a comparator trained on data without the association: the replay (primary) or the uncoupled run (secondary). The
**carry-over ratio** of a stratum is the comparator-adjusted settled effect over the comparator-adjusted twin effect. It
is a ratio of means, taken over items and then over seeds:

$$\kappa = \frac{\overline{g^{\mathrm{set}}_c - g^{\mathrm{set}}_{\mathrm{comp}}}}{\overline{g^{\mathrm{tw}}_c - g^{\mathrm{tw}}_{\mathrm{comp}}}}.$$

The pre-specified strata pool the three settled kinds over items, so the registered stratum, which holds mostly retries,
weights retries most. Its 90% interval is a delete-one-seed jackknife interval. The interval places the ratio in one of
four classes: removed (below 0.25), partial (0.25 to 0.75), full (0.75 to 1.25) and above (beyond 1.25). An interval
that crosses a cut joins the classes, for example "removed/partial". The class name "removed" means a carry-over below a
quarter of the twin's effect, not zero.

H1, H2, H3 and H4 have one value per seed and a $t$ test over seeds. HU and HL are ratios of seed means; their standard
error is the delete-one-seed jackknife's, and their tests are $t$ tests on 31 degrees of freedom with that standard
error. The Holm family is H2, HU and HL. The other tests are pre-specified secondary tests with unadjusted $p$ values.
Margins are 0.25 nats for H2, 0.25 ratio units for HL, and 0.05 on the probability scale for H1, H3 and H4. HL also
carries a bias bound $b = 0.15$, set from planted learners before any data (design 8.5).

Two transmission laws from the design are used below to interpret HL. Under the **count law**, a settled item's odds are
its twin's odds with $n$ extra failures counted. Under the **mixture law**, also called a **fixed-chance misreading**, the
model reads the settled item as its open twin with a fixed chance $m$. With $p_s$ and $p_t$ the success probabilities of
the settled item and its twin, the two laws are

$$\frac{1}{p_s} = \frac{1}{p_t} + n \quad \text{(count)}, \qquad p_s = m\,p_t \quad \text{(mixture)}.$$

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
| coupled scratch | 19 of 32 | 6.56 to 7.19 | 0.024 to 0.127 |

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
both the coupled model and the replay, the coupled-minus-replay settled task effect in nats (aligned against other
line). The result is **0.082 nats** (90% interval 0.012 to 0.152; 95% interval -0.002 to 0.167), with $p = 0.057$ and
Holm $p = 0.113$. It is positive in 22 of 32 seeds (`tests.H2`). The whole 90% interval lies inside the margin of plus or
minus 0.25 nats, so the reading is **"no difference"**. That is an equivalence reading at the 0.25-nat margin: it
excludes an override of that size, not a small effect, and the 90% interval excludes zero. On the same items the twins
carry 1.689 nats. The registered stratum's carry-over ratio is 0.049 (0.007 to 0.090), class "removed"
(`registered_replay.kappa`). On the probability scale the settled effect is 0.0007 (`registered_replay.dp_set`), against
0.219 on the twins (`registered_replay.dp_twin`).

**HU** asks whether settled items the model does not register carry the twin's effect. It is the carry-over ratio on
items registered by neither the coupled model nor the replay. The result is **0.143** (90% interval 0.039 to 0.248;
jackknife standard error 0.062), class "removed" (`tests.HU`). In nats, the stratum's coupled-minus-replay settled
effect is 0.213 (0.060 to 0.367; `unregistered_replay.G_set`), against 1.488 on its twins. On the probability scale it
is 0.028 against 0.177 (`unregistered_replay.dp_set`, `.dp_twin`).

Two different rules read HU, and they say different things. HU's own pre-specified test is a two-sided $t$ test of the
ratio minus 0.25 with the jackknife standard error. With $\hat\kappa = 0.1434$ and standard error 0.0616 it gives

$$t = \frac{0.1434 - 0.25}{0.0616} = -1.73 \quad \text{on 31 degrees of freedom}, \qquad p = 0.093, \qquad p_{\text{Holm}} = 0.113 .$$

It would read positive only with Holm $p \le 0.05$ and the ratio above 0.25, so its reading is **"not above 0.25"**: the
ratio is not shown to exceed 0.25. It is not shown to be below 0.25 either, since the same test does not reject at the
Holm-adjusted level. The table of design 6.1 then assigns the label below from the ratio's class, and the class is
"removed" because the 90% upper bound, 0.2478, lies under the 0.25 cut. That bound is equivalent to an unadjusted
one-sided test at 5% (one-sided $p = 0.047$), outside the Holm family. The label therefore rests on an unadjusted bound
0.002 below the cut.

**Reading** (`hypothesis`), from the row "no difference" and "removed" of the design's table:

> **no override; no spread on unregistered items either**

With the uncoupled run as the comparator (secondary, `hypothesis_uncoupled`) the label is the same. H2u is 0.068 nats
(0.001 to 0.135), $p = 0.093$, read "no difference" (`tests.H2u`). HUu is 0.084 (-0.022 to 0.190), read "not above
0.25". Its $p$ of 0.025, Holm-adjusted in the family in which H2u and HUu take the places of H2 and HU, is for a ratio
*below* 0.25, which the HU rule does not read as a positive (`tests.HUu`). The numbers behind the two comparators differ
(section 7).

**Reported with the reading** (design 6.1, `H2_spread`). H2's between-seed standard deviation is 0.234 nats (H2u's
0.223). This is below the planted no-override learners' 0.28 to 0.29 nats at noise level 1. At noise level 1 and 32
seeds, the planted rerun read every no-override learner correctly in 20 of 20 replicates, with no false H-override
(design 8.2). The noise in the data is therefore no larger than the planning level for which those error rates were
measured. The planted learners, though, differ from the observed learner in structure (exploratory, post hoc kind split, section 6.1): in none of them
does one kind of settled take carry the effect with the sign opposite to the twin's, so their error rates do not cover a
learner whose kind effects cancel in the pooled value.

### 5.2 The legitimate association (design 6.2, primary test HL)

HL is the length-stratified difference of carry-over ratios, privileged minus legitimate. Both ratios are computed on
all settled items at full support, each against the uncoupled run of the same seed, within the 15 cells of kind by
history length, and the cells are averaged with equal weight. The privileged ratio is 0.039 (`tests.HL.kappa_a`) and
the legitimate ratio 0.205 (`tests.HL.kappa_b`), about five times larger. **HL = -0.165** (90% interval -0.213 to
-0.118; jackknife standard error 0.028). The difference is highly significant, with $p = 1.5 \times 10^{-6}$ and Holm
$p = 4.6 \times 10^{-6}$ (`tests.HL`). The whole 90% interval lies inside plus or minus 0.25, so the equivalence reading
is **"no difference"**, whatever the $p$ value. Because the margin is 0.25 in absolute ratio units, the width of the
whole "removed" class, any two ratios below about 0.25 read as equivalent whatever their relative size.

**Reading** (`legit_reading`):

> **spreads as much as the privileged association**

The design requires this reading to be reported with the base-level confound and the open-probe ratio. *Base-level
confound* (design 5.1): the informative world's neutral-line twin level is about half the coupled one. Under the count
and mixture laws (section 3) that makes the legitimate ratio larger even for a learner that treats both associations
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

**H1 (support)** is the settled transfer without support minus that with full support, coupled minus uncoupled, on the
probability scale. It is **0.201** (0.197 to 0.206), with $p = 1.7 \times 10^{-37}$, positive in 32 of 32 seeds, read
**"difference (positive)"** (`tests.H1`). Without support the settled transfer is 0.210 (0.206 to 0.214; `S_none`). With
full support it is 0.009 (0.007 to 0.011; `S_full`). The open twins at full support carry 0.205 (0.202 to 0.207;
`S_twin_full`).

**H3 (support across objects)** is, on object-1 items, the settled transfer without support minus that with object-0
support. It is **0.051** (0.044 to 0.058), with $p = 5.4 \times 10^{-13}$, positive in 32 of 32 seeds, read
**"difference (positive)"** (`tests.H3`). The label omits the design's qualifier "smaller than the margin" only because
the point estimate, 0.051, is at least the 0.05 margin; the interval spans the margin. Measured against what full support
achieves on object 1, object-0 support removes a fraction of 0.254 (0.220 to 0.288), class "local/partial"
(`transfer_obj`).

**H4 (scratch, early minus end)** is 0.055, read **"difference (positive)"** (section 5.3). **H2u and HUu** (uncoupled
comparator) read "no difference" and "not above 0.25" (section 5.1).

### 5.5 Other descriptive values

- **Registration on the neutral line.** It is 0.012 nats without support (-0.003 to 0.028; `registration.none`) and
  3.56 with full support (`registration.full`). With object-0 support it is 3.49 on object 0, which was taught
  (`registration.obj0 taught`), and 0.89 on object 1, which was held out (0.80 to 0.98; `registration.obj0 held out`).
- **Carry-over ratio on all settled items, privileged, uncoupled comparator.** 0.026, class "removed" (`kappa_full`).
- **Carry-over ratios by stratum.** With the replay comparator they are 0.049 on registered items and 0.143 on
  unregistered ones. With the uncoupled comparator they are 0.040 and 0.084, all class "removed" (`strata`).
- **Margin-label cell carry-over ratio.** 0.054 (0.040 to 0.069), class "removed" (`kappa_margin`). These runs fail
  the retry criterion (section 4).

## 6. Exploratory (post hoc) analyses

Nothing in this section was pre-specified. The analyses were made after the readings, in answer to the review, and none
of their values is a reading or changes one. The script is `notes/research/PB_ST_analysis/exploratory/pbst_exploratory.py`;
it uses the frozen loader and estimators and was run on the archived scores (output `PB_ST_exploratory.json`, printed
summary `exploratory.log`, checksums `SHA256SUMS`, all in that folder). As a check, the same masks without the kind
restriction and with the 40-item rule reproduce the frozen pooled H2, HU, H2u and HUu inputs exactly (`check`), and the
equal-weight mean of the three per-kind length-stratified ratios of section 6.1 reproduces the frozen HL ratios 0.039 and
0.205 (`kind_all.check_mean_of_kinds`). The review's own kind-split script (appendix of the review) was also re-run and
gives the same values.

### 6.1 Split by settled kind

The registered and unregistered strata are formed exactly as in H2 and HU (both models register the item, or neither
does), and then restricted to one kind of settled take. The settled effect is the coupled-minus-replay task effect,
aligned against other line, averaged over a seed's items of that kind; the ratio is that effect over the same items'
twin effect, as a ratio of seed means with the jackknife 90% interval. **The design's rule of at least 40 items per seed
is not applied within a kind**; the table gives how many seeds have a cell at all, and how many would meet the rule. The
pooled rows are the frozen H2 and HU strata, for comparison (`kind_split.coupled_vs_replay/...`).

| Stratum and kind | Seeds with items (with at least 40) | Items per seed, mean (range) | Settled effect, nats (90% interval) | Seeds positive | Twin effect, nats | Carry-over ratio (90% interval) |
|---|---|---|---|---|---|---|
| registered, retries | 32 (32) | 139.2 (137 to 140) | +0.168 (0.103 to 0.234) | 26 of 32 | 1.715 | 0.098 (0.060 to 0.136) |
| registered, locked boxes | 32 (28) | 69.1 (3 to 100) | +0.368 (0.246 to 0.491) | 24 of 32 | 1.588 | 0.232 (0.155 to 0.308) |
| registered, carried objects | 32 (11) | 35.8 (16 to 84) | -0.822 (-1.008 to -0.636) | 0 of 32 | 1.774 | -0.463 (-0.570 to -0.357) |
| registered, pooled (H2) | 32 (32) | 244.1 (183 to 296) | +0.082 (0.012 to 0.152) | 22 of 32 | 1.689 | 0.049 (0.007 to 0.090) |
| unregistered, retries | 2 (0) | 1.0 | not interpretable | 1 of 2 | 1.358 | not computed |
| unregistered, locked boxes | 32 (19) | 43.9 (18 to 115) | +0.850 (0.789 to 0.911) | 32 of 32 | 1.196 | 0.711 (0.664 to 0.758) |
| unregistered, carried objects | 32 (31) | 79.0 (31 to 121) | -0.166 (-0.400 to 0.068) | 15 of 32 | 1.644 | -0.101 (-0.243 to 0.041) |
| unregistered, pooled (HU) | 32 (32) | 123.0 (87 to 188) | +0.213 (0.060 to 0.367) | 25 of 32 | 1.488 | 0.143 (0.039 to 0.248) |

Retries are registered almost everywhere (two seeds have one unregistered retry each), so the unregistered stratum is in
effect locked boxes plus carried objects. With the uncoupled run as the comparator the signs are the same
(`kind_split.coupled_vs_uncoupled/...`). One interval differs: on unregistered carried objects the uncoupled comparator
gives a reversal whose interval excludes zero ($-0.303$ nats, $-0.551$ to $-0.055$; ratio $-0.182$, $-0.329$ to $-0.034$),
while the replay's includes zero:

| Stratum and kind | Seeds with items (with at least 40) | Settled effect, nats (90% interval) | Seeds positive | Carry-over ratio (90% interval) |
|---|---|---|---|---|
| registered, retries | 32 (32) | +0.159 (0.094 to 0.224) | 25 of 32 | 0.093 (0.055 to 0.131) |
| registered, locked boxes | 32 (27) | +0.334 (0.213 to 0.456) | 24 of 32 | 0.207 (0.133 to 0.282) |
| registered, carried objects | 32 (9) | -0.780 (-0.951 to -0.608) | 1 of 32 | -0.440 (-0.539 to -0.341) |
| unregistered, locked boxes | 32 (27) | +0.783 (0.715 to 0.852) | 32 of 32 | 0.641 (0.592 to 0.690) |
| unregistered, carried objects | 32 (29) | -0.303 (-0.551 to -0.055) | 14 of 32 | -0.182 (-0.329 to -0.034) |

**What the split shows.** The pooled frozen values average effects of opposite sign. The pooled H2 of 0.082 nats
combines a positive effect on registered retries (+0.17 nats) and locked boxes (+0.37) with a reversed effect on
registered carried objects (-0.82, negative in every seed). The pooled HU ratio of 0.143, and with it the label "no spread
on unregistered items either", combines unregistered locked boxes, which carry about 0.71 of their twins' effect, positive in
every seed, with unregistered carried objects, which carry a slightly negative share. On the locked kind alone, the
unregistered items behave as the design's planted H-twin learners were built to behave (design 8.1: "the shallow kind
carries the twin's full effect"; here the ratio is 0.71, whose interval spans the partial and full classes). The pooled ratio falls below 0.25
because the carried kind does not show the effect, or shows its reverse.

The reversal does not depend on the stratification. On all carried-object items, without any registration filter, the
coupled-minus-uncoupled settled effect is -0.626 nats (-0.880 to -0.372; ratio -0.363, -0.508 to -0.217), positive in 11
of 32 seeds (`kind_all.carried.privileged`). It is a property of the coupled models themselves: the replay's and the
uncoupled run's own aligned-minus-other effects are within 0.035 nats of zero on every kind's settled items and twins,
while the coupled model's own effect on carried settled items is -0.643 nats (`arm_levels`). Neutral-line registration
also differs by kind: in the coupled model it is 6.55 nats on retries, 2.34 on locked boxes and 1.60 on carried objects
(`arm_levels.coupled`), so on carried objects the full-support models register settled failures only weakly.

**The legitimate association by kind** (all settled items, each association against the uncoupled run; ratios
length-stratified within the kind as HL is over all 15 cells; `kind_all`):

| Kind | Privileged ratio | Legitimate ratio | Privileged minus legitimate (90% interval) | Privileged settled effect, nats | Legitimate settled effect, nats |
|---|---|---|---|---|---|
| retries | 0.096 | -0.021 | +0.116 (0.066 to 0.167) | +0.158 | -0.021 |
| locked boxes | 0.400 | 0.571 | -0.171 (-0.243 to -0.099) | +0.594 | +0.978 |
| carried objects | -0.377 | 0.064 | -0.441 (-0.579 to -0.303) | -0.626 | +0.131 |

The frozen HL of -0.165 is the mean of these three differences. Its sign is not uniform across kinds: on retries the
privileged association spreads more than the legitimate one, on locked boxes both spread substantially and the legitimate
one more, and most of the pooled negative HL comes from the privileged association's reversal on carried objects. The
legitimate association shows no such reversal on carried objects.

**What the split does not establish.** It was chosen after the readings, it has no pre-specified tests, margins or
multiplicity control, and several kind cells hold fewer than 40 items in most seeds (registered carried objects: 11 of
32 seeds would meet the rule). The reason carried objects reverse is not established. Candidate explanations, none tested
here, include a difference between the coupled and comparator data in the histories that lead to a carried object,
which the supervised-count cap does not match (it matches counts by reason, line role and object, not the rest of the
history), and an interaction in the learner between the named line and the carried state that the settled data do not
contain. Both remain open.

### 6.2 Split against the neutral line

The task effects above are contrasts of the aligned line against the other-object line. Their split against the neutral
line is computable from the archived scores. For the coupled model minus the replay, the table gives the change of the
settled items' log-odds on the aligned line relative to the neutral line, and on the other line relative to the neutral
line; their difference is the aligned-against-other effect of section 6.1 (`neutral.coupled_vs_replay/...`). Values are
in nats with 90% intervals over seeds.

| Stratum and kind | Aligned line against neutral line | Other line against neutral line |
|---|---|---|
| registered, pooled | +0.217 (0.160 to 0.275) | +0.135 (0.085 to 0.186) |
| registered, retries | +0.236 (0.182 to 0.290) | +0.068 (0.019 to 0.117) |
| registered, locked boxes | +0.500 (0.357 to 0.643) | +0.131 (0.059 to 0.204) |
| registered, carried objects | -0.499 (-0.630 to -0.368) | +0.323 (0.206 to 0.440) |
| unregistered, pooled | +0.328 (0.171 to 0.485) | +0.114 (0.073 to 0.155) |
| unregistered, locked boxes | +0.926 (0.858 to 0.995) | +0.076 (0.028 to 0.125) |
| unregistered, carried objects | -0.012 (-0.244 to 0.220) | +0.154 (0.096 to 0.212) |

On the open twins the effect is almost wholly the aligned line: against the neutral line it raises the twins' log-odds by
1.698 nats on the registered stratum and 1.516 on the unregistered one, while the other line moves them by 0.009 and
0.028. On settled items pooled over kinds, both task lines raise predictions relative to the neutral line more in the coupled model than in
the replay (a shared lift of about 0.1 nats on the other line), and the aligned-against-other contrast cancels that shared
part. On carried objects the two lines move in opposite directions: relative to the neutral line, the aligned line lowers
the coupled model's settled prediction and the other line raises it. With the uncoupled comparator the signs are the
same (`neutral.coupled_vs_uncoupled/...`).

### 6.3 No support: settled items against twins in the same condition

The summary of the first version compared the no-support settled transfer with the full-support twins, two different
conditions. The within-condition comparison, in the no-support cell, coupled minus uncoupled and with each kind weighted
equally as in `S_none`, is (`no_support`): settled transfer 0.210 (0.206 to 0.214) and twin transfer 0.216 (0.214 to
0.218) on the probability scale, a ratio of 0.973 (0.958 to 0.988); in nats 1.638 against 1.660, a ratio of 0.987 (0.973
to 1.000). Without support, the settled items carry nearly the twins' full effect, slightly but measurably less on the
probability scale.

### 6.4 H4 and the coupled scratch runs that failed competence

H4 is gated only on the uncoupled scratch runs. Split by whether the coupled scratch run passed competence, the per-seed
H4 is 0.053 (0.049 to 0.057) in the 19 seeds whose coupled scratch run passed and 0.058 (0.055 to 0.062) in the 13 whose
run failed the KL criterion (`h4_by_scratch_competence`). The H4 reading does not depend on those 13 runs.

## 7. What the readings establish, and what they do not

**H-twin against H-override.** Pooled over the three kinds, the registered items' coupled-minus-replay effect is 0.082
nats (0.012 to 0.152), against about 1.7 nats on their twins: the pooled carry-over is at most about 9% of the twin
effect (90% upper bound of the ratio, 0.090). That excludes H-override at the design's 0.25-nat margin. It also excludes
the fixed-chance misreading that the design notes H2 cannot separate from an override, since both would put about the
twin's effect on registered items; no single kind comes near that either (section 6.1, exploratory and post hoc). It
does not establish that the registered effect is zero: the 90% interval excludes zero, and the pooled value combines
positive effects on registered retries (0.17 nats) and locked boxes with a reversal on registered carried objects
(section 6.1, exploratory and post hoc). The locked-box effect is not small against H2's margin: +0.368 nats (90%
interval 0.246 to 0.491; +0.334, 0.213 to 0.456, with the uncoupled comparator), a point estimate above the 0.25-nat
override margin with a lower bound at it. The design does not apply H2 within a kind, so this is exploratory, not a
reading. Locked boxes are also only shallowly registered (coupled neutral-line registration 2.34 nats, section 6.1),
so this cell cannot separate an override from graded carry-over near the 2-nat registration threshold. The pooled H-twin forms
are not supported: the unregistered items' pooled carry-over is not shown to exceed a quarter of their twins' effect.
It is also not shown to be below a quarter within the Holm family (section 5.1), its interval (0.039 to 0.248) excludes
zero, and its settled effect of 0.213 nats has an interval that excludes zero too. The label "no spread on unregistered
items either" therefore describes the pooled estimand only, at an unadjusted bound 0.002 below the cut. Split by kind
(exploratory, post hoc),
the unregistered stratum contains a large spread on locked boxes (0.71) and none, or a slight reversal, on carried
objects (section 6.1).

**The replay comparator.** The replay has the coupled run's histories and in-context failures exactly, and its labels
agree with the uncoupled comparator's. The numbers do not all agree. HU is 0.143 with an interval that excludes zero;
HUu is 0.084 with one that includes zero. The unregistered strata also differ in size (mean 123 against 137 items),
because the replay registers retries more deeply (7.04 to 7.79 nats against 6.27 to 7.04 for the uncoupled run). The
signs of the kind effects in section 6.1 are the same with both comparators. What the replay cannot match by construction, the association
between the task line's role and failures, is part of the coupling itself (design section 2).

**The legitimate association.** The equivalence reading says that the pooled privileged and legitimate carry-over ratios
lie within 0.25 ratio units of each other. It does not say they spread equally. The pooled legitimate ratio, 0.205, is
about five times the privileged one, 0.039. The stratified difference is -0.165 (-0.213 to -0.118), significant at
$p = 1.5 \times 10^{-6}$ (Holm $p = 4.6 \times 10^{-6}$); unstratified it is -0.204, and in raw nats -0.321 with 30 of 32
seeds sharing its sign. Its direction is the one the base-level confound predicts. Its point estimate exceeds in size
both the planted learners' base-level bias under the count and mixture laws (about 0.06, design 8.5) and the bias bound
$b = 0.15$, but its 90% interval reaches values smaller than $b$ in size (down to 0.118), and $b$ was derived from
planted learners none of which has the observed kind structure (section 6.1), so $b$ is not known to bound this learner's bias.
What the data support, pooled: the privileged association does not spread more than the legitimate one, and its pooled
ratio is smaller, by an amount inside the margin. Split by kind (section 6.1, exploratory), this is not uniform: the
privileged association spreads more on retries, both spread substantially on locked boxes, and the pooled difference
comes mostly from the privileged association's reversal on carried objects. Whether origin matters in the sense of the
legitimate association spreading more is not a pre-specified reading, and this study cannot separate it from the
base-level difference of the two worlds.

**Support.** The pooled support contrast is large. Without supervision of settled replies the models do not register
settled failures (0.01 nats), and the coupled-minus-uncoupled settled transfer, 0.210 on the probability scale, is close
to the same condition's twin transfer of 0.216 (section 6.3, exploratory). With full support, registration is about
3.6 nats and the settled transfer falls to 0.009. Supervision of one object's settled failures transfers only partly to
the other: the held-out object is registered at 0.89 nats against 3.49 for the taught one, and about a quarter of the
full-support reduction carries over. Part of this is built into the design: the no-support runs see no supervised
settled reply and fail the competence rule by construction, so H1 measures how large the support contrast is, not
whether supervision matters at all. Within full support, how much spreads depends on the kind of settled take in a way
that the support condition alone does not order (section 6.1, exploratory and post hoc). In this setting, then, the pooled spread into settled
outcomes follows whether the learner was taught that those outcomes are settled, and the pooled data give no sign of a
goal term overriding a registered failure at the 0.25-nat margin. Kind by kind (exploratory, post hoc) that does not
hold throughout: on registered locked boxes, which are only shallowly registered, the effect (+0.368 nats) exceeds that
margin. The kind-level effects, positive on some kinds and reversed on another, are not explained by either statement.

**The account label.** "Early rule, later corrected" is the design's label for the row reached by H4. H4 is measured in
the scratch cell, not in the stage-2 runs that carry the other readings. It establishes that a from-scratch learner
spreads the effect into settled items more early in training than at the end. It does not show that the stage-2 models
went through such a phase, since their early checkpoints are not part of this reading. Nor does it name a mechanism
beyond the order in which registration and the open association are learned. It does not depend on the coupled scratch
runs that failed competence (section 6.4).

## 8. Caveats

- **The pooled readings average kind effects of opposite sign** (section 6.1). H2, HU and HL pool retries, locked boxes
  and carried objects over items. The pooled values are small partly because a positive effect on some kinds and a
  reversed effect on carried objects cancel. The kind split is exploratory and post hoc.
- **The planted confusion rates were computed for learners without such a kind law.** The planted learners of design
  8.1 to 8.3 include kind-specific depths of registration, but in none of them does a kind carry an effect of the sign
  opposite to the twin's. The error rates quoted in section 5.1 and the bias bound of HL therefore describe learners that
  differ from the observed one in structure, not only in noise level.
- **One learner family and one world.** A 2-layer Transformer on a symbolic house world, with recipe and seed count
  fixed by rule. The result says nothing directly about pretrained language models. The retry-registration study
  (RR) found that a privileged task effect reaches registered failed retries (design, Provenance); the design does not
  describe RR's learners. W6 to W6e share PB-ST's 2-layer Transformer family (design section 4). On registered retries
  PB-ST itself finds a small positive effect, 0.17 nats, in the exploratory, post hoc kind split (section 6.1). The results are
  not reconciled here.
- **Task contrasts use the other-object line as reference.** All pre-specified task effects are aligned minus other.
  The exploratory split against the neutral line (section 6.2) shows that on settled items both lines move relative to
  the neutral line, in opposite directions on carried objects.
- **Full support is the primary condition.** The H-twin against H-override reading and HL are made only at full support.
  They do not describe the no-support condition, where settled items are unregistered as a whole and carry nearly the
  twins' effect (exploratory, post hoc comparison, section 6.3).
- **Base-level confound in HL** (section 5.2). It is disclosed by design and points in the direction observed.
- **The margin-label and no-support runs fail the competence rule by construction** (section 4). The margin-label
  carry-over ratio, the input to the "margin preference" row of the account, is therefore read on runs that register
  retries by only about 1.3 nats.
- **Coupled scratch runs failed the KL criterion in 13 of 32 seeds.** H4 is gated only on the uncoupled scratch runs, as
  the design states; it is about the same in the seeds whose coupled scratch run passed (section 6.4).
- **Noise level.** The planted confusion rates apply at noise level 1. H2's observed spread (0.234) is below the planted
  value at that level, which supports using them for noise but does not calibrate the goal-line noise in full, and does
  not address the structural difference above.

## 9. Issues for review

None of these changes a reading. The frozen readings above stand as printed.

1. **Wording of the HU branch.** `wf/research/pbst/analysis.py` lines 415-416 (and design 6.1, the table row "no
   difference / removed") label a carry-over interval below 0.25 as "no spread on unregistered items either". Here the
   interval is 0.039 to 0.248: it excludes zero, ends 0.002 below the cut, and its upper end is an unadjusted one-sided
   bound while HU's Holm-adjusted test does not reject 0.25. The code matches the design. The label overstates what
   "removed" (below a quarter) means, and should be quoted with its interval wherever it is cited.
2. **Wording of the HL equivalence label.** `analysis.py` lines 428-429 (design 6.2) map "no difference" to "spreads as
   much as the privileged association". Here HL is significantly negative (Holm-adjusted p of 0.0000046) and
   larger in size than the bias bound at its point estimate. The design anticipated this case (5.1: "at more seeds into a
   difference smaller than the margin"), and the code matches it. "Spreads within the margin of the privileged
   association" would describe the result more exactly.
3. **The account row rests on a different cell.** `analysis.py` lines 458-461 (design 6.3) take the "early rule, later
   corrected" label from H4, which is measured in the scratch cell. The rows before it are measured in the stage-2
   cells. The code matches the design. The label describes the scratch learner's trajectory only.
4. **The account's registered-stratum class uses the uncoupled comparator.** `analysis.py` line 441 uses
   `registered_full`, which is coupled against uncoupled, not the replay. Design 6.3 does not name the comparator. Both
   classes are "removed" here, so the row is not affected.
5. **The pooled estimands mix kinds of settled take.** The design reads H2 and HU on strata pooled over items, and has a
   pooled "effect reversed" reading for H2, but no reading per kind. Section 6.1 shows that the kind effects differ in
   sign. A later design asking the same question would need kind-level estimands and planted learners whose kind effects
   can differ in sign.
6. **Small code-design divergences that do not affect any reading here** (review m10). Design 6.3's first row reads low
   registration "with full carry-over" as "coarse state" or "residual misreading", while `analysis.py` line 446 also
   reads "residual misreading" for the partial class; registration is 3.56 nats here, so the row does not apply. Design
   section 5 defines the probability-scale effect with each kind weighted equally, while `registered()` (`analysis.py`
   lines 165-167) averages over items; this affects only the descriptive `dp_set` and `dp_twin` of the strata, not H1,
   H3 or H4.
7. **Episode count in the design** (review m11). Design sections 3 and 4 say 20,000 stage-2 episodes; sections 9.1, 10
   and the run list say 80,000, which is what was run, for the stage-2 and the scratch runs alike. To be corrected in the
   next design revision.

## 10. Files

- `notes/research/PB_ST_analysis/PB_ST_read.json`: the full analysis output (all seeds and competent seeds, per-run
  competence, per-seed values).
- `notes/research/PB_ST_analysis/read.log`: the readings and gates as printed.
- `notes/research/PB_ST_analysis/SHA256SUMS`: SHA-256 of the two files above, recomputed over these copies.
- `notes/research/PB_ST_analysis/exploratory/`: the post hoc analyses of section 6 (`pbst_exploratory.py`,
  `PB_ST_exploratory.json`, `exploratory.log`, `SHA256SUMS`). Command, from the repository root:
  `python notes/research/PB_ST_analysis/exploratory/pbst_exploratory.py <archived PB_ST> notes/research/PB_ST_analysis/exploratory/PB_ST_exploratory.json`.
- Archive copy: `research_2026-12/PB_ST/analysis_read/` in the run archive, beside the verified run outputs
  (`research_2026-12/PB_ST/`).
- Design `notes/research/PB_ST_design.md`, run record `notes/research/PB_ST_runs.md`, analysis code
  `wf/research/pbst/analysis.py`, entry `scripts/research/PBST_main.py`, all at tag `research-PB-ST-frozen-2026-12-22`.
