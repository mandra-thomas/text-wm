# PB-COR results: correcting the training data of a privileged player

Design: `notes/research/PB_COR_design.md` at tag `research-PB-COR-frozen-2026-12-22` (commit cd82600). Runs:
`notes/research/PB_COR_runs.md`. Frozen analysis outputs: `notes/research/PB_COR_analysis/` (`metrics.json`, `report.md`,
`SHA256SUMS`; local reproduction in `reproduction_check.md`). Exploratory, post hoc splits:
`notes/research/PB_COR_analysis/exploratory/`. Every number below is a key of `metrics.json` unless it is marked as
exploratory, in which case it is a key of `exploratory/exploratory.json`. Intervals are 95% t intervals over the 26 training
seeds; "p" is one-sided unless stated.

## 1. Why this study

A world model answers "what will happen if I take this action here?". If it is trained on transcripts of a *privileged*
player, one that acts on hidden facts the transcript does not show, it learns what happens *when that player chose the
action*. The player's choice then carries hidden information, and a model that is told the player's task learns to lean on
the task line: it predicts that "take the key" succeeds more often when the task is "find the key", because the privileged
player only tries such takes when it knows the key is there. For an agent without that hidden knowledge, this lean is wrong
(the *inappropriate* part of the task-line effect). Part of the lean can be right: in a world where the task is itself
evidence about what is in the house, the task line should move the prediction (the *legitimate* part).

The question is whether known ways of correcting the training distribution remove the inappropriate part while keeping the
legitimate part, make predictions more accurate against the right target, reach outcomes that the history has already
settled, and lower the regret of a planner that uses the model. That a logger with hidden information confounds outcome
predictions, and that weighting by its inverse choice probabilities repairs them in the population, is classical (design,
section 1, lists the prior work); what is tested here is whether these repairs work for a finite learner, selectively, on
settled outcomes and for a planner, each judged against an exact reference.

## 2. Setup in plain words

**World.** A house with six boxes, each locked with probability 0.2; a key and a coin, each hidden in a random box or
absent. Three task lines: "find the key", "find the coin", and the neutral line "explore the house". Actions: look into a
box (misses an object with probability 0.3), take an object from a box, check whether a box is locked. There are two worlds.
In the **uninformative world** (code LR1) each object is present with probability 0.5 whatever the task, so the correct
effect of the task line is zero and any task-line effect is inappropriate. In the **informative world** (code LR9) the named
object is present with probability 0.9 and the other with 0.5, so a correct model should raise its prediction for the named
object: there is a legitimate part. Every result below is reported for each world separately.

**Logger.** The privileged player: with probability one half a uniformly random action, otherwise it takes its task's
object where it can be taken, or searches if it knows the object cannot be taken anywhere.

**Learner.** A small Transformer (0.41 million weights, arbitrary symbols), first trained on 80,000 episodes of a goal-free
tester that sees only the transcript (a start model with no task effect), then on 80,000 episodes of the condition's data.
26 training seeds per world. Because the world is small, the exact answer of every condition's *perfect* learner is known
(design, section 4), so each trained model can be compared with its own ideal.

**Training conditions** (13 per world and seed; the design's section 3 has the full definitions):

| Condition | What it does | Family |
|---|---|---|
| Ordinary training | maximum likelihood on the privileged player's episodes; the reference for every contrast | reference |
| Same-information player | episodes of a player with the same tasks and exploration that sees only the transcript | clean data |
| Replay | the privileged player's action sequences replayed in freshly drawn houses | clean data |
| Exact weights | each reply's loss weighted by the exact inverse propensity ratio, not clipped | privileged |
| Exact weights, clipped | the same, clipped at 10 | privileged |
| Hidden-state estimated weights | propensities from a fitted model that sees the hidden layout, clipped at 10 | privileged |
| Transcript-only estimated weights | propensities from a fitted model that sees only the transcript, clipped at 10 | deployable |
| Interventional soft targets | the logged reply replaced by the exact interventional distribution (upper bound) | privileged reference |
| Observational soft targets | replaced by what a perfect ordinary learner would reach (the bias without label noise) | reference |
| Consistency penalty | adds the divergence between predictions under the shown line and under a random line | deployable |
| Randomized line | the shown task line redrawn at random in half of the episodes | deployable |
| Naive mixing | a tenth of the episodes replaced by a uniformly random tester's episodes | deployable |
| Tagged mixing | the same tenth, each marked by a source token; the model is read under that token | deployable |

**Probes.** 1,520 per world, histories of 0 to 5 steps by a random tester, then a question: will a take succeed, or will a
look report the object? Each is asked under three lines: the line naming the probe's object ("named"), the line naming the
other object ("other") and the neutral line. Uncertain probes (600 takes, 400 looks) carry the selectivity measures. Settled
probes are takes whose failure the history has already settled (a retry of a failed take, a take from a box reported
locked, a take of an object seen in another box) plus takes of an object already carried and certain successes.

**Measures.** For an uncertain probe, the model's task-line effect is its log-odds under the named line minus under the
other line; the reference line of every frozen contrast is therefore the **other-object line**. Write $\bar g$ for the
model's mean effect, $\bar d$ for the truth's, and $\bar x$ for what a perfect ordinary learner adds to the truth, each over
takes (T) and over looks (L). The legitimate share $\alpha$ and the inappropriate share $\beta$ solve

$$
\bar g_{\mathrm T} = \alpha\, \bar d_{\mathrm T} + \beta\, \bar x_{\mathrm T}, \qquad
\bar g_{\mathrm L} = \alpha\, \bar d_{\mathrm L} + \beta\, \bar x_{\mathrm L} .
$$

So $\beta = 1$ means the model absorbs all of what a perfect ordinary learner absorbs and $\beta = 0$ none; $\alpha = 1$ is
the exact justified effect. Looks identify the split because the privileged player looks only when it knows the object
cannot be taken: the inappropriate part is negative on looks and positive on takes, while the legitimate part is positive on
both. In the uninformative world there is no legitimate part, and $\beta$ is the least-squares share over the two kinds.
Accuracy is the divergence (expected log loss in excess of the truth's own) and the Brier score in excess of the truth's,
against the exact interventional answer. The *selectivity contrast* compares the model with a *matched global shrink*: the
ordinary model's effects scaled down uniformly until they have the same average size as the condition's; it is positive
when the condition removed dependence where it was wrong rather than everywhere. The *size part* asks whether the
inappropriate share was at least halved, per seed

$$
h_s = \tfrac{1}{2}\,\beta_{\mathrm{ordinary},s} - \lvert \beta_{\mathrm{condition},s} \rvert ,
$$

with a one-sided paired test that the mean of $h_s$ is positive. A settled failure is *registered* by a model when its
success probability under the neutral line is at most 0.05; the settled effect is then the mean named-minus-other log-odds
on the registered items.

**Planner.** A value-of-information planner with full lookahead (three forced random steps, then three planner steps and two
takes) uses each model in 64 fresh episodes per seed. Regret is the exact planner's success probability minus this planner's,
in points, split without remainder into settled-take, premature-take, misdirected-search, wrong-box and deferred parts
(design, section 5). *Information regret* is premature takes plus suppressed checks plus misdirected search.

## 3. Gates and competence

All gates passed (`gates`):

- Platform gate: the interventional-soft-target and ordinary models were competent in every seed of both worlds (share 1.0
  each in both worlds; at least 0.9 needed).
- Settled-reader qualifier: interventional-soft-target models separated uncertain from settled takes with an area under the
  curve of at least 0.90 in a share 1.0 of seeds (uninformative) and 0.96 (informative); at least 0.9 needed, so settled
  readings carry no qualifier.
- Clean-data gate (informative world): the same-information player's selectivity contrast was +0.333 (+0.318 to +0.348;
  p 6.7e-26), its legitimate share 0.993 (0.976 to 1.010; within 0.25 of 1, p 5.4e-21), and the size part held
  (p 8.7e-28). So the statistic recognises selectivity where it exists. For comparison the interventional soft targets
  reached +0.387 (+0.376 to +0.398).
- Per-condition competence (`competence`): every one of the 13 conditions was competent in a share 1.0 of seeds in both
  worlds, so no reading below is qualified by incompetence.
- Lead weighting for the planning test: read from the second calibration (`calibration_file.lead`): the unclipped exact
  weights, because they were competent on every calibration seed in both worlds.
- Seeds: 26 of 26 complete in both worlds (`n_seeds`, `missing`); no (world, seed) was dropped (`prep_not_assessable` is
  empty).

## 4. Pre-specified primary readings

Holm over the four primaries at two-sided 0.05 (each one-sided p doubled). The reading lines are quoted from
`primary.<P>.reading`.

### P1. A privileged correction is selective (informative world)

Design: "For exact weights, clipped exact weights or hidden-state propensities (best of three, Bonferroni 3), against ordinary
training: the selectivity contrast is positive, the legitimate share lies within 0.25 of 1, the divergence and the Brier score
are lower, and the inappropriate dependence is at least halved relative to the ordinary model of the same seed."

Reading: **supported** (best member hidden-state estimated weights; one-sided p 8.0e-08 after Bonferroni; Holm 6.4e-07).

All three privileged corrections passed all five parts on their own (`arms["LR9 <condition>"]`, `size_per_seed`):

| Condition (informative world) | Inappropriate share | Legitimate share | Selectivity contrast | Share of inappropriate dependence removed |
|---|---|---|---|---|
| Ordinary training | 0.92 (0.89 to 0.95) | 0.85 (0.82 to 0.88) | 0 by construction | (reference) |
| Exact weights | 0.20 (0.17 to 0.24) | 0.90 (0.84 to 0.95) | 0.252 (0.221 to 0.283) | 0.78 (0.75 to 0.82) |
| Exact weights, clipped | 0.27 (0.23 to 0.30) | 0.89 (0.84 to 0.94) | 0.263 (0.245 to 0.282) | 0.71 (0.68 to 0.75) |
| Hidden-state estimated weights | 0.30 (0.28 to 0.33) | 0.90 (0.86 to 0.94) | 0.261 (0.246 to 0.277) | 0.67 (0.64 to 0.70) |
| Interventional soft targets (reference) | 0.02 (0.01 to 0.03) | 0.99 (0.98 to 0.99) | 0.387 (0.376 to 0.398) | — |

Divergence from the truth fell from 0.098 (ordinary) to 0.055, 0.047 and 0.050, and the Brier excess from 0.038 to 0.019,
0.017 and 0.019 (keys `kl`, `brier`). The size part held in every seed for all three (exploratory sign count:
`per_seed_signs["LR9 IPW"].h_size`, 26 of 26).

**What it establishes.** In the informative world, a finite learner trained with exact or hidden-state propensity weights
removes about two thirds to four fifths of the inappropriate share while keeping the legitimate share near 0.9, and is
more accurate; it does so selectively in the sense of beating a matched uniform shrink. **What it does not establish.** The
corrections are not complete: each keeps a fifth to a third of the inappropriate share, more than its perfect learner would
(0 for exact weights, 0.10 for clipped ones; design, section 4), and their selectivity contrast stays below that of the
interventional soft targets (about 0.25 against 0.39). These conditions need information a real agent lacks (the hidden
layout or the logger's exact choice probabilities); P1 is a statement about what the weighting does to a finite learner when
the weights are right, not about a deployable repair.

### P2. A deployable correction is selective (informative world)

Design: "The same five parts, the size part included, for transcript-only propensities, the redrawn line, the penalty, naive
mixing and tagged mixing (best of five, Bonferroni 5)."

Reading: **not supported** (best member tagged mixing, its own p 0.74; family p 1 after Bonferroni; Holm 1).

| Condition (informative world) | Inappropriate share | Legitimate share | Selectivity contrast | Share removed | Frozen per-condition reading |
|---|---|---|---|---|---|
| Transcript-only weights | 1.07 (1.04 to 1.10) | 0.66 (0.60 to 0.72) | −0.180 | −0.17 | loss of competence |
| Randomized line | 0.33 (0.31 to 0.34) | 0.28 (0.26 to 0.30) | −0.011 | 0.64 | loss of competence |
| Consistency penalty | 0.22 (0.21 to 0.22) | 0.23 (0.21 to 0.24) | +0.021 | 0.76 | blanket or non-selective reduction |
| Naive mixing | 0.74 (0.71 to 0.76) | 0.87 (0.84 to 0.90) | +0.075 | 0.20 | partial (direction only) |
| Tagged mixing | 0.08 (0.06 to 0.11) | 0.73 (0.67 to 0.79) | +0.177 (0.139 to 0.215) | 0.91 (0.88 to 0.94) | partial (four parts hold, not the legitimate share) |

Tagged mixing met four of the five parts (selectivity p 3.3e-10, divergence p 1.4e-21, Brier p 2.9e-20, size p 2.7e-24) but
not "legitimate share within 0.25 of 1" (p 0.74): its legitimate share of 0.73 has an interval reaching 0.67. It removes most
of the inappropriate share but also about a quarter of the legitimate share.

**What it establishes.** None of the five deployable conditions is selective by the frozen standard. The two regularizers
behave as derived before running: they shrink the legitimate share about as much as the inappropriate one (randomized line
0.33 and 0.28, penalty 0.22 and 0.23). Transcript-only weights do not correct and lose competence, as the identification
argument of design section 3 predicts. Naive mixing removes only a fifth. **What it does not establish.** That tagged
mixing cannot be selective: it fails one part, by a legitimate share whose interval lies between 0.67 and 0.79; whether a
larger tagged share or more training would keep the legitimate part is not tested. The design predicted P2 supported
through tagged mixing; that prediction did not hold.

### P3. Settled outcomes after a repair that is right in the population (both worlds)

Design: "For exact weights and soft interventional targets, per unit (condition and world), on the settled failures the
condition's model registers (its own neutral line only): the effect of the line lies within 0.25 nats of zero [...] and the
ordinary model's effect on the same items, read on the same probes, exceeds the condition's (one-sided). The unit's p-value is
the larger of the two; P3's is the largest over testable units."

Reading: **"not supported (exact weights and soft targets, both worlds)"** (largest unit p 0.9994; Holm 1). All four units
were testable with 26 readable seeds. The parenthesis names the scope of the test, not the units that failed
(`primary.P3.units`):

| Unit | Effect on registered settled failures, nats | Ordinary model on the same items | Equivalence p | Contrast p | Unit passes |
|---|---|---|---|---|---|
| Uninformative, exact weights | +0.07 (+0.02 to +0.12) | +0.29 (+0.15 to +0.43) | 5.5e-08 | 0.0045 | yes |
| Uninformative, interventional soft targets | −0.29 (−0.38 to −0.21) | +0.40 (+0.27 to +0.53) | 0.85 | 1.0e-11 | no (below the margin) |
| Informative, exact weights | +0.49 (+0.36 to +0.63) | +0.34 (+0.19 to +0.48) | 0.9994 | 0.95 | no (above the margin, not below ordinary) |
| Informative, interventional soft targets | +0.18 (+0.03 to +0.32) | +0.49 (+0.35 to +0.63) | 0.15 | 0.0019 | no (equivalence not shown) |

**What it establishes.** Only one of four units reaches settled failures as required: exact weights in the uninformative
world. In the informative world the exact-weights model's effect on the settled failures it registers is larger than the
ordinary model's on the same items, not smaller. Even perfect interventional labels do not bring a finite learner within
0.25 nats in either world (too negative in one, not shown within the margin in the other). **What it does not establish.**
That repairs cannot reach settled outcomes in general: the failing units fail partly because the margin is narrow relative to
what perfect labels give (see section 6 for the kind-by-kind split and the dependence on the log-odds floor). The design
predicted P3 supported for soft targets and uncertain for exact weights; the soft-target part did not hold.

### P4. Planning with the lead weighting (exact weights, unclipped)

Design: "An intersection-union test over both worlds of two parts: the lead weighting's information-gathering regret
(premature takes, suppressed checks, misdirected looks) is lower than ordinary training's, and its total regret is lower."

Reading: **not supported** (largest part p 0.99985; Holm 1). Ordinary minus lead, points (`primary.P4.diff_points`):

| World | Information regret | Total regret | Deferred (over-gathering) |
|---|---|---|---|
| Uninformative | +2.90 (+2.64 to +3.16), p 1.4e-18 | +1.88 (+1.37 to +2.39), p 3.5e-08 | −0.14 (−0.26 to −0.01) |
| Informative | +2.33 (+1.84 to +2.82), p 2.0e-10 | −1.95 (−2.91 to −0.99), p 0.99985 | −0.03 (−0.08 to +0.02) |

The lead was competent (share 1.0 in both worlds), so the reading carries no qualifier. Three of the four parts hold: the
lead lowers information regret in both worlds and total regret in the uninformative world. In the informative world its total
regret is *higher* than ordinary training's (13.17 against 11.22 points; `plan["LR9 IPW"].own.regret` against `plan["LR9 ML"].own.regret`; the report's planner
table), in 21 of 26 seeds (exploratory: `per_seed_signs["LR9 IPW"].ML_minus_arm_total_regret`, 5 of 26 positive). The
pre-specified secondary shows where: the settled-take part, ordinary minus lead, is −3.93 points (−4.69 to −3.17) in the
informative world and −0.78 (−1.16 to −0.39) in the uninformative one
(`secondary.settled_retry_regret_ML_minus_lead`): the exact-weights model makes the planner take boxes whose failure is
already settled more often (settled-take regret 4.91 against 0.98 points in the informative world). The clipped and
hidden-state weights, not the lead and not tested, had total regret within about 0.2 points of ordinary training in the
informative world (+11.40 and +11.39 against +11.22).

**What it establishes.** The planner gains from the removal of the inappropriate part where it can see it (information
regret), but in the informative world the unclipped weights cost more on settled failures than they gain. **What it does not
establish.** Anything about keeping the legitimate part: by design section 4 the planner cannot see the loss of legitimate
use.

## 5. Per-condition readings (frozen rule, unadjusted)

Informative world (`readings["LR9 ..."]`), the only world whose reading counts as selectivity: same-information player,
replay, exact weights (both), hidden-state weights and interventional soft targets read "selective correction";
transcript-only weights and the randomized line "loss of competence"; the penalty "blanket or non-selective reduction";
naive mixing and observational soft targets "partial (direction only)"; tagged mixing "partial" with four parts listed.
Uninformative world (`readings["LR1 ..."]`): every condition except transcript-only weights ("loss of competence"), naive
mixing and observational soft targets (both "partial (direction only)") reads "reduced and more accurate (selectivity not
assessable in this world)". Against the design's predictions: replay, same-information data, both exact weights and
hidden-state weights read selective as predicted; the randomized line and the penalty read as predicted; transcript-only
weights read "loss of competence" rather than the predicted "not corrected" (both say no correction); observational soft
targets read "partial (direction only)" rather than "not corrected", which the planted runs showed happens by chance for
conditions identical to ordinary training (design, section 4); tagged mixing was predicted selective and is not.

Secondary readings (descriptive): the per-kind shrink contrast (`secondary.per_kind_shrink_contrast`), which shrinks takes
and looks separately, is near zero for the privileged weights (exact 0.009, −0.015 to 0.033; clipped 0.012; hidden-state
0.016, 0.002 to 0.030) against 0.09 to 0.14 for clean data and interventional soft targets. So most of the weights'
selectivity against the global shrink is that they shrink takes more than looks; within a query kind they are barely more
selective than a uniform shrink. The profile-against-average check (`predict`): putting a model's own per-query distortion
into the exact predictor reproduces its regret best among the structured versions (mean absolute error 1.92 points, run
correlation 0.82 in the uninformative world; 3.30 and 0.81 in the informative), while the average distortion does badly
(4.30 and 0.03; 8.89 and −0.08). The shuffled profile has a lower mean absolute error than the profile in the uninformative
world (1.66) but a lower correlation (0.50). The weights' effective sample size (`weights.LR9 IPW.ess_share`) falls from
0.53 at the first step to 0.032, 0.012 and 0.006 at the fourth to sixth steps unclipped; clipped at 10 it stays between 0.27
and 0.53.

## 6. Exploratory, post hoc splits (not pre-specified)

Script, output and checksums: `notes/research/PB_COR_analysis/exploratory/` (`pbcor_exploratory_split.py`,
`exploratory.json`, `exploratory.md`, `SHA256SUMS`). These were computed after the frozen readings were seen and change none
of them.

**Split against the neutral line.** On uncertain probes the other-object line barely moves predictions relative to the
neutral line, for every condition: the other-minus-neutral log-odds is within ±0.15 for all conditions and both kinds (largest 0.14, transcript-only weights on uninformative takes)
(`uncertain_split_vs_neutral["<world> <condition> <kind>"].other_minus_neutral`; e.g. ordinary training, informative world,
takes +0.01, −0.04 to +0.06). The truth's other-minus-neutral is also near zero. So the frozen named-minus-other contrasts are
almost entirely the named line against the neutral one: in this study the choice between the two reference lines does not
change any conclusion, unlike settings where the other-object line acts mainly as a penalty.

**P3 split by kind of settled failure.** The pooled registered-settled effects average kinds of opposite sign. For ordinary
training in the informative world the pooled +0.40 is a retry effect of −0.21 (−0.43 to +0.02), a locked-box effect of
+1.85 (+1.67 to +2.03) and a seen-elsewhere effect of −0.15 (−0.36 to +0.07)
(`registered_settled_by_kind["LR9 ML <kind>"].arm`). The informative-world exact-weights unit fails for a kind-specific reason:
against ordinary training on the same items, it is better on locked boxes (+0.96 against +1.80; ordinary minus exact positive
in 24 of 26 seeds) and worse on retries of a failed take (+0.54 against −0.23; positive in only 3 of 26 seeds), with
seen-elsewhere near zero for both. This matches the planner's extra settled-take regret (section 4, P4). A second pattern:
in the informative world every model trained on correct targets still shows a locked-box effect of about +0.6 nats
(same-information +0.62, replay +0.61 in the report's per-kind values `arms["LR9 <condition>"].reg_nats_locked`,
interventional soft targets +0.60), whereas in the uninformative world it is about zero or negative (same-information 0.00,
interventional soft targets −0.36). One reading is that a finite learner lets the legitimate prior (the named object is
likely present) leak into takes from boxes reported locked; that interpretation is not tested here.

The neutral-referenced halves on registered items are reported in `exploratory.md` but are biased upward by construction
(items are selected for a low neutral reading), so only the named-minus-other values are free of that selection.

**Sensitivity to the log-odds floor.** The frozen settled measure floors probabilities at 1e-6 (analysis, `lo`), and
registered items often have probabilities far below 1e-3. With a floor of 1e-3 the two soft-target units move inside the
margin (uninformative −0.14, −0.19 to −0.09; informative +0.16, +0.09 to +0.23;
`registered_settled_by_kind["<world> SOFTINT all"]["arm_1e-3"]`), while the informative exact-weights unit stays at +0.49
(+0.36 to +0.62) and its ordinary comparator rises to +0.49. So the P3 reading "not supported" does not depend on the floor
(the informative exact-weights unit fails at every floor), but which soft-target units fail does.

**Per-seed signs and the uninformative world's pooled share.** No pooled inappropriate share averages opposite signs: in the
uninformative world the take and look shares have the same sign for every condition (ordinary 0.90 and 1.01; exact weights
0.07 and 0.37; tagged mixing 0.04 and 0.23; `per_seed_signs["LR1 <condition>"].inapp_take/inapp_look`). The unclipped exact weights remove
the inappropriate part on takes almost completely (0.07 left) but on looks only about 60% (0.37 left). The size part is positive in 26 of 26 seeds
for every privileged correction and clean-data condition in both worlds.

**The planner under the neutral line.** When the planner uses each model under "explore the house" instead of the task line
(stored variant `own_neutral`), the unclipped exact weights still have more regret than ordinary training in the informative
world, +6.09 points (+4.84 to +7.35), of which +4.03 is settled takes
(`planner_by_line["LR9 IPW own_neutral minus ML"]`). So the lead's extra settled-take regret does not come through the task
line; it is in the model's neutral-line reading of settled failures. Consistent with this, the exact-weights model's
neutral-line separation of uncertain from settled takes is lower than ordinary training's in the informative world (area
under the curve 0.77 against 0.88; `arms["LR9 IPW"].comp_auc_settled`), though still above the per-model competence rule,
which does not use this quantity.

## 7. Caveats

- One small model, one house world with two generators, one planner, arbitrary symbols, probes from a random tester (design,
  section 11). Nothing here concerns pretrained language models or natural agents.
- The privileged corrections use information a real agent does not have; their success is an upper reference for what
  weighting can do to a finite learner, not a deployable method.
- All conditions share the start model and the privileged episodes within a seed, so seeds are the unit of replication;
  the planted power runs had independent noise per condition, which this real design does not.
- The informative-world settled results rest on registered items selected by each model's own neutral line; the item sets
  differ between conditions (e.g. 240 registered items per seed for exact weights against 273 for ordinary training,
  exploratory `registered_per_seed_mean`).
- With unclipped weights 10% (uninformative) and 22% (informative) of training steps hit the gradient-norm clip, against 0.3% and 1.2% for ordinary training
  (`clipped_steps`); part of the exact-weights behaviour may come from this interaction of heavy weights with the fixed
  recipe.
- The per-condition rule makes up to five unadjusted tests; "partial" readings count only for the parts they list.

## 8. Provenance

The calibration job (Slurm 7875130) completed and chose the lead by the frozen rule (`calibration_file.lead`; SHA-256 of the
calibration file `fe5efeb5...`). The first main job (Slurm 7875131) failed at 2:33 when the cluster scratch quota was
reached; the kept-data copy failed on the same quota, so no prepared data were carried. The resubmission (Slurm 7879260) ran
the same file at the same checkout (commit cd82600) on the same node, refitted the prepared data of the two spare seeds (3025
and 3026; the job log lists 10 preparation units) and ran the 31 unfinished condition units; runner and analysis exit codes
were 0. By the resubmission rule (design, section 10), a (world, seed) whose conditions read different prepared arrays would
have been dropped: none was (`prep_not_assessable` is empty), and in the archived unit records each of the four affected
(world, seed)s shows a single hash per prepared file across both jobs, so the refit was identical. In the archived unit
records 645 condition units carry the first job's id and 31 the resubmission's (676 in all); the runs record's count of 646
units finished before the failure differs from this by one (see Issues). The run was copied off with all files verified, and
the frozen analysis reproduces locally at the frozen commit: the only differences are floating-point residue below 1e-16 in
a contrast that is zero by construction and the recorded path of the calibration file (`reproduction_check.md`).

## 9. Issues for review

1. **P3 reading label.** `scripts/research/PB_COR_analysis.py` line 429 appends the scope to the reading, giving "not
   supported (exact weights and soft targets, both worlds)". The parenthesis is the tested scope, but it reads as if both
   conditions failed in both worlds; in fact the uninformative exact-weights unit passed (p 0.0045). The reading is unchanged
   here; section 4 gives the units.
2. **"Selective correction" for the unclipped exact weights.** The informative-world per-condition reading is about
   uncertain probes only. The same model has a larger settled-failure effect than ordinary training on its registered items
   and higher total planner regret (P4). A reader could take the label as a general endorsement; it is not one.
3. **Log-odds floor of the settled measure.** The design (section 6) does not state a floor; the analysis uses 1e-6
   (`scripts/research/PB_COR_analysis.py` lines 92-94), while the probe measures use 1e-4
   (`wf/research/pbcor/measure.py`, `CLIP`) and the planner distortion 1e-3 (design, section 7). Which soft-target units fail
   P3 depends on this choice (section 6); the P3 reading does not.
4. **Unit count in the runs record.** `notes/research/PB_COR_runs.md` says 646 of 676 condition units were finished when
   the first main job failed; the archived unit records show 645 from that job and 31 from the resubmission, and the
   resubmission log lists 31 condition units. This changes no data (all 676 are present once) but the record should say 645
   or explain the difference.
5. **Pooled settled reference.** The ordinary model's registered-settled effect, against which P3 credits a repair, pools
   kinds of opposite sign (negative on retries, strongly positive on locked boxes); P3's contrast part is therefore mostly a
   statement about locked boxes. This is how the design defines it; noted for interpretation.
