# PB-COR results: correcting the training data of a privileged player

Design: `notes/research/PB_COR_design.md` at tag `research-PB-COR-frozen-2026-12-22` (commit cd82600). Runs:
`notes/research/PB_COR_runs.md`. Frozen analysis outputs: `notes/research/PB_COR_analysis/` (`metrics.json`, `report.md`,
`SHA256SUMS`; local reproduction in `reproduction_check.md`). Exploratory, post hoc splits:
`notes/research/PB_COR_analysis/exploratory/`. Every number below is a key of `metrics.json` unless it is marked as
exploratory, in which case it is a key of `exploratory/exploratory.json`. Intervals are 95% t intervals over the 26 training
seeds; "p" is one-sided unless stated. Revised 2026-12-22 in answer to the independent review
(`review_PB_COR_results_2026-12-22.md`; response in `review_PB_COR_results_2026-12-22_response.md`); numbers added in the
revision are post hoc keys under `exploratory.json["posthoc_review_2026-12-22"]` and are marked "post hoc".

## Summary

**What the study shows.** A small model (0.41 million weights) trained on transcripts of a player that acts on hidden facts
learns to lean on the task line where it should not. In the world where the task is partly evidence (the informative world),
weighting the training loss by the player's exact choice probabilities, or by probabilities estimated with the hidden layout,
removes two thirds to four fifths of that inappropriate lean, keeps the justified part near 0.9 of its exact size, makes
predictions more accurate over the three lines together (under the neutral line alone they are less accurate: divergence
0.060, 0.050 and 0.052 against 0.032; post hoc), and passes the frozen selectivity test (P1: "supported"). "Selective" has a specific meaning here.
The weights beat a matched uniform shrink of the ordinary model because they redistribute the lean between the two kinds of
question the way models trained on correct targets do: they cut it on take questions and enlarge it on look questions
(post hoc). Against the design's
own within-kind rival, which shrinks takes and looks separately, they are barely better than the ordinary model scaled down
(contrast 0.009 to 0.016, against 0.09 to 0.14 for models trained on clean data). So the weights get the split between the
kinds of question right, not the finer pattern within a kind. Every condition that passes P1 needs information a real agent
does not have.

**What it does not show.** No correction usable without hidden information is selective (P2: "not supported"); the closest,
tagged mixing, removes most of the inappropriate lean but loses part of the justified one. Neither exact weights nor perfect
interventional labels bring outcomes that the history has already settled to within 0.25 nats in three of four
(world, condition) units (P3: "not supported"), and the one passing unit is below ordinary training on locked boxes only (post hoc).
With the unclipped exact weights a planner gathers information better in both worlds but has higher total regret in the
informative world (P4: "not supported"). Nothing here concerns language models or real agents.

**Exploratory findings (post hoc; none changes a frozen reading).** (1) The unclipped exact weights read settled outcomes
worse than ordinary training under the neutral line (area under the curve 0.77 against 0.88; the design's standard for a
competent settled reader is 0.90), and the planner's extra settled-take regret is present when it uses the neutral line, that
is, without the task line. (2) Transcript-only weights made the model worse than ordinary training on every probe measure,
which the identification argument did not predict. (3) Observational soft targets, which remove none of the inappropriate
lean, pass four of the five P1 parts through better accuracy and a property of the selectivity statistic, so the size part
is what separates a correction from no correction. (4) In this study the other-object reference line barely moves
predictions, so contrasts against it are, in effect, contrasts against the neutral line.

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
when the condition removed dependence where it was wrong rather than everywhere. It can also be positive when the matched
rival is an enlargement of the ordinary model rather than a shrink (section 5). The *size part* asks whether the
inappropriate share was at least halved, per seed

$$
h_s = \tfrac{1}{2}\,\beta_{\mathrm{ordinary},s} - \lvert \beta_{\mathrm{condition},s} \rvert ,
$$

with a one-sided paired test that the mean of $h_s$ is positive. A settled failure is *registered* by a model when its
success probability under the neutral line is at most 0.05; the settled effect is then the mean named-minus-other log-odds
on the registered items.

**Planner.** A value-of-information planner with full lookahead (three forced random steps, then three planner steps and two
takes) uses each model in 64 fresh episodes per seed. Regret is the exact planner's success probability minus this planner's,
in points, split without remainder into five parts (design, section 5; `plan.py`): settled takes (taking from a box whose
failure is already settled), premature takes, wrong box, deferred (over-gathering) and wrong information; wrong information
is itself the sum of suppressed checks and misdirected search. *Information regret* is premature takes plus wrong
information, that is, premature takes plus suppressed checks plus misdirected search.

**Tests and reading labels.** Each *part* is a one-sided paired $t$ test over seeds at 0.05, unadjusted. A primary's p-value
is the largest of its parts' p-values (an intersection-union test), multiplied by the family size where a family is read by
its best member (Bonferroni), and then Holm-adjusted over the four primaries. Every condition also gets one frozen
*per-condition reading* by a fixed rule (design, section 9). Three of its labels need a definition, because their words
suggest more than they mean:

- *selective correction* (informative world): the four P1 parts other than size hold and the inappropriate share is at least
  halved, all at unadjusted 0.05, on uncertain probes only.
- *partial (direction only)*: in the informative world, the four other parts hold but the size part does not; in the
  uninformative world, both accuracy measures improve but the size part does not. It does not mean that any dependence was
  removed.
- *loss of competence*: the condition's divergence from the truth under the neutral line is significantly worse than ordinary
  training's, and it does not improve both accuracy measures. This label is a comparison with ordinary training.

The label "loss of competence" is a different rule from the *per-model competence rule* of section 3, which asks, per seed and
under the neutral line, whether the model's divergence on uncertain takes is at most half that of a constant base-rate
predictor and whether it ranks likely takes above unlikely ones (area under the curve at least 0.9), and calls a condition
competent if this holds in at least 75% of seeds. A condition can meet the per-model rule in every seed and still read "loss of
competence".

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
- Per-model competence rule (`competence`; defined in section 2): every one of the 13 conditions met it in a share 1.0 of
  seeds in both worlds, so no reading below carries the design's incompetence qualifier. This is not the per-condition label
  "loss of competence", which two conditions receive in section 4.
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
0.017 and 0.019 (keys `kl`, `brier`). The size part, a test over seeds, held for all three; its per-seed quantity $h_s$ was
positive in 26 of 26 seeds for each (exploratory sign counts `per_seed_signs["LR9 IPW"]`, `["LR9 IPWC"]`, `["LR9 IPWH"]`,
key `h_size`).

**What it establishes.** In the informative world, a finite learner trained with exact or hidden-state propensity weights
removes about two thirds to four fifths of the inappropriate share while keeping the legitimate share near 0.9, and is
more accurate over the three lines together (less accurate under the neutral line alone; post hoc, section 6). It is selective in the frozen sense: it beats a *matched global shrink*, which scales all of ordinary
training's effects by one factor.

What "selective" means here is narrower than the word suggests. The design added a second, descriptive rival to ask whether a
condition is selective *within* a query kind rather than merely shrinking takes more than looks: ordinary training's effects
shrunk by one factor for takes and another for looks (`secondary.per_kind_shrink_contrast`). Against it the three weightings
are barely better than the shrunk ordinary model: exact weights 0.009 (−0.015 to 0.033; post hoc one-sided p 0.23), clipped
exact weights 0.012 (−0.005 to 0.028; p 0.078), hidden-state weights 0.016 (0.002 to 0.030; p 0.014), against 0.09 to 0.14
for the clean-data conditions and the interventional soft targets. Post hoc paired differences put each weighting about 0.08
below the same-information player (intervals below zero; at most 1 of 26 seeds above it) and about 0.04 below observational
soft targets (intervals below zero), a condition that removes no inappropriate dependence and whose within-kind value is
itself raised by an enlarging rival (its take factor is 1.04; section 5); they are not
distinguishable from the consistency penalty. The matched factors show what the weights do instead (post hoc, section 6):
they scale ordinary training's take effects by about 0.4 and its look effects by about 1.3, as the clean-data models do
(about 0.26 and 1.46). So "selective" here means that the weights move dependence from takes to looks as models trained on
correct targets do; it does not mean that they correct the pattern across history lengths or located objects within a kind. The scope is
the informative world only (in the uninformative world selectivity is not assessable by design), one learner, one world
family, and weights that need the hidden layout or the logger's exact choice probabilities.

**What it does not establish.** The corrections are not complete: each keeps a fifth to a third of the inappropriate share, more than its perfect learner would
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
| Tagged mixing | 0.08 (0.06 to 0.11) | 0.73 (0.67 to 0.79) | +0.177 (0.139 to 0.215) | 0.91 (0.88 to 0.94) | partial (quoted in full below) |

The frozen reading of tagged mixing (`readings["LR9 MIXTAG"]`) is "partial: more selective than the matched global shrink;
divergence from the interventional target lower than ML's; Brier score lower than ML's; inappropriate dependence at least
halved against the same seed's ML [at 0.05/5: more selective than the matched global shrink; divergence from the
interventional target lower than ML's; Brier score lower than ML's; inappropriate dependence at least halved against the same
seed's ML]". The bracket says that all four parts also hold at 0.05 divided by 5, the strength the design asks of a "partial"
reading. They hold with selectivity p 3.3e-10, divergence p 1.4e-21, Brier p 2.9e-20 and size p 2.7e-24; the fifth part,
"legitimate share within 0.25 of 1", fails (p 0.74): the legitimate share of 0.73 has an interval reaching 0.67. Tagged
mixing removes most of the inappropriate share (0.91 of it), but its legitimate share is 0.27 below the exact value of 1 and
0.12 (0.06 to 0.18; post hoc) below ordinary training's 0.85, about 14% of ordinary training's value.

Two of the deployable conditions read "loss of competence" (defined in section 2). For the randomized line this label does not
mean that its predictions are less accurate overall: its divergence equals ordinary training's (0.098 against 0.098; post hoc
p 0.48 for lower) and its Brier score is lower (p 0.013), but its divergence under the neutral line alone is worse (0.069
against 0.032, p 1.2e-19), and it does not improve both accuracy measures, so the rule assigns the label.

**What it establishes.** None of the five deployable conditions is selective by the frozen standard. The two regularizers
shrink both shares by similar fractions (point estimates; no test compares the two reductions): the randomized line keeps 35%
of ordinary training's inappropriate share and 33% of its legitimate share, the penalty 24% and 26% (post hoc,
`parts[...].kept_fraction_*`). Their inappropriate shares lie slightly below the values derived for their perfect learners before
running, by about 0.02, and both intervals exclude the derived values (randomized line 0.326, 0.310 to 0.341, against 0.345;
penalty 0.217, 0.210 to 0.223, against 0.232; design, section 4), but their legitimate shares are below the derived values (0.28,
interval 0.26 to 0.30, against 0.390; 0.23, interval 0.21 to 0.24, against 0.277), so the finite learners lose more of the
justified effect than their perfect learners would. Naive mixing removes only a fifth.

Transcript-only weights did not behave as the identification argument of design section 3 predicted. That argument predicts
that a perfect learner keeps all of the confounding (an inappropriate share near ordinary training's) and that a finite learner
may improve a little on rarely logged situations. Instead the model got worse than ordinary training on every probe measure. The planner measures do not
all follow: its information regret is 9.03 against 9.09 points (informative world) and 4.62 against 4.66 (uninformative),
and its premature-take regret is 2.04 against 2.38 (informative; `plan["<world> IPWT"].own` in `metrics.json`). In the
informative world its inappropriate share rose to 1.07 (1.04 to 1.10) against 0.92 (difference +0.15, +0.11 to +0.18, post
hoc; share removed −0.17; the size quantity negative in 26 of 26 seeds), its legitimate share fell to 0.66 (0.60 to 0.72)
against 0.85, its divergence rose to 0.114 against 0.098, its selectivity contrast is −0.180, and its effect on registered
settled failures is 1.82 nats against 0.40 for ordinary training (locked boxes 3.11). The uninformative world shows the same
direction (inappropriate share 1.06 against 0.92, difference +0.13, +0.11 to +0.16; divergence 0.119 against 0.096). Why it
got worse is not tested. One hypothesis is an interaction of its heavy weights with the fixed training recipe: 22% of its
training steps hit the gradient-norm clip (21.5% uninformative, 22.4% informative; `clipped_steps`), as many as for the
unclipped exact weights.

**What it does not establish.** That tagged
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

**What it establishes.** One of four units passes: exact weights in the uninformative world. Its pass has a narrow scope.
Split by kind of settled failure (post hoc, the frozen tests applied to each kind; `P3_parts_by_kind`), its effect lies within
0.25 nats of zero on every kind (retries of a failed take +0.05, boxes reported locked +0.12, objects seen elsewhere +0.06;
equivalence p at most 4.3e-04), but it is below the ordinary model's effect on the same items only on locked boxes (ordinary
minus exact +1.16, +0.96 to +1.36, 25 of 26 seeds positive; contrast p 4e-12). On retries the signed difference goes the other
way (−0.24, −0.46 to −0.03; 16 of 26 seeds negative; contrast p 0.99), although neither retry effect is distinguishable from
zero on its own (ordinary −0.19, −0.39 to +0.01; exact weights +0.05, −0.003 to +0.11), only their
difference is; on objects seen elsewhere the contrast is not shown (+0.07, −0.13 to +0.26; p 0.24). The unit's pooled contrast passes because the locked-box difference outweighs the
retry difference. So the passing unit says: within 0.25 nats of zero on every kind, and below ordinary training on locked
boxes only.

In the informative world the exact-weights model's effect on the settled failures it registers is not shown to be smaller
than the ordinary model's on the same items (ordinary minus exact −0.16, −0.35 to +0.03; 11 of 26 seeds positive; contrast
p 0.95); the point estimate is larger (+0.49 against +0.34), but the interval does not establish that direction. By kind
(post hoc), it is smaller than the ordinary model's on locked boxes (+0.96 against +1.80; ordinary minus exact +0.84, +0.60
to +1.09) and larger on retries (+0.54 against −0.23; ordinary minus exact −0.77, −1.03 to −0.51); unlike the uninformative
world, its retry effect itself lies outside the margin (+0.35 to +0.72). In both worlds, then, the exact-weights model is
below ordinary training on locked boxes and above it, in signed terms, on retries; only in the informative world is its retry
effect large. Even perfect interventional labels do not bring a finite learner within 0.25 nats in either world (too negative
in one, not shown within the margin in the other). **What it does not establish.** That repairs cannot reach settled outcomes
in general. Which soft-target units fail depends on the log-odds floor of the settled measure (section 6): at a floor of 1e-3
both soft-target effects lie inside the margin, while the informative exact-weights unit fails at every floor examined. The design
predicted P3 supported for soft targets and uncertain for exact weights; the soft-target part did not hold.

### P4. Planning with the lead weighting (exact weights, unclipped)

Design: "An intersection-union test over both worlds of two parts: the lead weighting's information-gathering regret
(premature takes, suppressed checks, misdirected looks) is lower than ordinary training's, and its total regret is lower."

Reading: **not supported** (largest part p 0.99985; Holm 1). Ordinary minus lead, points (`primary.P4.diff_points`):

| World | Information regret | Total regret | Deferred (over-gathering) |
|---|---|---|---|
| Uninformative | +2.90 (+2.64 to +3.16), p 1.4e-18 | +1.88 (+1.37 to +2.39), p 3.5e-08 | −0.14 (−0.26 to −0.01) |
| Informative | +2.33 (+1.84 to +2.82), p 2.0e-10 | −1.95 (−2.91 to −0.99), p 0.99985 | −0.03 (−0.08 to +0.02) |

The lead met the per-model competence rule (section 2) in every seed of both worlds, so by the design the reading carries no
qualifier. That rule does not check how well a model reads settled outcomes. Under the neutral line the lead separates
uncertain from settled takes with an area under the curve of 0.77 (0.76 to 0.78) in the informative world, below the 0.90 the
design uses as its standard for a competent settled reader (design, section 8; post hoc: no seed reached 0.90), against 0.88
(0.87 to 0.89) for ordinary training, which also falls short of 0.90 in 21 of 26 seeds, and 0.93 for interventional soft
targets (`arms["LR9 <condition>"].comp_auc_settled`). In the uninformative world the lead reaches 0.90 (0.89 to 0.90) against
0.93 for ordinary training. Three of the four parts hold: the
lead lowers information regret in both worlds and total regret in the uninformative world. In the informative world its total
regret is *higher* than ordinary training's (13.17 against 11.22 points; `plan["LR9 IPW"].own.regret` against `plan["LR9 ML"].own.regret`; the report's planner
table), in 21 of 26 seeds (exploratory: `per_seed_signs["LR9 IPW"].ML_minus_arm_total_regret`, 5 of 26 positive). The
pre-specified secondary shows where: the settled-take part, ordinary minus lead, is −3.93 points (−4.69 to −3.17) in the
informative world and −0.78 (−1.16 to −0.39) in the uninformative one
(`secondary.settled_retry_regret_ML_minus_lead`): the exact-weights model makes the planner take boxes whose failure is
already settled more often (settled-take regret 4.91 against 0.98 points in the informative world, 1.53 against 0.75 in the
uninformative one; `plan["<world> <condition>"].own.reg_settled`). The clipped and
hidden-state weights, not the lead and not tested, had total regret within about 0.2 points of ordinary training in the
informative world (+11.40 and +11.39 against +11.22).

**What it establishes.** With the lead weighting the planner's information regret is lower in both worlds and its total regret
is lower in the uninformative world; in the informative world the extra settled-take regret outweighs the gain, and total
regret is higher. Which property of the lead produces either change is not tested: the lead differs from ordinary training in
its removed inappropriate share, in its weaker neutral-line reading of settled outcomes (above), and in hitting the gradient
clip on 22% of training steps. That the information gain comes from the removed inappropriate share is a hypothesis. **What it does not
establish.** Anything about keeping the legitimate part: by design section 4 the planner cannot see the loss of legitimate
use.

## 5. Per-condition readings (frozen rule, unadjusted)

Informative world (`readings["LR9 ..."]`), the only world whose reading counts as selectivity: same-information player,
replay, exact weights (both), hidden-state weights and interventional soft targets read "selective correction";
transcript-only weights and the randomized line "loss of competence"; the penalty "blanket or non-selective reduction";
naive mixing and observational soft targets "partial (direction only)"; tagged mixing "partial" with four parts listed (quoted
in full under P2). The labels are defined in section 2.
Uninformative world (`readings["LR1 ..."]`): every condition except transcript-only weights ("loss of competence"), naive
mixing and observational soft targets (both "partial (direction only)") reads "reduced and more accurate (selectivity not
assessable in this world)". Against the design's predictions: replay, same-information data, both exact weights and
hidden-state weights read selective as predicted; the randomized line and the penalty read as predicted; transcript-only
weights read "loss of competence" rather than the predicted "not corrected" (both say no correction; section 4 describes how
it fell short of the derivation); tagged mixing was predicted selective and is not.

Observational soft targets read "partial (direction only)" in both worlds rather than the predicted "not corrected". This is
not a chance reading. Four of the five informative-world parts hold with small p-values (post hoc, the frozen `arm_parts`:
selectivity contrast p 0.0048, legitimate share within the margin p 2.6e-22, divergence p 1.7e-07, Brier p 1e-06), and the
planted false-reading rates (design, section 4) list "partial (direction only)" only for the uninformative world (1 to 6 of
100; in the informative world the planted false readings were "partial" and "loss of competence"). The planted runs gave this
condition ordinary training's exact answer plus independent noise, so they could not represent what happened: a finite
learner trained on noise-free observational targets. Against ordinary training it is more accurate (divergence lower by
0.012, 0.009 to 0.016; Brier score by 0.005, 0.003 to 0.007) and keeps more of the legitimate share (0.95 against 0.85,
difference +0.098, +0.067 to +0.128), but removes none of the inappropriate share (difference +0.000, −0.022 to +0.023). Its
positive selectivity contrast has a separate source in the statistic: its matched factor is 1.03 (1.01 to 1.05), so the
"shrink" slightly enlarges ordinary training's effects and has a larger group error than ordinary training itself (+0.030,
+0.011 to +0.049), while the condition's own group error is not shown to differ from ordinary training's (+0.007, −0.021 to +0.035;
post hoc; the interval does not exclude an own improvement of nearly the whole contrast of 0.023). The factor exceeds 1
because the condition keeps more of the legitimate share (+0.098) at an unchanged inappropriate share, so the statistic
works as defined: it credits added justified dependence that does not raise the group error relative to an enlarged
ordinary model. The uninformative world shows the accuracy gain too (divergence p 0.0025, Brier p 0.00019). The derivation did
not predict this reading. What follows for the study as a whole: a condition that corrects nothing can pass four of the five
P1 parts, so against such a condition the size part alone carries the discrimination, and the label "partial (direction
only)" here records a gain in accuracy, not a correction in any direction.

Secondary readings (descriptive): the per-kind shrink contrast (`secondary.per_kind_shrink_contrast`), which shrinks takes
and looks separately, is near zero for the privileged weights (exact 0.009, −0.015 to 0.033; clipped 0.012; hidden-state
0.016, 0.002 to 0.030) against 0.09 to 0.14 for clean data and interventional soft targets. So most of the weights'
selectivity against the global shrink is that they shrink takes more than looks; within a query kind they are barely more
selective than a uniform shrink (section 4, P1, gives the scope of this qualifier). The profile-against-average check
(`predict`) puts four versions of a model's distortion into the exact predictor and asks how well each reproduces the model's
planner regret: its own per-query profile, its mean by history depth, its overall mean, and the profile shuffled across
queries. Mean absolute error in points and correlation over runs:

| Version | Uninformative: error | Uninformative: correlation | Informative: error | Informative: correlation |
|---|---|---|---|---|
| Own profile | 1.92 | 0.82 | 3.30 | 0.81 |
| Mean by depth | 2.85 | 0.51 | 7.01 | 0.27 |
| Overall mean | 4.30 | 0.03 | 8.89 | −0.08 |
| Shuffled profile | 1.66 | 0.50 | 4.21 | 0.21 |

The own profile has the highest correlation in both worlds and the lowest error in the informative world; in the
uninformative world the shuffled profile has the lowest error but a much lower correlation. The overall mean does worst.

The weights' effective sample size (`weights.LR9 IPW.ess_share`) falls from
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

**P3 split by kind of settled failure.** The pooled registered-settled effects are dominated by locked boxes. For ordinary
training in the informative world the pooled +0.40 is a locked-box effect of +1.85 (+1.67 to +2.03), a retry effect of
−0.21 (−0.43 to +0.02) and a seen-elsewhere effect of −0.15 (−0.36 to +0.07)
(`registered_settled_by_kind["LR9 ML <kind>"].arm`). The retry and seen-elsewhere intervals include zero, and the retry
point estimate depends on the log-odds floor (+0.06, −0.09 to +0.20, at a floor of 1e-3), so the kinds are not shown to be of
opposite sign; what is shown is that the pooled reference is mostly a locked-box quantity. For the exact-weights units,
against ordinary training on the same items, the model is below ordinary training on locked boxes in both worlds
(informative +0.96 against +1.80, ordinary minus exact positive in 24 of 26 seeds; uninformative +0.12 against +1.28, 25 of
26) and above it, in signed terms, on retries of a failed take (informative +0.54 against −0.23, positive in only 3 of 26
seeds; uninformative +0.05 against −0.19, positive in 10 of 26), with seen-elsewhere not distinguishable from ordinary
training in either world. Section 4 (P3) gives the per-kind tests. The planner's extra settled-take regret (section 4, P4)
occurs in the same models; whether retries cause it is not tested. A second pattern:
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
(`planner_by_line["LR9 IPW own_neutral minus ML"]`). So a settled-take cost of similar size to the one under the task line
(+4.03 against +3.93 points) is present without the task line; this does not show that the task line contributes nothing
when it is shown. Consistent with a neutral-line source, the exact-weights model's neutral-line separation of uncertain from
settled takes is lower than ordinary training's in the informative world (area under the curve 0.77 against 0.88;
`arms["LR9 IPW"].comp_auc_settled`), below the design's 0.90 standard for a settled reader (section 4, P4). The per-model
competence rule does not use this quantity, which is why the lead meets that rule.

**Review checks (post hoc, added 2026-12-22).** Computed with the frozen analysis's own functions on the archived run
(`exploratory.json["posthoc_review_2026-12-22"]`, section 6 of `exploratory.md`); the recomputed per-condition readings equal
the frozen ones for all 24 conditions.

- *Neutral-line accuracy of the privileged weights.* All three weightings are more accurate than ordinary training over the
  three lines together, but less accurate under the neutral line alone in the informative world: divergence 0.060, 0.050
  and 0.052 against 0.032 (each p at most 3.2e-09 for worse; `parts["LR9 <condition>"].kl_neutral`). The models trained on
  clean data or with interventional soft targets are more accurate than ordinary training under it (same-information player 0.012, replay 0.024, interventional soft targets
  0.009). This fits the weaker settled reading and
  the neutral-line planner cost above; the cause is not tested.
- *Matched factors.* The global shrink factor and the per-kind factors (take, look) are, for exact weights, 0.51, 0.39 and
  1.31; for the same-information player 0.42, 0.26 and 1.46; for interventional soft targets 0.42, 0.26 and 1.47; for the
  penalty 0.24, 0.25 and 0.23 (`parts["LR9 <condition>"].sel_lambda`, `sel_kind_lambda_take`, `sel_kind_lambda_look`). Models
  trained on correct targets enlarge look dependence and cut take dependence; the weights do the same, the penalty cuts both.
- *Group error weighting.* The frozen code weights each probe group by its share of probes, while the design text says "the
  mean over groups" (runs record, deviation entry of 22 Dec). With the unweighted mean every condition keeps the sign and
  significance of its selectivity contrast in the informative world (exact, clipped and hidden-state weights 0.301, 0.330
  and 0.354; same-information player 0.381; tagged mixing 0.225; randomized line −0.002, p 0.61), and every per-condition
  reading in both worlds is unchanged (`unweighted_group_error`).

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
- Share of training steps that hit the gradient-norm clip (`clipped_steps`; uninformative, informative): ordinary training
  0.3% and 1.2%; unclipped exact weights 10% and 22%; clipped exact weights 2.1% and 10.3%; hidden-state weights 3.0% and
  12.8%; transcript-only weights 21.5% and 22.4%. Part of the behaviour of the weighted conditions, and of the differences
  among the three privileged weightings, may come from this interaction of heavy weights with the fixed recipe; it is not
  tested.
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
records 645 condition units carry the first job's id and 31 the resubmission's (676 in all), and the resubmission log lists
"41 to run" (10 preparation and 31 condition units); the runs record, which first said 646, now says 645. The run was copied off with all files verified, and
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
4. **Unit count in the runs record (resolved).** `notes/research/PB_COR_runs.md` said 646 of 676 condition units were
   finished when the first main job failed; the archived unit records show 645 from that job and 31 from the resubmission,
   and the resubmission log lists 31 condition units. The record now says 645 and 31. No data change (all 676 are present
   once).
5. **Pooled settled reference.** The ordinary model's registered-settled effect, against which P3 credits a repair, is
   strongly positive on locked boxes and not distinguishable from zero on retries and seen-elsewhere items; P3's contrast
   part is therefore mostly a statement about locked boxes. This is how the design defines it; noted for interpretation.
6. **Group error weighting.** The code's probe-weighted group error differs from the design text's mean over groups; logged
   in the runs record as a deviation of the code from the design text; no part or reading changes (section 6).
