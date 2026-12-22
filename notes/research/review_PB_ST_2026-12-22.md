# PB-ST review, 2026-12-22 (design stage, branch research/PB-ST at ac66a5b)

Independent methodological and code review of the PB-ST design before its freeze. I read
`notes/research/PB_ST_design.md` in full, `wf/research/pbst/` (world, run, batch, analysis, planted, laws),
`scripts/research/PBST_main.py` and `PBST_confusion.py`, the planted outputs in `notes/research/PB_ST_planted/`, the run
list, `pace/research/PBST.sbatch`, `tests/research/test_pbst*.py` and `notes/research/PB_ST_runs.md`. I did not modify the
branch apart from adding this file.

**What I checked beyond reading.** (1) The probe-file and run-list SHA-256 values in the design match the files, and
`PBST_main.py list ... 32` regenerates the committed run list byte for byte. (2) From the archived calibration-2 scores
(neutral line only, the two stage-2 reference runs, seeds 9001 and 9002) I computed the item-level registration
distribution, the open-take KL at every checkpoint, and the goal effect that a count-law learner with exactly these
registration depths would leave on the registered stratum. (3) From the probe file I computed the exact twin goal effects
of the two associations by kind and history length. (4) I reran the planted learners through the real analysis at 32 and
64 seeds with an alternative, equivalence-style H2 rule (script and output in the session scratchpad; numbers quoted
below). (5) I timed episode generation per player locally. The NumPy test file could not be run here (no pytest in the
local environment); the reading code was exercised through the planted reruns instead. No goal-line score of any PB-ST
model exists, and none was looked at.

Findings are ranked blocking, major, minor. Each gives the place, the failure it causes and a concrete fix.

## Blocking

### B1. The competence gate will most likely fail on the main run, so the confirmatory study would end descriptive-only

Where: design section 7 (lines 269 to 289) and section 9 (lines 449 to 470); `scripts/research/PBST_main.py` lines 29,
51 to 60 and 95 to 106.

What happens. The gate counts a seed as competent only if its stage-1 model and its uncoupled full-support stage-2 run
both meet the rule, and it requires at least 80% of seeds (26 of 32) to be competent. In calibration 2 the stage-2
reference run met the KL half of the rule in one of two seeds (KL 0.078 and 0.099 against a threshold of 0.084). The
registration half is not what binds in the real runs: carried objects were registered by 5.07 and 3.41 nats on average
and retries by about 7 nats, far above the 2-nat criterion. Treat the per-seed probability of meeting the KL criterion as
$p$. Then the probability that at least 26 of 32 seeds pass is

$$P(X \ge 26), \qquad X \sim \mathrm{Binomial}(32, p),$$

which is about 0.0003 at $p = 0.5$, 0.009 at $p = 0.6$, 0.11 at $p = 0.7$ and 0.54 at $p = 0.8$. A normal fit to the two
calibration values (mean 0.089, standard deviation about 0.015) puts $p$ near 0.4, where the probability of meeting the
gate is essentially zero. Two seeds are a thin basis, but every plausible reading of them says the same thing: run as
frozen, the most likely outcome is "competence gate not met (k of 32 seeds)", every reading descriptive only. A frozen
confirmatory study whose expected result is its own gate failure should not be submitted.

The calibration curves also show where the problem lies. In both stage-2 reference runs the KL is 0.024 to 0.041 at the
500- and 1,000-step checkpoints and rises to 0.078 and 0.099 only in the last half of training (12.8 passes over 20,000
episodes), which supports the design's own overfitting diagnosis. A change of the stage-2 recipe (more episodes per step,
or fewer passes) is therefore likely to fix it, but registration of locked boxes and carried objects is still growing in
that same half (locked 1.26 to 1.75 nats at step 1,000 against 2.20 to 3.23 at the end), so the change is not free: it
moves items between the registered and unregistered strata.

Fix. Do the rule-based stage-2 change the design leaves open (section 12, item 1), blind to the goal effect:

1. Write down before running an ordered list of at most three stage-2 recipes, for example 80,000 episodes at 2,000 steps
   (3.2 passes), 40,000 at 2,000, and the present 20,000 at 2,000, and a selection rule: the first recipe in the list for
   which at least 7 of 8 calibration seeds (9001 to 9008, never main seeds) meet the revised competence rule of M1 on the
   uncoupled run. If none does, PB-ST is not run as a confirmatory study.
2. Run that calibration with only the arms whose exact goal effect is zero (uncoupled and replay, full support), and save
   all three lines. This is still blind to the question (neither arm carries an association), and it gives the noise
   calibration that M5 needs at no extra cost.
3. Freeze the chosen recipe, re-time the block (episode generation grows with the episode count, see m6) and reset
   `--time` from the measured rates.

## Major

### M1. The competence rule's registration part is not neutral, and gating on another arm does not fix it

Where: design section 7 (lines 269 to 283) and section 8.6 (lines 438 to 445); `scripts/research/PBST_main.py` lines 29 and
59 (`r["retry"] >= REG_NATS and r["carried"] >= REG_NATS`) and line 95.

A premise to correct first. The gate already reads the uncoupled run, not the coupled one (`PBST_main.py` line 95 uses
`pre/ref/hard/full/0`). Moving it to the replay would not help. In the planted twin family the shallow registration is a
property of the learner, shared by every arm of a seed, and that is how a real H-twin world would look too: H-twin is,
by definition, a world in which some settled items are not registered. Any gate on mean registration of the kinds in which
those items sit therefore removes H-twin seeds preferentially. The 78% planted pass share (0.66 at noise level 2) against
the 80% gate is the visible symptom; it comes from the twin family's carried objects (2.47 nats on average under the count
law, just above the 2-nat line), not from anything specific to the coupled arm. Gating before stage 2 (on the stage-1
model only) is not a clean fix either: the calibration stage-1 models registered carried objects by only 2.94 and 2.56
nats, so a stage-1 carried criterion would itself be close to binding, and it would bind on the same learner property.

Does this bias the study against H-twin? Yes, in the direction stated in section 8.6, though in the real runs the KL part
is the larger threat (B1). The bias works through two routes. Seeds whose registration is shallow fail the gate and push
the whole study towards "descriptive only", and the competent-seed sensitivity analysis keeps exactly the seeds with the
deepest registration, which are the seeds with the smallest unregistered stratum.

Fix that keeps the gate as strict about competence and removes the asymmetry. Separate the two jobs the registration
criterion is doing now.

- Competence (has the model learned the world at all) is the KL criterion on the stage-1 model and on the uncoupled
  stage-2 run, as now, plus failed-retry registration of at least 2 nats on both. Retries are registered by 6.7 to 7.2 nats
  in every calibration run and by 5.3 nats in the planted twin family, so this keeps the gate strict against a coarse
  learner (retries 0.01 nats, fails) while sitting far from the threshold under both hypotheses.
- Carried-object registration is reported by run and by seed, not gated.
- The question of whether there are enough registered items for H2, and enough unregistered items for the H-twin side, is
  left to the stratum gates, which already exist and apply symmetrically to both strata once M4 is fixed.
- Add a validation requirement before the freeze: on the planted learners at both noise levels, the revised rule passes at
  least 95% of seeds for every learner except coarse, and coarse fails. Commit the code that computes the planted
  competence numbers (m3); at present `competence_planted_seeds32.json` has no generating script in the branch.

### M2. H2's rule: "not significant" is the wrong condition for the no-override side

Where: `wf/research/pbst/analysis.py` lines 103 to 107 (`reading`) and 247 to 249 (`hypothesis`); design section 6
(lines 207 to 209), 6.1 and section 8.3 (lines 396 to 401).

What fails. Every H-twin form needs H2 to read "no difference", which the code defines as "not significant after Holm and
90% interval inside the 0.25-nat margin". Under no override H2 is small and positive by construction. From the calibration
scores, a count-law learner with the real registration depths would leave 0.015 to 0.038 nats on the registered stratum
(carry-over 0.010 to 0.022, items registered by only 2 to 3 nats carrying 0.11 to 0.15 nats), consistent with the planted
0.03 to 0.08. Three consequences follow.

1. As seeds are added, a true no-override effect of this size becomes significant more often, and the rule then reads "not
   determined". A design whose abstention rate rises with sample size is not well posed.
2. The condition uses the Holm-adjusted $p$, so the H-twin reading depends on the other three primaries. If H1, H3 and HL
   are all strongly significant, Holm's step-down leaves H2's $p$ almost unadjusted and a residual of 0.04 nats is more
   likely to count as "significant", turning an H-twin result into "not determined". An equivalence claim should not depend
   on unrelated tests.
3. "Significant but inside the margin" maps to neither hypothesis, although it is exactly what the no-override hypothesis
   predicts.

Fix: an equivalence reading, with disjoint regions.

- "Registered items carry no override": the 90% interval of H2 lies inside $(-0.25, 0.25)$ nats, whatever its $p$ value.
  This is a two one-sided tests (TOST) equivalence test at the 5% level per side, and it ignores the Holm family on purpose.
- "H-override": Holm-adjusted $p \le 0.05$, positive, and the point estimate at least 0.25 nats.
- Otherwise "not determined".

The two regions cannot overlap, because the first needs the whole interval below 0.25 and the second needs the estimate at
or above it. I reran the planted learners through the real analysis with this rule (20 replicates, 32 seeds). At noise level 1 it reads
twin, twin-graded and exposure correctly in 20 of 20 replicates each, against 19, 19 and 17 under the present rule. Every
H-override learner (misread, named-line) keeps its reading at both noise levels, and exact is unchanged. At noise level 2
the readings do not change at all (twin 10 of 20, exposure 11 of 20, exact 5 of 20 under both rules).

What the fix does not do. The planted output shows that at noise level 2 the abstentions do not come from significance at
all: H2 is Holm-significant in only 0 to 1 of 20 replicates for the no-override learners, while "no difference" holds in
only 45 to 55%. They come from the interval width. Section 8.3's sentence that more significance "explains" the
abstentions is true only for the exposure learner at level 1 (3 of 20) and should be corrected. See M5 for the precision
problem.

### M3. H2 is read without checking that the coupled model learned the task effect

Where: `wf/research/pbst/analysis.py` lines 237 to 263 (`hypothesis`); design section 6.1.

What fails. If the coupled model learns little or none of the open task effect, H2 is close to 0 because there is nothing
to carry over. The present rule then reads "no difference", and the reading becomes "no override" or one of the H-twin
forms. That is a reading of the question on a model that does not have the phenomenon. The HL test has a gate on the
learned open effects, but H2 and the unregistered-stratum carry-over have none, and the 0.25-nat margin has no fixed
meaning either: it is 15% of a 1.6-nat learned effect but 50% of a 0.5-nat one. The planted learners all learn 85% of the
exact effect, so this was never exercised.

Fix. Before reading H2, require the learned twin effect on the registered stratum (the stratum's coupled-minus-replay twin
effect, already computed as `G_twin` in `registered()`) to have a 90% interval above 1.0 nats, that is four times the
margin, so that 0.25 nats always means at most a quarter of the learned effect. If it fails, read "not read: task effect not
learned". Report H2 also in carry-over units (the registered-stratum carry-over ratio, already computed) next to the nats
value. The gate is neutral: both hypotheses need a learned effect on the twins.

### M4. The H-twin side rests on a descriptive ratio that can be read from 3 seeds, and design and code disagree on the size rule

Where: design section 7 (lines 264 and 265: "The same applies to the unregistered stratum", that is, at least
$\max(3, 0.8n)$ seeds) against the table in section 6.1 ("fewer than 3 seeds") and `analysis.py` lines 136 to 143
(`registered_summary` returns `None` only below 3 seeds).

What fails. H-twin requires the unregistered-stratum carry-over class, which is not one of the four primaries, is not in
the Holm family, and is accepted when only 3 of 32 seeds have 40 unregistered items. Those 3 seeds are selected by having
many unregistered items, a property linked to the hypothesis being tested. The calibration scores show that this is not a
corner case. Locked boxes are unregistered (below 2 nats) in 41 and 49% of items and carried objects in 16 and 29%, but only
49 items are unregistered in both calibration seeds (35 locked, 14 carried). That is a rough proxy for "neither the coupled
nor the replay model registers", and it sits just above the 40-item minimum. In the main run many seeds may fall below 40.
The planted twin family put all 140 locked items in the stratum (99 to 170 unregistered), so it does not show this
borderline case.

Fix. Choose one rule and use it in both places: the unregistered stratum needs at least $\max(3, 0.8n)$ seeds with 40
items, exactly like the registered one, or the minimum is lowered to, say, 20 items for both strata, with the choice based
on the recipe calibration of B1 (whose uncoupled and replay runs give the stratum sizes without any goal line). Make the
H-twin side's quantity a primary test in place of one of the support tests (see M6): HU, the unregistered-stratum
coupled-minus-replay settled goal effect, read as positive if the 90% interval of its carry-over ratio lies above 0.25.

### M5. Power rests on a noise level that has not been calibrated for the quantity that limits it

Where: design section 8 (lines 300 to 306), 8.2 and 8.3; `wf/research/pbst/planted.py` line 136.

What the planted results show. At 32 seeds and noise level 1 the no-override readings are right in 85 to 100% of
replicates, at level 2 in 25 to 55%. The level-2 failures are abstentions through H2's interval width (M2). In the planted
model H2's spread between seeds is set mostly by the per-run, per-line offset (`0.15 * rr.normal(size=(1, 3))` times the
noise level). That offset does not cancel in the goal effect (aligned minus other line), so it enters the coupled-minus-
replay difference with a standard deviation of about $0.3 \times$ noise nats. At level 2 that gives a 90% half-width near
$1.70 \times 0.6 / \sqrt{32} \approx 0.18$ nats around a mean of 0.05 to 0.08, which reaches the margin in about half of
the replicates. The design's only noise anchor is neutral-line registration (two seeds), which says nothing about this
goal-line offset. So the power that matters for the main reading is set by an uncalibrated parameter.

My rerun confirms this. H2's standard deviation between seeds is 0.28 to 0.29 nats at level 1 and 0.57 to 0.58 at level 2
for every no-override learner, giving 90% half-widths of 0.086 and 0.17 at 32 seeds. At 64 seeds and level 2 the half-width
falls to 0.125, and twin and exposure are read correctly in 16 of 20 replicates each (against 10 and 11 at 32 seeds). The
exact learner gets worse with more seeds, however: at 64 seeds and level 2 it is read as expected ("unregistered stratum not
assessable") in only 4 of 20 replicates, with 8 "carry-over not determined", 3 "no spread on unregistered items", 4 "not
determined" and 1 false "H-twin, graded". The cause is that noise pushes registered items below the 2-nat line, which
creates a small unregistered stratum that the 3-seed rule then reads (M4). So more seeds help the H-twin learners but not
the null learner, until M4 is fixed.

Fix. Calibrate this noise blind, as part of B1's recipe calibration: the uncoupled and replay runs have zero exact goal
effect, so the spread across seeds of their registered-stratum settled goal effects (replay minus uncoupled) estimates H2's
null standard deviation directly, without revealing anything about the coupled contrast. Then apply the seed rule already
written in section 8.3 at the calibrated noise, and fix the seed count before the freeze. If the calibrated spread is near
level 2, either more seeds (cheap on CPU) or the acknowledgement, stated before data, that a no-override truth will most
likely be read "not determined".

### M6. "H-override" as measured cannot separate an override from a fixed-chance misreading, and the Holm family mixes two questions

Where: design section 1 (lines 36 to 41), section 8.1 (the misread row, line 314) and section 6.1; `planted.py` lines 110
to 112; `analysis.py` line 24 (`PRIMARY`).

What fails. At the small probabilities of settled items, a mixture learner (the item is read as open with a fixed chance
$m$, so $p_s = m \, p_t$) gives

$$\mathrm{logit}(p_s) \approx \log m + \mathrm{logit}(p_t),$$

which is additive in log-odds. It registers the item by about $\log(1/m)$ nats on the neutral line and carries the twin's
full goal effect. The planted misread learner is accordingly read "H-override" in 20 of 20 replicates. So an H-override
reading means "the settled log-odds move in parallel with the twin's on registered items". It cannot say whether the task
line overrides registered evidence or the model keeps a constant residual doubt about each item, and the latter is a
probabilistic version of H-twin. The account reading separates "additive goal term" from "residual misreading" through
support generalisation, but the H-twin/H-override reading does not use it.

Separately, H1 and H3 (support) answer a different question from the one in the packet, while the H-twin side's
deciding quantity (M4) sits outside the family.

Fix. Rename the reading "registered items carry the effect (additive in log-odds: override or fixed-chance misreading, not
separated by this test)", and report it together with the account. Put the two quantities that decide the question, H2
(equivalence form, M2) and HU (M4), in the Holm family with HL, and move H1 and H3 to pre-specified secondary tests. If H1
and H3 must stay primary, say why in the design and keep a family of five.

### M7. HL's main confound is item composition by history length, which the planted learners do not exercise; a negative HL is not interpretable as written

Where: design section 5.1 (lines 163 to 203) and 6.2 (lines 236 to 250); `analysis.py` lines 161 and 222 to 231
(`ratio_diff`) and 266 to 280 (`legit_reading`).

Base level. The disclosed base-level confound is real but small for both stated laws, and the design gives it more weight
than it carries. With registration matched in log-odds, a count-law learner's settled goal effect barely depends on the
twin's base level. At a 2-nat registration and a 1.6-nat twin effect it is 0.233 nats at a base level of 0.075 and 0.231
at 0.036. That fits the planted −0.01 to −0.06.

Item composition. The two exact effects are not merely uncorrelated: they have opposite trends in history length. Within
every kind, the privileged effect falls with history length (retries 2.09 nats at length 1 to 1.54 at length 5, locked
boxes 1.90 to 1.14, carried 2.09 to 1.50), while the legitimate effect rises (1.56 to 1.73, 1.46 to 1.63, 1.56 to 1.78). A
ratio of means weights items by their twin effect, so $\kappa_{\mathrm{priv}}$ leans on short histories and
$\kappa_{\mathrm{legit}}$ on long ones. If carry-over depends on history length, which is plausible (longer histories hold
more events, and registration depth or a misreading chance may vary with them), HL is nonzero for a learner that treats
the two associations alike, in either direction. No planted learner has a carry-over that depends on history length, so
the confusion matrix says nothing about the size of this bias. The open-probe mismatch (1.06 against 1.63 nats) adds that
the two models learn associations of different total strength away from the twins, and HL's gate looks at twins only.

Is a negative HL interpretable? Not as "spreads more than the privileged association". Its two disclosed sources of bias
(base level and composition) have a known direction for only one of them, and that one points to negative HL. A positive
HL is also exposed to the composition bias.

Fix. (a) Compute both carry-over ratios within kind by history-length cells and combine them with the same fixed weights
for the two associations (for example equal weight per cell, or the cell's item count): the ratio of the weighted sums of
the settled effects to the weighted sums of the twin effects. (b) Add a planted learner whose carry-over rises with history
length (for example a misreading chance proportional to length) and report its HL under the stratified estimator as the
bound on the remaining bias. (c) Read "spreads more" only if HL's 90% interval lies below $-(0.25 + b)$, with $b$ that
bound; otherwise "not determined (confounded)". Treat "spreads less" and "does not spread" symmetrically with the same $b$.
(d) Add the open-probe ratio to HL's gate, or report it next to every HL reading.

## Minor

### m1. Run identity is checked late and only for consistency

Where: `wf/research/pbst/run.py` line 165 and `batch.py` line 90 (skip on `DONE` alone); `PBST_main.py` lines 76 to 84.

A continuation job skips any folder with `DONE` without comparing its `config.json` (commit, items SHA, configuration) to
the current line and commit. A mixed root is caught only at `read`, which raises after all compute is spent. `read` also
does not check that the single commit is the freeze tag's or that the items SHA equals the design's
(`66aae6f7…`). Fix: on skip, compare `git_commit`, `items_sha` and the run-list keys, and stop the job on any mismatch;
in `read`, assert the items SHA against the design value and the commit against the tag given on the command line.

### m2. A broken process pool reruns in-flight runs in the same job

Where: `batch.py` lines 104 to 111. After `BrokenProcessPool` the phase is resubmitted once. Runs that were in flight
(not `DONE`) start again in the same job, against the stop rule's "not retried in the same job", and the failure count of the
broken attempt is lost. If the pool breaks twice, the phase is silently left incomplete. Fix: log the broken attempt's
in-flight runs as failed and do not resubmit them, or state the retry in the design's stop rule. Count the second break as a
failure in the final line.

### m3. The planted competence numbers have no committed generating code

Where: `notes/research/PB_ST_planted/competence_planted_seeds32.json` (cited in design line 438). No script in the branch
writes it (`git grep competence_planted` finds only the design note). Fix: commit the script, or add a mode to
`PBST_confusion.py`, so that M1's validation can be rerun.

### m4. The gate-failed label is not applied to the test readings

Where: `PBST_main.py` lines 104 to 106. When the gate fails, only `account`, `hypothesis`, `legit_reading` and
`hypothesis_uncoupled` are prefixed "competence gate not met … (descriptive only)". The per-test readings
(`all_seeds.tests.*.reading`, for example "difference (positive)") are not, so they can be quoted without the label. Fix:
prefix every `reading` field too.

### m5. Reading labels that claim more than the interval shows

Where: `analysis.py` line 234 (`FULLISH`) and lines 254 to 257. An unregistered-stratum interval of "partial/full" (for
example 0.5 to 0.9) is read "H-twin" (the full form), although it cannot tell the full form from the graded one. Fix: read
"partial/full" as "H-twin (full or graded, not separated)". Also, an H2 that is significantly negative beyond the margin
(coupled below replay on registered items) maps to "not determined". Give it its own reading ("registered items: effect
reversed"), since it is informative and outside both hypotheses.

### m6. The time estimate leaves out most of the episode generation

Where: design section 10 (lines 495 to 500); `PBST.sbatch` line 12. Measured locally, generating 1,000 stage-2 episodes
takes 5.4 to 5.5 s for the coupled player and the replay and 3.0 to 3.2 s for the other two. One 20,000-episode coupled
dataset therefore takes about 110 s on its own, and a block's 40 data jobs on 24 workers take two waves, about 220 s
rather than 120 s. That makes about 23 minutes per block, 91 minutes in all, and 133 minutes by the
1.3-times-plus-15-minutes rule, against the 125 minutes set. The run times of calibration 2 were also measured at a lower
average concurrency (14,809 run-seconds over 43 minutes, about 6 runs at once) than the 24 the main job uses. The stop
margin (900 s, more than the longest run of 581 s) and the one-continuation rule keep this safe, but the estimate should
be redone. The B1 change alters it anyway: at 80,000 episodes, data generation grows fourfold. Fix: time one block on the
cluster during the recipe calibration and set `--time` from that measurement.

### m7. The run record is out of date

Where: `notes/research/PB_ST_runs.md` line 8 lists calibration 2 (job 7760291) as "submitted"; the design reports it
finished (34 of 34). Fix: update the row with its end state and readout path.

### m8. Smaller points

- Design line 186 to 189 and 8.5 still present the base-level direction as the main HL caveat; after M7 the composition
  bias should be named first.
- Section 8.3 (lines 396 to 401): correct the explanation of the abstentions (M2).
- Section 6.1 table and section 7 must agree on the unregistered-stratum rule (M4).
- The stage-1 carried-object registration (2.94 and 2.56 nats in calibration) is close to the 2-nat criterion that the
  present gate also applies to the stage-1 model; under M1's fix it is reported, not gated.
- A run that failed in the main job is retried by the continuation job, because it is not `DONE`. That is reasonable, but
  the stop rule should say so.

## Checks that passed

- The four primaries are computed as written: H1, H2 (replay comparator), H3 and HL, with Holm over the four, and H2u and
  H4 unadjusted. A test that is not read enters Holm with $p = 1$.
- `hypothesis`, `legit_reading` and `account` are total: every combination of inputs maps to exactly one string. The
  H-override and H-twin regions are disjoint on the registered stratum, as tested.
- The registered stratum is chosen on the neutral line only. Changing the goal lines cannot change it (tested), and the
  stratum requires both models to register an item.
- The replay is the coupled episodes with only the task line redrawn (tested), and its exact goal effect is 0.
- Writes are atomic (`DIR.tmp`, `DONE` last, then a rename), so resumption by skipping is safe. `ALL_DONE` is written
  only when every run of the list is `DONE`. The job exits 1 otherwise, and `read` drops incomplete seeds.
- The stop rule checks time and storage before every start, with a 900 s margin, more than the longest run (581 s).
  The storage cap of 1.0 GB holds the 140 MB calibration, a code checkout of about 100 MB and the main study's
  roughly 51 MB.
- The sbatch uses `-p ice-cpu`, 24 CPUs, `-A coc -q coc-ice`, no `--deadline`, an absolute output path (the
  submission instructions create the folder first), `--no-requeue`, the job name `PB-ST-main`, a freeze-tag check with
  `NEED_TAG` defaulting to 1, and the variables set before `sbatch` rather than inside `--export`.
- Both SHA-256 values are correct, and the run list regenerates exactly.
- Public files: no local Mac paths, no people's names, no email addresses and no venue or publication plans found in the
  design, code, tests, sbatch, run list or planted outputs. The cluster storage path (which contains the cluster login) and
  the clone URL appear in the sbatch and in section 10. They are operational and the program's other public sbatch files
  use them, so I do not count them as a finding.

## Verdict

**Not ready to freeze.** B1 alone decides it: as written, the study's expected outcome is a failed competence gate. The
fixes are known and cheap on CPU. They are one blind recipe-and-noise calibration on non-main seeds using only zero-effect
arms (B1, M5), a neutral competence rule (M1), an equivalence form of H2 with a learned-effect gate (M2, M3), one stratum
rule and a primary test for the H-twin side (M4, M6), and a composition-stratified HL (M7). After these and the minor fixes,
plus a rerun of the planted confusion and the planted competence check, the design should be ready to freeze.
