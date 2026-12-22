# Independent review of PB-COR before the freeze (2026-12-22)

Object: branch `research/PB-COR` at 50f375b. I read the design note (`notes/research/PB_COR_design.md`), the modules under
`wf/research/pbcor/`, the analysis, planted, design, calibration and timing scripts, the calibration and main sbatch files and
run lists, the job wrapper, and the test list. I read the planted outputs of PB-COR-dev2 (Slurm 7873606, commit d5fa696,
`/storage/ice1/2/1/gmat3/research/PB_COR/dev4`) read only. I recomputed two things from the design references on ICE
(`design2/allrefs_*_0.5.npz`) with the frozen-candidate code: the matched global shrink for every exact learner, and the best
single-factor shrink. I also ran the runner exactly as the sbatch files call it, on a 3-unit toy plan with 2 training steps.
That run failed at once, so it used no compute. I changed nothing else on the branch.

Below, "the note" means the design note and line numbers refer to 50f375b. Findings are ranked **blocking** (the study cannot
run or cannot be read as specified), **major** (the confirmatory reading would be wrong or over-claimed in a plausible outcome),
and **minor** (wording, reporting, robustness).

## Summary of the verdict

The science holds together better than most drafts at this stage. The exact table is reproducible. The matched global
shrink is computed correctly: the interventional learner in the informative world gets a factor of 0.347 and an exact
contrast of 0.399, which matches the note's 0.40. The transcript-only derivation is correct. The regret decomposition is an
exact performance-difference identity, and every unit checks it to 1e-9. The planted null supports no primary. One blocking
defect stops both jobs from running: the runner is started as a script, so `wf` cannot be imported. There are also eight
major points. Two are code that departs from the note: Holm treats non-assessable primaries with their real p-values, and
P3 can never pass when fewer than 24 seeds are readable. The others are the size part's error control, P4 measuring only a
component of regret, P3 lacking a contrast with ordinary training, run identity across commits, and two disclosure
contradictions. **Verdict: ready to freeze after fixes**, with one condition: the blocking fix must be shown to work by a
smoke run through the sbatch path, recorded before the tag.

---

## Blocking

### B1. The calibration and main jobs cannot import the package: every unit fails

**Where.** `pace/research/PB_COR_calib.sbatch` line 27 and `pace/research/PB_COR_main.sbatch` line 33 run
`$PY wf/research/pbcor/run.py ...`. `wf/research/pbcor/run.py` imports `wf.research.pbcor.*` inside every unit function
(lines 62, 79, 89, 100, 117, 146, 196, 224).

**Failure.** When Python runs a file as a script, it puts the script's own folder (`wf/research/pbcor`) on the search path,
not the working directory. The training environment has no `.pth` entry for this repository: `import wf` from outside the
checkout raises `ModuleNotFoundError`. I ran the exact sbatch command line on ICE in `exec/dev4-d5fa696` with a toy plan. It
printed `ERROR start1 ModuleNotFoundError("No module named 'wf'")`, retried once and marked the unit failed. Every dependent
unit is then marked failed too. The runner exits with code 1, so the calibration summary is never written. The main job then
refuses to start, which is correct behaviour but means no data. The 2026-12-15 calibration worked only because
`PB_COR_calib.py` calls `-m wf.research.pbcor.run` (line 41). The new sbatch path has never run.

There is a worse variant. If someone later fixes this with `PYTHONPATH` or a `.pth` pointing at a *different* checkout, the
units would run that checkout's code while `meta.json` records this checkout's commit (run.py line 300 reads the commit from
the folder `run.py` sits in, not from the imported modules).

**Fix.** Call `$PY -m wf.research.pbcor.run` from the checkout root in both sbatch files. Alternatively, insert the repo root
on `sys.path` at the top of `run.py`, as the analysis and planted scripts do. Also assert in `run.py` that
`wf.research.pbcor.data.__file__` lies under the checkout whose commit is recorded. Then run a smoke job through the sbatch
path (calibration plan, one seed, a few steps, `--until` short) and record its log in the note before tagging.

---

## Major

### M1. Holm uses the real p-values of primaries that are "not assessable", contrary to the note

**Where.** Note line 309 says "A primary that cannot be assessed enters Holm with p = 1." In
`scripts/research/PB_COR_analysis.py` lines 288 to 300, `holm()` runs on every primary's computed `p_one_sided` *before* the
gates are applied. The gates (too few seeds, platform gate, clean-data gate) only change the text of the reading.

**Failure.** Suppose the clean-data gate fails but P1's family p-value is small. P1 is then sorted first in Holm and takes the
largest multiplier, so P3 and P4 get smaller multipliers than they would if P1 entered with p = 1. That makes Holm less
conservative than specified, and the result now depends on a statistic the study has declared uninterpretable. The planted
smoke row shows it happening: the clean-data gate failed, yet the Holm values of P1 and P3 are both 0.41.

**Fix.** Before calling `holm()`, set `p_one_sided = 1` for every primary that is not assessable (too few seeds, platform,
clean-data gate, P3 not testable). Keep the raw p-value in a separate field. Add a test.

### M2. P3 can be "testable" and still never pass: the readable-seed share and MIN_SEEDS disagree

**Where.** In `PB_COR_analysis.py` lines 272 to 276, a unit is testable when at least 75% of seeds have at least 30
registered probes (`REG_SHARE`). The equivalence test is then `p_within(x[ok], 0, M_REG, nmin)` with `nmin = MIN_SEEDS = 24`,
and `p_greater` returns 1 when fewer than `nmin` values remain (line 66).

**Failure.** With 26 seeds, a soft-target unit with 20 to 23 readable seeds is "testable" (at least 75%), but its p-value is
forced to 1. P3 then reads "not supported" when the honest reading is "not testable". With exactly 24 usable seeds, a single
unreadable seed has the same effect. Registration depends on trained models, and W6 found such models stop reading settled
failures, so this case is likely.

**Fix.** Use one rule. Either make a unit testable only if it has at least `MIN_SEEDS` readable seeds, or pass
`nmin = ceil(REG_SHARE * MIN_SEEDS)` to the equivalence test and state that reduced count in the note. Report the
readable-seed count beside the reading.

### M3. The size part has no error control, and as written it is effectively a point-estimate threshold

**Where.** Note lines 327 to 331 and 386 to 388; `halved()` (analysis lines 188 to 195); `family()` (lines 234 to 241);
`classify()` line 221.

**What is computed.** For each seed $s$, the share removed is

$$
r_s = 1 - \frac{\beta_{\mathrm{arm},s}}{\beta_{\mathrm{ML},s}},
$$

where $\beta$ is the inappropriate share. The part passes if the seed mean $\bar r$ is at least 0.5 and the lower end of its
two-sided 95% $t$ interval exceeds 0.25. Arms that fail are given p = 1 inside the family before the best arm is chosen. The
part never enters the intersection-union p-value, the Bonferroni factor or Holm.

**Failures.**

1. *"At least halved" is not established at any level.* At the boundary (true removal 0.5), the point-estimate condition
   holds about half the time. The interval condition binds only if the standard error exceeds roughly 0.125, which needs a
   per-seed SD above about 0.6 at 24 seeds. That is unlikely given the planted inappropriate shares. So the reading
   "inappropriate dependence at least halved" is a threshold on an estimate, not a tested claim. An arm that truly removes
   0.45 passes with a probability that depends on noise the planted runs never placed near the boundary. The planted arms sit
   at 0 (transcript-only weights, observational targets), about 0.2 (naive mixing) or at least 0.9 (exact weights and the
   like). Nothing was planted between 0.35 and 0.6.
2. *Unadjusted across the family.* The interval part is one-sided 0.025 per arm. It is unadjusted over the 3 (P1) or 5 (P2)
   arms and over the two primaries. Filtering by the size part cannot inflate the error rate of the "selective" component,
   so Bonferroni and Holm stay valid for that component. But the conjunction "selective *and* more than a quarter removed"
   has an error rate of up to the number of arms times 0.025 (0.125 for P2) when several arms meet every other part with
   only a small removal.
3. *Mean of per-seed ratios.* This is acceptable while $\beta_{\mathrm{ML},s}$ stays far from zero. The planted ordinary
   learner's share is near 1, and the 2x2 solve is well conditioned because the inappropriate part has opposite signs on
   takes and looks. But a ratio has heavy tails if a seed's ordinary model is weak, and the $t$ interval assumes they are
   absent. Neither the planted rows nor `metrics.json` store the per-seed $r_s$, so the tails cannot be checked afterwards.
4. *Overcorrection passes.* If an arm reverses the sign of the inappropriate part ($\beta_{\mathrm{arm}} < 0$), then
   $r_s > 1$ and the part passes. Only the divergence and Brier parts guard against this.
5. *Different strictness in the per-condition rule.* The blanket and uninformative-world readings now use this weaker part
   instead of the earlier one-sided test against one half. The note discloses this (line 388) but does not justify it.

**Fix (recommended).** Replace the ratio with a linear paired contrast that tests "at least halved" directly, and make it an
ordinary intersection-union part. For each seed form

$$
h_s = \tfrac{1}{2}\,\beta_{\mathrm{ML},s} - \beta_{\mathrm{arm},s},
$$

and test that its mean is positive (one-sided, at the same level as the other parts). Then it enters the maximum p-value of
the arm, and the Bonferroni factor and Holm cover it. This avoids dividing by a noisy denominator. To stop overcorrection
counting as halving, use $|\beta_{\mathrm{arm},s}|$, or add a separate part for $\beta_{\mathrm{arm}} > -0.25$. If the
planted power at 24 seeds then falls below 0.8, say so and keep the current version as a size *descriptor*. In that case the
wording must be "estimated to remove at least half, with more than a quarter removed at one-sided 0.025, unadjusted", not
"at least halved". Either way:

- plant a boundary scenario, in which a deployable arm is selective in direction and removes 0.40 to 0.45, and report how
  often it carries P2;
- store the per-seed $r_s$ (or $h_s$) in `metrics.json`.

### M4. P4 tests one component of regret, so it can be supported while the planner is no better

**Where.** Note lines 336 to 338; analysis line 283 (`plan_own_reg_info` = premature takes plus wrong information action,
`plan.py` line 308).

**Failure.** The task asks whether the correction lowers planning regret. P4 counts only premature takes and suppressed or
misdirected information actions. It leaves out over-gathering ("deferred"), wrong-box takes and settled takes. A lead model
that turns premature takes into needless looks can lower the information part and support P4 while total regret is
unchanged or higher. That is exactly the kind of trade the note's own naive-mixing example warns about, in the other
direction. The note's reasons for leaving total regret out do not apply to the lead. That an exact model and a line-ignoring
model both have zero regret concerns whether regret can detect *legitimate* use. That naive mixing has higher regret concerns
naive mixing. Neither is a reason the *lead's* total regret could mislead. The exact table gives the ordinary learner
3.53/6.95 points and the clipped weights 1.50/3.48, so total regret has a large expected difference.

**Fix.** Make P4 an intersection-union test. The information-gathering regret must be lower, and total regret must be lower
too (or, at least, not higher by more than a margin fixed now) in both worlds. Report the deferred part beside them.

### M5. P3 has no comparison with ordinary training, so it cannot attribute anything to the repair

**Where.** Note lines 332 to 335 and section 4 line 150 ("every row above has zero shift on settled failures"); analysis
lines 270 to 282.

**Failure.** By the note's own derivation, every *perfect* learner, the ordinary one included, has zero line effect on
settled failures. Any settled effect is therefore the finite learner's. P3 asks only whether the exact-weights and
soft-target models are within 0.25 nats of zero. If the ordinary model is also within the margin, P3 can be "supported"
while the repair has done nothing for settled outcomes. In addition, registration selects a different probe subset for each
model, so the condition models and the ordinary model are compared on different cases. Finally, an exact-weights unit that
is not testable is left out (line 335). P3 can then rest on soft targets alone, and soft targets are a reference
(section 3, line 81), not a repair.

**Fix.** Add a contrast part: on the registered failures common to both models, or on all settled failures, the ordinary
model's line effect exceeds the condition's. Or rewrite P3 as descriptive of the reachability of settled outcomes, without
the word "after a repair". If exact weights are not testable, P3's reading must say "soft targets only (reference, not a
repair)".

### M6. Run identity: resumed or reused units are not checked against the commit or the plan

**Where.** `wf/research/pbcor/run.py` lines 300 to 313 skip any unit with a `DONE` file, whatever commit or plan produced it.
The analysis `load()` (analysis lines 133 to 149) reads every `DONE` unit without comparing `meta["commit"]`, the plan or
the probe-set hash. `calibration()` (lines 370 to 392) does not record the commit, and does not require all 3 seeds times
26 units (it takes the intersection, so a missing seed silently shrinks the lead rule's basis). The main sbatch (lines 26 to
30) checks that `calibration.json` exists and holds a valid `lead`. It does not check that the calibration ran at the same
commit.

**Failure.** The cluster rule says "a retry under a new commit needs a clean run folder (run identity includes git_commit)".
A post-freeze fix plus a resubmission into the same `main/` folder would mix units from two commits. Nothing would flag it,
and the analysis would pool them. The analysis also trusts whatever `--lead` it is given; it never re-reads the calibration
file.

**Fix.**

- In `run.py`, refuse to start when any existing unit, or a `RUN_IDENTITY.json` written on first start (commit, plan
  SHA-256, probe SHAs), differs from the current one.
- In `load()`, refuse mixed commits or plans and record the commit in `metrics.json`.
- In `calibration()`, require the full 78 arm units on seeds 2901 to 2903 and write the commit and the plan hash.
- In the main sbatch, require the calibration commit to equal `HEAD`.
- In the analysis, read the lead from `calibration.json` itself and record that file's SHA-256 in `metrics.json`, instead
  of taking `--lead` on trust.

### M7. Disclosure contradiction about TG, and an inconsistent citation list

**Where.** Note lines 13 to 16 say the design was made after "the design (not the results) of TG". Line 404 says "The TG
result was seen before this revision." For prior work, line 33 cites Chen and colleagues (2022, arXiv 2206.04890), while line
406 cites Douglas and colleagues (2024, arXiv 2402.05829). Neither place cites both.

**Failure.** The disclosure paragraph a reader sees first is false for the current revision. The prior-work statement is not
consistent between the two places. I did not verify the arXiv identifiers against titles. The note gives no titles, so a
wrong identifier would go unnoticed.

**Fix.** Rewrite lines 13 to 16. Say that TG's result (an exact-propensity-weighting study in a pretrained model) was known
when the size part and the lead rule were revised on 2026-12-22, and say what was taken from it, or that nothing was. Give
one list of prior work, with titles, in section 1: Gasse et al. 2021, Douglas et al. 2024, and Chen et al. 2022 if it is
kept. Check each identifier against its title. Also state in section 1 that tagged mixing is essentially Gasse et al.'s
setting (privileged observational data combined with the learner's own interventional data). The P2 prediction "supported,
through tagged mixing" then reads as a replication of that idea in this world, not as a new deployable correction.

### M8. The planted runs do not test P4's power or the planner sensitivity, and the note reads more into them

**Where.** Note lines 168 to 171 and 211 ("The logit-scale planner noise gave the same primary rates"), line 408;
`PB_COR_planted.py` lines 130 to 141.

**Failure.**

- P1 to P3 never read the planner, so "the same primary rates under both planner noises" is true by construction for
  three of four primaries.
- P4 sits at 1.00 under the derived scenario at every seed count from 8 upward, and at 0.00 under the null. It is saturated
  at both ends, so the planted runs say nothing about P4's power with trained models.
- Planner variation between seeds comes only from resampling 64 roots out of 200 and one of 16 small noise draws. There is
  no model-level variation. In the null, the lead's planner trees *are* the ordinary model's (line 137). So the P4 null is
  the sharp equality null, never a partial improvement.
- Probe noise is drawn independently for every condition (line 130). In reality, conditions of one seed share the start
  model and the episodes, so their errors are correlated. This is conservative for the paired accuracy differences but not
  obviously so for the selectivity contrast or the per-seed ratio.
- The "high" probe-noise setting is matched to the calibration's *neutral-line* divergences only (planted docstring,
  line 9). The line-specific and per-seed (group, line) components that drive every contrast are assumed.

**Fix.** Say plainly in the note that P4's power is not estimated by the planted runs, and that 24 seeds was chosen on
P1 and P2. Delete the sentence about planner-noise insensitivity, or restrict it to P4. Before the freeze, cheaply, set the
planner noise of the derived scenario so that the planted between-seed SD of the ordinary model's regret is at least the
SD seen across the 2026-12-15 calibration seeds' *neutral-line* planner value. That value is a competence quantity and
carries no contrast. If it was not kept, say so and leave P4's power open.

---

## Minor

### m1. The per-condition rule misreads conditions identical to the ordinary model about one time in five

For the planted transcript-only weights and observational soft targets, whose perfect learner *is* the ordinary learner,
the dev4 confusion at 24 seeds and high noise reads "partial" in 13 to 14% and "loss of competence" in 7%. This happens
because the rule makes four unadjusted one-sided tests and reports "partial" if any correction part holds. State these
false-reading rates beside the rule (note line 340). Write that "partial" is not evidence of any correction unless the named
part also survives a Bonferroni factor over the parts.

### m2. The predictions contradict the planted readings for the regularizers

Note line 357 predicts "both regularizers blanket removal". The rule checks competence first, and the planted perfect
learners read "loss of competence": the redrawn line in 100 of 100, the penalty in 61 (note lines 203 and 400). Fix the
prediction now. It should say the redrawn line reads "loss of competence" and the penalty either "loss of competence" or
"blanket". Otherwise the expected reading is pre-registered as a miss.

### m3. The matched global shrink: correct, but not the only relevant rival, and its contrast is not specific

I recomputed it from `design2`. In the informative world the matched factors are 0.347 for the interventional learner,
0.400 for the clipped weights, 0.872 for naive mixing, 0.361 for the half-redrawn line and 0.248 for the penalty. The exact
contrasts are 0.399, 0.345, 0.097, 0.019 and 0.039. So the code does what section 9 says. Three remarks.

1. The non-selective regularizers and naive mixing have *positive* exact contrasts. A positive contrast alone is therefore
   not evidence of selectivity: the legitimate-share part and the size part do the discriminating. The note should say so
   (line 318).
2. The best single-factor shrink (factor 0.25) reaches a group error of 0.342, against 0.399 at the matched factor. The
   matched rival is the natural one, because it holds average dependence fixed, but it is not the strongest uniform rival.
3. The inappropriate part has opposite signs on takes and looks. A rival with one factor per query kind, each matched
   within its kind, would test whether a condition is selective *within* a kind rather than merely shrinking takes more
   than looks. I recommend it as a secondary.

The comparison also uses the same seed's ordinary readouts, whose noise is scaled down by the factor. That favours the
shrink and is conservative; the note discloses the attenuation in its point 5.

### m4. The uninformative world: "corrected" cannot reach a primary, but the label invites misuse

In the code, P1 and P2 use only the informative world (`family()` hard-codes LR9). P3 and P4 do not use `classify()`. So a
blanket learner reading "corrected" in the uninformative world cannot leak into a selectivity *claim*. The dev4 confusion
confirms it: the planted blanket learner and the strong shrink read "corrected" there in 100 of 100. The leak risk lies in
the report and in summaries that list per-condition readings for both worlds side by side. Rename the uninformative-world
reading to "reduced and more accurate (selectivity not assessable in this world)". Print the two worlds' readings in
separate tables, and say in section 9 that a condition's selectivity verdict is its informative-world reading alone.

### m5. Transcript-only weights: the derivation is right, and one more thing should be said

The display at note lines 105 to 107 is correct: a weight that depends only on the transcript, task and action rescales
every term of the conditional, so a perfect learner's optimum is the observational conditional. The cumulative product over
earlier steps is itself a function of the transcript, so it is covered. Add one sentence. The arm's weight, the uniform
probability over the estimated transcript-only propensity, reweights logged histories toward the uniform tester's history
distribution, and that is exactly the distribution of the probes. Any finite-learner gain of this arm on the probes is
therefore covariate-shift matching to the probe set, not deconfounding, and should not be described as partial correction.

### m6. The lead rule

The lead rule is fixed from competence data only, uses no contrast, and is neutral between the two weightings. Two gaps.

- *The incompetent scenario does not test what it says at low noise.* At low noise the competence criterion does not detect
  the planted "half-way to a constant" learner: the unclipped weights still lead in 98% of replicates, and P1 and P4 stay
  supported.
- *The rule makes the clipped weights lead even if they are incompetent* (note line 390). Then P4 tests an incompetent
  lead.

Report the lead's own competence beside P4. If the lead fails per-condition competence, give P4 a qualifier.

### m7. Storage-cap check can be skipped

`run.py` line 324 checks the disk only when `len(done) % 25 == 0`. One `wait()` can finish several units at once, so `done`
can step over a multiple of 25, and the check is then skipped until the next multiple happens to be hit exactly. The
expected size (about 160 MB) makes overflow unlikely. Still, the 900 MB cap is not reliably enforced. Check on every loop
iteration (a `rglob` over about 2,000 files is cheap), or every 60 s.

### m8. Weight and propensity identity are not recorded

Arm units record the episode hash but not a hash of the weights, soft targets or propensity arrays. A prep unit that is
rerun on another node after the node-local cache is lost (run.py line 312) may refit the propensity models with slightly
different floating-point results. The transcript-only and hidden-state units of one seed could then use different fits
without anyone knowing. Record the SHA-256 of `transcript.npy`, `hidden.npy` and `data.npz` in each arm unit's `meta.json`,
and refuse a seed whose arms disagree.

### m9. Analysis inside the main job may hit the time limit

The main sbatch runs the analysis after the runner in the same 6 h allocation. The runner stops *starting* units at
5 h 45 min, but running units can last about 9 minutes. The analysis of 676 units then has only a few minutes left. On a
resumed second job this does not matter, but the first job's `analysis.log` may be cut off. Either run the analysis as a
separate dependent job, or move the no-new-unit time to 30 minutes.

### m10. A stale job wrapper with a past `--deadline`

`pace/research/PB_COR_job.sh` lines 10 to 11 carry `--deadline=2026-12-16T21:00:00` and `--nice=2000`. The cluster facts
forbid a deadline older than now. The wrapper is not used by the calibration or main job, but it is a public file a later
resubmission could pick up. Remove the deadline, or delete the wrapper.

### m11. The Status paragraph of the note still reads like a freeze

Note lines 8 to 11 keep the sentence about the tag `research-PB-COR-frozen-2026-12-15` and "Changes after the tag are logged
in `PB_COR_runs.md`". That file does not exist, and the provenance paragraph above them contradicts the sentence. Replace
both paragraphs with one statement: "Not frozen. No earlier freeze tag existed. The freeze tag will be `<name>`. The
deviation log `PB_COR_runs.md` starts at the tag."

### m12. The clean-data gate

The gate is fixed in the text before any main-run data, and it uses only the same-information condition, so it is neutral
between the corrections. Two remarks.

- Its selectivity statistic shares the same seed's ordinary readouts with P1 and P2, so passing the gate is positively
  correlated with P1 and P2's contrast part. The planted null shows no inflation (0 of 100 at every count). Still, say in
  the note that the gate is conditionally dependent on the primaries, not independent.
- The gate does not require the same-information condition to have a small inappropriate share, or better accuracy than
  ordinary training. A gate that verifies the clean reference is clean would be stronger. Add the halving part, or the
  linear contrast of M3, to the gate. The planted pass rate should barely change.

### m13. First-calibration files hold unopened contrasts

Note line 275 says the 2026-12-15 calibration units stored task-line contrasts that were not opened. Record the SHA-256 of
those files in the note, and move them out of the study folder (or make them read-only), so that "not opened" stays
checkable.

### m14. Private content

The public files contain no email addresses, names of people, venue or publication plans, or local Mac paths. "Sprint lead"
(note lines 383 and 389) is a role, not a name. Nothing to fix.

---

## Points checked and found sound

- **Exact table.** The perfect-learner rows, the effective sample sizes and the zero settled shift follow from `exact.py`.
  The tests check them against the house module to 1e-12.
- **Weights.** The weights in `data.py` (stabilised by the logger's marginal over its own posterior, cumulative over
  earlier steps) have the interventional conditional as their optimum. The normalisation uses the data set's mean weight
  over all steps, as the note says. The hidden-state propensity input puts the layout after the task line. The two-fold
  cross-fitting is as described.
- **Tagged mixing.** The source tag replaces the begin token. The model is causal with no padding mask (`w6/model.py`
  line 30), so the tag is seen. The probes and the planner tree are read under it.
- **Regret decomposition.** `plan.evaluate` is the performance-difference identity over the decisions reached. The kinds
  partition the loss. Ties use the planner's tie tolerance, and every unit checks regret against the optimal value minus
  the policy value to 1e-9 (run.py line 215).
- **Halving's interaction with Bonferroni and Holm, for the "selective" component.** Setting a failing arm's p-value to 1
  before taking the best arm can only remove rejections, so family-wise control of the selectivity claim is preserved. The
  problem in M3 is the size claim itself.
- **dev4 null false-positive rates.** 0 of 100 for every primary, at every seed count, noise setting and planner noise
  (exact 95% upper bound about 0.036 per cell).
- **dev4 power at 24 seeds, high noise.** P1 0.97 and P2 0.90 without coarsening, 0.98 and 0.85 with it. P3 and P4 1.00.
  The clean-data gate passes 0.98 to 1.00. In the incompetent scenario, P1 is 0.83 to 0.86 and P2 0.79 to 0.81, the latter
  just below the 0.8 the rule requires elsewhere; worth one sentence.
- **sbatch files.** `-p ice-cpu`, `-A coc -q coc-ice`, 24 CPUs, no `--deadline`, absolute log paths. Time limits come from
  measured pace times 1.3 (calibration about 2,300 s, limit 1 h; main about 4.2 h, limit 6 h), with no new unit in the last
  15 minutes and resumption by resubmission. The checkouts are checked clean. The main job refuses to start without a valid
  `lead` in `calibration.json`. Atomic unit writes (`.tmp`, then rename, with `DONE` inside) make resumption safe.

## Verdict

**Ready to freeze after fixes.** Before the tag:

- fix B1 and show it with a smoke run through the sbatch path;
- fix M1, M2 and M6 in code, with tests;
- decide M3 (the linear halving contrast inside the intersection-union test, or the weaker wording plus a boundary planted
  scenario), M4 (the total-regret part) and M5 (the contrast or descriptive P3), and write the decisions into sections 9
  and 12;
- correct the disclosures (M7, m11) and the predictions (m2);
- rerun the planted job and update the power and confusion figures if M3 or M4 change the decision code.

The minor points can be fixed in the same pass or logged as known limits.

---

## Confirming review (2026-12-22)

Object: `git diff 5ba7be6 c43957a` on `research/PB-COR`, the response file `review_PB_COR_2026-12-22_response.md`, and the
design note at c43957a. Line numbers below refer to c43957a. I also read, read only, the smoke log
`logs/PB-COR-smoke_7874863.out` and the smoke output `smoke/calib-8a30afa` (its `RUN_IDENTITY.json` and
`calibration_summary/calibration.json`), and the planted rows of PB-COR-dev3 (Slurm 7874210, commit 6c20f93, `dev5/planted/rows.jsonl`),
from which I recomputed the boundary, p3null, incompetent and derived summaries at 24 seeds. I did not rerun the test suite (no
local environment has it); dev3 ran 27 tests at 6c20f93 and all passed; 8a30afa adds one test for the disk check, which the smoke
exercised on the cluster. I changed nothing except this section.

### Smoke through the real sbatch path

Job 7874863 ran `pace/research/PB_COR_calib.sbatch` at 8a30afa with the smoke run list (2 seeds, both worlds, ordinary training and
exact weights, 20 steps). All 14 units finished (`failed=[]`), and the log ends with `runner rc=0`, `calibration summary rc=0` and
`gate rc=0 lead IPWC`. The identity file records commit 8a30afa and the smoke plan's hash. `calibration.json` records the same commit and
plan hash, `complete: true` and 8 units, which equals 2 seeds times 2 worlds times 2 conditions. The lead is IPWC because the smoke has no
competent unclipped weights after 20 steps, which is what the fixed rule should give. So B1 is shown to work through the sbatch path,
including the module launch, the package check, the identity file, the calibration summary and the gate that the main job uses.
`calib2/` and `main/` do not exist yet, so both real runs will start in clean folders.

### Status of each first-review finding

| Finding | Status | Where (c43957a) |
|---|---|---|
| B1 runner not importable | fixed; record pending | both sbatch files call `-m wf.research.pbcor.run` (calib line 33, main line 36); `check_package` in run.py lines 327 and 364; smoke 7874863 passed. The note (line 311) still says the outcome "is recorded in the handoff": see new issue N2 |
| M1 Holm and non-assessable primaries | fixed | analysis lines 395 to 412 (p = 1 before Holm, raw kept); test line 368 |
| M2 readable-seed rule | fixed | analysis lines 367 to 371 (testable only with at least 24 readable seeds, the same count the test uses); count reported (lines 371, 538); test line 380 |
| M3 size part | fixed | `size_h` line 267, `arm_parts` line 291, `family` lines 326 to 333, gate lines 350 and 352, `classify` lines 309 to 317, `size_per_seed` line 423; note section 9 line 377 |
| M4 P4 total regret | fixed | analysis lines 384 to 394; note line 402 |
| M5 P3 contrast with ordinary training | fixed | `registered` lines 97 to 113; P3 lines 364 to 383; note line 390 |
| M6 run identity | fixed | run.py lines 335 to 355 and 373; analysis lines 174 to 228 and 488 to 519; `scripts/research/PB_COR_gate.py`; main sbatch line 32, calib sbatch line 40 |
| M7 TG disclosure, prior work | fixed | note lines 10 to 16 and section 1; I did not re-check the arXiv identifiers against their abstract pages |
| M8 planted planner sensitivity | fixed as disclosure | note lines 214 to 221 and section 12 point 8 (line 474) |
| m1 false-reading rates | fixed | `classify` lines 322 to 323; note line 238 |
| m2 predictions | fixed | note section 9, Predictions |
| m3 matched shrink | fixed | `sel_kind` lines 127 to 139; note section 9 |
| m4 uninformative-world label | fixed | line 295; report lines 549 to 551 |
| m5 transcript-only weights | fixed | note section 3 |
| m6 lead competence beside P4 | fixed | analysis lines 388 and 415 to 416 |
| m7 disk check | fixed | run.py lines 314 and 393 |
| m8 prepared-data hashes | fixed; see new issue N1 | run.py lines 147 to 165 and 250; analysis lines 185 to 190 |
| m9 analysis time | fixed in the sbatch, stale in the note | main sbatch line 35 (30 minutes); note line 443 still says 15 minutes (N3) |
| m10 stale wrapper | fixed | `pace/research/PB_COR_job.sh` deleted |
| m11 status paragraph | fixed | note line 3 |
| m12 clean-data gate | fixed | analysis lines 350 to 352; note section 8 |
| m13 first-calibration files | fixed | the tracked manifest's SHA-256 begins `cb933cd12e1a650a`, as the note says, and equals the cluster copy; `calib/` has no writable entry |
| m14 private content | nothing to fix | the new files add none |

### The specific checks

**The size part is inside the main test with error control.** For each seed the analysis forms

$$
h_s = \tfrac{1}{2}\,\beta_{\mathrm{ML},s} - \lvert \beta_{\mathrm{arm},s} \rvert ,
$$

where each $\beta$ is that model's inappropriate share, and tests one-sided that the mean of $h_s$ is positive (line 291). This p-value
is one of the arm's parts. The arm's p-value is the largest of its parts, the family p-value multiplies the best arm's p-value by the
number of arms (Bonferroni), and Holm then doubles and steps down over the four primaries. So the size part carries the same
family-wise error control as the selectivity part. A condition that removes 0.45 of the inappropriate dependence has

$$
\mathbb{E}[h_s] \le \tfrac12\beta_{\mathrm{ML}} - 0.55\,\beta_{\mathrm{ML}} < 0 ,
$$

because the absolute value can only lower $h_s$. Its one-sided test therefore rejects less often than at the boundary, where the rate
is at most the nominal level. The adjusted threshold is at most one-sided 0.025 divided by the number of arms. "Cannot pass" holds in
this sense: the error rate is below the nominal level, not zero. The planted check is informative because the size part is the binding
one. In `boundary45` and `boundary40` at 24 seeds, the boundary-shaped exact weights and tagged mixing read "partial (direction only)"
in 96 to 100 of 100 replicates in every noise setting. That reading means they pass every other part and fail only the size part. P1
and P2 are supported in 0 of 100, and the clean-data gate still passes in 99 to 100.

**P4's total-regret part is strictly lower.** Line 387 tests that ordinary training's total regret minus the lead's is greater than
zero, with no margin. The test is one-sided and takes part in the intersection-union over both worlds (line 394, the largest of four
p-values). The deferred part is reported beside it (line 393).

**P3 compares with ordinary training on the items the condition's model registers.** `registered` (lines 104 and 109) selects items by
the condition's own neutral-line success probability. It reads ordinary training's line effect on those same items and probes. Each
unit's p-value is the larger of the equivalence p and the one-sided contrast p (lines 369 to 372), and P3 takes the largest p-value
over the testable units. The scope wording for "soft targets only (reference, not a repair)" is in lines 376 to 378. The planted runs
show the contrast doing its job. P3 is supported in 0 of 100 in `p3null`, where ordinary training has nothing to lose on settled
failures, and in 100 of 100 in `derived`.

**"Not assessable" primaries enter Holm with p = 1.** Lines 395 to 409 decide assessability first (seed count, platform gate,
clean-data gate for P1 and P2, P3 testability), set the p-value to 1 where needed, and only then call `holm`.

**Provenance covers resumed units, the analysis and `calibration.json`.** At start the runner refuses a differing `RUN_IDENTITY.json`.
It also refuses any finished unit (start, prep or arm) whose commit or plan hash differs (run.py lines 340 to 355), so resumed units are
covered. The analysis refuses mixed commits or plans, units that differ from the identity file, and a HEAD other than the units'
commit. It also refuses a (world, seed) whose conditions read different prepared arrays (lines 174 to 191). It reads the lead from the
calibration file and checks that file's commit against the units' commit and its plan hash against the committed calibration run list.
It requires completeness and records the file's SHA-256 (lines 216 to 228 and 584 to 587). `calibration()` requires every unit of the
plan at the identity's commit and plan (lines 488 to 519). The gate script checks commit equal to HEAD, plan hash, unit count, seeds
and lead, and the smoke exercised it. Two small gaps remain (N4 and N5 below).

**The disclosures are consistent**, except for the points in N2, N3 and N5 below. The TG paragraph, the single prior-work list, the
replication remark on tagged mixing, the status line, the size-part wording, the P3 and P4 definitions, and section 12 points 1, 8 and
9 agree with each other and with the code. The dev3 figures in section 4 agree with the planted rows I recomputed:

- P1 is supported in 0.97 and 0.98 of replicates and P2 in 0.90 and 0.85 (derived scenario).
- In the incompetent scenario, P1 is supported in 0.76 and 0.71 and P2 in 0.70 and 0.76.
- In the p3null scenario, P2 is supported in 0.79 and 0.70.
- Under the null, no primary is supported in any replicate.

### New issues, ranked

**N1 (most consequential; procedural, pre-tag text). A resumed main run can make the analysis refuse outright, and no rule says what
happens then.** Prepared data live in node-local cache and are redone after a resubmission. The propensity fits are torch training
runs. If a refit on another node is not bitwise identical, then for the one or two seeds that straddle the job boundary, `check_units`
(lines 185 to 190) raises `SystemExit` and the whole analysis stops. The check is right, but its consequence is not pre-specified. A
resubmission is plausible: measured pace is 4.2 h, times 1.3 gives 5.46 h, and the job stops starting units at 5.5 h. Fix before the
tag, by either of these:

1. Write the rule into section 8 or 10. For example: "a (world, seed) whose conditions read different prepared arrays has all its
   condition units removed and rerun at the same commit from one preparation, before any analysis output is read". The rule is decided
   by hashes alone and is blind to outcomes.
2. Raise the main job's limit (ice-cpu allows 18 h) so that one job almost surely suffices, keeping the rule as the fallback.

**N2 (required by the first review's condition). The smoke outcome is not in the note.** Note line 311 and the response file say that
7874863 was queued and that its outcome "is recorded in the handoff". The first review asked for the smoke log to be recorded in the
note before the tag. Add one sentence with the job, the commit and the three return codes and the lead given above.

**N3 (disclosure correction, text). P2's variation across scenarios is explained, by Holm's step-down; it is not unexplained.** The
p3null and incompetent scenarios give ordinary training no settled residual (planted `base_of`, lines 106 to 117). P3 is therefore
supported in only 0 to 1 of 100 there, against 100 in derived. When P3 does not reject, P2 moves up one rank in Holm and its
multiplier doubles. In derived, the share of replicates whose P2 Holm value is at most 0.025, which is the pass rate one rank higher,
is 0.76 and 0.78. That matches p3null's observed 0.79 and 0.70. The deployable learners and the clean-data condition are identical
across these scenarios, so nothing else differs for P2. Two consequences should replace the sentence "this was not explained before the
freeze" (note line 231):

- P2's power at 24 seeds and high noise is about 0.85 to 0.90 if P3 is supported, and about 0.70 to 0.79 if it is not.
- The incompetent scenario's lower P2 is not caused by incompetence, and its lower P1 mixes incompetence with the same Holm effect. Its
  P3 (0 to 1 of 100) should also be stated.

**N4 (minor, text). Note section 10 (line 443) says "no new unit in the last 15 minutes"** for the main run. The main sbatch now uses
30 minutes (line 35).

**N5 (minor, optional). Two provenance edges.**

- The analysis's HEAD check does not detect a dirty checkout. A patched analysis file at the units' commit would pass. Recording
  `git status --porcelain` in `metrics.json` would close this.
- The analysis reads `--refs` (probes and `refs_*.npz`) without comparing the probes with the identity's `probes_sha`. The runner
  checks the probes at each unit (run.py line 95), but `refs_*.npz` is hashed nowhere and `design2/` is writable.

Because the analysis must run at the units' commit, a bug found in the analysis after the main run needs a logged-deviation path, and
the note could say so now.

### The remaining limits

**P4's power is not estimated.** The note states this plainly (lines 214 to 221 and section 12 point 8). It reports the planted
sensitivity range: power 1.00 at four planner-noise levels, with between-seed standard deviations of 0.10 to 0.51 points against
expected differences of 3.5 and 7 points. P4 is the planning consequence, not the selectivity claim. Its parts are strict and
intersected over both worlds. An underpowered P4 can produce only a "not supported" reading, never a false support. This is acceptable
for a freeze.

**P1 and P2 at 0.70 to 0.76 in the incompetent scenario.** This is stated honestly. After N3 it is better understood: most of the P2
drop is the Holm step-down that follows from P3 failing, not a defect of the competence rule. The seed-count rule was applied to the
derived scenario, and the shortfall is disclosed next to it. This is acceptable, provided the conditional power statement of N3
replaces "unexplained".

**P2 varies across scenarios that share learners.** This is acceptable once it is rewritten as in N3. As now worded it understates what
is known.

The log-scale and logit-scale planner-noise levels of 0.5 share one form and differ only in their draws, which is disclosed. The
planted script's minimum pool size is a tooling note. Neither affects the freeze.

### Runnability of the calibration and main sbatch files

Both files pass `bash -n`. Each `--time` (1:00:00 and 6:00:00) matches the default `LIMIT_S` (3600 and 21600). Both launch the runner
as a module from the submission directory. The calibration file ran end to end in the smoke through the same code path, with only the
run list and the limit overridden. The main file's new parts are these:

- the gate call with its `||` refusal;
- the analysis call with `--calib-file`, `--calib-plan` and `--refs`, all accepted by the analysis's argument parser;
- the 30-minute stop.

The gate and the runner are the ones the smoke exercised. `analyse` and `report` run inside the planted smoke replicate, and `load` and
`read_calibration` are covered by tests. The main file reads `$ROOT/calib2/calibration_summary/calibration.json`, which is exactly where
the calibration file writes by default. Both run lists exist. The calibration list has 3 seeds, 2 worlds and 13 conditions
(competence-only, no models), and the main list has 26 seeds. Both lists carry the same probe hashes and `design2` refs. The gate
requires the calibration commit to equal HEAD. Calibration and main must therefore run from the same frozen checkout, and any post-tag
code fix forces a new calibration (about 40 CPU-minutes). That is correct, and the deviation log should expect it. Both files are
runnable as they stand.

### Verdict

**Ready to freeze and submit calibration.** No code change and no rerun is needed. The freeze commit itself must carry three text
edits to the design note, and no further review is needed for them:

1. the smoke record (N2);
2. the rule for a (world, seed) whose prepared arrays disagree after a resubmission, or a longer main limit (N1);
3. the Holm explanation of P2's scenario dependence, with P2's power conditional on P3 and the incompetent scenario's P3 rate (N3),
   together with the 30-minute correction (N4).

N5 is optional.
